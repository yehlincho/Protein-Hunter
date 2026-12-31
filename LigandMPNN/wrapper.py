import contextlib, glob, json, os, random, secrets, subprocess, sys, tempfile
import numpy as np
import torch

_DEFAULT_CKPTS = {
    "protein_mpnn": "proteinmpnn_v_48_020.pt",
    "ligand_mpnn": "ligandmpnn_v_32_010_25.pt",
    "soluble_mpnn": "solublempnn_v_48_020.pt",
}
_RESIDENT_FLAGS = frozenset({
    "--seed", "--model_type", "--temperature", "--batch_size", "--number_of_batches",
    "--omit_AA", "--bias_AA", "--chains_to_design", "--fixed_residues", "--redesigned_residues",
    "--ligand_mpnn_use_atom_context", "--ligand_mpnn_cutoff_for_score",
    "--ligand_mpnn_use_side_chain_context", "--fasta_seq_separation",
    "--parse_atoms_with_zero_occupancy", "--checkpoint_protein_mpnn",
    "--checkpoint_ligand_mpnn", "--checkpoint_soluble_mpnn",
})


class LigandMPNNWrapper:
    def __init__(self, run_py="LigandMPNN/run.py", python="python", *,
                 device=None, gpu_id=None, force_cpu=False, in_process=True):
        self.run_py, self.python = run_py, python
        self.device, self.gpu_id, self.force_cpu, self.in_process = device, gpu_id, force_cpu, in_process
        self._models = {}

    def release_models(self):
        self._models.clear()

    def _resolve_run_py(self) -> str:
        if os.path.isfile(self.run_py):
            return os.path.abspath(self.run_py)
        norm = os.path.normpath(self.run_py)
        if not os.path.isabs(self.run_py) and norm == os.path.join("LigandMPNN", "run.py"):
            sibling = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py")
            if os.path.isfile(sibling):
                return sibling
        return os.path.abspath(self.run_py)

    def _resolve_device(self):
        if self.force_cpu:
            return torch.device("cpu")
        if self.device is not None:
            dev_type = getattr(self.device, "type", None) or str(self.device).split(":", 1)[0].lower()
            return torch.device("cpu") if dev_type == "xla" else torch.device(self.device)
        if self.gpu_id is not None and torch.cuda.is_available():
            return torch.device(f"cuda:{int(self.gpu_id)}")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _parse_chains_to_design(chains):
        if not chains:
            return None
        if isinstance(chains, (list, tuple)):
            if len(chains) == 1 and len(str(chains[0])) <= 1:
                return [str(chains[0])] if str(chains[0]) else None
            raise NotImplementedError("Multi-entry chains_to_design uses subprocess.")
        s = str(chains)
        if "," in s:
            return s.split(",")
        if len(s) == 1:
            return [s]
        raise NotImplementedError("Multi-char chains_to_design uses subprocess.")

    @staticmethod
    def _import_ligand_mpnn(mpnn_dir):
        root = os.path.dirname(mpnn_dir)
        inserted = root not in sys.path
        if inserted:
            sys.path.insert(0, root)
        try:
            from LigandMPNN import data_utils as du, model_utils as mu
            mpnn_real = os.path.realpath(mpnn_dir)
            for mod in (du, mu):
                if not getattr(mod, "__file__", None) or os.path.realpath(os.path.dirname(mod.__file__)) != mpnn_real:
                    raise NotImplementedError(f"{mod.__name__} path mismatch for {mpnn_dir}.")
            return du, mu
        except (ImportError, NotImplementedError) as exc:
            if inserted and root in sys.path:
                sys.path.remove(root)
            if isinstance(exc, NotImplementedError):
                raise
            raise NotImplementedError(f"Cannot import LigandMPNN from {mpnn_dir}: {exc}") from exc

    @staticmethod
    @contextlib.contextmanager
    def _scoped_rng_state(dev):
        py_rng, np_rng = random.getstate(), np.random.get_state()
        with contextlib.ExitStack() as stack:
            stack.callback(np.random.set_state, np_rng)
            stack.callback(random.setstate, py_rng)
            if dev.type == "cuda":
                idx = dev.index if dev.index is not None else torch.cuda.current_device()
                stack.enter_context(torch.random.fork_rng(devices=[idx]))
                stack.enter_context(torch.cuda.device(idx))
            elif dev.type == "mps":
                try:
                    stack.callback(torch.mps.set_rng_state, torch.mps.get_rng_state())
                    stack.callback(torch.set_rng_state, torch.get_rng_state())
                except (AttributeError, RuntimeError, TypeError) as exc:
                    raise NotImplementedError(f"MPS RNG state unsupported: {exc}") from exc
            elif dev.type == "cpu":
                stack.callback(torch.set_rng_state, torch.get_rng_state())
            else:
                raise NotImplementedError(f"Unsupported in-process MPNN device: {dev}")
            yield

    def _get_model(self, model_type, ckpt_path, dev, use_sc, mu):
        ckpt_real = os.path.realpath(ckpt_path)
        st = os.stat(ckpt_real)
        cache_sc = use_sc if model_type == "ligand_mpnn" else 0
        key = (model_type, ckpt_real, (st.st_mtime_ns, st.st_size), str(dev), cache_sc)
        if key in self._models:
            return self._models[key]
        ckpt = torch.load(ckpt_real, map_location=dev)
        atom_ctx = ckpt["atom_context_num"] if model_type == "ligand_mpnn" else 1
        model = mu.ProteinMPNN(
            node_features=128, edge_features=128, hidden_dim=128,
            num_encoder_layers=3, num_decoder_layers=3, k_neighbors=ckpt["num_edges"],
            device=dev, atom_context_num=atom_ctx, model_type=model_type,
            ligand_mpnn_use_side_chain_context=cache_sc,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(dev).eval().requires_grad_(False)
        self._models[key] = (model, atom_ctx)
        return model, atom_ctx

    def _run_in_process(
        self, pdb_path, seed, model_type, temperature, temperature_per_residue,
        chains_to_design, bias_AA, omit_AA, extra, fix_unk, return_logits,
    ):
        if return_logits or (set(extra) - _RESIDENT_FLAGS) or (
            self.python != "python" and os.path.abspath(self.python) != os.path.abspath(sys.executable)
        ):
            raise NotImplementedError("Requested options use subprocess fallback.")
        eff_type = extra.get("--model_type", model_type)
        batch_size, num_batches = int(extra.get("--batch_size", 1)), int(extra.get("--number_of_batches", 1))
        fasta_sep = str(extra.get("--fasta_seq_separation", ":"))
        if eff_type not in _DEFAULT_CKPTS or batch_size <= 0 or num_batches <= 0 or len(fasta_sep) != 1:
            raise NotImplementedError("Non-standard MPNN options use subprocess fallback.")

        chains_list = self._parse_chains_to_design(extra.get("--chains_to_design", chains_to_design))
        mpnn_dir = os.path.dirname(self._resolve_run_py())
        ckpt_path = extra.get(f"--checkpoint_{eff_type}") or os.path.join(
            mpnn_dir, "model_params", _DEFAULT_CKPTS[eff_type]
        )
        eff_seed = int(extra.get("--seed", seed)) or (secrets.randbelow(99999) + 1)
        eff_temp = float(extra.get("--temperature", temperature))
        eff_omit = str(extra.get("--omit_AA", omit_AA) or "")
        eff_bias = str(extra.get("--bias_AA", bias_AA) or "")
        fixed_res = set((extra.get("--fixed_residues") or "").split())
        redesigned_res = set((extra.get("--redesigned_residues") or "").split())
        eff_sc = int(extra.get("--ligand_mpnn_use_side_chain_context", 0))

        du, mu = self._import_ligand_mpnn(mpnn_dir)
        dev = self._resolve_device()
        with self._scoped_rng_state(dev):
            model, atom_ctx = self._get_model(eff_type, ckpt_path, dev, eff_sc, mu)
            torch.default_generator.manual_seed(eff_seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed(eff_seed)
            elif dev.type == "mps":
                torch.mps.manual_seed(eff_seed)
            random.seed(eff_seed)
            np.random.seed(eff_seed)

            with contextlib.ExitStack() as stack:
                parse_path = pdb_path
                if fix_unk:
                    with open(pdb_path, "r") as fin:
                        pdb_text = fin.read()
                    if "UNK" in pdb_text:
                        parse_path = os.path.join(stack.enter_context(tempfile.TemporaryDirectory()), os.path.basename(pdb_path))
                        with open(parse_path, "w") as fout:
                            fout.write(pdb_text.replace("UNK", "GLY"))
                protein_dict, _, _, icodes, _ = du.parse_PDB(
                    parse_path, device=dev, chains=[], parse_all_atoms=bool(eff_sc),
                    parse_atoms_with_zero_occupancy=int(extra.get("--parse_atoms_with_zero_occupancy", 0)),
                )

            r_idx, chain_letters = list(protein_dict["R_idx"].cpu().numpy()), list(protein_dict["chain_letters"])
            encoded = [f"{chain_letters[i]}{r_idx[i]}{icodes[i]}" for i in range(len(r_idx))]
            encoded_idx = {r: i for i, r in enumerate(encoded)}

            bias_t = torch.zeros([21], device=dev, dtype=torch.float32)
            for item in (eff_bias.split(",") if eff_bias else ()):
                aa, val = item.split(":")
                bias_t[du.restype_str_to_int[aa]] = float(val)
            omit_t = torch.tensor(np.array([aa in eff_omit for aa in du.alphabet], dtype=np.float32), device=dev)
            temp_t = torch.full([len(encoded)], eff_temp, device=dev, dtype=torch.float32)
            for res_name, val in (temperature_per_residue or {}).items():
                if res_name in encoded_idx:
                    temp_t[encoded_idx[res_name]] = float(val)

            active = protein_dict["chain_letters"] if chains_list is None else chains_list
            chain_mask = torch.tensor(np.array([c in active for c in protein_dict["chain_letters"]], dtype=np.int32), device=dev)
            if redesigned_res:
                chain_mask = chain_mask * torch.tensor([int(r in redesigned_res) for r in encoded], device=dev)
            elif fixed_res:
                chain_mask = chain_mask * torch.tensor([int(r not in fixed_res) for r in encoded], device=dev)
            protein_dict["chain_mask"] = chain_mask

            with torch.no_grad():
                feat = du.featurize(
                    protein_dict,
                    cutoff_for_score=float(extra.get("--ligand_mpnn_cutoff_for_score", 8.0)),
                    use_atom_context=int(extra.get("--ligand_mpnn_use_atom_context", 1)),
                    number_of_ligand_atoms=atom_ctx,
                    model_type=eff_type,
                )
                feat.update({
                    "batch_size": batch_size, "temperature": eff_temp,
                    "temperature_per_residue": temp_t[None, :],
                    "bias": (-1e8 * omit_t[None, None, :] + bias_t).repeat([1, feat["X"].shape[1], 1]),
                    "symmetry_residues": [[]], "symmetry_weights": [[]],
                })
                S_stack = torch.cat([
                    model.sample({**feat, "randn": torch.randn([batch_size, feat["mask"].shape[1]], device=dev)})["S"]
                    for _ in range(num_batches)
                ], 0)

            mask_c_np = [m.cpu().numpy() for m in protein_dict["mask_c"]]
            return [
                fasta_sep.join("".join(np.array([du.restype_int_to_str[aa] for aa in row])[m]) for m in mask_c_np)
                for row in S_stack.cpu().numpy()
            ], None

    def run(
        self,
        pdb_path,
        seed=111,
        model_type="protein_mpnn",
        temperature=0.1,
        temperature_per_residue=None,
        chains_to_design=None,
        bias_AA="",
        omit_AA="C",
        extra_args=None,
        fix_unk=True,
        return_logits=False,
    ):
        """
        Unified Ligand/ProteinMPNN runner.

        Args:
            pdb_path (str): Path to PDB or CIF file.
            seed (int): Random seed.
            model_type (str): 'protein_mpnn', 'ligand_mpnn', 'soluble_mpnn', etc.
            temperature (float): Global temperature (sampling).
            temperature_per_residue (dict): Optional per-residue temp override.
            chains_to_design (str or list): e.g. 'A' or ['A','B'].
            bias_AA (str): Bias residues, e.g. "DE".
            omit_AA (str): Omit residues, e.g. "C".
            extra_args (dict): Additional command-line args.
            fix_unk (bool): Replace 'UNK' with 'GLY'.
            return_logits (bool): If True, return (S, logits) tensors.

        Returns:
            list[str] or (list[str], logits): Generated sequences or model outputs.
        """
        extra_args = dict(extra_args or {})
        if self.in_process and os.environ.get("PH_MPNN_SUBPROCESS") != "1":
            try:
                return self._run_in_process(
                    pdb_path, seed, model_type, temperature, temperature_per_residue,
                    chains_to_design, bias_AA, omit_AA, extra_args, fix_unk, return_logits,
                )
            except NotImplementedError:
                pass

        with tempfile.TemporaryDirectory() as tmpdir:
            out_folder = tmpdir

            # --- Preprocess PDB ---
            pdb_copy = os.path.join(tmpdir, os.path.basename(pdb_path))
            with open(pdb_path, "r") as fin, open(pdb_copy, "w") as fout:
                for line in fin:
                    fout.write(line.replace("UNK", "GLY") if fix_unk else line)

            # --- Handle per-residue temperature ---
            temp_json_path = None
            if temperature_per_residue:
                temp_json_path = os.path.join(tmpdir, "temperature_per_residue.json")
                with open(temp_json_path, "w") as f:
                    json.dump(temperature_per_residue, f)

            run_py_path = self._resolve_run_py()

            # --- Build base command ---
            cmd = [
                self.python, run_py_path,
                "--seed", str(seed),
                "--pdb_path", pdb_copy,
                "--out_folder", out_folder,
                "--model_type", model_type,
                "--temperature", str(temperature)
            ]

            # --- Model checkpoint handling ---
            BASE_DIR = os.path.dirname(run_py_path)
            MODEL_DIR = os.path.join(BASE_DIR, "model_params")

            if model_type == "protein_mpnn":
                cmd += ["--checkpoint_protein_mpnn", os.path.join(MODEL_DIR, "proteinmpnn_v_48_020.pt")]
            elif model_type == "ligand_mpnn":
                cmd += ["--checkpoint_ligand_mpnn", os.path.join(MODEL_DIR, "ligandmpnn_v_32_010_25.pt")]
            elif model_type == "soluble_mpnn":
                cmd += ["--checkpoint_soluble_mpnn", os.path.join(MODEL_DIR, "solublempnn_v_48_020.pt")]

            # --- Add AA control options ---
            if omit_AA:
                cmd += ["--omit_AA", omit_AA]
            if bias_AA:
                cmd += ["--bias_AA", bias_AA]
            if return_logits:
                cmd += ["--return_logits"]
            if chains_to_design:
                if isinstance(chains_to_design, (list, tuple)):
                    chains_to_design = "".join(chains_to_design)
                cmd += ["--chains_to_design", chains_to_design]
            if temp_json_path:
                cmd += ["--temperature_per_residue", temp_json_path]

            # --- Add any extra CLI arguments ---
            for k, v in extra_args.items():
                cmd += [k, str(v)]

            # --- Run subprocess safely ---
            result = subprocess.run(cmd, capture_output=True, text=True)

            # --- Handle logits output ---
            if return_logits:
                stdout_lines = result.stdout.strip().split("\n")
                json_str = None
                for line in reversed(stdout_lines):
                    if line.strip().startswith("{"):
                        json_str = line.strip()
                        break
                if json_str is None:
                    raise RuntimeError("Could not find JSON output in stdout")

                try:
                    output = json.loads(json_str)
                    S = torch.tensor(output["S"][0])
                    log_probs = torch.tensor(output["log_probs"][0])
                    logits = torch.softmax(log_probs, dim=-1)
                    return S, logits
                except Exception as e:
                    raise RuntimeError(f"Failed to parse logits JSON: {e}")

            # --- Handle normal sequence generation ---
            if result.returncode != 0:
                raise RuntimeError(
                    f"LigandMPNN failed with code {result.returncode}\nSTDERR:\n{result.stderr}"
                )

            fasta_files = glob.glob(os.path.join(out_folder, "seqs", "*.fa"))
            if not fasta_files:
                raise RuntimeError("No FASTA found in output folder.")
            fasta = fasta_files[0]

            seqs = []
            with open(fasta) as f:
                for line in f:
                    if not line.startswith(">"):
                        seqs.append(line.strip())

            return seqs[1:], None
