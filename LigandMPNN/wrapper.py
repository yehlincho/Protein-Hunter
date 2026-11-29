import os
import sys
from pathlib import Path
import json
import glob
import tempfile
import subprocess
import torch

# MPNN vocabulary — 20 standard AAs in LigandMPNN index order.
# Matches the `restype_str_to_int` key order in data_utils.py.
# The 21st logit column is the unknown token (X) and is ignored for argmax.
_MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _designed_positions_from_pdb(pdb_path, chains_to_design):
    """
    Parse Cα records to build a boolean mask [True if residue belongs to a
    designed chain].  Order matches the residue ordering LigandMPNN uses.
    """
    if isinstance(chains_to_design, str):
        designed_set = set(chains_to_design.replace(",", ""))
    else:
        designed_set = set(chains_to_design)

    residues = []  # list of chain letters, one per unique residue
    seen = set()
    with open(pdb_path) as fh:
        for line in fh:
            if line[:4] != "ATOM":
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            chain = line[21]
            res_id = (chain, line[22:27].strip())
            if res_id not in seen:
                seen.add(res_id)
                residues.append(chain)
    return [c in designed_set for c in residues]

class LigandMPNNWrapper:
    def __init__(self, run_py="LigandMPNN/run.py", python=None, gpu_id=None, force_cpu=False):
        run_path = Path(run_py)
        if not run_path.is_absolute() and not run_path.exists():
            candidate = Path(__file__).resolve().parents[1] / run_path
            if candidate.exists():
                run_path = candidate
        self.run_py = str(run_path.resolve())
        self.python = python or sys.executable
        self.gpu_id = gpu_id  # if set, subprocess only sees this GPU
        self.force_cpu = force_cpu  # set True when parent process holds most of GPU mem (e.g. AF3/JAX)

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
        argmax_decode=False,
        num_samples=1,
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

            # --- Build base command ---
            run_py_path = os.path.abspath(self.run_py)
            BASE_DIR = os.path.dirname(run_py_path)
            MODEL_DIR = os.path.join(BASE_DIR, "model_params")

            # abmpnn uses protein_mpnn architecture with its own checkpoint
            run_model_type = "protein_mpnn" if model_type == "abmpnn" else model_type

            cmd = [
                self.python, self.run_py,
                "--seed", str(seed),
                "--pdb_path", pdb_copy,
                "--out_folder", out_folder,
                "--model_type", run_model_type,
                "--temperature", str(temperature),
                "--batch_size", str(num_samples)
            ]


            # --- Model checkpoint handling ---
            if model_type == "protein_mpnn":
                cmd += ["--checkpoint_protein_mpnn", os.path.join(MODEL_DIR, "proteinmpnn_v_48_020.pt")]
            elif model_type == "ligand_mpnn":
                cmd += ["--checkpoint_ligand_mpnn", os.path.join(MODEL_DIR, "ligandmpnn_v_32_010_25.pt")]
            elif model_type == "soluble_mpnn":
                cmd += ["--checkpoint_soluble_mpnn", os.path.join(MODEL_DIR, "solublempnn_v_48_020.pt")]
            elif model_type == "abmpnn":
                checkpoint = os.environ.get("ABMPNN_CHECKPOINT", os.path.join(MODEL_DIR, "abmpnn.pt"))
                cmd += ["--checkpoint_protein_mpnn", checkpoint]
                print(f"Using ABMPNN checkpoint: {checkpoint}")

            # --- Add AA control options ---
            if omit_AA:
                cmd += ["--omit_AA", omit_AA]
            if bias_AA:
                cmd += ["--bias_AA", bias_AA]
            if return_logits:
                cmd += ["--return_logits"]
            if chains_to_design:
                if isinstance(chains_to_design, (list, tuple)):
                    chains_to_design = ",".join(chains_to_design)
                cmd += ["--chains_to_design", chains_to_design]
            if temp_json_path:
                cmd += ["--temperature_per_residue", temp_json_path]

            # --- Add any extra CLI arguments ---
            for k, v in extra_args.items():
                cmd += [k, str(v)]

            # --- Run subprocess safely ---
            env = os.environ.copy()
            if self.force_cpu:
                # Parent holds most GPU mem (e.g. JAX/AF3); run LigandMPNN on CPU.
                env["CUDA_VISIBLE_DEVICES"] = ""
            elif self.gpu_id is not None:
                # gpu_id indexes the devices this process can already see, so when
                # CUDA_VISIBLE_DEVICES is set we must map through it instead of
                # writing gpu_id out raw -- a parent pinned to CVD="4" passing
                # gpu_id=0 means "my only device", not physical GPU 0.
                visible = os.environ.get("CUDA_VISIBLE_DEVICES")
                if visible:
                    devs = [d for d in visible.split(",") if d]
                    env["CUDA_VISIBLE_DEVICES"] = (
                        devs[self.gpu_id] if self.gpu_id < len(devs) else devs[0]
                    )
                else:
                    env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
            result = subprocess.run(cmd, capture_output=True, text=True, env=env)

            # --- Handle logits output ---
            if return_logits:
                if result.returncode != 0:
                    raise RuntimeError(
                        f"LigandMPNN failed with code {result.returncode}\nSTDERR:\n{result.stderr}"
                    )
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
                    log_probs = torch.tensor(output["log_probs"][0])  # [L_total, 21]

                    if argmax_decode:
                        # Filter to designed-chain positions using Cα chain mask
                        mask = _designed_positions_from_pdb(pdb_copy, chains_to_design or "A")
                        if len(mask) != log_probs.shape[0]:
                            # Fallback: use all positions if mask length mismatches
                            mask = [True] * log_probs.shape[0]
                        designed_log_probs = log_probs[[i for i, m in enumerate(mask) if m]].clone()
                        # Apply omit_AA: set omitted residue columns to -inf so argmax skips them.
                        # log_probs are raw (unbiased) model outputs — the omit_AA bias is only
                        # applied during LigandMPNN's internal sampling, not returned in log_probs.
                        if omit_AA:
                            for aa in omit_AA:
                                if aa in _MPNN_ALPHABET:
                                    designed_log_probs[:, _MPNN_ALPHABET.index(aa)] = float("-inf")
                        # Argmax over the 20 standard AA columns (col 21 = unknown X)
                        aa_indices = torch.argmax(designed_log_probs[:, :20], dim=-1)
                        seq = "".join(_MPNN_ALPHABET[i] for i in aa_indices.tolist())
                        return [seq], log_probs

                    # log_probs are log_softmax outputs: convert to probabilities with exp()
                    # NOT softmax() — softmax(log_probs) ≠ exp(log_probs) = true probs
                    probs = torch.exp(log_probs)
                    return S, probs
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
