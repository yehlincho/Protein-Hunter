"""
protenix_ph.folding — Protenix (ByteDance) as a ProteinHunter folding oracle.

Protenix is a diffusion all-atom predictor with a JSON-in / cif+confidence-out CLI
(`protenix predict`). There is no importable Python model here: every fold shells out
to that CLI, which is the proven path used by `esmfold2_ph/protenix_dual.py` and
`validation/protenix_validator.py`.

`ProtenixFolder` deliberately mirrors the `ESMFold2Folder` interface
(`initialize / fold / save / extract_metrics / cleanup`) so the shared canonical
pipeline in `esmfold2_ph/pipeline.py` drives it unchanged.

Env: PROTENIX_BIN (default /ssd/yehlin/envs/protenix/bin/protenix), PROTENIX_HOME.
Run from a .py entry point (protenix_ph/designer.py) — never a notebook.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROTENIX_BIN = os.environ.get("PROTENIX_BIN", "/ssd/yehlin/envs/protenix/bin/protenix")
PROTENIX_HOME = os.environ.get("PROTENIX_HOME", "/ssd/yehlin/protenix_home")
# protenix 2.0.0 requires Python >=3.11, so it lives in its own env; the 0.5.5 env
# (python 3.10) is kept as a baseline. Override with PROTENIX_PYTHON.
PROTENIX_PYTHON = os.environ.get("PROTENIX_PYTHON", "/ssd/yehlin/envs/protenix2/bin/python")
PROTENIX_PYTHON_V05 = "/ssd/yehlin/envs/protenix/bin/python3.10"
# protenix >=0.6 resolves its weights/data under PROTENIX_ROOT_DIR, which DEFAULTS TO
# $HOME (configs/configs_data.py:22). $HOME here is the near-full root volume, so pin it
# (and the HF/torch caches) to /ssd. A ~/checkpoint -> /ssd symlink is kept as a safety
# net for any code path that ignores the env var.
PROTENIX_ROOT_DIR = os.environ.get("PROTENIX_ROOT_DIR", "/ssd/yehlin/protenix2_home")
_DRIVER = str(Path(__file__).parent / "_protenix_run.py")

ChainSpec = Sequence[Any]  # [sequence, chain_id, entity_type, opts] — as built by the pipeline


def _to_float(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


class ProtenixResult:
    """What one `protenix predict` call produced: a cif plus its confidence JSON."""

    def __init__(self, cif_path: Optional[str], confidence: Optional[Dict[str, Any]],
                 num_partner_chains: int = 1, full_data_path: Optional[str] = None):
        self.cif_path = cif_path
        self.confidence = confidence or {}
        self.num_partner_chains = num_partner_chains
        # <name>_full_data_sample_*.json — carries token_pair_pae + token_asym_id,
        # the two inputs ipSAE needs. Written only when the driver enables
        # need_atom_confidence (see protenix_ph/_protenix_run.py).
        self.full_data_path = full_data_path

    @property
    def ok(self) -> bool:
        return self.cif_path is not None


class ProtenixFolder:
    """Folding oracle backed by the `protenix predict` CLI."""

    def __init__(self, gpu_id: int = 0, seed: int = 1, step: int = 200,
                 cycle: Optional[int] = None,
                 use_msa: bool = True, work_dir: str = "./protenix_work",
                 binary: str = PROTENIX_BIN, home: str = PROTENIX_HOME,
                 timeout: Optional[int] = None, verbose: bool = False,
                 full_data: bool = True, keep_full_data: bool = False,
                 python: str = PROTENIX_PYTHON,
                 precomputed_msa_dirs: Optional[Dict[int, str]] = None,
                 pairing_db: str = "uniref100",
                 in_process: Optional[bool] = None,
                 deterministic: bool = False,
                 model_name: str = "protenix-v2",
                 stub_binder_msa: bool = True,
                 use_rna_msa: bool = False, dtype: str = "bf16", **_ignored):
        self.gpu_id = gpu_id
        self.seed = seed
        self.step = step
        self.cycle = cycle
        self.use_msa = use_msa
        self.work_dir = Path(work_dir)
        self.binary = binary
        self.home = home
        self.timeout = timeout
        self.verbose = verbose
        # full_data=True routes through _protenix_run.py so the PAE matrix is dumped and
        # ipSAE/ipAE become available. keep_full_data=False deletes the (large) json once
        # parsed — 4000 folds of T x T matrices would otherwise be GBs.
        self.full_data = full_data
        self.keep_full_data = keep_full_data
        self.python = python
        # {chain_index: precomputed_msa_dir} — Protenix skips its own mmseqs search for any
        # proteinChain that already carries an "msa" block (runner/msa_search.py:
        # need_msa_search). Chain 0 is the binder, which for a de-novo design should stay
        # single-sequence; supply dirs for the TARGET chains only (index >= 1).
        # This is the hook the shared MSA cache (breakdown W0.6) plugs into: the benchmark
        # does ~4000 folds over only 16 distinct targets, and Protenix is a third
        # independent mmseqs client hitting api.colabfold.com.
        self.precomputed_msa_dirs = precomputed_msa_dirs or {}
        self.pairing_db = pairing_db
        # Warm weights. Protenix is the only backend whose model is not importable from the
        # ProteinHunter env (pipeline env: torch 2.5.1, no `protenix`; protenix env: torch
        # 2.3.1) — so `fold()` normally crosses a process boundary and the weights die with
        # it, costing a measured ~90 s per fold. When this module IS importable (i.e. the
        # caller is running under the protenix interpreter, the same trick af3_ph uses for
        # AF3), hold one InferenceRunner and reuse it exactly like boltz's
        # `self.boltz_model` / af3's `ModelRunner`. Auto-detected; force with
        # in_process=True/False.
        self._runner = None
        self.in_process = self._can_run_in_process() if in_process is None else in_process
        # Protenix defaults to configs.deterministic=False (configs/configs_base.py:49).
        # `infer_predict` DOES reseed every call (seed_everything(seed, deterministic)),
        # but without this flag cuDNN autotuning selects algorithms by observed timing, so
        # results drift run to run under different GPU load. Measured: the first fold after
        # a fresh process reproduces exactly, later folds differ (pLDDT 0.451 vs 0.467).
        # Set True for a reproducible benchmark; costs speed (cudnn.benchmark off,
        # torch.use_deterministic_algorithms(True)).
        self.deterministic = deterministic
        # Checkpoints in protenix 2.0.0: "protenix-v2" (464M, Apr 2026 — flagship, used
        # here), protenix_base_default_v1.0.0 / protenix_base_20250630_v1.0.0 (368M),
        # the v0.5.0 family (base_default/base_constraint/mini_*/tiny_*).
        # protenix-v2 takes the same cycle=10 / step=200 defaults as the v0.5 base models
        # (runner/batch_inference.py::predict), so recipes carry over unchanged. v1.0.0+
        # additionally support template inference and RNA MSA.
        # NOTE: the CLI's --use_default_params forces cycle/step per model family
        # (base/v2 -> 10/200, mini/tiny -> 4/5); the driver path honours explicit values.
        self.model_name = model_name
        # A de-novo binder has no homologs — its MSA search returns a 73-byte a3m for a
        # full ~640 s round trip — so it is always stubbed to single-sequence. This must
        # happen even when there is NO protein target to cache (ligand / DNA / RNA
        # targets): otherwise need_msa_search() stays True because the binder chain has no
        # `msa` block, and protenix searches the BINDER instead. Set False for antibody
        # binders, whose framework does have real homologs (cf. af3's --msa-binder).
        self.stub_binder_msa = stub_binder_msa
        # v1.0.0+ only: RNA-specific MSA (meaningful for RNA targets) and the bf16
        # diffusion path. Ignored by the 0.5.5 package.
        self.use_rna_msa = use_rna_msa
        self.dtype = dtype
        self._fold_i = 0
        self._initialized = False

    # ------------------------------------------------------------------
    @staticmethod
    def _cli_has_pred() -> bool:
        """True on protenix >=2.0.0, where the subcommand is `pred` not `predict`."""
        try:
            from importlib.metadata import version
            return int(str(version("protenix")).split(".")[0]) >= 2
        except Exception:
            return Path(_DRIVER).exists()  # assume modern if we cannot tell

    @staticmethod
    def _can_run_in_process() -> bool:
        """True when protenix is importable here, i.e. we are on the protenix interpreter."""
        import importlib.util
        return all(importlib.util.find_spec(m) is not None
                   for m in ("protenix", "runner", "configs"))

    def _build_runner(self):
        """One InferenceRunner, weights loaded once, reused for every fold."""
        from runner.batch_inference import get_default_runner
        from configs.configs_inference import inference_configs
        inference_configs["need_atom_confidence"] = bool(self.full_data)
        inference_configs["dump_dir"] = str(self.work_dir)
        if self.deterministic:
            inference_configs["deterministic"] = True
        import inspect
        kw = dict(seeds=[self.seed], n_cycle=self.cycle or 10, n_step=self.step,
                  n_sample=1, model_name=self.model_name, use_msa=self.use_msa)
        sig = inspect.signature(get_default_runner).parameters
        # v2 promoted need_atom_confidence to a get_default_runner PARAMETER and then does
        # `configs.need_atom_confidence = need_atom_confidence` (runner/batch_inference.py),
        # which OVERWRITES the inference_configs value we set above — so on v2 it must be
        # passed as an argument or the PAE is never dumped and ipSAE comes back None.
        for k, v in (("dtype", self.dtype), ("use_rna_msa", self.use_rna_msa),
                     ("need_atom_confidence", bool(self.full_data))):
            if k in sig:
                kw[k] = v
        runner = get_default_runner(**kw)
        return runner

    def _fold_in_process(self, jf: Path, wd: Path, use_msa: bool) -> None:
        """Run one prediction on the already-loaded runner (no weight reload).

        ⚠️ RNG isolation is essential here. `infer_predict` -> `seed_everything` calls
        `random.seed(seed)` and `np.random.seed(seed)` (protenix/utils/seed.py:23-24),
        which reset the **global** interpreter RNG. In-process that leaks straight into the
        ProteinHunter pipeline, whose `sample_seq()` draws the X-masked binder seed from
        `random` — so every design after the first would get a byte-identical seed and
        "8 designs" would silently be 1 design plus 7 duplicates (observed: 2/8 unique
        seeds before this fix). The subprocess path is immune because the reseed happens
        in a child process. Snapshot and restore around the call.
        """
        import random as _random
        from runner.inference import infer_predict
        from runner.msa_search import update_infer_json
        if self._runner is None:
            self._runner = self._build_runner()

        _py_state = _random.getstate()
        try:
            import numpy as _np
            _np_state = _np.random.get_state()
        except Exception:
            _np, _np_state = None, None
        try:
            import torch as _torch
            _torch_state = _torch.random.get_rng_state()
            _cuda_state = (_torch.cuda.get_rng_state_all()
                           if _torch.cuda.is_available() else None)
        except Exception:
            _torch, _torch_state, _cuda_state = None, None, None

        configs = self._runner.configs
        # NOTE: do NOT reassign dump_dir here — the runner's dumper captured it at
        # construction, so changing it now would only desync the path we glob.
        # v2 changed the return type: update_infer_json -> Tuple[str, bool]
        # (runner/msa_search.py), where 0.5.x returned just the json path. Assigning the
        # tuple straight through raised "expected str, bytes or os.PathLike, not tuple".
        _uij = update_infer_json(str(jf), out_dir=str(wd), use_msa=(use_msa == "true"))
        configs["input_json_path"] = _uij[0] if isinstance(_uij, tuple) else _uij
        try:
            infer_predict(self._runner, configs)
        finally:
            # restore the caller's RNG streams — see the docstring
            _random.setstate(_py_state)
            if _np is not None and _np_state is not None:
                _np.random.set_state(_np_state)
            if _torch is not None and _torch_state is not None:
                _torch.random.set_rng_state(_torch_state)
                if _cuda_state is not None:
                    _torch.cuda.set_rng_state_all(_cuda_state)

    # ------------------------------------------------------------------
    def initialize(self) -> None:
        """External CLI — nothing to load, just verify the binary is there."""
        if self.in_process:
            # In-process determinism needs CUBLAS_WORKSPACE_CONFIG set before this
            # interpreter created its CUDA context — we cannot set it retroactively.
            if self.deterministic and not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
                raise RuntimeError(
                    "deterministic=True in-process requires CUBLAS_WORKSPACE_CONFIG to be "
                    "set BEFORE the process starts (cuBLAS reads it at CUDA-context "
                    "creation). Relaunch with:\n"
                    "    CUBLAS_WORKSPACE_CONFIG=:4096:8 python ...\n"
                    "or pass in_process=False to use the subprocess path, which sets it "
                    "for the child automatically.")
        elif self.full_data:
            if not Path(self.python).exists():
                raise FileNotFoundError(
                    f"protenix python not found at {self.python}. Set PROTENIX_PYTHON, "
                    f"or pass full_data=False to fall back to the plain CLI (no ipSAE).")
        elif not Path(self.binary).exists():
            raise FileNotFoundError(
                f"protenix binary not found at {self.binary}. Set PROTENIX_BIN "
                f"(env `.conda/envs/protenix` or /ssd/yehlin/envs/protenix).")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._initialized = True
        if self.in_process:
            how = "in-process (warm weights)"
        else:
            how = f"driver {Path(_DRIVER).name}" if self.full_data else f"cli {Path(self.binary).name}"
        print(f"✅ ProtenixFolder ready ({how}, step={self.step}, "
              f"use_msa={self.use_msa}, ipSAE={'on' if self.full_data else 'off'})")

    # ------------------------------------------------------------------
    def _to_protenix_json(self, chains: List[ChainSpec], name: str) -> List[Dict[str, Any]]:
        """Translate the pipeline's [seq, chain_id, entity_type, opts] chain list into
        Protenix's `sequences` schema. Chain A (index 0) is always the binder."""
        seqs: List[Dict[str, Any]] = []
        for idx, (seq, _chain_id, etype, opts) in enumerate(chains):
            etype = (etype or "protein").lower()
            if etype == "protein":
                entry: Dict[str, Any] = {"sequence": seq, "count": 1}
                msa_dir = self.precomputed_msa_dirs.get(idx)
                if msa_dir:
                    # schema per protenix/web_service/colab_request_parser.py:203
                    entry["msa"] = {"precomputed_msa_dir": str(msa_dir),
                                    "pairing_db": self.pairing_db,
                                    "pairing_db_fpath": None,
                                    "non_pairing_db_fpath": None,
                                    "search_too": None,
                                    "msa_save_dir": None}
                seqs.append({"proteinChain": entry})
            elif etype == "ligand":
                smiles = (opts or {}).get("smiles")
                # SMILES go through verbatim; bare CCD codes need the CCD_ prefix.
                seqs.append({"ligand": {"ligand": smiles if smiles else f"CCD_{seq}", "count": 1}})
            elif etype in ("dna", "rna"):
                key = "dnaSequence" if etype == "dna" else "rnaSequence"
                seqs.append({key: {"sequence": seq, "count": 1}})
            else:
                raise ValueError(f"protenix: unsupported entity type {etype!r}")
        return [{"sequences": seqs, "name": name}]

    # ------------------------------------------------------------------
    def fold(self, chains: List[ChainSpec], seed: Optional[int] = None,
             **_ignored) -> ProtenixResult:
        """Fold binder(chain A) + partners. Returns a ProtenixResult (never raises on
        a failed prediction — callers check `.ok` / get zeroed metrics)."""
        if not self._initialized:
            self.initialize()
        # one-time target MSA search, then every later fold reuses it (zero network calls)
        if self.use_msa and not self.precomputed_msa_dirs and self.in_process:
            self.prepare_target_msa(chains)

        self._fold_i += 1
        seed = self.seed if seed is None else seed
        name = f"ptx{self._fold_i:05d}"
        wd = self.work_dir / name
        wd.mkdir(parents=True, exist_ok=True)

        # Stub the binder (chain 0) so need_msa_search() is False for every protein chain
        # and no request is issued. Applies whether or not a target MSA was cached — with
        # a ligand/DNA/RNA target there is nothing to cache, and without this protenix
        # would search the binder itself.
        if (self.use_msa and self.stub_binder_msa
                and 0 not in self.precomputed_msa_dirs
                and str(chains[0][2] or "protein").lower() == "protein"):
            self.precomputed_msa_dirs[0] = self.write_single_seq_msa_dir(
                chains[0][0], wd / "binder_msa")

        jf = wd / f"{name}.json"
        with open(jf, "w") as f:
            json.dump(self._to_protenix_json(chains, name), f)

        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": str(self.gpu_id),
                    "PROTENIX_HOME": self.home,
                    "PROTENIX_ROOT_DIR": PROTENIX_ROOT_DIR,
                    "HF_HOME": f"{PROTENIX_ROOT_DIR}/hf",
                    "TORCH_HOME": f"{PROTENIX_ROOT_DIR}/torch"})
        if self.deterministic:
            # must be present in the child's env before it creates a CUDA context
            env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # use_msa=true → mmseqs-search each chain. Targets get a real MSA; a de-novo
        # binder finds ~no homologs (effectively single-sequence, which is correct).
        # With no partner chain at all (apo fold) skip the MSA entirely.
        has_partner = len(chains) > 1
        use_msa = "true" if (self.use_msa and has_partner) else "false"
        if self.full_data:
            # driver honours --step/--cycle and dumps the PAE (see _protenix_run.py)
            cmd = [self.python, _DRIVER, "--input", str(jf), "--out_dir", str(wd),
                   "--seeds", str(seed), "--sample", "1", "--use_msa", use_msa,
                   "--step", str(self.step), "--full_data", "true",
                   "--model_name", self.model_name, "--dtype", self.dtype,
                   "--use_rna_msa", "true" if self.use_rna_msa else "false"]
            if self.cycle:
                cmd += ["--cycle", str(self.cycle)]
            if self.deterministic:
                cmd += ["--deterministic", "true"]
        else:
            # NOTE: with --use_default_params true the CLI *overrides* step/cycle
            # (200/10 for the base model), so --step here is advisory only.
            # protenix 2.0.0 renamed the subcommand: `predict` is registered as "pred"
            # (runner/batch_inference.py: protenix_cli.add_command(predict, name="pred")),
            # so the old `protenix predict` no longer resolves. It also promoted
            # --need_atom_confidence to a first-class CLI flag, which is what our driver
            # existed to set — on v2 the plain CLI can dump the PAE itself.
            sub = "pred" if self._cli_has_pred() else "predict"
            cmd = [self.binary, sub, "--input", str(jf), "--out_dir", str(wd),
                   "--seeds", str(seed), "--sample", "1", "--use_msa", use_msa,
                   "--use_default_params", "true", "--step", str(self.step),
                   "--model_name", self.model_name]
            if self.full_data and self._cli_has_pred():
                # click option is type=bool, so it takes a VALUE, not a bare flag
                cmd += ["--need_atom_confidence", "true"]
            if self.cycle:
                cmd += ["--cycle", str(self.cycle)]
        if self.in_process:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(self.gpu_id))
            os.environ.setdefault("PROTENIX_HOME", self.home)
            # keep weights off the root volume (see PROTENIX_ROOT_DIR above)
            os.environ.setdefault("PROTENIX_ROOT_DIR", PROTENIX_ROOT_DIR)
            os.environ.setdefault("HF_HOME", f"{PROTENIX_ROOT_DIR}/hf")
            os.environ.setdefault("TORCH_HOME", f"{PROTENIX_ROOT_DIR}/torch")
            try:
                self._fold_in_process(jf, wd, use_msa)
            except Exception as e:
                print(f"  ⚠️  protenix in-process fold failed ({e}); "
                      f"falling back to subprocess for this fold")
                self.in_process = False
                sink = None if self.verbose else subprocess.DEVNULL
                subprocess.run(cmd, env=env, stdout=sink, stderr=sink,
                               timeout=self.timeout, check=False)
        else:
            sink = None if self.verbose else subprocess.DEVNULL
            try:
                subprocess.run(cmd, env=env, stdout=sink, stderr=sink,
                               timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired:
                print(f"  ⚠️  protenix timed out after {self.timeout}s ({name})")
                return ProtenixResult(None, None, max(len(chains) - 1, 1))

        # Output root differs by mode: the subprocess path is given `--out_dir wd` so it
        # writes wd/<name>/seed_*/..., whereas the in-process runner has its dump_dir baked
        # in at construction (runner/inference.py::init_basics reads configs.dump_dir once),
        # so it writes self.work_dir/<name>/seed_*/... .
        out_root = self.work_dir if self.in_process else wd
        # v0.5 wrote  <name>/seed_<n>/predictions/<name>_seed_<n>_summary_confidence_...
        # v2   writes <name>/seed_<n>/predictions/<name>_summary_confidence_...
        # (runner/dumper.py dropped the seed_ prefix). Recurse so either layout matches.
        def _find(pat):
            return sorted(out_root.glob(f"{name}/**/{pat}")) or sorted(out_root.glob(f"**/{name}*/**/{pat}"))
        cif = _find("*sample_0.cif")
        conf = _find("*summary_confidence*.json")
        full = _find("*full_data_sample_0.json")
        if not cif or not conf:
            print(f"  ⚠️  protenix produced no output for {name} (see {out_root})")
            return ProtenixResult(None, None, max(len(chains) - 1, 1))
        if self.full_data and not full:
            print(f"  ⚠️  protenix wrote no full_data json for {name} — ipSAE unavailable")
        return ProtenixResult(str(cif[0]), json.load(open(conf[0])),
                              max(len(chains) - 1, 1),
                              full_data_path=str(full[0]) if full else None)

    # ------------------------------------------------------------------
    @staticmethod
    def save(result: ProtenixResult, filename) -> Path:
        """Copy the predicted cif to where the pipeline wants it."""
        out = Path(filename)
        out.parent.mkdir(parents=True, exist_ok=True)
        if result.ok:
            shutil.copy2(result.cif_path, out)
        return out

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def prepare_target_msa(self, chains: List[ChainSpec]) -> Dict[int, str]:
        """Search each TARGET protein chain's MSA once, then reuse it for every fold.

        Without this, protenix re-runs the mmseqs search on every fold — `inference_jsons`
        calls `update_infer_json` per input json — which measured **747 s per fold** versus
        **100 s** with a cached MSA (identical quality: complex pLDDT 0.715 vs 0.716). For a
        136-fold design run that is 28 h versus 4 h.

        Chain 0 (the binder) is deliberately NOT searched: a de-novo binder has no homologs
        (its search returned a 73-byte a3m) and single-sequence is the correct treatment.
        It gets a stub instead, so `need_msa_search` is False for every chain and the fold
        issues zero network requests.

        Requires the protenix interpreter (uses runner.msa_search); a no-op otherwise.
        """
        if not self.use_msa or self.precomputed_msa_dirs:
            return self.precomputed_msa_dirs
        targets = [(i, c[0]) for i, c in enumerate(chains)
                   if i > 0 and str(c[2] or "protein").lower() == "protein"]
        if not targets:
            return self.precomputed_msa_dirs
        try:
            from runner.msa_search import msa_search
        except Exception as e:
            print(f"  ⚠️  MSA pre-search unavailable ({e}); protenix will search per fold")
            return self.precomputed_msa_dirs

        cache_root = self.work_dir / "msa_cache"
        cache_root.mkdir(parents=True, exist_ok=True)
        seqs = [t[1] for t in targets]
        print(f"[protenix] pre-searching MSA for {len(seqs)} target chain(s) — once, "
              f"then reused for every fold")
        try:
            subdirs = msa_search(seqs, str(cache_root))
        except Exception as e:
            print(f"  ⚠️  MSA pre-search failed ({e}); falling back to per-fold search")
            return self.precomputed_msa_dirs
        for (idx, _seq), sub in zip(targets, subdirs):
            self.precomputed_msa_dirs[idx] = str(sub)
            print(f"    chain {idx}: {sub}")
        return self.precomputed_msa_dirs

    # ------------------------------------------------------------------
    def fold_batch(self, chains_list: List[List[ChainSpec]],
                   seed: Optional[int] = None) -> List[ProtenixResult]:
        """Fold many complexes in ONE process, loading weights once.

        Unlike the other ProteinHunter backends, protenix has no importable in-process
        model — every `fold()` is a fresh subprocess, so it pays the full weight load each
        time (boltz keeps `self.boltz_model`, af3 keeps one `ModelRunner`, esmfold2 keeps
        one folder). Protenix's own `inference_jsons` builds the runner **once** and then
        loops over every json in the input directory
        (runner/batch_inference.py:236-244), so writing N inputs into one directory and
        making a single invocation amortises the cold start across N folds.

        Use it wherever the folds are independent:
          * cross-validation (Stage 3) — 800 folds per validator, all independent;
          * the MPNN samples inside one design cycle.
        It cannot help across cycles of one design, which are inherently sequential
        (fold -> redesign -> fold).

        Returns results in the same order as `chains_list`; a failed entry comes back as a
        ProtenixResult with `ok == False` rather than raising.
        """
        if not self._initialized:
            self.initialize()
        if not chains_list:
            return []
        seed = self.seed if seed is None else seed

        batch_id = f"batch{self._fold_i + 1:05d}"
        wd = self.work_dir / batch_id
        in_dir = wd / "inputs"
        in_dir.mkdir(parents=True, exist_ok=True)

        names = []
        for k, chains in enumerate(chains_list):
            self._fold_i += 1
            name = f"ptx{self._fold_i:05d}"
            names.append(name)
            # stub the binder MSA so a cached-target batch makes no network calls
            if (self.use_msa and self.stub_binder_msa
                    and 0 not in self.precomputed_msa_dirs
                    and str(chains[0][2] or "protein").lower() == "protein"):
                self.precomputed_msa_dirs[0] = self.write_single_seq_msa_dir(
                    chains[0][0], wd / "binder_msa")
            with open(in_dir / f"{name}.json", "w") as f:
                json.dump(self._to_protenix_json(chains, name), f)

        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": str(self.gpu_id),
                    "PROTENIX_HOME": self.home,
                    "PROTENIX_ROOT_DIR": PROTENIX_ROOT_DIR,
                    "HF_HOME": f"{PROTENIX_ROOT_DIR}/hf",
                    "TORCH_HOME": f"{PROTENIX_ROOT_DIR}/torch"})
        has_partner = any(len(c) > 1 for c in chains_list)
        use_msa = "true" if (self.use_msa and has_partner) else "false"
        if self.full_data:
            cmd = [self.python, _DRIVER, "--input", str(in_dir), "--out_dir", str(wd),
                   "--seeds", str(seed), "--sample", "1", "--use_msa", use_msa,
                   "--step", str(self.step), "--full_data", "true",
                   "--model_name", self.model_name, "--dtype", self.dtype,
                   "--use_rna_msa", "true" if self.use_rna_msa else "false"]
            if self.cycle:
                cmd += ["--cycle", str(self.cycle)]
        else:
            cmd = [self.binary, "predict", "--input", str(in_dir), "--out_dir", str(wd),
                   "--seeds", str(seed), "--sample", "1", "--use_msa", use_msa,
                   "--use_default_params", "true", "--step", str(self.step)]
        sink = None if self.verbose else subprocess.DEVNULL
        try:
            subprocess.run(cmd, env=env, stdout=sink, stderr=sink,
                           timeout=self.timeout, check=False)
        except subprocess.TimeoutExpired:
            print(f"  ⚠️  protenix batch timed out after {self.timeout}s ({batch_id})")
            return [ProtenixResult(None, None, max(len(c) - 1, 1)) for c in chains_list]

        out = []
        for name, chains in zip(names, chains_list):
            cif = sorted(wd.glob(f"{name}/**/*sample_0.cif"))
            conf = sorted(wd.glob(f"{name}/**/*summary_confidence*.json"))
            full = sorted(wd.glob(f"{name}/**/*full_data_sample_0.json"))
            if not cif or not conf:
                print(f"  ⚠️  protenix batch: no output for {name}")
                out.append(ProtenixResult(None, None, max(len(chains) - 1, 1)))
                continue
            out.append(ProtenixResult(str(cif[0]), json.load(open(conf[0])),
                                      max(len(chains) - 1, 1),
                                      full_data_path=str(full[0]) if full else None))
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def write_single_seq_msa_dir(sequence: str, out_dir) -> str:
        """Write a single-sequence 'precomputed MSA' dir for one chain.

        Protenix decides whether to hit api.colabfold.com with
        ``need_msa_search`` (runner/msa_search.py): it searches if **any** proteinChain
        lacks an ``msa`` block. So a cached target alone does not stop the network call —
        the de-novo binder chain still triggers a search that returns essentially nothing
        (measured: a 73-byte a3m, i.e. the query and no homologs, for ~640 s of wall
        clock). Giving the binder this stub makes the fold issue **zero** MSA requests and
        keeps it genuinely single-sequence, which is the correct treatment for a de-novo
        binder anyway.

        Format per protenix/web_service/colab_request_parser.py:308-313.
        """
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        body = f">query\n{sequence}\n"
        for fname in ("pairing.a3m", "non_pairing.a3m"):
            (d / fname).write_text(body)
        return str(d)

    @staticmethod
    def find_msa_dirs(fold_work_dir) -> Dict[str, str]:
        """Map {chain_sequence -> precomputed_msa_dir} from a completed fold's work dir.

        Protenix writes its search output to ``<name>/msa_res*/<i>/{pairing,non_pairing}.a3m``
        where ``<i>`` indexes the chain sequences **sorted alphabetically**
        (runner/msa_search.py::update_seq_msa sorts before searching). Use this to harvest
        a target's MSA once and reuse it for every later fold of that target — the shared
        MSA cache in breakdown W0.6.
        """
        out: Dict[str, str] = {}
        base = Path(fold_work_dir)
        for sub in sorted(base.glob("**/msa_res*/*/")):
            if not (sub / "pairing.a3m").exists():
                continue
            first = (sub / "pairing.a3m").read_text().splitlines()
            if len(first) >= 2:
                out[first[1].strip()] = str(sub)
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _ipsae_from_full_data(full_data_path: str, pae_cutoff: float = 10.0):
        """Compute ipSAE + interface PAE from Protenix's full_data json.

        Uses the SAME scorer as the other backends (`esmfold2_ph.model_utils.ipSAE`,
        numerically identical to `af3_ph.metrics.ipSAE` / `boltz_ph.pipeline.ipSAE`),
        so the protenix column is comparable to theirs rather than a private variant
        (all three verified numerically identical on a real Protenix PAE).

        The two inputs it needs map onto Protenix's full_data as:
            token_pair_pae [N_tok, N_tok] -> full_pae  (unsqueezed to [1, T, T])
            token_asym_id  [N_tok]        -> asym_ids  (per-token chain index)

        Returns (ipsae, ipsae_min, ipsae_max, ipsae_mean, i_pae) or all-None.
        Binder is chain 0, so the reported value is the max over binder<->partner pairs,
        matching `extract_result_metrics` in esmfold2_ph/model_utils.py.
        """
        try:
            import numpy as np
            # esmfold2_ph.model_utils.ipSAE is numpy-only and is the exact scorer the
            # shared pipeline already uses. Verified numerically identical to
            # af3_ph.metrics.ipSAE and boltz_ph.pipeline.ipSAE (which are byte-identical
            # to each other) on a real Protenix PAE: min/max/mean agree to <1e-12.
            # Preferred because af3_ph.metrics imports pyrosetta at module level, which
            # is absent from the Protenix env.
            from esmfold2_ph.model_utils import ipSAE
        except Exception:
            try:
                from af3_ph.metrics import ipSAE  # noqa: F811
                import numpy as np  # noqa: F811
            except Exception as e:
                print(f"  ⚠️  ipSAE unavailable ({e})")
                return (None,) * 5

        try:
            with open(full_data_path) as fh:
                fd = json.load(fh)
            pae = np.asarray(fd["token_pair_pae"], dtype=float)
            asym = np.asarray(fd["token_asym_id"]).astype(int).squeeze()
            if pae.ndim == 3:          # already [S, T, T]
                full_pae = pae
            else:                      # [T, T] -> one sample
                full_pae = pae[None, ...]
            n = min(len(asym), full_pae.shape[-1])
            i_min, i_max, i_mean = ipSAE(num_tokens=n, asym_ids=asym, full_pae=full_pae)

            uniq = np.unique(asym[:n])
            if len(uniq) < 2:
                return (None,) * 5
            mins = [float(i_min[0, 0, k]) for k in range(1, len(uniq))]
            maxs = [float(i_max[0, 0, k]) for k in range(1, len(uniq))]
            means = [float(i_mean[0, 0, k]) for k in range(1, len(uniq))]
            ipsae = float(np.max(mins)) if mins else None

            # interface PAE: mean of the binder<->partner off-diagonal blocks, the
            # lowest value over partners (tightest interface)
            i_pae = None
            b = asym[:n] == uniq[0]
            pae0 = full_pae[0, :n, :n]
            cand = []
            for k in range(1, len(uniq)):
                t = asym[:n] == uniq[k]
                if b.any() and t.any():
                    cand.append(float(np.mean([pae0[np.ix_(b, t)].mean(),
                                               pae0[np.ix_(t, b)].mean()])))
            if cand:
                i_pae = float(min(cand))
            return (ipsae, ipsae, float(np.max(maxs)) if maxs else None,
                    float(np.max(means)) if means else None, i_pae)
        except Exception as e:
            print(f"  ⚠️  ipSAE calc failed: {e}")
            return (None,) * 5

    @classmethod
    def extract_metrics(cls, result: "ProtenixResult",
                        keep_full_data: bool = False) -> Dict[str, Optional[float]]:
        """Parse Protenix's summary_confidence into the unified metric dict.

        Verified against a real run's JSON, whose schema has three traps:

        * top-level ``plddt`` is on a **0-100** scale while ``chain_plddt`` /
          ``chain_pair_plddt`` are **0-1**. Everything else in ProteinHunter is 0-1
          (thresholds default to 0.8), so the complex pLDDT is normalised here.
          (54.0/100 == chain_pair_plddt[0][1] == 0.54 in the reference run.)
        * chain 0 is the binder, chain 1 the first partner: ``iptm`` is taken from the
          ``chain_pair_iptm`` off-diagonal, not the global mean, so it matches what the
          other backends report. For a 2-chain complex the two coincide.
        * the *summary* json carries no PAE -- only ``chain_pair_gpde`` (predicted
          *distance* error), which is reported under its own name rather than
          mislabelled as ipAE. The real PAE comes from the ``full_data`` json that
          ``_protenix_run.py`` enables, from which ipSAE and interface ipAE are computed
          with the same scorer af3/boltz use. Falls back to None if that file is absent
          (``full_data=False``).
        """
        blank = {"plddt": 0.0, "binder_plddt": None, "iplddt": None, "ptm": None,
                 "iptm": 0.0, "iptm_global": None, "ipsae": None, "ipsae_min": None,
                 "ipsae_max": None, "ipsae_mean": None, "i_pae": None,
                 "i_gpde": None, "ranking_score": None, "has_clash": None}
        if not result.ok:
            return blank
        d = result.confidence

        def _pair(key):
            m = d.get(key)
            if m and len(m) > 1 and len(m[0]) > 1:
                return float(m[0][1])
            return None

        # complex pLDDT, normalised to 0-1
        plddt = d.get("plddt")
        complex_plddt = _pair("chain_pair_plddt")
        if complex_plddt is None and plddt is not None:
            complex_plddt = float(plddt) / 100.0 if float(plddt) > 1.0 else float(plddt)
        complex_plddt = float(complex_plddt or 0.0)

        chain_plddt = d.get("chain_plddt") or []
        binder_plddt = float(chain_plddt[0]) if chain_plddt else None
        if binder_plddt is not None and binder_plddt > 1.0:
            binder_plddt /= 100.0

        iptm_global = float(d.get("iptm", 0.0) or 0.0)
        iptm = _pair("chain_pair_iptm")
        if iptm is None:
            iptm = iptm_global

        # ipSAE + interface ipAE from the full PAE matrix, when the driver dumped it
        ipsae = ipsae_min = ipsae_max = ipsae_mean = i_pae = None
        if result.full_data_path and Path(result.full_data_path).exists():
            (ipsae, ipsae_min, ipsae_max,
             ipsae_mean, i_pae) = cls._ipsae_from_full_data(result.full_data_path)
            if not keep_full_data:
                # these are T x T matrices; 4000 folds would be GBs
                try:
                    os.remove(result.full_data_path)
                except OSError:
                    pass

        return {"plddt": complex_plddt,
                "binder_plddt": binder_plddt,
                # interface pLDDT is structure-derived, not in Protenix's summary; the
                # shared pipeline fills it via esmfold2_ph.model_utils.interface_plddt.
                "iplddt": None,
                "ptm": float(d.get("ptm", 0.0) or 0.0),
                "iptm": float(iptm),
                "iptm_global": iptm_global,
                "ipsae": ipsae, "ipsae_min": ipsae_min,
                "ipsae_max": ipsae_max, "ipsae_mean": ipsae_mean,
                "i_pae": i_pae,
                "i_gpde": _pair("chain_pair_gpde"),
                "ranking_score": _to_float(d.get("ranking_score")),
                "has_clash": d.get("has_clash")}

    # ------------------------------------------------------------------
    def cleanup(self) -> None:
        """Nothing is resident — the model lives in a separate CLI process."""
        return None
