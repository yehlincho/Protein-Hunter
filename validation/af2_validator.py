"""
AlphaFold2 (ColabFold) Validator for cross-validation.

Evaluates protein designs using AlphaFold2 multimer via ColabFold.
AF2 weights are freely available — no special license required, unlike AF3.

Approach adapted from Proteina-Complexa:
    https://github.com/NVIDIA-BioNeMo/Proteina-Complexa

Speed: all designs are sent to a SINGLE colabfold_batch subprocess for complex
prediction and another for apo prediction.  JAX JIT compiles once per batch
instead of once per design — bringing per-design wall time from ~5-6 min down
to ~1-2 min for N>=3 designs.

ColabFold must be installed. Default path:
    /home/jupyter-yehlin/localcolabfold/colabfold-conda/bin/colabfold_batch
Override via env var: COLABFOLD_BATCH
"""

import gc
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np

from validation.base import (
    BaseValidator,
    ValidationInput,
    ValidationResult,
    calculate_radius_of_gyration,
)

_DEFAULT_COLABFOLD = (
    "/home/jupyter-yehlin/localcolabfold/colabfold-conda/bin/colabfold_batch"
)

logger = logging.getLogger(__name__)


class AF2Validator(BaseValidator):
    """
    Validate protein designs using AlphaFold2 multimer (ColabFold).

    Runs colabfold_batch in single-sequence mode (no MSA server) for speed.
    Parses iPTM, pTM, and per-residue pLDDT from ColabFold JSON output.

    Batch mode (default): all designs are folded in a single ColabFold subprocess
    so JAX JIT compilation happens only once per batch (~3-5x faster vs per-design).
    """

    def __init__(
        self,
        output_dir: str,
        device: str = "cuda:0",
        colabfold_bin: Optional[str] = None,
        af_params_dir: str = "/home/jupyter-yehlin/localcolabfold/colabfold",
        use_multimer: bool = True,
        target_chain: str = "B",
        num_recycles: int = 3,
        num_models: int = 1,
        msa_mode: str = "mmseqs",
        msa_binder: bool = False,
        binder_type: str = "protein",
        include_rosetta_metrics: bool = False,
    ):
        if binder_type not in ("protein", "antibody"):
            raise NotImplementedError("This validator supports protein binders only; use AF3, Boltz, or ESMFold2 for DNA/RNA.")
        super().__init__(output_dir=output_dir, device=device)
        self.colabfold_bin = colabfold_bin or os.environ.get(
            "COLABFOLD_BATCH", _DEFAULT_COLABFOLD
        )
        self.num_recycles = num_recycles
        # colabdesign data_dir: the directory CONTAINING params/params_model_*.npz
        self.af_params_dir = af_params_dir
        self.use_multimer = use_multimer
        self.target_chain = target_chain
        self.num_models = num_models
        # single → single_sequence (no MMseqs2), mmseqs → mmseqs2_uniref_env
        self.msa_mode = (
            "single_sequence"
            if msa_mode in ("single", "single_sequence")
            else "mmseqs2_uniref_env"
        )
        # ColabFold MSAs EVERY chain in the FASTA, binder included, so --msa-binder is
        # already satisfied whenever msa_mode != single. It cannot be satisfied in
        # single-sequence mode, and an antibody scored single-sequence reads as a
        # failed binder — so refuse that combination instead of returning a bad number.
        self.msa_binder = msa_binder
        if msa_binder and self.msa_mode == "single_sequence":
            raise ValueError(
                "AF2Validator: --msa-binder requires an MSA mode. ColabFold MSAs all "
                "chains (binder included) only when --msa-mode is 'mmseqs'; with "
                "'single' the antibody binder would be scored single-sequence. "
                "Re-run with --msa-mode mmseqs."
            )
        self.include_rosetta_metrics = include_rosetta_metrics

        log_file = Path(output_dir) / "af2_validation.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        self._logger = logging.getLogger(f"af2_validator_{id(self)}")
        self._logger.addHandler(fh)
        self._logger.setLevel(logging.INFO)
        self._logger.info(f"Initialized af2 validator. Log file: {log_file}")

        # Warm colabdesign models, keyed on (target_pdb, binder_len). See initialize().
        self._cd_models = {}
        self._cd_available = None

        if not Path(self.colabfold_bin).exists():
            raise FileNotFoundError(
                f"colabfold_batch not found at {self.colabfold_bin}. "
                "Set COLABFOLD_BATCH env var or install ColabFold."
            )

        gpu_id = int(device.split(":")[-1]) if ":" in device else 0
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu_id))
        self._logger.info(f"Using GPU {gpu_id} for ColabFold")

        # Persist XLA compilation cache to disk (Proteina-Complexa approach).
        # After the first run, subsequent colabfold_batch calls load compiled kernels
        # from disk (~5s) instead of recompiling from scratch (~2 min per shape).
        xla_cache = os.environ.get(
            "COLABFOLD_CACHE",
            str(Path.home() / ".cache" / "colabfold_xla"),
        )
        os.makedirs(xla_cache, exist_ok=True)
        os.environ["XDG_CACHE_HOME"] = xla_cache
        self._logger.info(f"XLA cache: {xla_cache}")

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _build_cmd(self, input_path: Path, out_dir: Path) -> List[str]:
        """input_path can be a FASTA file or a directory of FASTA files."""
        return [
            self.colabfold_bin,
            str(input_path),
            str(out_dir),
            "--msa-mode", self.msa_mode,
            "--model-type", "alphafold2_multimer_v3",
            "--num-recycle", str(self.num_recycles),
            "--num-models", str(self.num_models),
            "--rank", "iptm",
            "--overwrite-existing-results",
        ]

    def _run_colabfold_dir(self, input_path: Path, out_dir: Path) -> bool:
        """Run colabfold_batch on a FASTA file or directory of FASTAs. Returns True on success."""
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = self._build_cmd(input_path, out_dir)
        self._logger.info(f"ColabFold cmd: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            self._logger.error(f"ColabFold failed:\n{result.stderr[-3000:]}")
            return False
        return True

    def _run_colabfold(
        self, fasta_path: Path, out_dir: Path, jobname: str
    ) -> Optional[Dict[str, Any]]:
        """Run colabfold_batch on a single-sequence FASTA and return parsed JSON scores."""
        if not self._run_colabfold_dir(fasta_path, out_dir):
            return None
        json_files = sorted(out_dir.glob("*scores_rank_001*.json"))
        if not json_files:
            self._logger.error(f"No score JSON found for {jobname} in {out_dir}")
            return None
        with open(json_files[0]) as f:
            return json.load(f)

    def _parse_scores(
        self, scores: Dict[str, Any], chain_lengths: List[int]
    ) -> Dict[str, Optional[float]]:
        """Extract iPTM, pLDDT, and binder pLDDT from ColabFold scores JSON."""
        # The warm colabdesign path already returns scalars on a 0-1 scale, so it
        # bypasses the per-residue normalisation below. colabdesign reports one
        # complex pLDDT rather than a per-residue array, so binder pLDDT is not
        # separable there -- both fields carry the complex value.
        if scores.get("_warm"):
            return {"iptm": scores.get("iptm"), "ptm": scores.get("ptm"),
                    "complex_plddt": scores.get("plddt"),
                    "binder_plddt": scores.get("plddt")}

        iptm = scores.get("iptm")
        ptm = scores.get("ptm")

        plddt_list = scores.get("plddt", [])
        if plddt_list:
            # pLDDT is 0-100 in ColabFold output → normalise to 0-1
            plddt_arr = np.array(plddt_list, dtype=float) / 100.0
            complex_plddt = float(np.mean(plddt_arr))
            binder_len = chain_lengths[0] if chain_lengths else len(plddt_arr)
            binder_plddt = float(np.mean(plddt_arr[:binder_len]))
        else:
            complex_plddt = binder_plddt = None

        return {
            "iptm": float(iptm) if iptm is not None else None,
            "ptm": float(ptm) if ptm is not None else None,
            "complex_plddt": complex_plddt,
            "binder_plddt": binder_plddt,
        }

    # ------------------------------------------------------------------
    # Single-design path (fallback / direct use from run_validation.py)
    # ------------------------------------------------------------------

    def validate_single(
        self,
        binder_id: str,
        binder_seq: str,
        target_seq: Optional[str],
        original_structure_path: Optional[str] = None,
        ligand_smiles: Optional[str] = None,
        ligand_ccd: Optional[str] = None,
        **kwargs,
    ) -> ValidationResult:
        out_dir = Path(self.output_dir) / "runs" / binder_id
        out_dir.mkdir(parents=True, exist_ok=True)

        if target_seq:
            complex_seq = f"{binder_seq}:{target_seq}"
            chain_lengths = [len(binder_seq), len(target_seq)]
        else:
            complex_seq = binder_seq
            chain_lengths = [len(binder_seq)]

        fasta_path = out_dir / f"{binder_id}_complex.fasta"
        fasta_path.write_text(f">{binder_id}\n{complex_seq}\n")

        print(f"\n[AF2] Validating: {binder_id}")
        print(f"  Binder: {len(binder_seq)} aa  Target: {len(target_seq) if target_seq else 0} aa  MSA: {self.msa_mode}")

        complex_dir = out_dir / "complex"

        # Warm path: one in-process colabdesign model per (target, binder_len),
        # reused across designs. Needs a target STRUCTURE, which colabfold_batch
        # does not -- so this only engages when the design's own structure is
        # available. Falls back to the subprocess otherwise.
        scores = None
        self.initialize()
        if self._cd_available and original_structure_path and Path(original_structure_path).exists():
            try:
                scores = self._predict_warm(binder_id, binder_seq,
                                            original_structure_path, complex_dir)
            except Exception as e:
                self._logger.warning("warm AF2 failed for %s (%s); falling back to "
                                     "colabfold_batch", binder_id, e)
                scores = None
        if scores is None:
            scores = self._run_colabfold(fasta_path, complex_dir, binder_id)
        if scores is None:
            return ValidationResult(
                binder_id=binder_id,
                binder_sequence=binder_seq,
                iptm=None, plddt=None, ipsae=None,
            )

        parsed = self._parse_scores(scores, chain_lengths)
        iptm = parsed["iptm"]
        plddt = parsed["binder_plddt"] or parsed["complex_plddt"]
        print(f"  iPTM={iptm:.3f} pLDDT={plddt:.3f}" if iptm and plddt else "  score extraction failed")

        top_pdb_files = sorted(complex_dir.glob("*rank_001*.pdb"))
        top_pdb = top_pdb_files[0] if top_pdb_files else None
        structure_path_str = None
        if top_pdb:
            dest = Path(self.output_dir) / f"{binder_id}_af2.pdb"
            shutil.copy(top_pdb, dest)
            structure_path_str = str(dest)

        binder_rg = None
        if structure_path_str:
            try:
                binder_rg = calculate_radius_of_gyration(structure_path_str, chain_id="A")
                if binder_rg is not None:
                    print(f"  Rg={binder_rg:.2f}Å")
            except Exception as e:
                self._logger.warning(f"Rg failed for {binder_id}: {e}")

        binder_apo_rmsd = None
        if target_seq:
            try:
                apo_fasta = out_dir / f"{binder_id}_apo.fasta"
                apo_fasta.write_text(f">{binder_id}_apo\n{binder_seq}\n")
                apo_dir = out_dir / "apo"
                apo_scores = self._run_colabfold(apo_fasta, apo_dir, f"{binder_id}_apo")
                if apo_scores is not None:
                    apo_pdb_files = sorted(apo_dir.glob("*rank_001*.pdb"))
                    if apo_pdb_files and top_pdb:
                        from utils.metrics import get_CA_and_sequence, np_rmsd
                        holo_coords, _ = get_CA_and_sequence(str(top_pdb), chain_id="A")
                        apo_coords, _ = get_CA_and_sequence(str(apo_pdb_files[0]), chain_id="A")
                        if (holo_coords is not None and apo_coords is not None
                                and len(holo_coords) == len(apo_coords)):
                            binder_apo_rmsd = float(np_rmsd(holo_coords, apo_coords))
                            print(f"  apoRMSD={binder_apo_rmsd:.3f}Å")
            except Exception as e:
                self._logger.warning(f"Apo RMSD failed for {binder_id}: {e}")

        return ValidationResult(
            binder_id=binder_id,
            binder_sequence=binder_seq,
            iptm=iptm,
            plddt=plddt,
            ipsae=None,
            binder_rg=binder_rg,
            binder_apo_rmsd=binder_apo_rmsd,
            structure_path=structure_path_str,
        )

    # ------------------------------------------------------------------
    # Batch path — all N designs in 2 ColabFold calls (JAX compiles once)
    # ------------------------------------------------------------------

    def validate_batch(
        self,
        validation_input: ValidationInput,
        iptm_threshold: float = 0.6,
        plddt_threshold: float = 70.0,
        apo_rmsd_threshold: Optional[float] = None,
        **kwargs,
    ) -> List[ValidationResult]:
        """
        Fold all N binder sequences in a single colabfold_batch complex call
        and a single apo call.  JAX JIT compiles once per batch → ~3-5x faster
        than the default one-subprocess-per-design approach.
        """
        # Set up logger (mirrors base class setup)
        if self.logger is None:
            log_file = self.output_dir / f"{self.model_name}_validation.log"
            self.logger = logging.getLogger(f"{self.model_name}_validator_{id(self)}")
            self.logger.setLevel(logging.INFO)
            self.logger.handlers = []
            fh = logging.FileHandler(log_file, mode="a")
            fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            self.logger.addHandler(fh)
            ch = logging.StreamHandler()
            ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            self.logger.addHandler(ch)
            self.logger.info(f"Initialized {self.model_name} validator. Log file: {log_file}")

        binder_seqs = validation_input.binder_sequences
        binder_ids = validation_input.binder_ids
        target_seq = validation_input.target_sequence
        n = len(binder_seqs)

        self.logger.info(f"Starting batch AF2 validation of {n} sequences")
        print(f"\n[AF2] Batch mode: {n} designs → 2 ColabFold calls (JAX compiles once per call)")
        print(f"      recycles={self.num_recycles}  models={self.num_models}  MSA={self.msa_mode}")

        batch_dir = Path(self.output_dir) / "_colabfold_batch"
        batch_dir.mkdir(parents=True, exist_ok=True)

        # Short, filesystem-safe IDs for FASTA headers
        safe_ids = [f"d{i:04d}" for i in range(n)]
        id_to_info = {
            sid: (i, binder_ids[i], binder_seqs[i])
            for i, sid in enumerate(safe_ids)
        }

        # ── Complex batch — individual FASTAs in a directory (Proteina-Complexa style) ──
        complex_fasta_dir = batch_dir / "complex_fastas"
        complex_fasta_dir.mkdir(parents=True, exist_ok=True)
        for sid, (i, bid, bseq) in id_to_info.items():
            seq = f"{bseq}:{target_seq}" if target_seq else bseq
            (complex_fasta_dir / f"{sid}.fasta").write_text(f">{sid}\n{seq}\n")

        complex_out = batch_dir / "complex_out"
        print(f"\n[AF2] Folding {n} complexes in one ColabFold call (XLA cache persisted)...")
        self.logger.info(f"Batch complex: {n} sequences → {complex_out}")
        complex_ok = self._run_colabfold_dir(complex_fasta_dir, complex_out)
        if not complex_ok:
            self.logger.error("ColabFold complex batch failed entirely")

        # ── Apo batch ───────────────────────────────────────────────────
        apo_out: Optional[Path] = None
        apo_ok = False
        if target_seq:
            apo_fasta_dir = batch_dir / "apo_fastas"
            apo_fasta_dir.mkdir(parents=True, exist_ok=True)
            for sid, (i, bid, bseq) in id_to_info.items():
                (apo_fasta_dir / f"{sid}_apo.fasta").write_text(f">{sid}_apo\n{bseq}\n")
            apo_out = batch_dir / "apo_out"
            print(f"[AF2] Folding {n} apo structures in one ColabFold call...")
            self.logger.info(f"Batch apo: {n} sequences → {apo_out}")
            apo_ok = self._run_colabfold_dir(apo_fasta_dir, apo_out)
            if not apo_ok:
                self.logger.warning("ColabFold apo batch failed — apo RMSD unavailable")

        # ── Parse per-design results ────────────────────────────────────
        results: List[ValidationResult] = []
        for sid, (i, binder_id, binder_seq) in id_to_info.items():
            chain_lengths = [len(binder_seq), len(target_seq)] if target_seq else [len(binder_seq)]
            iptm = plddt = binder_rg = binder_apo_rmsd = None
            structure_path_str = None
            top_pdb_path: Optional[Path] = None

            if complex_ok:
                json_files = sorted(complex_out.glob(f"{sid}*scores_rank_001*.json"))
                if json_files:
                    with open(json_files[0]) as jf:
                        scores = json.load(jf)
                    parsed = self._parse_scores(scores, chain_lengths)
                    iptm = parsed["iptm"]
                    plddt = parsed["binder_plddt"] or parsed["complex_plddt"]

                pdb_files = sorted(complex_out.glob(f"{sid}*rank_001*.pdb"))
                if pdb_files:
                    top_pdb_path = pdb_files[0]
                    dest = Path(self.output_dir) / f"{binder_id}_af2.pdb"
                    shutil.copy(top_pdb_path, dest)
                    structure_path_str = str(dest)
                    try:
                        binder_rg = calculate_radius_of_gyration(structure_path_str, chain_id="A")
                    except Exception:
                        pass

            if apo_ok and apo_out and top_pdb_path:
                apo_pdb_files = sorted(apo_out.glob(f"{sid}_apo*rank_001*.pdb"))
                if apo_pdb_files:
                    try:
                        from utils.metrics import get_CA_and_sequence, np_rmsd
                        holo_coords, _ = get_CA_and_sequence(str(top_pdb_path), chain_id="A")
                        apo_coords, _ = get_CA_and_sequence(str(apo_pdb_files[0]), chain_id="A")
                        if (holo_coords is not None and apo_coords is not None
                                and len(holo_coords) == len(apo_coords)):
                            binder_apo_rmsd = float(np_rmsd(holo_coords, apo_coords))
                    except Exception as e:
                        self.logger.warning(f"Apo RMSD failed for {binder_id}: {e}")

            parts = [f"{binder_id}:"]
            if iptm is not None:
                parts.append(f"iPTM={iptm:.3f}")
            if plddt is not None:
                parts.append(f"pLDDT={plddt:.3f}")
            if binder_rg is not None:
                parts.append(f"Rg={binder_rg:.1f}Å")
            if binder_apo_rmsd is not None:
                parts.append(f"apoRMSD={binder_apo_rmsd:.2f}Å")
            print("  " + " ".join(parts))
            self.logger.info(" ".join(parts))

            results.append(ValidationResult(
                binder_id=binder_id,
                binder_sequence=binder_seq,
                iptm=iptm,
                plddt=plddt,
                ipsae=None,
                binder_rg=binder_rg,
                binder_apo_rmsd=binder_apo_rmsd,
                structure_path=structure_path_str,
            ))
            self._save_intermediate_results(results)

        self._save_final_results(
            results, validation_input, iptm_threshold, plddt_threshold, apo_rmsd_threshold
        )
        successful = sum(1 for r in results if r.iptm is not None)
        self.logger.info(f"Batch complete: {successful}/{n} successful")
        return results

    # ------------------------------------------------------------------
    # BaseValidator interface
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return "af2"

    def initialize(self) -> None:
        """Detect colabdesign, which gives an in-process AF2 whose weights stay warm.

        The colabfold_batch binary cannot hold weights between calls -- every
        invocation reloads params and re-JITs. colabdesign exposes the same AF2
        params as a JAX model object that can be built once and reused, which is
        how BindCraft runs prediction (functions/colabdesign_utils.py). Falls back
        to the subprocess when colabdesign or the params are unavailable.
        """
        if self._cd_available is not None:
            return
        try:
            from colabdesign import mk_afdesign_model  # noqa: F401
            self._cd_available = (Path(self.af_params_dir) / "params").exists()
            if not self._cd_available:
                logger.info("colabdesign present but AF2 params not found at %s; "
                            "using colabfold_batch", self.af_params_dir)
        except Exception as e:
            self._cd_available = False
            logger.info("colabdesign unavailable (%s); using colabfold_batch", type(e).__name__)

    def _predict_warm(self, binder_id: str, binder_seq: str,
                      target_pdb: str, out_dir: Path) -> dict:
        """Fold one design on the warm model; returns a _parse_scores-shaped dict.

        Mirrors BindCraft's predict_binder_complex: predict(seq=...) then read
        aux["log"], which carries plddt / ptm / i_ptm / pae / i_pae.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        m = self._warm_model(target_pdb, len(binder_seq))
        m.predict(seq=binder_seq, num_recycles=self.num_recycles, verbose=False)
        log = dict(m.aux["log"])
        m.save_pdb(str(out_dir / f"{binder_id}_warm.pdb"))
        # colabdesign reports 0-1 already; _parse_scores expects ColabFold's shape
        return {"iptm": float(log.get("i_ptm", 0.0)),
                "ptm": float(log.get("ptm", 0.0)),
                "plddt": float(log.get("plddt", 0.0)),
                "_warm": True}

    def _warm_model(self, target_pdb: str, binder_len: int):
        """One colabdesign model per (target, binder length), reused across designs.

        prep_inputs bakes in the target structure and the binder length, so the
        cache key has to include both; designs that share them reuse the model and
        skip both the param load and the JIT.
        """
        from colabdesign import mk_afdesign_model
        key = (str(Path(target_pdb).resolve()), int(binder_len))
        if key not in self._cd_models:
            m = mk_afdesign_model(protocol="binder", debug=False,
                                  data_dir=self.af_params_dir,
                                  use_multimer=self.use_multimer,
                                  num_recycles=self.num_recycles)
            m.prep_inputs(pdb_filename=target_pdb, chain=self.target_chain,
                          binder_len=int(binder_len))
            self._cd_models[key] = m
            logger.info("built warm AF2 model for %s (binder_len=%d); %d cached",
                        Path(target_pdb).name, binder_len, len(self._cd_models))
        return self._cd_models[key]

    def cleanup(self):
        gc.collect()
