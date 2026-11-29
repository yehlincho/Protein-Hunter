"""
ProtenixValidator — validate a designed binder with Protenix (ByteDance,
github.com/bytedance/Protenix), matching the BaseValidator interface used by the
Boltz / AF3 / Chai / ESMFold2 validators.

**Delegates every fold to `protenix_ph.folding.ProtenixFolder`** rather than shelling to
the CLI itself. That is deliberate: the validator and the generator then share one code
path, so the input schema, the pLDDT scale handling and the ipSAE/ipAE derivation cannot
drift apart between the row and the column of the 5x5 matrix.

Three Protenix-specific traps the shared folder handles (all of which this file got wrong
when it duplicated the CLI call):
  * top-level `plddt` is on a 0-100 scale while per-chain pLDDT is 0-1;
  * the summary json has **no** `chain_pair_pae_min` — that key does not exist, so the
    old `i_pae` was always None. The real PAE comes from the full_data dump;
  * `--use_default_params true` silently overrides `--step` / `--cycle`.

Env: PROTENIX_BIN, PROTENIX_PYTHON, PROTENIX_HOME.
Run from a .py entry point (validation/run_validation.py) — never a notebook.
"""
import os
import sys
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).parent.parent))

from validation.base import BaseValidator, ValidationResult
from protenix_ph.folding import ProtenixFolder, PROTENIX_BIN, PROTENIX_HOME  # noqa: F401


class ProtenixValidator(BaseValidator):
    """Validate binders with Protenix, via the shared ProtenixFolder oracle."""

    def __init__(self, output_dir: str, device: str = "cuda:0",
                 use_msa: bool = True, seed: int = 1, step: int = 200,
                 cycle: Optional[int] = None, gpu_id: int = 0,
                 compute_ipsae: bool = True, timeout: Optional[int] = None,
                 include_rosetta_metrics: bool = False,
                 msa_binder: bool = False,
                 **kwargs):
        super().__init__(output_dir=output_dir, device=device, **kwargs)
        # BaseValidator._relax_and_score() reads self.include_rosetta_metrics; BaseValidator
        # does not set it, so every validator must declare it explicitly.
        self.include_rosetta_metrics = include_rosetta_metrics
        self.use_msa = use_msa
        # ProtenixFolder stubs the binder chain to single-sequence by default (a de novo
        # binder has no homologs and the search is a ~10 min no-op). An ANTIBODY binder
        # does have homologs — its framework is germline — and scoring it single-sequence
        # collapses iPTM. --msa-binder turns the stub off so protenix mmseqs-searches
        # chain A like any other protein chain. Mirrors af3_validator.msa_binder.
        self.msa_binder = msa_binder
        self.seed = seed
        self.step = step
        self.cycle = cycle
        self.compute_ipsae = compute_ipsae
        self.timeout = timeout
        # device string "cuda:N" -> gpu id
        self.gpu_id = gpu_id if "cuda" not in str(device) else int(str(device).split(":")[-1] or 0)
        self.folder: Optional[ProtenixFolder] = None
        # binder_id -> ProtenixResult, filled by _prefold() so the whole batch shares one
        # weight load. See validate_batch().
        self._prefolded: dict = {}

    @property
    def model_name(self) -> str:
        return "protenix"

    def initialize(self) -> None:
        self.folder = ProtenixFolder(
            gpu_id=self.gpu_id, seed=self.seed, step=self.step, cycle=self.cycle,
            use_msa=self.use_msa, work_dir=str(Path(self.output_dir) / "protenix_work"),
            stub_binder_msa=not self.msa_binder,
            timeout=self.timeout,
            full_data=self.compute_ipsae,   # needed for ipSAE / ipAE
            keep_full_data=False,           # T x T matrices — delete after parsing
        )
        self.folder.initialize()
        self._initialized = True

    # ---- chain list in the shared [seq, chain_id, entity_type, opts] form -----
    @staticmethod
    def _build_chains(binder_seq, target_seq, ligand_ccd, ligand_smiles,
                      nucleic_seq, nucleic_type):
        chains = [[binder_seq, "A", "protein", {}]]
        cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
        i = 0
        if target_seq:
            for t in [s.strip() for s in str(target_seq).split(":") if s.strip()]:
                chains.append([t, cid[i], "protein", {}]); i += 1
        if ligand_smiles:
            for smi in [s.strip() for s in str(ligand_smiles).split(",") if s.strip()]:
                chains.append([smi, cid[i], "ligand", {"smiles": smi}]); i += 1
        elif ligand_ccd:
            for ccd in [c.strip() for c in str(ligand_ccd).replace(":", ",").split(",") if c.strip()]:
                chains.append([ccd, cid[i], "ligand", {}]); i += 1
        if nucleic_seq:
            etype = (nucleic_type or "dna").lower()
            for s in [x.strip() for x in str(nucleic_seq).split(":") if x.strip()]:
                chains.append([s, cid[i], etype, {}]); i += 1
        return chains

    # -------------------------------------------------------------------------
    def _iter_inputs(self, vi):
        """Yield (binder_id, chains) in the same order and with the same per-index
        metadata handling as BaseValidator.validate_batch (validation/base.py:666-702)."""
        for idx, (binder_seq, binder_id) in enumerate(
                zip(vi.binder_sequences, vi.binder_ids)):
            nucleic_seq, nucleic_type = None, "dna"
            if vi.metadata:
                ns = vi.metadata.get("nucleic_seq")
                if ns is not None:
                    nucleic_seq = ns[idx] if isinstance(ns, list) else ns
                nt = vi.metadata.get("nucleic_type")
                if nt is not None:
                    nucleic_type = (nt[idx] if isinstance(nt, list) else nt) or "dna"
            yield binder_id, self._build_chains(
                binder_seq, vi.target_sequence, vi.ligand_ccd, vi.ligand_smiles,
                nucleic_seq, nucleic_type)

    def validate_batch(self, validation_input, *args, **kwargs):
        """Fold the whole batch in ONE protenix process, then run the standard
        BaseValidator flow (logging, Rg, thresholds, CSV) unchanged.

        Protenix is the only backend that reloads weights per fold — measured ~90 s of
        fixed overhead per subprocess, versus a diffusion loop that is nearly free
        (step=1 and step=200 both ~90 s). Cross-validation folds are independent, so
        batching them collapses N cold starts into one: ~20 GPU-h -> ~1.1 GPU-h for an
        800-design column. Falls back to per-fold automatically if the batch fails.
        """
        if not self._initialized:
            self.initialize()
        pairs = list(self._iter_inputs(validation_input))
        if len(pairs) > 1:
            ids = [p[0] for p in pairs]
            print(f"[Protenix] Pre-folding {len(ids)} designs in one process "
                  f"(one weight load instead of {len(ids)})")
            try:
                results = self.folder.fold_batch([p[1] for p in pairs])
                self._prefolded = {i: r for i, r in zip(ids, results) if r is not None and r.ok}
                print(f"[Protenix] Pre-fold produced {len(self._prefolded)}/{len(ids)} structures")
            except Exception as e:
                print(f"[Protenix] Batch pre-fold failed ({e}); falling back to per-fold")
                self._prefolded = {}
        return super().validate_batch(validation_input, *args, **kwargs)

    # -------------------------------------------------------------------------
    def validate_single(self, target_seq: Optional[str], binder_seq: str,
                        binder_id: str, **kwargs) -> ValidationResult:
        if not self._initialized:
            self.initialize()
        print(f"\n[Protenix] Validating: {binder_id}  (binder {len(binder_seq)} aa)")

        # Use the batch pre-fold when available (one weight load for the whole run);
        # otherwise fold this one on its own.
        result = self._prefolded.pop(binder_id, None)
        if result is None:
            chains = self._build_chains(
                binder_seq, target_seq, kwargs.get("ligand_ccd"), kwargs.get("ligand_smiles"),
                kwargs.get("nucleic_seq"), kwargs.get("nucleic_type", "dna"))
            result = self.folder.fold(chains)
        if not result.ok:
            # iptm/plddt stay None: base.py treats "not None" as a successful fold,
            # so 0.0 counted a crash as a success and pulled every mean downward.
            return ValidationResult(
                binder_id=binder_id, binder_sequence=binder_seq,
                additional_metrics={"error": "protenix produced no output",
                                    "model": "protenix"})

        out_cif = Path(self.output_dir) / f"{binder_id}_protenix.cif"
        self.folder.save(result, out_cif)
        m = ProtenixFolder.extract_metrics(result)

        # interface pLDDT from the structure — same definition as every other backend
        iplddt = None
        try:
            from esmfold2_ph.model_utils import interface_plddt
            iplddt = interface_plddt(str(out_cif), "A")
        except Exception:
            pass

        res = ValidationResult(
            binder_id=binder_id, binder_sequence=binder_seq,
            iptm=m["iptm"], plddt=m["plddt"], ptm=m["ptm"],
            ipsae=m["ipsae"], ranking_score=m["ranking_score"],
            binder_plddt=m["binder_plddt"], structure_path=str(out_cif),
            additional_metrics={
                "i_pae": m["i_pae"], "i_gpde": m["i_gpde"], "iplddt": iplddt,
                "iptm_global": m["iptm_global"], "ipsae_min": m["ipsae_min"],
                "ipsae_max": m["ipsae_max"], "ipsae_mean": m["ipsae_mean"],
                "has_clash": m["has_clash"], "model": "protenix"},
        )
        def _s(v, nd=3):
            return "n/a" if v is None else f"{v:.{nd}f}"
        print(f"  iPTM={_s(m['iptm'])} pLDDT={_s(m['plddt'])} ipSAE={_s(m['ipsae'])} "
              f"ipAE={_s(m['i_pae'], 2)} ipLDDT={_s(iplddt)}")
        return res

    def cleanup(self) -> None:
        if self.folder is not None:
            self.folder.cleanup()
