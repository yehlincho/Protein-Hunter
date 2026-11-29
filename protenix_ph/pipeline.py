"""
ProteinHunter — Protenix design pipeline.

Runs the **ProteinHunter canonical pipeline** with Protenix as the folding oracle:

  cycle 0 : binder seeded with `percent_X` masked residues -> Protenix folds the
            binder+target complex -> hallucinated backbone.
  cycle k : LigandMPNN redesigns the binder chain on the predicted structure ->
            Protenix re-folds each candidate -> keep the best by iPTM -> carry forward.

The loop itself is *inherited verbatim* from `esmfold2_ph.pipeline.ProteinHunter_ESMFold2`
rather than copied. That is deliberate: the 5x5 benchmark's premise is that every
generator row runs the identical algorithm and only the folding model differs, so the
rows must not be able to drift apart. Only two seams are overridden — which folder to
build (`_make_folder`) and how to read its metrics (`_extract_metrics`).

Outputs land in the unified ProteinHunter layout (high_quality_designs.csv,
high_quality_structures/, summary_all_runs.csv) so the shared validation layer
consumes them unchanged.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from esmfold2_ph.pipeline import ProteinHunter_ESMFold2
from protenix_ph.folding import ProtenixFolder


class ProteinHunter_Protenix(ProteinHunter_ESMFold2):
    """Canonical mask -> fold -> MPNN loop, folded by Protenix."""

    RESULTS_PREFIX = "results_protenix"
    BACKEND = "protenix"

    def _make_folder(self):
        a = self.args
        return ProtenixFolder(
            gpu_id=a.gpu_id,
            seed=getattr(a, "protenix_seed", 1),
            step=getattr(a, "protenix_step", 200),
            cycle=getattr(a, "protenix_cycle", 0) or None,
            use_msa=not getattr(a, "no_msa", False),
            work_dir=os.path.join(self.save_dir, "protenix_work"),
            timeout=getattr(a, "protenix_timeout", None) or None,
            deterministic=getattr(a, "protenix_deterministic", False),
            model_name=getattr(a, "protenix_model", "protenix_base_default_v0.5.0"),
            # antibody frameworks have real homologs; de-novo binders do not
            stub_binder_msa=(getattr(a, "binder_type", "protein") != "antibody"),
            use_rna_msa=getattr(a, "protenix_rna_msa", False),
            dtype=getattr(a, "protenix_dtype", "bf16"),
            full_data=not getattr(a, "protenix_no_ipsae", False),
            keep_full_data=getattr(a, "protenix_keep_full_data", False),
            verbose=getattr(a, "protenix_verbose", False),
        )

    def _extract_metrics(self, result):
        return ProtenixFolder.extract_metrics(
            result, keep_full_data=getattr(self.args, "protenix_keep_full_data", False))
