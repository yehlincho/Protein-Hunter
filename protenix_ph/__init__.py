"""
protenix_ph — Protenix (ByteDance) folding backend for ProteinHunter.

Protenix is a diffusion-based all-atom structure predictor exposed only as a CLI
(`protenix predict`, JSON in / cif + confidence JSON out). It plays the same
"structure prediction / validation oracle" role here as af3_ph, boltz_ph,
chai_ph and esmfold2_ph.

This package supplies the *folding seam* only — the design loop itself is the
shared ProteinHunter canonical pipeline inherited from esmfold2_ph.pipeline, so
all generator backends run byte-identical logic and differ only in the folder.

  protenix_ph.folding.ProtenixFolder     — the oracle (ESMFold2Folder-compatible)
  protenix_ph.pipeline.ProteinHunter_Protenix — canonical loop, Protenix-folded
  protenix_ph.designer                   — CLI entry point

Env: PROTENIX_BIN (default /ssd/yehlin/envs/protenix/bin/protenix), PROTENIX_HOME.
"""

from protenix_ph.folding import ProtenixFolder, ProtenixResult, PROTENIX_BIN

__all__ = ["ProtenixFolder", "ProtenixResult", "PROTENIX_BIN"]
