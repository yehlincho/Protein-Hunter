"""
esmfold2_ph — ESMFold2 folding backend for ProteinHunter.

ESMFold2 (biohub/ESMFold2) predicts all-atom 3D structures directly from
sequence, combining ESMC language-model embeddings with a diffusion structure
head. It plays the same "structure prediction / validation oracle" role in
ProteinHunter as af3_ph, boltz_ph and chai_ph.

Two execution paths are supported:
  * local model  — `ESMFold2Model.from_pretrained("biohub/ESMFold2")`
  * hosted "fast" API — `SequenceStructureForgeInferenceClient(...)`

Install (until a PyPI release ships):
    pip install esm@git+https://github.com/Biohub/esm.git@main
"""

from esmfold2_ph.predict import ESMFold2Folder, ESMFOLD2_AVAILABLE

__all__ = ["ESMFold2Folder", "ESMFOLD2_AVAILABLE"]
