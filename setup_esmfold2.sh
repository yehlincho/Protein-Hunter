#!/bin/bash
# =============================================================================
# setup_esmfold2.sh — build the `esmfold2` conda env (ESMFold2 + Transformers)
#   Backs esmfold2_ph/ and validation/esmfold2_validator.py. Kept SEPARATE from
#   `proteinhunter` because ESMFold2 pulls its own esm/transformers/torch stack.
#
# Usage (from repo root):   bash setup_esmfold2.sh
# Creates env at:           .conda/envs/esmfold2   (Python 3.12 — required by esm)
#
# NOTES:
#   • ESMFold2 weights (biohub/ESMFold2 + ESMC-6B, ~26 GB) auto-download from
#     HuggingFace on the first `from_pretrained(...)`. They are PERSISTED to
#     $HOME/esmfold2_weights (via HF_HOME) so routine ~/.cache cleanups don't
#     wipe the 24 GB ESMC-6B and trigger an ~8-min re-download every run.
#     esmfold2_ph/predict.py sets HF_HOME automatically; export it yourself for
#     manual `from_pretrained` use:  export HF_HOME=$HOME/esmfold2_weights
#     Keep ~30 GB free permanently — ESMC-6B alone is 24 GB.
#   • The hosted "fast" path (esmfold2-fast) needs no local weights — only an
#     API token passed to ESMFold2Folder(use_fast_api=True, api_token=...).
#   • AMD ROCm: replace the cu126 torch line below with a ROCm 6.4 / torch 2.9+
#     wheel (see https://download.pytorch.org/whl/rocm6.4).
# =============================================================================
set -e

ENV_PREFIX="$(pwd)/.conda/envs/esmfold2"

echo "🧬 Building ESMFold2 env at $ENV_PREFIX"
command -v conda >/dev/null || { echo "❌ conda not found"; exit 1; }
_base="$(conda info --base)"; source "$_base/etc/profile.d/conda.sh"

# ── 1. create env (Python 3.12 — esm requires >=3.12; with mamba) ────────────
conda create -p "$ENV_PREFIX" mamba python=3.12 -c conda-forge -y
conda activate "$ENV_PREFIX"

# ── 2. system / structure deps (gemmi for CIF parsing; requests for CCD lookup)
mamba install -c conda-forge gemmi requests ipykernel -y

# ── 3. PyTorch (CUDA 12.6 build) ─────────────────────────────────────────────
#   ESMFold2 needs a recent torch; cu126 matches the rest of the project.
pip install torch --index-url https://download.pytorch.org/whl/cu126

# ── 4. ESMFold2 + Transformers ───────────────────────────────────────────────
#   `esm` ships ESMFold2 from the Biohub repo (no PyPI release yet).
# KNOWN BROKEN (2026-10-07): esm 3.3.0 declares
#   transformers @ git+https://github.com/Biohub/transformers.git@main
# but that repo 404s, so the fork cannot be installed. PyPI transformers 4.57.6
# installs fine and satisfies esm's loose constraint, but the published
# biohub/ESMFold2 config was written by the fork (transformers_version
# 5.16.0.dev0) and nests HF-only keys inside structure_head, so loading dies with
#   TypeError: DiffusionStructureHeadConfig.__init__() got an unexpected
#   keyword argument 'architectures'
# => esmfold2_ph does not currently work. Needs either a public fork URL or a
#    PyPI transformers release that accepts that config.
pip install "transformers>=4.44" accelerate huggingface_hub
pip install "esm@git+https://github.com/Biohub/esm.git@main"

# ── 5. shared runtime deps used by the validator / folding CLI ───────────────
pip install pandas numpy biopython
# LigandMPNN (subprocess) deps — needed for the designer's redesign step
pip install prody ml_collections dm-tree
# ANARCI + hmmer — needed for antibody CDR redesign (--binder_type antibody)
mamba install -c bioconda -c conda-forge anarci hmmer -y

# ── verify ───────────────────────────────────────────────────────────────────
python - <<'PY'
import torch
print("✅ torch", torch.__version__, "| cuda:", torch.cuda.is_available())
from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
print("✅ ESMFold2 imports OK")
from esmfold2_ph.predict import ESMFold2Folder, ESMFOLD2_AVAILABLE
print("✅ esmfold2_ph import OK | ESMFOLD2_AVAILABLE =", ESMFOLD2_AVAILABLE)
PY

echo ""
echo "🎉 'esmfold2' env ready at $ENV_PREFIX"
echo "   Register a Jupyter kernel:  python -m ipykernel install --user --name esmfold2"
echo "   Smoke test:  python -m esmfold2_ph.folding --input-csv designs.csv --output-dir ./folded"
