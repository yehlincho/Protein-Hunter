#!/bin/bash
# =============================================================================
# setup_protenix.sh — build the `protenix` conda env (ByteDance Protenix, an
#   AF3 reproduction). A 5th folding backend for ProteinHunter.
#
# Installs env + weights on /ssd/yehlin (the main / disk is too full for it).
# Usage (from repo root):   bash setup_protenix.sh
# Env prefix:               /ssd/yehlin/envs/protenix   (Python 3.10)
# Weights/cache:            /ssd/yehlin/protenix_home
# Repo: https://github.com/bytedance/Protenix
# =============================================================================
set -e
SSD=/ssd/yehlin
ENV_PREFIX="$SSD/envs/protenix"
export PROTENIX_HOME="$SSD/protenix_home"     # weights + CCD land here (not on /)
export HF_HOME="$SSD/protenix_home/hf"
export TORCH_HOME="$SSD/protenix_home/torch"
mkdir -p "$ENV_PREFIX" "$PROTENIX_HOME" "$HF_HOME" "$TORCH_HOME"
# keep pip's build/cache off the full / disk
export TMPDIR="$SSD/protenix_home/tmp"; mkdir -p "$TMPDIR"
export PIP_CACHE_DIR="$SSD/protenix_home/pipcache"

echo "🧬 Building Protenix env at $ENV_PREFIX (weights → $PROTENIX_HOME)"
command -v conda >/dev/null || { echo "❌ conda not found"; exit 1; }
_base="$(conda info --base)"; source "$_base/etc/profile.d/conda.sh"

conda create -p "$ENV_PREFIX" mamba python=3.10 -c conda-forge -y
conda activate "$ENV_PREFIX"

# Protenix pins its own torch; let pip resolve it (don't pre-install torch).
pip install protenix
# shared deps used by the dual pipeline / LigandMPNN subprocess
pip install gemmi biopython pandas numpy prody ml_collections dm-tree

python - <<'PY'
import torch, protenix
print("✅ torch", torch.__version__, "| cuda:", torch.cuda.is_available())
print("✅ protenix imported")
PY
echo ""
echo "🎉 'protenix' env ready at $ENV_PREFIX"
echo "   Export before use:  export PROTENIX_HOME=$PROTENIX_HOME HF_HOME=$HF_HOME"
echo "   First fold auto-downloads weights to \$PROTENIX_HOME (~few GB)."
