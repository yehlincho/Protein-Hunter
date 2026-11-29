#!/bin/bash
# =============================================================================
# setup_af3.sh — build the `af3` conda env (AlphaFold3 + JAX + PyRosetta)
#   Used by the design pipelines for antibody/binder validation and for
#   af3_ph/designer.py. Kept SEPARATE from `proteinhunter` because AF3's
#   jax/CUDA/C++ stack is the pickiest component (see README env notes).
#
# Usage (from repo root):   bash setup_af3.sh
# Creates env at:           .conda/envs/af3   (Python 3.11)
#
# PREREQUISITES you must provide (licensed / large — not scriptable):
#   • AF3 model weights  → place af3.bin.zst in  <af3_src>/models/
#   • Sequence databases (~600 GB) →  cd <af3_src> && ./fetch_databases.sh
#     (only needed for local MSA search; the pipelines default to the colabfold
#      MSA server, so DBs are optional for design/validation.)
# =============================================================================
set -e

ENV_PREFIX="$(pwd)/.conda/envs/af3"
AF3_SRC="${AF3_SRC:-$(pwd)/af3_ph/alphafold3}"   # override with AF3_SRC=/path bash setup_af3.sh

echo "🧬 Building AF3 env at $ENV_PREFIX"
command -v conda >/dev/null || { echo "❌ conda not found"; exit 1; }
_base="$(conda info --base)"; source "$_base/etc/profile.d/conda.sh"

# ── 0. AF3 source (clone the official repo if not present locally) ───────────
if [ ! -f "$AF3_SRC/pyproject.toml" ] && [ ! -f "$AF3_SRC/setup.py" ]; then
    echo "⚠️  AF3 source not found at $AF3_SRC"
    echo "    Cloning google-deepmind/alphafold3 ..."
    git clone https://github.com/google-deepmind/alphafold3.git "$AF3_SRC"
fi

# ── 1. create env (Python 3.11, with mamba for fast solves) ──────────────────
conda create -p "$ENV_PREFIX" mamba python=3.11 -c conda-forge -y
conda activate "$ENV_PREFIX"

# ── 2. system deps (gcc/gxx for the alphafold3 C++ build; hmmer for MSA) ──────
mamba install -c conda-forge -c bioconda \
    zlib "gcc_linux-64<=13" "gxx_linux-64<=13" "gxx>=10" "gcc>=10" requests hmmer -y
mamba install -c nvidia cuda-toolkit=12.6 -y

# ── 3. build AlphaFold3 (JAX deps + compile the C++ package) ──────────────────
pushd "$AF3_SRC" >/dev/null
pip install -r dev-requirements.txt
pip install --no-deps .          # builds the alphafold3 C++ extension (needs gcc/gxx above)
build_data                       # fetch/compile chemical component data
popd >/dev/null

# ── 4. PyTorch (cu126 — used by LigandMPNN inside af3 validation) ────────────
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# ── 5. runtime deps + PyRosetta ──────────────────────────────────────────────
pip install pandas biopython prody ml_collections anarci scipy \
    pyrosettacolabsetup pyrosetta-installer
python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()" \
  || echo "⚠️  PyRosetta install failed — af3 rosetta metrics unavailable"

# ── verify ───────────────────────────────────────────────────────────────────
python -c "import alphafold3, jax; print('✅ alphafold3 OK, jax', jax.__version__)"
python -c "from anarci import anarci; print('✅ anarci (antibody) OK')"
echo ""
echo "🎉 'af3' env ready at $ENV_PREFIX"
echo "   Reminder: place AF3 weights at $AF3_SRC/models/af3.bin.zst (licensed)."
