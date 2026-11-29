#!/bin/bash
set -e

echo "🚀 Setting up Protein Hunter — single unified environment (Boltz + Chai + AF3 + PyRosetta)"
echo ""
echo "ℹ️  Prerequisites:"
echo "   • AF3 source at ~/alphafold3_v2  (or set AF3_SRC env var to override)"
echo "   • AF3 weights placed at  ~/alphafold3/models/af3.bin.zst"
echo "   • Sequence DBs (~600 GB) run separately:  cd ~/alphafold3_v2 && ./fetch_databases.sh"
echo ""

# ------------------------------------------------------------------------------
# 1️⃣  Check conda
# ------------------------------------------------------------------------------
if ! command -v conda &> /dev/null; then
    echo "❌ conda not found. Install Miniconda first: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Initialise conda shell functions (needed for 'conda activate' inside a script)
_init_conda() {
    local base
    base="$(conda info --base 2>/dev/null)"
    if [ -n "$base" ] && [ -f "$base/etc/profile.d/conda.sh" ]; then
        source "$base/etc/profile.d/conda.sh" && return 0
    fi
    for dir in "$HOME/miniconda3" "$HOME/miniforge3" "$HOME/mambaforge" \
                "$HOME/anaconda3" "/opt/conda" "/usr/local/conda"; do
        [ -f "$dir/etc/profile.d/conda.sh" ] && source "$dir/etc/profile.d/conda.sh" && return 0
    done
    eval "$(conda shell.bash hook 2>/dev/null)" && return 0
    echo "❌ Could not initialise conda. Run 'conda init bash', restart shell, then re-run."; exit 1
}
_init_conda

# ------------------------------------------------------------------------------
# 2️⃣  Create env  (Python 3.11 — required by AF3, compatible with Boltz)
# ------------------------------------------------------------------------------
ENV_PREFIX="$HOME/.conda/envs/proteinhunter_v2"
echo "📦 Creating conda env at $ENV_PREFIX (Python 3.11)..."
mkdir -p "$HOME/.conda/envs"
conda create --prefix "$ENV_PREFIX" python=3.11 -y

conda activate "$ENV_PREFIX" || {
    echo "❌ Could not activate $ENV_PREFIX"
    echo "   Run: conda activate $ENV_PREFIX  then re-run this script."
    exit 1
}
[ "$CONDA_PREFIX" = "$ENV_PREFIX" ] || { echo "❌ Activation mismatch ($CONDA_PREFIX)"; exit 1; }
echo "✅ Activated: $CONDA_PREFIX"

# ------------------------------------------------------------------------------
# 3️⃣  System / conda packages
# ------------------------------------------------------------------------------
echo "🔧 Installing system packages..."
# Pin gcc ≤13: gcc 15 breaks libcifpp / AF3 builds on older glibc
conda install -c conda-forge "zlib" "gcc_linux-64<=13" "gxx_linux-64<=13" \
    "libgfortran-ng" "requests" ipykernel -y
conda install -c bioconda hmmer -y
conda install -c nvidia cuda-toolkit=12.6 -y

# ------------------------------------------------------------------------------
# 4️⃣  PyTorch  (cu121 — works for both Boltz and AF3)
# ------------------------------------------------------------------------------
echo "🔥 Installing PyTorch cu121..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# ------------------------------------------------------------------------------
# 5️⃣  Boltz-2
#      NumPy cap removed from pyproject.toml (tested: Boltz works on NumPy 2.x)
# ------------------------------------------------------------------------------
echo "⚡ Installing Boltz-2..."
[ -d "boltz_ph" ] || { echo "❌ boltz_ph not found — run from repo root"; exit 1; }
pip install -e boltz_ph

# ------------------------------------------------------------------------------
# 6️⃣  AlphaFold3
# ------------------------------------------------------------------------------
AF3_SRC="${AF3_SRC:-$HOME/alphafold3_v2}"
# Reference env that already has a compiled alphafold3 package
AF3_REF_PKG="$(find "$HOME" -path "*/envs/af3/lib/python3.11/site-packages/alphafold3" -maxdepth 10 -type d 2>/dev/null | head -1)"
AF3_NEW_SITE="$ENV_PREFIX/lib/python3.11/site-packages"

if [ -d "$AF3_SRC" ]; then
    echo "🧬 Installing AlphaFold3..."
    cd "$AF3_SRC"

    # Install Python deps only (JAX, etc.) — skip building the C++ wheel
    pip install -r dev-requirements.txt

    # Copy the compiled package from the reference af3 env instead of building from source
    if [ -n "$AF3_REF_PKG" ]; then
        echo "  Copying compiled alphafold3 package from reference env..."
        cp -r "$AF3_REF_PKG" "$AF3_NEW_SITE/"
        # Copy the dist-info so pip knows the package is installed
        AF3_DIST="$(find "$(dirname "$AF3_REF_PKG")" -maxdepth 1 -name "alphafold3-*.dist-info" -type d | head -1)"
        [ -n "$AF3_DIST" ] && cp -r "$AF3_DIST" "$AF3_NEW_SITE/"
        echo "  ✅ Copied compiled alphafold3 package"
    else
        echo "  ⚠️  No reference env found — trying pip install (may fail if C++ build is unavailable)"
        pip install --no-deps . || echo "  ⚠️  pip install failed — AF3 may not work"
    fi

    echo "🔨 Building AF3 data files..."
    build_data || echo "⚠️  build_data failed — run manually: cd $AF3_SRC && build_data"
    cd "$OLDPWD"
    echo "✅ AF3 installed"
else
    echo "⚠️  AF3 source not found at $AF3_SRC — skipping AF3."
    echo "   Clone it:  git clone https://github.com/google-deepmind/alphafold3.git ~/alphafold3_v2"
    echo "   Or set:    AF3_SRC=/path/to/alphafold3 bash setup.sh"
fi

# ------------------------------------------------------------------------------
# 7️⃣  Chai-1
# ------------------------------------------------------------------------------
echo "🍵 Installing Chai-1..."
pip install --no-deps \
  git+https://github.com/sokrypton/chai-lab.git \
  'gemmi~=0.6.3' \
  'jaxtyping>=0.2.25' \
  'pandera>=0.24' \
  'antipickle==0.2.0' \
  'rdkit~=2024.9.5' \
  'modelcif>=1.0' \
  typing_inspect beartype typeguard ihm mypy_extensions equinox wadler_lindig py3Dmol
python -c "import chai_lab" || { echo "❌ chai-lab install failed"; exit 1; }

# ------------------------------------------------------------------------------
# 8️⃣  PyRosetta
# ------------------------------------------------------------------------------
echo "⏳ Installing PyRosetta..."
pip install pyrosettacolabsetup pyrosetta-installer
python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"

# ------------------------------------------------------------------------------
# 9️⃣  Common Python deps
# ------------------------------------------------------------------------------
echo "🔧 Installing common Python dependencies..."
pip install matplotlib seaborn prody tqdm PyYAML pypdb py3Dmol py2Dmol logmd==0.1.45 \
    ml_collections pandas flask biopython anarci || true

# ------------------------------------------------------------------------------
# 🔟  Local packages (boltz_ph is already installed above)
# ------------------------------------------------------------------------------
echo "📦 Installing local packages..."
pip install -e .

# ------------------------------------------------------------------------------
# 1️⃣1️⃣  Download Boltz-2 weights
# ------------------------------------------------------------------------------
echo "⬇️  Downloading Boltz-2 weights..."
python - <<'PY'
from boltz.main import download_boltz2
from pathlib import Path
cache = Path("~/.boltz").expanduser()
cache.mkdir(parents=True, exist_ok=True)
download_boltz2(cache)
print("✅ Boltz-2 weights downloaded")
PY

# ------------------------------------------------------------------------------
# 1️⃣2️⃣  LigandMPNN weights
# ------------------------------------------------------------------------------
if [ -d "LigandMPNN" ]; then
    echo "🧬 Downloading LigandMPNN weights..."
    bash LigandMPNN/get_model_params.sh "./LigandMPNN/model_params"
fi

# ------------------------------------------------------------------------------
# 1️⃣3️⃣  Misc
# ------------------------------------------------------------------------------
chmod +x utils/DAlphaBall.gcc
python -m ipykernel install --user --name=proteinhunter_v2 --display-name="Protein Hunter v2"

# ------------------------------------------------------------------------------
# ✅  Smoke test
# ------------------------------------------------------------------------------
echo ""
echo "🧪 Running smoke test..."
python - <<'PY'
import numpy as np; print(f"  NumPy   {np.__version__}")
import torch;        print(f"  PyTorch {torch.__version__}  CUDA={torch.cuda.is_available()}")
import boltz;        print(f"  Boltz   ✅")
try:
    import alphafold3; print(f"  AF3     ✅")
except ImportError:
    print(f"  AF3     ⚠️  not installed (af3_ph/alphafold3 was missing)")
import chai_lab;     print(f"  Chai    ✅")
import pyrosetta;    print(f"  PyRosetta ✅")
PY

echo ""
echo "🎉 Setup complete!"
echo ""
echo "➡️  Activate with:  conda activate $ENV_PREFIX"
echo ""
echo "⚠️  If you installed AF3, run the sequence databases download separately (~600 GB):"
echo "   cd ~/alphafold3_v2 && ./fetch_databases.sh"
