#!/bin/bash
# =============================================================================
# setup_proteinhunter.sh — build the `proteinhunter` conda env
#   Boltz-2 + Chai-1 + LigandMPNN + PyRosetta + ANARCI (antibody) + deps
#   (AF3 lives in a SEPARATE env — see setup_af3.sh. Cross-validation bridges
#    the two via `conda run --prefix .conda/envs/af3`.)
#
# Usage (from repo root):   bash setup_proteinhunter.sh
# Commands here are the ones proven working on this machine (import-tested).
# =============================================================================
set -e

ENV_NAME="proteinhunter"
echo "🚀 Building '$ENV_NAME' env (Boltz + Chai + LigandMPNN + PyRosetta)"

# ── init conda for use inside a script ───────────────────────────────────────
command -v conda >/dev/null || { echo "❌ conda not found — install Miniconda first"; exit 1; }
_base="$(conda info --base)"; source "$_base/etc/profile.d/conda.sh"

# ── 1. create env (Python 3.11 — shared with AF3, compatible with Boltz/Chai) ─
conda create -n "$ENV_NAME" python=3.11 -y
conda activate "$ENV_NAME"
[ "$(basename "$CONDA_PREFIX")" = "$ENV_NAME" ] || { echo "❌ activation failed"; exit 1; }

# ── 2. system / conda packages (gcc ≤13: gcc 15 breaks older-glibc builds) ────
conda install -c conda-forge "zlib" "gcc_linux-64<=13" "gxx_linux-64<=13" \
    "libgfortran-ng" "requests" ipykernel -y
conda install -c bioconda hmmer -y
conda install -c nvidia cuda-toolkit=12.6 -y

# ── 3. PyTorch (cu121 — works for Boltz + Chai) ──────────────────────────────
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# ── 4. Boltz-2 (editable; has its own pyproject) ─────────────────────────────
[ -d boltz_ph ] || { echo "❌ run from repo root (boltz_ph/ not found)"; exit 1; }
pip install -e boltz_ph

# ── 5. LigandMPNN deps ───────────────────────────────────────────────────────
[ -f LigandMPNN/requirements.txt ] && pip install -r LigandMPNN/requirements.txt || true

# ── 6. Chai-1 (--no-deps to avoid version conflicts, then explicit deps) ──────
pip install --no-deps \
  git+https://github.com/sokrypton/chai-lab.git \
  'gemmi~=0.6.3' 'jaxtyping>=0.2.25' 'pandera>=0.24' 'antipickle==0.2.0' \
  'rdkit~=2024.9.5' 'modelcif>=1.0' \
  typing_inspect beartype typeguard ihm mypy_extensions equinox wadler_lindig py3Dmol
python -c "import chai_lab" || { echo "❌ chai-lab install failed"; exit 1; }

# ── 7. PyRosetta (research license) ──────────────────────────────────────────
pip install pyrosettacolabsetup pyrosetta-installer
python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()" \
  || echo "⚠️  PyRosetta install failed — interface scoring unavailable"

# ── 8. common Python deps (anarci = antibody CDR numbering) ───────────────────
pip install matplotlib seaborn prody tqdm PyYAML pypdb py3Dmol py2Dmol logmd==0.1.45 \
    ml_collections pandas flask biopython anarci scipy || true

# ── 9. local packages (af3_ph, chai_ph, utils, validation, LigandMPNN) ───────
pip install -e .

# Sequence-design weights are not committed to Git.
if [ ! -s LigandMPNN/model_params/solublempnn_v_48_020.pt ]; then
    bash LigandMPNN/get_model_params.sh "./LigandMPNN/model_params"
fi

# ── 10. Boltz-2 weights ──────────────────────────────────────────────────────
python - <<'PY'
from boltz.main import download_boltz2
from pathlib import Path
cache = Path("~/.boltz").expanduser(); cache.mkdir(parents=True, exist_ok=True)
download_boltz2(cache); print("✅ Boltz-2 weights downloaded")
PY

# ── verify ───────────────────────────────────────────────────────────────────
python -c "import boltz, chai_lab; print('✅ boltz', boltz.__version__, '+ chai OK')"
python -c "import pyrosetta; print('✅ pyrosetta OK')" || true
python -c "from anarci import anarci; print('✅ anarci (antibody) OK')"
echo "🎉 '$ENV_NAME' ready.  Next: bash setup_af3.sh  (for AF3 validation)"
