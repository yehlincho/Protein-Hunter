#!/usr/bin/env bash
# Set up the locked Boltz/Chai environment without changing conda environments.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash setup_uv.sh [options]

  --cpu             Use CPU-only PyTorch instead of CUDA 12.1.
  --env PATH        Environment location (default: .venv in this repository).
  --skip-weights    Install Python packages without downloading model weights.
  --with-md         Include the optional LogMD/OpenMM dependencies.
  --with-rosetta    Install PyRosetta using pyrosetta-installer.
  -h, --help        Show this help.

AF3 and ESMFold2 use their existing separate setup scripts.
EOF
}

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
env_path="${UV_PROJECT_ENVIRONMENT:-$repo_dir/.venv}"
backend="cuda"
skip_weights=false
with_rosetta=false
extras=()
while (($#)); do
    case "$1" in
        --cpu) backend="cpu"; shift ;;
        --env)
            if (($# < 2)); then echo "--env requires a path" >&2; exit 2; fi
            env_path="$2"; shift 2 ;;
        --skip-weights) skip_weights=true; shift ;;
        --with-md) extras+=(--extra md); shift ;;
        --with-rosetta) with_rosetta=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
command -v uv >/dev/null || {
    echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
}
case "$env_path" in /*) ;; *) env_path="$repo_dir/$env_path" ;; esac
cd "$repo_dir"
# Preserve optional PyRosetta installed outside the uv dependency graph.
UV_PROJECT_ENVIRONMENT="$env_path" uv sync --locked --inexact \
    --python 3.11 --extra design --extra "$backend" "${extras[@]}"
python_bin="$env_path/bin/python"

if "$with_rosetta"; then
    uv pip install --python "$python_bin" pyrosetta-installer
    "$python_bin" -c 'import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()'
    "$python_bin" -c 'import pyrosetta'
fi

"$python_bin" - <<'PY'
import torch
import boltz
import chai_lab
from anarci import anarci
from boltz_ph.design import parse_args
from chai_ph.pipeline import ProteinHunter_Chai
print(f"Boltz/Chai imports OK; PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
PY

if ! "$skip_weights"; then
    if [[ ! -s LigandMPNN/model_params/solublempnn_v_48_020.pt ]]; then
        bash LigandMPNN/get_model_params.sh "./LigandMPNN/model_params"
    fi
    "$python_bin" - <<'PY'
from pathlib import Path
from boltz.main import download_boltz2
cache = Path("~/.boltz").expanduser()
cache.mkdir(parents=True, exist_ok=True)
download_boltz2(cache)
PY
fi

printf '\nActivate with: source %q\n' "$env_path/bin/activate"
printf 'For AF3 cross-validation back into this environment: export PROTEINHUNTER_PYTHON=%q\n' "$python_bin"
echo 'Check the CLI: python -m boltz_ph.design --help'
