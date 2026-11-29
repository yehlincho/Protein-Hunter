"""
Smoke test: Boltz design (3 cycles, 3 designs) → AF3 cross-validation.
Run from repo root on GPU 2:
    conda run -n proteinhunter python scripts/test_boltz_af3.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GPU  = "2"
NAME = "smoke_test_pdl1"

PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)

AF3_ENV  = ROOT / ".conda" / "envs" / "af3"
VALIDATE = ROOT / "validation" / "run_validation.py"

# ── Step 1: Boltz design ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("[1/2] Boltz design")
print("="*60)

import os
env = os.environ.copy()
env["PYTHONPATH"] = str(ROOT / "boltz_ph") + ":" + env.get("PYTHONPATH", "")

boltz_cmd = [
    sys.executable, str(ROOT / "boltz_ph" / "design.py"),
    "--name",               NAME,
    "--protein_seqs",       PDL1,
    "--num_designs",        "3",
    "--num_cycles",         "5",
    "--num_mpnn_samples",   "2",
    "--min_protein_length", "60",
    "--max_protein_length", "80",
    "--percent_X",          "70",
    "--high_iptm_threshold","0.4",
    "--gpu_id",             GPU,
    "--msa_mode",           "single",
    "--validate_with",      "none",
]
r = subprocess.run(boltz_cmd, cwd=str(ROOT), env=env)
if r.returncode != 0:
    print("❌ Boltz design failed"); sys.exit(r.returncode)

# ── Step 2: AF3 cross-validation ─────────────────────────────────────────────
print("\n" + "="*60)
print("[2/2] AF3 cross-validation")
print("="*60)

out_dir = ROOT / "results_boltz" / NAME
csv     = out_dir / "high_quality_designs.csv"

if not csv.exists():
    print(f"[SKIP] No high_quality_designs.csv — no designs passed iPTM threshold")
    print("Boltz design completed successfully. AF3 validation skipped (no passing designs).")
    sys.exit(0)

import pandas as pd
n = len(pd.read_csv(csv))
print(f"Found {n} passing designs — running AF3 validation")

cmd = [
    "conda", "run", "--prefix", str(AF3_ENV),
    "env", f"XLA_FLAGS=--xla_gpu_cuda_data_dir={AF3_ENV}",
    "python", str(VALIDATE),
    "--mode",        "af3",
    "--input-csv",   str(csv),
    "--output-dir",  str(out_dir),
    "--device",      f"cuda:{GPU}",
    "--iptm-threshold",  "0.4",
    "--plddt-threshold", "0.6",
]
result = subprocess.run(cmd, cwd=str(ROOT))

if result.returncode == 0:
    print("\n✅ Smoke test PASSED — Boltz + AF3 both work")
else:
    print("\n❌ AF3 validation step failed")
    sys.exit(result.returncode)
