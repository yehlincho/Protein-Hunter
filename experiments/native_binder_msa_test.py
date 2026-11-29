"""
Test: does giving the ANTIBODY chain an MSA (matching AF3's default behavior)
rescue af3's low iPTM on real antibody complexes?

Our pipeline forces the binder chain to single-sequence. AF3's default data
pipeline MSA-searches every protein chain (including antibodies). This re-scores
the native complexes with --msa-binder (antibody also gets an MSA) + 5 diffusion
samples + best-of, and compares to the single-seq-antibody scores.

Runs run_validation.py directly on the already-built native design outputs.

Usage (af3 env + XLA flags):
  CUDA_VISIBLE_DEVICES=2 conda run --prefix "$(pwd)/.conda/envs/af3" \
     env PATH=... XLA_FLAGS=... python experiments/native_binder_msa_test.py --gpu 0
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RUN_VAL = ROOT / "validation" / "run_validation.py"
NCTRL = ROOT / "results_comparison" / "native_antibody_control"
OUT = ROOT / "results_comparison" / "native_binder_msa_test"

NATIVES = ["native_vhh_pdl1", "native_cablys3_lyso"]


def rescore(name, gpu, num_samples):
    design_dir = NCTRL / name
    target_a3m = design_dir / "0_protein_hunter_design" / "B_env" / "msa.a3m"
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(RUN_VAL),
        "--mode", "af3",
        "--design-model", "boltz",
        "--design-output-dir", str(design_dir),
        "--output-dir", str(out_dir),
        "--device", f"cuda:{gpu}",
        "--msa-mode", str(target_a3m),   # target MSA
        "--msa-binder",                   # ALSO MSA the antibody (AF3 default)
        "--num-diffusion-samples", str(num_samples),
        "--iptm-threshold", "0.0",
        "--plddt-threshold", "0.0",
    ]
    print(f"\n{'='*70}\nRe-scoring {name} with BINDER MSA + {num_samples} samples\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def best_iptm(csv):
    if not csv.exists():
        return np.nan
    df = pd.read_csv(csv)
    return round(float(df["iptm"].max()), 3) if "iptm" in df.columns and len(df) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=0, type=int)
    ap.add_argument("--num_samples", default=5, type=int)
    ap.add_argument("--skip_run", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for name in NATIVES:
            rescore(name, args.gpu, args.num_samples)

    print("\n" + "=" * 70)
    print("BINDER-MSA test — af3 native iPTM (antibody MSA vs single-seq)")
    print("=" * 70)
    rows = []
    for name in NATIVES:
        single = best_iptm(NCTRL / name / "af3_validation" / "af3_validation_results.csv")
        withmsa = best_iptm(OUT / name / "af3_validation" / "af3_validation_results.csv")
        rows.append({"complex": name, "af3_single_seq_ab": single, "af3_with_ab_MSA": withmsa})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nIf af3_with_ab_MSA >> af3_single_seq_ab → our single-seq antibody setting was the culprit.")
    df.to_csv(ROOT / "scripts" / "native_binder_msa_test_results.csv", index=False)


if __name__ == "__main__":
    main()
