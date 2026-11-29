"""
A/B test: does giving the antibody a framework MSA during af3-based DESIGN improve
the design-time iPTM (and thus selection) vs the default single-sequence antibody?

Runs af3_ph antibody CDR design (VHH + PD-L1) twice — with and without --msa_binder —
and compares design-time iPTM distributions. Validation skipped (we want the
design-time metric that drives selection).

Run under the af3 env + XLA flags, e.g.:
  CUDA_VISIBLE_DEVICES=0 conda run --prefix "$(pwd)/.conda/envs/af3" \
     env PATH=... XLA_FLAGS=... python experiments/compare_af3designer_binder_msa.py --gpu 0
Parse only:  ... --skip_run
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from multitarget_defs import VHH, PDL1

DESIGNER = ROOT / "af3_ph" / "designer.py"
OUT = ROOT / "results_comparison" / "af3designer_binder_msa"

RUNS = [("single_seq", False), ("binder_msa", True)]


def run(name, use_msa_binder, gpu, num_designs, num_cycles, num_mpnn_samples):
    cmd = [
        sys.executable, str(DESIGNER),
        "--output-dir",          str(OUT / name),
        "--binder-type",         "antibody",
        "--binder-sequence",     VHH,
        "--protein-seq",         PDL1,
        "--protein-msa",         "mmseqs",
        "--num-designs",         str(num_designs),
        "--num-cycles",          str(num_cycles),
        "--num-mpnn-samples",    str(num_mpnn_samples),
        "--validate-with",       "none",
        "--gpu-id",              str(gpu),
    ]
    if use_msa_binder:
        cmd.append("--msa-binder")
    print(f"\n{'='*70}\naf3 antibody design — {name} (msa_binder={use_msa_binder})\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def design_iptms(name):
    csv = OUT / name / "summary_all_runs.csv"
    if not csv.exists():
        return np.array([])
    df = pd.read_csv(csv)
    return df["iptm"].dropna().values if "iptm" in df.columns else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=0, type=int)
    ap.add_argument("--num_designs", default=5, type=int)
    ap.add_argument("--num_cycles", default=3, type=int)
    ap.add_argument("--num_mpnn_samples", default=2, type=int)
    ap.add_argument("--skip_run", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for name, use in RUNS:
            run(name, use, args.gpu, args.num_designs, args.num_cycles, args.num_mpnn_samples)

    print("\n" + "=" * 70)
    print("af3-DESIGNER antibody MSA A/B — design-time iPTM")
    print("=" * 70)
    rows = []
    for name, _ in RUNS:
        v = design_iptms(name)
        rows.append({
            "setting": name, "n": len(v),
            "mean_iptm": round(float(np.mean(v)), 3) if len(v) else np.nan,
            "max_iptm": round(float(np.max(v)), 3) if len(v) else np.nan,
            "pass@0.7": int((v > 0.7).sum()) if len(v) else 0,
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "scripts" / "af3designer_binder_msa_results.csv", index=False)


if __name__ == "__main__":
    main()
