"""
Test whether masking FEWER CDR residues to X (keeping some native + fixed) helps
antibody CDR redesign, vs the default of masking ALL CDRs to X (cold start).

By default antibody mode sets 100% of CDR positions to X and redesigns them all.
This sweeps cdr_percent_X ∈ {50, 70, 100}:
  100 → all CDRs X (current default)
   70 → 70% of CDR positions X (redesigned), 30% kept native + fixed
   50 → half redesigned, half kept native + fixed

Fixed MPNN seed=111, mmseqs target MSA, soluble_mpnn, boltz_ph.
Default target = H1 HA (hard case with headroom); both VHH and scFv formats.

Usage:
  conda run -n proteinhunter python experiments/compare_cdr_percent_X.py --gpu 0
  conda run -n proteinhunter python experiments/compare_cdr_percent_X.py --skip_run
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from multitarget_defs import BINDERS, TARGETS

BOLTZ_DESIGN = ROOT / "boltz_ph" / "design.py"
OUT = ROOT / "results_comparison" / "cdr_percent_X"

X_LEVELS = [100, 70, 50]


def run_one(target, fmt, pct_x, gpu, num_designs, num_cycles, num_mpnn_samples):
    name = f"{target}_{fmt}_X{pct_x}"
    cmd = [
        sys.executable, str(BOLTZ_DESIGN),
        "--name",             name,
        "--binder_type",      "antibody",
        "--seq",              BINDERS[fmt],
        "--protein_seqs",     TARGETS[target],
        "--mpnn_model",       "soluble_mpnn",
        "--mpnn_seed",        "111",
        "--cdr_percent_X",    str(pct_x),
        "--num_designs",      str(num_designs),
        "--num_cycles",       str(num_cycles),
        "--num_mpnn_samples", str(num_mpnn_samples),
        "--gpu_id",           str(gpu),
        "--save_dir",         str(OUT / name),
        "--msa_mode",         "mmseqs",
        "--temperature",      "0.1",
    ]
    print(f"\n{'='*70}\nboltz {name}  (GPU {gpu})\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def best_iptm_per_design(csv):
    if not csv.exists():
        return np.array([])
    df = pd.read_csv(csv)
    cyc = [c for c in df.columns if c.startswith("cycle_") and c.endswith("_iptm")]
    return df[cyc].max(axis=1).dropna().values if cyc else np.array([])


def parse(targets, formats):
    rows = []
    for t in targets:
        for f in formats:
            for x in X_LEVELS:
                name = f"{t}_{f}_X{x}"
                vals = best_iptm_per_design(OUT / name / "summary_all_runs.csv")
                n = len(vals)
                rows.append({
                    "target": t, "format": f, "cdr_percent_X": x, "n": n,
                    "success_%": round(float((vals > 0.7).mean()*100), 1) if n else np.nan,
                    "mean_best_iptm": round(float(np.mean(vals)), 3) if n else np.nan,
                    "max_iptm": round(float(np.max(vals)), 3) if n else np.nan,
                })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets",          default="h1ha")
    ap.add_argument("--formats",          default="vhh,scfv")
    ap.add_argument("--gpu",              default=0, type=int)
    ap.add_argument("--num_designs",      default=10, type=int)
    ap.add_argument("--num_cycles",       default=5, type=int)
    ap.add_argument("--num_mpnn_samples", default=2, type=int)
    ap.add_argument("--skip_run",         action="store_true")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",")]
    formats = [f.strip() for f in args.formats.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for t in targets:
            for f in formats:
                for x in X_LEVELS:
                    run_one(t, f, x, args.gpu, args.num_designs, args.num_cycles, args.num_mpnn_samples)

    df = parse(targets, formats)
    print("\n" + "="*70)
    print("CDR percent-X sweep (100=all X default, lower=keep more native CDRs)")
    print("="*70)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "scripts" / "cdr_percent_X_results.csv", index=False)
    print(f"\nSaved to {ROOT/'scripts'/'cdr_percent_X_results.csv'}")


if __name__ == "__main__":
    main()
