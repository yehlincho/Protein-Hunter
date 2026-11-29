"""
Test whether af3 is also more conservative than boltz for DE NOVO protein binder
design (not antibody CDR redesign) — i.e. designing a protein binder from scratch.

Runs binder_type=protein / mode=binder in both boltz_ph and af3_ph against the
same target(s), fixed MPNN seed=111, mmseqs target MSA, and compares iPTM.

Usage:
  # boltz (proteinhunter env):
  conda run -n proteinhunter python experiments/compare_denovo_boltz_af3.py --pipeline boltz --targets pdl1 --gpu 0
  # af3 (af3 env + XLA flags):
  ... python experiments/compare_denovo_boltz_af3.py --pipeline af3 --targets pdl1 --gpu 0
  # parse both:
  conda run -n proteinhunter python experiments/compare_denovo_boltz_af3.py --skip_run
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from multitarget_defs import TARGETS

BOLTZ_DESIGN = ROOT / "boltz_ph" / "design.py"
AF3_DESIGN   = ROOT / "af3_ph" / "designer.py"
OUT = ROOT / "results_comparison" / "denovo_boltz_af3"

MIN_LEN, MAX_LEN = 70, 100   # typical de novo minibinder size range


def run_boltz(target, gpu, num_designs, num_cycles, num_mpnn_samples):
    name = f"boltz_{target}_denovo"
    cmd = [
        sys.executable, str(BOLTZ_DESIGN),
        "--name",               name,
        "--binder_type",        "protein",
        "--mode",               "binder",
        "--protein_seqs",       TARGETS[target],
        "--min_protein_length", str(MIN_LEN),
        "--max_protein_length", str(MAX_LEN),
        "--mpnn_seed",          "111",
        "--num_designs",        str(num_designs),
        "--num_cycles",         str(num_cycles),
        "--num_mpnn_samples",   str(num_mpnn_samples),
        "--gpu_id",             str(gpu),
        "--save_dir",           str(OUT / name),
        "--msa_mode",           "mmseqs",
        "--temperature",        "0.1",
    ]
    print(f"\n{'='*70}\nboltz de novo  {target}  (GPU {gpu})\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def run_af3(target, gpu, num_designs, num_cycles, num_mpnn_samples):
    name = f"af3_{target}_denovo"
    cmd = [
        sys.executable, str(AF3_DESIGN),
        "--output-dir",          str(OUT / name),
        "--binder-type",         "protein",
        "--protein-seq",         TARGETS[target],
        "--protein-msa",         "mmseqs",
        "--min-protein-length",  str(MIN_LEN),
        "--max-protein-length",  str(MAX_LEN),
        "--num-designs",         str(num_designs),
        "--num-cycles",          str(num_cycles),
        "--num-mpnn-samples",    str(num_mpnn_samples),
        "--high-iptm-threshold", "0.7",
        "--validate-with",       "none",
        "--gpu-id",              str(gpu),
    ]
    print(f"\n{'='*70}\naf3 de novo  {target}  (GPU {gpu})\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def best_iptm_per_design(csv, pipeline):
    if not csv.exists():
        return np.array([])
    df = pd.read_csv(csv)
    if pipeline == "boltz":
        cyc = [c for c in df.columns if c.startswith("cycle_") and c.endswith("_iptm")]
        return df[cyc].max(axis=1).dropna().values if cyc else np.array([])
    else:
        if "iptm" not in df.columns:
            return np.array([])
        grp = "iteration" if "iteration" in df.columns else ("batch_id" if "batch_id" in df.columns else None)
        return df.groupby(grp)["iptm"].max().values if grp else df["iptm"].values


def parse(targets):
    rows = []
    for pipe in ("boltz", "af3"):
        for t in targets:
            name = f"{pipe}_{t}_denovo"
            vals = best_iptm_per_design(OUT / name / "summary_all_runs.csv", pipe)
            n = len(vals)
            rows.append({
                "pipeline": pipe, "target": t, "n": n,
                "success_%": round(float((vals > 0.7).mean()*100), 1) if n else np.nan,
                "mean_best_iptm": round(float(np.mean(vals)), 3) if n else np.nan,
                "max_iptm": round(float(np.max(vals)), 3) if n else np.nan,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline",         choices=["boltz", "af3"], default="boltz")
    ap.add_argument("--targets",          default="pdl1,il7ra")
    ap.add_argument("--gpu",              default=0, type=int)
    ap.add_argument("--num_designs",      default=10, type=int)
    ap.add_argument("--num_cycles",       default=5, type=int)
    ap.add_argument("--num_mpnn_samples", default=2, type=int)
    ap.add_argument("--skip_run",         action="store_true")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for t in targets:
            if args.pipeline == "boltz":
                run_boltz(t, args.gpu, args.num_designs, args.num_cycles, args.num_mpnn_samples)
            else:
                run_af3(t, args.gpu, args.num_designs, args.num_cycles, args.num_mpnn_samples)

    df = parse(targets)
    print("\n" + "="*70)
    print("DE NOVO protein binder — boltz vs af3")
    print("="*70)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "scripts" / "denovo_boltz_af3_results.csv", index=False)
    print(f"\nSaved to {ROOT/'scripts'/'denovo_boltz_af3_results.csv'}")


if __name__ == "__main__":
    main()
