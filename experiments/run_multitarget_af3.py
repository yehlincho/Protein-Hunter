"""
af3_ph multi-target abmpnn-vs-soluble CDR-redesign sweep.

Mirrors run_multitarget_boltz.py but for af3_ph. Uses mmseqs target MSA and
fixed MPNN seed=111 (matching boltz). Run under the af3 conda env with XLA flags.

Usage (one target per GPU):
  AF3_ENV="$(pwd)/.conda/envs/af3"
  CUDA_VISIBLE_DEVICES=0 conda run --prefix "$AF3_ENV" \
      env PATH="${AF3_ENV}/bin:${PATH}" XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
      python experiments/run_multitarget_af3.py --targets pdl1 --gpu 0
  ... python experiments/run_multitarget_af3.py --skip_run    # parse all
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

DESIGNER = ROOT / "af3_ph" / "designer.py"
OUT = ROOT / "results_comparison" / "multitarget_af3"


def run_one(target, fmt, model, gpu, num_designs, num_cycles, num_mpnn_samples):
    name = f"{target}_{fmt}_{model}"
    cmd = [
        sys.executable, str(DESIGNER),
        "--output-dir",          str(OUT / name),
        "--binder-type",         "antibody",
        "--binder-sequence",     BINDERS[fmt],
        "--protein-seq",         TARGETS[target],
        "--protein-msa",         "mmseqs",
        "--mpnn-type",           model,
        "--num-designs",         str(num_designs),
        "--num-cycles",          str(num_cycles),
        "--num-mpnn-samples",    str(num_mpnn_samples),
        "--high-iptm-threshold", "0.7",
        "--validate-with",       "none",
        "--gpu-id",              str(gpu),
    ]
    print(f"\n{'='*70}\naf3 {name}  (GPU {gpu})\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def best_iptm_per_design(csv):
    if not csv.exists():
        return np.array([])
    df = pd.read_csv(csv)
    if "iptm" not in df.columns:
        return np.array([])
    grp = "iteration" if "iteration" in df.columns else ("batch_id" if "batch_id" in df.columns else None)
    return df.groupby(grp)["iptm"].max().values if grp else df["iptm"].values


def parse_all(targets, formats, models):
    rows = []
    for t in targets:
        for f in formats:
            for m in models:
                name = f"{t}_{f}_{m}"
                vals = best_iptm_per_design(OUT / name / "summary_all_runs.csv")
                n = len(vals)
                rows.append({
                    "pipeline": "af3", "target": t, "format": f, "model": m,
                    "n": n,
                    "success_%": round(float((vals > 0.7).mean()*100), 1) if n else np.nan,
                    "mean_best_iptm": round(float(np.mean(vals)), 3) if n else np.nan,
                    "max_iptm": round(float(np.max(vals)), 3) if n else np.nan,
                })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets",          default="pdl1,il7ra,insr,h1ha")
    ap.add_argument("--formats",          default="vhh,scfv")
    ap.add_argument("--models",           default="soluble_mpnn,abmpnn")
    ap.add_argument("--gpu",              default=0, type=int)
    ap.add_argument("--num_designs",      default=5, type=int)
    ap.add_argument("--num_cycles",       default=4, type=int)
    ap.add_argument("--num_mpnn_samples", default=2, type=int)
    ap.add_argument("--skip_run",         action="store_true")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",")]
    formats = [f.strip() for f in args.formats.split(",")]
    models  = [m.strip() for m in args.models.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for t in targets:
            for f in formats:
                for m in models:
                    run_one(t, f, m, args.gpu, args.num_designs, args.num_cycles, args.num_mpnn_samples)

    df = parse_all(targets, formats, models)
    print("\n" + "="*70)
    print("AF3 multi-target results")
    print("="*70)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "scripts" / "multitarget_af3_results.csv", index=False)
    print(f"\nSaved to {ROOT/'scripts'/'multitarget_af3_results.csv'}")


if __name__ == "__main__":
    main()
