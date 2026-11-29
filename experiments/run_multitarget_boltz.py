"""
boltz_ph multi-target abmpnn-vs-soluble CDR-redesign sweep.

Runs, for the requested targets/formats/models, boltz_ph antibody CDR redesign
(fixed MPNN seed=111) and reports design-level best-iPTM success rates.

Usage (one target per GPU for parallelism):
  conda run -n proteinhunter python experiments/run_multitarget_boltz.py --targets pdl1  --gpu 0
  conda run -n proteinhunter python experiments/run_multitarget_boltz.py --targets il7ra --gpu 1
  ...
  conda run -n proteinhunter python experiments/run_multitarget_boltz.py --skip_run   # parse all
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
OUT = ROOT / "results_comparison" / "multitarget_boltz"


def run_one(target, fmt, model, gpu, num_designs, num_cycles, num_mpnn_samples):
    name = f"{target}_{fmt}_{model}"
    save = OUT / name
    cmd = [
        sys.executable, str(BOLTZ_DESIGN),
        "--name",             name,
        "--binder_type",      "antibody",
        "--seq",              BINDERS[fmt],
        "--protein_seqs",     TARGETS[target],
        "--mpnn_model",       model,
        "--mpnn_seed",        "111",
        "--num_designs",      str(num_designs),
        "--num_cycles",       str(num_cycles),
        "--num_mpnn_samples", str(num_mpnn_samples),
        "--gpu_id",           str(gpu),
        "--save_dir",         str(save),
        "--msa_mode",         "mmseqs",   # generate a real target MSA (colabfold)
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


def parse_all(targets, formats, models):
    rows = []
    for t in targets:
        for f in formats:
            for m in models:
                name = f"{t}_{f}_{m}"
                vals = best_iptm_per_design(OUT / name / "summary_all_runs.csv")
                n = len(vals)
                rows.append({
                    "pipeline": "boltz", "target": t, "format": f, "model": m,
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
    ap.add_argument("--num_designs",      default=10, type=int)
    ap.add_argument("--num_cycles",       default=5, type=int)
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
    print("BOLTZ multi-target results")
    print("="*70)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "scripts" / "multitarget_boltz_results.csv", index=False)
    print(f"\nSaved to {ROOT/'scripts'/'multitarget_boltz_results.csv'}")


if __name__ == "__main__":
    main()
