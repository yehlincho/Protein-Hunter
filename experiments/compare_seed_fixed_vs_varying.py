"""
Test whether boltz's hardcoded MPNN seed=111 helps or hurts success rate,
by comparing fixed seed=111 vs varying seed (per cycle/design).

Same setup as the abmpnn comparison winner: VHH + PD-L1, abmpnn, boltz_ph.
Only the MPNN seed strategy differs.

Usage:
  conda run -n proteinhunter python experiments/compare_seed_fixed_vs_varying.py --gpu 0
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
BOLTZ_DESIGN = ROOT / "boltz_ph" / "design.py"

PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)
VHH = (
    "QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
    "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS"
)

# (name, mpnn_seed)  -1 = vary per cycle/design
RUNS = [
    ("seed_fixed_111", 111),
    ("seed_varying",   -1),
]


def run_design(name, mpnn_seed, gpu, num_designs, num_cycles, num_mpnn_samples, out):
    cmd = [
        sys.executable, str(BOLTZ_DESIGN),
        "--name",             name,
        "--binder_type",      "antibody",
        "--seq",              VHH,
        "--protein_seqs",     PDL1,
        "--mpnn_model",       "abmpnn",
        "--mpnn_seed",        str(mpnn_seed),
        "--num_designs",      str(num_designs),
        "--num_cycles",       str(num_cycles),
        "--num_mpnn_samples", str(num_mpnn_samples),
        "--gpu_id",           str(gpu),
        "--save_dir",         str(out / name),
        "--msa_mode",         "single",
        "--temperature",      "0.1",
    ]
    print(f"\n{'='*70}\nboltz VHH+PD-L1 abmpnn  seed={'varying' if mpnn_seed < 0 else mpnn_seed}\nOutput: {out / name}\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def best_iptm_per_design(csv):
    if not csv.exists():
        return np.array([])
    df = pd.read_csv(csv)
    cyc = [c for c in df.columns if c.startswith("cycle_") and c.endswith("_iptm")]
    return df[cyc].max(axis=1).dropna().values if cyc else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",              default=0, type=int)
    ap.add_argument("--num_designs",      default=10, type=int)
    ap.add_argument("--num_cycles",       default=5, type=int)
    ap.add_argument("--num_mpnn_samples", default=2, type=int)
    ap.add_argument("--output_dir",       default=str(ROOT / "results_comparison" / "seed_fixed_vs_varying"))
    ap.add_argument("--skip_run",         action="store_true")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for name, seed in RUNS:
            run_design(name, seed, args.gpu, args.num_designs,
                       args.num_cycles, args.num_mpnn_samples, out)

    print("\n" + "=" * 70)
    print("RESULTS — fixed seed=111 vs varying seed  (boltz VHH+PD-L1, abmpnn)")
    print("=" * 70)

    rows = []
    for name, seed in RUNS:
        vals = best_iptm_per_design(out / name / "summary_all_runs.csv")
        n = len(vals)
        rows.append({
            "seed_mode":      "fixed_111" if seed >= 0 else "varying",
            "n_designs":      n,
            "success_%":      round(float((vals > 0.7).mean() * 100), 1) if n else np.nan,
            "mean_best_iptm": round(float(np.mean(vals)), 3) if n else np.nan,
            "max_iptm":       round(float(np.max(vals)), 3) if n else np.nan,
            "n_unique_seqs":  None,  # filled below
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    if len(df) == 2 and df["success_%"].notna().all():
        d = df.iloc[1]["success_%"] - df.iloc[0]["success_%"]
        winner = "varying" if d > 0 else ("fixed_111" if d < 0 else "tie")
        print(f"\nvarying vs fixed_111 success rate: {d:+.1f}%  →  {winner}")

    df.to_csv(ROOT / "scripts" / "seed_fixed_vs_varying_results.csv", index=False)
    print(f"\nSaved to {ROOT / 'scripts' / 'seed_fixed_vs_varying_results.csv'}")


if __name__ == "__main__":
    main()
