"""
Compare abmpnn vs soluble_mpnn for VHH CDR redesign success rate.

Runs boltz_ph with binder_type=antibody under two MPNN models on the PDL1 VHH,
then reports success rate from high_quality_designs.csv.

Usage:
    conda run -n proteinhunter python experiments/compare_abmpnn_vs_solublempnn.py --gpu 0
    conda run -n proteinhunter python experiments/compare_abmpnn_vs_solublempnn.py --gpu 0 --num_designs 20
    conda run -n proteinhunter python experiments/compare_abmpnn_vs_solublempnn.py --skip_run  # parse existing results
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
BOLTZ_DESIGN = ROOT / "boltz_ph" / "design.py"

# ── sequences ─────────────────────────────────────────────────────────────────
PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)
PDL1_VHH = (
    "QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
    "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS"
)

MODELS = [
    ("vhh_soluble_mpnn", "soluble_mpnn"),
    ("vhh_abmpnn",       "abmpnn"),
]


def run_design(name, mpnn_model, gpu, num_designs, num_cycles, num_mpnn_samples, output_dir):
    cmd = [
        sys.executable, str(BOLTZ_DESIGN),
        "--name",             name,
        "--binder_type",      "antibody",
        "--seq",              PDL1_VHH,
        "--protein_seqs",     PDL1,
        "--num_designs",      str(num_designs),
        "--num_cycles",       str(num_cycles),
        "--num_mpnn_samples", str(num_mpnn_samples),
        "--mpnn_model",       mpnn_model,
        "--gpu_id",           gpu,
        "--save_dir",         str(output_dir / name),
        "--msa_mode",         "single",
        "--temperature",      "0.1",
    ]
    print(f"\n{'='*70}")
    print(f"Running boltz_ph  model={mpnn_model}  designs={num_designs}  cycles={num_cycles}")
    print(f"Output: {output_dir / name}")
    print(f"{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def parse_results(output_dir, name, num_designs, num_mpnn_samples):
    """Read high_quality_designs.csv and summary to get pass rate."""
    run_dir  = output_dir / name
    hq_csv   = run_dir / "high_quality_designs.csv"
    summ_csv = run_dir / "summary_all_runs.csv"

    # Total predictions attempted = num_designs runs × num_mpnn_samples per cycle
    # (cycles > 0 produce mpnn sequences; cycle 0 is the seed)
    # Easier: read summary to count total runs
    total_predictions = num_designs * num_mpnn_samples

    if not hq_csv.exists():
        print(f"  No high_quality_designs.csv found at {hq_csv}")
        return None

    hq = pd.read_csv(hq_csv)
    passing = len(hq)

    result = {
        "model":              name.replace("vhh_", ""),
        "total_predictions":  total_predictions,
        "passing":            passing,
        "success_rate_%":     round(passing / total_predictions * 100, 1) if total_predictions else 0,
    }

    if "iptm" in hq.columns and passing > 0:
        result["mean_iptm"]  = round(hq["iptm"].mean(), 3)
        result["max_iptm"]   = round(hq["iptm"].max(), 3)

    if "binder_plddt" in hq.columns and passing > 0:
        result["mean_plddt"] = round(hq["binder_plddt"].mean(), 3)

    # Best iptm from summary
    if summ_csv.exists():
        summ = pd.read_csv(summ_csv)
        if "best_iptm" in summ.columns:
            result["best_iptm"] = round(summ["best_iptm"].max(), 3)

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",              default="0")
    ap.add_argument("--num_designs",      default=10, type=int,
                    help="Number of independent design runs per model")
    ap.add_argument("--num_cycles",       default=5,  type=int)
    ap.add_argument("--num_mpnn_samples", default=2,  type=int,
                    help="MPNN samples per cycle (total predictions = num_designs × num_mpnn_samples)")
    ap.add_argument("--output_dir",       default=str(ROOT / "results_comparison"))
    ap.add_argument("--skip_run",         action="store_true",
                    help="Skip design runs, just parse existing results")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for name, mpnn_model in MODELS:
            run_design(
                name=name,
                mpnn_model=mpnn_model,
                gpu=args.gpu,
                num_designs=args.num_designs,
                num_cycles=args.num_cycles,
                num_mpnn_samples=args.num_mpnn_samples,
                output_dir=out,
            )

    # ── Parse results ──────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)

    rows = []
    for name, mpnn_model in MODELS:
        r = parse_results(out, name, args.num_designs, args.num_mpnn_samples)
        if r:
            rows.append(r)

    if not rows:
        print("No results found. Run without --skip_run first.")
        return

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    if len(df) == 2:
        delta = df.iloc[1]["success_rate_%"] - df.iloc[0]["success_rate_%"]
        winner = "abmpnn" if delta > 0 else "soluble_mpnn"
        print(f"\nabmpnn vs soluble_mpnn success rate: {delta:+.1f}%  →  {winner} wins")

        if "mean_iptm" in df.columns:
            iptm_delta = df.iloc[1]["mean_iptm"] - df.iloc[0]["mean_iptm"]
            print(f"abmpnn vs soluble_mpnn mean iPTM:   {iptm_delta:+.3f}")

    # Save
    out_csv = ROOT / "scripts" / "abmpnn_vs_solublempnn_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
