"""
Filter designs where both ipsae_min_AB > threshold and ipsae_min_AC > threshold,
then copy their structures to a high_ipsae_both directory.

Data source: summary_all_runs.csv (contains per-interface ipsae_min_AB / ipsae_min_AC)
Structures: first tries high_quality_structures/, falls back to sample_pdb_name paths.
"""

import os
import shutil
import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Filter designs by ipsae_min_AB and ipsae_min_AC thresholds"
    )
    parser.add_argument(
        "--results_dir",
        default="af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v3",
        help="Path to the AF3 results directory",
    )
    parser.add_argument(
        "--threshold_ab", type=float, default=0.55,
        help="Minimum ipsae_min_AB value (default: 0.6)",
    )
    parser.add_argument(
        "--threshold_ac", type=float, default=0.55,
        help="Minimum ipsae_min_AC value (default: 0.6)",
    )
    parser.add_argument(
        "--output_dir", default=None,
        help="Output directory for filtered structures (default: <results_dir>/high_ipsae_both)",
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    summary_csv = os.path.join(results_dir, "summary_all_runs_2.csv")
    hq_csv = os.path.join(results_dir, "high_quality_designs.csv")
    output_dir = args.output_dir or os.path.join(results_dir, "high_ipsae_both")
    # Load summary (contains per-interface ipsae values)
    print(f"Loading {summary_csv}")
    summary = pd.read_csv(summary_csv, on_bad_lines="skip")

    # Load high-quality designs for structure path lookup
    print(f"Loading {hq_csv}")
    hq = pd.read_csv(hq_csv)

    print(f"\nTotal designs in summary:        {len(summary)}")
    print(f"Total high-quality designs:      {len(hq)}")
    print(f"Max ipsae_min_AB:                {summary['ipsae_min_AB'].max():.4f}")
    print(f"Max ipsae_min_AC:                {summary['ipsae_min_AC'].max():.4f}")

    # Apply filter
    print("summary: ", len(summary))
    print("ipsae_min_AB: ", summary["ipsae_min_AB"].min(), summary["ipsae_min_AB"].max())
    print("ipsae_min_AC: ", summary["ipsae_min_AC"].min(), summary["ipsae_min_AC"].max())
    mask = (summary["ipsae_min_AB"] > args.threshold_ab) & (summary["ipsae_min_AC"] > args.threshold_ac)
    filtered = summary[mask].copy()
    print("filtered designs: ", len(filtered))

    print(f"\nDesigns with ipsae_min_AB > {args.threshold_ab} AND "
          f"ipsae_min_AC > {args.threshold_ac}: {len(filtered)}")

    if len(filtered) == 0:
        print("\nNo designs pass the filter.")
        print("Hint: try a lower threshold, e.g. --threshold_ab 0.5 --threshold_ac 0.5")
        return

    # Show filtered designs
    display_cols = ["iteration", "cycle", "seed", "mpnn_sample_idx",
                    "ipsae_min_AB", "ipsae_min_AC", "ipsae_min", "iptm"]
    available = [c for c in display_cols if c in filtered.columns]
    print("\nFiltered designs:")
    print(filtered[available].to_string(index=False))

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nCopying structures to: {output_dir}")

    # Build a lookup from hq: (seed, cycle, mpnn_sample_idx) -> structure_path
    hq_lookup = {}
    for _, row in hq.iterrows():
        key = (int(row["seed"]), int(row["cycle"]), int(row["mpnn_sample_idx"]))
        hq_lookup[key] = row["structure_path"]

    copied = 0
    missing = 0
    for _, row in filtered.iterrows():
        iteration = int(row["iteration"])
        seed = int(row["seed"])
        cycle = int(row["cycle"])
        mpnn_idx = int(row["mpnn_sample_idx"])

        # Try 1: match to high_quality_structures by (seed, cycle, mpnn_idx)
        src = None
        hq_path = hq_lookup.get((seed, cycle, mpnn_idx))
        if hq_path and os.path.exists(hq_path):
            src = hq_path

        # Try 2: canonical path in design_iteration-N/cycle-{cycle-1}-sample-{mpnn_idx}.pdb
        if src is None:
            folder_cycle = cycle - 1
            candidate = os.path.join(
                results_dir,
                f"design_iteration-{iteration}",
                f"cycle-{folder_cycle}-sample-{mpnn_idx}.pdb",
            )
            if os.path.exists(candidate):
                src = candidate

        # Try 3: fall back to sample_pdb_name from summary (may be stale)
        if src is None:
            sample_path = row.get("sample_pdb_name", "")
            if pd.notna(sample_path) and os.path.exists(str(sample_path)):
                src = sample_path

        if src is None:
            print(f"  WARNING: structure not found for iter={iteration}, "
                  f"cycle={cycle}, seed={seed}, mpnn={mpnn_idx}")
            missing += 1
            continue

        dst = os.path.join(output_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        print(f"  Copied: {os.path.basename(src)}  "
              f"(AB={row['ipsae_min_AB']:.3f}, AC={row['ipsae_min_AC']:.3f})")
        copied += 1

    print(f"\nDone. Copied {copied} structures, {missing} not found.")

    # Save filtered CSV
    out_csv = os.path.join(output_dir, "high_ipsae_both_designs.csv")
    filtered.to_csv(out_csv, index=False)
    print(f"Saved filtered CSV: {out_csv}")


if __name__ == "__main__":
    main()
