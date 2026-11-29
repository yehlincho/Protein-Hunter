#!/bin/bash
# Run Boltz EGFR+MET validation for all three design runs sequentially.
# Usage: bash run_egfr_met_boltz_validation_all.sh [extra args...]
# Example: bash run_egfr_met_boltz_validation_all.sh --device cuda:1

set -e
cd "$(dirname "$0")"

RUNS=(
    # "af3_ph_results/EGFR_MET_length_120_to_140/high_ipsae_both/high_ipsae_both_designs.csv"
    # "af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v2/high_ipsae_both/high_ipsae_both_designs.csv"
    # "af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v3/high_ipsae_both/high_ipsae_both_designs.csv"
    "results/af3/EGFR_MET_length_120_to_140_percent_X_70_v4/high_ipsae_both/high_ipsae_both_designs.csv"
)

for csv in "${RUNS[@]}"; do
    echo ""
    echo "============================================================"
    echo "Running: $csv"
    echo "============================================================"
    python run_egfr_met_boltz_validation.py --input-csv "$csv" "$@"
done

echo ""
echo "All three runs complete."
