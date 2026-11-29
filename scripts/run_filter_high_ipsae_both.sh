#!/bin/bash
# Run filter_high_ipsae_both.py with optional argument overrides
# Usage: bash run_filter_high_ipsae_both.sh [--results_dir DIR] [--threshold_ab 0.55] [--threshold_ac 0.55] [--output_dir DIR]

# python /home/jupyter-yehlin/ProteinHunter/filter_high_ipsae_both.py --results_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v3 --threshold_ab 0.55 --threshold_ac 0.55 --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v3/high_ipsae_both
# python /home/jupyter-yehlin/ProteinHunter/filter_high_ipsae_both.py --results_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v2 --threshold_ab 0.55 --threshold_ac 0.55 --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v2/high_ipsae_both
# python /home/jupyter-yehlin/ProteinHunter/filter_high_ipsae_both.py --results_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/EGFR_MET_length_120_to_140 --threshold_ab 0.55 --threshold_ac 0.55 --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/EGFR_MET_length_120_to_140/high_ipsae_both
python /home/jupyter-yehlin/ProteinHunter/scripts/filter_high_ipsae_both.py --results_dir /home/jupyter-yehlin/ProteinHunter/results/af3/EGFR_MET_length_120_to_140_percent_X_70_v4 --threshold_ab 0.55 --threshold_ac 0.55 --output_dir /home/jupyter-yehlin/ProteinHunter/results/af3/EGFR_MET_length_120_to_140_percent_X_70_v4/high_ipsae_both
