import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    """Parses command-line arguments for ProteinHunter_Chai."""
    parser = argparse.ArgumentParser(
        description="ProteinHunter input options for structure prediction and design cycles."
    )

    # --- Job and Sequence Settings ---
    sequence_group = parser.add_argument_group("Sequence and Job Settings")
    sequence_group.add_argument(
        "--jobname", type=str, default="test", help="Job name for output files and folders."
    )
    sequence_group.add_argument(
        "--percent_X",
        type=int,
        default=70,
        help="Percentage of 'X' residues in the initial sequence (0, 50, or 100).",
    )
    sequence_group.add_argument(
        "--seq", type=str, default="", help="Input sequence for the binder chain (optional). If empty, sequence is randomly sampled."
    )
    sequence_group.add_argument(
        "--binder_type", type=str, default="protein",
        choices=["protein", "antibody"],
        help="'antibody' enables CDR redesign mode: framework fixed, CDRs redesigned each cycle.",
    )
    sequence_group.add_argument(
        "--min_protein_length", type=int, default=100, help="Minimum length of the designed protein chain."
    )
    sequence_group.add_argument(
        "--max_protein_length", type=int, default=150, help="Maximum length of the designed protein chain."
    )
    sequence_group.add_argument(
        "--binder_seq", default="", type=str, help="Initial sequence for the binder chain."
    )
    sequence_group.add_argument(
        "--refiner_mode", action="store_true", default=False, help="Enable refiner mode."
    )
    sequence_group.add_argument(
        "--target_seq",
        type=str,
        default="",
        help="Target sequence (protein) or SMILES (ligand) for binder design (optional).",
    )
    sequence_group.add_argument(
        "--target_pdb",
        type=str,
        default=None,
        help="Optional template PDB file (target_pdb) for design.",
    )
    sequence_group.add_argument(
        "--target_pdb_chain",
        type=str,
        default=None,
        help="Chain ID in template PDB (required if target_pdb provided).",
    )
    sequence_group.add_argument(
        "--cyclic",
        action="store_true",
        default=False,
        help="Enable cyclic topology for the designed chain.",
    )

    # --- Optimization Options ---
    opt_group = parser.add_argument_group("Optimization and Folding Parameters")
    opt_group.add_argument(
        "--n_trials",
        type=int,
        default=10,
        help="Number of independent optimization trials.",
    )
    opt_group.add_argument(
        "--n_cycles",
        type=int,
        default=6,
        help="Number of folding/design optimization cycles (steps).",
    )
    opt_group.add_argument(
        "--n_recycles",
        type=int,
        default=3,
        help="Number of trunk recycles per fold step.",
    )
    opt_group.add_argument(
        "--n_diff_steps",
        type=int,
        default=200,
        help="Diffusion steps for structure sampling.",
    )
    opt_group.add_argument(
        "--hysteresis_mode",
        type=str,
        default="esm",
        choices=["templates", "esm", "partial_diffusion", "none"],
        help="Strategy for template/feature reuse to guide folding (hysteresis).",
    )
    opt_group.add_argument(
        "--repredict",
        action="store_true",
        default=True,
        help="Re-predict final best structure without templates for validation.",
    )

    # --- MPNN Options ---
    mpnn_group = parser.add_argument_group("ProteinMPNN Settings")
    mpnn_group.add_argument(
        "--omit_aa", type=str, default="", help="Amino acid types to omit from design (e.g., 'C')."
    )

    # temp and bias params
    mpnn_group.add_argument("--temperature", default=0.1, type=float)
    mpnn_group.add_argument("--alanine_bias_start", default=-0.5, type=float)
    mpnn_group.add_argument("--alanine_bias_end", default=-0.1, type=float)
    mpnn_group.add_argument("--alanine_bias", action="store_true")

    mpnn_group.add_argument(
        "--scale_temp_by_plddt",
        action="store_true",
        default=False,
        help="Scale MPNN temperature inversely by pLDDT for focused design.",
    )

    # --- Visualization and Hardware Options ---
    vis_group = parser.add_argument_group("Hardware and Visualization")
    vis_group.add_argument(
        "--show_visual",
        action="store_true",
        default=False,
        help="Show interactive py3Dmol visualization during the run.",
    )
    vis_group.add_argument(
        "--render_freq",
        type=int,
        default=100,
        help="Visualization refresh frequency (diffusion steps).",
    )
    vis_group.add_argument(
        "--plot",
        action="store_true",
        default=False,
        help="Plot cycles figs per run (requires matplotlib).",
    )
    vis_group.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use.")


    val_group = parser.add_argument_group("Validation Settings")
    val_group.add_argument(
        "--validate_with",
        default="af3",
        choices=["none", "af3", "af2", "boltz", "chai"],
        help="Validation model to run after design (default: af3). af2 uses ColabFold (free AF2 weights).",
    )
    val_group.add_argument("--high_iptm_threshold", default=0.8, type=float)
    val_group.add_argument("--high_plddt_threshold", default=0.8, type=float)
    val_group.add_argument("--max_alanine_percentage", default=0.2, type=float)
    return parser.parse_args()


def main():
    """Main function to run the ProteinHunter pipeline."""
    args = parse_args()
    # Restrict CUDA to the requested GPU before chai_lab/torch initialize CUDA.
    # Must happen before importing pipeline (which pulls in chai_lab and torch).
    # CUDA_DEVICE_ORDER=PCI_BUS_ID ensures device indices match nvidia-smi;
    # without it, FASTEST_FIRST reorders GPUs and CUDA index N != nvidia-smi index N.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        args.gpu_id = 0  # within the restricted view, device is always index 0
    from chai_ph.pipeline import ProteinHunter_Chai
    protein_hunter = ProteinHunter_Chai(args)
    protein_hunter.run_pipeline()


if __name__ == "__main__":
    main()