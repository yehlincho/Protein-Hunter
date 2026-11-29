import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boltz_ph.pipeline import ProteinHunter_Boltz

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

# Keep parse_args() here for CLI functionality
def parse_args():
    parser = argparse.ArgumentParser(
        description="Boltz protein design with cycle optimization"
    )
    # --- Existing Arguments (omitted for brevity, keep all original args) ---
    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--grad_enabled", action="store_true", default=False)
    parser.add_argument("--name", default="target_name_is_missing", type=str)
    parser.add_argument(
        "--mode", default="binder", choices=["binder", "unconditional"], type=str
    )
    parser.add_argument("--num_designs", default=10, type=int)
    parser.add_argument("--num_cycles", default=6, type=int)
    parser.add_argument("--num_mpnn_samples", default=2, type=int)  # 2: campaign drivers pass 2 or 3 in 89 of 98 call sites; 1 was never used in practice
    parser.add_argument("--cyclic", action="store_true", default=False, help="Enable cyclic peptide design.")
    parser.add_argument("--min_protein_length", default=100, type=int)
    parser.add_argument("--max_protein_length", default=150, type=int)
    parser.add_argument("--seq", default="", type=str)
    parser.add_argument("--binder_type", default="protein", choices=["antibody", "protein", "dna", "rna"], type=str)
    parser.add_argument("--mpnn_model", default="auto", choices=["auto", "soluble_mpnn", "abmpnn", "ligand_mpnn"],
                        help="MPNN model to use. 'auto' selects soluble_mpnn for protein/antibody, ligand_mpnn when a ligand is present.")
    parser.add_argument("--mpnn_seed", default=111, type=int,
                        help="MPNN sampling seed. Fixed at 111 historically. Set -1 to vary the seed "
                             "per cycle/design (more sampling diversity across the campaign).")
    parser.add_argument("--cdr_percent_X", default=100, type=int,
                        help="Antibody mode only: percent of CDR positions masked to X (redesigned). "
                             "100 = all CDRs redesigned (default/original). <100 keeps a random "
                             "(100-cdr_percent_X)%% of CDR residues native AND fixed, so only the "
                             "masked fraction is redesigned. Reproducible (seed 111).")
    parser.add_argument("--msa_binder", action="store_true", default=False,
                        help="Antibody mode: give the binder (antibody) chain a framework MSA in boltz "
                             "too (default is single-sequence). Experimental — for testing whether the "
                             "antibody MSA helps boltz (it already scores antibodies well single-seq).")
    parser.add_argument("--refiner_mode", action="store_true", default=False)
    parser.add_argument(
        "--protein_seqs",
        default="",
        type=str,
    )
    parser.add_argument("--msa_mode", default="mmseqs", choices=["single", "mmseqs"], type=str)

    parser.add_argument("--ligand_smiles", default="", type=str)
    parser.add_argument("--ligand_ccd", default="", type=str)
    parser.add_argument(
        "--nucleic_type", default="dna", choices=["dna", "rna"], type=str
    )
    parser.add_argument("--nucleic_seq", default="", type=str)
    parser.add_argument("--template_for_binder", action="store_true", default=False)
    parser.add_argument(
        "--template_path", default="", type=str
    )  #pdb code or path(s) to .cif/.pdb, multiple allowed separated by colon or comma
    parser.add_argument(
        "--template_cif_chain_id", default="", type=str
    )  # for mmCIF files, the chain id to use for the template (for alignment)
    parser.add_argument("--diffuse_steps", default=200, type=int)
    parser.add_argument("--recycling_steps", default=3, type=int)
    parser.add_argument("--boltz_model_version", default="boltz2", type=str)
    parser.add_argument(
        "--boltz_model_path",
        default="~/.boltz/boltz2_conf.ckpt",
        type=str,
    )
    parser.add_argument("--ccd_path", default="~/.boltz/mols", type=str)
    parser.add_argument("--randomly_kill_helix_feature", action="store_true", default=False)
    parser.add_argument("--negative_helix_constant", default=0.2, type=float)
    parser.add_argument(
        "--mask_inter_chain_pair_features",
        action="store_true",
        default=False,
        help="Zero out pairformer pair features between non-binder target chains (e.g. EGFR-MET). "
             "Prevents the model from assuming inter-target interactions during design.",
    )
    parser.add_argument(
        "--masked_chain_pairs",
        default="",
        type=str,
        help="Colon-separated chain pairs whose pairwise features should be masked, e.g. 'B,C:B,D'. "
             "Used together with --mask_inter_chain_pair_features.",
    )
    parser.add_argument("--logmd", action="store_true", default=False)
    parser.add_argument("--save_dir", default="", type=str)
    parser.add_argument("--omit_AA", default="C", type=str)
    parser.add_argument("--exclude_P", action="store_true", default=False)
    parser.add_argument("--percent_X", default=70, type=int)
    # How the binder sequence is seeded for the FIRST (cycle-0) structure prediction only.
    # From cycle 1 on the binder is always the discrete sequence MPNN designed -- one-hot,
    # never re-randomised. Fully optional: "random" is the long-standing default.
    #   random : percent_X UNK placeholders + random amino acids  (sample_seq)
    #   gumbel : res_type seeded with softmax(scale * Gumbel) over the 20 canonical AAs,
    #            as in BoltzDesign / BoltzHunter (pose.py::_gumbel_res_type)
    parser.add_argument("--init_mode", choices=["random", "gumbel"], default="random",
                        help="Binder init for the cycle-0 prediction only (default: random)")
    parser.add_argument("--gumbel_scale", type=float, default=2.0,
                        help="Sharpness of the softmax(Gumbel) init. BoltzHunter uses 2.0 for "
                             "protein targets, 1.0 for ligand/metal. Only used with "
                             "--init_mode gumbel")
    parser.add_argument("--min_gumbel_scale", type=float, default=None,
                        help="Min gumbel scale when randomising per run (inclusive). Set with "
                             "--max_gumbel_scale to draw a fresh scale for every design run, "
                             "which overrides --gumbel_scale. Mirrors --min/--max_percent_X.")
    parser.add_argument("--max_gumbel_scale", type=float, default=None,
                        help="Max gumbel scale when randomising per run (inclusive).")
    parser.add_argument("--gumbel_omit", default="C",
                        help="Amino acids excluded from the Gumbel simplex (default: C)")
    parser.add_argument("--gumbel_seed", type=int, default=None,
                        help="Seed for the Gumbel draw (default: per-run seed)")
    parser.add_argument("--min_percent_X", default=None, type=int, help="Min percent_X when randomizing (inclusive). If set with --max_percent_X, overrides --percent_X.")
    parser.add_argument("--max_percent_X", default=None, type=int, help="Max percent_X when randomizing (inclusive).")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Plot cycles figs per run (requires matplotlib)",
    )
    parser.add_argument(
        "--contact_chains", 
        default="A,B", 
        type=str,
        help="Specify which chains must contact the binder, target chain and binder chain separated by comma"
    )
    parser.add_argument(
        "--contact_residues", 
        default="", 
        type=str,
        help="Specify which target chain residues must contact the binder (currently only supports protein contacts). For more than two chains, separate by |, e.g., '1,2,5,10 | 3,5,10'."
    )
    parser.add_argument(
        "--no_contact_filter",
        action="store_true",
        help="Do not filter or restart for unbound contact residues at cycle 0",
    )
    parser.add_argument("--max_contact_filter_retries", default=6, type=int)
    parser.add_argument("--contact_cutoff", default=15.0, type=float)

    parser.add_argument(
            "--motif_scaffolding", action="store_true", default=False, help="Enable motif scaffolding design mode."
        )
    parser.add_argument(
        "--motif_positions",
        default="",
        type=str,
        help="JSON string or comma-separated list of motif position ranges for scaffolding. E.g., '31-45,63-106'."
    )
    parser.add_argument(
        "--motif_fixed_positions",
        default="",
        type=str,
        help="Comma-separated list of motif fixed positions. E.g., '10,12,14'. These positions will not be redesigned during motif scaffolding. Default is empty, fixing all residues in the motifs."
    )
    parser.add_argument(
        "--gap_between_motifs", default=8, type=int, help="Minimum number of 'X' residues between randomized motifs."
    )
    parser.add_argument(
        "--exclude_terminal_gaps", action="store_true", default=False,
        help="Do not allow gap insertion at the N- or C-terminus during motif scaffolding.",
    )


    parser.add_argument(
        "--validate_with",
        default="af3",
        choices=["none", "af3", "af2", "boltz", "chai", "esmfold2"],
        help="Validation model to run after design (default: af3). af2 uses ColabFold (free AF2 weights). "
             "esmfold2 runs the ESMFold2 validator in its own conda env.",
    )

    # temp and bias params
    parser.add_argument("--temperature", default=0.1, type=float)
    parser.add_argument("--alanine_bias_start", default=-0.5, type=float)
    parser.add_argument("--alanine_bias_end", default=-0.1, type=float)
    parser.add_argument("--alanine_bias", action="store_true")
    parser.add_argument("--use_argmax_mpnn", action="store_true", default=False,
                        help="Use argmax over log_probs instead of stochastic sampling (boltzcycle_af3 approach).")
    parser.add_argument("--high_iptm_threshold", default=0.8, type=float)
    parser.add_argument("--high_ipsae_threshold", default=0.7, type=float)
    parser.add_argument("--get_best_ipsae", action="store_true", default=False)
    parser.add_argument("--high_plddt_threshold", default=0.8, type=float)
    parser.add_argument("--max_alanine_percentage", default=0.2, type=float)
    parser.add_argument(
        "--use_hbdesigner", action="store_true", default=False,
        help="Optionally run HBDesigner after each MPNN round to add an H-bond "
             "network candidate to the sample pool (requires hbdesigner installed).",
    )
    parser.add_argument("--hbdesigner_n_samples", default=100, type=int,
                        help="HBDesigner: number of network samples before packing.")
    parser.add_argument("--hbdesigner_top_k", default=1, type=int,
                        help="HBDesigner: top-k designs to keep (we use the best one).")
    parser.add_argument("--hbdesigner_n_res", default=3, type=int, choices=[2,3,4,5,6],
                        help="HBDesigner: H-bond network size in residues.")
    # --- Shape container potential (optional) ---
    parser.add_argument(
        "--shape_obj_file", default=None, type=str,
        help="Path to .obj mesh file for shape-guided design (ShapeContainerPotential). "
             "If not set, no shape guidance is applied.",
    )
    parser.add_argument("--shape_voxel_size", default=1.5, type=float,
                        help="Voxel resolution in Å for SDF grid (default 1.5)")
    parser.add_argument("--shape_sdf_weight", default=1.0, type=float,
                        help="Weight for SDF outside-mesh loss (default 1.0)")
    parser.add_argument("--shape_chamfer_weight", default=0.5, type=float,
                        help="Weight for Chamfer interior distribution loss (default 0.5)")
    parser.add_argument("--shape_guidance_weight", default=0.5, type=float,
                        help="Gradient scale applied by the Boltz sampler (default 0.5)")
    parser.add_argument("--shape_guidance_interval", default=4, type=int,
                        help="Apply shape gradient every N diffusion steps (default 4)")
    # --- End Existing Arguments ---

    return parser.parse_args()

def print_args(args):
    print("="*40)
    print("Design Configuration:")
    for k, v in vars(args).items():
        print(f"{k:30}: {v}")
    print("="*40)

def main():
    args = parse_args()
    # Pretty print each argument in a row for better visualization
    print_args(args)
    protein_hunter = ProteinHunter_Boltz(args)
    protein_hunter.run_pipeline()

if __name__ == "__main__":
    main()
