import os
import argparse
import sys
sys.path.append("/home/jupyter-yehlin/ProteinHunter/")
from utils.alphafold_utils import run_alphafold_step, run_alphafold_step
from utils.pyrosetta_utils import run_rosetta_step
import shutil
import random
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
    parser.add_argument("--num_designs", default=50, type=int)
    parser.add_argument("--num_cycles", default=5, type=int)
    parser.add_argument("--binder_chain", default="A", type=str)
    parser.add_argument("--min_design_protein_length", default=100, type=int)
    parser.add_argument("--max_design_protein_length", default=150, type=int)
    parser.add_argument("--protein_ids", default="B", type=str)
    parser.add_argument(
        "--protein_seqs",
        default="",
        type=str,
    )
    parser.add_argument("--protein_msas", default="empty", type=str)
    parser.add_argument("--cyclics", default="", type=str)
    parser.add_argument("--ligand_id", default="B", type=str)
    parser.add_argument("--ligand_smiles", default="", type=str)
    parser.add_argument("--ligand_ccd", default="", type=str)
    parser.add_argument(
        "--nucleic_type", default="dna", choices=["dna", "rna"], type=str
    )
    parser.add_argument("--nucleic_id", default="B", type=str)
    parser.add_argument("--nucleic_seq", default="", type=str)
    parser.add_argument(
        "--template_path", default="", type=str
    )  # can be "2VSM", or path(s) to .cif/.pdb, multiple allowed separated by comma
    parser.add_argument("--mediator_chain", default="", type=str)
    parser.add_argument("--template_chain_id", default="", type=str)
    parser.add_argument("--no_potentials", action="store_true")
    parser.add_argument("--diffuse_steps", default=200, type=int)
    parser.add_argument("--recycling_steps", default=3, type=int)
    parser.add_argument("--boltz_model_version", default="boltz2", type=str)
    parser.add_argument(
        "--boltz_model_path",
        default="~/.boltz/boltz2_conf.ckpt",
        type=str,
    )
    parser.add_argument("--ccd_path", default="~/.boltz/mols", type=str)
    parser.add_argument("--randomly_kill_helix_feature", action="store_true")
    parser.add_argument("--negative_helix_constant", default=0.2, type=float)
    parser.add_argument("--logmd", action="store_true")
    parser.add_argument("--save_dir", default="", type=str)
    parser.add_argument("--add_constraints", action="store_true")
    parser.add_argument("--contact_residues", default="", type=str)
    parser.add_argument("--omit_AA", default="C", type=str)
    parser.add_argument("--exclude_P", action="store_true", default=False)
    parser.add_argument("--frac_X", default=0.5, type=float)
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Plot cycles figs per run (requires matplotlib)",
    )

    parser.add_argument(
        "--constraint_target_chain",
        default="B",
        type=str,
        help="Target chain for constraints and contact calculations",
    )

    parser.add_argument(
        "--no_contact_filter",
        action="store_true",
        help="Do not filter or restart for unbound contact residues at cycle 0",
    )
    parser.add_argument("--max_contact_filter_retries", default=6, type=int)
    parser.add_argument("--contact_cutoff", default=15.0, type=float)

    parser.add_argument(
        "--alphafold_dir", default=os.path.expanduser("~/alphafold3"), type=str
    )
    parser.add_argument("--af3_docker_name", default="alphafold3_yc", type=str)
    parser.add_argument(
        "--af3_database_settings", default="~/alphafold3/alphafold3_data_save", type=str
    )
    parser.add_argument(
        "--hmmer_path",
        default="~/.conda/envs/alphafold3_venv",
        type=str,
    )
    parser.add_argument("--use_msa_for_af3", action="store_true")
    parser.add_argument("--work_dir", default="", type=str)

    parser.add_argument("--temperature_start", default=0.05, type=float)
    parser.add_argument("--temperature_end", default=0.001, type=float)
    parser.add_argument("--alanine_bias_start", default=-0.5, type=float)
    parser.add_argument("--alanine_bias_end", default=-0.2, type=float)
    parser.add_argument("--alanine_bias", action="store_true")

    parser.add_argument("--high_iptm_threshold", default=0.8, type=float)
    # --- End Existing Arguments ---
    return parser.parse_args()


def run_downstream_validation(designs_dir, args, num_samples=100):
    """
    For each binder/target design folder in `designs_dir` that contains 'high_iptm_yaml':
      - If high_iptm_yaml has more than 100 YAML files, randomly select 100 and copy them to high_iptm_yaml_random_100,
        and run downstream tasks only on those 100 in the new folder.
      - If there are 100 or fewer YAML files, run downstream tasks on all files in high_iptm_yaml.
    """
    for pdb_folder in os.listdir(designs_dir):
        abs_pdb_dir = os.path.join(designs_dir, pdb_folder)
        if os.path.isdir(abs_pdb_dir):
            high_iptm_yaml_dir = os.path.join(abs_pdb_dir, "high_iptm_yaml")
            random_100_dir = os.path.join(abs_pdb_dir, "high_iptm_yaml_random_100")
            if os.path.exists(high_iptm_yaml_dir):
                yaml_files = [
                    f
                    for f in os.listdir(high_iptm_yaml_dir)
                    if f.endswith('.yaml') or f.endswith('.yml')
                ]
                yaml_count = len(yaml_files)
                if yaml_count == 0:
                    continue
                if yaml_count > num_samples:
                    sampled_yaml_files = random.sample(yaml_files, num_samples)
                    if not os.path.exists(random_100_dir):
                        os.makedirs(random_100_dir, exist_ok=True)
                    # Copy sampled files to random_100_dir
                    for yf in sampled_yaml_files:
                        src = os.path.join(high_iptm_yaml_dir, yf)
                        dst = os.path.join(random_100_dir, yf)
                        shutil.copy2(src, dst)
                    print(
                        f"{pdb_folder}: Created {random_100_dir} with 100 sampled yaml files (of {yaml_count} total)."
                    )
                    run_downstream_for_yaml_dir(args, abs_pdb_dir, random_100_dir)
                else:
                    # Run all in high_iptm_yaml if there are <= 100
                    print(
                        f"{pdb_folder}: {yaml_count} yaml files in {high_iptm_yaml_dir} (≤ 100); using all."
                    )
                    run_downstream_for_yaml_dir(args, abs_pdb_dir, high_iptm_yaml_dir)

def run_downstream_for_yaml_dir(args, save_dir, high_iptm_yaml_dir):
    """
    Performs AlphaFold3 and Rosetta validation for a particular run given its save_dir and high_iptm_yaml_dir.
    """
    # Determine target type dynamically (loosely matching Boltz PH logic, but using current args)
    a = args
    any_ligand_or_nucleic = a.ligand_smiles or a.ligand_ccd or a.nucleic_seq
    if a.protein_ids.strip() and a.protein_seqs.strip():
        target_type = "protein"
    elif a.nucleic_type.strip() and a.nucleic_seq.strip():
        target_type = "nucleic"
    elif any_ligand_or_nucleic:
        target_type = "small_molecule"
    else:
        target_type = "protein"

    print("target_type", target_type)
    success_dir = os.path.join(save_dir, "1_af3_rosetta_validation")
    if os.path.exists(high_iptm_yaml_dir):
        print(f"Starting downstream validation (AlphaFold3 and Rosetta) for: {high_iptm_yaml_dir}")

        af_output_dir, af_output_apo_dir, af_pdb_dir, af_pdb_dir_apo = run_alphafold_step(
            high_iptm_yaml_dir,
            os.path.expanduser(a.alphafold_dir),
            a.af3_docker_name,
            os.path.expanduser(a.af3_database_settings),
            os.path.expanduser(a.hmmer_path),
            success_dir,
            os.path.expanduser(a.work_dir) or os.getcwd(),
            binder_id=a.binder_chain,
            gpu_id=a.gpu_id,
            high_iptm=True,
            use_msa_for_af3=a.use_msa_for_af3,
        )
        # run_rosetta_step(
        #     success_dir,
        #     af_pdb_dir,
        #     af_pdb_dir_apo,
        #     binder_id=a.binder_chain,
        #     target_type=target_type,
        # )

if __name__ == "__main__":
    args = parse_args()
    # Set the base designs_dir, modify if you want to use a different path
    # designs_dir = "/home/jupyter-yehlin/ProteinHunter/bolzgen/results_boltzgen_failed/small_passed_designs"
    # designs_dir = "/home/jupyter-yehlin/ProteinHunter/results_boltz/1TNF_mix_aa_percent_X_70"
    # designs_dir = "/home/jupyter-yehlin/Pairformer/one_shot_diff/results/1OP0_3S69_alanine_bias_frac_X_05_tie_cycle_1"
    # designs_dir = "/home/jupyter-yehlin/ProteinHunter/bolzgen/results_boltzgen_failed/3apu"
    # designs_dir = "/home/jupyter-yehlin/Pairformer/one_shot_diff/results/3GBO_2DW0_alanine_bias_beta_bias_frac_X_07_tie_cycle_1"
    # run_downstream_for_yaml_dir(args, designs_dir, os.path.join(designs_dir, "high_iptm_yaml"))
    # designs_dir = "/home/jupyter-yehlin/Pairformer/one_shot_diff/results/3GBO_2DW0_alanine_bias_frac_X_1_tie_cycle_1"
    # run_downstream_for_yaml_dir(args, designs_dir, os.path.join(designs_dir, "high_iptm_yaml"))
    # designs_dir = "/home/jupyter-yehlin/Pairformer/one_shot_diff/results/3GBO_2DW0_alanine_bias_frac_X_05_tie_cycle_1"
    # run_downstream_for_yaml_dir(args, designs_dir, os.path.join(designs_dir, "high_iptm_yaml"))
    designs_dir = "/data/yehlin/ProteinHunter/nipha_af3"

    args.alphafold_dir = os.path.expanduser("/home/jupyter-yehlin/alphafold3")
    args.af3_docker_name = "alphafold3_yc"
    args.af3_database_settings = os.path.expanduser("/home/jupyter-yehlin/alphafold3/alphafold3_data_save")
    args.hmmer_path = os.path.expanduser("/home/jupyter-yehlin/.conda/envs/alphafold3_venv")


    run_downstream_for_yaml_dir(args, designs_dir, os.path.join(designs_dir, "yaml_files"))
    # run_downstream_validation(designs_dir, args)