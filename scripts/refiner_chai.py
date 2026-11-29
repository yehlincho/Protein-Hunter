import os
import sys
import gc
import re
import torch
import argparse
import py2Dmol
from chai_ph.pipeline import optimize_protein_design, sample_seq, is_smiles, clean_protein_sequence
from chai_ph.predict import ChaiFolder
from LigandMPNN.wrapper import LigandMPNNWrapper

from Bio.PDB import MMCIFParser, PDBParser
import numpy as np
import glob

# Amino acid 3-letter to 1-letter code conversion dict
RESTYPE_3TO1 = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
    "MSE": "M",  # Selenomethionine maps to Methionine
}


def extract_sequence_from_structure(structure_file, chain_id="A"):
    """
    Extracts 1-letter amino acid sequence for a specific chain from a PDB or CIF file.
    """
    # Determine file type and use appropriate parser
    if structure_file.lower().endswith(".cif"):
        parser = MMCIFParser(QUIET=True)
    elif structure_file.lower().endswith(".pdb"):
        parser = PDBParser(QUIET=True)
    else:
        raise ValueError("File must be either .cif or .pdb format")

    structure = parser.get_structure("structure", structure_file)
    sequence = []

    model = structure[0]

    if chain_id in model:
        chain = model[chain_id]
        for residue in chain:
            res_name = residue.resname.strip().upper()
            if "CA" in residue and res_name in RESTYPE_3TO1:
                sequence.append(RESTYPE_3TO1[res_name])
            elif res_name not in RESTYPE_3TO1:
                # Handle non-canonical residues by skipping or using 'X' if appropriate
                if "CA" in residue:
                    sequence.append("X")

    if not sequence:
        raise ValueError(f"Chain {chain_id} not found or contains no C-alpha atoms in {structure_file}")

    return "".join(sequence)

def main():
    parser = argparse.ArgumentParser(
        description="Refine protein binder designs from a folder of mmCIF files."
    )
    parser.add_argument(
        "--cif_dir",
        type=str,
        required=True,
        help="Directory containing input .cif files to process"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./results_chai_refiner",
        help="Output directory for results"
    )
    parser.add_argument(
        "--binder_chain",
        type=str,
        default="A",
        help="which chain to extract sequence from the cif file for the binder"
    )
    parser.add_argument(
        "--target_chain",
        type=str,
        default="B",
        help="which chain to extract sequence from the cif file for the target"
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=1,
        help="GPU id to use (default: 1)"
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=2,
        help="Number of trials to run (default: 1)"
    )
    parser.add_argument(
        "--n_cycles",
        type=int,
        default=7,
        help="Number of cycles to run (default: 8)"
    )
    parser.add_argument(
        "--n_recycles",
        type=int,
        default=3,
        help="Number of recycles to run (default: 3)"
    )


    parser.add_argument(
        "--cyclic",
        action="store_true",
        default=False,
        help="Enable cyclic topology for the designed chain."
    )
    parser.add_argument(
        "--hysteresis_mode",
        type=str,
        default="templates",
        choices=["templates", "esm", "partial_diffusion", "none"],
        help="Strategy for template/feature reuse to guide folding (hysteresis)."
    )
    parser.add_argument(
        "--repredict",
        action="store_true",
        default=True,
        help="Re-predict final best structure without templates for validation."
    )
    parser.add_argument(
        "--omit_aa",
        type=str,
        default="C",
        help="Amino acid types to omit from design (e.g., 'C')."
    )
    parser.add_argument(
        "--bias_aa",
        type=str,
        default="",
        help="Amino acid types to bias (e.g., 'A:-2.0,P:-1.0')."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Temperature for the design."
    )
    parser.add_argument(
        "--scale_temp_by_plddt",
        action="store_true",
        default=False,
        help="Scale temperature inversely by pLDDT for focused design."
    )

    parser.add_argument(
        "--n_diff_steps",
        type=int,
        default=200,
        help="Number of diffusion steps for the design."
    )
    parser.add_argument(
        "--high_iptm_threshold",
        type=float,
        default=0.8,
        help="High IPTM threshold for the design."
    )
    parser.add_argument(
        "--show_visual",
        action="store_true",
        default=False,
        help="Show interactive py3Dmol visualization during the run."
    )
    parser.add_argument(
        "--render_freq",
        type=int,
        default=10,
        help="Visualization refresh frequency (diffusion steps)."   
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=False,
        help="Plot cycles figs per run (requires matplotlib)."
    )
    # Add additional parameters as desired...

    args = parser.parse_args()

    gpu_id = args.gpu_id
    work_dir = os.getcwd()
    folder = ChaiFolder(device=f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    designer = LigandMPNNWrapper(os.path.join(work_dir, "LigandMPNN/run.py"))

    # Directory containing the CIF files (set from command-line)
    cif_dir = args.cif_dir
    out_parent = args.out_dir
    os.makedirs(out_parent, exist_ok=True)

    binder_chain = args.binder_chain
    target_chain = args.target_chain
    cyclic = args.cyclic
    n_trials = args.n_trials
    n_cycles = args.n_cycles
    n_recycles = args.n_recycles
    n_diff_steps = args.n_diff_steps
    hysteresis_mode = args.hysteresis_mode
    repredict = args.repredict
    omit_aa = args.omit_aa
    bias_aa = args.bias_aa
    temperature = args.temperature
    scale_temp_by_plddt = args.scale_temp_by_plddt
    high_iptm_threshold = args.high_iptm_threshold
    show_visual = args.show_visual
    render_freq = args.render_freq
    plot = args.plot

    # Gather all CIF files in directory
    cif_files = sorted(glob.glob(os.path.join(cif_dir, "*.cif")))
    if not cif_files:
        print(f"No CIF files found in {cif_dir}")
        sys.exit(1)
    else:
        print(f"Found {len(cif_files)} CIF files in {cif_dir}")

    for cif_idx, initial_design_path in enumerate(cif_files):
        print(f"\n=== Processing {initial_design_path} ({cif_idx+1} of {len(cif_files)}) ===")

        # Use basename for unique jobname
        base_name = os.path.basename(initial_design_path)
        jobname = re.sub(r'\W+', '', os.path.splitext(base_name)[0])

        binder_seq = extract_sequence_from_structure(initial_design_path, binder_chain)
        binder_length = len(binder_seq)
        target_seq = extract_sequence_from_structure(initial_design_path, target_chain)
        target_pdb = None
        target_pdb_chain = None

        print(f"Binder: {binder_seq}")
        print(f"Target: {target_seq}")

        # prepare jobname (unique)
        def check(folder): return os.path.exists(folder)
        jobname_tmp = jobname
        if check(os.path.join(out_parent, jobname_tmp)):
            n = 0
            while check(os.path.join(out_parent, f"{jobname_tmp}_{n}")):
                n += 1
            jobname_tmp = f"{jobname_tmp}_{n}"
        jobname = jobname_tmp

        binder_mode = "none"
        if is_smiles(target_seq):
            binder_mode = "ligand"
        else:
            target_seq = clean_protein_sequence(target_seq)
            if target_seq == "":
                target_seq = None
            else:
                binder_mode = "protein"

        omit_AA = clean_protein_sequence(omit_aa)
        bias_AA = bias_aa
        if omit_AA == "": omit_AA = None
        if bias_AA == "": bias_AA = None

        if show_visual:
            viewer = py2Dmol.view((600, 400), color="plddt")
            viewer.show()
        else:
            viewer = None

        #####################
        # hysteresis_mode opts
        #####################
        opts = dict(use_esm=False,
                    use_esm_target=binder_mode == "protein",
                    pde_cutoff_intra=0.0,
                    pde_cutoff_inter=0.0,
                    partial_diffusion=0.0)
        if hysteresis_mode == "templates":
            opts["pde_cutoff_intra"] = 1.5
            opts["pde_cutoff_inter"] = 3.0
        elif hysteresis_mode == "esm":
            opts["use_esm"] = True
            opts["use_esm_target"] = True
        elif hysteresis_mode == "partial_diffusion":
            opts["partial_diffusion"] = 0.5

        # Initialize folder and designer if not available
        if "folder" not in locals() or folder is None:
            folder = ChaiFolder(device="cuda:0" if torch.cuda.is_available() else "cpu")
        if "designer" not in locals() or designer is None:
            designer = LigandMPNNWrapper()

        X = []
        for t in range(n_trials):
            if viewer is not None:
                viewer.new_obj()
            prefix = os.path.join(out_parent, jobname, f"run_{t}")
            x = optimize_protein_design(
                folder,
                designer,
                initial_seq=binder_seq,
                target_seq=target_seq,
                target_pdb=target_pdb,
                target_pdb_chain=target_pdb_chain,
                prefix=prefix,
                n_steps=n_cycles,
                num_trunk_recycles=n_recycles,
                num_diffn_timesteps=n_diff_steps,
                num_diffn_samples=1,
                temperature=temperature,
                scale_temp_by_plddt=scale_temp_by_plddt,
                use_alignment=True,
                align_to="all",
                randomize_template_sequence=True,
                high_iptm_threshold=high_iptm_threshold,
                omit_AA=omit_AA,
                bias_AA=bias_AA,
                cyclic=cyclic,
                verbose=False,
                viewer=viewer,
                render_freq=render_freq,
                final_validation=repredict,
                plot=plot,
                **opts
            )
            X.append(x)

            folder.full_cleanup()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        #########################
        # restore best of best for this cif
        #########################
        best_sco = 0
        best_n = None
        if X:
            for n, x in enumerate(X):
                if x and x.get("state") and x["state"].result and "ranking_score" in x["state"].result:
                    if x["state"].result["ranking_score"] > best_sco:
                        best_sco = x["state"].result["ranking_score"]
                        best_n = n
                else:
                    print(f"Warning: Skipping trial {n} for best selection due to missing data.")
            if best_n is not None:
                folder.restore_state(X[best_n]["state"])
        else:
            print("Warning: No successful trials completed for", jobname)

        # (Optional: Can save best structure or summary for this CIF after here if desired)

if __name__ == "__main__":
    # Example usage:
    # To process protein binder designs in the specified directory, run:
    #
    # python refiner_chai.py --cif_dir /home/jupyter-yehlin/boltzgen/workbench/2vsmprot_binder_contact/final_ranked_designs/final_30_designs --gpu_id 1 --out_dir ./results_chai_refiner/2vsmprot_binder_contact --temperature 0.05
    #
    # This will output results to './results_chai_refiner' by default.
    main()
