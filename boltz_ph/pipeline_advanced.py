import copy
import os
import random
import sys
import shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
import json
import re
import copy

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from LigandMPNN.wrapper import LigandMPNNWrapper
from NAMPNN.wrapper import NAMPNNWrapper
from boltz_ph.constants import CHAIN_TO_NUMBER
from utils.metrics import get_CA_and_sequence # Used implicitly in design.py
from utils.convert import calculate_holo_apo_rmsd, convert_cif_files_to_pdb


from model_utils import (
    binder_binds_contacts,
    clean_memory,
    design_sequence,
    get_boltz_model,
    get_cif,
    load_canonicals,
    plot_from_pdb,
    plot_run_metrics,
    process_msa,
    run_prediction,
    sample_seq,
    save_pdb,
    shallow_copy_tensor_dict,
    smart_split,
    parse_shifted_motifs_arg,
    randomize_motif_positions,
)



def ptm_func(x, d0):
    return 1.0 / (1 + (x / d0)**2)

ptm_func_vec = np.vectorize(ptm_func)

def calc_d0(L, pair_type):
    L = max(27, float(L))
    min_value = 2.0 if pair_type == "nucleic_acid" else 1.0
    d0 = 1.24 * (L - 15)**(1/3) - 1.8
    return max(min_value, d0)

NA_RES = {"DA","DC","DT","DG","A","C","U","G"}

def parse_pdb_atom_line(line):
    """Parse minimal fields needed for ipSAE."""
    atom_name = line[12:16].strip()
    resname   = line[17:20].strip()
    chain     = line[21].strip()
    resnum    = int(line[22:26].strip())
    x = float(line[30:38])
    y = float(line[38:46])
    z = float(line[46:54])
    return atom_name, resname, chain, resnum, np.array([x,y,z])

# ================= IP-SAE FOR PDB =====================
def compute_ipsae_from_pdb(pdb_path, pae_matrix, pae_cutoff=10.0):
    print(f"pae_matrix: {pae_matrix.shape}")

    # ----------- READ PDB CA/CB ATOMS ----------------
    residues = []
    cb_residues = []
    chains = []

    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue

            atom, res, ch, rn, coor = parse_pdb_atom_line(line)

            # CA atoms → residues
            if atom == "CA":
                residues.append({"res": res, "chain": ch, "resnum": rn, "coor": coor})
                chains.append(ch)

            # CB (CA for GLY) → sidechain proxy for distances
            if atom == "CB" or (res == "GLY" and atom == "CA"):
                cb_residues.append({"coor": coor})

    chains = np.array(chains)
    coords = np.array([c["coor"] for c in cb_residues])
    numres = len(residues)
    uniq_chains = np.unique(chains)

    # ----------- DISTANCE MATRIX ----------------------
    dist = np.sqrt(((coords[:,None,:] - coords[None,:,:])**2).sum(2))

    # -------- classify chains (protein or nucleic acid) --------
    chain_type = {}
    for c in uniq_chains:
        idx = np.where(chains == c)[0]
        resnames = [residues[i]["res"] for i in idx]
        chain_type[c] = (
            "nucleic_acid" if any(r in NA_RES for r in resnames) else "protein"
        )

    chain_pair_type = {
        c1: {c2: ("nucleic_acid" if (chain_type[c1]=="nucleic_acid" or chain_type[c2]=="nucleic_acid")
                 else "protein")
             for c2 in uniq_chains if c1 != c2}
        for c1 in uniq_chains
    }

    # ----------- STORAGE OUTPUT -----------------------
    ipsae_d0res_asym = {}
    ipsae_d0chn_asym = {}
    ipsae_d0dom_asym = {}

    # ----------- MAIN LOOP ----------------------------
    for c1 in uniq_chains:
        ipsae_d0res_asym[c1] = {}
        ipsae_d0chn_asym[c1] = {}
        ipsae_d0dom_asym[c1] = {}

        for c2 in uniq_chains:
            if c1 == c2:
                continue

            # residue indices by chain
            idx1 = np.where(chains == c1)[0]
            idx2 = np.where(chains == c2)[0]

            # ---------- d0chn (chain-pair full length) ----------
            Lpair = len(idx1) + len(idx2)
            d0chn = calc_d0(Lpair, chain_pair_type[c1][c2])

            ptm_d0chn = ptm_func_vec(pae_matrix, d0chn)
            valid = pae_matrix < pae_cutoff

            vals_chn = []
            for i in idx1:
                mask = valid[i] & (chains == c2)
                if mask.any():
                    vals_chn.append(ptm_d0chn[i, mask].mean())

            ipsae_d0chn_asym[c1][c2] = max(vals_chn) if vals_chn else 0.0

            # ---------- d0dom (residues passing PAE cutoff) ----------
            n_good = 0
            for i in idx1:
                n_good += np.sum(valid[i] & (chains == c2))
            for i in idx2:
                n_good += np.sum(valid[i] & (chains == c1))

            d0dom = calc_d0(n_good, chain_pair_type[c1][c2])
            ptm_d0dom = ptm_func_vec(pae_matrix, d0dom)

            vals_dom = []
            for i in idx1:
                mask = valid[i] & (chains == c2)
                if mask.any():
                    vals_dom.append(ptm_d0dom[i, mask].mean())

            ipsae_d0dom_asym[c1][c2] = max(vals_dom) if vals_dom else 0.0

            # ---------- d0res (per-residue) ----------
            vals_res = []
            for i in idx1:
                mask = valid[i] & (chains == c2)
                if not mask.any():
                    continue

                d0_res = calc_d0(mask.sum(), chain_pair_type[c1][c2])
                ptm_local = ptm_func_vec(pae_matrix[i], d0_res)
                vals_res.append(ptm_local[mask].mean())

            ipsae_d0res_asym[c1][c2] = max(vals_res) if vals_res else 0.0

    print("ipsae_d0res_asym: ", ipsae_d0res_asym)
    return {
        "ipsae_d0res_asym": ipsae_d0res_asym,
        "ipsae_d0chn_asym": ipsae_d0chn_asym,
        "ipsae_d0dom_asym": ipsae_d0dom_asym,
    }



class InputDataBuilder:
    """Handles parsing command-line arguments and constructing the base Boltz input data dictionary."""

    def __init__(self, args):
        self.args = args
        self.save_dir = (
            args.save_dir if args.save_dir else f"./results_boltz/{args.name}"
        )
        self.protein_hunter_save_dir = f"{self.save_dir}/0_protein_hunter_design"
        os.makedirs(self.protein_hunter_save_dir, exist_ok=True)
        self.motif_scaffolding = args.motif_scaffolding
        self.shifted_motifs = parse_shifted_motifs_arg(args.motif_positions)
        self.original_motif_sequences = {} # Stores motif sequence strings

    # Add a method to get the motif info
    def get_motif_info(self):
        """Returns motif-related parameters."""
        return self.motif_scaffolding, self.shifted_motifs, self.original_motif_sequences

    def _process_sequence_inputs(self):
        """
        Parses and groups protein sequences and MSAs from command line arguments.
        Ensures protein_seqs_list and protein_msas_list are aligned and padded.
        """
        a = self.args
        
        protein_seqs_list = smart_split(a.protein_seqs) if a.protein_seqs else []

        # Handle special "empty" case: --protein_msas "empty" applies to all seqs
        if a.msa_mode == "single":
            protein_msas_list = ["empty"] * len(protein_seqs_list)
        elif a.msa_mode == "mmseqs":
            protein_msas_list = ["mmseqs"] * len(protein_seqs_list)
        else:
            raise ValueError(f"Invalid msa_mode: {a.msa_mode}")

        return protein_seqs_list, protein_msas_list


    def build(self):
        """
        Constructs the base Boltz input data dictionary (sequences, templates, constraints).
        """
        a = self.args

        if a.mode == "unconditional":
            data = self._build_unconditional_data()
            pocket_conditioning = False
        else:
            data, pocket_conditioning = self._build_conditional_data()

        # Sort sequences by chain ID for consistent processing
        data["sequences"] = sorted(
            data["sequences"], key=lambda entry: list(entry.values())[0]["id"][0]
        )

        return data, pocket_conditioning


    def _build_unconditional_data(self):
        """Constructs data for unconditional binder design."""
        a = self.args
        if a.binder_type == "protein":
            data = {
                "sequences": [
                    {
                        "protein": {
                            "id": ["A"],
                            "sequence": "X",
                            "msa": "empty",
                        }
                    }
                ]
            }
        elif a.binder_type == "dna":
            data = {
                "sequences": [
                    {
                        "dna": {
                            "id": ["A"],
                            "sequence": "N",
                        }
                    },
                    {
                        "dna": {
                            "id": ["B"],
                            "sequence": "N",
                        }
                    }
                ]
            }
        elif a.binder_type == "rna":
            data = {
                "sequences": [
                    {
                        "rna": {
                            "id": ["A"],
                            "sequence": "N",
                        }
                    }
                ]
            }
        return data



    def _build_conditional_data(self):
        """Constructs data for conditioned design (binder + target + optional non-protein)."""
        a = self.args
        protein_seqs_list, protein_msas_list = (
            self._process_sequence_inputs()
        )
        sequences = []
        
        # Assign chain IDs to proteins first
        if a.binder_type == "dna":
            start_chain_id = "C"
        else:
            start_chain_id = "B"

        protein_chain_ids = [chr(ord(start_chain_id) + i) for i in range(len(protein_seqs_list))]

        
        # Find next available chain letter
        next_chain_idx = len(protein_chain_ids)
        
        # Handle multiple ligands (SMILES or CCD)
        ligand_chain_ids = []
        if a.ligand_smiles:
            ligand_smiles_list = smart_split(a.ligand_smiles)
            for _ in ligand_smiles_list:
                ligand_chain_ids.append(chr(ord(start_chain_id) + next_chain_idx))
                next_chain_idx += 1
        elif a.ligand_ccd:
            ligand_ccd_list = smart_split(a.ligand_ccd)
            for _ in ligand_ccd_list:
                ligand_chain_ids.append(chr(ord(start_chain_id) + next_chain_idx))
                next_chain_idx += 1
            
        nucleic_chain_id = None
        if a.nucleic_seq:
            nucleic_chain_id = chr(ord(start_chain_id) + next_chain_idx)
            next_chain_idx += 1
        # --- END NEW ---

        # Step 1: Determine canonical MSA for each unique target sequence
        seq_to_indices = defaultdict(list)
        for idx, seq in enumerate(protein_seqs_list):
            if seq:
                seq_to_indices[seq].append(idx)
        
        seq_to_final_msa = {}
        for seq, idx_list in seq_to_indices.items():
            chosen_msa = next(
                (
                    protein_msas_list[i]
                    for i in idx_list
                ),
                None
            )
            chosen_msa = chosen_msa if chosen_msa is not None else ""

            if chosen_msa == "mmseqs":
                pid = protein_chain_ids[idx_list[0]]
                msa_value = process_msa(pid, seq, Path(self.protein_hunter_save_dir))
                seq_to_final_msa[seq] = str(msa_value)
            elif chosen_msa == "empty":
                seq_to_final_msa[seq] = "empty"
            else:
                raise ValueError(f"Invalid msa_mode: {a.msa_mode}")

        # Step 2: Build sequences list for target proteins
        for i, (seq, msa) in enumerate(zip(protein_seqs_list, protein_msas_list)):
            if not seq:
                continue
            pid = protein_chain_ids[i]
            final_msa = seq_to_final_msa.get(seq, "empty")
            sequences.append(
                {
                    "protein": {
                        "id": [pid],
                        "sequence": seq,
                        "msa": final_msa,
                    }
                }
            )

        # Step 3: Add binder chain
        if a.binder_type == "protein":
            # --- NEW MOTIF SCAFFOLDING / DESIGN-FROM-SCRATCH LOGIC ---
            if self.motif_scaffolding:
                # 1. Store original motif sequences and check length
                if not self.shifted_motifs:
                    raise ValueError("--shifted_motifs must be provided for motif scaffolding.")
                
                # Use 'a.seq' if provided, otherwise assume a long 'X' sequence in the YAML
                original_full_sequence = a.seq if a.seq else ("X" * a.max_protein_length) 
                
                # Store sequences
                self.original_motif_sequences["A"] = {}
                for i, motif in enumerate(self.shifted_motifs):
                    motif_seq = original_full_sequence[motif["start_pos"] : motif["end_pos"] + 1]
                    # Check for 'X' in motif sequence (shouldn't be 'X' if a sequence is provided)
                    if 'X' in motif_seq:
                        print(f"Warning: Motif {i+1} has 'X' residues. This suggests the input 'seq' is incorrect or missing.")

                    self.original_motif_sequences["A"][
                        f"motif_{motif['start_pos']}_{motif['end_pos']}"
                    ] = motif_seq

                # The initial sequence for the binder must be a sequence of 'X's 
                # (it will be populated with randomized motifs in _run_design_cycle)
                binder_sequence_placeholder = "X" * a.max_protein_length 
            
            else:
                if a.seq == "":
                    # Design from scratch (initial 'X' sequence)
                    binder_sequence_placeholder = "X"
                else:
                    # Partial design (user-provided sequence with 'X's)
                    binder_sequence_placeholder = a.seq

            sequences.append(
                {
                    "protein": {
                        "id": ["A"],
                        "sequence": binder_sequence_placeholder,
                        "msa": "empty",
                        "cyclic": a.cyclic,
                    }
                }
            )

        elif a.binder_type == "dna":
            sequences.append(
                {
                    "dna": {
                        "id": ["A"],
                        "sequence": "N"
                    }
                }
            )
            sequences.append(
                {
                    "dna": {
                        "id": ["B"],
                        "sequence": "N"
                    }
                }
            )
        elif a.binder_type == "rna":
            sequences.append(
                {
                    "rna": {
                        "id": ["A"],
                        "sequence": "N",
                    }
                }
            )

        # Step 4: Add ligands/nucleic acids
        if a.ligand_smiles:
            ligand_smiles_list = smart_split(a.ligand_smiles)
            for i, smiles in enumerate(ligand_smiles_list):
                sequences.append(
                    {"ligand": {"id": [ligand_chain_ids[i]], "smiles": smiles}}
                )
        elif a.ligand_ccd:
            ligand_ccd_list = smart_split(a.ligand_ccd)
            for i, ccd in enumerate(ligand_ccd_list):
                sequences.append(
                    {"ligand": {"id": [ligand_chain_ids[i]], "ccd": ccd}}
                )
        if a.nucleic_seq:
            sequences.append(
                {a.nucleic_type: {"id": [nucleic_chain_id], "sequence": a.nucleic_seq}}
            )

        # Step 5: Add templates
        if a.motif_scaffolding:
            templates = self._build_templates(["A"]) ## to do: make this to be more general
        else:
            templates = self._build_templates(protein_chain_ids)
        print("templates:", templates)
        data = {"sequences": sequences}
        if templates:
            data["templates"] = templates
        # Step 6: Add constraints (pocket conditioning)
        pocket_conditioning = bool(a.contact_residues and a.contact_residues.strip())
        if pocket_conditioning:
            contacts = []
            _chains = a.contact_chains.split(",")
            contact_binder_chain = _chains[0]
            contact_target_chain = _chains[1]
            residues_chains = a.contact_residues.split("|")
            for i, residues_chain in enumerate(residues_chains):
                _chain = _chains[i]
                residues = residues_chain.split(",")
                contacts.extend([
                    [contact_target_chain, int(res)]
                    for res in residues
                    if res.strip() != ""
                ])
            constraints = [{"pocket": {"binder": contact_binder_chain, "contacts": contacts}}]
            data["constraints"] = constraints

        return data, pocket_conditioning

    def _build_templates(self, protein_chain_ids):
        """
        Constructs the list of template dictionaries.
        """
        a = self.args
        templates = []
        if a.template_path:
            template_path_list = smart_split(a.template_path)
            # We use the internal protein_chain_ids list
            template_cif_chain_id_list = (
                smart_split(a.template_cif_chain_id)
                if a.template_cif_chain_id
                else []
            )
            
            # Use protein_chain_ids to determine the number of expected templates
            num_proteins = len(protein_chain_ids)
            print("protein_chain_ids:", protein_chain_ids)
            print("num_proteins:", num_proteins)
            
            # Pad template paths list to match number of proteins
            if len(template_path_list) != num_proteins:
                print(f"Warning: Mismatch between number of proteins ({num_proteins}) and template paths ({len(template_path_list)}). Padding with empty entries.")
                while len(template_path_list) < num_proteins:
                    template_path_list.append("")
            
            # Pad cif chains list to match number of proteins
            if len(template_cif_chain_id_list) != num_proteins:
                print(f"Warning: Mismatch between number of proteins ({num_proteins}) and template CIF chains ({len(template_cif_chain_id_list)}). Padding with empty entries.")
                while len(template_cif_chain_id_list) < num_proteins:
                    template_cif_chain_id_list.append("")
            
            # Now, iterate up to num_proteins, linking them
            for i in range(num_proteins):
                template_file_path = template_path_list[i]
                if not template_file_path:
                    continue # Skip if no template path for this protein
                    
                template_file = get_cif(template_file_path)
                
                t_block = (
                    {"cif": template_file}
                    if template_file.endswith(".cif")
                    else {"pdb": template_file}
                )
                
                t_block["chain_id"] = protein_chain_ids[i] # e.g., 'B'
                
                # Only add cif_chain_id if provided for this template
                cif_chain = template_cif_chain_id_list[i]
                if cif_chain:
                    t_block["cif_chain_id"] = cif_chain # e.g., 'P'
                
                templates.append(t_block)
                
        return templates

class ProteinHunter_Boltz:
    """
    Core class to manage the protein design pipeline, including Boltz structure
    prediction, LigandMPNN design, cycle optimization, and downstream validation.
    """

    def __init__(self, args):
        self.args = args
        self.device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
        print("Using device:", self.device)

        # 1. Initialize shared resources (persists across all runs)
        self.ccd_path = Path(args.ccd_path).expanduser()
        self.ccd_lib = load_canonicals(str(self.ccd_path))
        
        # Initialize the Input Data Builder
        self.data_builder = InputDataBuilder(args)
        
        # 2. Initialize Models
        self.boltz_model = self._load_boltz_model()
        if self.args.binder_type == "protein":
            self.designer = LigandMPNNWrapper("./LigandMPNN/run.py")
        elif self.args.binder_type == "dna":
            self.designer = NAMPNNWrapper("./NAMPNN/inference/run.py")
        elif self.args.binder_type == "rna":    
            self.designer = NAMPNNWrapper("./NAMPNN/inference/run.py")
        else:
            raise ValueError(f"Invalid binder type: {self.args.binder_type}")

        # 3. Setup Directories
        self.save_dir = self.data_builder.save_dir
        self.protein_hunter_save_dir = self.data_builder.protein_hunter_save_dir
        if self.args.binder_type == "dna":
            self.binder_chain = "A,B"
        else:
            self.binder_chain = "A"

        (
            self.motif_scaffolding,
            self.shifted_motifs,
            self.original_motif_sequences,
        ) = self.data_builder.get_motif_info()

        print("✅ ProteinHunter_Boltz initialized.")

    def _load_boltz_model(self):
        """Loads and configures the Boltz model."""
        predict_args = {
            "recycling_steps": self.args.recycling_steps,
            "sampling_steps": self.args.diffuse_steps,
            "diffusion_samples": 1,
            "write_confidence_summary": True,
            "write_full_pae": False,
            "write_full_pde": False,
            "max_parallel_samples": 1,
        }
        return get_boltz_model(
            checkpoint=self.args.boltz_model_path,
            predict_args=predict_args,
            device=self.device,
            model_version=self.args.boltz_model_version,
            no_potentials=False if self.args.contact_residues else True,
            grad_enabled=self.args.grad_enabled,
        )

    def _run_design_cycle(self, data_cp, run_id, pocket_conditioning):
        """
        Executes a single design run, including Cycle 0 contact filtering and
        the subsequent design/prediction cycles.
        
        Note: The cycle logic remains highly coupled due to the nature of the
        sequential design process, but relies on modular imports.
        """
        a = self.args
        run_save_dir = os.path.join(self.protein_hunter_save_dir, f"run_{run_id}")
        os.makedirs(run_save_dir, exist_ok=True)

        # Initialize run metrics and tracking variables
        best_iptm = float("-inf")
        best_ipsae = float("-inf")
        best_seq = None
        best_structure = None
        best_output = None
        best_pdb_filename = None
        best_cycle_idx = -1
        best_alanine_percentage = None
        run_metrics = {"run_id": run_id}



        if a.seq =="" or a.motif_scaffolding:
            binder_length = random.randint(
                a.min_protein_length, a.max_protein_length
            )
        else:
            binder_length = len(a.seq)

        if "constraints" in data_cp:
            protein_chain_ids = sorted({chain for chain, _ in data_cp["constraints"][0]["pocket"]["contacts"]})

        # Helper function to update sequence in the data dictionary
        def update_binder_sequence(new_seq, binder_chain):
            for seq_entry in data_cp["sequences"]:
                if (
                    a.binder_type in seq_entry
                    and binder_chain in seq_entry[a.binder_type]["id"]
                ):
                    seq_entry[a.binder_type]["sequence"] = new_seq
                    return
            
            # Should not happen if data_cp is built correctly
            raise ValueError("Binder chain not found in data dictionary.")

        if self.motif_scaffolding:
            # 1. Randomize motif positions (only done once at start)
            if a.motif_fixed_positions:
                motif_fixed_positions = smart_split(a.motif_fixed_positions)
                motif_fixed_positions = [int(pos) for pos in motif_fixed_positions]
                shifted_motif_fixed_positions = []
            else:
                motif_fixed_positions = []
                shifted_motif_fixed_positions = []
            current_shifted_motifs = randomize_motif_positions(
                self.shifted_motifs, binder_length, a.gap_between_motifs
            )
            print(f"Initial motif positions: {current_shifted_motifs}")

            # 2. Build initial sequence with motifs
            for binder_chain in self.binder_chain.split(","):
                # NOTE: This only supports a single binder chain for now based on the `boltzcycle_motif_scaffolding.py` logic
                if binder_chain != "A": 
                    raise NotImplementedError("Motif scaffolding currently only supports single binder chain 'A'.")
                    
                sequence_parts = []
                current_pos = 0

                for motif in current_shifted_motifs:
                    # Add X's before motif
                    if current_pos < motif["shifted_start"]:
                        sequence_parts.append("X" * (motif["shifted_start"] - current_pos))

                    # Add motif sequence
                    motif_key = f"motif_{motif['start_pos']}_{motif['end_pos']}"
                    motif_seq = self.original_motif_sequences[binder_chain][motif_key]
                    sequence_parts.append(motif_seq)
                    current_pos = motif["shifted_end"] + 1 # +1 because end_pos is inclusive
                    for fixed_pos in motif_fixed_positions:
                        if fixed_pos >= motif["start_pos"] +1  and fixed_pos <= motif["end_pos"] +1:
                            shifted_motif_fixed_positions.append(motif["shifted_start"] + fixed_pos - motif["start_pos"])

                # Add remaining X's
                if current_pos < binder_length:
                    sequence_parts.append("X" * (binder_length - current_pos))

                final_sequence = "".join(sequence_parts)
                # Trim or pad to exact binder_length if needed
                if len(final_sequence) > binder_length:
                    final_sequence = final_sequence[:binder_length]
                elif len(final_sequence) < binder_length:
                    final_sequence += "X" * (binder_length - len(final_sequence))

                update_binder_sequence(final_sequence, binder_chain)
                print(f"Initial sequence for chain {binder_chain}: {final_sequence}")
                print(f"Motif fixed positions: {motif_fixed_positions}")
                print(f"Shifted motif fixed positions: {shifted_motif_fixed_positions}")
        else:
            if a.seq =="":
                initial_seq = sample_seq(
                    binder_length, seq_type=a.binder_type, exclude_P=a.exclude_P, frac_X=a.percent_X/100
                )
            else:
                initial_seq = a.seq

            for binder_chain in self.binder_chain.split(","):
                update_binder_sequence(initial_seq, binder_chain)

        print("updated binder sequence:", data_cp)
        print(f"Binder initial sequence length: {binder_length}")

        # --- Cycle 0 structure prediction, with contact filtering check ---
        contact_filter_attempt = 0
        pdb_filename = ""
        structure = None
        output = None
        print("Data dictionary:\n", data_cp)
        while True:
            output, structure = run_prediction(
                data_cp,
                self.binder_chain,
                randomly_kill_helix_feature=a.randomly_kill_helix_feature,
                negative_helix_constant=a.negative_helix_constant,
                boltz_model=self.boltz_model,
                ccd_lib=self.ccd_lib,
                ccd_path=self.ccd_path,
                logmd=a.logmd,
                device=self.device,
                boltz_model_version=a.boltz_model_version,
                pocket_conditioning=pocket_conditioning,
                motif_scaffolding=self.motif_scaffolding,
                current_shifted_motifs=current_shifted_motifs if self.motif_scaffolding else None,
                original_motif_sequences=self.original_motif_sequences if self.motif_scaffolding else None,
                binder_length=binder_length,
            )
            pdb_filename = f"{run_save_dir}/{a.name}_run_{run_id}_predicted_cycle_0.pdb"
            plddts = output["plddt"].detach().cpu().numpy()[0]
            save_pdb(structure, output["coords"], plddts, pdb_filename)
            if a.binder_type == "dna" or a.binder_type == "rna":
                import re
                pdb_filename_fixed = f"{run_save_dir}/{a.name}_run_{run_id}_predicted_cycle_0_fixed.pdb"
                with open(pdb_filename) as f, open(pdb_filename_fixed, "w") as g:
                    for line in f:
                        if line.startswith(("ATOM", "HETATM")):
                            resname = line[17:20].strip()
                            if resname == "N":      # unknown nucleic acid
                                line = line[:17] + "  A" + line[20:]
                            if resname =="DN":
                                line = line[:17] + " DA" + line[20:]
                        g.write(line)

                print("Written:", pdb_filename_fixed)
                pdb_filename = pdb_filename_fixed


            pae_matrix = output["pae"].detach().cpu().numpy()[0]     # (N×N numpy array from Boltz1)pdb_file   = "model.pdb"
            if a.binder_type == "protein" and a.mode != "unconditional" and a.ligand_ccd is None:
                computed_ipsae = compute_ipsae_from_pdb(pdb_filename, pae_matrix)['ipsae_d0res_asym']
                ipsae = np.mean([computed_ipsae[c1][c2] for c1 in computed_ipsae for c2 in computed_ipsae[c1] if c1 != c2])
                print(f"ipsae: {ipsae:.2f}")
            else:
                ipsae = 0.0

            

            contact_check_okay = True
            if a.contact_residues.strip() and not a.no_contact_filter:
                try:
                    binds = all([binder_binds_contacts(
                        pdb_filename,
                        self.binder_chain,
                        protein_chain_ids[i],
                        contact_res,
                        cutoff=a.contact_cutoff,
                    )
                    for i, contact_res in enumerate(a.contact_residues.split("|"))
                ])
                    if not binds:
                        print(
                            "❌ Binder does NOT contact required residues after cycle 0. Retrying..."
                        )
                        contact_check_okay = False
                except Exception as e:
                    print(f"WARNING: Could not perform binder-contact check: {e}")
                    contact_check_okay = True  # Fail open

            if contact_check_okay:
                break
            contact_filter_attempt += 1
            if contact_filter_attempt >= a.max_contact_filter_retries:
                print("WARNING: Max retries for contact filtering reached. Proceeding.")
                break

            # Resample initial sequence
            new_seq = sample_seq(binder_length, seq_type=a.binder_type, exclude_P=a.exclude_P, frac_X=a.percent_X/100)
            for binder_chain in self.binder_chain.split(","):
                update_binder_sequence(new_seq, binder_chain)
            print("updated binder sequence:", data_cp)
            clean_memory()

        clean_memory() # <-- ADD THIS CALL HERE
        # Capture Cycle 0 metrics
        for binder_chain in self.binder_chain.split(","):
            binder_chain_idx = CHAIN_TO_NUMBER[binder_chain]
            pair_chains = output["pair_chains_iptm"]
            if len(pair_chains) > 1:
                values = [
                    (
                        pair_chains[binder_chain_idx][i].detach().cpu().numpy()
                        + pair_chains[i][binder_chain_idx].detach().cpu().numpy()
                    )
                    / 2.0
                    for i in range(len(pair_chains))
                    if i != binder_chain_idx
                ]
                chain_0_iptm = float(np.mean(values) if values else 0.0)
            else:
                chain_0_iptm = 0.0
            run_metrics[f"cycle_0_iptm_{binder_chain}"] = chain_0_iptm

        run_metrics["cycle_0_iptm"] = float(np.mean([run_metrics[f"cycle_0_iptm_{chain}"] for chain in self.binder_chain.split(",")]))
        run_metrics["cycle_0_plddt"] = float(
            output.get("complex_plddt", torch.tensor([0.0])).detach().cpu().numpy()[0]
        )
        run_metrics["cycle_0_iplddt"] = float(
            output.get("complex_iplddt", torch.tensor([0.0])).detach().cpu().numpy()[0]
        )
        run_metrics["cycle_0_ipsae"] = ipsae
        run_metrics["cycle_0_alanine"] = 0

        # --- Optimization Cycles ---
        for cycle in range(a.num_cycles):
            print(f"\n--- Run {run_id}, Cycle {cycle + 1} ---")

            if cycle  > 1:
                if "constraints" in data_cp:
                    del data_cp["constraints"]
                if self.motif_scaffolding:
                    if "templates" in data_cp:
                        del data_cp["templates"] ## to do: make this more general

            # Calculate temperature and bias for the cycle
            cycle_norm = (cycle / (a.num_cycles - 1)) if a.num_cycles > 1 else 0.0
            alpha = a.alanine_bias_start - cycle_norm * (
                a.alanine_bias_start - a.alanine_bias_end
            )

            # 1. Design Sequence
            model_type = (
                "na_mpnn" if a.binder_type == "dna" or a.binder_type == "rna"
                else "ligand_mpnn" if (a.ligand_smiles or a.ligand_ccd or a.nucleic_seq)
                else "soluble_mpnn"
            )
            print(f"model_type: {model_type}")
            design_kwargs = {
                "pdb_file": pdb_filename,
                "temperature": a.temperature,
                "chains_to_design": self.binder_chain,
                "omit_AA": f"{a.omit_AA},P" if cycle == 0 else a.omit_AA,
                "bias_AA": f"A:{alpha}" if a.alanine_bias else "",
            }

            if self.motif_scaffolding:
                # For motif scaffolding, create fixed residues string for motif positions
                fixed_residues = []
                for chain in self.binder_chain.split(","):
                    if 'current_shifted_motifs' in locals() and not shifted_motif_fixed_positions:
                        print("fixed all motif positions")
                        for motif in current_shifted_motifs:
                            # Residue numbering is 1-based (PDB format)
                            for pos in range(motif["shifted_start"], motif["shifted_end"] + 1): 
                                fixed_residues.append(f"{chain}{pos + 1}")
                    elif shifted_motif_fixed_positions:
                        print("fixed specific motif positions")
                        for pos in shifted_motif_fixed_positions:
                            fixed_residues.append(f"{chain}{pos}")
                    else:
                        print("Warning: current_shifted_motifs not found. No residues fixed.")
                
                design_kwargs["fixed_residues"] = " ".join(fixed_residues)
                print(f"Motif fixed positions: {fixed_residues}")

            # Design sequence using appropriate MPNN model
            seq_str, logits = design_sequence(
                self.designer, model_type, **design_kwargs
            )
            
            # Process sequence based on binder type
            if a.binder_type == "dna":
                # Translate DNA sequence for each binder chain
                seq_list = seq.split('/')
                for binder_chain in self.binder_chain.split(","):
                    seq_ = seq_list[CHAIN_TO_NUMBER[binder_chain]].translate(
                        str.maketrans("acgtx", "ACGTN")
                    )
                    update_binder_sequence(seq_, binder_chain)
            
            elif a.binder_type == "rna":
                # Translate RNA sequence 
                seq = seq_str.split("/")[0]
                seq = seq.translate(str.maketrans("bdhuy", "ACGUN"))
                update_binder_sequence(seq, self.binder_chain)
                print(f"seq from rna: {seq}")
            
            elif a.binder_type == "protein":
                # Extract protein sequence
                seq = seq_str.split(":")[0]
                update_binder_sequence(seq, self.binder_chain)

            alanine_count = seq.count("A") if a.binder_type == "protein" else 0.0
            alanine_percentage = (
                alanine_count / binder_length if binder_length != 0 else 0.0
            )

            # 2. Structure Prediction
            print("data_cp cycle> 0", data_cp)

            output, structure = run_prediction(
                data_cp,
                self.binder_chain,
                randomly_kill_helix_feature=False,
                negative_helix_constant=0.0,
                boltz_model=self.boltz_model,
                ccd_lib=self.ccd_lib,
                ccd_path=self.ccd_path,
                logmd=False,
                device=self.device,
            )

            # Calculate ipTM
            pair_chains = output["pair_chains_iptm"]

            pdb_filename = (
                f"{run_save_dir}/{a.name}_run_{run_id}_predicted_cycle_{cycle + 1}.pdb"
            )
            plddts = output["plddt"].detach().cpu().numpy()[0]
            save_pdb(structure, output["coords"], plddts, pdb_filename)
            
            pae_matrix = output["pae"].detach().cpu().numpy()[0]   # (N×N numpy array from Boltz1)
            if a.binder_type == "protein" and a.mode != "unconditional" and a.ligand_ccd is None:
                computed_ipsae = compute_ipsae_from_pdb(pdb_filename, pae_matrix)['ipsae_d0res_asym']
                current_ipsae = np.mean([computed_ipsae[c1][c2] for c1 in computed_ipsae for c2 in computed_ipsae[c1] if c1 != c2])
                print(f"current_ipsae: {current_ipsae:.2f}")
            else:
                current_ipsae = 0.0
            

            for binder_chain in self.binder_chain.split(","):
                binder_chain_idx = CHAIN_TO_NUMBER[binder_chain]
                if len(pair_chains) > 1:
                    values = [
                        (
                            pair_chains[binder_chain_idx][i].detach().cpu().numpy()
                            + pair_chains[i][binder_chain_idx].detach().cpu().numpy()
                        )
                        / 2.0
                        for i in range(len(pair_chains))
                        if i != binder_chain_idx
                    ]
                    current_iptm = float(np.mean(values) if values else 0.0)
                else:
                    current_iptm = 0.0
                run_metrics[f"cycle_{cycle + 1}_iptm_{binder_chain}"] = current_iptm
            current_iptm = float(np.mean([run_metrics[f"cycle_{cycle + 1}_iptm_{chain}"] for chain in self.binder_chain.split(",")]))

            # Update best structure (only if alanine content is acceptable)
            if alanine_percentage <= 0.20 and (current_ipsae > a.high_ipsae_threshold if a.get_best_ipsae else current_iptm > a.high_iptm_threshold):
                best_iptm = current_iptm
                best_seq = seq
                best_structure = copy.deepcopy(structure)
                best_output = shallow_copy_tensor_dict(output)
                best_pdb_filename = (
                    f"{run_save_dir}/{a.name}_run_{run_id}_best_structure.pdb"
                )
                best_plddts = best_output["plddt"].detach().cpu().numpy()[0]
                save_pdb(
                    best_structure,
                    best_output["coords"],
                    best_plddts,
                    best_pdb_filename,
                )
                best_cycle_idx = cycle + 1
                best_alanine_percentage = alanine_percentage

            # 3. Log Metrics and Save PDB
            curr_plddt = float(
                output.get("complex_plddt", torch.tensor([0.0]))
                .detach()
                .cpu()
                .numpy()[0]
            )
            curr_iplddt = float(
                output.get("complex_iplddt", torch.tensor([0.0]))
                .detach()
                .cpu()
                .numpy()[0]
            )

            run_metrics[f"cycle_{cycle + 1}_iptm"] = current_iptm
            run_metrics[f"cycle_{cycle + 1}_ipsae"] = current_ipsae
            run_metrics[f"cycle_{cycle + 1}_plddt"] = curr_plddt
            run_metrics[f"cycle_{cycle + 1}_iplddt"] = curr_iplddt
            run_metrics[f"cycle_{cycle + 1}_alanine"] = alanine_count
            run_metrics[f"cycle_{cycle + 1}_seq"] = seq

            clean_memory()

            print(
                f"ipTM: {current_iptm:.2f} ipsae: {current_ipsae:.2f} pLDDT: {curr_plddt:.2f} iPLDDT: {curr_iplddt:.2f} Alanine count: {alanine_count} Alanine percentage: {alanine_percentage:.2f}"
            )

            # 4. Save YAML for High ipTM
            save_yaml_this_design = (alanine_percentage <= 0.20) and (
                (current_ipsae > a.high_ipsae_threshold if a.get_best_ipsae else current_iptm > a.high_iptm_threshold)
                and curr_plddt > a.high_plddt_threshold
            )

            if save_yaml_this_design and a.contact_residues.strip():
                this_cycle_pdb_filename = f"{run_save_dir}/{a.name}_run_{run_id}_predicted_cycle_{cycle + 1}.pdb"
                try:
                    contact_binds = all([binder_binds_contacts(
                        this_cycle_pdb_filename,
                        self.binder_chain,
                        protein_chain_ids[i],
                        contact_res,
                        cutoff=a.contact_cutoff,
                    )
                    for i, contact_res in enumerate(a.contact_residues.split("|"))
                ])
                    if not contact_binds:
                        save_yaml_this_design = False
                        print(
                            "⛔️ Not saving YAML: binder failed contact check for high ipTM save."
                        )
                except Exception as e:
                    print(
                        f"WARNING: Exception during contact check: {e}. Saving YAML anyway."
                    )
            if save_yaml_this_design:
                # --- Define base names and directories ---
                base_filename = f"{a.name}_run_{run_id}_cycle_{cycle + 1}"
                
                # 1. Save YAML
                if a.get_best_ipsae:
                    high_ipsae_yaml_dir = os.path.join(self.save_dir, "high_ipsae_yaml")
                    os.makedirs(high_ipsae_yaml_dir, exist_ok=True)
                    yaml_base_name = f"{base_filename}_output.yaml"
                    yaml_filename = os.path.join(high_ipsae_yaml_dir, yaml_base_name)
                else:
                    high_iptm_yaml_dir = os.path.join(self.save_dir, "high_iptm_yaml")
                    os.makedirs(high_iptm_yaml_dir, exist_ok=True)
                    yaml_base_name = f"{base_filename}_output.yaml"
                    yaml_filename = os.path.join(high_iptm_yaml_dir, yaml_base_name)
                
                with open(yaml_filename, "w") as f:
                    yaml.dump(data_cp, f, default_flow_style=False)
                print(f"✅ Saved run {run_id} cycle {cycle + 1} YAML.")

                # 2. Copy PDB
                high_iptm_pdb_dir = os.path.join(self.save_dir, "high_iptm_pdb")
                os.makedirs(high_iptm_pdb_dir, exist_ok=True)
                
                # Use the 'base_filename' for a consistent destination name
                pdb_base_name = f"{base_filename}_structure.pdb" 
                dest_pdb_path = os.path.join(high_iptm_pdb_dir, pdb_base_name)
                
                # Use 'pdb_filename', which is *always* defined just above this block
                # This was the source of the UnboundLocalError
                shutil.copy(pdb_filename, dest_pdb_path)
                print(f"✅ Copied PDB to {dest_pdb_path}")

                # 3. Append to high-ipTM summary CSV
                if a.get_best_ipsae:
                    summary_csv_path = os.path.join(self.save_dir, "summary_high_ipsae.csv")
                else:
                    summary_csv_path = os.path.join(self.save_dir, "summary_high_iptm.csv")

                
                metrics_dict = {
                    "run_id": run_id,
                    "cycle": cycle + 1,
                    "ipsae": current_ipsae,
                    "iptm": current_iptm,
                    "plddt": curr_plddt,
                    "iplddt": curr_iplddt,
                    "alanine_count": alanine_count,
                    "sequence": seq,
                    "pdb_filename": pdb_base_name, # Log the *new* filename
                    "yaml_filename": yaml_base_name
                }
                
                # Check if file exists to write header only once
                file_exists = os.path.isfile(summary_csv_path)
                
                df_row = pd.DataFrame([metrics_dict])
                df_row.to_csv(summary_csv_path, mode='a', header=not file_exists, index=False)
                print(f"✅ Appended high-ipTM metrics to {summary_csv_path}")
        # End of cycle visualization
        if best_structure is not None and a.plot:
            plot_from_pdb(best_pdb_filename)
        elif best_structure is None:
            print(
                f"\nNo structure was generated for run {run_id} (no eligible best design with <= 20% alanine)."
            )

        # Finalize best metrics for CSV
        if best_alanine_percentage is not None and best_alanine_percentage <= 0.20:
            run_metrics["best_iptm"] = float(best_iptm)
            run_metrics["best_ipsae"] = float(best_ipsae)
            run_metrics["best_cycle"] = best_cycle_idx
            run_metrics["best_plddt"] = float(
                best_output.get("complex_plddt", torch.tensor([0.0]))
                .detach()
                .cpu()
                .numpy()[0]
            )
            run_metrics["best_seq"] = best_seq
        else:
            run_metrics["best_iptm"] = float("nan")
            run_metrics["best_ipsae"] = float("nan")
            run_metrics["best_cycle"] = None
            run_metrics["best_plddt"] = float("nan")
            run_metrics["best_seq"] = None

        if a.plot:
            plot_run_metrics(run_save_dir, a.name, run_id, a.num_cycles, run_metrics)

        return run_metrics

    def _save_summary_metrics(self, all_run_metrics):
        """Saves all run metrics to a single CSV file."""
        a = self.args
        columns = ["run_id"]
        # Columns for cycle 0 through num_cycles
        for i in range(a.num_cycles + 1):
            columns.extend(
                [
                    f"cycle_{i}_iptm",
                    f"cycle_{i}_ipsae",
                    f"cycle_{i}_plddt",
                    f"cycle_{i}_iplddt",
                    f"cycle_{i}_alanine",
                    f"cycle_{i}_seq",
                ]
            )
        # Best metric columns
        columns.extend(["best_iptm", "best_cycle", "best_plddt", "best_seq"])

        summary_csv = os.path.join(self.save_dir, "summary_all_runs.csv")
        df = pd.DataFrame(all_run_metrics)
        
        # Ensure all expected columns are present (filling missing with NaN)
        for col in columns:
            if col not in df.columns:
                df[col] = float("nan")
        
        # Filter to columns in the correct order (and existing ones)
        df = df[[c for c in columns if c in df.columns]]
        df.to_csv(summary_csv, index=False)
        print(f"\n✅ All run/cycle metrics saved to {summary_csv}")

    def _run_downstream_validation(self):
        # This ensures they are in scope when called later in this function
        sys.path.append(os.path.join(os.path.dirname(__file__), "utils"))
        from utils.alphafold_utils import run_alphafold_step
        from utils.pyrosetta_utils import run_rosetta_step
        
        """Executes AlphaFold and Rosetta validation steps."""
        a = self.args
        
        # Determine target type for Rosetta validation
        any_ligand_or_nucleic = a.ligand_smiles or a.ligand_ccd or a.nucleic_seq
        if a.nucleic_type.strip() and a.nucleic_seq.strip():
            target_type = "nucleic"
        elif any_ligand_or_nucleic:
            target_type = "small_molecule"
        else:
            target_type = "protein" # Default for unconditional mode

        success_dir = f"{self.save_dir}/1_af3_rosetta_validation"
        if a.get_best_ipsae:
            high_ipsae_yaml_dir = os.path.join(self.save_dir, "high_ipsae_yaml")
        else:
            high_iptm_yaml_dir = os.path.join(self.save_dir, "high_iptm_yaml")

        if os.path.exists(high_ipsae_yaml_dir if a.get_best_ipsae else high_iptm_yaml_dir):
            print("Starting downstream validation (AlphaFold3 and Rosetta)...")

            # --- AlphaFold Step ---
            af_output_dir, af_output_apo_dir, af_pdb_dir, af_pdb_dir_apo = (
                run_alphafold_step(
                    high_ipsae_yaml_dir if a.get_best_ipsae else high_iptm_yaml_dir,
                    os.path.expanduser(a.alphafold_dir),
                    a.af3_docker_name,
                    os.path.expanduser(a.af3_database_settings),
                    os.path.expanduser(a.hmmer_path),
                    success_dir,
                    os.path.expanduser(a.work_dir) or os.getcwd(),
                    binder_id=self.binder_chain,
                    gpu_id=a.gpu_id,
                    high_iptm=True,
                    use_msa_for_af3=a.use_msa_for_af3,
                )
            )
            if target_type == "protein":
                # --- Rosetta Step ---
                run_rosetta_step(
                    success_dir,
                    af_pdb_dir,
                    af_pdb_dir_apo,
                    binder_id=self.binder_chain,
                    target_type=target_type,
                )


    def run_pipeline(self):
        """Orchestrates the entire protein design and validation pipeline."""
        # 1. Prepare Base Data (using the new InputDataBuilder)
        base_data, pocket_conditioning = self.data_builder.build()

        # 2. Run Design Cycles
        all_run_metrics = []
        for design_id in range(self.args.num_designs):
            run_id = str(design_id)
            print("\n=======================================================")
            print(f"=== Starting Design Run {run_id}/{self.args.num_designs - 1} ===")
            print("=======================================================")

        
            data_cp = copy.deepcopy(base_data) 
            
            run_metrics = self._run_design_cycle(data_cp, run_id, pocket_conditioning)
            all_run_metrics.append(run_metrics)

        # 3. Save Summary
        self._save_summary_metrics(all_run_metrics)

        # 4. Run Downstream Validation
        if self.args.use_alphafold3_validation:
            self._run_downstream_validation()