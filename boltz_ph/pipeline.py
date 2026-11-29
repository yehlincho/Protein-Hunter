import copy
import os
import random
import subprocess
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
from boltz_ph.hbdesigner_wrapper import HBDesignerWrapper
from boltz_ph.constants import CHAIN_TO_NUMBER
from utils.metrics import get_CA_and_sequence, np_rmsd  # For apo RMSD calculation
from utils.convert import calculate_holo_apo_rmsd, convert_cif_files_to_pdb

from boltz_ph.model_utils import (
    extract_cdrs_from_sequence,
    extract_cdrs_from_antibody,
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
from utils.unified_output import (
    create_output_directories,
    create_metrics_dict,
    save_to_csv,
    get_csv_path,
    generate_structure_filename,
    HIGH_QUALITY_STRUCTURE_DIR,
    HIGH_QUALITY_YAML_DIR,
    HIGH_QUALITY_RELAXED_DIR,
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


def ipSAE(
  *,
  num_tokens: int,
  asym_ids: np.ndarray,
  full_pae: np.ndarray,
  mask: np.ndarray | None = None,
  pae_cutoff: float = 10,
):
  if mask is None:
    mask = np.ones(shape=full_pae.shape[1:], dtype=bool)
  assert mask.shape == full_pae.shape[1:]

  # print(f"full pae: {full_pae.shape}")
  full_pae = full_pae[:, :num_tokens, :num_tokens]
  mask = mask[:num_tokens, :num_tokens]
  asym_ids = asym_ids[:num_tokens]
  
  unique_asym_ids = np.unique(asym_ids)
  num_chains = len(unique_asym_ids)
  num_samples = full_pae.shape[0]
  ipsae = np.zeros((num_samples, num_chains, num_chains))
  ipsae_mean = np.zeros((num_samples, num_chains, num_chains))
  ipsae_min = np.zeros((num_samples, num_chains, num_chains))
  ipsae_max = np.zeros((num_samples, num_chains, num_chains))
  
  def d0_from_L(L: np.ndarray, scheme: str="dom3", alpha: float=0.5) -> float:
    if scheme == "sqrt":
        return alpha * np.sqrt(L.clip(min=0)).clip(min=1)
    # default: "dom3": cubic-root formula you provided
    else:
        d0 = 1.24 * (np.cbrt(L - 15)) - 1.8
        return d0.clip(min=1)

  for idx1, asym_id_1 in enumerate(unique_asym_ids):
    subset = full_pae[:, asym_ids == asym_id_1, :]       # [S, n1, T]
    subset_mask = mask[asym_ids == asym_id_1, :]         # [n1, T]
    
    for idx2, asym_id_2 in enumerate(unique_asym_ids):
      subsubset = subset[:, :, asym_ids == asym_id_2]            # [S, n1, n2]
      
      # print(f"subsubset:{subsubset.shape}")
      
      subsubset_mask = subset_mask[:, asym_ids == asym_id_2]     # [n1, n2]
      
      (flat_mask_idxs,) = np.where(subsubset_mask.flatten() > 0)
      # A ligand chain will have no valid frames if it contains fewer than
      # three non-colinear atoms (e.g. a sodium ion).
      
      subsubset_pae_mask = subsubset < pae_cutoff # [S, n1, n2]
      # print(subsubset_pae_mask)
      A = np.sum(subsubset_pae_mask, axis=-1) > 0 # [S, n1]
      B = np.sum(subsubset_pae_mask, axis=-2) > 0 # [S, n2]
      L = A.sum(axis=1) + B.sum(axis=1)
      d0 = d0_from_L(L)
      
      # print(f"A:{A.sum(axis=1)} B:{B.sum(axis=1)} d0: {d0}")
      
      tmp = 1.0 / (1.0 + ( subsubset / d0[:, None, None]) ** 2)  # [S, n1, n2]
      numer = (tmp * subsubset_pae_mask).sum(axis=-1) # [S, n1]
      counts = subsubset_pae_mask.sum(axis=-1)          # [S, n1]
      
      ipsae_idx1_idx2_res = np.divide(numer, counts,
                                out=np.zeros_like(numer, dtype=float),
                                where=counts > 0) # [S, n1]
      ipsea_idx1_idx2 = np.max(ipsae_idx1_idx2_res, axis=-1) # [S,]
      # print(f"id1: {idx1}, idx2: {idx2}, ipsae: {ipsea_idx1_idx2}")
      
      if not flat_mask_idxs.size:
        ipsae[:, idx1, idx2] = np.nan
      else:
        ipsae[:, idx1, idx2] = ipsea_idx1_idx2
  
  for idx1, asym_id_1 in enumerate(unique_asym_ids):
    for idx2, asym_id_2 in enumerate(unique_asym_ids):
      ipsae_min[:, idx1, idx2] = np.minimum(ipsae[:, idx1, idx2], ipsae[:, idx2, idx1])
      ipsae_max[:, idx1, idx2] = np.maximum(ipsae[:, idx1, idx2], ipsae[:, idx2, idx1])
      ipsae_mean[:, idx1, idx2] = 0.5 * (ipsae[:, idx1, idx2] + ipsae[:, idx2, idx1])
  
#   return ipsae_min[0][0][1], ipsae_max[0][0][1], ipsae_mean[0][0][1]
    return ipsae_min, ipsae_max, ipsae_mean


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
        self.original_motif_sequences = {}  # Stores motif sequence strings
        self.template_sequences = {}  # Stores sequences extracted from templates (for template mode)

    # Add a method to get the motif info
    def get_motif_info(self):
        """Returns motif-related parameters."""
        return self.motif_scaffolding, self.shifted_motifs, self.original_motif_sequences

    def _process_sequence_inputs(self):
        """
        Parses and groups protein sequences and MSAs from command line arguments.
        Ensures protein_seqs_list and protein_msas_list are aligned and padded.
        
        If template_path is provided: extracts sequences from template structures (template mode).
        Otherwise: uses msa_mode setting.
        """
        a = self.args
        
        protein_seqs_list = smart_split(a.protein_seqs) if a.protein_seqs else []
        template_paths = smart_split(a.template_path) if a.template_path else []

        # Template mode: if template_path is provided, extract sequences from templates
        if template_paths and not self.motif_scaffolding:
            template_chain_ids = smart_split(a.template_cif_chain_id) if a.template_cif_chain_id else []
            if len(template_paths) == 1 and len(template_chain_ids) > 1:
                template_paths = template_paths * len(template_chain_ids)
                print(f"Template mode: Expanding single template path to {len(template_chain_ids)} chains")
            
            # If no sequences provided, extract from templates
            if not protein_seqs_list:
                print("Template mode: Extracting sequences from template structures...")
                for i, tpath in enumerate(template_paths):
                    if tpath:
                        tchain = template_chain_ids[i] if i < len(template_chain_ids) else "A"
                        
                        # Use get_cif to resolve path (handles PDB IDs, AlphaFold IDs, local files)
                        resolved_path = get_cif(tpath)
                        
                        # Extract sequence using get_CA_and_sequence from utils/metrics.py
                        try:
                            _, sequence = get_CA_and_sequence(resolved_path, tchain)
                            protein_seqs_list.append(sequence)
                            print(f"  Extracted sequence for chain {tchain}: {sequence[:50]}...")
                        except Exception as e:
                            protein_seqs_list.append("")
                            print(f"  Warning: Could not extract sequence from {tpath} chain {tchain}: {e}")
            
            # Template mode uses empty MSA
            protein_msas_list = ["empty"] * len(protein_seqs_list)
            print(f"Template mode: Using {len(protein_seqs_list)} target sequences with empty MSA")
        
        # No template - use msa_mode setting
        elif a.msa_mode == "single":
            protein_msas_list = ["empty"] * len(protein_seqs_list)
        elif a.msa_mode == "mmseqs":
            protein_msas_list = ["mmseqs"] * len(protein_seqs_list)
        else:
            raise ValueError(f"Invalid msa_mode: {a.msa_mode}. Choose from 'single' or 'mmseqs'")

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
            
        nucleic_chain_ids = []
        nucleic_seqs = []
        if a.nucleic_seq:
            nucleic_seqs = a.nucleic_seq.split(":")
            for _ in nucleic_seqs:
                nucleic_chain_ids.append(chr(ord(start_chain_id) + next_chain_idx))
                next_chain_idx += 1
        # --- END NEW ---

        # Step 1: Determine canonical MSA for each unique target sequence
        # Note: Boltz requires that all proteins with the same sequence share the same MSA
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
                # Use the first chain ID for the MSA folder name
                pid = protein_chain_ids[idx_list[0]]
                msa_value = process_msa(pid, seq, Path(self.protein_hunter_save_dir))
                seq_to_final_msa[seq] = str(msa_value)
            elif chosen_msa == "empty":
                seq_to_final_msa[seq] = "empty"
            else:
                raise ValueError(f"Invalid msa_mode: {a.msa_mode}")

        # Persist MSA paths so validators can reuse them without re-fetching.
        # Only written when there is at least one real MSA path to record, and never when
        # every entry is "empty" — otherwise a template-mode or single-mode run would clobber
        # a good cache left by an earlier mmseqs run. Testing a.msa_mode is not enough:
        # template mode forces protein_msas_list = ["empty"] * n without touching
        # a.msa_mode, which still reads "mmseqs".
        if seq_to_final_msa and all(v != "empty" for v in seq_to_final_msa.values()):
            msa_cache_path = Path(self.protein_hunter_save_dir) / "msa_cache.json"
            msa_cache_path.write_text(json.dumps(seq_to_final_msa))

        # Step 2: Build sequences list for target proteins
        # All chains with identical sequences will share the same MSA (Boltz requirement)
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
        if a.binder_type in ("protein", "antibody"):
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
                    
                    # Reverse sequence if motif is marked as reversed
                    if motif.get("reversed", False):
                        motif_seq = motif_seq[::-1]
                        print(f"ℹ️  Motif {i+1} ({motif['start_pos']+1}-{motif['end_pos']+1}) is reversed")
                    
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
            # Binder MSA: single-sequence by default ("empty"). With --msa_binder on an
            # antibody, generate a framework MSA for the binder too (experimental test of
            # whether it helps boltz — boltz already scores antibodies well single-seq).
            binder_msa = "empty"
            if a.binder_type == "antibody" and getattr(a, "msa_binder", False) and a.seq:
                try:
                    full_ab = extract_cdrs_from_antibody(a.seq)[0]  # native full sequence
                    binder_msa = str(process_msa("A", full_ab, Path(self.protein_hunter_save_dir)))
                    print(f"[msa_binder] boltz binder chain MSA: {binder_msa}")
                except Exception as e:
                    print(f"[msa_binder] could not build binder MSA (using single-seq): {e}")
                    binder_msa = "empty"
            sequences.append(
                {
                    "protein": {
                        "id": ["A"],
                        "sequence": binder_sequence_placeholder,
                        "msa": binder_msa,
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
        for nid, nseq in zip(nucleic_chain_ids, nucleic_seqs):
            sequences.append(
                {a.nucleic_type: {"id": [nid], "sequence": nseq}}
            )
        # Step 5: Add templates
        if a.motif_scaffolding:
            templates = self._build_templates(["A"]) ## to do: make this to be more general
        elif a.template_for_binder:
            print("chain_ids:", ["A"] + protein_chain_ids)
            templates = self._build_templates(["A"] + protein_chain_ids)
        else:
            templates = self._build_templates(protein_chain_ids)
        print("templates:", templates)
        data = {"sequences": sequences}
        if templates:
            data["templates"] = templates
        # Step 6: Add constraints (pocket conditioning)
        # Format: --contact_chains "A,B,C" (binder, target1, target2, ...)
        #         --contact_residues "x1,x2,x3 | y1,y2,y3" (residues for target1 | residues for target2)
        pocket_conditioning = bool(a.contact_residues and a.contact_residues.strip())
        if pocket_conditioning:
            contacts = []
            _chains = [c.strip() for c in a.contact_chains.split(",")]
            contact_binder_chain = _chains[0]  # First chain is binder (e.g., "A")
            
            # Get target chains (everything after binder)
            target_chains = _chains[1:] if len(_chains) > 1 else []
            
            # Split residue sets by | (each set corresponds to a target chain)
            residues_chains = [r.strip() for r in a.contact_residues.split("|")]
            
            # Map each residue set to its corresponding target chain
            for i, residues_chain in enumerate(residues_chains):
                if i < len(target_chains):
                    target_chain = target_chains[i]
                    residues = [r.strip() for r in residues_chain.split(",")]
                    contacts.extend([
                        [target_chain, int(res)]
                        for res in residues
                        if res.strip() != ""
                    ])
                else:
                    print(f"Warning: Residue set {i+1} has no corresponding target chain. Skipping.")
            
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
            
            if len(template_path_list) == 1 and len(template_cif_chain_id_list) > 1:
                template_path_list = template_path_list * len(template_cif_chain_id_list)
                print(f"Expanding single template path to {len(template_cif_chain_id_list)} entries")
            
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
        if self.args.binder_type in ("protein", "antibody"):
            self.designer = LigandMPNNWrapper("./LigandMPNN/run.py", gpu_id=args.gpu_id)
        elif self.args.binder_type == "dna":
            self.designer = NAMPNNWrapper("./NAMPNN/inference/run.py")
        elif self.args.binder_type == "rna":    
            self.designer = NAMPNNWrapper("./NAMPNN/inference/run.py")


        else:
            raise ValueError(f"Invalid binder type: {self.args.binder_type}")

        # 3. Setup Directories
        self.save_dir = self.data_builder.save_dir
        self.protein_hunter_save_dir = self.data_builder.protein_hunter_save_dir
        # --min/max_protein_length default to 100/150, sized for a protein binder.
        # Applied unchanged to dna/rna that builds a 100-150 nt binder (and for dna a
        # duplex of that length per strand). Real aptamers are ~20-80 nt. Only override
        # when the user left both at the protein defaults.
        if self.args.binder_type in ("dna", "rna"):
            if (args.min_protein_length, args.max_protein_length) == (100, 150):
                self.args.min_protein_length, self.args.max_protein_length = 20, 30
                print(f"[nucleic] binder length default 100-150 -> 20-30 nt for "
                      f"{self.args.binder_type}; pass --min/max_protein_length to override")

        # ipSAE evaluates to 0.000 for every nucleic binder in the design loop
        # (AF3 computes it fine on the same structures at validation time), so
        # selecting on it would rank every design identically. Force ipTM.
        if self.args.binder_type in ("dna", "rna") and getattr(args, "get_best_ipsae", False):
            print("[nucleic] --get_best_ipsae ignored: design-time ipSAE is 0 for dna/rna; "
                  "selecting on ipTM instead")
            self.args.get_best_ipsae = False

        if self.args.binder_type == "dna":
            self.binder_chain = "A,B"
        else:
            self.binder_chain = "A"

        (
            self.motif_scaffolding,
            self.shifted_motifs,
            self.original_motif_sequences,
        ) = self.data_builder.get_motif_info()

        # Parse masked_chain_pairs arg: "B,C:B,D" → [("B","C"), ("B","D")]
        self.masked_chain_pairs = []
        if getattr(args, "masked_chain_pairs", "") and args.masked_chain_pairs.strip():
            for pair_str in args.masked_chain_pairs.strip().split(":"):
                parts = [p.strip() for p in pair_str.split(",")]
                if len(parts) == 2:
                    self.masked_chain_pairs.append((parts[0], parts[1]))

        # Optional HBDesigner refinement
        if getattr(args, "use_hbdesigner", False):
            self.hbdesigner = HBDesignerWrapper(
                gpu_id=args.gpu_id,
                n_samples=getattr(args, "hbdesigner_n_samples", 100),
                top_k=getattr(args, "hbdesigner_top_k", 1),
                n_res=getattr(args, "hbdesigner_n_res", 3),
            )
        else:
            self.hbdesigner = None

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
            shape_obj_file=getattr(self.args, "shape_obj_file", None),
            shape_voxel_size=getattr(self.args, "shape_voxel_size", 1.5),
            shape_sdf_weight=getattr(self.args, "shape_sdf_weight", 1.0),
            shape_chamfer_weight=getattr(self.args, "shape_chamfer_weight", 0.5),
            shape_guidance_weight=getattr(self.args, "shape_guidance_weight", 0.5),
            shape_guidance_interval=getattr(self.args, "shape_guidance_interval", 4),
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

        if getattr(a, "min_percent_X", None) is not None and getattr(a, "max_percent_X", None) is not None:
            current_percent_X = random.randint(a.min_percent_X, a.max_percent_X)
        else:
            current_percent_X = a.percent_X

        if "constraints" in data_cp:
            protein_chain_ids = sorted({chain for chain, _ in data_cp["constraints"][0]["pocket"]["contacts"]})

        # Updated helper function to accept a target data dictionary
        def update_binder_sequence(new_seq, binder_chain, target_data):
            # Map antibody to protein for sequence entry lookup
            seq_entry_type = "protein" if a.binder_type == "antibody" else a.binder_type
            
            for seq_entry in target_data["sequences"]:
                if (
                    seq_entry_type in seq_entry
                    and binder_chain in seq_entry[seq_entry_type]["id"]
                ):
                    seq_entry[seq_entry_type]["sequence"] = new_seq
                    return
            
            raise ValueError(f"Binder chain {binder_chain} not found in data dictionary.")
        if self.motif_scaffolding:
            # 1. Randomize motif positions (only done once at start)
            if a.motif_fixed_positions:
                motif_fixed_positions = smart_split(a.motif_fixed_positions)
                # Parse positions: can be individual numbers or ranges like "1-10"
                parsed_positions = []
                for pos in motif_fixed_positions:
                    pos = pos.strip()
                    if '-' in pos and not pos.startswith('-'):
                        # Range like "1-10"
                        try:
                            start, end = pos.split('-')
                            parsed_positions.extend(range(int(start), int(end) + 1))    
                        except ValueError:
                            # If parsing fails, try as single int (could be negative)
                            parsed_positions.append(int(pos))
                    else:
                        # Single position
                        parsed_positions.append(int(pos))
                motif_fixed_positions = parsed_positions
                shifted_motif_fixed_positions = []
            else:
                motif_fixed_positions = []
                shifted_motif_fixed_positions = []
            current_shifted_motifs = randomize_motif_positions(
                self.shifted_motifs, binder_length, a.gap_between_motifs, a.exclude_terminal_gaps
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

                update_binder_sequence(final_sequence, binder_chain, data_cp)
                print(f"Initial sequence for chain {binder_chain}: {final_sequence}")
                print(f"Motif fixed positions: {motif_fixed_positions}")
                print(f"Shifted motif fixed positions: {shifted_motif_fixed_positions}")
            
            # Store the initial sequence for metrics tracking
            initial_seq = final_sequence
        else:
            # Determine initial sequence based on input type
            if not a.seq:
                initial_seq = sample_seq(
                    binder_length, 
                    seq_type=a.binder_type, 
                    exclude_P=a.exclude_P, 
                    frac_X=current_percent_X/100
                )
            elif a.binder_type == "antibody":
                # Auto-detects VHH (1 domain) or scFv (2 domains: VH-linker-VL)
                full_seq, masked_seq, cdr_seqs, cdr_positions_list = extract_cdrs_from_antibody(a.seq)

                # Optional partial CDR masking: keep a fraction of CDR residues native
                # (and fixed) instead of masking all CDRs to X. cdr_percent_X=100 → all X.
                cdr_pct_x = getattr(a, "cdr_percent_X", 100)
                if cdr_pct_x < 100 and cdr_positions_list:
                    rng = random.Random(111)  # reproducible choice of kept positions
                    n_keep = round(len(cdr_positions_list) * (100 - cdr_pct_x) / 100.0)
                    keep = set(rng.sample(list(cdr_positions_list), n_keep))
                    ml = list(masked_seq)
                    for p in keep:
                        ml[p] = full_seq[p]  # restore native residue (becomes fixed below)
                    masked_seq = "".join(ml)

                initial_seq = masked_seq
                antibody_fixed_positions = [i + 1 for i, aa in enumerate(masked_seq) if aa != 'X']
                n_cdr = len(masked_seq) - len(antibody_fixed_positions)
                print(f"[CDR redesign] CDRs: {', '.join(f'{k}={v}' for k,v in cdr_seqs.items())}")
                print(f"[CDR redesign] cdr_percent_X={cdr_pct_x}: {len(antibody_fixed_positions)} residues fixed "
                      f"(framework{'' if cdr_pct_x==100 else ' + kept native CDRs'}); {n_cdr} CDR residues redesigned")
                
            else:
                # Use provided sequence as-is
                initial_seq = a.seq

            initial_strands = initial_seq.split("/")
            if a.binder_type == "dna" and len(initial_strands) == 1:
                initial_strands.append(initial_strands[0].translate(str.maketrans("ACGTN", "TGCAN"))[::-1])
            for chain_index, binder_chain in enumerate(self.binder_chain.split(",")):
                update_binder_sequence(initial_strands[chain_index], binder_chain, data_cp)
            initial_seq = "/".join(initial_strands)

        print(f"Binder initial sequence length: {binder_length}")

        # --- Cycle 0 structure prediction, with contact filtering check ---
        # softmax(Gumbel) seeds THIS prediction only -- the very first structure, before any
        # MPNN has run. Everything after it (MPNN design and all recycling) uses the discrete
        # one-hot sequence MPNN produced, so the env var is cleared again below.
        if getattr(a, "init_mode", "random") == "gumbel":
            _lo = getattr(a, "min_gumbel_scale", None)
            _hi = getattr(a, "max_gumbel_scale", None)
            if _lo is not None and _hi is not None:
                _scale = random.uniform(_lo, _hi)
                print(f"  [gumbel] scale {_scale:.2f} drawn from [{_lo}, {_hi}]")
            else:
                _scale = getattr(a, "gumbel_scale", 2.0)
            os.environ["PH_GUMBEL_SCALE"] = str(_scale)
            os.environ["PH_GUMBEL_OMIT"] = str(getattr(a, "gumbel_omit", "C"))
            _gseed = getattr(a, "gumbel_seed", None)
            os.environ["PH_GUMBEL_SEED"] = str(_gseed if _gseed is not None else run_id)

        contact_filter_attempt = 0
        pdb_filename = ""
        structure = None
        output = None
        while True:
            output, structure, asym_ids = run_prediction(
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
                mask_inter_chain_pair_features=getattr(a, "mask_inter_chain_pair_features", False),
                masked_chain_pairs=self.masked_chain_pairs if self.masked_chain_pairs else None,
            )
            pdb_filename = f"{run_save_dir}/{a.name}_run_{run_id}_predicted_cycle_0.pdb"
            plddts = output["plddt"].detach().cpu().numpy()[0]
            save_pdb(structure, output["coords"], plddts, pdb_filename)
            if a.binder_type == "dna" or a.binder_type == "rna":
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

            pae_matrix = output["pae"].detach().cpu().numpy()
            if (
                a.binder_type in ("protein", "antibody")
                and a.mode != "unconditional"
            ):

                _asym = asym_ids[0] if asym_ids.ndim > 1 else asym_ids
                ipsae_min, ipsae_max, ipsae_mean = ipSAE(num_tokens=len(_asym),
                                                        asym_ids=_asym,
                                                        full_pae=pae_matrix)

                ipsae_min_values = ipsae_min[0][0][1:]
                ipsae_max_values = ipsae_max[0][0][1:]
                ipsae_mean_values = ipsae_mean[0][0][1:]
                ipsae = np.max(ipsae_min_values)
                ipsae_min = ipsae
                ipsae_max = np.max(ipsae_max_values)
                ipsae_mean = np.max(ipsae_mean_values)
            else:
                ipsae = 0.0
                ipsae_min = 0.0
                ipsae_max = 0.0
                ipsae_mean = 0.0
        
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
            new_seq = sample_seq(binder_length, seq_type=a.binder_type, exclude_P=a.exclude_P, frac_X=current_percent_X/100)
            retry_strands = [new_seq]
            if a.binder_type == "dna":
                retry_strands.append(new_seq.translate(str.maketrans("ACGTN", "TGCAN"))[::-1])
            for chain_index, binder_chain in enumerate(self.binder_chain.split(",")):
                update_binder_sequence(retry_strands[chain_index], binder_chain, data_cp)
            initial_seq = "/".join(retry_strands)
            print("updated binder sequence:", data_cp)
            clean_memory()

        # Seed structure is built: from here on the binder is always the discrete sequence
        # MPNN designed, never re-randomised.
        os.environ.pop("PH_GUMBEL_SCALE", None)

        clean_memory()
        # Capture Cycle 0 metrics
        for binder_chain in self.binder_chain.split(","):
            binder_chain_idx = CHAIN_TO_NUMBER[binder_chain]
            pair_chains = output["pair_chains_iptm"]
            if len(pair_chains) > 1:
                values = [
                    float(np.max([
                        pair_chains[binder_chain_idx][i].detach().cpu().numpy(),
                        pair_chains[i][binder_chain_idx].detach().cpu().numpy()
                    ]))
                    for i in range(len(pair_chains))
                    if i != binder_chain_idx
                ]
                chain_0_iptm = float(np.max(values) if values else 0.0)
            else:
                chain_0_iptm = 0.0
            run_metrics[f"cycle_0_iptm_{binder_chain}"] = chain_0_iptm

        run_metrics["cycle_0_iptm"] = float(np.max([run_metrics[f"cycle_0_iptm_{chain}"] for chain in self.binder_chain.split(",")]))
        run_metrics["cycle_0_plddt"] = float(
            output.get("complex_plddt", torch.tensor([0.0])).detach().cpu().numpy()[0]
        )
        run_metrics["cycle_0_iplddt"] = float(
            output.get("complex_iplddt", torch.tensor([0.0])).detach().cpu().numpy()[0]
        )
        run_metrics["cycle_0_ipsae"] = ipsae
        run_metrics["cycle_0_alanine"] = 0
        run_metrics["cycle_0_sequence"] = initial_seq

        del output
        del structure
        clean_memory()

        for cycle in range(a.num_cycles):
            print(f"\n--- Run {run_id}, Cycle {cycle + 1} --- [Sampling {a.num_mpnn_samples} designs]")

            if cycle > 2:
                if "constraints" in data_cp:
                    del data_cp["constraints"]
                if self.motif_scaffolding:
                    if "templates" in data_cp:
                        del data_cp["templates"]

            # 1. Setup MPNN Parameters
            cycle_norm = (cycle / (a.num_cycles - 1)) if a.num_cycles > 1 else 0.0
            alpha = a.alanine_bias_start - cycle_norm * (a.alanine_bias_start - a.alanine_bias_end)
            
            mpnn_model_arg = getattr(a, "mpnn_model", "auto")
            if mpnn_model_arg != "auto":
                model_type = mpnn_model_arg
            elif a.binder_type == "antibody":
                model_type = "ligand_mpnn" if (a.ligand_smiles or a.ligand_ccd or a.nucleic_seq) else "abmpnn"
            elif a.binder_type in ("dna", "rna"):
                model_type = "na_mpnn"
            elif a.ligand_smiles or a.ligand_ccd or a.nucleic_seq:
                model_type = "ligand_mpnn"
            else:
                model_type = "soluble_mpnn"

            design_kwargs = {
                "pdb_file": pdb_filename,
                "temperature": a.temperature,
                "chains_to_design": self.binder_chain,
                "num_samples": a.num_mpnn_samples, # Trigger multi-batch design
            }

            # omit_AA and bias_AA are protein-alphabet settings and must never reach
            # NAMPNN: the defaults mean "omit cysteine" (--omit_AA "C", design.py:...)
            # and "bias alanine" (bias_AA "A:<alpha>"), but against the nucleic
            # alphabet the same letters are CYTOSINE and ADENINE. Forwarding them
            # would silently design DNA/RNA with a base removed and another skewed.
            if a.binder_type not in ("dna", "rna"):
                design_kwargs["omit_AA"] = f"{a.omit_AA},P" if cycle == 0 else a.omit_AA
                design_kwargs["bias_AA"] = f"A:{alpha}" if a.alanine_bias else ""

            if self.motif_scaffolding:
                fixed_residues = []
                for chain in self.binder_chain.split(","):
                    if 'current_shifted_motifs' in locals() and not shifted_motif_fixed_positions:
                        for motif in current_shifted_motifs:
                            for pos in range(motif["shifted_start"], motif["shifted_end"] + 1): 
                                fixed_residues.append(f"{chain}{pos + 1}")
                    elif shifted_motif_fixed_positions:
                        for pos in shifted_motif_fixed_positions:
                            fixed_residues.append(f"{chain}{pos}")
                design_kwargs["fixed_residues"] = " ".join(fixed_residues)
            elif a.binder_type == "antibody" and 'antibody_fixed_positions' in locals() and antibody_fixed_positions:
                # Fix all framework (+ linker for scFv) residues; only CDR positions are redesigned
                fixed_residues = [f"A{pos}" for pos in antibody_fixed_positions]
                design_kwargs["fixed_residues"] = " ".join(fixed_residues)

            # 2. Sample & Predict multiple candidates
            all_samples_in_cycle = []

            # MPNN seed: fixed (default 111) or varying per cycle/design when set to -1
            mpnn_seed_arg = getattr(a, "mpnn_seed", 111)
            if mpnn_seed_arg is not None and mpnn_seed_arg < 0:
                mpnn_seed = 111 + int(run_id) * 1000 + cycle
            else:
                mpnn_seed = mpnn_seed_arg

            raw_sequences, _ = design_sequence(self.designer, model_type,
                                               use_argmax=getattr(a, "use_argmax_mpnn", False),
                                               seed=mpnn_seed,
                                               **design_kwargs)

            # Optional: inject an HBDesigner candidate into the pool
            if self.hbdesigner is not None and self.hbdesigner.available and a.binder_type == "protein":
                hb_result = self.hbdesigner.run(
                    pdb_path=pdb_filename,
                    binder_chain=self.binder_chain,
                    out_dir=f"{run_save_dir}/hbdes_cycle{cycle + 1}",
                )
                if hb_result:
                    raw_sequences.append(hb_result[0])

            # Drop homo-repeat samples (6+ identical consecutive residues) BEFORE the loop,
            # but never let the filter empty the cycle: if every sample is a homo-repeat the run
            # must still predict something, otherwise the best structure is never updated, the
            # next cycle redesigns on that same bad structure, and the run deadlocks.
            if a.binder_type == "protein":
                _clean = [q for q in raw_sequences
                          if not re.search(r'(.)\1{5}', q.split(":")[0].replace("X", ""))]
                if _clean:
                    if len(_clean) < len(raw_sequences):
                        print(f"  > Dropped {len(raw_sequences)-len(_clean)} homo-repeat sample(s)")
                    raw_sequences = _clean
                else:
                    print(f"  > All {len(raw_sequences)} samples are homo-repeats; "
                          f"predicting anyway so the cycle can recover")

            for s_idx, seq_str in enumerate(raw_sequences):
                print(f"  > Predicting Sample {s_idx + 1}/{len(raw_sequences)}")
                sample_data_cp = copy.deepcopy(data_cp)
                
                # Process sequence into data dictionary based on type
                if a.binder_type == "dna":
                    seq_parts = seq_str.split('/')
                    designed_strands = []
                    for bc in self.binder_chain.split(","):
                        strand = seq_parts[CHAIN_TO_NUMBER[bc]].translate(str.maketrans("acgtx", "ACGTN"))
                        update_binder_sequence(strand, bc, sample_data_cp)
                        designed_strands.append(strand)
                    s_seq = "/".join(designed_strands)
                elif a.binder_type == "rna":
                    s_seq = seq_str.split("/")[0].translate(str.maketrans("bdhuy", "ACGUN"))
                    update_binder_sequence(s_seq, self.binder_chain, sample_data_cp)
                else: # Protein / Antibody
                    s_seq = seq_str.split(":")[0]
                    update_binder_sequence(s_seq, self.binder_chain, sample_data_cp)

                # Run structure prediction
                s_out, s_struct, asym_ids = run_prediction(
                    sample_data_cp, self.binder_chain,
                    boltz_model=self.boltz_model, ccd_lib=self.ccd_lib,
                    ccd_path=self.ccd_path, device=self.device,
                    randomly_kill_helix_feature=False,
                    negative_helix_constant=0,
                    boltz_model_version=a.boltz_model_version,
                    pocket_conditioning=pocket_conditioning,
                    motif_scaffolding=self.motif_scaffolding,
                    current_shifted_motifs=current_shifted_motifs if self.motif_scaffolding else None,
                    original_motif_sequences=self.original_motif_sequences if self.motif_scaffolding else None,
                    binder_length=binder_length,
                    mask_inter_chain_pair_features=getattr(a, "mask_inter_chain_pair_features", False),
                    masked_chain_pairs=self.masked_chain_pairs if self.masked_chain_pairs else None,
                )

                # Detach and move to CPU to prevent memory bloat
                def detach_metrics(val):
                    if isinstance(val, torch.Tensor):
                        return val.detach().cpu()
                    elif isinstance(val, dict):
                        return {k: detach_metrics(v) for k, v in val.items()}
                    elif isinstance(val, list):
                        return [detach_metrics(v) for v in val]
                    else:
                        return val

                s_out = detach_metrics(s_out)

                # Evaluate Metrics
                # A sample occasionally returns without a pae head; that is a property of
                # the one sample, not the run. Losing the whole arm to it cost rescue_0
                # 31 of its 40 designs. Treat it as an unscorable sample instead: ipsae
                # stays 0.0 below, so the quality filter drops it and the run continues.
                _pae_t = s_out.get("pae")
                pae = _pae_t.detach().cpu().numpy() if _pae_t is not None else None
                # A sample missing its confidence heads lacks BOTH "pae" and
                # "pair_chains_iptm". Guarding only pae left this line raising
                # KeyError: 'pair_chains_iptm' and it killed refine_0 at 21/40 designs.
                _pci = s_out.get("pair_chains_iptm")
                s_iptm = float(np.max([
                    max(_pci[CHAIN_TO_NUMBER[bc]][i], _pci[i][CHAIN_TO_NUMBER[bc]])
                    for bc in self.binder_chain.split(",") for i in range(len(_pci)) if i != CHAIN_TO_NUMBER[bc]
                ])) if (_pci is not None and len(_pci) > 1) else 0.0

                s_ipsae = 0.0
                s_ipsae_min = 0.0
                s_ipsae_max = 0.0
                s_ipsae_mean = 0.0
                if (
                    a.binder_type in ("protein", "antibody")
                    and a.mode != "unconditional"
                    and pae is not None
                ):
                    tmp_p = f"{run_save_dir}/tmp_s{s_idx}.pdb"
                    save_pdb(s_struct, s_out["coords"], s_out["plddt"].numpy()[0], tmp_p)
                    _asym = asym_ids[0] if asym_ids.ndim > 1 else asym_ids
                    ipsae_min, ipsae_max, ipsae_mean = ipSAE(num_tokens=len(_asym),
                                                        asym_ids=_asym,
                                                        full_pae=pae)

                    ipsae_min_values = ipsae_min[0][0][1:]
                    ipsae_max_values = ipsae_max[0][0][1:]
                    ipsae_mean_values = ipsae_mean[0][0][1:]
                    s_ipsae = np.max(ipsae_min_values)
                    s_ipsae_min = np.max(ipsae_min_values)
                    s_ipsae_max = np.max(ipsae_max_values)
                    s_ipsae_mean = np.max(ipsae_mean_values)
                    os.remove(tmp_p)

                curr_plddt = float(s_out.get("complex_plddt", torch.tensor([0.0])).numpy()[0])
                s_alanine_count = s_seq.count("A") if a.binder_type == "protein" else 0.0
                s_alanine_pct = s_alanine_count / binder_length if binder_length != 0 else 0.0

                # --- ARCHIVE ALL VALID SAMPLES ---
                # Check if this specific sample passes the initial quality filter
                passes_initial_filter = (s_alanine_pct <= a.max_alanine_percentage) and \
                    ((s_ipsae > a.high_ipsae_threshold if a.get_best_ipsae else s_iptm > a.high_iptm_threshold) \
                    and curr_plddt > a.high_plddt_threshold)

                if passes_initial_filter:
                    # Create unified output directories
                    output_dirs = create_output_directories(self.save_dir)
                    
                    # Generate unified filename
                    seed_val = getattr(a, 'seed', None) or random.randint(1, 1000000)
                    structure_filename = generate_structure_filename(
                        jobname=a.name,
                        run_id=int(run_id),
                        cycle=cycle + 1,
                        mpnn_idx=s_idx,
                        seed=seed_val,
                        iptm=s_iptm,
                        ipsae=s_ipsae,
                        extension="pdb"
                    )
                    yaml_filename = structure_filename.replace(".pdb", ".yaml")
                    
                    # Save PDB structure temporarily for apo prediction
                    temp_pdb_path = f"{run_save_dir}/temp_holo_{s_idx}.pdb"
                    save_pdb(s_struct, s_out["coords"], s_out["plddt"].numpy()[0], temp_pdb_path)

                    # --- APO PREDICTION: Predict binder alone to check stability ---
                    apo_plddt = None
                    apo_rmsd = None
                    apo_passes_filter = True  # Default to True for non-protein binders
                    
                    if a.binder_type == "protein" and not a.motif_scaffolding:
                        try:
                            # Create apo data dictionary (binder only, no target)
                            apo_data = {
                                "sequences": [
                                    {
                                        "protein": {
                                            "id": ["A"],
                                            "sequence": s_seq,
                                            "msa": "empty",
                                        }
                                    }
                                ],
                            }
                            
                            # Run apo prediction
                            apo_out, apo_struct, _ = run_prediction(
                                apo_data,
                                "A",  # binder chain
                                boltz_model=self.boltz_model,
                                ccd_lib=self.ccd_lib,
                                ccd_path=self.ccd_path,
                                device=self.device,
                                boltz_model_version=a.boltz_model_version,
                            )
                            
                            # Get apo pLDDT
                            apo_plddt = float(apo_out.get("complex_plddt", torch.tensor([0.0])).cpu().numpy()[0])
                            
                            # Save apo structure temporarily for RMSD calculation
                            apo_pdb_path = temp_pdb_path.replace("_holo_", "_apo_")
                            save_pdb(apo_struct, apo_out["coords"], apo_out["plddt"].cpu().numpy()[0], apo_pdb_path)
                            
                            # Calculate RMSD between holo and apo structures
                            try:
                                xyz_holo, _ = get_CA_and_sequence(temp_pdb_path, chain_id="A")
                                xyz_apo, _ = get_CA_and_sequence(apo_pdb_path, chain_id="A")
                                apo_rmsd = float(np_rmsd(xyz_holo, xyz_apo))
                                print(f"  Apo check: pLDDT={apo_plddt:.2f}, RMSD={apo_rmsd:.2f}Å")
                                
                                # Check if apo metrics pass filter: RMSD < 2.5 and pLDDT > threshold
                                apo_passes_filter = (apo_rmsd < 2.5) and (apo_plddt > a.high_plddt_threshold)
                                
                                if not apo_passes_filter:
                                    print(f"  ❌ Apo filter failed: RMSD={apo_rmsd:.2f}Å (need <2.5), pLDDT={apo_plddt:.2f} (need >{a.high_plddt_threshold:.2f})")
                                else:
                                    print(f"  ✅ Apo filter passed: RMSD={apo_rmsd:.2f}Å, pLDDT={apo_plddt:.2f}")
                                    
                            except Exception as e:
                                print(f"WARNING: Could not calculate apo RMSD: {e}")
                                apo_passes_filter = False  # Fail closed if we can't compute
                            
                            # Clean up temp apo file
                            if os.path.exists(apo_pdb_path):
                                os.remove(apo_pdb_path)
                            
                            del apo_out, apo_struct
                            clean_memory()
                            
                        except Exception as e:
                            print(f"WARNING: Could not compute apo metrics: {e}")
                            apo_passes_filter = False  # Fail closed if prediction fails

                    # Only save if apo filter passes (or if non-protein binder)
                    if apo_passes_filter:
                        # Save YAML
                        yaml_path = os.path.join(output_dirs["yaml_dir"], yaml_filename)
                        with open(yaml_path, "w") as f:
                            yaml.dump(sample_data_cp, f, default_flow_style=False)

                        # Save PDB structure to final location
                        pdb_path = os.path.join(output_dirs["structure_dir"], structure_filename)
                        save_pdb(s_struct, s_out["coords"], s_out["plddt"].numpy()[0], pdb_path)
                        
                        # Clean up temp holo file
                        if os.path.exists(temp_pdb_path):
                            os.remove(temp_pdb_path)

                        # Determine target info for validation
                        target_seq_str = a.protein_seqs if a.protein_seqs else None
                        target_type_str = "protein" if a.protein_seqs else ("ligand" if (a.ligand_smiles or a.ligand_ccd) else ("nucleic" if a.nucleic_seq else None))
                        
                        # Build unified metrics dictionary
                        metrics_dict = create_metrics_dict(
                            jobname=a.name,
                            run_id=int(run_id),
                            cycle=cycle + 1,
                            seed=seed_val,
                            mpnn_sample_idx=s_idx,
                            binder_seq=s_seq,
                            # Target info for automatic validation
                            target_seq=target_seq_str,
                            target_type=target_type_str,
                            ligand_smiles=a.ligand_smiles if a.ligand_smiles else None,
                            ligand_ccd=a.ligand_ccd if a.ligand_ccd else None,
                            nucleic_seq=a.nucleic_seq if a.nucleic_seq else None,
                            nucleic_type=a.nucleic_type if a.nucleic_seq else None,
                            # Paths
                            structure_path=pdb_path,
                            yaml_path=yaml_path,
                            iptm=s_iptm,
                            ipsae=s_ipsae,
                            ipsae_min=s_ipsae_min,
                            ipsae_max=s_ipsae_max,
                            ipsae_mean=s_ipsae_mean,
                            binder_plddt=curr_plddt,  # Using complex plddt as binder plddt for now
                            complex_plddt=curr_plddt,
                            mpnn_temperature=a.temperature,  # the value sent to MPNN; the
                            # alanine ramp has its own column (mpnn_aa_bias)
                            # Blank for nucleic binders: the bias is not forwarded to
                            # NAMPNN (see design_kwargs above), so recording it here
                            # would claim an alanine bias that was never applied.
                            mpnn_aa_bias=("" if a.binder_type in ("dna", "rna")
                                          else (f"A:{alpha}" if a.alanine_bias else "")),
                            mpnn_model_type=model_type,
                            alanine_count=s_alanine_count,
                            selection_metric="ipsae" if a.get_best_ipsae else "iptm",
                            # Apo stability metrics
                            apo_plddt=apo_plddt,
                            apo_rmsd=apo_rmsd,
                        )
                        
                        # Save to unified CSV
                        summary_csv_path = get_csv_path(self.save_dir)
                        save_to_csv(metrics_dict, summary_csv_path)
                        print(f"  ✅ High quality design saved: {structure_filename}")
                    else:
                        # Clean up temp file if we're not saving
                        if os.path.exists(temp_pdb_path):
                            os.remove(temp_pdb_path)
                        print(f"  ❌ High quality design NOT saved: failed apo filter")

                all_samples_in_cycle.append({
                    "seq": s_seq, "iptm": s_iptm, "ipsae": s_ipsae, "plddt": curr_plddt,
                    "out": s_out, "struct": s_struct, "data": sample_data_cp, "alanine_pct": s_alanine_pct
                })
                clean_memory()
            # 3. Pick the Best Design to carry forward
            # Prefer samples with ≤20% alanine so a high-alanine outlier doesn't
            # poison the seed for subsequent cycles; fall back to unconstrained best.
            metric_key = "ipsae" if getattr(a, 'get_best_ipsae', False) else "iptm"
            low_ala = [s for s in all_samples_in_cycle if s["alanine_pct"] <= a.max_alanine_percentage]
            pool = low_ala if low_ala else all_samples_in_cycle

            if not pool:
                print(f"  ⚠️  All samples skipped this cycle (homo-repeat filter). Retaining previous best.")
                continue

            pool.sort(key=lambda x: x[metric_key], reverse=True)

            best_s = pool[0]
            
            # Carry over state for NEXT cycle
            seq, output, structure, data_cp = best_s["seq"], best_s["out"], best_s["struct"], best_s["data"]
            current_iptm, current_ipsae = best_s["iptm"], best_s["ipsae"]
            alanine_count = seq.count("A") if a.binder_type == "protein" else 0.0
            alanine_percentage = alanine_count / binder_length if binder_length != 0 else 0.0

            # Save best cycle PDB
            pdb_filename = f"{run_save_dir}/{a.name}_run_{run_id}_predicted_cycle_{cycle + 1}.pdb"

            save_pdb(structure, output["coords"], output["plddt"].detach().cpu().numpy()[0], pdb_filename)
            # --- LOGGING AND HIGH-QUALITY SAVING LOGIC ---
            curr_plddt = float(output.get("complex_plddt", torch.tensor([0.0])).detach().cpu().numpy()[0])
            curr_iplddt = float(output.get("complex_iplddt", torch.tensor([0.0])).detach().cpu().numpy()[0])

            run_metrics[f"cycle_{cycle + 1}_iptm"] = current_iptm
            run_metrics[f"cycle_{cycle + 1}_ipsae"] = current_ipsae
            run_metrics[f"cycle_{cycle + 1}_plddt"] = curr_plddt
            run_metrics[f"cycle_{cycle + 1}_iplddt"] = curr_iplddt
            run_metrics[f"cycle_{cycle + 1}_alanine"] = alanine_count
            run_metrics[f"cycle_{cycle + 1}_sequence"] = seq

            print(f"Cycle {cycle+1} Best -> ipTM: {current_iptm:.2f} ipsae: {current_ipsae:.2f} pLDDT: {curr_plddt:.2f}")
            # Update run-wide best trackers.
            # The score must beat the running best, not merely the absolute
            # threshold -- without `> _prev_best` this kept the LAST passing cycle
            # and discarded a better earlier one (cycle 3 at 0.97 lost to cycle 15
            # at 0.81), taking best_structure/best_sequence down with it.
            _cur_best_score = current_ipsae if a.get_best_ipsae else current_iptm
            _prev_best_score = best_ipsae if a.get_best_ipsae else best_iptm
            _best_threshold = a.high_ipsae_threshold if a.get_best_ipsae else a.high_iptm_threshold
            if (alanine_percentage <= a.max_alanine_percentage
                    and _cur_best_score > _best_threshold
                    and _cur_best_score > _prev_best_score):
                best_iptm, best_ipsae, best_seq, best_cycle_idx = current_iptm, current_ipsae, seq, cycle + 1
                best_structure = copy.deepcopy(structure)
                best_output = shallow_copy_tensor_dict(output)
                best_alanine_percentage = alanine_percentage
                best_pdb_filename = f"{run_save_dir}/{a.name}_run_{run_id}_best_structure.pdb"
                save_pdb(best_structure, best_output["coords"], best_output["plddt"].detach().cpu().numpy()[0], best_pdb_filename)

            del output, structure
            clean_memory()

        # End of cycle visualization
        if best_structure is not None and a.plot:
            plot_from_pdb(best_pdb_filename)
            
        elif best_structure is None:
            print(
                f"\nNo design passed the quality and sequence filters for run {run_id}."
            )

        # Finalize best metrics for CSV
        if best_alanine_percentage is not None and best_alanine_percentage <= a.max_alanine_percentage:
            run_metrics["best_iptm"] = float(best_iptm)
            run_metrics["best_ipsae"] = float(best_ipsae)
            run_metrics["best_cycle"] = best_cycle_idx
            run_metrics["best_plddt"] = float(
                best_output.get("complex_plddt", torch.tensor([0.0]))
                .detach()
                .cpu()
                .numpy()[0]
            )
            run_metrics["best_sequence"] = best_seq
            run_metrics["best_structure_path"] = best_pdb_filename
        else:
            run_metrics["best_iptm"] = float("nan")
            run_metrics["best_ipsae"] = float("nan")
            run_metrics["best_cycle"] = None
            run_metrics["best_plddt"] = float("nan")
            run_metrics["best_sequence"] = None
            run_metrics["best_structure_path"] = None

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
                    f"cycle_{i}_sequence",
                ]
            )
        # Best metric columns (standardized names for validation compatibility)
        columns.extend(["best_iptm", "best_ipsae", "best_cycle", "best_plddt", "best_sequence", "best_structure_path"])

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

    def _get_python_for_validation(self, mode: str) -> str:
        """Return the Python interpreter to use for the given validation mode."""
        if mode == "af3":
            # AF3 needs its own conda env (JAX-based, separate from Boltz/Chai PyTorch env).
            # AF3_PYTHON env var overrides; default is the repo-local af3 env.
            default = str(Path(__file__).parent.parent / ".conda" / "envs" / "af3" / "bin" / "python")
            return os.environ.get("AF3_PYTHON", default)
        if mode == "af2":
            # ColabFold ships its own conda env with JAX + AF2 weights.
            default = "/home/jupyter-yehlin/localcolabfold/colabfold-conda/bin/python"
            return os.environ.get("AF2_PYTHON", default)
        if mode == "esmfold2":
            # ESMFold2 ships its own conda env (esm 3.x + transformers, py3.12).
            default = str(Path(__file__).parent.parent / ".conda" / "envs" / "esmfold2" / "bin" / "python")
            return os.environ.get("ESMFOLD2_PYTHON", default)
        return sys.executable

    def _run_validation(self):
        """Call the unified validation module after design."""
        from pathlib import Path
        a = self.args
        validation_script = Path(__file__).parent.parent / "validation" / "run_validation.py"
        python = self._get_python_for_validation(a.validate_with)
        cmd = [
            python, str(validation_script),
            "--mode", a.validate_with,
            "--design-model", "boltz",
            "--design-output-dir", self.save_dir,
            "--output-dir", self.save_dir,
            "--device", f"cuda:{a.gpu_id}",
            "--iptm-threshold", str(a.high_iptm_threshold),
            "--plddt-threshold", str(a.high_plddt_threshold),
        ]
        # Without this the validator declares the binder as protein. ACGT are all
        # valid amino acids, so a nucleic binder would not error -- it would fold as
        # a peptide and return a plausible score.
        if a.binder_type in ("dna", "rna"):
            cmd += ["--binder-type", a.binder_type]
        if a.msa_mode == "mmseqs":
            msa_cache_path = Path(self.protein_hunter_save_dir) / "msa_cache.json"
            cached_msa = ""
            if msa_cache_path.exists():
                cache = json.loads(msa_cache_path.read_text())
                target_seq = smart_split(a.protein_seqs)[0] if a.protein_seqs else ""
                cached_msa = cache.get(target_seq, "")
            if cached_msa and cached_msa != "empty":
                # process_msa returns .npz (Boltz format); AF3 needs .a3m text
                if cached_msa.endswith(".npz"):
                    cached_msa = cached_msa[:-4] + ".a3m"
                if Path(cached_msa).exists():
                    cmd.extend(["--msa-mode", cached_msa])
                else:
                    cmd.extend(["--msa-mode", "mmseqs"])
            else:
                cmd.extend(["--msa-mode", "mmseqs"])
        if getattr(a, "template_path", ""):
            cmd.extend(["--template-path", a.template_path])
            if getattr(a, "template_cif_chain_id", ""):
                cmd.extend(["--template-cif-chain-id", a.template_cif_chain_id])
        # Antibodies: give the binder (antibody) chain an MSA too — matches AF3's
        # default and is required for meaningful af3 antibody-antigen scoring.
        # (single-seq binder is correct only for de novo designs.)
        if a.binder_type == "antibody" and a.validate_with in ("af3", "boltz"):
            cmd.append("--msa-binder")
        env = os.environ.copy()
        if a.validate_with == "af3":
            af3_env = str(Path(__file__).parent.parent / ".conda" / "envs" / "af3")
            env["PATH"] = f"{af3_env}/bin:{env.get('PATH', '')}"
            env.setdefault("XLA_FLAGS", f"--xla_gpu_cuda_data_dir={af3_env}")
        print(f"\n{'='*50}\nRunning {a.validate_with} validation...\n{'='*50}")
        subprocess.run(cmd, env=env, check=True)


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

        # 4. Run Validation
        if getattr(self.args, "validate_with", "none") != "none":
            self._run_validation()