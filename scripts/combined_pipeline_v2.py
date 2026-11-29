import argparse
import os
from pkgutil import ModuleInfo
import sys
import copy
import random
import numpy as np
import torch
import yaml
import pandas as pd
import shutil
from pathlib import Path

# --- Adjust path to access sibling modules like boltz_ph and LigandMPNN ---
# Assuming this script lives at the same level as boltz_ph and chai_ph directories.
sys.path.append(os.path.join(os.path.dirname(__file__), "..")) 
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "boltz_ph"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "chai_ph"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "LigandMPNN"))

# --- Imports from Existing Modules (Requires availability in the environment) ---
from boltz_ph.constants import CHAIN_TO_NUMBER
from boltz_ph.model_utils import (
    binder_binds_contacts,
    clean_memory,
    design_sequence,
    get_boltz_model,
    load_canonicals,
    save_pdb,
    shallow_copy_tensor_dict,
    smart_split,
)
# Note: run_prediction, plot_run_metrics, etc. must be available in boltz_ph.model_utils or global path
from boltz_ph.pipeline import InputDataBuilder # Reuse data preparation logic

from chai_ph.predict import ChaiFolder
from chai_ph.helpers import (
    clean_protein_sequence,
    is_smiles,
    get_backbone_coords_from_result,
)
from chai_ph.pipeline import optimize_protein_design
from LigandMPNN.wrapper import LigandMPNNWrapper

# --- Custom Runner Class for Boltz+Chai Design ---


import numpy as np
import math

# ===================== UTILITIES =====================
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



class ProteinHunter_Boltz_Chai:
    """
    Core class to manage the Boltz+Chai design pipeline, alternating between
    Boltz and Chai structure prediction in each design cycle.
    """

    def __init__(self, args):
        self.args = args
        self.device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        # --- 1. Setup Directories & Chains ---
        self.save_dir = f"./{args.folder_name}/{args.name}"
        os.makedirs(self.save_dir, exist_ok=True)
        self.binder_chain = "A" # The chain to be designed
        self.target_chain = "B" # Primary target chain

        # --- 2. Initialize Shared Components ---
        self.ccd_lib = load_canonicals(str(Path(args.ccd_path).expanduser()))
        self.designer = LigandMPNNWrapper("./LigandMPNN/run.py")
        
        # --- 3. Initialize Boltz Model ---
        boltz_predict_args = {
            "recycling_steps": args.recycling_steps,
            "sampling_steps": args.diffuse_steps,
            "diffusion_samples": 1,
            "write_confidence_summary": True,
            "max_parallel_samples": 1,
        }
        self.boltz_model = get_boltz_model(
            checkpoint=args.boltz_model_path,
            predict_args=boltz_predict_args,
            device=self.device,
            model_version=args.boltz_model_version,
            no_potentials=False if args.contact_residues else True,
            grad_enabled=args.grad_enabled,
        )

        # --- 4. Initialize Chai Folder (State Manager) ---
        # ChaiFolder needs to be initialized only once per run
        self.chai_folder = ChaiFolder(device=self.device)

        # --- 5. Prepare Base Data ---
        self.data_builder = InputDataBuilder(args)
        self.base_data, self.pocket_conditioning = self.data_builder.build()
        self.target_seq = self._extract_target_sequence(self.base_data)
        self.is_ligand_target = is_smiles(self.target_seq) if self.target_seq else False
        self.target_entity_type = "ligand" if self.is_ligand_target else "protein"
        self.use_entity_names = [self.binder_chain]
        if self.target_seq:
             self.use_entity_names.append(self.target_chain)
        
        print("✅ ProteinHunter_Boltz_Chai initialized.")

    def _extract_target_sequence(self, data):
        """Extracts the sequence of the primary target chain (B) or SMILES/CCD."""
        for entry in data.get("sequences", []):
            if "protein" in entry and self.target_chain in entry["protein"]["id"]:
                return entry["protein"]["sequence"]
            if "ligand" in entry and self.target_chain in entry["ligand"]["id"]:
                return entry["ligand"].get("smiles") or entry["ligand"].get("ccd")
        return None

    def _prepare_chai_chains(self, binder_seq, template_path=None):
        """Prepares the chains list structure required by ChaiFolder."""
        a = self.args
        chains = []
        
        # 1. Target Chain (B)
        if self.target_seq:
            target_opts = {"use_esm": not self.is_ligand_target, "align": 1.0}
            # For the target, Chai should always use the initial template if provided
            if a.template_path and not self.is_ligand_target:
                 target_opts.update({
                     "template_pdb": a.template_path.split(',')[0], # Use first template path for B
                     "template_chain_id": self.target_chain
                 })
            chains.append([self.target_seq, self.target_chain, self.target_entity_type, target_opts])

        # 2. Binder Chain (A)
        binder_opts = {
            "use_esm": a.hysteresis_mode in ["esm"],
            "cyclic": a.cyclic,
            "align": 1.0
        }
        if template_path:
            # When folding in subsequent cycles, the previous output structure is the template
            binder_opts.update({
                "template_pdb": template_path,
                "template_chain_id": self.binder_chain,
                "randomize_template_sequence": a.randomize_template_sequence,
            })
        
        chains.append([binder_seq, self.binder_chain, "protein", binder_opts])
        return chains

    def _run_boltz_fold_cycle(self, data_cp, run_id, cycle_idx, previous_pdb_path=None):
        """Execute a single structure prediction using Boltz model."""
        a = self.args
        run_save_dir = os.path.join(self.save_dir, f"run_{run_id}")
        
        # Boltz prediction relies on sequence being set in data_cp['sequences']
        # The sequence has already been updated by MPNN in the main loop before this call.
        
        # If running after Chai, we need to pass the previous structure as template
        if previous_pdb_path:
            pass


        from boltz_ph.model_utils import run_prediction

        output, structure = run_prediction(
            data_cp,
            self.binder_chain,
            randomly_kill_helix_feature=False, # Disable initial filtering features
            negative_helix_constant=0.0,
            boltz_model=self.boltz_model,
            ccd_lib=self.ccd_lib,
            ccd_path=a.ccd_path,
            logmd=False,
            device=self.device,
            boltz_model_version=a.boltz_model_version,
            pocket_conditioning=self.pocket_conditioning,
        )
        
        pdb_filename = f"{run_save_dir}/{a.name}_run_{run_id}_boltz_cycle_{cycle_idx}.pdb"
        
        # Use model_utils.save_pdb from boltz_ph
        plddts = output["plddt"].detach().cpu().numpy()[0]
        save_pdb(structure, output["coords"], plddts, pdb_filename)
        
        # Calculate ipTM (Boltz style)
        current_chain_idx = CHAIN_TO_NUMBER[self.binder_chain]
        pair_chains = output["pair_chains_iptm"]
        current_iptm = 0.0
        if len(pair_chains) > 1:
            values = [
                (pair_chains[current_chain_idx][i].detach().cpu().numpy() + 
                 pair_chains[i][current_chain_idx].detach().cpu().numpy()) / 2.0
                for i in range(len(pair_chains)) if i != current_chain_idx
            ]
            current_iptm = float(np.mean(values) if values else 0.0)


        pae_matrix = output["pae"].detach().cpu().numpy()[0]   # (N×N numpy array from Boltz1.0)        
        computed_ipsae = compute_ipsae_from_pdb(pdb_filename, pae_matrix)['ipsae_d0res_asym']
        current_ipsae = np.mean([computed_ipsae[c1][c2] for c1 in computed_ipsae for c2 in computed_ipsae[c1] if c1 != c2])
        print(f"current_ipsae: {current_ipsae:.2f}")

        metrics = {
            "model": "Boltz",
            "iptm": current_iptm,
            "plddt": float(output.get("complex_plddt", torch.tensor([0.0])).detach().cpu().numpy()[0]),
            "iplddt": float(output.get("complex_iplddt", torch.tensor([0.0])).detach().cpu().numpy()[0]),
            "ipsae": current_ipsae,
        }
        
        return pdb_filename, metrics

    def _run_chai_fold_cycle(self, binder_seq, run_id, cycle_idx, previous_pdb_path):
        """Execute a single structure prediction using Chai model."""
        a = self.args
        run_save_dir = os.path.join(self.save_dir, f"run_{run_id}")
        
        # Chai configuration parameters (based on args)
        chai_opts = {
            "use_esm": a.hysteresis_mode in ["esm"],
            "use_esm_target": a.hysteresis_mode in ["esm"] and not self.is_ligand_target,
            "pde_cutoff_intra": 1.5 if a.hysteresis_mode == "templates" else 0.0,
            "pde_cutoff_inter": 3.0 if a.hysteresis_mode == "templates" else 0.0,
            "partial_diffusion": 0.5 if a.hysteresis_mode == "partial_diffusion" else 0.0,
        }
        print(f"chai_opts: {chai_opts}")

        # The core Chai function runs the full design cycle, but here we run only
        # for n_steps=1 and force it to use the previous structure as a template
        # by passing previous_pdb_path as target_pdb and adjusting parameters.
        
        # We need a dummy `optimize_protein_design` wrapper that executes *one* folding step.
        # Since I cannot easily extract the single-step folding from the original module,
        # I must call the full function with n_steps=1 (n_cycles=1).
        
        # We need to save the current structure to a PDB/CIF file
        prefix = f"{run_save_dir}/chai_temp_run_{cycle_idx}"
        os.makedirs(prefix, exist_ok=True)
        
        # Note: The original implementation of Chai's optimize_protein_design handles
        # the initial folding and subsequent n_steps loop internally.
        # We use a custom parameter set to enforce single-cycle template-based folding.
        print("Running Chai folding cycle...")


        result_state = optimize_protein_design(
            folder=self.chai_folder,
            designer=self.designer, # Passed for internal MPNN use, though we only fold here
            initial_seq=binder_seq,
            target_seq=self.target_seq,
            target_pdb=None, # Use previous PDB as template
            target_pdb_chain=None, # Treat binder as a target for template alignment
            prefix=prefix,
            save_cif_file_name=f"{run_save_dir}/{a.name}_run_{run_id}_chai_cycle_{cycle_idx}.cif",
            n_steps=0, # Only run a single "design" step which is essentially a folding step
            num_trunk_recycles=a.n_recycles,
            num_diffn_timesteps=a.n_diff_steps,
            temperature=a.temperature,
            alanine_bias=a.alanine_bias,
            alanine_bias_start=a.alanine_bias_start,
            alanine_bias_end=a.alanine_bias_end,
            use_alignment=True,
            align_to="all",
            randomize_template_sequence=True, # Use previous structure's sequence
            omit_AA=a.omit_aa,
            cyclic=a.cyclic,
            final_validation=False,
            plot=False,
            # Pass custom Chai hysteresis options
            **chai_opts,
        )
        if not result_state or not result_state.get("state") or not result_state["state"].result:
            print(f"❌ Chai folding failed at cycle {cycle_idx}. Skipping metrics.")
            return None, None
            
        final_cif_path = f"{run_save_dir}/{a.name}_run_{run_id}_chai_cycle_{cycle_idx}.cif"
        
        # Chai saves the final structure inside the result_state logic, but we 
        
        self.chai_folder.restore_state(result_state["state"])
        self.chai_folder.save(final_cif_path, use_entity_names=self.use_entity_names)
        

        # For Chai, skip ipsae computation for now
        current_ipsae = 0.0

        metrics = {
            "model": "Chai",
            "iptm": result_state["state"].result.get("iptm", 0.0),
            "plddt": result_state["state"].result.get("plddt", 0.0).mean().item(),
            "iplddt": 0.0, # Not directly calculated/reported in the same way as Boltz
            "ipsae": current_ipsae,
        }
        
        return final_cif_path, metrics


    def _mpnn_design_cycle(self, pdb_path, cycle_idx, binder_length):
        """Execute the sequence design step using LigandMPNN."""
        a = self.args
        
        # Calculate bias parameters for MPNN
        cycle_norm = (cycle_idx / (a.num_cycles - 1)) if a.num_cycles > 1 else 0.0
        alpha = a.alanine_bias_start - cycle_norm * (
            a.alanine_bias_start - a.alanine_bias_end
        )

        print(f"pdb_path: {pdb_path}")
        
        model_type = "ligand_mpnn" if (self.is_ligand_target or a.nucleic_seq) else "soluble_mpnn"
        
        design_kwargs = {
            "pdb_file": pdb_path,
            "temperature": a.temperature,
            "chains_to_design": self.binder_chain,
            "omit_AA": a.omit_aa,
            "bias_AA": f"A:{alpha}" if a.alanine_bias else "",
        }

        # Use the imported design_sequence wrapper (assumed accessible)
        seq_str, _ = design_sequence(self.designer, model_type, **design_kwargs)
        
        # Extract the sequence for the binder chain (A)
        # Note: sequence string format is "B:SEQ_B:A:SEQ_A..." or similar
        try:
            parts = seq_str.split(":")
            print(f"parts: {parts}")
            # seq = parts[parts.index(self.binder_chain) + 1]
            seq = parts[0]
            alanine_count = seq.count("A")
        except:
            print(f"Error: Could not parse sequence string from MPNN: {seq_str}")
            seq = "X" * binder_length # Fallback
            alanine_count = 0

        return seq, alanine_count
    def _repredict_final_design(self, final_seq, run_id, data_cp):
        """Repredict the final design using both Boltz and Chai models.
        
        Args:
            final_seq: The final designed binder sequence
            run_id: The run identifier
            data_cp: The data dictionary for Boltz
            modified_target_seq: Optional modified target sequence for reprediction.
                                If provided, will use this instead of the original target.
        """
        a = self.args
        # If modified target is provided, create new data_cp with modified target
        if a.modified_target_seq:
            # Create new args with modified target
            modified_args = copy.deepcopy(a)
            modified_args.protein_seqs = a.modified_target_seq
            modified_args.name = f"{a.name}_modified_target"
            
            # Build new data dictionary with modified target
            self.data_builder_final = InputDataBuilder(modified_args)
            self.base_data_final, self.pocket_conditioning_final = self.data_builder_final.build()
            data_cp_to_use = copy.deepcopy(self.base_data_final)
        else:
            data_cp_to_use = copy.deepcopy(data_cp)
        
        print(f"final repredict data: {data_cp_to_use}")
        run_save_dir = os.path.join(self.save_dir, f"run_{run_id}")
        repredict_metrics = {}
        
        print(f"\n🔄 Repredicting final design for run {run_id}...")
        
        # Store original target sequence
        original_target_seq = self.target_seq
        
        # If modified target is provided, temporarily update it
        if a.modified_target_seq:
            print(f"  → Using modified target sequence for reprediction")
            print(f"    Original: {original_target_seq[:50]}...")
            print(f"    Modified: {a.modified_target_seq[:50]}...")
            self.target_seq = a.modified_target_seq
        
        # Update sequence in data_cp_to_use for Boltz
        def update_binder_sequence(new_seq, data_dict):
            for seq_entry in data_dict["sequences"]:
                if ("protein" in seq_entry and self.binder_chain in seq_entry["protein"]["id"]):
                    seq_entry["protein"]["sequence"] = new_seq
                    return
            raise ValueError("Binder chain not found in data dictionary.")
        
        update_binder_sequence(final_seq, data_cp_to_use)
        
        # 1. Repredict with Boltz
        try:
            print("  → Repredicting with Boltz...")
            boltz_pdb_path, boltz_metrics = self._run_boltz_fold_cycle(
                data_cp_to_use, run_id, "final_boltz", previous_pdb_path=None
            )
            # Rename to final design file
            suffix = "_modified" if a.modified_target_seq else ""
            final_boltz_path = f"{run_save_dir}/{a.name}_run_{run_id}_final_boltz{suffix}.pdb"
            if boltz_pdb_path and os.path.exists(boltz_pdb_path):
                shutil.copy(boltz_pdb_path, final_boltz_path)
                repredict_metrics["final_boltz_iptm"] = float(boltz_metrics["iptm"])
                repredict_metrics["final_boltz_ipsae"] = float(boltz_metrics["ipsae"])
                repredict_metrics["final_boltz_plddt"] = float(boltz_metrics["plddt"])
                repredict_metrics["final_boltz_iplddt"] = float(boltz_metrics["iplddt"])
                print(f"  ✅ Boltz reprediction saved: {final_boltz_path}")
            else:
                print("  ❌ Boltz reprediction failed")
                repredict_metrics["final_boltz_iptm"] = 0.0
                repredict_metrics["final_boltz_plddt"] = 0.0
                repredict_metrics["final_boltz_iplddt"] = 0.0
        except Exception as e:
            print(f"  ❌ Boltz reprediction error: {e}")
            repredict_metrics["final_boltz_iptm"] = 0.0
            repredict_metrics["final_boltz_plddt"] = 0.0
            repredict_metrics["final_boltz_iplddt"] = 0.0
        
        # 2. Repredict with Chai
        try:
            print("  → Repredicting with Chai...")
            chai_cif_path, chai_metrics = self._run_chai_fold_cycle(
                final_seq, run_id, "final_chai", previous_pdb_path=None
            )
            # Rename to final design file
            suffix = "_modified" if a.modified_target_seq else ""
            final_chai_path = f"{run_save_dir}/{a.name}_run_{run_id}_final_chai{suffix}.cif"
            if chai_cif_path and os.path.exists(chai_cif_path):
                shutil.copy(chai_cif_path, final_chai_path)
                repredict_metrics["final_chai_iptm"] = float(chai_metrics["iptm"])
                repredict_metrics["final_chai_ipsae"] = float(chai_metrics["ipsae"])
                repredict_metrics["final_chai_plddt"] = float(chai_metrics["plddt"])
                repredict_metrics["final_chai_iplddt"] = float(chai_metrics["iplddt"])
                print(f"  ✅ Chai reprediction saved: {final_chai_path}")
            else:
                print("  ❌ Chai reprediction failed")
                repredict_metrics["final_chai_iptm"] = 0.0
                repredict_metrics["final_chai_plddt"] = 0.0
                repredict_metrics["final_chai_iplddt"] = 0.0
        except Exception as e:
            print(f"  ❌ Chai reprediction error: {e}")
            repredict_metrics["final_chai_iptm"] = 0.0
            repredict_metrics["final_chai_plddt"] = 0.0
            repredict_metrics["final_chai_iplddt"] = 0.0
        
        # Restore original target sequence
        if a.modified_target_seq:
            self.target_seq = original_target_seq
        
        # Clean up memory
        clean_memory()
        torch.cuda.empty_cache()
        
        return repredict_metrics

    def run_pipeline(self):
        """Orchestrates the alternating Boltz/Chai design pipeline."""
        a = self.args
        all_run_metrics = []
        successful_designs = []
        
        if a.seq == "":
            binder_length = random.randint(a.min_protein_length, a.max_protein_length)
        else:
            binder_length = len(a.seq)
        
        for design_id in range(self.args.num_designs):
            run_id = str(design_id)
            run_save_dir = os.path.join(self.save_dir, f"run_{run_id}")
            os.makedirs(run_save_dir, exist_ok=True)
            print("\n=======================================================")
            print(f"=== Starting Boltz+Chai Run {run_id}/{a.num_designs - 1} ===")
            print("=======================================================")

            # 1. Setup initial state
            data_cp = copy.deepcopy(self.base_data)
            
            # Set initial binder sequence
            
            def sample_seq(length: int, seq_type: str = "protein", exclude_P: bool = True, beta_bias: bool = False, frac_X: float = 0.0,) -> str:
                """Samples a random sequence of the given length, optionally excluding Proline (P) and including 'X' residues."""
                if seq_type == "protein":
                    if beta_bias:
                        aas = "VIYFWT" + ("" if exclude_P else "P")
                    else:
                        aas = "ACDEFGHIKLMNQRSTVWY" + ("" if exclude_P else "P")
                    num_x = round(length * frac_X)
                    pool = aas if aas else "X"
                    seq_list = ["X"] * num_x + random.choices(pool, k=length - num_x)
                    random.shuffle(seq_list)
                    return "".join(seq_list)
                elif seq_type == "dna":
                    # return "".join(random.choices("ACGT", k=length))
                    return "N" * length
                elif seq_type == "rna":
                    # return "".join(random.choices("AUCG", k=length))
                    return "N" * length

            initial_seq = sample_seq(binder_length, seq_type="protein", exclude_P=a.exclude_P, beta_bias=a.beta_bias, frac_X=a.percent_X/100)
            print(f"initial_seq: {initial_seq}")


            # Helper to update sequence in the data dictionary
            def update_binder_sequence(new_seq, data_dict):
                for seq_entry in data_dict["sequences"]:
                    if ("protein" in seq_entry and self.binder_chain in seq_entry["protein"]["id"]):
                        seq_entry["protein"]["sequence"] = new_seq
                        return
                raise ValueError("Binder chain not found in data dictionary.")

            update_binder_sequence(initial_seq, data_cp)
            current_pdb_path = None
            current_seq = initial_seq
            run_metrics = {"run_id": run_id, "binder_length": binder_length}

            # 2. Iterative Cycles
            for cycle in range(a.num_cycles):
                print(f"\n--- Run {run_id}, Cycle {cycle + 1} ---")
                # --- A. STRUCTURE PREDICTION (Alternating) ---
                # --- A. STRUCTURE PREDICTION (Alternating) ---
                if a.chai_only:
                    # CHAI only mode
                    current_pdb_path, fold_metrics = self._run_chai_fold_cycle(
                        current_seq, run_id, cycle + 1, current_pdb_path
                    )
                elif a.boltz_only:
                    # BOLTZ only mode
                    current_pdb_path, fold_metrics = self._run_boltz_fold_cycle(
                        data_cp, run_id, cycle + 1, current_pdb_path
                    )
                else:
                    if a.boltz_first:
                        # BOLTZ Cycle (e.g., Cycle 0, 2, 4...)
                        if cycle % 2 == 0:
                            current_pdb_path, fold_metrics = self._run_boltz_fold_cycle(
                                data_cp, run_id, cycle + 1, current_pdb_path
                            )
                        else:
                            # CHAI Cycle (e.g., Cycle 1, 3, 5...)
                            current_pdb_path, fold_metrics = self._run_chai_fold_cycle(
                                current_seq, run_id, cycle + 1, current_pdb_path
                            )
                    else:
                        # CHAI Cycle (e.g., Cycle 0, 2, 4...)
                        if cycle % 2 == 0:
                            current_pdb_path, fold_metrics = self._run_chai_fold_cycle(
                                current_seq, run_id, cycle + 1, current_pdb_path
                            )
                        else:
                            # BOLTZ Cycle (e.g., Cycle 1, 3, 5...)
                            current_pdb_path, fold_metrics = self._run_boltz_fold_cycle(
                                data_cp, run_id, cycle + 1, current_pdb_path
                            )
                
                if not current_pdb_path:
                    print(f"Skipping rest of cycle {cycle + 1} due to folding failure.")
                    current_pdb_path = f"{run_save_dir}/last_failed_pdb.pdb" # Dummy fallback
                    continue

                # --- B. SEQUENCE DESIGN (MPNN) ---
                new_seq, alanine_count = self._mpnn_design_cycle(
                    current_pdb_path, cycle, binder_length
                )
                
                # --- C. UPDATE STATE AND LOG METRICS ---
                current_seq = new_seq
                update_binder_sequence(current_seq, data_cp)
                
                # Log metrics
                run_metrics.update({
                    f"cycle_{cycle + 1}_model": fold_metrics['model'],
                    f"cycle_{cycle + 1}_iptm": float(fold_metrics['iptm']),
                    f"cycle_{cycle + 1}_plddt": float(fold_metrics['plddt']),
                    f"cycle_{cycle + 1}_ipsae": float(fold_metrics['ipsae']),
                    f"cycle_{cycle + 1}_alanine": alanine_count,
                    f"cycle_{cycle + 1}_seq": current_seq,
                })
                
                print(
                    f"Model: {fold_metrics['model']} | iPTM: {float(fold_metrics['iptm']):.2f} | "
                    f"pLDDT: {float(fold_metrics['plddt']):.2f} | ipSAE: {float(fold_metrics['ipsae']):.2f} | "
                    f"Alanine: {alanine_count} | Seq: {current_seq[:20]}..."
                )
                
                # Check if design meets quality thresholds for final reprediction
                if (fold_metrics['ipsae'] > a.high_ipsae_threshold and 
                    fold_metrics['plddt'] > a.high_plddt_threshold):
                    print(f"\n🎯 Design meets quality thresholds (ipSAE > {a.high_ipsae_threshold}, pLDDT > {a.high_plddt_threshold})")
                    print(f"   Triggering final reprediction...")
                    
                    # Perform final reprediction with original target
                    repredict_metrics = self._repredict_final_design(current_seq, run_id, data_cp)
                    
                    # Check if Boltz repredicted metrics meet thresholds
                    boltz_passes = (repredict_metrics.get('final_boltz_ipsae', 0.0) > a.high_ipsae_threshold and 
                                   repredict_metrics.get('final_boltz_plddt', 0.0) > a.high_plddt_threshold)
                    
                    if boltz_passes:
                        print(f"   ✅ Boltz reprediction confirms quality! Saving as successful design.")
                        success_entry = {
                            "run_id": run_id,
                            "cycle": cycle + 1,
                            "sequence": current_seq,
                            "binder_length": binder_length,
                            "original_ipsae": fold_metrics['ipsae'],
                            "original_plddt": fold_metrics['plddt'],
                            **repredict_metrics
                        }
                        
                        # If modified target exists, also repredict with it
                        if hasattr(a, 'modified_target_seq') and a.modified_target_seq:
                            print(f"   → Also repredicting with modified target...")
                            modified_metrics = self._repredict_final_design(
                                current_seq, run_id, data_cp)
                            
                            for key, value in modified_metrics.items():
                                success_entry[f"modified_{key}"] = value
                        
                        successful_designs.append(success_entry)
                        
                        # Save successful designs immediately
                        success_csv = os.path.join(self.save_dir, "success_designs.csv")
                        success_df = pd.DataFrame(successful_designs)
                        success_df.to_csv(success_csv, index=False)
                        print(f"   💾 Saved to {success_csv}")
                    else:
                        print(f"   ⚠️ Boltz reprediction did not meet thresholds. Not saving as successful design.")
                
                # Clean up GPU memory
                clean_memory()
                torch.cuda.empty_cache()

            # 3. Final Reprediction (if enabled and not already done)
            if a.repredict:
                print(f"\n{'='*60}")
                print(f"=== Final Reprediction for Run {run_id} ===")
                print(f"{'='*60}")
                
                # First, repredict with original target
                repredict_metrics = self._repredict_final_design(current_seq, run_id, data_cp)
                run_metrics.update(repredict_metrics)
                
                # If modified target sequence is provided, also repredict with it
                if hasattr(a, 'modified_target_seq') and a.modified_target_seq:
                    print(f"\n{'='*60}")
                    print(f"=== Reprediction with Modified Target ===")
                    print(f"{'='*60}")
                    modified_metrics = self._repredict_final_design(
                        current_seq, run_id, data_cp)
                    
                    # Add modified metrics with different keys
                    for key, value in modified_metrics.items():
                        run_metrics[f"modified_{key}"] = value
                    
                    print(f"\n✅ Modified target reprediction complete for run {run_id}")
                    print(f"  Boltz - iPTM: {modified_metrics.get('final_boltz_iptm', 0.0):.3f}, "
                          f"pLDDT: {modified_metrics.get('final_boltz_plddt', 0.0):.3f}")
                    print(f"  Chai  - iPTM: {modified_metrics.get('final_chai_iptm', 0.0):.3f}, "
                          f"pLDDT: {modified_metrics.get('final_chai_plddt', 0.0):.3f}")
                
                run_metrics["final_sequence"] = current_seq
                print(f"\n✅ Final reprediction complete for run {run_id}")
                print(f"  Original Target:")
                print(f"    Boltz - iPTM: {repredict_metrics.get('final_boltz_iptm', 0.0):.3f}, "
                      f"pLDDT: {repredict_metrics.get('final_boltz_plddt', 0.0):.3f}")
                print(f"    Chai  - iPTM: {repredict_metrics.get('final_chai_iptm', 0.0):.3f}, "
                      f"pLDDT: {repredict_metrics.get('final_chai_plddt', 0.0):.3f}")
            else:
                run_metrics["final_sequence"] = current_seq
            
            all_run_metrics.append(run_metrics)
            
        # 4. Save Final Summary
            self._save_summary_metrics(all_run_metrics)
            print("\nBoltz+Chai design pipeline finished.")


    def _save_summary_metrics(self, all_run_metrics):
        """Saves all run metrics to a single CSV file (simplified version)."""
        summary_csv = os.path.join(self.save_dir, "summary_all_runs.csv")
        df = pd.DataFrame(all_run_metrics)
        df.to_csv(summary_csv, index=False)
        print(f"\n✅ All run/cycle metrics saved to {summary_csv}")


# --- Argument Parsing for the new pipeline (Adapted from existing design.py files) ---

def parse_args():
    parser = argparse.ArgumentParser(description="Boltz+Chai Protein Hunter Pipeline")
    
    # --- Shared Design/Pipeline Arguments ---
    parser.add_argument("--folder_name", type=str, default="results_boltz_chai", help="Name for the output directory.")
    parser.add_argument("--name", type=str, default="PDL1_binder_design_percent_X_50_chai_first_cycle_12", help="Name for the output directory.")
    parser.add_argument("--num_designs", type=int, default=10, help="Number of separate designs (trials) to run.")
    parser.add_argument("--num_cycles", type=int, default=14, help="Number of alternating design cycles to perform.")
    parser.add_argument("--gpu_id", type=str, default="2", help="GPU ID to use (e.g., 0).")
    parser.add_argument("--save_dir", type=str, default="", help="Root directory for saving results. Defaults to ./results_boltz_chai/{name}")
    parser.add_argument("--plot", action="store_true", help="Plot run metrics (requires matplotlib).")
    
    # --- Sequence / Target Arguments ---
    parser.add_argument("--seq", type=str, default="", help="Initial binder sequence (e.g., for refinement). Use '' for random start.")
    parser.add_argument("--protein_seqs", type=str, default="FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK", help="Target protein sequences (semicolon-separated for multimers).")
    parser.add_argument("--modified_target_seq", type=str, default="", help="Modified target sequence for final reprediction (optional).")
    parser.add_argument("--min_protein_length", type=int, default=90, help="Minimum length for the designed sequence.")
    parser.add_argument("--max_protein_length", type=int, default=150, help="Maximum length for the designed sequence.")
    parser.add_argument("--cyclic", action="store_true", help="Design a cyclic peptide binder.")
    
    # --- Target Modalities ---
    parser.add_argument("--target_pdb_chain", type=str, default="", help="Target protein sequence.")
    parser.add_argument("--ligand_smiles", type=str, default="", help="SMILES string for a small molecule ligand target.")
    parser.add_argument("--ligand_ccd", type=str, default="", help="3-letter CCD code for a small molecule ligand target (e.g., SAM).")
    parser.add_argument("--nucleic_seq", type=str, default="", help="Nucleic acid sequence.")
    parser.add_argument("--nucleic_type", type=str, default="rna", choices=["rna", "dna"], help="Type of nucleic acid.")

    # --- Boltz-specific Arguments (for initialization) ---
    parser.add_argument("--boltz_model_path", type=str, default="~/.boltz/boltz2_conf.ckpt", help="Path to Boltz model checkpoint.")
    parser.add_argument("--boltz_model_version", type=str, default="boltz2", help="Boltz model version ('boltz1' or 'boltz2').")
    parser.add_argument("--recycling_steps", type=int, default=3, help="Number of recycling steps in Boltz prediction.")
    parser.add_argument("--diffuse_steps", type=int, default=200, help="Number of diffusion steps in Boltz sampling.")
    parser.add_argument("--ccd_path", type=str, default="~/.boltz/mols", help="Path to CCD index file.")
    parser.add_argument("--contact_residues", type=str, default="", help="Residues that the binder must contact (e.g., 1,2,5|10,11).")
    parser.add_argument("--grad_enabled", action="store_true", help="Enable gradient tracking (only for refinement/optimization).")
    
    # --- Chai-specific Arguments (for hysteresis/folding) ---
    parser.add_argument("--hysteresis_mode", type=str, default="esm", choices=["templates", "esm", "partial_diffusion"], help="Chai's structural guidance mode.")
    parser.add_argument("--randomize_template_sequence", action="store_true", help="Randomize template sequence identity (Chai).")
    parser.add_argument("--n_recycles", type=int, default=3, help="Number of trunk recycles in Chai folding.")
    parser.add_argument("--n_diff_steps", type=int, default=200, help="Number of diffusion timesteps in Chai sampling.")

    # --- MPNN Design Arguments ---
    parser.add_argument("--temperature", type=float, default=0.1, help="MPNN sampling temperature.")
    parser.add_argument("--alanine_bias", action="store_true", help="Apply alanine bias during MPNN design.")
    parser.add_argument("--alanine_bias_start", type=float, default=-1.0, help="Alanine bias value at cycle 1.")
    parser.add_argument("--alanine_bias_end", type=float, default=-0.1, help="Alanine bias value at final cycle.")
    parser.add_argument("--omit_aa", type=str, default="X", help="Amino acids to exclude from MPNN design.")
    
    # --- Quality Thresholds ---
    parser.add_argument("--high_ipsae_threshold", type=float, default=0.7, help="ipSAE threshold for triggering final reprediction.")
    parser.add_argument("--high_plddt_threshold", type=float, default=0.8, help="pLDDT threshold for triggering final reprediction.")
    
    # --- Placeholder Arguments (required for compatibility with InputDataBuilder) ---
    parser.add_argument("--msa_mode", type=str, default="mmseqs", choices=["single", "mmseqs"], help="MSA generation mode.")
    parser.add_argument("--mode", type=str, default="conditional", choices=["unconditional", "conditional"], help="Design mode.")
    parser.add_argument("--template_path", type=str, default="", help="Path/PDB ID for a sequence/structure template.")
    parser.add_argument("--template_cif_chain_id", type=str, default="", help="Chain ID in the template CIF to use.")
    parser.add_argument("--exclude_P", action="store_true", help="Exclude Proline from random sequence start.")
    parser.add_argument("--beta_bias", action="store_true", help="Use beta bias for random sequence start.")
    parser.add_argument("--percent_X", type=int, default=50, help="Percentage of positions to initialize as 'X'.")
    parser.add_argument("--logmd", action="store_true", help="Log molecular dynamics frames (Boltz).")
    parser.add_argument("--negative_helix_constant", type=float, default=0.0, help="Negative helix bias for Boltz.")
    parser.add_argument("--randomly_kill_helix_feature", action="store_true", help="Randomly disable helix feature (Boltz).")
    parser.add_argument("--no_contact_filter", action="store_true", help="Disable the contact filter in cycle 0.")
    parser.add_argument("--max_contact_filter_retries", type=int, default=5, help="Max retries for contact filter.")
    parser.add_argument("--contact_cutoff", type=float, default=10.0, help="Contact cutoff distance (Angstroms).")
    parser.add_argument("--use_alphafold3_validation", action="store_true", help="Run AlphaFold3 validation.")
    parser.add_argument("--alphafold_dir", type=str, default="./alphafold3", help="AlphaFold3 installation directory.")
    parser.add_argument("--af3_docker_name", type=str, default="af3", help="AlphaFold3 docker name.")
    parser.add_argument("--af3_database_settings", type=str, default="", help="AlphaFold3 database settings.")
    parser.add_argument("--hmmer_path", type=str, default="~/.conda/envs/alphafold3_venv", help="HMMER path.")
    parser.add_argument("--use_msa_for_af3", action="store_true", help="Use MSA for AlphaFold3.")
    parser.add_argument("--work_dir", type=str, default="", help="Working directory for AlphaFold3.")
    parser.add_argument("--boltz_first", action="store_true", help="Run Boltz first cycle.")
    parser.add_argument("--chai_only", action="store_true", help="Run Chai only.", default=False)
    parser.add_argument("--boltz_only", action="store_true", help="Run Boltz only.", default=False)
    parser.add_argument("--repredict", action="store_true", help="Repredict the structure using the new sequence.", default=False)
    
    return parser.parse_args()


if __name__ == "__main__":
    # Note: This is a runnable script provided that the original Protein Hunter
    # environment with its custom imports (boltz_ph, chai_ph, LigandMPNN) is set up.
    
    args = parse_args()
    # try:
    targets = ['2VSM']
    modified_sequences = ['QNYTRSTDNQAVIKDALQGIQQQIKGLADKIGTEIGPKVSLIDTSSTITIPANIGLLGSKISQSTASINENVNEKCKFTLPPLKIHECNISCPNPLPFREYRPQTEGVSNLVGLPNNICLQKTSNQILKPKLISYTLPVVGQSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCT']
    sequences = ['QSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCT']
    for target, sequence, modified_sequence in zip(targets, sequences, modified_sequences):
        args.name = f"{target}_binder_design_percent_X_50_boltz_only_cycle_beta_bias"
        args.protein_seqs = sequence
        args.percent_X = 50
        args.num_designs = 50
        args.num_cycles = 8
        args.gpu_id = "0"
        args.modified_target_seq = modified_sequence
        args.boltz_only = True
        args.repredict = True
        args.beta_bias = True 
        args.exclude_P = True
        pipeline = ProteinHunter_Boltz_Chai(args)
        pipeline.run_pipeline()