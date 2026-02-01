import gc
import os
import random
import sys
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Optional
import copy

import gemmi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import py3Dmol
import torch
from prody import parsePDB
import json


from boltz_ph.constants import CHAIN_TO_NUMBER
from utils.metrics import get_CA_and_sequence


from boltz.data.feature.featurizer import BoltzFeaturizer
from boltz.data.feature.featurizerv2 import Boltz2Featurizer
from boltz.data.mol import load_molecules, load_canonicals
from boltz.data.msa.mmseqs2 import run_mmseqs2
from boltz.data.parse.a3m import parse_a3m
from boltz.data.parse.schema import parse_boltz_schema
from boltz.data.tokenize.boltz import BoltzTokenizer
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import (
    MSA,
    Coords,
    Ensemble,
    Input,
    Structure,
    StructureV2,
)
from boltz.data.write.pdb import to_pdb
from boltz.main import (
    Boltz2DiffusionParams,
    BoltzSteeringParams,
    MSAModuleArgs,
    PairformerArgs,
    PairformerArgsV2,
)
from boltz.model.models.boltz1 import Boltz1
from boltz.model.models.boltz2 import Boltz2

import re
from anarci import anarci

warnings.filterwarnings("ignore", message=".*requires_grad=True.*")
warnings.filterwarnings(
    "ignore",
    message="torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly.*",
    category=UserWarning,
)

alphabet = list[str]("XXARNDCQEGHILKMFPSTWYV-")

IMGT_CDRS = {
    "CDR1": (27, 38),
    "CDR2": (56, 65),
    "CDR3": (105, 117),
}

def extract_cdrs_from_sequence(sequence, cdr_def=IMGT_CDRS):
    results = anarci([("seq1", sequence)], scheme="imgt")

    
    numbering = results[0][0][0][0]  

    full_sequence = []
    imgt_to_actual = {}
    actual_pos = 0

    for (pos, ins), aa in numbering:
        if aa == "-":
            continue

        full_sequence.append(aa)

        imgt_to_actual[(pos, ins)] = actual_pos
        actual_pos += 1

    full_sequence = "".join(full_sequence)

    cdr_sequences = {}
    cdr_positions = {}

    for cdr, (start, end) in cdr_def.items():
        seq = []
        positions = []

        for (pos, ins), aa in numbering:
            if aa == "-":
                continue
            if start <= pos <= end:
                seq.append(aa)
                positions.append(imgt_to_actual[(pos, ins)])

        cdr_sequences[cdr] = "".join(seq)
        cdr_positions[cdr] = (min(positions), max(positions)) if positions else None

    # Mask CDRs
    cdr_positions_list = []
    for k, v in cdr_positions.items():
        print(f"{k}: {v}")
        if v:
            cdr_positions_list.extend(range(v[0], v[1] + 1))
    

    masked = list(full_sequence)
    for pos in cdr_positions.values():
        if pos:
            for i in range(pos[0], pos[1] + 1):
                masked[i] = "X"

    masked_sequence = "".join(masked)

    return full_sequence, masked_sequence, cdr_sequences,  cdr_positions_list   



def get_cif(cif_code=""):
    """
    Returns the local filename (relative path) to the CIF for the provided code or file.
    Checks local directory and fetches from RCSB or AlphaFold if needed.
    """
    if cif_code is None or cif_code == "":
        print("Error: No cif code specified and uploads not supported in CLI mode.")
        sys.exit(1)
    elif os.path.isfile(cif_code):
        return os.path.abspath(cif_code)
    elif len(cif_code) == 4:
        # PDB ID
        local_cif = f"{cif_code}.cif"
        if not os.path.isfile(local_cif):
            os.system(f"wget -qnc https://files.rcsb.org/download/{cif_code}.cif")
        return os.path.abspath(local_cif)
    else:
        # AlphaFold ID
        local_cif = f"AF-{cif_code}-F1-model_v3.cif"
        if not os.path.isfile(local_cif):
            os.system(
                f"wget -qnc https://alphafold.ebi.ac.uk/files/AF-{cif_code}-F1-model_v3.cif"
            )
        return os.path.abspath(local_cif)


def get_CA(x):
    """
    DEPRECATED: Use get_CA_and_sequence from metrics instead.
    Returns CA coordinates from a PDB file.
    """
    xyz = []
    with open(x) as file:
        for line in file:
            line = line.rstrip()
            if line[:4] == "ATOM":
                atom = line[12 : 12 + 4].strip()
                if atom == "CA":
                    x_coord = float(line[30 : 30 + 8])
                    y_coord = float(line[38 : 38 + 8])
                    z_coord = float(line[46 : 46 + 8])
                    xyz.append([x_coord, y_coord, z_coord])
    return np.array(xyz)


def binder_binds_contacts(
    pdb_path, binder_chain, target_chain, contact_residues, cutoff=10.0
):
    """
    Returns True if at least 2 contact residues on target_chain
    are contacted by any CA atom of binder_chain within cutoff angstroms.
    """
    if isinstance(contact_residues, str):
        if contact_residues.strip() == "":
            return True
        contact_residues = [int(x) for x in contact_residues.split(",") if x.strip()]

    structure = parsePDB(pdb_path)
    if structure is None:
        return False

    def get_chain_ca_atoms_and_resnums(chain_id):
        ca_atoms = []
        ca_resnums = []
        for atom in structure.iterAtoms():
            # Check chain ID and atom name
            if atom.getChid() == chain_id and atom.getName() == "CA":
                ca_atoms.append(atom)
                ca_resnums.append(atom.getResnum())
        return ca_atoms, ca_resnums

    binder_ca_atoms, _ = get_chain_ca_atoms_and_resnums(binder_chain)
    target_ca_atoms, target_resnums = get_chain_ca_atoms_and_resnums(target_chain)

    if len(binder_ca_atoms) == 0 or len(target_ca_atoms) == 0:
        return False

    binder_coords = np.array([atom.getCoords() for atom in binder_ca_atoms])
    target_coords = np.array([atom.getCoords() for atom in target_ca_atoms])


    contact_indices = [
        i for i, resnum in enumerate(target_resnums) if resnum in contact_residues
    ]
    if not contact_indices:
        return False

    filtered_target_coords = target_coords[contact_indices]
    
    # For each contact residue, check if any binder CA is within cutoff.
    contacted = 0
    for c_coord in filtered_target_coords:
        distances = np.sqrt(np.sum((binder_coords - c_coord) ** 2, axis=-1))
        if np.any(distances < cutoff):
            contacted += 1

    # Require at least 2 contacted residues to pass the filter
    return contacted >= 2


def sample_seq(length: int, seq_type: str = "protein", exclude_P: bool = True, frac_X: float = 0.0) -> str:
    """Samples a random sequence of the given length, optionally excluding Proline (P) and including 'X' residues."""
    if seq_type == "protein":
        aas = "ACDEFGHIKLMNQRSTVWY" + ("" if exclude_P else "P")
        num_x = round(length * frac_X)
        pool = aas if aas else "X"
        seq_list = ["X"] * num_x + random.choices(pool, k=length - num_x)
        random.shuffle(seq_list)
        return "".join(seq_list)
    elif seq_type == "dna":
        # return "".join(random.choices("ACGT", k=length))
        nas = "ACGT"
        num_n = round(length * frac_X)
        seq_list = ["N"] * num_n + random.choices(nas, k=length - num_n)
        random.shuffle(seq_list)
        return "".join(seq_list)
    elif seq_type == "rna":
        nas = "AUCG"
        num_n = round(length * frac_X)
        seq_list = ["N"] * num_n + random.choices(nas, k=length - num_n)
        random.shuffle(seq_list)
        return "".join(seq_list)


def extract_sequence_from_structure(pdb_path, chain_id):
    """
    Extract 1-letter sequence from PDB file for a given chain.
    (DEPRECATED: Use get_CA_and_sequence and take the sequence part instead)
    """
    try:
        _, sequence = get_CA_and_sequence(pdb_path, chain_id)
        return sequence
    except Exception as e:
        raise ValueError(f"Could not extract sequence from chain {chain_id} in {pdb_path}: {e}") from e


def shallow_copy_tensor_dict(d):
    """Performs a shallow copy of a nested dictionary, cloning only torch.Tensors."""
    if isinstance(d, dict):
        return {k: shallow_copy_tensor_dict(v) for k, v in d.items()}
    if isinstance(d, list):
        return [shallow_copy_tensor_dict(x) for x in d]
    if isinstance(d, torch.Tensor):
        return d.detach().cpu().clone()
    return d


def smart_split(s):
    if "," in s:
        return [x.strip() for x in s.split(",")]
    if ":" in s:
        return [x.strip() for x in s.split(":")]
    return [x.strip() for x in s.split()] if s else []


def parse_shifted_motifs_arg(motif_arg_str):
    """
    Parses a string of motifs into a list of dictionaries:
    e.g., "31-45,63-106" -> [{'start_pos': 31, 'end_pos': 45}, {'start_pos': 63, 'end_pos': 106}]
    """
    if not motif_arg_str:
        return []
    
    # Try parsing as JSON list of objects (for complex settings)
    try:
        motifs = json.loads(motif_arg_str)
        # Assuming the JSON format already uses 0-based indexing for internal use
        return motifs
    except json.JSONDecodeError:
        pass # Not a JSON string, continue to simple comma-separated

    # Parse as comma-separated position ranges (simpler CLI)
    motifs = []
    ranges = motif_arg_str.split(',')
    for r in ranges:
        if '-' in r:
            start_str, end_str = r.split('-')
            try:
                # User input is typically 1-based, convert to 0-based for Python slicing
                start = int(start_str.strip()) - 1
                end = int(end_str.strip()) - 1
                
                # Input validation: start must be <= end
                if start > end:
                    raise ValueError(f"Motif start position {start+1} must be less than or equal to end position {end+1}.")

                motifs.append({"start_pos": start, "end_pos": end})
            except ValueError as e:
                raise ValueError(f"Invalid motif range format: {r}. Must be 'START-END'. Error: {e}")

    return motifs


def randomize_motif_positions(shifted_motifs, length, gap_between_motifs=8):
    """
    Randomize motif positions by distributing gaps.
    
    Internal gaps (between motifs) must be >= gap_between_motifs.
    Terminal gaps (left-most, right-most) are unconstrained.
    Motif order is preserved.
    """

    motif_lengths = [
        motif["end_pos"] - motif["start_pos"] + 1
        for motif in shifted_motifs
    ]

    num_motifs = len(motif_lengths)
    total_motif_length = sum(motif_lengths)

    assert length > total_motif_length, (
        f"Sequence length ({length}) must be larger than total motif length ({total_motif_length})"
    )

    min_required_gap = (num_motifs - 1) * gap_between_motifs
    total_gap = length - total_motif_length

    assert total_gap >= min_required_gap, (
        f"Sequence too short. Need at least {min_required_gap} gap residues, "
        f"but only {total_gap} available."
    )

    
    num_gaps = num_motifs + 1


    gaps = [0] * num_gaps
    for i in range(1, num_motifs):
        gaps[i] = gap_between_motifs

    used_gap = sum(gaps)
    remaining_gap = total_gap - used_gap


    if remaining_gap > 0:
        cuts = sorted(random.sample(
            range(remaining_gap + num_gaps - 1),
            num_gaps - 1
        ))

        extras = []
        prev = -1
        for c in cuts:
            extras.append(c - prev - 1)
            prev = c
        extras.append(remaining_gap + num_gaps - 1 - prev - 1)

        gaps = [g + e for g, e in zip(gaps, extras)]


    randomized_motifs = []
    pos = gaps[0]

    for motif, motif_len, gap_after in zip(
        shifted_motifs, motif_lengths, gaps[1:]
    ):
        start = pos
        end = start + motif_len - 1

        new_motif = motif.copy()
        new_motif["shifted_start"] = start
        new_motif["shifted_end"] = end
        randomized_motifs.append(new_motif)

        pos = end + 1 + gap_after

    return randomized_motifs

def motif_scaffolding_template(batch, batches, shifted_motifs):
    template_keys = [
        "template_restype",
        "template_frame_rot",
        "template_frame_t",
        "template_cb",
        "template_ca",
        "template_mask_cb",
        "template_mask_frame",
        "template_mask",
    ]

    # Initialize template_zeros with zeros for all template keys
    template_zeros = {key: torch.zeros_like(batch[key]) for key in template_keys if key in batch}
    
    # Copy motif regions from each batch
    for batch_, motif in zip(batches, shifted_motifs):
        start = motif["shifted_start"]
        end = motif["shifted_end"]
        
        for key in template_zeros:
            if key in batch_:
                template_zeros[key][..., start:end, :] = batch_[key][..., start:end, :]
    
    batch.update(template_zeros)
    return batch



def get_boltz_model(
    checkpoint: Optional[str] = None,
    predict_args=None,
    device: Optional[str] = None,
    model_version: str = "boltz2",
    grad_enabled=True,
    no_potentials=True,
) -> Boltz2:
    """Loads and configures the Boltz model based on arguments."""
    torch.set_grad_enabled(grad_enabled)
    torch.set_float32_matmul_precision("highest")
    
    # Setup diffusion parameters
    diffusion_params = Boltz2DiffusionParams()
    diffusion_params.step_scale = 1.638

    # Setup steering parameters
    steering_args = BoltzSteeringParams()
    if no_potentials:
        print("no potentials")
        steering_args.fk_steering = False
        steering_args.guidance_update = False
    else:
        print("use potentials")

    # Setup pairformer arguments
    pairformer_args = (
        PairformerArgsV2() if model_version == "boltz2" else PairformerArgs()
    )
    pairformer_args.v2 = model_version == "boltz2"
    pairformer_args.activation_checkpointing = True

    # Setup MSA module arguments
    msa_args = MSAModuleArgs(
        subsample_msa=True, num_subsampled_msa=1024, use_paired_feature=True
    )
    msa_args.activation_checkpointing = True

    # Load model from checkpoint
    model_class = Boltz2 if model_version == "boltz2" else Boltz1
    
    if model_version == "boltz2":
        model_module = model_class.load_from_checkpoint(
            checkpoint,
            strict=False,
            predict_args=predict_args,
            map_location=device,
            diffusion_process_args=asdict(diffusion_params),
            ema=False,
            structure_prediction_training=True,
            no_msa=False,
            no_atom_encoder=False,
            use_templates=True,
            use_templates_v2=True,
            use_trifast=False,
            max_parallel_samples=1,
            steering_args=asdict(steering_args),
            pairformer_args=asdict(pairformer_args),
            msa_args=asdict(msa_args),
        )
    elif model_version == "boltz1":
        model_module = Boltz1.load_from_checkpoint(
            checkpoint,
            strict=False,
            predict_args=predict_args,
            map_location=device,
            diffusion_process_args=asdict(diffusion_params),
            ema=False,
            structure_prediction_training=True,
            no_msa=False,
            no_atom_encoder=False,
        )
    else:
        raise ValueError(f"Unknown Boltz model version: {model_version}")

    return model_module

def get_batch(
    target,
    ccd_path,
    ccd_lib,
    max_seqs=0,
    pocket_conditioning=False,
    keep_record=False,
    boltz_model_version=None,
):
    max_seqs = 4096
    structure = target.structure

    coords = np.array([(atom["coords"],) for atom in structure.atoms], dtype=Coords)
    ensemble = np.array([(0, len(coords))], dtype=Ensemble)

    if boltz_model_version == "boltz2":
        structure = StructureV2(
            atoms=structure.atoms,
            bonds=structure.bonds,
            residues=structure.residues,
            chains=structure.chains,
            interfaces=structure.interfaces,
            mask=structure.mask,
            coords=coords,
            ensemble=ensemble,
        )

    elif boltz_model_version == "boltz1":
        structure = Structure(
            atoms=structure.atoms,
            bonds=structure.bonds,
            residues=structure.residues,
            chains=structure.chains,
            interfaces=structure.interfaces,
            mask=structure.mask,
            connections=structure.connections,
        )

    msas = {}
    for chain in target.record.chains:
        msa_id = chain.msa_id
        if msa_id != -1:
            msa = np.load(msa_id)
            msas[chain.chain_id] = MSA(**msa)

    input = Input(
        structure,
        msas,
        record=target.record,
        residue_constraints=target.residue_constraints,
        templates=target.templates,
        extra_mols=target.extra_mols,
    )

    if boltz_model_version == "boltz2":
        tokenizer = Boltz2Tokenizer()
        featurizer = Boltz2Featurizer()
    elif boltz_model_version == "boltz1":
        tokenizer = BoltzTokenizer()
        featurizer = BoltzFeaturizer()

    tokenized = tokenizer.tokenize(input)

    ## Deterministic random seed
    seed = 42
    random = np.random.default_rng(seed)

    # random = np.random.default_rng()
    if boltz_model_version == "boltz2":
        molecules = {}
        molecules.update(ccd_lib)
        molecules.update(input.extra_mols)
        mol_names = set(tokenized.tokens["res_name"].tolist())
        mol_names = mol_names - set(molecules.keys())
        molecules.update(load_molecules(ccd_path, mol_names))
    options = target.record.inference_options
    if pocket_conditioning:
        pocket_constraints, contact_constraints = (
            options.pocket_constraints,
            options.contact_constraints,
        )
        if boltz_model_version == "boltz2":
            batch = featurizer.process(
                tokenized,
                random=random,
                molecules=molecules,
                training=False,
                max_atoms=None,
                max_tokens=None,
                max_seqs=max_seqs,
                pad_to_max_seqs=False,
                compute_symmetries=False,
                single_sequence_prop=0.0,
                compute_frames=True,
                inference_pocket_constraints=pocket_constraints,
                inference_contact_constraints=contact_constraints,
                compute_constraint_features=True,
                compute_affinity=False,
            )
        elif boltz_model_version == "boltz1":
            binders, pocket = options.binders, options.pocket
            batch = featurizer.process(
                tokenized,
                training=False,
                max_atoms=None,
                max_tokens=None,
                max_seqs=max_seqs,
                pad_to_max_seqs=False,
                symmetries={},
                compute_symmetries=False,
                inference_binder=binders,
                inference_pocket=pocket,
            )

    else:
        pocket_constraints = None

        if boltz_model_version == "boltz2":
            batch = featurizer.process(
                tokenized,
                random=random,
                molecules=molecules,
                training=False,
                max_atoms=None,
                max_tokens=None,
                max_seqs=max_seqs,
                pad_to_max_seqs=False,
                compute_symmetries=False,
                single_sequence_prop=0.0,
                compute_frames=True,
                inference_pocket_constraints=pocket_constraints,
                compute_constraint_features=True,
                compute_affinity=False,
            )
        else:
            batch = featurizer.process(
                tokenized,
                training=False,
                max_atoms=None,
                max_tokens=None,
                max_seqs=max_seqs,
                pad_to_max_seqs=False,
                symmetries={},
                compute_symmetries=False,
                inference_binder=None,
                inference_pocket=None,
            )

    if keep_record:
        batch["record"] = target.record

    return batch, structure

def process_msa(chain_id: str, sequence: str, msa_dir: Path) -> Path:
    """Process MSA for a single chain using MMseqs2 and return path to .npz file."""
    msa_chain_dir = msa_dir / f"{chain_id}"
    env_dir = msa_chain_dir.with_name(f"{msa_chain_dir.name}_env")
    env_dir.mkdir(exist_ok=True)

    # Run MSA
    unpaired_msa = run_mmseqs2(
        [sequence],
        str(msa_chain_dir),
        use_env=True,
        use_pairing=False,
        host_url="https://api.colabfold.com",
        pairing_strategy="greedy",
    )

    # Save MSA results (.a3m)
    msa_a3m_path = env_dir / "msa.a3m"
    msa_a3m_path.write_text(unpaired_msa[0])

    # Process MSA (.a3m) into Boltz .npz format
    msa_npz_path = env_dir / "msa.npz"
    if not msa_npz_path.exists():
        msa = parse_a3m(
            msa_a3m_path,
            taxonomy=None,
            max_seqs=4096,
        )
        msa.dump(msa_npz_path)

    return msa_npz_path


def aggressive_memory_cleanup():
    """Performs aggressive CUDA and Python memory cleanup."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
        torch.cuda.synchronize()

    for _ in range(3):
        gc.collect()

    # Reset torch dynamo cache if available
    if hasattr(torch, '_dynamo') and hasattr(torch._dynamo, 'reset'):
        torch._dynamo.reset()
    
    # Clear cublas workspaces if function exists
    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()


def clean_memory():
    """Wrapper for general garbage collection and aggressive cleanup."""
    gc.collect()
    torch.cuda.empty_cache()
    aggressive_memory_cleanup()


def run_prediction(
    data,
    binder_chain,
    seq=None,
    logmd=False,
    name=None,
    ccd_lib=None,
    ccd_path=None,
    boltz_model=None,
    randomly_kill_helix_feature=False,
    negative_helix_constant=0.1,
    device="cpu",
    boltz_model_version="boltz2",
    pocket_conditioning=False,
    motif_scaffolding=False,
    current_shifted_motifs=None, # The randomized positions
    original_motif_sequences=None,
    binder_length=None,
):
    """Parses data, generates batch, and runs a single Boltz prediction step."""
    # 1. Update sequence if provided
    if seq is not None:
        # Assumes data["sequences"] is sorted by chain ID where binder_chain is in the position corresponding to its CHAIN_TO_NUMBER value
        try:
            binder_idx = CHAIN_TO_NUMBER.get(binder_chain, None)
            if binder_idx is not None and len(data["sequences"]) > binder_idx:
                 data["sequences"][binder_idx]["protein"]["sequence"] = seq
            else:
                # Fallback search if sorting is unexpected
                for entry in data["sequences"]:
                    if "protein" in entry and binder_chain in entry["protein"].get("id", []):
                        entry["protein"]["sequence"] = seq
                        break
                else:
                    raise KeyError(f"Binder chain {binder_chain} not found in sequences for update.")

        except Exception as e:
            print(f"Error updating sequence in data dict: {e}")
            
    # 2. Parse data schema
    target = parse_boltz_schema(
        name,
        data,
        ccd_lib,
        ccd_path,
        boltz_2=boltz_model_version == "boltz2",
    )
    
    # 3. Generate batch and structure
    batch, structure = get_batch(
        target,
        ccd_path,
        ccd_lib,
        boltz_model_version=boltz_model_version,
        pocket_conditioning=pocket_conditioning,
    )
    
    # 4. Move batch to device
    batch = {k: v.unsqueeze(0).to(device) for k, v in batch.items()}
    

    if motif_scaffolding and current_shifted_motifs and len(current_shifted_motifs) > 1:
        print("motif_scaffolding: ", motif_scaffolding)
        batches = []
        # Prepare a temporary copy of data for safe modification during featurization
        temp_data_cp = copy.deepcopy(data) 
        
        for j, motif in enumerate(current_shifted_motifs):
            data_j = copy.deepcopy(temp_data_cp)

            # Create sequence with just this motif for each chain
            for chain in binder_chain.split(","):
                sequence = ["X"] * binder_length
                motif_key = f"motif_{motif['start_pos']}_{motif['end_pos']}"
                motif_seq = original_motif_sequences[chain][motif_key]
                
                # Update data_j sequence
                for seq_entry in data_j["sequences"]:
                    if ("protein" in seq_entry and chain in seq_entry["protein"]["id"]):
                        # The update_data_j_sequence logic needs to be internal or imported
                        sequence[motif["shifted_start"] : motif["shifted_end"] + 1] = list(motif_seq)
                        seq_entry["protein"]["sequence"] = "".join(sequence)
                        break

            # Featurize the motif-only data_j
            target_j = parse_boltz_schema(name, data_j, ccd_lib, ccd_path, boltz_2=True)
            batch_j, _ = get_batch(
                target_j, ccd_path, ccd_lib, boltz_model_version=boltz_model_version, pocket_conditioning=pocket_conditioning,
            )
            batch_j = {key: value.unsqueeze(0).to(device) for key, value in batch_j.items()}
            batches.append(batch_j)

        # Apply the motif template merge to the main batch
        batch = motif_scaffolding_template(batch, batches, current_shifted_motifs)

    # 5. Run prediction
    output = boltz_model.predict_step(
        batch,
        batch_idx=0,
        dataloader_idx=0,
        randomly_kill_helix_feature=randomly_kill_helix_feature,
        negative_helix_constant=negative_helix_constant,
        binder_chain=binder_chain,
        logmd=logmd,
        structure=structure,
    )
    return output, structure


def save_pdb(structure, coords, plddts, filename):
    """Saves the predicted structure coordinates to a PDB file."""
    structure.atoms["coords"] = (
        coords[0].detach().cpu().numpy()[: structure.atoms["coords"].shape[0]]
    )
    
    with open(filename, "w") as f:
        f.write(to_pdb(structure, plddts, boltz2=True))


def design_sequence(
    designer,
    model_type,
    pdb_file,
    chains_to_design="A",
    omit_AA="C",
    bias_AA="",
    temperature=0.02,
    fixed_residues="",
    num_samples=1,
):
    """Runs the LigandMPNN (or SolubleMPNN) sequence design wrapper."""
    seq, logits = designer.run(
        model_type=model_type,
        pdb_path=pdb_file,
        seed=111, # Fixed seed for reproducibility per design tool
        chains_to_design=chains_to_design,
        bias_AA=bias_AA,
        omit_AA=omit_AA,
        num_samples=num_samples,
        extra_args={
            "--temperature": temperature,
            "--batch_size": num_samples,
            "--fixed_residues": fixed_residues,
        },
    )

    return seq, logits


def plot_from_pdb(
    pdb_file: str,
    width: int = 400,
    height: int = 400,
    style: str = "cartoon",
    color_by: str = "plddt",
):
    """
    Visualize a structure directly from a PDB file using py3Dmol.
    """
    pdb_text = Path(pdb_file).read_text()

    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, "pdb")

    color_by = (color_by or "none").lower()

    if color_by == "plddt":
        view.setStyle(
            {"and": [{"not": {"resn": ["UNL", "LIG"]}}, {"not": {"hetflag": True}}]},
            {
                style: {
                    "colorscheme": {
                        "prop": "b",
                        "gradient": "roygb",
                        "min": 50,
                        "max": 90,
                    }
                }
            },
        )
    # Color by chain
    elif color_by == "chain":
        view.setStyle(
            {"and": [{"not": {"resn": ["UNL", "LIG"]}}, {"not": {"hetflag": True}}]},
            {style: {"colorscheme": "chain"}},
        )
    # Default coloring
    else:
        view.setStyle(
            {"and": [{"not": {"resn": ["UNL", "LIG"]}}, {"not": {"hetflag": True}}]},
            {style: {}},
        )

    # Show ligands/heteroatoms as sticks
    view.setStyle(
        {"or": [{"resn": ["UNL", "LIG"]}, {"hetflag": True}]},
        {"stick": {"radius": 0.2}},
    )

    view.zoomTo()
    return view.show()


def plot_run_metrics(
    run_save_dir: str, name: str, run_id: int, num_cycles: int, run_metrics: dict
):
    """Plots per-run metrics (iPTM, pLDDT, Alanine Count) over design cycles."""
    fig, axs = plt.subplots(1, 4, figsize=(16, 4)) # Increased figure width
    colors = ["#9B59B6", "#E94560", "#FF7F11", "#2ECC71"]
    
    # Helper to retrieve data and format
    def get_metric_data(key_suffix, label, ymin, ymax, fmt):
        values = [run_metrics.get(f"cycle_{i}_{key_suffix}", float("nan")) for i in range(num_cycles + 1)]
        return (label, values, ymin, ymax, fmt)

    metrics_list = [
        get_metric_data("iptm", "iPTM", 0, 1, "{:.3f}"),
        get_metric_data("plddt", "pLDDT", 0, 1, "{:.1f}"), # Corrected pLDDT max to 100
        get_metric_data("iplddt", "iPLDDT", 0, 1, "{:.1f}"), # Corrected iPLDDT max to 100
        get_metric_data(
            "alanine", 
            "Alanine Count", 
            0, 
            max([run_metrics.get(f"cycle_{i}_alanine", 0) for i in range(num_cycles + 1)]) + 2, 
            "{}",
        ),
    ]
    
    design_cycles = list(range(num_cycles + 1))
    
    for ax, (label, values, ymin, ymax, fmt), color in zip(axs, metrics_list, colors):
        valid_indices = [i for i, y in enumerate(values) if not pd.isnull(y)]
        valid_cycles = [design_cycles[i] for i in valid_indices]
        valid_values = [values[i] for i in valid_indices]

        ax.plot(
            valid_cycles,
            valid_values,
            "o-",
            color=color,
            linewidth=2,
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=2,
        )
        ax.set(
            xlabel="Design Iteration",
            ylabel=label,
            title=f"{label} (Run {run_id})",
            xticks=design_cycles,
            ylim=(ymin, ymax),
        )
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        
        # Annotate points
        for x, y in zip(design_cycles, values):
            if not pd.isnull(y):
                 ax.annotate(
                    fmt.format(y),
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=9,
                )
                
    plt.tight_layout()
    plot_filename = f"{name}_run_{run_id}_design_cycle_results.png"
    plt.savefig(f"{run_save_dir}/{plot_filename}", dpi=300)
    plt.show(block=False)