"""
Unified output format for ProteinHunter success designs.
This module defines consistent column names, folder names, and utility functions
for saving high-quality designs across AF3, Boltz, and Chai pipelines.
"""

import os
import pandas as pd
from pathlib import Path

# ============================================================================
# UNIFIED FOLDER NAMES
# ============================================================================
HIGH_QUALITY_STRUCTURE_DIR = "high_quality_structures"  # PDB/CIF files
HIGH_QUALITY_YAML_DIR = "high_quality_yaml"  # YAML input files
HIGH_QUALITY_RELAXED_DIR = "high_quality_structures_relaxed"  # Relaxed structures

# ============================================================================
# UNIFIED CSV FILENAME
# ============================================================================
HIGH_QUALITY_CSV_NAME = "high_quality_designs.csv"

# Every pipeline also writes a per-campaign summary of ALL runs, not just the ones
# clearing the quality gate. It was a bare literal in 9 files; it belongs here with
# the rest of the contract.
SUMMARY_ALL_RUNS_CSV = "summary_all_runs.csv"

# ============================================================================
# UNIFIED COLUMN NAMES (in order of priority)
# ============================================================================

# Primary identifiers
PRIMARY_COLUMNS = [
    "id",                   # Unique identifier: {jobname}_run{run_id}_cycle{cycle}_mpnn{idx}
    "run_id",               # Run/iteration number
    "cycle",                # Cycle number (1-indexed)
    "seed",                 # Random seed used
    "mpnn_sample_idx",      # MPNN sample index within cycle
]

# Sequence information
SEQUENCE_COLUMNS = [
    "binder_seq",           # Binder sequence
    "binder_length",        # Length of binder sequence
]

# Target information (for automatic validation)
TARGET_COLUMNS = [
    "target_seq",           # Target protein sequence
    "target_type",          # Target type: "protein", "ligand", "dna", "rna"
    "ligand_smiles",        # Ligand SMILES (if applicable)
    "ligand_ccd",           # Ligand CCD code (if applicable)
    "nucleic_seq",          # Nucleic acid sequence (if applicable)
    "nucleic_type",         # Nucleic acid type: "dna" or "rna"
]

# Structure paths
PATH_COLUMNS = [
    "structure_path",       # Path to structure file (PDB/CIF)
    "yaml_path",            # Path to YAML input file
    "relaxed_structure_path",  # Path to relaxed structure (optional)
]

# Core quality metrics (unified across all pipelines)
CORE_METRIC_COLUMNS = [
    "iptm",                 # Interface predicted TM score
    "ipsae",                # Interface predicted structural accuracy error (min)
    "ipsae_min",            # Interface predicted structural accuracy error (min)
    "ipsae_max",            # Interface predicted structural accuracy error (max)
    "ipsae_mean",           # Interface predicted structural accuracy error (mean)
    "binder_plddt",         # Binder chain pLDDT
    "complex_plddt",        # Overall complex pLDDT
    "apo_plddt",            # Apo state pLDDT (if computed)
    # Backend-specific (left blank when the backend does not report it): AF3, Chai,
    # ESMFold2 and Protenix emit a pTM; the Boltz design pipeline does not pass one.
    "ptm",                  # Predicted TM score
]

# MPNN design parameters
MPNN_COLUMNS = [
    "mpnn_temperature",     # MPNN sampling temperature
    "mpnn_aa_bias",         # MPNN amino acid bias string (e.g., "A:-0.5")
    "mpnn_model_type",      # MPNN model type (soluble_mpnn, ligand_mpnn, etc.)
]

# Additional quality metrics
ADDITIONAL_METRIC_COLUMNS = [
    "alanine_count",        # Number of alanines in binder
    "alanine_percentage",   # Percentage of alanines in binder
    "selection_metric",     # Metric used for selection
    # Backend-specific (left blank when the backend does not report it): ranking_score and
    # ipae come from Chai and Protenix; the Boltz and ESMFold2 design pipelines do not pass
    # them. Kept in the schema so a cross-backend summary CSV keeps one stable column order.
    "ranking_score",        # Overall ranking score (Chai / Protenix)
    "ipae",                 # Interface PAE, distinct from ipsae (Chai / Protenix)
    "apo_rmsd",             # RMSD between holo and apo structures
]

# Rosetta interface metrics (optional, if computed)
ROSETTA_COLUMNS = [
    "interface_dG",         # Interface binding energy
    "interface_dSASA",      # Interface delta SASA
    "interface_sc",         # Interface shape complementarity
    "interface_packstat",   # Interface packing statistics
]

# All main columns in order
MAIN_COLUMNS = (
    PRIMARY_COLUMNS + 
    SEQUENCE_COLUMNS + 
    TARGET_COLUMNS +
    PATH_COLUMNS + 
    CORE_METRIC_COLUMNS + 
    MPNN_COLUMNS + 
    ADDITIONAL_METRIC_COLUMNS
)


def generate_design_id(jobname: str, run_id: int, cycle: int, mpnn_idx: int) -> str:
    """Generate a unique design identifier."""
    return f"{jobname}_run{run_id}_cycle{cycle}_mpnn{mpnn_idx}"


def generate_structure_filename(
    jobname: str,
    run_id: int,
    cycle: int,
    mpnn_idx: int,
    seed: int = None,
    iptm: float = None,
    ipsae: float = None,
    rmsd: float = None,
    extension: str = "pdb"
) -> str:
    """
    Generate a unified structure filename.

    Format: {jobname}_run{run_id}_cycle{cycle}_seed{seed}_mpnn{mpnn_idx}_iptm{iptm:.3f}[_ipsae{:.3f}][_rmsd{:.2f}].{ext}
    (dual-target pipelines pass rmsd=binder_rmsd; single-target pass ipsae.)
    """
    parts = [jobname, f"run{run_id}", f"cycle{cycle}"]

    if seed is not None:
        parts.append(f"seed{seed}")

    parts.append(f"mpnn{mpnn_idx}")

    if iptm is not None:
        parts.append(f"iptm{iptm:.3f}")

    if ipsae is not None:
        parts.append(f"ipsae{ipsae:.3f}")

    if rmsd is not None:
        parts.append(f"rmsd{rmsd:.2f}")

    return "_".join(parts) + f".{extension}"


def create_output_directories(base_dir: str) -> dict:
    """
    Create unified output directories for high-quality designs.
    
    Args:
        base_dir: Base output directory for the run
        
    Returns:
        Dictionary with paths to structure_dir, yaml_dir, relaxed_dir
    """
    dirs = {
        "structure_dir": os.path.join(base_dir, HIGH_QUALITY_STRUCTURE_DIR),
        "yaml_dir": os.path.join(base_dir, HIGH_QUALITY_YAML_DIR),
        "relaxed_dir": os.path.join(base_dir, HIGH_QUALITY_RELAXED_DIR),
    }

    for key, d in dirs.items():
        if key == "relaxed_dir":
            continue  # only created on demand when relaxation is actually run
        os.makedirs(d, exist_ok=True)

    return dirs


def create_metrics_dict(
    # Primary identifiers
    jobname: str,
    run_id: int,
    cycle: int,
    seed: int,
    mpnn_sample_idx: int,
    # Sequence info
    binder_seq: str,
    # Target info (for automatic validation)
    target_seq: str = None,
    target_type: str = None,  # "protein", "ligand", "dna", "rna"
    ligand_smiles: str = None,
    ligand_ccd: str = None,
    nucleic_seq: str = None,
    nucleic_type: str = None,  # "dna" or "rna"
    # Paths
    structure_path: str = None,
    yaml_path: str = None,
    relaxed_structure_path: str = None,
    # Core metrics
    iptm: float = None,
    ipsae: float = None,
    ipsae_min: float = None,
    ipsae_max: float = None,
    ipsae_mean: float = None,
    binder_plddt: float = None,
    complex_plddt: float = None,
    apo_plddt: float = None,
    ptm: float = None,
    # MPNN parameters
    mpnn_temperature: float = None,
    mpnn_aa_bias: str = None,
    mpnn_model_type: str = None,
    # Additional metrics
    alanine_count: int = None,
    selection_metric: str = None,
    ranking_score: float = None,
    ipae: float = None,
    apo_rmsd: float = None,
    # Extra metrics (will be added as-is)
    **extra_metrics
) -> dict:
    """
    Create a standardized metrics dictionary for high-quality designs.
    
    This ensures consistent column ordering and naming across all pipelines.
    """
    metrics = {
        # Primary identifiers
        "id": generate_design_id(jobname, run_id, cycle, mpnn_sample_idx),
        "run_id": run_id,
        "cycle": cycle,
        "seed": seed,
        "mpnn_sample_idx": mpnn_sample_idx,
        
        # Sequence info
        "binder_seq": binder_seq,
        "binder_length": len(binder_seq) if binder_seq else None,
        
        # Target info (for automatic validation)
        "target_seq": target_seq,
        "target_type": target_type,
        "ligand_smiles": ligand_smiles,
        "ligand_ccd": ligand_ccd,
        "nucleic_seq": nucleic_seq,
        "nucleic_type": nucleic_type,
        
        # Paths
        "structure_path": structure_path,
        "yaml_path": yaml_path,
        "relaxed_structure_path": relaxed_structure_path,
        
        # Core metrics
        "iptm": iptm,
        "ipsae": ipsae,
        "ipsae_min": ipsae_min,
        "ipsae_max": ipsae_max,
        "ipsae_mean": ipsae_mean,
        "binder_plddt": binder_plddt,
        "complex_plddt": complex_plddt,
        "apo_plddt": apo_plddt,
        "ptm": ptm,
        
        # MPNN parameters
        "mpnn_temperature": mpnn_temperature,
        "mpnn_aa_bias": mpnn_aa_bias,
        "mpnn_model_type": mpnn_model_type,
        
        # Additional metrics
        "alanine_count": alanine_count if alanine_count is not None else (binder_seq.count("A") if binder_seq else None),
        "alanine_percentage": (alanine_count / len(binder_seq)) if (alanine_count is not None and binder_seq) else None,
        "selection_metric": selection_metric,
        "ranking_score": ranking_score,
        "ipae": ipae,
        "apo_rmsd": apo_rmsd,
    }
    
    # Add any extra metrics
    metrics.update(extra_metrics)
    
    return metrics


def save_to_csv(metrics_dict: dict, csv_path: str):
    """
    Save metrics dictionary to CSV with consistent column ordering.
    
    Creates the file with header if it doesn't exist, appends otherwise.
    """
    df = pd.DataFrame([metrics_dict])
    
    # Ensure main columns come first in order
    ordered_cols = []
    for col in MAIN_COLUMNS:
        if col in df.columns:
            ordered_cols.append(col)
    
    # Add remaining columns (pipeline-specific extras)
    for col in df.columns:
        if col not in ordered_cols:
            ordered_cols.append(col)
    
    df = df[ordered_cols]
    
    # Append or create
    file_exists = os.path.isfile(csv_path)
    df.to_csv(csv_path, mode='a', header=not file_exists, index=False)


def norm_plddt(v):
    """Put pLDDT on the 0-1 scale this schema uses.

    AF3 and OpenFold3 report pLDDT as a 0-100 b-factor; boltz, chai and esmfold2
    report 0-1. Both were being written into the same `*_plddt` columns and both
    were compared against thresholds like 0.8 -- so `84.67 > 0.8` passed every
    time and the pLDDT gate never fired on the af3/of3 paths.

    Idempotent: a value already <= 1.0 is returned unchanged, so this is safe to
    apply to a metric of unknown provenance.
    """
    return (v / 100.0) if (v is not None and v > 1.0) else v


def get_csv_path(base_dir: str) -> str:
    """Get the unified CSV path for high-quality designs."""
    return os.path.join(base_dir, HIGH_QUALITY_CSV_NAME)


def get_summary_csv_path(base_dir: str) -> str:
    """Path to the campaign summary covering every run, gate-clearing or not."""
    return os.path.join(base_dir, SUMMARY_ALL_RUNS_CSV)
