#!/usr/bin/env python
"""
AF3 Protein Hunter Designer

"""

import sys
import os

# Ensure the conda env's CUDA tools (ptxas, nvcc) are found before any system
# CUDA installation.  XLA/JAX calls ptxas at inference time; if the system has
# an older ptxas (e.g. CUDA 11 at /usr/local/cuda) it will fail with "Unsupported
# .version 8.4; current version is '7.8'".  Setting XLA_FLAGS here – before JAX
# is imported – redirects XLA to the env's CUDA installation.
_conda_prefix = os.environ.get("CONDA_PREFIX", "")
_ptxas_in_env = _conda_prefix and os.path.isfile(os.path.join(_conda_prefix, "bin", "ptxas"))
if _ptxas_in_env:
    _cuda_dir = _conda_prefix
    # Force-set --xla_gpu_cuda_data_dir so XLA/JAX uses the conda env's ptxas
    # (CUDA 12.x) rather than any older system ptxas (e.g. /usr/local/cuda v11.x).
    # We always set this; if XLA_FLAGS already contains other flags, preserve them.
    _existing_xla = os.environ.get("XLA_FLAGS", "")
    _cuda_flag = f"--xla_gpu_cuda_data_dir={_cuda_dir}"
    if "--xla_gpu_cuda_data_dir" not in _existing_xla:
        os.environ["XLA_FLAGS"] = (_cuda_flag + " " + _existing_xla).strip()
    # Also put the env's bin first in PATH for subprocess ptxas calls.
    _env_bin = os.path.join(_cuda_dir, "bin")
    if _env_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _env_bin + ":" + os.environ.get("PATH", "")

# Use conda-installed alphafold3 if available (GLIBC-compatible);
# fall back to ~/alphafold3/src only if the package is not already on the path.
script_dir = os.path.dirname(os.path.realpath(__file__))
root_dir   = os.path.dirname(script_dir)   # ProteinHunter root (LigandMPNN, NAMPNN live here)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

# Use conda-installed alphafold3 if available (GLIBC-compatible);
# fall back to ~/alphafold3/src only if the package is not already on the path.
try:
    import importlib.util
    if importlib.util.find_spec("alphafold3") is None:
        sys.path.insert(0, os.path.expanduser("~/alphafold3/src"))
except Exception:
    sys.path.insert(0, os.path.expanduser("~/alphafold3/src"))

# Now safe to import heavy dependencies
from collections.abc import Callable, Sequence, Collection, Iterator, Mapping
import csv
import dataclasses
import datetime
import functools
import multiprocessing
import pathlib
from pathlib import Path
import re
import shutil
import string
import textwrap
import time
import typing
import json
import argparse
from typing import overload, Any, Final, TypeAlias, cast

# Import alphafold3 C++ extensions (must be before other AF3 imports)
import alphafold3.cpp
from alphafold3.common import folding_input
from alphafold3.common.folding_input import ProteinChain, RnaChain, DnaChain, Ligand
from alphafold3.common import resources
from alphafold3.constants import chemical_components

from alphafold3.data import featurisation
from alphafold3.data import pipeline
from alphafold3.jax.attention import attention

import jax
from jax import numpy as jnp
import numpy as np
import pandas as pd

from LigandMPNN.wrapper import LigandMPNNWrapper
from NAMPNN.wrapper import NAMPNNWrapper
from af3_ph.pipeline import Input, make_model_config, ModelRunner, predict_structure, write_outputs
from af3_ph.metrics import get_metrics, mpnn_logit_perplexity, align_and_calculate_rmsd
from af3_ph.af_utils import target_sequence_from_msa, build_data_dictionary, calculate_bias_schedule, cif_to_pdb
from af3_ph.msa import process_msa
from utils.unified_output import (
    norm_plddt,
    create_output_directories,
    create_metrics_dict,
    save_to_csv,
    get_csv_path,
    generate_structure_filename,
    HIGH_QUALITY_STRUCTURE_DIR,
    HIGH_QUALITY_YAML_DIR,
)

_HOME_DIR = pathlib.Path(os.environ.get('HOME'))
# Check common AF3 model locations; fall back to ~/models for custom installs
_AF3_MODEL_CANDIDATES = [
    _HOME_DIR / 'alphafold3' / 'models',
    _HOME_DIR / 'models',
    pathlib.Path('/root/alphafold3/models'),
]
_DEFAULT_MODEL_DIR = next((p for p in _AF3_MODEL_CANDIDATES if p.exists() and any(p.iterdir())), _HOME_DIR / 'models')
# ~/public_databases is empty on this machine; the 627 GB AF3 set lives under
# ~/alphafold3/alphafold3_data_save. Only the RNA path reads these (nhmmer vs
# rfam/rnacentral/nt_rna), which is why --binder-type protein --nucleic-type rna
# failed with 'Failed to open target sequence database' while every other
# modality passed. Override with AF3_DB_DIR.
_DEFAULT_DB_DIR = Path(os.environ.get(
    'AF3_DB_DIR', str(_HOME_DIR / 'alphafold3' / 'alphafold3_data_save')))

higher_is_better_metrics = ['ipsae_max', 'ipsae_min', 'ipsae_mean', 'lis',
                            'complex_plddt', 'complex_iplddt', 'ptm',
                            'iptm', 'interface_sc', 'interface_packstat',
                            'averaged_ipAE_skewness', 'AB_ipAE_skewness', 
                            'BA_ipAE_skewness', 'mpnn_perplexity_skewness', 'max_ipsae_min',
                            'pAE_skewness']

lower_is_better_metrics = ['complex_pde', 'complex_ipde', 'separated_interface_energy_ratio', 
                           'separated_interface_energy', 'interface_dG', 'interface_dSASA', 'interface_dG_SASA_ratio', 
                           'interface_interface_hbonds', 'averaged_ipAE_mean', 'averaged_ipAE_geometric_mean', 
                           'averaged_ipAE_harmonic_mean', 'averaged_ipAE_min', 'averaged_ipAE_Q1', 'averaged_ipAE_median', 
                           'averaged_ipAE_Q3', 'averaged_ipAE_max', 'AB_ipAE_mean', 'AB_ipAE_geometric_mean', 
                           'AB_ipAE_harmonic_mean', 'AB_ipAE_min', 'AB_ipAE_Q1', 'AB_ipAE_median', 
                           'AB_ipAE_Q3', 'AB_ipAE_max', 'BA_ipAE_mean', 'BA_ipAE_geometric_mean', 
                           'BA_ipAE_harmonic_mean', 'BA_ipAE_min', 'BA_ipAE_Q1', 'BA_ipAE_median', 'BA_ipAE_Q3', 'BA_ipAE_max', 
                           'mpnn_perplexity_min', 'mpnn_perplexity_Q1', 'mpnn_perplexity_median', 
                           'mpnn_perplexity_Q3', 'mpnn_perplexity_max', 'pae_mean', 'mpnn_score', 'pAE_mean',
                           'pAE_geometric_mean', 'pAE_harmonic_mean', 'pAE_min', 'pAE_Q1',
                           'pAE_median', 'pAE_Q3', 'pAE_max']

def select_metric(metrics, metric_probs=None):
    if metric_probs is not None:
        metric_probs = np.array(metric_probs).astype(float)
        metric_probs = metric_probs/metric_probs.sum()
        return np.random.choice(metrics, p=metric_probs)
    else:
        return np.random.choice(metrics)
    
def parse_list(value):
    return value.replace(' ', '').split(',')

def parse_arguments():
    """Create and configure argument parser for AlphaFold3."""
    parser = argparse.ArgumentParser(
        description='AlphaFold3 inference script',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model configuration
    model_group = parser.add_argument_group("Model Configuration")
    model_group.add_argument(
        '--model-dir', "--model_dir",
        type=str,
        default=_DEFAULT_MODEL_DIR.as_posix(),
        dest="model_dir",
        help='Path to the model directory to use for inference.',
    )
    model_group.add_argument(
        "--mpnn-device", "--mpnn_device",
        type=str,
        default="cuda:0",
        dest="mpnn_device",
        help="Device to use (cuda:0, cuda:1, or cpu)",
    )
    model_group.add_argument(
        "--mpnn-checkpoint", "--mpnn_checkpoint",
        type=str,
        default=f"{script_dir}/LigandMPNN/model_params/proteinmpnn_v_48_002.pt",
        dest="mpnn_checkpoint",
        help="Path to the mpnn checkpoint",
    )
    model_group.add_argument(
        "--mpnn-type", "--mpnn_type",
        type=str,
        default="auto",
        dest="mpnn_type",
        choices=["auto", "protein_mpnn", "soluble_mpnn", "abmpnn", "ligand_mpnn", "na_mpnn"],
        help="Which MPNN model to use. 'auto' selects soluble_mpnn for protein, abmpnn for "
             "antibody (CDR redesign), ligand_mpnn when a ligand is present, na_mpnn for "
             "DNA/RNA.",
    )
    model_group.add_argument(
        "--msa-binder", "--msa_binder",
        action="store_true",
        dest="msa_binder",
        help="Antibody design: give the binder (antibody) chain a framework MSA during af3 "
             "folding (generated once, reused across cycles since the framework is fixed). "
             "Makes af3's design-time iPTM meaningful for antibodies (single-seq compresses it). "
             "Do NOT use for de novo protein binders.",
    )
    
    # Design mode and general settings
    design_group = parser.add_argument_group("Design Settings")
    
    design_group.add_argument(
        "--output-dir", "--output_dir", type=str, default="./", dest="output_dir", help="Base directory for saving results"
    )
    design_group.add_argument(
        "--batch-id", "--batch_id",
        type=int,
        default=None,
        dest="batch_id",
        help="Job array id for parallel processing",
    )
    design_group.add_argument(
        "--num-designs", "--num_designs",
        type=int,
        default=10,
        dest="num_designs",
        help="Number of independent design runs to perform",
    )
    design_group.add_argument(
        "--num-cycles", "--num_cycles",
        type=int,
        default=6,
        dest="num_cycles",
        help="Number of iterative design cycles per run",
    )
    design_group.add_argument(
        "--min-protein-length", "--min_protein_length",
        type=int,
        default=100,
        dest="min_protein_length",
        help="Minimum length of the protein to design",
    )
    design_group.add_argument(
        "--max-protein-length", "--max_protein_length",
        type=int,
        default=150,
        dest="max_protein_length",
        help="Maximum length of the protein to design",
    )
    design_group.add_argument(
        "--binder-chain", "--binder_chain",
        type=str,
        default="A",
        dest="binder_chain",
        help="Chain ID for the designed binder protein",
    )
    design_group.add_argument(
        "--delete-cif-files", "--delete_cif_files",
        action="store_true",
        default=False,
        dest="delete_cif_files",
        help="Remove cif files after converting to pdb",
    )
    design_group.add_argument(
        "--high-iptm-threshold", "--high_iptm_threshold",
        type=float,
        default=0.8,
        dest="high_iptm_threshold",
        help="iPTM threshold for saving high-quality structures",
    )

    design_group.add_argument(
        "--high-plddt-threshold", "--high_plddt_threshold",
        type=float,
        default=0.8,
        dest="high_plddt_threshold",
        help="pLDDT threshold for saving high-quality structures",
    )

    design_group.add_argument(
        "--high-ipsae-threshold", "--high_ipsae_threshold",
        type=float,
        default=0.7,
        dest="high_ipsae_threshold",
        help="iPSAE threshold for saving high-quality structures",
    )
    design_group.add_argument(
        "--max-alanine-percentage", "--max_alanine_percentage",
        type=float,
        default=0.20,
        dest="max_alanine_percentage",
        help="Maximum alanine percentage allowed for saving high-quality structures (default: 0.20 = 20%%)",
    )
    design_group.add_argument(
        "--percent-X", "--percent_X",
        type=float,
        default=70.0,
        dest="percent_X",
        help="Percentage of X residues in the binder sequence (overridden by --min-percent-X/--max-percent-X)",
    )
    design_group.add_argument(
        "--min-percent-X", "--min_percent_X",
        type=float,
        default=None,
        dest="min_percent_X",
        help="Minimum percent X to sample per design (uniform draw with --max-percent-X)",
    )
    design_group.add_argument(
        "--max-percent-X", "--max_percent_X",
        type=float,
        default=None,
        dest="max_percent_X",
        help="Maximum percent X to sample per design (uniform draw with --min-percent-X)",
    )

    design_group.add_argument(
        "--binder-type", "--binder_type",
        type=str,
        default="protein",
        dest="binder_type",
        help="Type of binder molecule - 'protein', 'dna', 'rna', or 'antibody' (CDR redesign mode)",
    )
    design_group.add_argument(
        "--binder-sequence", "--binder_sequence",
        type=str,
        default="",
        dest="binder_sequence",
        help="Sequence of the binder molecule",
    )
    design_group.add_argument(
        "--randomly_kill_helix_feature", "--randomly-kill-helix-feature",
        action="store_true",
        default=False,
        dest="randomly_kill_helix_feature",
        help=(
            "OPTIONAL negative helix bias (port of the boltz_ph flag of the same "
            "name). Scales the binder's i->i+4 trunk pair channels by a random "
            "negative factor during the cycle-0 hallucination only, biasing the "
            "starting backbone away from all-helix topologies. Off by default; "
            "when off the model graph is byte-for-byte the stock AF3 one."
        ),
    )
    design_group.add_argument(
        "--negative_helix_constant", "--negative-helix-constant",
        type=float,
        default=0.2,
        dest="negative_helix_constant",
        help=(
            "Strength c of the negative helix bias; the i,i+4 pair channels are "
            "multiplied by -c*U(0,1). Only used with "
            "--randomly_kill_helix_feature (default: 0.2, same as boltz_ph)."
        ),
    )

    # Target protein parameters
    target_group = parser.add_argument_group("Target Protein (for binder mode)")
    target_group.add_argument(
        "--protein-id", "--protein_id", type=str, default="", dest="protein_id", help="OUTPUT chain IDs for target proteins (e.g., 'B:C:D'). Auto-generated if not specified."
    )
    target_group.add_argument(
        "--protein-seq", "--protein_seq",
        type=str,
        default="",
        dest="protein_seq",
        help="Target protein sequence (leave empty for unconditional mode)",
    )
    target_group.add_argument(
        "--protein-msa", "--protein_msa",
        type=str,
        default="",
        dest="protein_msa",
        help='MSA specification: "" (no MSA), "mmseqs" to build one via ColabFold, or a path to an MSA file',
    )
    target_group.add_argument(
        "--template-path", "--template_path",
        type=str,
        default="",
        dest="template_path",
        help="Path to template structure file (CIF/mmCIF format). For PDB files, convert to CIF first.",
    )
    target_group.add_argument(
        "--template-chain-id", "--template_chain_id",
        type=str,
        default="",
        dest="template_chain_id",
        help="Chain ID in the template structure to use (defaults to protein-id if not specified)",
    )
    target_group.add_argument(
        "--ligand-id", "--ligand_id",
        type=str,
        default="B",
        dest="ligand_id",
        help="Ligand chain ID (for multi-ligands, use comma/colon separated)",
    )
    target_group.add_argument(
        "--ligand-smiles", "--ligand_smiles",
        type=str,
        default="",
        dest="ligand_smiles",
        help="Ligand SMILES (leave empty for unconditional mode)",
    )
    target_group.add_argument(
        "--ligand-ccd", "--ligand_ccd",
        type=str,
        default="",
        dest="ligand_ccd",
        help="Ligand CCD (leave empty for unconditional mode)",
    )
    target_group.add_argument(
        "--nucleic-type", "--nucleic_type",
        type=str,
        default="dna",
        dest="nucleic_type",
        help="Nucleic acid type (dna/rna for multi-nucleic, comma separated)",
    )
    target_group.add_argument(
        "--nucleic-id", "--nucleic_id",
        type=str,
        default="B",
        dest="nucleic_id",
        help="Nucleic acid chain ID (for multi-nucleic, comma/colon separated)",
    )
    target_group.add_argument(
        "--nucleic-seq", "--nucleic_seq",
        type=str,
        default="",
        dest="nucleic_seq",
        help="Nucleic acid sequence (leave empty for unconditional mode)",
    )
    # MPNN sequence design parameters
    mpnn_group = parser.add_argument_group("ProteinMPNN Design Parameters")
    mpnn_group.add_argument(
        "--num-mpnn-samples", "--num_mpnn_samples",
        type=int,
        # 2: campaign drivers pass 2 or 3 in 89 of 98 call sites; 1 was never
        # used in practice. Each sample is folded separately, so this is also
        # the per-cycle fold multiplier.
        default=2,
        dest="num_mpnn_samples",
        help="The number of mpnn samples per cycle (each is folded separately)",
    )
    mpnn_group.add_argument(
        "--bias-start", "--bias_start",
        type=str,
        default="A:-0.5",
        dest="bias_start",
        help="Starting amino acid biases (e.g., 'A:-1.5,W:1.5,Y:1.5')",
    )
    mpnn_group.add_argument(
        "--bias-end", "--bias_end",
        type=str,
        default="A:0.0",
        dest="bias_end",
        help="Ending amino acid biases (e.g., 'A:-0.5,W:0,Y:0')",
    )
    
    mpnn_group.add_argument(
        "--temperature-start", "--temperature_start",
        type=float,
        default=0.1,
        dest="temperature_start",
        help="Starting temperature for MPNN sampling",
    )
    mpnn_group.add_argument(
        "--temperature-end", "--temperature_end",
        type=float,
        default=0.1,
        dest="temperature_end",
        help="Ending temperature for MPNN sampling",
    )
    mpnn_group.add_argument(
        "--save-mpnn-output", "--save_mpnn_output",
        action="store_true",
        default=False,
        dest="save_mpnn_output",
        help="Save mpnn output as a .npz file",
    )
    # Design metrics group
    metrics_group = parser.add_argument_group("Design Metrics Parameters")
    metrics_group.add_argument(
        "--include-per-residue-perplexity", "--include_per_residue_perplexity",
        action="store_true",
        default=False,
        dest="include_per_residue_perplexity",
        help="Include mpnn per residue perplexity in metrics file",
    )
    metrics_group.add_argument(
        "--include-rosetta-metrics", "--include_rosetta_metrics",
        action="store_true",
        default=False,
        dest="include_rosetta_metrics",
        help="Run rosetta interface analyzer",
    )
    metrics_group.add_argument(
        "--selection-metric", "--selection_metric",
        type=parse_list,
        default=['ipsae_min'],
        dest="selection_metric",
        help="Comma-separated list of metrics to use (default: ipsae_min)")
    metrics_group.add_argument(
        "--msa-save-path", "--msa_save_path",
        type=str,
        default=None,
        dest="msa_save_path",
        help="Path to save the MSA files",
    )
    metrics_group.add_argument(
        "--selection-metric-probability", "--selection_metric_probability",
        type=parse_list,
        default=None,
        dest="selection_metric_probability",
        help="Comma-separated list of metric probabilities (default: None = Uniform)")
    
    # Binary paths
    binary_group = parser.add_argument_group('Binary paths')
    binary_group.add_argument(
        '--jackhmmer_binary_path',
        type=str,
        default=shutil.which('jackhmmer'),
        help='Path to the Jackhmmer binary.'
    )
    binary_group.add_argument(
        '--nhmmer_binary_path',
        type=str,
        default=shutil.which('nhmmer'),
        help='Path to the Nhmmer binary.'
    )
    binary_group.add_argument(
        '--hmmalign_binary_path',
        type=str,
        default=shutil.which('hmmalign'),
        help='Path to the Hmmalign binary.'
    )
    binary_group.add_argument(
        '--hmmsearch_binary_path',
        type=str,
        default=shutil.which('hmmsearch'),
        help='Path to the Hmmsearch binary.'
    )
    binary_group.add_argument(
        '--hmmbuild_binary_path',
        type=str,
        default=shutil.which('hmmbuild'),
        help='Path to the Hmmbuild binary.'
    )
    
    # Database paths
    db_group = parser.add_argument_group('Database paths')
    db_group.add_argument(
        '--db_dir',
        action='append',
        dest='db_dirs',
        default=None,
        help='Path to the directory containing the databases. Can be specified multiple '
             'times to search multiple directories in order.'
    )
    db_group.add_argument(
        '--small_bfd_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/bfd-first_non_consensus_sequences.fasta',
        help='Small BFD database path, used for protein MSA search.'
    )
    db_group.add_argument(
        '--mgnify_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/mgy_clusters_2022_05.fa',
        help='Mgnify database path, used for protein MSA search.'
    )
    db_group.add_argument(
        '--uniprot_cluster_annot_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/uniprot_all_2021_04.fa',
        help='UniProt database path, used for protein paired MSA search.'
    )
    db_group.add_argument(
        '--uniref90_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/uniref90_2022_05.fa',
        help='UniRef90 database path, used for MSA search. The MSA obtained by '
             'searching it is used to construct the profile for template search.'
    )
    db_group.add_argument(
        '--ntrna_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta',
        help='NT-RNA database path, used for RNA MSA search.'
    )
    db_group.add_argument(
        '--rfam_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta',
        help='Rfam database path, used for RNA MSA search.'
    )
    db_group.add_argument(
        '--rna_central_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/rnacentral_active_seq_id_90_cov_80_linclust.fasta',
        help='RNAcentral database path, used for RNA MSA search.'
    )
    db_group.add_argument(
        '--pdb_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/mmcif_files',
        help='PDB database directory with mmCIF files path, used for template search.'
    )
    db_group.add_argument(
        '--seqres_database_path',
        type=str,
        default=f'{_DEFAULT_DB_DIR}/pdb_seqres_2022_09_28.fasta',
        help='PDB sequence database path, used for template search.'
    )
    
    
    # Number of CPUs to use for MSA tools
    cpu_group = parser.add_argument_group('CPU configuration for MSA tools')
    cpu_group.add_argument(
        '--jackhmmer_n_cpu',
        type=int,
        default=min(multiprocessing.cpu_count(), 8),
        help='Number of CPUs to use for Jackhmmer. Default to min(cpu_count, 8). '
             'Going beyond 8 CPUs provides very little additional speedup.'
    )
    cpu_group.add_argument(
        '--nhmmer_n_cpu',
        type=int,
        default=min(multiprocessing.cpu_count(), 8),
        help='Number of CPUs to use for Nhmmer. Default to min(cpu_count, 8). '
             'Going beyond 8 CPUs provides very little additional speedup.'
    )
    
    # Template search configuration
    template_group = parser.add_argument_group('Template search configuration')
    template_group.add_argument(
        '--max_template_date',
        type=str,
        default='2021-09-30',
        help='Maximum template release date to consider. Format: YYYY-MM-DD. '
             'All templates released after this date will be ignored.'
    )
    template_group.add_argument(
        '--conformer_max_iterations',
        type=int,
        default=None,
        help='Optional override for maximum number of iterations to run for RDKit '
             'conformer search.'
    )
    
    # JAX inference performance tuning
    jax_group = parser.add_argument_group('JAX inference performance tuning')
    jax_group.add_argument(
        '--jax_compilation_cache_dir',
        type=str,
        default=None,
        help='Path to a directory for the JAX compilation cache.'
    )
    jax_group.add_argument(
        '--gpu_device', '--gpu_id', '--gpu-id',  # aliases for consistency with Boltz/Chai
        type=int,
        default=0,
        dest='gpu_device',
        help='GPU device to use for inference. Note: CUDA_VISIBLE_DEVICES is set '
             'automatically from this argument before JAX initialization, so use 0 '
             'for single-GPU runs. For multi-GPU, this selects which visible GPU to use.'
    )
    jax_group.add_argument(
        '--buckets',
        nargs='+',
        default=['256', '512', '768', '1024', '1280', '1536', '2048', '2560', '3072',
                 '3584', '4096', '4608', '5120'],
        help='Strictly increasing order of token sizes for which to cache compilations. '
             'For any input with more tokens than the largest bucket size, a new bucket '
             'is created for exactly that number of tokens.'
    )
    jax_group.add_argument(
        '--skip-xla-warmup', '--skip_xla_warmup',
        action='store_true',
        dest='skip_xla_warmup',
        default=False,
        help='Skip XLA pre-compilation warmup. By default, dummy predictions are run '
             'for each bucket size so the design loop starts with compiled kernels.',
    )
    jax_group.add_argument(
        '--flash_attention_implementation',
        type=str,
        choices=['triton', 'cudnn', 'xla'],
        default='triton',
        help="Flash attention implementation to use. 'triton' and 'cudnn' uses a "
             "Triton and cuDNN flash attention implementation, respectively. The "
             "Triton kernel is fastest and has been tested more thoroughly. The "
             "Triton and cuDNN kernels require Ampere GPUs or later. 'xla' uses an "
             "XLA attention implementation (no flash attention) and is portable "
             "across GPU devices."
    )
    jax_group.add_argument(
        '--num_recycles',
        type=int,
        default=10,
        help='Number of recycles to use during inference. (minimum: 1)'
    )
    jax_group.add_argument(
        '--num_diffusion_samples',
        type=int,
        default=1,
        help='Number of diffusion samples to generate. (minimum: 1)'
    )
    jax_group.add_argument(
        '--num_seeds',
        type=int,
        default=None,
        help='Number of seeds to use for inference. If set, only a single seed must be '
             'provided in the input JSON. AlphaFold 3 will then generate random seeds '
             'in sequence, starting from the single seed specified in the input JSON. '
             'The full input JSON produced by AlphaFold 3 will include the generated '
             'random seeds. If not set, AlphaFold 3 will use the seeds as provided in '
             'the input JSON. (minimum: 1)'
    )
    jax_group.add_argument(
        '--seeds',
        nargs='+',
        type=int,
        default=[1],
        help='Seed value(s) used for FASTA input. Ignored for all other input types. (minimum: 1)'
    )
    
    # Output controls
    output_group = parser.add_argument_group('Output controls')
    output_group.add_argument(
        '--save_embeddings',
        action='store_true',
        default=False,
        help='Whether to save the final trunk single and pair embeddings in the output.'
    )

    val_group = parser.add_argument_group('Validation')
    val_group.add_argument(
        '--validate-with', '--validate_with',
        dest='validate_with',
        default='boltz',
        choices=['none', 'boltz', 'chai', 'af2'],
        help='Validation model to run after design (default: boltz).',
    )

    return parser.parse_args()

def run_design_cycles(
    predictor,
    designer,
    data_pipeline_config,
    args,
    output_path: str = '.',
    batch_id: int = None,
    iteration: int = None,
    num_cycles: int = 5,
    binder_chain: str = 'A',
    binder_sequence: str = '',
    design_protein_length: int = 12,
    protein_id: str = 'B',
    protein_seq: str = '',
    protein_msa: str = '',
    template_path: str = '',
    template_chain_id: str = '',
    seed: int = None,
    # predictor
    conformer_max_iterations: int = None,
    buckets: list = None,
    # Sequence design
    save_mpnn_output: bool = False,
    num_mpnn_samples: int = 2,
    model_type: str = 'protein_mpnn',
    temperature_start: float = 0.1,
    temperature_end: float = 0.001,
    bias_start: str = "",
    bias_end: str = "",
    delete_cif_files: bool = False,
    # Design metrics
    include_per_residue_perplexity: bool = False,
    selection_metrics: list = ['ipsae_min'],
    selection_metric_probabilities: list = None,
    include_rosetta_metrics: bool = False,
    binder_type: str = "protein",
    high_iptm_threshold: float = 0.8,
    high_plddt_threshold: float = 0.8,
    high_ipsae_threshold: float = 0.7,
    percent_X: float = 100,
    max_alanine_percentage: float = 0.20):
    

    # Helper function to ensure parameter is a list
    def make_list(param):
        if isinstance(param, list):
            return param
        if not param:
            return []
        # Split by comma or colon if string contains these delimiters
        if isinstance(param, str) and (',' in param or ':' in param):
            # Replace colons with commas for uniform splitting
            param = param.replace(':', ',')
            return [item.strip() for item in param.split(',') if item.strip()]
        return [param]
    
    # Split multiple targets by : or ,
    protein_ids = make_list(protein_id)
    protein_seqs = make_list(protein_seq)
    protein_msas = make_list(protein_msa)
    template_paths = make_list(template_path)
    template_chain_ids = make_list(template_chain_id)
    
    # Auto-generate protein_ids if template_chain_ids provided but protein_ids not
    if template_chain_ids and (not protein_ids or protein_ids == ['']):
        all_chain_ids = [c for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ" if c != binder_chain]
        protein_ids = all_chain_ids[:len(template_chain_ids)]
        print(f"Template chains: {template_chain_ids} → Output IDs: {protein_ids}")
    
    ligand_ids = make_list(getattr(args, "ligand_id", "C"))
    ligand_smiles = make_list(getattr(args, "ligand_smiles", ""))
    ligand_ccd = make_list(getattr(args, "ligand_ccd", ""))
    nucleic_types = make_list(getattr(args, "nucleic_type", "dna"))
    nucleic_ids = make_list(getattr(args, "nucleic_id", "D"))
    nucleic_seqs = make_list(getattr(args, "nucleic_seq", ""))
    total_target_ids = list(set(protein_ids + ligand_ids + nucleic_ids))
    
    # Process protein sequences from MSAs or templates if needed
    processed_target_seqs = []
    
    # If using templates, extract sequences from template structure
    template_sequences = {}
    if template_paths and any(template_paths):
        from af3_ph.af_utils import sequence_from_structure, pdb_to_cif
        for tpath in template_paths:
            if tpath and tpath not in template_sequences:
                # Convert PDB to CIF if needed for reading
                if tpath.lower().endswith('.pdb'):
                    cif_path = tpath.rsplit('.', 1)[0] + '.cif'
                    if not os.path.exists(cif_path):
                        pdb_to_cif(tpath, cif_path)
                    template_sequences[tpath] = sequence_from_structure(cif_path)
                else:
                    template_sequences[tpath] = sequence_from_structure(tpath)
    
    # Build processed_target_seqs from MSAs, provided seqs, or templates
    # Priority: 1) MSA (extract sequence) 2) Provided seq 3) Template (extract sequence)
    num_targets = max(
        len(protein_msas) if protein_msas else 0,
        len(protein_seqs) if protein_seqs else 0,
        len(template_chain_ids) if template_chain_ids else 0,
        1 if (protein_msas or protein_seqs or template_chain_ids) else 0  # At least 1 if any input
    )
    
    for i in range(num_targets):
        msa = protein_msas[i] if protein_msas and i < len(protein_msas) else ""
        seq = protein_seqs[i] if protein_seqs and i < len(protein_seqs) else ""
        # For template path: use index i if available, else use first template (single template for multiple chains)
        tpath = template_paths[i] if template_paths and i < len(template_paths) else (template_paths[0] if template_paths else "")
        tchain = template_chain_ids[i] if template_chain_ids and i < len(template_chain_ids) else ""
        
        if msa:
            # MSA provided - extract sequence from MSA (highest priority)
            extracted_seq = target_sequence_from_msa(msa)
            processed_target_seqs.append(extracted_seq)
            print(f"Target {i}: Using sequence from MSA ({len(extracted_seq)} residues)")
        elif seq:
            # Sequence explicitly provided
            processed_target_seqs.append(seq)
            print(f"Target {i}: Using provided sequence ({len(seq)} residues)")
        elif tpath and tchain and tpath in template_sequences and tchain in template_sequences[tpath]:
            # Extract from template (fallback)
            extracted_seq = template_sequences[tpath][tchain]
            processed_target_seqs.append(extracted_seq)
            print(f"Target {i}: Using sequence from template chain {tchain} ({len(extracted_seq)} residues)")
        else:
            processed_target_seqs.append('')
            print(f"Target {i}: No sequence available")
    
    # Antibody/CDR mode: use masked sequence (framework kept, CDRs → X) as cycle-0 input
    _antibody_framework_fixed = []
    _binder_msa_homologs = ""   # cached antibody MSA homolog rows (framework fixed → reuse)
    if binder_type == "antibody" and binder_sequence:
        # Auto-detects VHH (1 domain) or scFv (2 domains: VH-linker-VL)
        from utils.antibody_utils import extract_cdrs_from_antibody, framework_fixed_positions
        full_seq, masked_seq, cdr_seqs, _ = extract_cdrs_from_antibody(binder_sequence)
        binder_sequence = masked_seq
        design_protein_length = len(masked_seq)
        _antibody_framework_fixed = framework_fixed_positions(masked_seq, binder_chain)
        print(f"[CDR redesign] Input antibody: {len(full_seq)} residues")
        print(f"[CDR redesign] CDRs to redesign: " + ", ".join(f"{k}={v}" for k, v in cdr_seqs.items()))
        print(f"[CDR redesign] Framework fixed positions: {len(_antibody_framework_fixed)}")

        # Optional antibody framework MSA (generated once from the framework; the
        # homolog rows are reused every cycle with the current sequence swapped in as
        # the query — CDR lengths are fixed so the alignment columns stay valid).
        # Matches germinal's cache_binder_msa query-line-swap; lowercase insertions are
        # stripped so every row has uniform length == query length (AF3 requirement and
        # keeps position k aligned across rows after the query swap).
        if getattr(args, "msa_binder", False):
            try:
                ab_msa_dir = pathlib.Path(output_path) / "binder_msa"
                ab_msa_dir.mkdir(parents=True, exist_ok=True)
                # search on the native/full antibody sequence (framework drives the hits)
                ab_a3m = process_msa(binder_chain, full_seq, ab_msa_dir)
                txt = pathlib.Path(ab_a3m).read_text()
                homolog_recs = []
                MAX_BINDER_MSA = 4096  # cap depth (framework saturates; avoids af3 OOM)
                for rec in txt.split("\n>")[1:]:  # skip query record
                    if len(homolog_recs) >= MAX_BINDER_MSA:
                        break
                    parts = rec.split("\n", 1)
                    if len(parts) != 2:
                        continue
                    header, body = parts
                    # strip lowercase insertions → uniform length == query length
                    seq = "".join(c for c in body if not c.islower() and c not in "\n")
                    homolog_recs.append(f">{header}\n{seq}")
                _binder_msa_homologs = "\n".join(homolog_recs)
                print(f"[CDR redesign] Antibody framework MSA: {len(homolog_recs)} homologs "
                      f"(insertions stripped, reused across cycles via query-swap)")
            except Exception as e:
                print(f"[CDR redesign] Could not build antibody MSA (falling back to single-seq): {e}")
                _binder_msa_homologs = ""

    def _binder_msa_for(seq: str) -> str:
        """Query-swapped antibody MSA for the current design sequence (or '' if disabled)."""
        if not _binder_msa_homologs:
            return ""
        return f">query\n{seq}\n{_binder_msa_homologs}"

    json_str = build_data_dictionary(
        design_protein_length=design_protein_length,
        binder_chain=binder_chain,
        binder_sequence=binder_sequence,
        binder_type="protein" if binder_type == "antibody" else binder_type,
        binder_msa=_binder_msa_for(binder_sequence),
        protein_id=protein_ids,
        protein_seq=processed_target_seqs,
        protein_msa=protein_msas,
        template_path=template_paths,
        template_chain_id=template_chain_ids,
        output_dir=output_path,
        ligand_id=ligand_ids,
        ligand_smiles=ligand_smiles,
        ligand_ccd=ligand_ccd,
        nucleic_type=nucleic_types,
        nucleic_id=nucleic_ids,
        nucleic_seq=nucleic_seqs,
        percent_X=percent_X,
        model_seed=seed,
    )

    fold_input = Input.from_json(json_str)
    fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)
    
    batch_name = f"batch-{batch_id}_" if batch_id is not None else ""
    iteration_name = f"iteration-{iteration}" if iteration is not None else ""
    iter_base = os.path.join(output_path, "0_protein_hunter_design")
    filename = f"design_{batch_name}{iteration_name}/cycle-0"
    cif_filename = f"design_{batch_name}{iteration_name}/cycle-0.cif"
    pdb_filename = f"{iter_base}/design_{batch_name}{iteration_name}/cycle-0.pdb"
    Init_pdb = f"{iter_base}/design_{batch_name}{iteration_name}/cycle-0.pdb"
    os.makedirs(f"{iter_base}/design_{batch_name}{iteration_name}", exist_ok=True)
    
    # Create unified output directories for high quality designs
    output_dirs = create_output_directories(output_path)
    
    # Get unified CSV path for high quality designs
    high_quality_csv_path = get_csv_path(output_path)
    
    # Negative helix bias applies to the cycle-0 hallucination only; every
    # refold below leaves kill_helix_scale at its 0.0 default (exact no-op),
    # matching boltz_ph/pipeline.py where later cycles pass the feature False.
    kill_helix_scale = (
        args.negative_helix_constant
        if getattr(args, "randomly_kill_helix_feature", False) else 0.0
    )
    if kill_helix_scale:
        print(f"[kill-helix] cycle-0 negative helix bias active "
              f"(c={kill_helix_scale}, binder chain {binder_chain})")

    all_inference_results = predict_structure(
        fold_input=fold_input,
        model_runner=predictor,
        buckets=tuple(int(bucket) for bucket in buckets),
        conformer_max_iterations=conformer_max_iterations,
        print_all_paired_species=False,
        kill_helix_scale=kill_helix_scale,
    )

    write_outputs(
        all_inference_results,
        output_dir=iter_base,
        name=filename)

    cif_to_pdb(f"{iter_base}/{cif_filename}",
               f"{pdb_filename}",
               remove_cif=delete_cif_files)

    design_metrics = []
    for cycle in range(num_cycles):
        mpnn_output_name = pdb_filename.replace('.pdb', '.npz') if save_mpnn_output else None
        
        # Calculate temperature schedule (handle single-cycle case)
        temperature = temperature_start if num_cycles <= 1 else (
            temperature_start - (cycle / (num_cycles - 1)) * (temperature_start - temperature_end)
        )
        
        mpnn_bias = calculate_bias_schedule(bias_start,  bias_end, cycle, num_cycles) if bias_start!="" else ""

        if binder_type in ("dna", "rna"):
            print("Fixing nucleic acid residues in pdb file")
            with open(pdb_filename, "r") as f:
                lines = f.readlines()

            with open(pdb_filename, "w") as f:
                for line in lines:
                    if line.startswith(("ATOM", "HETATM")):
                        resname = line[17:20].strip()
                        if resname == "N":      # unknown nucleic acid
                            line = line[:17] + "  A" + line[20:]
                        elif resname == "DN":
                            line = line[:17] + " DA" + line[20:]
                    f.write(line)

            print("Fixed in place:", pdb_filename)

        # Antibody mode: fix framework residues, redesign only CDRs
        mpnn_extra_args = {}
        if binder_type == "antibody":
            from utils.antibody_utils import extract_cdrs_from_antibody, framework_fixed_positions
            from Bio.SeqUtils import seq1
            # Extract current binder sequence from ATOM records
            seen = {}
            with open(pdb_filename) as f:
                for line in f:
                    if line.startswith("ATOM") and line[21].strip() == binder_chain:
                        res_num = int(line[22:26])
                        aa3 = line[17:20].strip()
                        if res_num not in seen:
                            seen[res_num] = aa3
            binder_seq_for_cdr = "".join(seq1(aa) for aa in seen.values())
            if binder_seq_for_cdr:
                _, masked_seq, cdr_seqs, _ = extract_cdrs_from_antibody(binder_seq_for_cdr)
                fixed = framework_fixed_positions(masked_seq, binder_chain)
                if fixed:
                    mpnn_extra_args["--fixed_residues"] = " ".join(fixed)
                    print(f"[CDR redesign] Fixing {len(fixed)} framework residues; redesigning CDRs: "
                          + ", ".join(f"{k}={v}" for k, v in cdr_seqs.items()))

        print(f"Running {model_type} for {binder_chain} chain")
        # Fixed MPNN sampling seed=111 to match boltz_ph (LigandMPNN default).
        # This is the MPNN seed only; the AF3 structure-prediction seed (model_seed)
        # is unchanged and still varies per design.
        seqs, mpnn_output = designer.run(pdb_path=pdb_filename,
                                         model_type=model_type,
                                         chains_to_design=binder_chain,
                                         temperature=temperature,
                                         bias_AA=mpnn_bias,
                                         extra_args=mpnn_extra_args if mpnn_extra_args else None,
                                         seed=111,
                                         num_samples=num_mpnn_samples)
        # Process sequences based on binder type
        if binder_type == "dna":
            # For DNA, translate from lowercase to uppercase nucleotides
            seqs = [seq.translate(str.maketrans("acgtx", "ACGTN")) for seq in seqs]
        elif binder_type == "rna":
            # For RNA, translate from lowercase to uppercase nucleotides
            seqs = [seq.split("/")[0].translate(str.maketrans("bdhuy", "ACGUN")) for seq in seqs]
        elif binder_type in ("protein", "antibody"):
            # For protein/antibody, extract sequence before colon
            seqs = [seq.split(":")[0] for seq in seqs]
        sample_metrics = []

        for seq_idx, seq in enumerate(seqs):
            cycle_start = time.time()
        
            selection_metric = select_metric(selection_metrics, metric_probs=selection_metric_probabilities) if ((protein_msa!='') | (protein_seq!='') | any(template_paths)) or ligand_ccd != [] or ligand_smiles != [] or nucleic_seqs != [] else 'pAE_min'

            sample_path = f"{iter_base}/design_{batch_name}{iteration_name}cycle-{cycle}_mpnn_samples"
            os.makedirs(sample_path, exist_ok=True)
            sample_name = f"sample_{seq_idx}"

            # Pre-filter before expensive inference: skip any sequence with a
            # run of 6+ consecutive identical residues (poly-X repeat artifact).
            if binder_type == "protein" and re.search(r'(.)\1{5}', seq):
                print(f"Skipping inference: homo-repeat detected in sequence")
                continue

            mpnn_logits = 0
            mpnn_score = 0
            mpnn_logits = None

            # Pass ligand/nucleic acid parameters through as needed for design cycles as well:
            json_str = build_data_dictionary(
                design_protein_length=design_protein_length,
                binder_type="protein" if binder_type == "antibody" else binder_type,
                binder_sequence=seq,
                binder_msa=_binder_msa_for(seq),
                binder_chain=binder_chain,
                protein_id=protein_ids,
                protein_seq=processed_target_seqs,
                protein_msa=protein_msas,
                template_path=template_paths,
                template_chain_id=template_chain_ids,
                output_dir=output_path,
                ligand_id=ligand_ids,
                ligand_smiles=ligand_smiles,
                ligand_ccd=ligand_ccd,
                nucleic_type=nucleic_types,
                nucleic_id=nucleic_ids,
                nucleic_seq=nucleic_seqs,
                model_seed=seed,
            )

            fold_input = Input.from_json(json_str)
            fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)
            
            all_inference_results = predict_structure(
                fold_input=fold_input,
                model_runner=predictor,
                buckets=tuple(int(bucket) for bucket in buckets),
                conformer_max_iterations=conformer_max_iterations,
                print_all_paired_species=False,
            )
            inference_results = all_inference_results[0].inference_results[0]
            
            write_outputs(
                all_inference_results,
                output_dir=sample_path,
                name=sample_name)

            cif_to_pdb(f"{sample_path}/{sample_name}.cif", 
                       f"{sample_path}/{sample_name}.pdb", 
                       remove_cif=delete_cif_files)
            
            identifier_dict = {'batch_id':batch_id if batch_id is not None else np.nan,
                               'iteration':iteration if iteration is not None else np.nan,
                               'cycle':cycle+1, 
                               'seed':seed,
                               'mpnn_sample_idx':seq_idx,
                               'binder_seq':seq,
                               'sample_pdb_name':f"{sample_path}/{sample_name}.pdb",
                               'mpnn_aa_bias':mpnn_bias,
                               'mpnn_temperature':temperature,
                               'selection_metric':selection_metric,
                               'mpnn_score':mpnn_score}


            chain_b_items = list(processed_target_seqs) + list(ligand_ccd) + list(ligand_smiles) + list(nucleic_seqs)
            # Remove empty string elements
            chain_b_items = [s for s in chain_b_items if s]
            chain_b_seq = ":".join(chain_b_items)
            
            metrics = get_metrics(results=inference_results,
                                  chain_a_seq=seq,
                                  chain_b_seq=chain_b_seq,
                                  mpnn_logits=mpnn_logits,
                                  identifier_dict=identifier_dict, 
                                  pdb_file=f"{sample_path}/{sample_name}.pdb" if include_rosetta_metrics and ((protein_msa!='') | (protein_seq!='') | any(template_paths)) else None,
                                  include_per_residue_perplexity=include_per_residue_perplexity)
            # Print key metrics summary (clean format)
            if binder_type == "protein" and  (nucleic_seqs  == [] or nucleic_seqs == None):
                rmsd_result = align_and_calculate_rmsd(
                                pdb1_path=Init_pdb,
                                pdb2_path=f"{sample_path}/{sample_name}.pdb",
                                align_chain='B' if len(processed_target_seqs) > 0 else 'A',
                                rmsd_chain='A',
                                backbone_only=True
                            )
                            
                rmsd_data = {'ChainA_backbone_RMSD':rmsd_result['aligned_rmsd'],
                            'ChainA_Ca_RMSD':rmsd_result['ca_rmsd'],
                            'ChainB_alignment_RMSD':rmsd_result['align_chain_rmsd']}
                
                metrics = metrics | rmsd_data
            
            metrics['cycle_duration'] = time.time() - cycle_start

            # Calculate alanine percentage for filtering (only for protein binders)
            if binder_type == "protein":
                alanine_count = seq.count("A")
                alanine_percentage = alanine_count / len(seq) if len(seq) > 0 else 0.0
                metrics['alanine_count'] = alanine_count
                metrics['alanine_percentage'] = alanine_percentage
            else:
                alanine_percentage = 0.0  # No filter for non-protein binders
                metrics['alanine_count'] = 0
                metrics['alanine_percentage'] = 0.0

            # Pre-initialize apo metrics so all rows have consistent columns.
            # These are filled in later (below) only for high-quality structures;
            # without this, adding them post-append mutates the already-stored dict
            # reference and causes ragged column counts in the summary CSV.
            metrics['apo_plddt'] = None
            metrics['apo_rmsd'] = None

            sample_metrics.append(metrics)
            
            # Skip saving if alanine percentage is too high (for protein binders)
            if binder_type == "protein" and alanine_percentage > max_alanine_percentage:
                print(f"Skipping save: alanine percentage too high ({alanine_percentage:.1%} > {max_alanine_percentage:.1%})")
                continue
            
            # Determine if this is a high-quality structure.
            # pLDDT is always required; the second gate is driven by selection_metric.
            # The number of targets determines how the ipsae check is performed.
            is_high_quality = False
            high_iptm_plddt_ipsae_pdb_name = None

            _ipsae_like_metrics = {'ipsae_min', 'ipsae_max', 'ipsae_mean', 'max_ipsae_min'}
            plddt_passes = 'plddt' in metrics and norm_plddt(metrics['plddt']) > high_plddt_threshold

            def _selection_metric_passes():
                """Check whether the active selection_metric clears its threshold."""
                if selection_metric in _ipsae_like_metrics:
                    if 'ipsae_min' in metrics:
                        return metrics['ipsae_min'] > high_ipsae_threshold
                    # Homotrimer / multi-chain: check any per-chain ipsae_min_A* key
                    per_chain = [v for k, v in metrics.items() if k.startswith('ipsae_min_A')]
                    return bool(per_chain) and any(v > high_ipsae_threshold for v in per_chain)
                elif selection_metric in higher_is_better_metrics:
                    return selection_metric in metrics and metrics[selection_metric] > high_iptm_threshold
                elif selection_metric in lower_is_better_metrics:
                    return selection_metric in metrics and metrics[selection_metric] < high_ipsae_threshold
                else:
                    # Fallback: iptm
                    return 'iptm' in metrics and metrics['iptm'] > high_iptm_threshold

            if len(total_target_ids) == 1:
                if plddt_passes and _selection_metric_passes():
                    is_high_quality = True
                else:
                    _sel_val = metrics.get(selection_metric)
                    if _sel_val is None and selection_metric in _ipsae_like_metrics:
                        per_chain = {k: v for k, v in metrics.items() if k.startswith('ipsae_min_A')}
                        _sel_str = str({k: f"{v:.3f}" for k, v in per_chain.items()}) if per_chain else "N/A"
                    else:
                        _sel_str = f"{_sel_val:.3f}" if _sel_val is not None else "N/A"
                    print(f"Not high quality: pLDDT: {metrics['plddt']:.3f}, {selection_metric}: {_sel_str}")

            elif len(total_target_ids) > 1:
                # Collect per-target ipsae values (used when selection_metric is ipsae-like)
                ipsae_values = []
                for pid in total_target_ids:
                    key = f'ipsae_min_A{pid}'
                    if key in metrics:
                        ipsae_values.append(metrics[key])
                if not ipsae_values and 'ipsae_min' in metrics:
                    ipsae_values = [metrics['ipsae_min']]

                if selection_metric in _ipsae_like_metrics:
                    # For ipsae-like metrics: any per-target ipsae must exceed threshold
                    any_ipsae_high = any(v > high_ipsae_threshold for v in ipsae_values)
                    if plddt_passes and any_ipsae_high:
                        is_high_quality = True
                    else:
                        print(f"Not high quality: pLDDT: {metrics['plddt']:.3f}, iPSAE values: {[float(v) for v in ipsae_values]}")
                else:
                    # For non-ipsae metrics: check plddt + selection_metric directly
                    if plddt_passes and _selection_metric_passes():
                        is_high_quality = True
                    else:
                        _sel_val = metrics.get(selection_metric)
                        _sel_str = f"{_sel_val:.3f}" if _sel_val is not None else "N/A"
                        print(f"Not high quality: pLDDT: {metrics['plddt']:.3f}, {selection_metric}: {_sel_str}")

            else:
                # No targets — no ipsae to check; use plddt + selection_metric
                if plddt_passes and _selection_metric_passes():
                    is_high_quality = True
                else:
                    _sel_val = metrics.get(selection_metric)
                    _sel_str = f"{_sel_val:.3f}" if _sel_val is not None else "N/A"
                    print(f"Not high quality: pLDDT: {metrics['plddt']:.3f}, {selection_metric}: {_sel_str}")

            if is_high_quality:
                # Generate unified filename
                ipsae_val = metrics.get('ipsae_min', 0.0)
                per_target_ipsae = [v for k, v in metrics.items() if k.startswith('ipsae_min_A')]
                if per_target_ipsae:
                    ipsae_val = max(per_target_ipsae)
                jobname = f"af3_batch{batch_id}" if batch_id is not None else "af3"
                structure_filename = generate_structure_filename(
                    jobname=jobname,
                    run_id=iteration if iteration is not None else 0,
                    cycle=cycle + 1,
                    mpnn_idx=seq_idx,
                    seed=seed,
                    iptm=metrics.get('iptm', 0.0),
                    ipsae=ipsae_val,
                    extension="pdb"
                )
                high_iptm_plddt_ipsae_pdb_name = os.path.join(output_dirs["structure_dir"], structure_filename)
                if selection_metric in _ipsae_like_metrics and metrics.get(selection_metric) is None:
                    per_chain = {k: v for k, v in metrics.items() if k.startswith('ipsae_min_A')}
                    _sel_str = str({k: f"{v:.3f}" for k, v in per_chain.items()}) if per_chain else "N/A"
                else:
                    _sel_val = metrics.get(selection_metric)
                    _sel_str = f"{_sel_val:.3f}" if _sel_val is not None else "N/A"
                print(f"High quality structure found ({selection_metric}: {_sel_str}, pLDDT: {metrics['plddt']:.3f})")

            # Compute apo_metrics for all high-quality protein binders
            if is_high_quality and binder_type == "protein":
                apo_json_str = build_data_dictionary(
                            design_protein_length=design_protein_length,
                            binder_type=binder_type,
                            binder_sequence=seq,
                            binder_chain=binder_chain,
                            ligand_id=ligand_ids,
                            ligand_smiles=ligand_smiles,
                            ligand_ccd=ligand_ccd,
                            nucleic_type=nucleic_types,
                            nucleic_id=nucleic_ids,
                            nucleic_seq=nucleic_seqs,
                            model_seed=seed)
                apo_fold_input = Input.from_json(apo_json_str)
                apo_fold_input = pipeline.DataPipeline(data_pipeline_config).process(apo_fold_input)
                apo_all_inference_results = predict_structure(
                    fold_input=apo_fold_input,
                    model_runner=predictor,
                    buckets=tuple(int(bucket) for bucket in buckets),
                    conformer_max_iterations=conformer_max_iterations,
                    print_all_paired_species=False,
                )
                apo_inference_results = apo_all_inference_results[0].inference_results[0]
                apo_sample_name = f"apo_sample_{seq_idx}"
                write_outputs(
                    apo_all_inference_results,
                    output_dir=sample_path,
                    name=apo_sample_name)
                    
                cif_to_pdb(f"{sample_path}/{apo_sample_name}.cif", 
                f"{sample_path}/{apo_sample_name}.pdb", 
                remove_cif=delete_cif_files)

                apo_metrics = get_metrics(results=apo_inference_results,
                                        chain_a_seq=seq,
                                        mpnn_logits=mpnn_logits,
                                        identifier_dict=identifier_dict, 
                                        pdb_file=f"{sample_path}/{apo_sample_name}.pdb" if include_rosetta_metrics and ((protein_msa!='') | (protein_seq!='') | any(template_paths)) else None,
                                        include_per_residue_perplexity=include_per_residue_perplexity)

                rmsd_result = align_and_calculate_rmsd(
                            pdb1_path=f"{sample_path}/{sample_name}.pdb",
                            pdb2_path=f"{sample_path}/{apo_sample_name}.pdb",
                            align_chain='A',
                            rmsd_chain='A',
                            backbone_only=True
                        )
                
                # Add apo metrics to main metrics
                metrics['apo_plddt'] = apo_metrics['plddt']
                metrics['apo_rmsd'] = rmsd_result['aligned_rmsd']
                
                # Save if apo structure is stable and similar
                if rmsd_result['aligned_rmsd'] < 2.5 and norm_plddt(apo_metrics['plddt']) > high_plddt_threshold:
                    shutil.copyfile(f"{sample_path}/{sample_name}.pdb", high_iptm_plddt_ipsae_pdb_name)
                    print(f"Structure saved: {high_iptm_plddt_ipsae_pdb_name}")
                    
                    # Build unified metrics dictionary
                    jobname = f"af3_batch{batch_id}" if batch_id is not None else "af3"
                    # Determine target info
                    target_seq_str = ":".join(processed_target_seqs) if processed_target_seqs else None
                    target_type_str = "protein" if processed_target_seqs else ("ligand" if (ligand_smiles or ligand_ccd) else ("nucleic" if nucleic_seqs else None))
                    ligand_smiles_str = ":".join([s for s in ligand_smiles if s]) if ligand_smiles else None
                    ligand_ccd_str = ":".join([s for s in ligand_ccd if s]) if ligand_ccd else None
                    nucleic_seq_str = ":".join([s for s in nucleic_seqs if s]) if nucleic_seqs else None
                    nucleic_type_str = ":".join([t for t in nucleic_types if t]) if nucleic_seqs else None
                    
                    unified_metrics = create_metrics_dict(
                        jobname=jobname,
                        run_id=iteration if iteration is not None else 0,
                        cycle=cycle + 1,
                        seed=seed,
                        mpnn_sample_idx=seq_idx,
                        binder_seq=seq,
                        # Target info for automatic validation
                        target_seq=target_seq_str,
                        target_type=target_type_str,
                        ligand_smiles=ligand_smiles_str,
                        ligand_ccd=ligand_ccd_str,
                        nucleic_seq=nucleic_seq_str,
                        nucleic_type=nucleic_type_str,
                        # Paths and metrics
                        structure_path=high_iptm_plddt_ipsae_pdb_name,
                        iptm=metrics.get('iptm'),
                        ipsae=metrics.get('ipsae_min') or (max([v for k, v in metrics.items() if k.startswith('ipsae_min_A')], default=None)),
                        binder_plddt=norm_plddt(metrics.get('plddt')),
                        complex_plddt=norm_plddt(metrics.get('complex_plddt', metrics.get('plddt'))),
                        apo_plddt=norm_plddt(apo_metrics.get('plddt')),
                        ptm=metrics.get('ptm'),
                        mpnn_temperature=temperature,
                        mpnn_aa_bias=mpnn_bias,
                        mpnn_model_type=model_type,
                        alanine_count=metrics.get('alanine_count'),
                        selection_metric=selection_metric,
                        apo_rmsd=rmsd_result['aligned_rmsd'],
                        # Add additional AF3-specific metrics
                        interface_dG=metrics.get('interface_dG'),
                        interface_sc=metrics.get('interface_sc'),
                        ipsae_max=metrics.get('ipsae_max') or (max([v for k, v in metrics.items() if k.startswith('ipsae_max_A')], default=None)),
                        ipsae_mean=metrics.get('ipsae_mean') or (max([v for k, v in metrics.items() if k.startswith('ipsae_mean_A')], default=None)),
                    )
                    save_to_csv(unified_metrics, high_quality_csv_path)
                else:
                    print(f"Not saving structure: apo pLDDT: {apo_metrics['plddt']:.3f}, RMSD: {rmsd_result['aligned_rmsd']:.3f}")
            
            elif is_high_quality:
                # Non-protein binders - save directly without apo check
                shutil.copyfile(f"{sample_path}/{sample_name}.pdb", high_iptm_plddt_ipsae_pdb_name)
                print(f"Structure saved: {high_iptm_plddt_ipsae_pdb_name}")
                
                # Build unified metrics dictionary
                jobname = f"af3_batch{batch_id}" if batch_id is not None else "af3"
                # Determine target info
                target_seq_str = ":".join(processed_target_seqs) if processed_target_seqs else None
                target_type_str = "protein" if processed_target_seqs else ("ligand" if (ligand_smiles or ligand_ccd) else ("nucleic" if nucleic_seqs else None))
                ligand_smiles_str = ":".join([s for s in ligand_smiles if s]) if ligand_smiles else None
                ligand_ccd_str = ":".join([s for s in ligand_ccd if s]) if ligand_ccd else None
                nucleic_seq_str = ":".join([s for s in nucleic_seqs if s]) if nucleic_seqs else None
                nucleic_type_str = ":".join([t for t in nucleic_types if t]) if nucleic_seqs else None
                
                unified_metrics = create_metrics_dict(
                    jobname=jobname,
                    run_id=iteration if iteration is not None else 0,
                    cycle=cycle + 1,
                    seed=seed,
                    mpnn_sample_idx=seq_idx,
                    binder_seq=seq,
                    # Target info for automatic validation
                    target_seq=target_seq_str,
                    target_type=target_type_str,
                    ligand_smiles=ligand_smiles_str,
                    ligand_ccd=ligand_ccd_str,
                    nucleic_seq=nucleic_seq_str,
                    nucleic_type=nucleic_type_str,
                    # Paths and metrics
                    structure_path=high_iptm_plddt_ipsae_pdb_name,
                    iptm=metrics.get('iptm'),
                    ipsae=metrics.get('ipsae_min') or (max([v for k, v in metrics.items() if k.startswith('ipsae_min_A')], default=None)),
                    binder_plddt=norm_plddt(metrics.get('plddt')),
                    complex_plddt=norm_plddt(metrics.get('complex_plddt', metrics.get('plddt'))),
                    ptm=metrics.get('ptm'),
                    mpnn_temperature=temperature,
                    mpnn_aa_bias=mpnn_bias,
                    mpnn_model_type=model_type,
                    alanine_count=metrics.get('alanine_count'),
                    selection_metric=selection_metric,
                    # Add additional AF3-specific metrics
                    interface_dG=metrics.get('interface_dG'),
                    interface_sc=metrics.get('interface_sc'),
                    ipsae_max=metrics.get('ipsae_max') or (max([v for k, v in metrics.items() if k.startswith('ipsae_max_A')], default=None)),
                    ipsae_mean=metrics.get('ipsae_mean') or (max([v for k, v in metrics.items() if k.startswith('ipsae_mean_A')], default=None)),
                )
                save_to_csv(unified_metrics, high_quality_csv_path)

            
        sample_metrics = pd.DataFrame(sample_metrics)
        if sample_metrics.empty:
            print(f"  [WARN] all MPNN samples skipped for cycle {cycle + 1} "
                  f"(homo-repeat or high alanine); keeping current design and moving to next cycle")
            continue
        sample_metrics['selected'] = False

        if (len(total_target_ids) > 1 or 'ipsae_min' not in sample_metrics.columns) and selection_metric == 'ipsae_min':
            ipsae_cols = [f'ipsae_min_A{pid}' for pid in total_target_ids if f'ipsae_min_A{pid}' in sample_metrics.columns]
            if not ipsae_cols:
                # Homotrimer / chain-letter mismatch: AF3 assigned extra chain IDs beyond total_target_ids
                ipsae_cols = [c for c in sample_metrics.columns if c.startswith('ipsae_min_A')]
            if ipsae_cols:
                sample_metrics['max_ipsae_min'] = sample_metrics[ipsae_cols].max(axis=1)
                selection_metric = 'max_ipsae_min'
                print(f"Highest {selection_metric}: {sample_metrics[selection_metric].max()}")
            elif 'ipsae_min' in sample_metrics.columns:
                # Fall back to global ipsae_min
                print(f"Using global ipsae_min for selection (per-target metrics not available)")

        is_ascending = selection_metric in lower_is_better_metrics

        # Fallback for unknown metrics
        sort_col = selection_metric
        if selection_metric not in higher_is_better_metrics and selection_metric not in lower_is_better_metrics:
            sort_col = 'AB_ipAE_min'
            is_ascending = True
        elif selection_metric in higher_is_better_metrics:
            is_ascending = False

        if sort_col not in sample_metrics.columns:
            fallback = 'plddt' if 'plddt' in sample_metrics.columns else sample_metrics.columns[0]
            print(f"Warning: sort column '{sort_col}' not found; falling back to '{fallback}'")
            sort_col = fallback
            is_ascending = False

        low_ala = sample_metrics[sample_metrics['alanine_percentage'] <= max_alanine_percentage]
        pool = low_ala if not low_ala.empty else sample_metrics
        pool = pool.sort_values(by=sort_col, ascending=is_ascending)
        best_idx = pool.index[0]
        sample_metrics.loc[best_idx, 'selected'] = True
        best_design = sample_metrics.loc[best_idx, 'sample_pdb_name']
        pdb_filename = f"{iter_base}/design_{batch_name}{iteration_name}/cycle-{cycle+1}-sample-{seq_idx}.pdb"
        shutil.copyfile(best_design, pdb_filename)
        
        design_metrics.append(sample_metrics)

        shutil.rmtree(sample_path)

    del all_inference_results
    if not design_metrics:
        # Every MPNN sample in every cycle was rejected (homo-repeat / high
        # alanine), so nothing was scored. Return an empty frame instead of
        # letting pd.concat([]) abort the whole campaign on one dead design.
        print(f"  [WARN] design produced no scored samples in any cycle; skipping")
        return pd.DataFrame()
    result = pd.concat(design_metrics)
    # Drop the internal helper column used only for within-cycle selection;
    # it is added conditionally and would produce unnamed/ragged columns in the CSV.
    result = result.drop(columns=['max_ipsae_min'], errors='ignore')
    return result


def _warmup_xla_cache(predictor, args, data_pipeline_config):
    """Pre-compile XLA kernels for every bucket size the campaign will use.

    AF3 pads inputs to the nearest bucket size and JIT-compiles one kernel per
    unique bucket.  Running a dummy prediction per bucket upfront means the
    design loop never stalls mid-campaign waiting for compilation.
    """
    import tempfile

    bucket_sizes = sorted(int(b) for b in args.buckets)

    # Sum all target chain lengths
    target_seqs = [s.strip() for s in args.protein_seq.replace(':', ',').split(',')
                   if s.strip()] if getattr(args, 'protein_seq', '') else []
    target_len = sum(len(s) for s in target_seqs)

    # Find which buckets the binder-length range maps to
    needed_buckets: set[int] = set()
    for binder_len in range(args.min_protein_length, args.max_protein_length + 1):
        total = binder_len + target_len
        for b in bucket_sizes:
            if total <= b:
                needed_buckets.add(b)
                break
        else:
            needed_buckets.add(total)  # exceeds all defined buckets

    if not needed_buckets:
        return

    print(f"\n[XLA Warmup] Pre-compiling {len(needed_buckets)} bucket(s): {sorted(needed_buckets)}")
    print("[XLA Warmup] Dummy predictions run once so every design starts with compiled kernels.\n")

    protein_id = getattr(args, 'protein_id', '') or 'B'

    with tempfile.TemporaryDirectory() as tmpdir:
        for bucket in sorted(needed_buckets):
            # Pick smallest binder length that lands in this bucket
            warmup_binder_len = max(args.min_protein_length,
                                    min(args.max_protein_length, bucket - target_len - 1))

            json_str = build_data_dictionary(
                design_protein_length=warmup_binder_len,
                binder_chain=args.binder_chain,
                binder_sequence='A' * warmup_binder_len,
                protein_seq=args.protein_seq,
                protein_id=protein_id,
                output_dir=tmpdir,
            )
            fold_input = Input.from_json(json_str)
            fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)

            t0 = time.time()
            try:
                predict_structure(
                    fold_input=fold_input,
                    model_runner=predictor,
                    buckets=tuple(bucket_sizes),
                    conformer_max_iterations=None,
                    print_all_paired_species=False,
                )
                print(f"[XLA Warmup] bucket={bucket}: {time.time() - t0:.1f}s compiled ✓")
            except Exception as e:
                print(f"[XLA Warmup] bucket={bucket}: skipped ({e})")

    print("[XLA Warmup] Done — design loop will run at inference speed.\n")


def main():
    """Main execution function for Protein Hunter."""
    args = parse_arguments()
    if args.binder_type in ("protein", "antibody"):
        # force_cpu=True: AF3/JAX holds most GPU mem; LigandMPNN runs on CPU (fast enough for small proteins)
        designer = LigandMPNNWrapper("./LigandMPNN/run.py", force_cpu=True)
    elif args.binder_type in ("dna", "rna"):
        designer = NAMPNNWrapper("./NAMPNN/inference/run.py")
    else:
        raise ValueError(f"Invalid binder type: {args.binder_type}")
    
    max_template_date = datetime.date.fromisoformat(args.max_template_date)
    data_pipeline_config = pipeline.DataPipelineConfig(
        jackhmmer_binary_path=args.jackhmmer_binary_path,
        nhmmer_binary_path=args.nhmmer_binary_path,
        hmmalign_binary_path=args.hmmalign_binary_path,
        hmmsearch_binary_path=args.hmmsearch_binary_path,
        hmmbuild_binary_path=args.hmmbuild_binary_path,
        small_bfd_database_path=args.small_bfd_database_path,
        mgnify_database_path=args.mgnify_database_path,
        uniprot_cluster_annot_database_path=args.uniprot_cluster_annot_database_path,
        uniref90_database_path=args.uniref90_database_path,
        ntrna_database_path=args.ntrna_database_path,
        rfam_database_path=args.rfam_database_path,
        rna_central_database_path=args.rna_central_database_path,
        pdb_database_path=args.pdb_database_path,
        seqres_database_path=args.seqres_database_path,
        jackhmmer_n_cpu=args.jackhmmer_n_cpu,
        nhmmer_n_cpu=args.nhmmer_n_cpu,
        max_template_date=max_template_date,
    )

    # Get JAX device
    gpu_devices = jax.devices('gpu')
    if gpu_devices and args.gpu_device < len(gpu_devices):
        jax_device = gpu_devices[args.gpu_device]
    else:
        jax_device = jax.devices('cpu')[0]
        print(f"Warning: GPU {args.gpu_device} not available, AF3 will use CPU for JAX")

    predictor = ModelRunner(
        config=make_model_config(
            flash_attention_implementation=args.flash_attention_implementation,
            num_diffusion_samples=args.num_diffusion_samples,
            num_recycles=args.num_recycles,
            return_embeddings=args.save_embeddings,
            randomly_kill_helix_feature=args.randomly_kill_helix_feature,
            # AF3 numbers chains from 1 in JSON order; the binder is written first.
            binder_asym_id=(ord(args.binder_chain.strip().upper()[0]) - ord('A') + 1),
        ),
        device=jax_device,
        model_dir=pathlib.Path(args.model_dir),
    )

    if not args.skip_xla_warmup:
        _warmup_xla_cache(predictor, args, data_pipeline_config)

    # Use summary_all_runs.csv for consistency with Boltz and Chai pipelines
    csv_path = f'{args.output_dir}/summary_all_runs.csv'

    # Generate MSAs if protein_msa is "mmseqs" (not already a path to .a3m file)
    if args.protein_msa != '' and args.protein_msa.lower() == 'mmseqs':
        msa_dir = pathlib.Path(args.output_dir) / "msas"
        msa_dir.mkdir(parents=True, exist_ok=True)
        
        # Handle multiple targets: split by colon or comma
        def make_list(param):
            if isinstance(param, list):
                return param
            if not param:
                return []
            if isinstance(param, str) and (',' in param or ':' in param):
                param = param.replace(':', ',')
                return [item.strip() for item in param.split(',') if item.strip()]
            return [param]
        
        protein_ids = make_list(args.protein_id)
        protein_seqs = make_list(args.protein_seq)
        
        # Auto-generate protein_ids if not provided
        if not protein_ids or protein_ids == ['']:
            all_chain_ids = [c for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ" if c != args.binder_chain]
            protein_ids = all_chain_ids[:len(protein_seqs)]
        
        # Generate MSA for each target
        msa_paths = []
        for i, (chain_id, seq) in enumerate(zip(protein_ids, protein_seqs)):
            if seq:  # Only generate MSA if sequence is provided
                msa_path = process_msa(chain_id, seq, msa_dir)
                msa_paths.append(str(pathlib.Path(msa_path).resolve()))
                print(f"Processed MSA for target {chain_id}: {msa_path}")
        
        # Join MSA paths with comma for passing to run_design_cycles
        args.protein_msa = ','.join(msa_paths) if msa_paths else ''
        print(f"All MSAs: {args.protein_msa}")

    # --min/max_protein_length default to 100/150, sized for a protein binder.
    # Applied unchanged to dna/rna it builds a 100-150 nt aptamer; real ones are
    # ~20-80. Only override when the user left both at the protein defaults.
    if args.binder_type in ("dna", "rna") and (
            args.min_protein_length, args.max_protein_length) == (100, 150):
        args.min_protein_length, args.max_protein_length = 20, 30
        print(f"[nucleic] binder length 100-150 -> 20-30 nt for {args.binder_type}; "
              "pass --min/max_protein_length to override")

    # Resolve percent_X range: min/max take precedence over --percent-X
    _min_pX = args.min_percent_X
    _max_pX = args.max_percent_X
    if _min_pX is None and _max_pX is None:
        # fall back to --percent-X (or default 100)
        _min_pX = args.percent_X if args.percent_X is not None else 70.0
        _max_pX = _min_pX

    _wrote_header = False
    for design_id in range(args.num_designs):
        design_protein_length = np.random.randint(low=args.min_protein_length, high=args.max_protein_length + 1)
        percent_X = float(np.random.uniform(_min_pX, _max_pX)) if _min_pX != _max_pX else _min_pX
        print(f"Design {design_id}: protein_length={design_protein_length}, percent_X={percent_X:.1f}")
        design_metrics = run_design_cycles(
                predictor=predictor,
                designer=designer,
                data_pipeline_config=data_pipeline_config,
                args=args,
                output_path=args.output_dir,
                batch_id=args.batch_id,
                iteration=design_id,
                num_cycles=args.num_cycles,
                binder_chain=args.binder_chain,
                binder_sequence=args.binder_sequence,
                design_protein_length=design_protein_length,
                protein_id=args.protein_id,
                protein_seq=args.protein_seq,
                protein_msa=args.protein_msa,
                template_path=args.template_path,
                template_chain_id=args.template_chain_id,
                seed=np.random.randint(low=1, high=1_000_000),
                # Predictor
                buckets=args.buckets,
                conformer_max_iterations=args.conformer_max_iterations,
                # Sequence design
                save_mpnn_output=args.save_mpnn_output,
                num_mpnn_samples=args.num_mpnn_samples,
                model_type=(
                    args.mpnn_type if args.mpnn_type != "auto"
                    else "na_mpnn" if args.binder_type == "dna" or args.binder_type == "rna"
                    else "ligand_mpnn" if args.ligand_smiles or args.ligand_ccd or args.nucleic_seq
                    # antibody -> abmpnn, matching boltz_ph/pipeline.py and
                    # esmfold2_ph/pipeline.py. 'auto' used to hand CDR redesign to
                    # soluble_mpnn, so af3 was the only backend designing antibody
                    # loops with a generic soluble-protein prior.
                    else "abmpnn" if args.binder_type == "antibody"
                    else "soluble_mpnn"
                ),
                temperature_start=args.temperature_start,
                temperature_end=args.temperature_end,
                bias_start=args.bias_start,
                bias_end=args.bias_end,
                delete_cif_files=args.delete_cif_files,
                # Design metrics
                include_per_residue_perplexity=args.include_per_residue_perplexity,
                selection_metrics=args.selection_metric,
                selection_metric_probabilities=args.selection_metric_probability,
                include_rosetta_metrics=args.include_rosetta_metrics,
                binder_type=args.binder_type,
                high_iptm_threshold=args.high_iptm_threshold,
                high_plddt_threshold=args.high_plddt_threshold,
                high_ipsae_threshold=args.high_ipsae_threshold,
                percent_X=percent_X,
                max_alanine_percentage=args.max_alanine_percentage
            )

        if design_metrics.empty:
            # skipped design (see the WARN above) - nothing to append
            continue
        # header on the first design that actually WRITES, not design_id 0 --
        # design 0 can be skipped, which would leave the CSV headerless.
        design_metrics.to_csv(csv_path, mode='a', header=not _wrote_header, index=False)
        _wrote_header = True

    if getattr(args, 'validate_with', 'none') != 'none':
        _run_validation(args)


def _run_validation(args):
    """Call the unified validation module after AF3 design."""
    import subprocess as _sp
    validation_script = pathlib.Path(root_dir) / 'validation' / 'run_validation.py'
    # Boltz/Chai validation needs the proteinhunter env (PyTorch-based).
    # AF3 runs in its own JAX env, so we use proteinhunter python for non-af3 modes.
    _proteinhunter_py = str(pathlib.Path.home() / '.conda' / 'envs' / 'proteinhunter' / 'bin' / 'python')
    _af2_py = os.environ.get('AF2_PYTHON', '/home/jupyter-yehlin/localcolabfold/colabfold-conda/bin/python')
    python = _af2_py if args.validate_with == 'af2' else (
        os.environ.get('PROTEINHUNTER_PYTHON', _proteinhunter_py)
    )
    cmd = [
        python, str(validation_script),
        '--mode',              args.validate_with,
        '--design-model',      'af3',
        '--design-output-dir', args.output_dir,
        '--output-dir',        args.output_dir,
        '--device',            f'cuda:{args.gpu_device}',
        '--iptm-threshold',    str(args.high_iptm_threshold),
        '--plddt-threshold',   str(args.high_plddt_threshold),
    ]
    cmd += ['--binder-type', args.binder_type]
    _msa = getattr(args, 'protein_msa', '')
    if _msa:
        if _msa.lower() == 'mmseqs':
            cmd.extend(['--msa-mode', 'mmseqs'])
        else:
            # args.protein_msa was already resolved to file path(s) during design
            first_msa = _msa.split(',')[0]
            if pathlib.Path(first_msa).exists():
                cmd.extend(['--msa-mode', first_msa])
            else:
                cmd.extend(['--msa-mode', 'mmseqs'])
    if getattr(args, 'template_path', ''):
        cmd.extend(['--template-path', args.template_path])
        if getattr(args, 'template_chain_id', ''):
            cmd.extend(['--template-cif-chain-id', args.template_chain_id])
    # Antibody designs: the binder chain is a real Ig framework with germline homologs,
    # so the validator must MSA it too. Scoring an antibody single-sequence collapses
    # iPTM (cAb-Lys3 measured 0.18 single-seq -> 0.83 with a binder MSA). Only sent to
    # validators that implement it.
    if getattr(args, 'binder_type', 'protein') == 'antibody' and \
            args.validate_with in ('af3', 'boltz'):
        cmd.append('--msa-binder')
    print(f"\n{'='*50}\nRunning {args.validate_with} validation...\n{'='*50}")
    _sp.run(cmd, check=True)


if __name__ == '__main__':
    main()