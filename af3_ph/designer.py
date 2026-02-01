#!/usr/bin/env -S /bin/sh -c '"/projects/peptides_bhardwaj_lab/ghrangel/alphafold3_cyclic/AF3PH.sh" "$0" "$@"'

import sys
import os
# Update this to include the 'src' folder
package_dir = os.path.expanduser("~/alphafold3/src")
sys.path.insert(0, package_dir)
script_dir = os.path.dirname(os.path.realpath(__file__))

from collections.abc import Callable, Sequence, Collection, Iterator, Mapping
import csv
import dataclasses
import datetime
import functools
import multiprocessing
import os
import pathlib
from pathlib import Path
import shutil
import string
import textwrap
import time
import typing
import json
import argparse
from typing import overload, Any, Final, TypeAlias, cast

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

# import torch

from LigandMPNN.wrapper import LigandMPNNWrapper
from NAMPNN.wrapper import NAMPNNWrapper
from pipeline import Input, make_model_config, ModelRunner, predict_structure, write_outputs
from metrics import get_metrics, mpnn_logit_perplexity, align_and_calculate_rmsd
from utils import target_sequence_from_msa, build_data_dictionary, calculate_bias_schedule, cif_to_pdb

from msa import process_msa

_HOME_DIR = pathlib.Path(os.environ.get('HOME'))
_DEFAULT_MODEL_DIR = _HOME_DIR / 'models'
_DEFAULT_DB_DIR = _HOME_DIR / 'public_databases'

higher_is_better_metrics = ['ipsae_max', 'ipsae_min', 'ipsae_mean', 'lis',
                            'complex_plddt', 'complex_iplddt', 'ptm',
                            'iptm', 'interface_sc', 'interface_packstat',
                            'averaged_ipAE_skewness', 'AB_ipAE_skewness', 
                            'BA_ipAE_skewness', 'mpnn_perplexity_skewness',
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
        '--model_dir',
        type=str,
        default=_DEFAULT_MODEL_DIR.as_posix(),
        help='Path to the model to use for inference.'
    )
    model_group.add_argument(
        "--mpnn-device",
        type=str,
        default="cuda:0",
        help="Device to use (cuda:0, cuda:1, or cpu)",
    )
    model_group.add_argument(
        "--mpnn-checkpoint",
        type=str,
        default=f"{script_dir}/LigandMPNN/model_params/proteinmpnn_v_48_002.pt",
        help="Path to the mpnn checkpoint",
    )
    model_group.add_argument(
        "--mpnn-type",
        type=str,
        default="protein_mpnn",
        help="Which mpnn model to use",
    )
    
    # Design mode and general settings
    design_group = parser.add_argument_group("Design Settings")
    
    design_group.add_argument(
        "--output-dir", type=str, default="./", help="Base directory for saving results"
    )
    design_group.add_argument(
        "--batch-id",
        type=int,
        default=None,
        help="Job array id for parallel processing",
    )
    design_group.add_argument(
        "--num-designs",
        type=int,
        default=1,
        help="Number of independent design runs to perform",
    )
    design_group.add_argument(
        "--num-cycles",
        type=int,
        default=5,
        help="Number of iterative design cycles per run",
    )
    design_group.add_argument(
        "--min-protein-length",
        type=int,
        default=100,
        help="Minimum length of the protein to design",
    )
    design_group.add_argument(
        "--max-protein-length",
        type=int,
        default=150,
        help="Maximum length of the protein to design",
    )
    design_group.add_argument(
        "--binder-chain",
        type=str,
        default="A",
        help="Chain ID for the designed binder protein",
    )
    design_group.add_argument(
        "--delete-cif-files",
        action="store_true",
        default=False,
        help="Remove cif files after converting to pdb",
    )
    design_group.add_argument(
        "--high-iptm-threshold",
        type=float,
        default=0.8,
        help="iPTM threshold for saving high-quality structures",
    )

    design_group.add_argument(
        "--high-plddt-threshold",
        type=float,
        default=0.8,
        help="pLDDT threshold for saving high-quality structures",
    )

    design_group.add_argument(
        "--high-ipsae-threshold",
        type=float,
        default=0.7,
        help="iPSAE threshold for saving high-quality structures",
    )
    design_group.add_argument(
        "--percent-X",
        type=float,
        default=100,
        help="Percentage of X residues in the binder sequence",
    )

    design_group.add_argument(
        "--binder-type",
        type=str,
        default="protein",
        help="Type of binder molecule - 'protein', 'dna', or 'rna'",
    )
    design_group.add_argument(
        "--binder-sequence",
        type=str,
        default="",
        help="Sequence of the binder molecule",
    )

    # Target protein parameters
    target_group = parser.add_argument_group("Target Protein (for binder mode)")
    target_group.add_argument(
        "--protein-id", type=str, default="B", help="Chain ID for target protein"
    )
    target_group.add_argument(
        "--protein-seq",
        type=str,
        default="",
        help="Target protein sequence (leave empty for unconditional mode)",
    )
    target_group.add_argument(
        "--protein-msa",
        type=str,
        default="",
        help='MSA specification:  "empty" (no MSA), or path to MSA file',
    )
    target_group.add_argument(
        "--ligand-id",
        type=str,
        default="B",
        help="Ligand chain ID (for multi-ligands, use comma/colon separated)",
    )
    target_group.add_argument(
        "--ligand-smiles",
        type=str,
        default="",
        help="Ligand SMILES (leave empty for unconditional mode)",
    )
    target_group.add_argument(
        "--ligand-ccd",
        type=str,
        default="",
        help="Ligand CCD (leave empty for unconditional mode)",
    )
    target_group.add_argument(
        "--nucleic-type",
        type=str,
        default="dna",
        help="Nucleic acid type (dna/rna for multi-nucleic, comma separated)",
    )
    target_group.add_argument(
        "--nucleic-id",
        type=str,
        default="B",
        help="Nucleic acid chain ID (for multi-nucleic, comma/colon separated)",
    )
    target_group.add_argument(
        "--nucleic-seq",
        type=str,
        default="",
        help="Nucleic acid sequence (leave empty for unconditional mode)",
    )
    # MPNN sequence design parameters
    mpnn_group = parser.add_argument_group("ProteinMPNN Design Parameters")
    mpnn_group.add_argument(
        "--num-mpnn-samples",
        type=int,
        default=1,
        help="The number of mpnn samples per cycle",
    )
    mpnn_group.add_argument(
        "--save_mpnn_output",
        action="store_true",
        default=False,
        help="Save mpnn output as a .npz file",
    )
    mpnn_group.add_argument(
        "--bias-start",
        type=str,
        default="",
        help="Starting amino acid biases (e.g., 'A:-1.5,W:1.5,Y:1.5')",
    )
    mpnn_group.add_argument(
        "--bias-end",
        type=str,
        default="",
        help="Ending amino acid biases (e.g., 'A:-0.5,W:0,Y:0')",
    )
    
    mpnn_group.add_argument(
        "--temperature-start",
        type=float,
        default=0.1,
        help="Starting temperature for MPNN sampling",
    )
    mpnn_group.add_argument(
        "--temperature-end",
        type=float,
        default=0.1,
        help="Ending temperature for MPNN sampling",
    )
    mpnn_group.add_argument(
        "--save-mpnn-output",
        action="store_true",
        default=False,
        help="Save mpnn output as a .npz file",
    )
    # Design metrics group
    metrics_group = parser.add_argument_group("Design Metrics Parameters")
    metrics_group.add_argument(
        "--include-per-residue-perplexity",
        action="store_true",
        default=False,
        help="Include mpnn per residue perplexity in metrics file",
    )
    metrics_group.add_argument(
        "--include-rosetta-metrics",
        action="store_true",
        default=False,
        help="Run rosetta interface analyzer",
    )
    metrics_group.add_argument(
        "--selection-metric",
        type=parse_list,
        default=['ipsae_min'],
        help="Comma-separated list of metrics to use (default: ipsae_min)")
    metrics_group.add_argument(
        "--msa_save_path",
        type=str,
        default=None,
        help="Path to save the MSA files",
    )
    metrics_group.add_argument(
        "--selection-metric-probability",
        type=parse_list,
        default=None,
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
        '--gpu_device',
        type=int,
        default=0,
        help='Optional override for the GPU device to use for inference. Defaults to the '
             '1st GPU on the system. Useful on multi-GPU systems to pin each run to a '
             'specific GPU.'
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
    seed: int = None,
    # predictor
    conformer_max_iterations: int = None,
    buckets: list = None,
    # Sequence design
    save_mpnn_output: bool = False,
    num_mpnn_samples: int = 1,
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
    percent_X: float = 100):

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
    ligand_ids = make_list(getattr(args, "ligand_id", "C"))
    ligand_smiles = make_list(getattr(args, "ligand_smiles", ""))
    ligand_ccd = make_list(getattr(args, "ligand_ccd", ""))
    nucleic_types = make_list(getattr(args, "nucleic_type", "dna"))
    nucleic_ids = make_list(getattr(args, "nucleic_id", "D"))
    nucleic_seqs = make_list(getattr(args, "nucleic_seq", ""))
    total_target_ids = list(set(protein_ids + ligand_ids + nucleic_ids))
    
    print(f"protein_ids: {protein_ids}")
    print(f"protein_seqs: {protein_seqs}")
    print(f"protein_msas: {protein_msas}")
    print(f"ligand_ids: {ligand_ids}")
    print(f"ligand_smiles: {ligand_smiles}")
    print(f"ligand_ccd: {ligand_ccd}")
    print(f"nucleic_types: {nucleic_types}")
    print(f"nucleic_ids: {nucleic_ids}")
    print(f"nucleic_seqs: {nucleic_seqs}")
    print(f"total_target_ids: {total_target_ids}")


    # Process protein sequences from MSAs if needed
    processed_target_seqs = []
    for i, msa in enumerate(protein_msas):
        if msa and (i >= len(protein_seqs) or not protein_seqs[i]):
            processed_target_seqs.append(target_sequence_from_msa(msa))
        elif i < len(protein_seqs):
            processed_target_seqs.append(protein_seqs[i])
        else:
            processed_target_seqs.append('')
    
    json_str = build_data_dictionary(
        design_protein_length=design_protein_length,
        binder_chain=binder_chain,
        binder_sequence=binder_sequence,
        binder_type=binder_type,
        protein_id=protein_ids,
        protein_seq=processed_target_seqs,
        protein_msa=protein_msas,
        ligand_id=ligand_ids,
        ligand_smiles=ligand_smiles,
        ligand_ccd=ligand_ccd,
        nucleic_type=nucleic_types,
        nucleic_id=nucleic_ids,
        nucleic_seq=nucleic_seqs,
        percent_X=percent_X,
        model_seed=seed,
    )

    print("json_str", json_str)
    fold_input = Input.from_json(json_str)
    
    time.sleep(10)
    start_time = time.time()
    fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)
    end_time = time.time()
    print(f"DataPipeline time: {end_time - start_time} seconds")
    
    batch_name = f"batch-{batch_id}_" if batch_id is not None else ""
    iteration_name = f"iteration-{iteration}" if iteration is not None else ""
    filename = f"design_{batch_name}{iteration_name}/cycle-0"
    cif_filename = f"design_{batch_name}{iteration_name}/cycle-0.cif"
    pdb_filename = f"{output_path}/design_{batch_name}{iteration_name}/cycle-0.pdb"
    Init_pdb = f"{output_path}/design_{batch_name}{iteration_name}/cycle-0.pdb"
    os.makedirs(f"{output_path}/design_{batch_name}{iteration_name}", exist_ok=True)
    
    # Create high_iptm_pdb folder
    high_iptm_plddt_ipsae_folder = f"{output_path}/high_iptm_plddt_ipsae_pdb"
    os.makedirs(high_iptm_plddt_ipsae_folder, exist_ok=True)
    
    # Create CSV path for high quality designs
    high_quality_csv_path = f"{high_iptm_plddt_ipsae_folder}/designs_metrics.csv"
    
    all_inference_results = predict_structure(
        fold_input=fold_input,
        model_runner=predictor,
        buckets=tuple(int(bucket) for bucket in buckets),
        conformer_max_iterations=conformer_max_iterations,
        print_all_paired_species=False,
    )

    write_outputs(
        all_inference_results,
        output_dir=output_path,
        name=filename)
    
    cif_to_pdb(f"{output_path}/{cif_filename}", 
               f"{pdb_filename}", 
               remove_cif=delete_cif_files)

    design_metrics = []
    for cycle in range(num_cycles):
        mpnn_output_name = pdb_filename.replace('.pdb', '.npz') if save_mpnn_output else None
        
        # Calculate temperature schedule
        temperature = temperature_start - (cycle / (num_cycles - 1)) * (
            temperature_start - temperature_end
        )
        
        mpnn_bias = calculate_bias_schedule(bias_start,  bias_end, cycle, num_cycles) if bias_start!="" else ""

        if binder_type == "dna" or binder_type == "rna" and cycle == 0:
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

        print(f"!Running {model_type} for {binder_chain} chain")
        seqs, mpnn_output = designer.run(pdb_path=pdb_filename,
                                         model_type=model_type, 
                                         chains_to_design=binder_chain, 
                                         temperature=temperature,
                                         bias_AA=mpnn_bias, 
                                         seed=seed if seed is not None else np.random.randint(low=1, high=1e6),
                                         num_samples=num_mpnn_samples)
        # Process sequences based on binder type
        if binder_type == "dna":
            # For DNA, translate from lowercase to uppercase nucleotides
            seqs = [seq.translate(str.maketrans("acgtx", "ACGTN")) for seq in seqs]
            print("seqs: ", seqs)
        elif binder_type == "rna":
            # For RNA, translate from lowercase to uppercase nucleotides
            seqs = [seq.split("/")[0].translate(str.maketrans("bdhuy", "ACGUN")) for seq in seqs]
        elif binder_type == "protein":
            # For protein, extract sequence before colon
            seqs = [seq.split(":")[0] for seq in seqs]
        sample_metrics = []
        print("number of samples: ", len(seqs))

        for seq_idx, seq in enumerate(seqs):
            cycle_start = time.time()
            
            selection_metric = select_metric(selection_metrics, metric_probs=selection_metric_probabilities) if ((protein_msa!='') | (protein_seq!='')) or ligand_ccd != [] or ligand_smiles != [] else 'pAE_min'

            sample_path = f"{output_path}/design_{batch_name}{iteration_name}cycle-{cycle}_mpnn_samples"
            os.makedirs(sample_path, exist_ok=True)
            sample_name = f"sample_{seq_idx}"

            # mpnn_logits = mpnn_output['logits_20'][seq_idx, :, :]
            # mpnn_score = mpnn_output['mpnn_score'][seq_idx]
            mpnn_logits = 0
            mpnn_score = 0
            mpnn_logits = None

            # Pass ligand/nucleic acid parameters through as needed for design cycles as well:
            json_str = build_data_dictionary(
                design_protein_length=design_protein_length,
                binder_type=binder_type,
                binder_sequence=seq,
                binder_chain=binder_chain,
                protein_id=protein_ids,
                protein_seq=processed_target_seqs,
                protein_msa=protein_msas,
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


            # Build chain_b_seq by concatenating all relevant sequences and identifiers, separated by ":"
            # This assumes processed_target_seqs contains relevant target sequences for "chain B", and
            # ligand_ccd, ligand_smiles, nucleic_seqs can each be lists (possibly empty).
            # We flatten all into a single list, filtering out empty strings.
            chain_b_items = list(processed_target_seqs) + list(ligand_ccd) + list(ligand_smiles) + list(nucleic_seqs)
            # Remove empty string elements
            chain_b_items = [s for s in chain_b_items if s]
            chain_b_seq = ":".join(chain_b_items)

            print("!chain_b_seq: ", chain_b_seq)

            metrics = get_metrics(results=inference_results,
                                  chain_a_seq=seq,
                                  chain_b_seq=chain_b_seq,
                                  mpnn_logits=mpnn_logits,
                                  identifier_dict=identifier_dict, 
                                  pdb_file=f"{sample_path}/{sample_name}.pdb" if include_rosetta_metrics and ((protein_msa!='') | (protein_seq!='')) else None,
                                  include_per_residue_perplexity=include_per_residue_perplexity)
            
            if binder_type == "protein":
                rmsd_result = align_and_calculate_rmsd(
                                pdb1_path=Init_pdb,
                                pdb2_path=f"{sample_path}/{sample_name}.pdb",
                                align_chain='B',
                                rmsd_chain='A',
                                backbone_only=True
                            )
                            
                rmsd_data = {'ChainA_backbone_RMSD':rmsd_result['aligned_rmsd'],
                            'ChainA_Ca_RMSD':rmsd_result['ca_rmsd'],
                            'ChainB_alignment_RMSD':rmsd_result['align_chain_rmsd']}
                
                metrics = metrics | rmsd_data
            
            metrics['cycle_duration'] = time.time() - cycle_start
            sample_metrics.append(metrics)
            
            if len(total_target_ids) == 1:
                if 'iptm' in metrics and metrics['iptm'] > high_iptm_threshold and 'plddt' in metrics and metrics['plddt'] > high_plddt_threshold and 'ipsae_min' in metrics and metrics['ipsae_min'] > high_ipsae_threshold:
                    high_iptm_plddt_ipsae_pdb_name = f"{high_iptm_plddt_ipsae_folder}/batch-{batch_id}_iteration-{iteration}_cycle-{cycle+1}_sample-{seq_idx}_iptm-{metrics['iptm']:.3f}_plddt-{metrics['plddt']:.3f}_ipsae-{metrics['ipsae_min']:.3f}.pdb"
                    print(f"High iPTM structure saved: {high_iptm_plddt_ipsae_pdb_name} (iPTM: {metrics['iptm']:.3f})")
                    print(f"High pLDDT structure saved: {high_iptm_plddt_ipsae_pdb_name} (pLDDT: {metrics['plddt']:.3f})")
                    print(f"High iPSAE structure saved: {high_iptm_plddt_ipsae_pdb_name} (iPSAE: {metrics['ipsae_min']:.3f})")

                    if binder_type == "protein":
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
                                                pdb_file=f"{sample_path}/{apo_sample_name}.pdb" if include_rosetta_metrics and ((protein_msa!='') | (protein_seq!='')) else None,
                                                include_per_residue_perplexity=include_per_residue_perplexity)

                        rmsd_result = align_and_calculate_rmsd(
                                    pdb1_path=f"{sample_path}/{sample_name}.pdb",
                                    pdb2_path=f"{sample_path}/{apo_sample_name}.pdb",
                                    align_chain='A',
                                    rmsd_chain='A',
                                    backbone_only=True
                                )
                        if rmsd_result['aligned_rmsd'] < 2.5 and apo_metrics['plddt'] > high_plddt_threshold:
                            shutil.copyfile(f"{sample_path}/{sample_name}.pdb", high_iptm_plddt_ipsae_pdb_name)
                            # Save metrics to CSV
                            metrics_df = pd.DataFrame([metrics])
                            metrics_df.to_csv(high_quality_csv_path, mode='a', header=not os.path.exists(high_quality_csv_path), index=False)
                        else:
                            print(f"Not saving structure: {high_iptm_plddt_ipsae_pdb_name} ( pLDDT: {apo_metrics['plddt']:.3f}, RMSD: {rmsd_result['aligned_rmsd']:.3f})")



            elif len(total_target_ids) > 1:
                # Get all ipsae values for naming
                ipsae_values = [metrics[f'ipsae_min_A{pid}'] for pid in total_target_ids]
                ipsae_str = '_'.join([f'ipsae{pid}-{val:.3f}' for pid, val in zip(total_target_ids, ipsae_values)])
                high_iptm_plddt_ipsae_pdb_name = f"{high_iptm_plddt_ipsae_folder}/batch-{batch_id}_iteration-{iteration}_cycle-{cycle+1}_sample-{seq_idx}_iptm-{metrics['iptm']:.3f}_plddt-{metrics['plddt']:.3f}_{ipsae_str}.pdb"
                
                all_ipsae_high = True
                for protein_id in total_target_ids:
                    metrics_protein_id = metrics[f'ipsae_min_A{protein_id}']
                    if metrics_protein_id <= high_ipsae_threshold:
                        all_ipsae_high = False
                        break
                
                if all_ipsae_high and metrics['iptm'] > high_iptm_threshold and metrics['plddt'] > high_plddt_threshold:
                    print(f"High iPSAE structure saved: {high_iptm_plddt_ipsae_pdb_name} (all iPSAE > {high_ipsae_threshold})")
                    shutil.copyfile(f"{sample_path}/{sample_name}.pdb", high_iptm_plddt_ipsae_pdb_name)
                    # Save metrics to CSV
                    metrics_df = pd.DataFrame([metrics])
                    metrics_df.to_csv(high_quality_csv_path, mode='a', header=not os.path.exists(high_quality_csv_path), index=False)
                else:
                    print(f"Not saving structure: iPTM: {metrics['iptm']:.3f}, pLDDT: {metrics['plddt']:.3f}, iPSAE values: {ipsae_values}")

            else:
                if metrics['iptm'] > high_iptm_threshold and metrics['plddt'] > high_plddt_threshold:
                    high_iptm_plddt_ipsae_pdb_name = f"{high_iptm_plddt_ipsae_folder}/batch-{batch_id}_iteration-{iteration}_cycle-{cycle+1}_sample-{seq_idx}_iptm-{metrics['iptm']:.3f}_plddt-{metrics['plddt']:.3f}.pdb"
                    print(f"High iPTM structure saved: {high_iptm_plddt_ipsae_pdb_name} (iPTM: {metrics['iptm']:.3f})")
                    print(f"High pLDDT structure saved: {high_iptm_plddt_ipsae_pdb_name} (pLDDT: {metrics['plddt']:.3f})")
                    shutil.copyfile(f"{sample_path}/{sample_name}.pdb", high_iptm_plddt_ipsae_pdb_name)
                    # Save metrics to CSV
                    metrics_df = pd.DataFrame([metrics])
                    metrics_df.to_csv(high_quality_csv_path, mode='a', header=not os.path.exists(high_quality_csv_path), index=False)
           
                    metrics_df = pd.DataFrame([metrics])
                    metrics_df.to_csv(high_quality_csv_path, mode='a', header=not os.path.exists(high_quality_csv_path), index=False)

            
        sample_metrics = pd.DataFrame(sample_metrics)
        sample_metrics['selected'] = False
    
        # For multi-target cases, use the first protein's ipsae_min metric if selection_metric is 'ipsae_min'
        if selection_metric == 'ipsae_min' and len(total_target_ids) > 1:
            selection_metric = f'ipsae_min_A{total_target_ids[0]}'
        
        if selection_metric in higher_is_better_metrics:
            sample_metrics = sample_metrics.sort_values(by=selection_metric, ascending=False).reset_index(drop=True)
        elif selection_metric in lower_is_better_metrics:
            sample_metrics = sample_metrics.sort_values(by=selection_metric, ascending=True).reset_index(drop=True)
        else:
            if selection_metric not in sample_metrics.columns:
                if len(total_target_ids) > 1:
                    # Calculate average ipsae_min across all protein targets
                    ipsae_cols = [f'ipsae_min_A{pid}' for pid in total_target_ids if f'ipsae_min_A{pid}' in sample_metrics.columns]
                    if ipsae_cols:
                        sample_metrics['avg_ipsae_min'] = sample_metrics[ipsae_cols].mean(axis=1)
                        selection_metric = 'avg_ipsae_min'
                        sample_metrics = sample_metrics.sort_values(by=selection_metric, ascending=False).reset_index(drop=True)
                    else:
                        sample_metrics = sample_metrics.sort_values(by='AB_ipAE_min', ascending=True).reset_index(drop=True)
                else:
                    sample_metrics = sample_metrics.sort_values(by='AB_ipAE_min', ascending=True).reset_index(drop=True)
            else:
                sample_metrics = sample_metrics.sort_values(by=selection_metric, ascending=True).reset_index(drop=True)
            
        sample_metrics.loc[0, 'selected'] = True
        best_design = sample_metrics.iloc[0].sample_pdb_name
        pdb_filename = f"{output_path}/design_{batch_name}{iteration_name}/cycle-{cycle+1}-sample-{seq_idx}.pdb"
        shutil.copyfile(best_design, pdb_filename)
        
        print(sample_metrics)
        design_metrics.append(sample_metrics)

        shutil.rmtree(sample_path)

    del all_inference_results
    return pd.concat(design_metrics)


def main():
    """Main execution function for Protein Hunter."""
    args = parse_arguments()
    # print(json.dumps(vars(args), indent=2, default=str))
    
    # mpnn_device = args.mpnn_device if torch.cuda.is_available() else "cpu"
    # if mpnn_device == "cpu":
    #     print("Warning: CUDA not available, mpnn model will use CPU")
        
    # designer = LigandMPNNWrapper(checkpoint_paths={args.mpnn_type:args.mpnn_checkpoint}, 
    #    device=mpnn_device)
    if args.binder_type == "protein":
        print("Using LigandMPNN")
        designer = LigandMPNNWrapper("./LigandMPNN/run.py")
    elif args.binder_type == "dna":
        print("Using NAMPNN")
        designer = NAMPNNWrapper("./NAMPNN/inference/run.py")
    elif args.binder_type == "rna":
        print("Using NAMPNN")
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
        ),
        device=jax_device,
        model_dir=pathlib.Path(args.model_dir),
    )
    
    csv_path = f'{args.output_dir}/design_metrics.csv'

    if args.protein_msa != '' and not args.protein_msa.endswith('.a3m'):
        msa_dir = pathlib.Path(args.output_dir) / "msas"
        args.protein_msa = str(process_msa(args.protein_id, args.protein_seq, msa_dir))
        print(f"Processed MSA: {args.protein_msa}")
        # Convert to absolute path
        args.protein_msa = str(pathlib.Path(args.protein_msa).resolve())

    for design_id in range(args.num_designs):
        design_protein_length = np.random.randint(low=args.min_protein_length, high=args.max_protein_length + 1)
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
                seed=np.random.randint(low=1, high=1e6),
                # Predictor
                buckets=args.buckets,
                conformer_max_iterations=args.conformer_max_iterations,
                # Sequence design
                save_mpnn_output=args.save_mpnn_output,
                num_mpnn_samples=args.num_mpnn_samples,
                model_type="na_mpnn" if args.binder_type == "dna" or args.binder_type == "rna" else "ligand_mpnn" if args.ligand_smiles or args.ligand_ccd or args.nucleic_seq else "soluble_mpnn",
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
                percent_X=args.percent_X
            )

        design_metrics.to_csv(csv_path, mode='a', header=(design_id == 0), index=False)


if __name__ == '__main__':
    main()