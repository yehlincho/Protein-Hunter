#!/usr/bin/env python3
"""
Simple AlphaFold3 structure prediction from a dataframe.
Takes a CSV/dataframe with 'id' and 'sequence' columns and folds each sequence.
"""

import sys
import os
import pandas as pd
import pathlib
import argparse
import numpy as np
from pathlib import Path
import json
import datetime
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Add AlphaFold3 to path
af3_source = os.environ.get('PYTHONPATH', '').split(':')[0]
if af3_source and af3_source not in sys.path:
    sys.path.insert(0, af3_source)

from alphafold3.data import pipeline
from alphafold3.data import featurisation
from alphafold3.constants import chemical_components
from alphafold3.model import model, params, post_processing, features
from alphafold3.model.components import utils as model_utils
from alphafold3.jax.attention import attention
import haiku as hk
import jax
from jax import numpy as jnp

# Import from pipeline module - don't redefine these locally
from af3_ph.pipeline import Input, make_model_config, ModelRunner, predict_structure, write_outputs
from af3_ph.af_utils import compute_binder_iptm

_HOME_DIR = pathlib.Path(os.environ.get('HOME'))
_DEFAULT_MODEL_DIR = _HOME_DIR / 'models'
_DEFAULT_DB_DIR = _HOME_DIR / 'public_databases'



def cif_to_pdb(cif_path, pdb_path, remove_cif=False):
    """Convert CIF to PDB using simple approach."""
    try:
        # Try to use BioPython if available
        from Bio.PDB import MMCIFParser, PDBIO
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure('structure', str(cif_path))
        
        io = PDBIO()
        io.set_structure(structure)
        io.save(str(pdb_path))
        
        if remove_cif and cif_path.exists():
            cif_path.unlink()
            
    except ImportError:
        print("Warning: BioPython not available, keeping CIF format only")
        # If BioPython not available, just copy CIF to PDB location
        import shutil
        shutil.copy(cif_path, pdb_path)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Fold sequences from CSV')
    
    parser.add_argument('--input-csv', type=str, required=True,
                       help='Path to CSV file with "id" and "sequence" columns')
    parser.add_argument('--output-dir', type=str, default='./folded_structures',
                       help='Directory to save output PDB files')
    parser.add_argument('--model-dir', type=str, 
                       default=str(pathlib.Path.home() / 'models'),
                       help='Path to AlphaFold3 model directory')
    
    # AlphaFold3 parameters
    parser.add_argument('--num-recycles', type=int, default=10,
                       help='Number of recycles')
    parser.add_argument('--num-diffusion-samples', type=int, default=1,
                       help='Number of diffusion samples')
    parser.add_argument('--flash-attention-implementation', type=str, default='xla',
                       help='Flash attention implementation (cudnn, triton, or xla). Default: xla (most stable)')
    parser.add_argument('--gpu-device', type=int, default=0,
                       help='GPU device ID to use')
    parser.add_argument('--seed', type=int, default=1,
                       help='Random seed for reproducibility')
    parser.add_argument('--buckets', nargs='+',
                       default=['256', '512', '768', '1024', '1280', '1536', 
                               '2048', '2560', '3072', '3584', '4096', '4608', '5120'],
                       help='Token bucket sizes')
    parser.add_argument('--delete-cif-files', action='store_true',
                       help='Delete CIF files after converting to PDB')
    parser.add_argument('--max-template-date', type=str, default='2025-01-01',
                       help='Maximum template date for template search')
    parser.add_argument(
        '--model_dir',
        type=str,
        default=_DEFAULT_MODEL_DIR.as_posix(),
        help='Path to the model to use for inference.'
    )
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
    db_group.add_argument(
        '--jackhmmer_n_cpu',
        type=int,
        default=1,
        help='Number of CPU cores to use for Jackhmmer'
    )
    db_group.add_argument(
        '--nhmmer_n_cpu',
        type=int,
        default=1,
        help='Number of CPU cores to use for Nhmmer'
    )

    return parser.parse_args()


def fold_sequence(sequence, seq_id, predictor, args, output_dir, data_pipeline_config, 
                  jax_device=None, retry_count=0):
    """Fold a single sequence and save as PDB."""
    
    print(f"\n{'='*60}")
    print(f"Folding: {seq_id}")
    print(f"Sequence length: {len(sequence)}")
    if retry_count > 0:
        print(f"Retry attempt: {retry_count}")
    print(f"{'='*60}\n")
    
    # Build input JSON (matching designer.py format)
    json_str = json.dumps([{
        "name": seq_id,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": sequence,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                    "unpairedMsaPath": "",
                }
            }
        ],
        "modelSeeds": [args.seed],
        "dialect": "alphafold3",
        "version": 1,
    }])
    
    print(f"Input JSON: {json_str}")
    
    # Create fold input from JSON
    fold_input = Input.from_json(json_str)
    fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)
    
    try:
        # Run prediction using imported predict_structure from pipeline module
        all_inference_results = predict_structure(
            fold_input=fold_input,
            model_runner=predictor,
            buckets=tuple(int(bucket) for bucket in args.buckets),
            conformer_max_iterations=None,
            print_all_paired_species=False,
        )
    except Exception as e:
        error_msg = str(e)
        # Check if it's a cuDNN/flash attention error and we haven't tried XLA yet
        if ('cudnn' in error_msg.lower() or 'No valid engine configs' in error_msg) and retry_count == 0:
            print(f"\n⚠️  cuDNN flash attention failed. Retrying with XLA implementation...")
            print(f"Original error: {error_msg}\n")
            
            # Get JAX device if not provided
            if jax_device is None:
                gpu_devices = jax.devices('gpu')
                if gpu_devices and args.gpu_device < len(gpu_devices):
                    jax_device = gpu_devices[args.gpu_device]
                else:
                    jax_device = jax.devices('cpu')[0]
            
            # Reinitialize predictor with XLA flash attention
            predictor_xla = ModelRunner(
                config=make_model_config(
                    flash_attention_implementation='xla',  # Fallback to XLA
                    num_diffusion_samples=args.num_diffusion_samples,
                    num_recycles=args.num_recycles,
                    return_embeddings=False,
                ),
                device=jax_device,
                model_dir=pathlib.Path(args.model_dir),
            )
            
            print("✓ Reinitialized with XLA flash attention\n")
            
            # Retry with XLA - recursive call with retry_count incremented
            return fold_sequence(
                sequence=sequence,
                seq_id=seq_id,
                predictor=predictor_xla,
                args=args,
                output_dir=output_dir,
                data_pipeline_config=data_pipeline_config,
                jax_device=jax_device,
                retry_count=1  # Prevent infinite recursion
            )
        else:
            # Re-raise if not a cuDNN error or if we already tried XLA
            raise
    
    
    # Save outputs
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Write outputs using the imported write_outputs function
    write_outputs(
        all_inference_results,
        output_dir=str(output_path),
        name=seq_id
    )
    
    # # Convert CIF to PDB
    cif_path = output_path / f"{seq_id}.cif"
    # pdb_path = output_path / f"{seq_id}.pdb"
    # cif_to_pdb(str(cif_path), str(pdb_path), remove_cif=args.delete_cif_files)
    
    # Get confidence metrics from first inference result
    inference_result = all_inference_results[0].inference_results[0]
    plddt = np.mean(inference_result.predicted_structure.atom_b_factor.tolist())
    
    # Get pTM, ipTM and ranking_score from confidence metrics
    ptm = None
    iptm = None
    ranking_score = None
    if hasattr(inference_result, 'predicted_structure'):
        conf_metrics = inference_result.predicted_structure
        if hasattr(conf_metrics, 'ptm'):
            ptm = float(conf_metrics.ptm)
        if hasattr(conf_metrics, 'iptm'):
            iptm = float(conf_metrics.iptm)
        if hasattr(conf_metrics, 'ranking_score'):
            ranking_score = float(conf_metrics.ranking_score)

    # Compute binder-specific iPTM from PAE (binder = chain A, asym_id=0)
    binder_iptm = None
    try:
        if hasattr(inference_result, 'numerical_data') and 'full_pae' in inference_result.numerical_data:
            pae_np = inference_result.numerical_data['full_pae']
            if pae_np.ndim == 2:
                pae_np = pae_np[np.newaxis, ...]
            # Build asym_ids from sequence string (colon-separated chains)
            chain_seqs = [s.strip() for s in sequence.split(':') if s.strip()]
            asym_ids = []
            for chain_idx, seq in enumerate(chain_seqs):
                asym_ids.extend([chain_idx] * len(seq))
            asym_ids = np.array(asym_ids)
            num_tokens = len(asym_ids)
            binder_iptm = compute_binder_iptm(pae_np, asym_ids, num_tokens)
    except Exception as _e:
        pass

    print(f"✓ Saved: {cif_path}")
    print(f"  pLDDT: {plddt:.3f}")
    if ptm:
        print(f"  pTM: {ptm:.3f}")
    if iptm:
        print(f"  ipTM (global): {iptm:.3f}")
    if binder_iptm is not None:
        print(f"  ipTM (binder): {binder_iptm:.3f}")
    
    # Return in STANDARD FORMAT for validation module compatibility.
    # iptm = binder-specific iPTM when available (excludes target-target chain pairs),
    # falling back to global complex iPTM for single-chain targets where they are identical.
    return {
        'id': seq_id,
        'sequence': sequence,
        'iptm': binder_iptm if binder_iptm is not None else iptm,
        'iptm_global': iptm,
        'plddt': plddt,
        'structure_path': str(cif_path),
        'ptm': ptm,
        'ranking_score': ranking_score,
    }


def main():
    args = parse_arguments()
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

    
    # Load input dataframe
    print(f"Loading sequences from: {args.input_csv}")
    df = pd.read_csv(args.input_csv)
    
    # Validate columns
    if 'id' not in df.columns or 'sequence' not in df.columns:
        raise ValueError("CSV must contain 'id' and 'sequence' columns")
    
    print(f"Found {len(df)} sequences to fold")
    
    # Setup JAX device
    gpu_devices = jax.devices('gpu')
    if gpu_devices and args.gpu_device < len(gpu_devices):
        jax_device = gpu_devices[args.gpu_device]
        print(f"Using GPU: {args.gpu_device}")
    else:
        jax_device = jax.devices('cpu')[0]
        print("Warning: Using CPU (GPU not available)")
    
    # Initialize model
    print("Initializing AlphaFold3 model...")
    print(f"Flash attention implementation: {args.flash_attention_implementation}")
    predictor = ModelRunner(
        config=make_model_config(
            flash_attention_implementation=args.flash_attention_implementation,
            num_diffusion_samples=args.num_diffusion_samples,
            num_recycles=args.num_recycles,
            return_embeddings=False,
        ),
        device=jax_device,
        model_dir=pathlib.Path(args.model_dir),
    )
    
    # Fold each sequence
    results = []
    for idx, row in df.iterrows():
        try:
            result = fold_sequence(
                sequence=row['sequence'],
                seq_id=row['id'],
                predictor=predictor,
                args=args,
                output_dir=args.output_dir,
                data_pipeline_config=data_pipeline_config,
                jax_device=jax_device
            )
            results.append(result)
        except Exception as e:
            import traceback
            print(f"✗ Error folding {row['id']}: {e}")
            traceback.print_exc()
            # Error case - still use standard columns
            results.append({
                'id': row['id'],
                'sequence': row['sequence'],
                'iptm': None,
                'plddt': None,
                'structure_path': None,
                'ptm': None,
                'error': str(e)
            })
    
    # Save summary
    results_df = pd.DataFrame(results)
    summary_path = Path(args.output_dir) / 'folding_summary.csv'
    results_df.to_csv(summary_path, index=False)
    print(f"\n{'='*60}")
    print(f"✓ Complete! Summary saved to: {summary_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()