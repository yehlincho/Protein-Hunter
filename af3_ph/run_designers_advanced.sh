#!/bin/bash
set -e

GPU_ID=${GPU_ID:-0}

docker run --gpus device=${GPU_ID} --rm \
  -v /home/jupyter-yehlin/alphafold3:/root/alphafold3 \
  -v /home/jupyter-yehlin/alphafold3/src:/app/af3_source \
  -v /home/jupyter-yehlin/ProteinHunter:/app/ProteinHunter \
  -v /home/jupyter-yehlin/alphafold3/alphafold3_data_save:/root/public_databases \
  -w /app/ProteinHunter \
  -e PYTHONPATH="/app/af3_source:/app/ProteinHunter" \
  alphafold3_yc:with_deps \
  bash -c "
    python3 -B -u af3_ph/designer_advanced.py \
      --model_dir /root/alphafold3/models \
      --small_bfd_database_path /app/databases/bfd-first_non_consensus_sequences.fasta \
      --uniref90_database_path /app/databases/uniref90_2022_05.fa \
      --pdb_database_path /app/databases/mmcif_files \
      $*
"
