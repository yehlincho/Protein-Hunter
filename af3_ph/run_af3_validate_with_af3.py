
import subprocess
import os
import glob
import json
import numpy as np
import pandas as pd
from collections import defaultdict
import re
import shutil

def analyze_af2_scores(json_folder):
    """
    Analyze AlphaFold2 prediction scores from JSON files.

    Args:
        json_folder: Path to folder containing *_scores_*.json files

    Returns:
        dict: Dictionary mapping design names to lists of score dictionaries
    """
    json_files = glob.glob(os.path.join(json_folder, '*_scores_*.json'))
    design_scores = defaultdict(list)
    low_iptm_designs = []

    for json_file in json_files:
        with open(json_file, 'r') as f:
            scores = json.load(f)
            scores['filename'] = os.path.basename(json_file)
            if 'iptm' in scores:
                scores['iptm_value'] = scores['iptm']
                if scores['iptm_value'] < 0.5:
                    low_iptm_designs.append({
                        'filename': scores['filename'],
                        'iptm': scores['iptm_value']
                    })
            if 'plddt' in scores:
                scores['avg_plddt'] = np.mean(scores['plddt'])
            design_name = scores['filename'].split('_scores_')[0]
            design_scores[design_name].append(scores)

    if low_iptm_designs:
        print(f"\n⚠️  WARNING: Found {len(low_iptm_designs)} predictions with iptm < 0.5:")
        for design in low_iptm_designs:
            print(f"  - {design['filename']}: iptm={design['iptm']:.3f}")
        print()

    print(f"Found {len(json_files)} score files for {len(design_scores)} designs")
    return design_scores

# ---------------------- First generation (run design + prediction) ----------------------

print("Running ProteinHunter design...")

output_folder_name = 'Human_ORM2_P19652_msa_test_percent_X_90_v7'
output_path = f'/home/jupyter-yehlin/ProteinHunter/af3_ph_results/{output_folder_name}'
cmd2 = [
    "./run_designers.sh",
    "--num-designs", "40",
    "--num-mpnn-samples", "3",
    "--num-cycles", "7",
    "--num-mpnn-samples", "3",
    "--protein-msa", "/app/ProteinHunter/results_boltz/Human_ORM2_P19652_msa_test/0_protein_hunter_design/B_env/msa.a3m",
    "--flash_attention_implementation", "cudnn",
    "--output-dir", f"af3_ph_results/{output_folder_name}",
    "--percent-X", "90",
    "--include-rosetta-metrics"
]
env = os.environ.copy()
env["GPU_ID"] = "0"
subprocess.run(cmd2, check=True, env=env)
print("Designs complete.")

os.system(f'sudo chmod -R 777 {output_path}')

metrics_path = f'{output_path}/high_iptm_plddt_ipsae_pdb/designs_metrics.csv'
df = pd.read_csv(metrics_path)

df.reset_index(drop=True, inplace=True)
df['alanine_content_pct'] = df['binder_seq'].apply(
    lambda seq: (seq.count('A') / len(seq) * 100) if len(seq) > 0 else 0
)
df['proline_content_pct'] = df['binder_seq'].apply(
    lambda seq: (seq.count('P') / len(seq) * 100) if len(seq) > 0 else 0
)

df['id'] = 'design_' + df.index.astype(str)

# Filter dataframe for successful designs
filtered_df = df[
    (df["interface_sc"] > 0.55)
    & (df["interface_interface_hbonds"] > 6)
    & (df["alanine_content_pct"] < 15)
    & (df["proline_content_pct"] < 15)
]

df_apo = filtered_df.copy()
df_holo = filtered_df.copy()

df_apo['sequence'] = df_apo['binder_seq']
df_holo['sequence'] = df_holo['binder_seq'] + ":MALSWVLTVLSLLPLLEAQIPLCANLVPVPITNATLDRITGKWFYIASAFRNEEYNKSVQEIQATFFYFTPNKTEDTIFLREYQTRQNQCFYNSSYLNVQRENGTVSRYEGGREHVAHLLFLRDTKTLMFGSYLDDEKNWGLSFYADKPETTKEQLGEFYEALDCLCIPRSDVMYTDWKKDKCEPLEKQHEKERKQEEGES"

apo_csv = f'{output_path}/high_iptm_plddt_ipsae_pdb/filtered_successful_designs_metrics_apo.csv'
holo_csv = f'{output_path}/high_iptm_plddt_ipsae_pdb/filtered_successful_designs_metrics_holo.csv'

df_apo.to_csv(apo_csv, index=False)
df_holo.to_csv(holo_csv, index=False)

print("Running ColabFold structure prediction for apo (single sequence mode)...")

colabfold_bin = "/home/jupyter-yehlin/localcolabfold/colabfold-conda/bin/colabfold_batch"
colabfold_output_dir_apo = f'{output_path}/high_iptm_plddt_ipsae_pdb/apo_colabfold_out'
os.makedirs(colabfold_output_dir_apo, exist_ok=True)

subprocess.run([
    colabfold_bin,
    apo_csv,
    colabfold_output_dir_apo,
    '--msa-mode', 'single_sequence',
    '--use-gpu-relax',
], check=True)

print("Apo structure prediction complete!")

print("Running ColabFold structure prediction for holo (msa mode)...")

colabfold_output_dir_holo = f'{output_path}/high_iptm_plddt_ipsae_pdb/holo_colabfold_out'
os.makedirs(colabfold_output_dir_holo, exist_ok=True)

subprocess.run([
    colabfold_bin,
    holo_csv,
    colabfold_output_dir_holo,
    '--use-gpu-relax',
], check=True)

print("Holo structure prediction complete!")

# -------------------- Post-processing: Apply ColabFold prediction score filtering and merge --------------------

def get_colabfold_design_scores(json_folder, mode="holo"):
    """Parse ColabFold *_scores_*.json files (one per model prediction).
    Returns: dict mapping design to list of 5 predictions (dicts)."""
    json_files = sorted(glob.glob(os.path.join(json_folder, '*_scores_*.json')))
    design_scores = defaultdict(list)
    for json_file in json_files:
        with open(json_file, 'r') as f:
            scores = json.load(f)
            scores['filename'] = os.path.basename(json_file)
            if 'plddt' in scores:
                scores['avg_plddt'] = np.mean(scores['plddt'])
            if mode == "holo" and 'iptm' in scores:
                scores['iptm_value'] = scores['iptm']
            design_name = scores['filename'].split('_scores_')[0]
            design_scores[design_name].append(scores)
    return design_scores

def get_qualified_designs_and_table(all_design_scores, mode="holo"):
    """Find designs that pass thresholds for all 5 models, and return relevant summary df."""
    qualified_designs = []
    for design_name, predictions in all_design_scores.items():
        if len(predictions) == 5:
            if mode == "holo":
                if all(
                    (s.get('iptm_value', 0) > 0.7) and (s.get('avg_plddt', 0) > 80)
                    for s in predictions
                ):
                    qualified_designs.append(design_name)
            elif mode == "apo":
                if all(
                    (s.get('avg_plddt', 0) > 80)
                    for s in predictions
                ):
                    qualified_designs.append(design_name)
    print(
        f"\nDesigns passing {'iptm>0.7 and plddt>0.80 (holo)' if mode=='holo' else 'plddt>0.80 (apo)'} for ALL 5 models:"
    )
    for name in qualified_designs:
        print(f"  - {name}")

    # Tabulate columns
    design_table = []
    for design_name in qualified_designs:
        predictions = all_design_scores[design_name]
        row = {'design_id': design_name}
        iptm_values = []
        plddt_values = []
        for i in range(5):
            pred = predictions[i]
            if mode == "holo":
                iptm_val = pred.get('iptm_value', np.nan)
                plddt_val = pred.get('avg_plddt', np.nan)
                row[f'iptm_model{i+1}'] = iptm_val
                row[f'plddt_model{i+1}'] = plddt_val
                row[f'filename_model{i+1}'] = pred.get('filename', None)
                iptm_values.append(iptm_val)
                plddt_values.append(plddt_val)
            elif mode == "apo":
                plddt_val = pred.get('avg_plddt', np.nan)
                row[f'plddt_model{i+1}'] = plddt_val
                row[f'filename_model{i+1}'] = pred.get('filename', None)
                plddt_values.append(plddt_val)
        if mode == "holo":
            row['iptm_avg'] = np.mean(iptm_values)
            row['plddt_avg'] = np.mean(plddt_values)
        elif mode == "apo":
            row['plddt_avg'] = np.mean(plddt_values)
        design_table.append(row)
    df_design_models = pd.DataFrame(design_table)
    return qualified_designs, df_design_models

# Gather colabfold scores and apply filters


apo_scores = get_colabfold_design_scores(
    f'{output_path}/high_iptm_plddt_ipsae_pdb/apo_colabfold_out',
    mode="apo"
)
holo_scores = get_colabfold_design_scores(
    f'{output_path}/high_iptm_plddt_ipsae_pdb/holo_colabfold_out',
    mode="holo"
)

apo_pass, df_apo_models = get_qualified_designs_and_table(apo_scores, mode="apo")
holo_pass, df_holo_models = get_qualified_designs_and_table(holo_scores, mode="holo")

# Merge: only keep designs that pass BOTH apo and holo filters
pass_both = sorted(set(apo_pass) & set(holo_pass))

print(f"\nDesigns that pass both apo (plddt>0.8 * 5) and holo (iptm>0.7 & plddt>0.8 * 5) filters: {len(pass_both)}")
for name in pass_both:
    print(f"  - {name}")

# Merge apo and holo metrics for the qualified designs
df_final = pd.DataFrame({'design_id': pass_both})

# Join holo
if not df_holo_models.empty:
    df_final = df_final.merge(df_holo_models, on='design_id', how='left', suffixes=('', '_holo'))
    for c in df_holo_models.columns:
        if c not in df_final.columns:
            df_final[c] = np.nan
# Join apo metrics (rename col for clarity)
if not df_apo_models.empty:
    rename_apo = {}
    for c in df_apo_models.columns:
        if c != 'design_id':
            rename_apo[c] = c + '_apo'
    df_apo_rn = df_apo_models.rename(columns=rename_apo)
    df_final = df_final.merge(df_apo_rn, on='design_id', how='left')

print("\nFinal DataFrame (one row per design passing both filters; includes holo and apo summary metrics):")
print(df_final)

# Optionally save to CSV
result_csv = f'{output_path}/high_iptm_plddt_ipsae_pdb/final_pass_apo_holo_designs.csv'
df_final.to_csv(result_csv, index=False)
print(f"\nSaved merged results to: {result_csv}")

# ---- NEW: Copy the successful PDBs based on pass_both and recover iteration/cycle/mpnn_sample_idx ----

# Step 1: Get the iteration, cycle, mpnn_sample_idx info for the successful designs
# We'll do this by mapping design_id to iteration/cycle/mpnn_sample_idx from df_holo (which matches filtered_df above)
# The design_id from filtering/Colabfold is e.g. 'design_0', 'design_1', etc.; this is the value in filtered_df['id']

# Build a lookup table: design_id -> (iteration, cycle, mpnn_sample_idx) for all rows in filtered_df
success_holo_lookup = {}
# Check which fields to use for mapping: try MPNN idx, iteration, cycle
# Assume columns: iteration, cycle, mpnn_sample_idx, id

required_cols = ["iteration", "cycle", "mpnn_sample_idx", "id"]
if all(col in df_holo.columns for col in required_cols):
    for _, row in df_holo.iterrows():
        # row['id'] is as in pass_both
        success_holo_lookup[row['id']] = (row['iteration'], row['cycle'], row['mpnn_sample_idx'])
else:
    # Try with filtered_df
    if all(col in filtered_df.columns for col in required_cols):
        for _, row in filtered_df.iterrows():
            success_holo_lookup[row['id']] = (row['iteration'], row['cycle'], row['mpnn_sample_idx'])
    else:
        raise ValueError("Cannot find required columns for design id -> iteration/cycle/mpnn_sample_idx mapping")

# Step 2: For each design in pass_both, get tuple (iteration, cycle, mpnn_sample_idx)
pass_success_tuples = set()
for design_id in pass_both:
    if design_id in success_holo_lookup:
        pass_success_tuples.add(success_holo_lookup[design_id])
    else:
        print(f"Warning: design_id {design_id} not found in lookup for tuple mapping.")

# Step 3: Copy the PDB files that match (iteration, cycle, mpnn_sample_idx)
# The PDBs are in a ColabFold output dir, e.g.
# /home/jupyter-yehlin/ProteinHunter/af3_ph_results/{output_folder_name}/high_iptm_plddt_ipsae_pdb/holo_colabfold_out
pdb_dir = f"{output_path}/high_iptm_plddt_ipsae_pdb"
# Output directory for success PDBs
out_dir = f"{output_path}/high_iptm_plddt_ipsae_pdb/success_pdbs"
os.makedirs(out_dir, exist_ok=True)

# Example PDB filename pattern:
# batch-None_iteration-3_cycle-0_sample-2_iptm-0.9001_model_4_seed-0_seed-1765378136_pareto_0_rank_0_scores_holo_4.pdb
pdb_pattern = re.compile(
    r"batch-None_iteration-(\d+)_cycle-(\d+)_sample-(\d+)_.*\.pdb"
)

pdb_files = os.listdir(pdb_dir)

copied = 0
for pdb_file in pdb_files:
    match = pdb_pattern.search(pdb_file)
    if match:
        iter_val = int(match.group(1))
        cycle_val = int(match.group(2))
        sample_val = int(match.group(3))
        if (iter_val, cycle_val, sample_val) in pass_success_tuples:
            src_path = os.path.join(pdb_dir, pdb_file)
            dst_path = os.path.join(out_dir, pdb_file)
            shutil.copy(src_path, dst_path)
            print(f"Copied: {src_path} --> {dst_path}")
            copied += 1
print(f"Total PDBs copied to {out_dir}: {copied}")
