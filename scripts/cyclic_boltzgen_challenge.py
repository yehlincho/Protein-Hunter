import copy
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import random
import shutil

from LigandMPNN.wrapper import LigandMPNNWrapper

from boltz_ph.model_utils import (
    binder_binds_contacts,
    chain_to_number,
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
)

from utils.alphafold_utils import run_alphafold_step
from utils.pyrosetta_utils import run_rosetta_step

print("✅ Core functionality imported.")
# =======================
# Read target/binder sequences from a CSV file
# Each row:
#   target_name | target_sequence | binder_sequence
# There can be multiple rows with the same target sequence and name, but different binders.
# =======================


# --------- Key Options ---------
gpu_id = 2
grad_enabled = False
num_designs = 3
num_cycles = 7
plot = True
omit_AA = "C"
high_iptm_threshold = 0.88
boltz_model_version = "boltz2"
boltz_model_path = "~/.boltz/boltz2_conf.ckpt"
ccd_path = "~/.boltz/mols"
diffuse_steps = 200
recycling_steps = 3
alphafold_dir = "~/alphafold3"
af3_docker_name = "alphafold3_yc"
af3_database_settings = "~/alphafold3/alphafold3_data_save"
hmmer_path = "~/.conda/envs/alphafold3_venv"
use_msa_for_af3 = False
work_dir = ""
randomly_kill_helix_feature = False
negative_helix_constant = 0.2
logmd = False
alanine_bias = False
temperature_start = 0.1
temperature_end = 0.01
alanine_bias_start = -0.5
alanine_bias_end = -0.05
target_type = "protein"


# The output top-level results directory will be organized by target.
save_dir = "/home/jupyter-yehlin/ProteinHunter/bolzgen/2vsm_redesign"
os.makedirs(save_dir, exist_ok=True)

def shallow_copy_tensor_dict(d):
    if isinstance(d, dict):
        return {k: shallow_copy_tensor_dict(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [shallow_copy_tensor_dict(x) for x in d]
    elif isinstance(d, torch.Tensor):
        return d.detach().clone()
    else:
        return d

def run_downstream_validation(save_dir):
    """
    For each binder/target design folder in `designs_dir` that contains 'high_iptm_yaml':
      run downstream tasks on all files in high_iptm_yaml.
    """
    high_iptm_yaml_dir = os.path.join(save_dir, "high_iptm_yaml")
    success_dir = os.path.join(save_dir, "1_af3_rosetta_validation")
    if os.path.exists(high_iptm_yaml_dir):
        print(f"Starting downstream validation (AlphaFold3 and Rosetta) for: {high_iptm_yaml_dir}")

        af_output_dir, af_output_apo_dir, af_pdb_dir, af_pdb_dir_apo = run_alphafold_step(
            high_iptm_yaml_dir,
            os.path.expanduser(alphafold_dir),
            af3_docker_name,
            os.path.expanduser(af3_database_settings),
            os.path.expanduser(hmmer_path),
            success_dir,
            os.path.expanduser(work_dir) or os.getcwd(),
            binder_id="A",
            gpu_id=gpu_id,
            high_iptm=True,
            use_msa_for_af3=use_msa_for_af3,
        )
        run_rosetta_step(
            success_dir,
            af_pdb_dir,
            af_pdb_dir_apo,
            binder_id="A",
            target_type=target_type,
        )

import glob
from pathlib import Path

def extract_chain_sequence_from_cif(cif_file, chain_id):
    """
    Extracts the amino acid sequence for the specified chain_id from a mmCIF file.
    Returns 1-letter code string.
    """
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    cif_dict = MMCIF2Dict(str(cif_file))
    # Standard 3-letter to 1-letter amino acid code mapping
    three_to_one_map = {
        'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
        'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
        'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
        'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
        # Selenocysteine, Pyrrolysine, etc., or uncommon can be added if desired
    }
    try:
        auth_asym_id = cif_dict['_atom_site.auth_asym_id']
        resnames = cif_dict['_atom_site.label_comp_id']
        resseqs = cif_dict['_atom_site.auth_seq_id']
        icode = cif_dict.get('_atom_site.pdbx_PDB_ins_code', [''] * len(resnames))

        seq = []
        seen = set()
        for i in range(len(resnames)):
            if auth_asym_id[i] != chain_id:
                continue
            resuid = (resseqs[i], icode[i])
            if resuid in seen:
                continue
            seen.add(resuid)
            resname = resnames[i].strip()
            aa = three_to_one_map.get(resname.upper(), "X")
            seq.append(aa)
        return "".join(seq)
    except Exception as e:
        print(f"Error parsing {cif_file} for chain {chain_id}: {e}")
        return ""

def run_design_and_validation_from_cif():
    all_target_metrics_dfs = []

    cif_dir = "/home/jupyter-yehlin/boltzgen/workbench/2vsm/final_ranked_designs/final_designs_contact/"
    cif_files = sorted(glob.glob(os.path.join(cif_dir, "*.cif")))
    if len(cif_files) == 0:
        print(f"No CIF files found in {cif_dir}")
        return

    target = "2vsm_complex"
    target_save_dir = os.path.join(save_dir, f"{target}")
    os.makedirs(target_save_dir, exist_ok=True)
    print(f"\n=== Target: {target} ===")

    # Boltz resources for this group
    no_potentials = True
    ccd_path_res = Path(ccd_path)
    ccd_lib = load_canonicals(os.path.expanduser(str(ccd_path_res)))

    predict_args = {
        "recycling_steps": recycling_steps,
        "sampling_steps": diffuse_steps,
        "diffusion_samples": 1,
        "write_confidence_summary": True,
        "write_full_pae": False,
        "write_full_pde": False,
        "max_parallel_samples": 1,
    }

    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    boltz_model = get_boltz_model(
        checkpoint=boltz_model_path,
        predict_args=predict_args,
        device=device,
        model_version=boltz_model_version,
        no_potentials=no_potentials,
        grad_enabled=grad_enabled,
    )
    designer = LigandMPNNWrapper(
        "./LigandMPNN/run.py"
    )

    target_all_binder_metrics = []

    # We'll extract target_sequence (chain B) from the first cif (assume the same across all)
    reference_cif = cif_files[0]
    target_chain_id = "B"
    binder_chain_id = "A"
    target_sequence = extract_chain_sequence_from_cif(reference_cif, target_chain_id)
    print(f"Target sequence: {target_sequence}")

    # Define contact residues you want the binder to bind to.
    constraint_target_chain = target_chain_id  # target chain is "B" for this complex
    

    for binder_idx, cif_file in enumerate(cif_files):
        binder_sequence = extract_chain_sequence_from_cif(cif_file, binder_chain_id)
        print(f"Binder sequence: {binder_sequence}")
        if not binder_sequence or not target_sequence:
            print(f"Skipping {cif_file}: could not extract sequences.")
            continue
        name = Path(cif_file).stem
        binder_length = len(binder_sequence)

        binder_save_dir = os.path.join(target_save_dir, f"binder_{binder_idx}_{name}")
        os.makedirs(binder_save_dir, exist_ok=True)

        # -- Package data for Boltz design cycles --
        target_msa = process_msa(target_chain_id, target_sequence, Path(binder_save_dir))
        sequences = [
            {
                "protein": {
                    "id": [binder_chain_id],
                    "sequence": binder_sequence,
                    "msa": "empty",
                    "cyclic": False,
                }
            },
            {
                "protein": {
                    "id": [target_chain_id],
                    "sequence": target_sequence,
                    "msa": str(target_msa),
                    "cyclic": False,
                }
            }
        ]
        data = {"sequences": sequences}
        # No templates
        print(f"\n↳ Target: {target}  Binder {binder_idx}\n    Target sequence (len={len(target_sequence)}): {target_sequence}\n    Binder sequence (len={len(binder_sequence)}): {binder_sequence}")

        clean_memory()
        model_type = "soluble_mpnn"
        all_run_metrics = []
        best_overall_run = None
        best_overall_iptm = float("-inf")
        best_overall_run_path = None

        for design_id in range(num_designs):
            run_id = str(design_id)
            run_save_dir = os.path.join(binder_save_dir, f"run_{run_id}")
            os.makedirs(run_save_dir, exist_ok=True)

            data_cp = copy.deepcopy(data)

            print(f"\n=== Starting Cycling Run {run_id} for Target {target}, Binder {binder_idx} ===")
            best_iptm = float("-inf")
            best_structure = None
            best_output = None
            best_pdb_filename = None
            best_cycle_idx = -1
            best_alanine_percentage = None
            best_seq = None
            run_metrics = {"run_id": run_id, "target_name": target, "binder_idx": binder_idx}

            binder_length = len(binder_sequence)
            # Ensure binder sequence is up-to-date for design
            for seq_entry in data_cp["sequences"]:
                if (
                    "protein" in seq_entry
                    and binder_chain_id in seq_entry["protein"]["id"]
                ):
                    seq_entry["protein"]["sequence"] = binder_sequence
                    break

            print(f"Binder initial sequence length: {binder_length}")

            # Initial pred (Cycle 0) with additional contact check.
            output, structure = run_prediction(
                data_cp,
                binder_chain_id,
                randomly_kill_helix_feature=randomly_kill_helix_feature,
                negative_helix_constant=negative_helix_constant,
                boltz_model=boltz_model,
                ccd_lib=ccd_lib,
                ccd_path=ccd_path_res,
                logmd=logmd,
                device=device,
                boltz_model_version=boltz_model_version,
                pocket_conditioning=False,
            )
            structure.atoms["coords"] = (
                output["coords"][0]
                .detach()
                .cpu()
                .numpy()[: structure.atoms["coords"].shape[0], :]
            )
            pdb_filename = f"{run_save_dir}/{name}_run_{run_id}_predicted_cycle_0.pdb"
            plddts = output["plddt"].detach().cpu().numpy()[0]
            save_pdb(structure, output["coords"], plddts, pdb_filename)
            binder_chain_idx = chain_to_number[binder_chain_id]
            pair_chains = output['pair_chains_iptm']


            if len(pair_chains) > 1:
                values = [
                    (pair_chains[binder_chain_idx][i].detach().cpu().numpy() + pair_chains[i][binder_chain_idx].detach().cpu().numpy()) / 2.0
                    for i in range(len(pair_chains)) if i != binder_chain_idx
                ]
                cycle_0_iptm = float(np.mean(values) if values else 0.0)
            else:
                cycle_0_iptm = 0.0
            run_metrics["cycle_0_iptm"] = float(cycle_0_iptm)
            run_metrics["cycle_0_plddt"] = float(
                output.get("complex_plddt", torch.tensor([0.0])).detach().cpu().numpy()[0]
            )
            run_metrics["cycle_0_iplddt"] = float(
                output.get("complex_iplddt", torch.tensor([0.0])).detach().cpu().numpy()[0]
            )
            run_metrics["cycle_0_alanine"] = binder_sequence.count("A")

            (
                iptm_values,
                plddt_values,
                iplddt_values,
                cycle_numbers,
                alanine_counts,
                seqs_this_run,
            ) = (
                [],
                [],
                [],
                [],
                [],
                [],
            )
            alanine_counts.append(binder_sequence.count("A"))
            iptm_values.append(cycle_0_iptm)
            plddt_values.append(run_metrics["cycle_0_plddt"])
            iplddt_values.append(run_metrics["cycle_0_iplddt"])
            cycle_numbers.append(0)
            seqs_this_run.append(binder_sequence)
            print(f"Cycle 0: ipTM: {cycle_0_iptm:.2f} pLDDT: {run_metrics['cycle_0_plddt']:.2f} iPLDDT: {run_metrics['cycle_0_iplddt']:.2f} Alanine count: {binder_sequence.count('A')}")

            for cycle in range(num_cycles):
                print(f"\n--- Run {run_id}, Cycle {cycle + 1} (Target {target}, Binder {binder_idx}) ---")
                alpha = (
                    alanine_bias_start
                    - (cycle / (num_cycles - 1)) * (alanine_bias_start - alanine_bias_end)
                    if num_cycles > 1
                    else alanine_bias_start
                )
                temperature = (
                    temperature_start
                    - (cycle / (num_cycles - 1)) * (temperature_start - temperature_end)
                    if num_cycles > 1
                    else temperature_start
                )
                print(f"Cycle {cycle + 1}: binder length = {binder_length}")

                design_kwargs = {
                    "pdb_file": pdb_filename,
                    "temperature": temperature,
                }
                design_kwargs["chains_to_design"] = binder_chain_id

                if cycle == 0:
                    design_kwargs["omit_AA"] = f"{omit_AA},P"
                else:
                    design_kwargs["omit_AA"] = omit_AA

                if alanine_bias:
                    design_kwargs["bias_AA"] = f"A:{alpha}"
                seq_str, logits = design_sequence(designer, model_type, **design_kwargs)
                seq = seq_str.split(":")[chain_to_number[binder_chain_id]]
                seqs_this_run.append(seq)
                assert len(seq) == binder_length, (
                    f"Sequence length mismatch: {len(seq)} != {binder_length}"
                )
                alanine_count = seq.count("A")
                alanine_percentage = (
                    alanine_count / binder_length if binder_length != 0 else 0.0
                )
                for seq_entry in data_cp["sequences"]:
                    if (
                        "protein" in seq_entry
                        and binder_chain_id in seq_entry["protein"]["id"]
                    ):
                        seq_entry["protein"]["sequence"] = seq
                        break

                alanine_counts.append(alanine_count)
                output, structure = run_prediction(
                    data_cp,
                    binder_chain_id,
                    seq=seq,
                    randomly_kill_helix_feature=randomly_kill_helix_feature if cycle == 0 else False,
                    negative_helix_constant=negative_helix_constant if cycle == 0 else 0.0,
                    boltz_model=boltz_model,
                    ccd_lib=ccd_lib,
                    ccd_path=ccd_path_res,
                    logmd=False,
                    device=device,
                )

                current_chain_idx = chain_to_number[binder_chain_id]
                pair_chains = output['pair_chains_iptm']
                if len(pair_chains) > 1:
                    values = [
                        (pair_chains[current_chain_idx][i].detach().cpu().numpy() + pair_chains[i][current_chain_idx].detach().cpu().numpy()) / 2.0
                        for i in range(len(pair_chains)) if i != current_chain_idx
                    ]
                    current_iptm = float(np.mean(values) if values else 0.0)
                else:
                    current_iptm = 0.0
                if alanine_percentage <= 0.20 and current_iptm > best_iptm:
                    best_iptm = current_iptm
                    best_structure = copy.deepcopy(structure)
                    best_output = shallow_copy_tensor_dict(output)
                    best_pdb_filename = (
                        f"{run_save_dir}/{name}_run_{run_id}_best_structure.pdb"
                    )
                    best_seq = seq
                    best_plddts = best_output["plddt"].detach().cpu().numpy()[0]
                    save_pdb(
                        best_structure,
                        best_output["coords"],
                        best_plddts,
                        best_pdb_filename,
                    )
                    best_cycle_idx = cycle + 1
                    best_alanine_percentage = alanine_percentage

                iptm_values.append(current_iptm)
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
                plddt_values.append(curr_plddt)
                iplddt_values.append(curr_iplddt)
                cycle_numbers.append(cycle + 1)

                run_metrics[f"cycle_{cycle + 1}_iptm"] = float(current_iptm)
                run_metrics[f"cycle_{cycle + 1}_plddt"] = float(curr_plddt)
                run_metrics[f"cycle_{cycle + 1}_iplddt"] = float(curr_iplddt)
                run_metrics[f"cycle_{cycle + 1}_alanine"] = int(alanine_count)

                print(
                    f"Run {run_id}, Cycle {cycle + 1} sequence (len={binder_length}): {seq}"
                )
                print(
                    f"ipTM: {iptm_values[-1]:.2f} pLDDT: {plddt_values[-1]:.2f} iPLDDT: {iplddt_values[-1]:.2f} Alanine count: {alanine_counts[-1]}"
                )
                pdb_filename = f"{run_save_dir}/{name}_run_{run_id}_predicted_cycle_{cycle + 1}.pdb"
                plddts = output["plddt"].detach().cpu().numpy()[0]
                save_pdb(structure, output["coords"], plddts, pdb_filename)
                clean_memory()

                last_cycle_iptm = run_metrics.get(f"cycle_{cycle + 1}_iptm", 0.0)
                if alanine_percentage <= 0.20:
                    high_iptm = last_cycle_iptm > high_iptm_threshold
                else:
                    high_iptm = False

                save_yaml_this_design = high_iptm
                if save_yaml_this_design:
                    high_iptm_yaml_dir = os.path.join(target_save_dir, "high_iptm_yaml")
                    os.makedirs(high_iptm_yaml_dir, exist_ok=True)
                    yaml_filename = os.path.join(
                        high_iptm_yaml_dir,
                        f"{name}_{target}_binder_{binder_idx}_run_{run_id}_cycle_{cycle + 1}_output.yaml",
                    )
                    with open(yaml_filename, "w") as f:
                        yaml.dump(data_cp, f, default_flow_style=False)
                    print(
                        f"✅ Saved run {run_id} cycle {cycle + 1} YAML to {yaml_filename} (iptm={last_cycle_iptm:.3f}, alanine%={alanine_percentage * 100:.1f})"
                    )
                else:
                    if last_cycle_iptm > high_iptm_threshold:
                        print(
                            f"⛔️ Skipped saving to high iptm: Run {run_id} Cycle {cycle + 1} (alanine%={alanine_percentage * 100:.1f})"
                        )

            # Visualization/metrics only for best designs with <= 20% alanine
            if (
                best_structure is not None
                and best_output is not None
                and best_pdb_filename is not None
                and best_alanine_percentage is not None
                and best_alanine_percentage <= 0.20
            ):
                print(
                    f"\n🔝 Visualizing best structure for run {run_id} (Highest ipTM: {best_iptm:.3f}, alanine%={best_alanine_percentage * 100:.1f})\n→ {best_pdb_filename}"
                )
                plot_from_pdb(best_pdb_filename)
            else:
                print(
                    f"\nNo structure was generated for run {run_id} (no eligible best design with <= 20% alanine)."
                )

            if (
                best_alanine_percentage is not None
                and best_alanine_percentage <= 0.20
                and best_iptm > best_overall_iptm
            ):
                best_overall_run = {
                    "structure": best_structure,
                    "output": best_output,
                    "pdb_filename": best_pdb_filename,
                    "run_id": run_id,
                    "cycle": best_cycle_idx,
                    "sequence": best_seq,
                    "plddt": float(
                        best_output.get("complex_plddt", torch.tensor([0.0]))
                        .detach()
                        .cpu()
                        .numpy()[0]
                    ),
                    "iptm": float(best_iptm),
                    "run_save_dir": run_save_dir,
                }
                best_overall_iptm = best_iptm
                best_overall_run_path = best_pdb_filename

            if best_alanine_percentage is not None and best_alanine_percentage <= 0.20:
                run_metrics["best_iptm"] = float(best_iptm)
                run_metrics["best_cycle"] = best_cycle_idx
                run_metrics["best_plddt"] = float(
                    best_output.get("complex_plddt", torch.tensor([0.0]))
                    .detach()
                    .cpu()
                    .numpy()[0]
                )
            else:
                run_metrics["best_iptm"] = float("nan")
                run_metrics["best_cycle"] = None
                run_metrics["best_plddt"] = float("nan")
            all_run_metrics.append(run_metrics)

            # Plot per-run figure to run subfolder
            if plot:
                import matplotlib.pyplot as plt

                fig, axs = plt.subplots(1, 4, figsize=(12, 3))
                colors = ["#9B59B6", "#E94560", "#FF7F11", "#2ECC71"]
                metrics = [
                    (
                        "iPTM",
                        [
                            run_metrics.get(f"cycle_{i}_iptm", float("nan"))
                            for i in range(num_cycles + 1)
                        ],
                        0,
                        1,
                        "{:.3f}",
                    ),
                    (
                        "pLDDT",
                        [
                            run_metrics.get(f"cycle_{i}_plddt", float("nan"))
                            for i in range(num_cycles + 1)
                        ],
                        0,
                        1,
                        "{:.1f}",
                    ),
                    (
                        "iPLDDT",
                        [
                            run_metrics.get(f"cycle_{i}_iplddt", float("nan"))
                            for i in range(num_cycles + 1)
                        ],
                        0,
                        1,
                        "{:.1f}",
                    ),
                    (
                        "Alanine Count",
                        [
                            run_metrics.get(f"cycle_{i}_alanine", float("nan"))
                            for i in range(num_cycles + 1)
                        ],
                        0,
                        max(
                            [
                                run_metrics.get(f"cycle_{i}_alanine", 0)
                                for i in range(num_cycles + 1)
                            ]
                        )
                        + 2
                        if alanine_counts
                        else 10,
                        "{}",
                    ),
                ]
                design_cycles = list(range(num_cycles + 1))
                for ax, (label, values, ymin, ymax, fmt), color in zip(
                    axs, metrics, colors
                ):
                    ax.plot(
                        design_cycles,
                        values,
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
                    for x, y in zip(design_cycles, values):
                        ax.annotate(
                            fmt.format(y) if not pd.isnull(y) else "",
                            (x, y),
                            textcoords="offset points",
                            xytext=(0, 8),
                            ha="center",
                            fontsize=9,
                        )
                plt.tight_layout()
                plt.savefig(
                    f"{run_save_dir}/{name}_run_{run_id}_design_cycle_results.png", dpi=300
                )
                plt.close()

        # Save metrics for this binder/target
        columns = ["target_name", "binder_idx", "run_id"]
        for i in range(num_cycles + 1):
            columns.extend(
                [
                    f"cycle_{i}_iptm",
                    f"cycle_{i}_plddt",
                    f"cycle_{i}_iplddt",
                    f"cycle_{i}_alanine",
                ]
            )
        columns.extend(["best_iptm", "best_cycle", "best_plddt"])

        summary_csv = os.path.join(binder_save_dir, f"summary_runs_target_{target}_binder_{binder_idx}.csv")
        df_binder = pd.DataFrame(all_run_metrics)
        for col in columns:
            if col not in df_binder.columns:
                df_binder[col] = float("nan")
        df_binder = df_binder[columns]
        df_binder.to_csv(summary_csv, index=False)
        print(f"\n✅ All run/cycle metrics for target {target}, binder {binder_idx} saved to {summary_csv}")
        target_all_binder_metrics.append(df_binder)

        # ==== Validation Loop (End-to-end) for Best Sequence ====
        if best_overall_run is not None:
            print(f"\n🔬 Validation: Predicting structure for best sequence from runs (run {best_overall_run['run_id']}, cycle {best_overall_run['cycle']})")
            best_seq = best_overall_run['sequence']
            best_seq_fasta_file = os.path.join(binder_save_dir, f"best_design_seq_target_{target}_binder_{binder_idx}.fasta")
            with open(best_seq_fasta_file, "w") as f:
                f.write(f">{target}_binder_{binder_idx}_best\n{best_seq}\n")

            # Prepare simple complex YAML for validation
            val_yaml_data = {
                "sequences": [
                    {"protein": {"id": [binder_chain_id], "sequence": best_seq, "msa": "empty", "cyclic": False}},
                    {"protein": {"id": [target_chain_id], "sequence": target_sequence, "msa": str(target_msa), "cyclic": False}},
                ]
            }
            val_yaml_file = os.path.join(binder_save_dir, f"best_design_complex_target_{target}_binder_{binder_idx}.yaml")
            with open(val_yaml_file, "w") as f:
                yaml.dump(val_yaml_data, f, default_flow_style=False)

            # Predict with Boltz/AF (and/or Rosetta): this block can be customized for multi-method validation

            # Run Boltz prediction on best design (no constraints, best freq from design)
            print(f"\nPredicting best designed sequence with Boltz for validation...")
            output_val, structure_val = run_prediction(
                val_yaml_data,
                binder_chain_id,
                boltz_model=boltz_model,
                ccd_lib=ccd_lib,
                ccd_path=ccd_path_res,
                device=device,
                logmd=logmd,
                boltz_model_version=boltz_model_version,
            )
            pdb_val_file = os.path.join(binder_save_dir, f"best_design_complex_target_{target}_binder_{binder_idx}_boltz_pred.pdb")
            plddts_val = output_val["plddt"].detach().cpu().numpy()[0]
            save_pdb(structure_val, output_val["coords"], plddts_val, pdb_val_file)
            print(f"✅ Saved boltz validation pdb: {pdb_val_file}")
        run_downstream_validation(target_save_dir)

    # After all binder designs for this target, merge
    if target_all_binder_metrics:
        merged_summary_csv = os.path.join(target_save_dir, f"summary_all_binder_runs_{target}.csv")
        merged_df = pd.concat(target_all_binder_metrics, axis=0, ignore_index=True)
        merged_df.to_csv(merged_summary_csv, index=False)
        print(f"\n✅ Merged metrics for target {target} saved to {merged_summary_csv}")
    all_target_metrics_dfs.extend(target_all_binder_metrics)

    # After all targets, merge into a master summary
    if all_target_metrics_dfs:
        master_summary_csv = os.path.join(save_dir, "summary_all_targets_and_binders.csv")
        master_df = pd.concat(all_target_metrics_dfs, axis=0, ignore_index=True)
        master_df.to_csv(master_summary_csv, index=False)
        print(f"\n✅ Merged metrics for all targets and all binders saved to {master_summary_csv}")

if __name__ == "__main__":
    run_design_and_validation_from_cif()

