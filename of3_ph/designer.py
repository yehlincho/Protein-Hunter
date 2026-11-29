#!/usr/bin/env python
"""
OpenFold3 Protein Hunter Designer

Iterative binder design loop using OpenFold3 as the structure predictor
and LigandMPNN / NAMPNN for sequence design.

Usage (CLI):
    python of3_ph/designer.py \\
        --output-dir ./results_of3 \\
        --protein-seq MTEYKLVVV... \\
        --protein-id B \\
        --num-designs 5 \\
        --num-cycles 7 \\
        --num-mpnn-samples 2

Install OpenFold3 first:
    pip install openfold3 && setup_openfold
"""

# Resolve `openfold3` to the repo's vendored tree before anything imports it.
# Run as a script, sys.path[0] is of3_ph/, not the repo root, so add it first.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import of3_ph._vendor  # noqa: F401  (import for side effect: sys.path)
import argparse
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_script_dir = os.path.dirname(os.path.realpath(__file__))
_root_dir = os.path.dirname(_script_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

from LigandMPNN.wrapper import LigandMPNNWrapper
from NAMPNN.wrapper import NAMPNNWrapper
from of3_ph.folding import resolve_protein_chain_ids, build_of3_query, run_of3_predict, _make_initial_sequence, process_msa_for_of3
from of3_ph.metrics import get_metrics, align_and_calculate_rmsd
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


# ── Metric direction tables (shared with AF3/Boltz/Chai pipelines) ─────────
higher_is_better_metrics = [
    "ipsae_max", "ipsae_min", "ipsae_mean", "lis",
    "complex_plddt", "complex_iplddt", "ptm", "iptm",
    "interface_sc", "interface_packstat",
    "averaged_ipAE_skewness", "AB_ipAE_skewness",
    "BA_ipAE_skewness", "mpnn_perplexity_skewness", "max_ipsae_min",
    "pAE_skewness",
]
lower_is_better_metrics = [
    "complex_pde", "complex_ipde",
    "separated_interface_energy_ratio", "separated_interface_energy",
    "interface_dG", "interface_dSASA", "interface_dG_SASA_ratio",
    "interface_interface_hbonds",
    "averaged_ipAE_mean", "averaged_ipAE_geometric_mean",
    "averaged_ipAE_harmonic_mean", "averaged_ipAE_min",
    "averaged_ipAE_Q1", "averaged_ipAE_median",
    "averaged_ipAE_Q3", "averaged_ipAE_max",
    "AB_ipAE_mean", "AB_ipAE_geometric_mean",
    "AB_ipAE_harmonic_mean", "AB_ipAE_min",
    "AB_ipAE_Q1", "AB_ipAE_median", "AB_ipAE_Q3", "AB_ipAE_max",
    "BA_ipAE_mean", "BA_ipAE_geometric_mean",
    "BA_ipAE_harmonic_mean", "BA_ipAE_min",
    "BA_ipAE_Q1", "BA_ipAE_median", "BA_ipAE_Q3", "BA_ipAE_max",
    "mpnn_perplexity_min", "mpnn_perplexity_Q1",
    "mpnn_perplexity_median", "mpnn_perplexity_Q3", "mpnn_perplexity_max",
    "pae_mean", "mpnn_score",
    "pAE_mean", "pAE_geometric_mean", "pAE_harmonic_mean",
    "pAE_min", "pAE_Q1", "pAE_median", "pAE_Q3", "pAE_max",
]


def _parse_list(value: str) -> list:
    return [v.strip() for v in value.replace(":", ",").split(",") if v.strip()]


def _select_metric(metrics: list, probs=None) -> str:
    if probs is not None:
        p = np.array(probs, dtype=float)
        p /= p.sum()
        return np.random.choice(metrics, p=p)
    return np.random.choice(metrics)


def _make_list(param) -> list:
    if isinstance(param, list):
        return param
    if not param:
        return []
    if isinstance(param, str) and ("," in param or ":" in param):
        return [v.strip() for v in param.replace(":", ",").split(",") if v.strip()]
    return [param]


# ── Argument parser ─────────────────────────────────────────────────────────

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="OpenFold3 Protein Hunter Designer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model / checkpoint
    mdl = parser.add_argument_group("Model Configuration")
    mdl.add_argument("--ckpt-path", "--ckpt_path", default=None, dest="ckpt_path",
                     help="Path to OpenFold3 checkpoint. Uses default (~/.openfold3/) if omitted.")
    mdl.add_argument("--gpu-id", "--gpu_id", type=int, default=0, dest="gpu_id",
                     help="GPU index (CUDA_VISIBLE_DEVICES).")
    mdl.add_argument("--num-diffusion-samples", "--num_diffusion_samples",
                     type=int, default=1, dest="num_diffusion_samples",
                     help="Diffusion samples per OF3 call.")
    mdl.add_argument("--mpnn-device", "--mpnn_device", default="cuda:0", dest="mpnn_device",
                     help="Device for LigandMPNN/NAMPNN.")
    mdl.add_argument("--mpnn-checkpoint", "--mpnn_checkpoint",
                     default=f"{_script_dir}/../LigandMPNN/model_params/proteinmpnn_v_48_002.pt",
                     dest="mpnn_checkpoint", help="Path to MPNN checkpoint.")
    mdl.add_argument("--mpnn-type", "--mpnn_type", default="protein_mpnn",
                     dest="mpnn_type", help="MPNN model variant.")

    # Design settings
    des = parser.add_argument_group("Design Settings")
    des.add_argument("--output-dir", "--output_dir", default="./of3_results", dest="output_dir")
    des.add_argument("--batch-id", "--batch_id", type=int, default=None, dest="batch_id")
    des.add_argument("--num-designs", "--num_designs", type=int, default=10, dest="num_designs")
    des.add_argument("--num-cycles", "--num_cycles", type=int, default=6, dest="num_cycles")
    des.add_argument("--min-protein-length", "--min_protein_length", type=int,
                     default=100, dest="min_protein_length")
    des.add_argument("--max-protein-length", "--max_protein_length", type=int,
                     default=150, dest="max_protein_length")
    des.add_argument("--binder-chain", "--binder_chain", default="A", dest="binder_chain")
    des.add_argument("--binder-type", "--binder_type", default="protein", dest="binder_type",
                     choices=["protein", "antibody", "dna", "rna"])
    des.add_argument("--cdr-percent-X", "--cdr_percent_X", type=float, default=100.0,
                     dest="cdr_percent_X",
                     help="%% of CDR positions masked for antibody redesign (framework stays fixed)")
    des.add_argument("--binder-sequence", "--binder_sequence", default="", dest="binder_sequence")
    des.add_argument("--percent-X", "--percent_X", type=float, default=70.0, dest="percent_X")
    des.add_argument("--min-percent-X", "--min_percent_X", type=float, default=None, dest="min_percent_X")
    des.add_argument("--max-percent-X", "--max_percent_X", type=float, default=None, dest="max_percent_X")
    des.add_argument("--high-iptm-threshold", "--high_iptm_threshold", type=float,
                     default=0.8, dest="high_iptm_threshold")
    des.add_argument("--high-plddt-threshold", "--high_plddt_threshold", type=float,
                     default=0.8, dest="high_plddt_threshold")
    des.add_argument("--high-ipsae-threshold", "--high_ipsae_threshold", type=float,
                     default=0.7, dest="high_ipsae_threshold")
    des.add_argument("--max-alanine-percentage", "--max_alanine_percentage", type=float,
                     default=0.20, dest="max_alanine_percentage")

    # Target specification
    tgt = parser.add_argument_group("Target Specification")
    tgt.add_argument("--protein-id", "--protein_id", default="", dest="protein_id",
                     help="Chain ID(s) for target proteins (colon/comma-separated).")
    tgt.add_argument("--protein-seq", "--protein_seq", default="", dest="protein_seq",
                     help="Target protein sequence(s) (colon/comma-separated).")
    tgt.add_argument("--protein-msa", "--protein_msa", default="", dest="protein_msa",
                     help="'mmseqs' to run ColabFold mmseqs2 for each target chain, "
                          "or colon/comma-separated paths to existing .a3m files.")
    tgt.add_argument("--nucleic-type", "--nucleic_type", default="dna", dest="nucleic_type")
    tgt.add_argument("--nucleic-id", "--nucleic_id", default="B", dest="nucleic_id")
    tgt.add_argument("--nucleic-seq", "--nucleic_seq", default="", dest="nucleic_seq")
    tgt.add_argument("--ligand-id", "--ligand_id", default="B", dest="ligand_id")
    tgt.add_argument("--ligand-smiles", "--ligand_smiles", default="", dest="ligand_smiles")
    tgt.add_argument("--ligand-ccd", "--ligand_ccd", default="", dest="ligand_ccd")

    # MPNN design parameters
    mpnn = parser.add_argument_group("MPNN Design Parameters")
    mpnn.add_argument("--num-mpnn-samples", "--num_mpnn_samples", type=int,
                      default=2, dest="num_mpnn_samples")
    mpnn.add_argument("--bias-start", "--bias_start", default="A:-0.5", dest="bias_start")
    mpnn.add_argument("--bias-end", "--bias_end", default="A:0.0", dest="bias_end")
    mpnn.add_argument("--temperature-start", "--temperature_start", type=float,
                      default=0.1, dest="temperature_start")
    mpnn.add_argument("--temperature-end", "--temperature_end", type=float,
                      default=0.1, dest="temperature_end")

    # Metrics
    mtr = parser.add_argument_group("Metrics")
    mtr.add_argument("--selection-metric", "--selection_metric", type=_parse_list,
                     default=["ipsae_min"], dest="selection_metric")
    mtr.add_argument("--selection-metric-probability", "--selection_metric_probability",
                     type=_parse_list, default=None, dest="selection_metric_probability")
    mtr.add_argument("--include-per-residue-perplexity", "--include_per_residue_perplexity",
                     action="store_true", default=False, dest="include_per_residue_perplexity")

    return parser.parse_args()


# ── Bias-schedule helper ────────────────────────────────────────────────────

def _bias_at_cycle(bias_start: str, bias_end: str, cycle: int, num_cycles: int) -> str:
    """Linearly interpolate MPNN amino-acid bias from start to end over cycles."""
    if not bias_start:
        return ""
    def _parse_bias(s):
        out = {}
        for tok in s.split(","):
            tok = tok.strip()
            if ":" in tok:
                aa, val = tok.split(":", 1)
                out[aa.strip()] = float(val)
        return out
    t = cycle / max(num_cycles - 1, 1)
    bs = _parse_bias(bias_start)
    be = _parse_bias(bias_end)
    merged = {aa: bs.get(aa, 0) * (1 - t) + be.get(aa, 0) * t
              for aa in set(bs) | set(be)}
    return ",".join(f"{aa}:{v:.4f}" for aa, v in merged.items())


# ── Core design loop ─────────────────────────────────────────────────────────

def run_design_cycles(
    designer,
    args,
    output_path: str,
    batch_id=None,
    iteration=None,
    num_cycles: int = 5,
    binder_chain: str = "A",
    binder_sequence: str = "",
    design_protein_length: int = 120,
    protein_ids: list = None,
    protein_seqs: list = None,
    nucleic_ids: list = None,
    nucleic_seqs: list = None,
    nucleic_types: list = None,
    ligand_ids: list = None,
    ligand_smiles: list = None,
    ligand_ccd: list = None,
    seed: int = None,
    num_mpnn_samples: int = 2,
    model_type: str = "protein_mpnn",
    mpnn_fixed_residues: str = "",  # antibody: framework held fixed, CDRs redesigned
    temperature_start: float = 0.1,
    temperature_end: float = 0.1,
    bias_start: str = "",
    bias_end: str = "",
    selection_metrics: list = None,
    selection_metric_probabilities=None,
    include_per_residue_perplexity: bool = False,
    binder_type: str = "protein",
    high_iptm_threshold: float = 0.8,
    high_plddt_threshold: float = 0.8,
    high_ipsae_threshold: float = 0.7,
    percent_X: float = 100.0,
    max_alanine_percentage: float = 0.20,
    gpu_id: int = 0,
    ckpt_path=None,
    num_diffusion_samples: int = 1,
    protein_msa_paths: dict | None = None,
):
    selection_metrics = selection_metrics or ["ipsae_min"]
    protein_ids = protein_ids or []
    protein_seqs = protein_seqs or []
    nucleic_ids = nucleic_ids or []
    nucleic_seqs = nucleic_seqs or []
    nucleic_types = nucleic_types or []
    ligand_ids = ligand_ids or []
    ligand_smiles = ligand_smiles or []
    ligand_ccd = ligand_ccd or []
    seed = seed or random.randint(1, int(1e6))

    batch_name = f"batch-{batch_id}_" if batch_id is not None else ""
    iter_name = f"iteration-{iteration}" if iteration is not None else "iteration-0"
    run_dir = Path(output_path) / f"design_{batch_name}{iter_name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    output_dirs = create_output_directories(output_path)
    high_quality_csv_path = get_csv_path(output_path)

    total_target_ids = list(set(protein_ids + nucleic_ids + ligand_ids))

    # ── Cycle 0: initial fold ──────────────────────────────────────
    if not binder_sequence:
        # Nucleic binders need a nucleotide seed, not an amino-acid one.
        binder_sequence = _make_initial_sequence(design_protein_length, percent_X,
                                                 binder_type=binder_type)

    query_name = f"design_{batch_name}{iter_name}_cycle0"
    query = build_of3_query(
        query_name=query_name,
        binder_seq=binder_sequence,
        binder_chain=binder_chain,
        protein_seqs=protein_seqs,
        protein_ids=protein_ids,
        protein_msa_paths=protein_msa_paths,
        nucleic_seqs=nucleic_seqs,
        nucleic_ids=nucleic_ids,
        nucleic_types=nucleic_types,
        ligand_smiles=ligand_smiles,
        ligand_ccd=ligand_ccd,
        ligand_ids=ligand_ids,
        seed=seed,
        use_msas=bool(protein_msa_paths),
        # binder chain is a nucleic chain when --binder-type is dna/rna
        binder_type=binder_type,
    )

    print(f"[OF3] Cycle 0 — initial fold ({binder_chain}: {binder_sequence[:20]}...)")
    paths = run_of3_predict(
        query_dict=query,
        output_dir=str(run_dir / "of3_out"),
        query_name=query_name,
        seed=seed,
        num_diffusion_samples=num_diffusion_samples,
        gpu_id=gpu_id,
        ckpt_path=ckpt_path,
    )
    init_pdb = str(run_dir / "cycle-0.pdb")
    shutil.copyfile(paths["structure"], init_pdb)

    # ── Design cycles ──────────────────────────────────────────────
    current_pdb = init_pdb
    design_metrics_all: list = []

    for cycle in range(num_cycles):
        temperature = temperature_start - (cycle / max(num_cycles - 1, 1)) * (
            temperature_start - temperature_end
        )
        mpnn_bias = _bias_at_cycle(bias_start, bias_end, cycle, num_cycles)

        print(f"\n[OF3] Cycle {cycle + 1}/{num_cycles}  T={temperature:.3f}")

        if binder_type in ("dna", "rna"):
            # The percent_X seed masks bases to 'N', so OF3 writes them out as the
            # unknown-nucleotide residues N / DN. NAMPNN cannot parse those, so map
            # them onto a canonical base before design (same patch as af3_ph).
            with open(current_pdb) as _f:
                _lines = _f.readlines()
            with open(current_pdb, "w") as _f:
                for _line in _lines:
                    if _line.startswith(("ATOM", "HETATM")):
                        _resname = _line[17:20].strip()
                        if _resname == "N":        # unknown ribonucleotide
                            _line = _line[:17] + "  A" + _line[20:]
                        elif _resname == "DN":     # unknown deoxyribonucleotide
                            _line = _line[:17] + " DA" + _line[20:]
                    _f.write(_line)

        # Run MPNN on current structure
        # The "--" prefix is required: LigandMPNN's argparse rejects a bare key as
        # positional, which silently drops the constraint and redesigns the framework.
        _extra = {"--fixed_residues": mpnn_fixed_residues} if mpnn_fixed_residues else None
        seqs, mpnn_output = designer.run(
            pdb_path=current_pdb,
            model_type=model_type,
            chains_to_design=binder_chain,
            temperature=temperature,
            bias_AA=mpnn_bias,
            seed=seed,
            num_samples=num_mpnn_samples,
            extra_args=_extra,
        )

        # Translate NAMPNN output if needed
        if binder_type == "dna":
            seqs = [s.split("/")[0].translate(str.maketrans("acgtx", "ACGTN")) for s in seqs]
        elif binder_type == "rna":
            seqs = [s.split("/")[0].translate(str.maketrans("bdhuy", "ACGUN")) for s in seqs]
        else:
            seqs = [s.split(":")[0] for s in seqs]

        selection_metric = _select_metric(
            selection_metrics, selection_metric_probabilities
        ) if (protein_seqs or nucleic_seqs or ligand_smiles or ligand_ccd) else "pae_mean"

        sample_path = run_dir / f"cycle-{cycle + 1}_samples"
        sample_path.mkdir(parents=True, exist_ok=True)
        cycle_metrics_rows: list = []

        for seq_idx, seq in enumerate(seqs):
            cycle_start = time.time()

            query_name_s = f"design_{batch_name}{iter_name}_cycle{cycle + 1}_s{seq_idx}"
            query_s = build_of3_query(
                query_name=query_name_s,
                binder_seq=seq,
                binder_chain=binder_chain,
                protein_seqs=protein_seqs,
                protein_ids=protein_ids,
                protein_msa_paths=protein_msa_paths,
                nucleic_seqs=nucleic_seqs,
                nucleic_ids=nucleic_ids,
                nucleic_types=nucleic_types,
                ligand_smiles=ligand_smiles,
                ligand_ccd=ligand_ccd,
                ligand_ids=ligand_ids,
                seed=seed,
                use_msas=bool(protein_msa_paths),
                # NAMPNN-designed seq for dna/rna must be declared as a nucleic chain
                binder_type=binder_type,
            )

            paths_s = run_of3_predict(
                query_dict=query_s,
                output_dir=str(sample_path / "of3_out"),
                query_name=query_name_s,
                seed=seed,
                num_diffusion_samples=num_diffusion_samples,
                gpu_id=gpu_id,
                ckpt_path=ckpt_path,
            )
            sample_pdb = str(sample_path / f"sample_{seq_idx}.pdb")
            shutil.copyfile(paths_s["structure"], sample_pdb)

            chain_b_seq = ":".join(
                [s for s in protein_seqs + nucleic_seqs + ligand_smiles + ligand_ccd if s]
            )

            identifier = {
                "batch_id": batch_id if batch_id is not None else float("nan"),
                "iteration": iteration if iteration is not None else float("nan"),
                "cycle": cycle + 1,
                "seed": seed,
                "mpnn_sample_idx": seq_idx,
                "binder_seq": seq,
                "sample_pdb_name": sample_pdb,
                "mpnn_aa_bias": mpnn_bias,
                "mpnn_temperature": temperature,
                "selection_metric": selection_metric,
                "mpnn_score": 0,
            }

            metrics = get_metrics(
                pdb_path=sample_pdb,
                conf_aggregated_path=paths_s["conf_aggregated"],
                conf_full_path=paths_s["conf_full"],
                binder_chain=binder_chain,
                chain_a_seq=seq,
                chain_b_seq=chain_b_seq,
                mpnn_logits=None,
                identifier_dict=identifier,
                include_per_residue_perplexity=include_per_residue_perplexity,
            )

            # Backbone RMSD vs initial structure (protein binder only)
            if binder_type == "protein" and protein_seqs:
                try:
                    rmsd_res = align_and_calculate_rmsd(
                        pdb1_path=init_pdb,
                        pdb2_path=sample_pdb,
                        align_chain="B" if protein_seqs else "A",
                        rmsd_chain="A",
                        backbone_only=True,
                    )
                    metrics["ChainA_backbone_RMSD"] = rmsd_res["aligned_rmsd"]
                    metrics["ChainA_Ca_RMSD"] = rmsd_res["ca_rmsd"]
                    metrics["ChainB_alignment_RMSD"] = rmsd_res["align_chain_rmsd"]
                except Exception as e:
                    print(f"[OF3] RMSD calculation failed: {e}")

            # Alanine filter
            if binder_type == "protein":
                ala_pct = seq.count("A") / max(len(seq), 1)
                metrics["alanine_count"] = seq.count("A")
                metrics["alanine_percentage"] = ala_pct
            else:
                ala_pct = 0.0
                metrics["alanine_count"] = 0
                metrics["alanine_percentage"] = 0.0

            metrics["apo_plddt"] = None
            metrics["apo_rmsd"] = None
            metrics["cycle_duration"] = time.time() - cycle_start

            cycle_metrics_rows.append(metrics)

            if binder_type == "protein" and ala_pct > max_alanine_percentage:
                print(f"[OF3] Skipping: alanine {ala_pct:.1%} > {max_alanine_percentage:.1%}")
                continue

            # ── High-quality gate ──────────────────────────────────
            plddt_val = metrics.get("plddt", 0.0)
            plddt_score = norm_plddt(plddt_val)
            plddt_ok = plddt_score is not None and plddt_score > high_plddt_threshold

            _ipsae_like = {"ipsae_min", "ipsae_max", "ipsae_mean", "max_ipsae_min"}

            def _metric_ok():
                if selection_metric in _ipsae_like:
                    return metrics.get("ipsae_min", 0.0) > high_ipsae_threshold
                elif selection_metric in ("complex_plddt", "complex_iplddt"):
                    score = norm_plddt(metrics.get(selection_metric))
                    return score is not None and score > high_plddt_threshold
                elif selection_metric in higher_is_better_metrics:
                    return metrics.get(selection_metric, 0.0) > high_iptm_threshold
                elif selection_metric in lower_is_better_metrics:
                    return metrics.get(selection_metric, 1e9) < high_ipsae_threshold
                return metrics.get("iptm", 0.0) > high_iptm_threshold

            is_hq = plddt_ok and _metric_ok()

            if is_hq and binder_type == "protein":
                # Apo fold (binder alone)
                query_apo = build_of3_query(
                    query_name=f"{query_name_s}_apo",
                    binder_seq=seq,
                    binder_chain=binder_chain,
                    seed=seed,
                    use_msas=False,
                    binder_type=binder_type,
                )
                try:
                    paths_apo = run_of3_predict(
                        query_dict=query_apo,
                        output_dir=str(sample_path / "of3_out_apo"),
                        query_name=f"{query_name_s}_apo",
                        seed=seed,
                        num_diffusion_samples=num_diffusion_samples,
                        gpu_id=gpu_id,
                        ckpt_path=ckpt_path,
                    )
                    apo_pdb = str(sample_path / f"apo_sample_{seq_idx}.pdb")
                    shutil.copyfile(paths_apo["structure"], apo_pdb)

                    import json as _json
                    with open(paths_apo["conf_aggregated"]) as _f:
                        _apo_agg = _json.load(_f)
                    apo_plddt = float(_apo_agg.get("avg_plddt", 0.0))

                    rmsd_apo = align_and_calculate_rmsd(
                        pdb1_path=sample_pdb,
                        pdb2_path=apo_pdb,
                        align_chain="A",
                        rmsd_chain="A",
                        backbone_only=True,
                    )
                    metrics["apo_plddt"] = apo_plddt
                    metrics["apo_rmsd"] = rmsd_apo["aligned_rmsd"]

                    if rmsd_apo["aligned_rmsd"] < 2.5 and norm_plddt(apo_plddt) > high_plddt_threshold:
                        _save_hq_structure(
                            metrics=metrics,
                            sample_pdb=sample_pdb,
                            output_dirs=output_dirs,
                            high_quality_csv_path=high_quality_csv_path,
                            batch_id=batch_id,
                            iteration=iteration,
                            cycle=cycle,
                            seq_idx=seq_idx,
                            seed=seed,
                            seq=seq,
                            temperature=temperature,
                            mpnn_bias=mpnn_bias,
                            model_type=model_type,
                            selection_metric=selection_metric,
                            protein_seqs=protein_seqs,
                            ligand_smiles_list=ligand_smiles,
                            ligand_ccd_list=ligand_ccd,
                            nucleic_seqs=nucleic_seqs,
                            nucleic_types=nucleic_types,
                            apo_plddt=norm_plddt(apo_plddt),
                            apo_rmsd=rmsd_apo["aligned_rmsd"],
                        )
                    else:
                        print(f"[OF3] Not saving: apo pLDDT={apo_plddt:.3f} RMSD={rmsd_apo['aligned_rmsd']:.3f}")
                except Exception as e:
                    print(f"[OF3] Apo fold failed: {e}")

            elif is_hq:
                _save_hq_structure(
                    metrics=metrics,
                    sample_pdb=sample_pdb,
                    output_dirs=output_dirs,
                    high_quality_csv_path=high_quality_csv_path,
                    batch_id=batch_id,
                    iteration=iteration,
                    cycle=cycle,
                    seq_idx=seq_idx,
                    seed=seed,
                    seq=seq,
                    temperature=temperature,
                    mpnn_bias=mpnn_bias,
                    model_type=model_type,
                    selection_metric=selection_metric,
                    protein_seqs=protein_seqs,
                    ligand_smiles_list=ligand_smiles,
                    ligand_ccd_list=ligand_ccd,
                    nucleic_seqs=nucleic_seqs,
                    nucleic_types=nucleic_types,
                )

        # ── Select best sample for next cycle ─────────────────────
        cycle_df = pd.DataFrame(cycle_metrics_rows)
        cycle_df["selected"] = False

        # Compute max_ipsae_min for multi-target runs
        if len(total_target_ids) > 1 and selection_metric == "ipsae_min":
            ipsae_cols = [f"ipsae_min_A{pid}" for pid in total_target_ids
                         if f"ipsae_min_A{pid}" in cycle_df.columns]
            if ipsae_cols:
                cycle_df["max_ipsae_min"] = cycle_df[ipsae_cols].max(axis=1)
                selection_metric = "max_ipsae_min"

        sort_asc = selection_metric in lower_is_better_metrics
        sort_col = selection_metric if selection_metric in cycle_df.columns else "plddt"
        cycle_df = cycle_df.sort_values(by=sort_col, ascending=sort_asc).reset_index(drop=True)
        cycle_df.loc[0, "selected"] = True

        best_pdb = cycle_df.iloc[0]["sample_pdb_name"]
        current_pdb = str(run_dir / f"cycle-{cycle + 1}.pdb")
        shutil.copyfile(best_pdb, current_pdb)

        print(cycle_df[[c for c in ["binder_seq", "plddt", "iptm", "ipsae_min",
                                    "ipsae_max", "alanine_percentage"]
                         if c in cycle_df.columns]].to_string(index=False))

        cycle_df = cycle_df.drop(columns=["max_ipsae_min"], errors="ignore")
        design_metrics_all.append(cycle_df)

    return pd.concat(design_metrics_all).reset_index(drop=True)


def _save_hq_structure(
    metrics, sample_pdb, output_dirs, high_quality_csv_path,
    batch_id, iteration, cycle, seq_idx, seed, seq,
    temperature, mpnn_bias, model_type, selection_metric,
    protein_seqs, ligand_smiles_list, ligand_ccd_list,
    nucleic_seqs, nucleic_types,
    apo_plddt=None, apo_rmsd=None,
):
    jobname = f"of3_batch{batch_id}" if batch_id is not None else "of3"
    ipsae_val = metrics.get("ipsae_min", 0.0)
    struct_fname = generate_structure_filename(
        jobname=jobname,
        run_id=iteration if iteration is not None else 0,
        cycle=cycle + 1,
        mpnn_idx=seq_idx,
        seed=seed,
        iptm=metrics.get("iptm", 0.0),
        ipsae=ipsae_val,
        extension="pdb",
    )
    dest = os.path.join(output_dirs["structure_dir"], struct_fname)
    shutil.copyfile(sample_pdb, dest)
    print(f"[OF3] High-quality structure saved: {dest}")

    target_seq_str = ":".join(s for s in protein_seqs if s) if protein_seqs else None
    target_type_str = (
        "protein" if protein_seqs else
        "ligand" if (ligand_smiles_list or ligand_ccd_list) else
        ("nucleic" if nucleic_seqs else None)
    )
    unified = create_metrics_dict(
        jobname=jobname,
        run_id=iteration if iteration is not None else 0,
        cycle=cycle + 1,
        seed=seed,
        mpnn_sample_idx=seq_idx,
        binder_seq=seq,
        target_seq=target_seq_str,
        target_type=target_type_str,
        ligand_smiles=":".join(s for s in ligand_smiles_list if s) if ligand_smiles_list else None,
        ligand_ccd=":".join(s for s in ligand_ccd_list if s) if ligand_ccd_list else None,
        nucleic_seq=":".join(s for s in nucleic_seqs if s) if nucleic_seqs else None,
        nucleic_type=":".join(t for t in nucleic_types if t) if nucleic_types else None,
        structure_path=dest,
        iptm=metrics.get("iptm"),
        ipsae=metrics.get("ipsae_min"),
        binder_plddt=norm_plddt(metrics.get("plddt")),
        complex_plddt=norm_plddt(metrics.get("complex_plddt", metrics.get("plddt"))),
        apo_plddt=norm_plddt(apo_plddt),
        ptm=metrics.get("ptm"),
        mpnn_temperature=temperature,
        mpnn_aa_bias=mpnn_bias,
        mpnn_model_type=model_type,
        alanine_count=metrics.get("alanine_count"),
        selection_metric=selection_metric,
        apo_rmsd=apo_rmsd,
        ipsae_max=metrics.get("ipsae_max"),
        ipsae_mean=metrics.get("ipsae_mean"),
    )
    save_to_csv(unified, high_quality_csv_path)


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    args = parse_arguments()

    # Set up sequence designer
    if args.binder_type in ("protein", "antibody"):
        designer = LigandMPNNWrapper("./LigandMPNN/run.py")
    elif args.binder_type in ("dna", "rna"):
        designer = NAMPNNWrapper("./NAMPNN/inference/run.py")
    else:
        raise ValueError(f"Unsupported binder_type: {args.binder_type}")

    # Resolve lists
    protein_ids = _make_list(args.protein_id)
    protein_seqs = _make_list(args.protein_seq)
    nucleic_ids = _make_list(args.nucleic_id)
    nucleic_seqs = _make_list(args.nucleic_seq)
    nucleic_types = _make_list(args.nucleic_type)
    ligand_ids = _make_list(args.ligand_id)
    ligand_smiles = _make_list(args.ligand_smiles)
    ligand_ccd = _make_list(args.ligand_ccd)

    reserved_ids = nucleic_ids if nucleic_seqs else []
    if ligand_smiles or ligand_ccd:
        reserved_ids = [*reserved_ids, *ligand_ids]
    protein_ids = resolve_protein_chain_ids(protein_seqs, protein_ids, args.binder_chain, reserved_ids)

    # MPNN model type selection
    model_type = (
        "na_mpnn" if args.binder_type in ("dna", "rna") else
        "ligand_mpnn" if (args.ligand_smiles or args.ligand_ccd or args.nucleic_seq) else
        # abmpnn is trained on antibody structures; soluble_mpnn would redesign CDRs
        # with a generic soluble-protein prior, the wrong prior for loops on an Ig
        # framework. Matches boltz_ph/pipeline.py and esmfold2_ph/pipeline.py.
        "abmpnn" if args.binder_type == "antibody" else
        "soluble_mpnn"
    )

    # Antibody: hold the framework fixed and redesign only the CDRs. ANARCI numbers
    # the sequence (1 domain = VHH, 2 = scFv, whose linker is also held fixed), and
    # framework_fixed_positions turns the mask into LigandMPNN's "A12 A13 ..." spec.
    # Computed ONCE from the input sequence -- re-deriving it per cycle from the fold
    # would let the framework drift as ANARCI renumbers changed CDRs.
    mpnn_fixed_residues = ""
    if args.binder_type == "antibody":
        if not args.binder_sequence:
            raise ValueError("--binder-type antibody requires --binder-sequence "
                             "(the native antibody to redesign CDRs on)")
        from utils.antibody_utils import extract_cdrs_from_antibody, framework_fixed_positions
        _full, _masked, _cdrs, _pos = extract_cdrs_from_antibody(args.binder_sequence)
        _fixed_list = framework_fixed_positions(_masked, args.binder_chain)
        mpnn_fixed_residues = " ".join(_fixed_list)
        _n_fixed = len(_fixed_list)
        print(f"[antibody] {_n_fixed}/{len(_masked)} framework residues fixed, "
              f"{len(_masked) - _n_fixed} CDR positions redesigned ({len(_cdrs)} CDRs)")

    # MSA generation for target protein chains
    protein_msa_paths: dict = {}
    if args.protein_msa and args.protein_msa.lower() == "mmseqs":
        msa_dir = Path(args.output_dir) / "msas"
        msa_dir.mkdir(parents=True, exist_ok=True)
        for chain_id, seq in zip(protein_ids, protein_seqs):
            if seq:
                cached = msa_dir / f"{chain_id}_env" / "mmseqs_colabfold.a3m"
                if cached.exists():
                    print(f"[MSA] {chain_id}: using cached {cached}")
                    protein_msa_paths[chain_id] = cached
                else:
                    msa_path = process_msa_for_of3(chain_id, seq, msa_dir)
                    protein_msa_paths[chain_id] = msa_path
                    print(f"[MSA] {chain_id}: {msa_path}")
    elif args.protein_msa:
        # Explicit paths provided (colon/comma-separated, one per target chain)
        msa_path_list = _make_list(args.protein_msa)
        for chain_id, msa_path in zip(protein_ids, msa_path_list):
            protein_msa_paths[chain_id] = msa_path

    # --min/max_protein_length default to 100/150, sized for a protein binder.
    # Applied unchanged to dna/rna it builds a 100-150 nt aptamer; real ones are
    # ~20-80. Only override when the user left both at the protein defaults.
    if args.binder_type in ("dna", "rna") and (
            args.min_protein_length, args.max_protein_length) == (100, 150):
        args.min_protein_length, args.max_protein_length = 20, 30
        print(f"[nucleic] binder length 100-150 -> 20-30 nt for {args.binder_type}; "
              "pass --min/max_protein_length to override")

    # Resolve percent_X
    _min_pX = args.min_percent_X
    _max_pX = args.max_percent_X
    if _min_pX is None and _max_pX is None:
        _min_pX = args.percent_X if args.percent_X is not None else 70.0
        _max_pX = _min_pX

    csv_path = Path(args.output_dir) / "summary_all_runs.csv"

    for design_id in range(args.num_designs):
        length = random.randint(args.min_protein_length, args.max_protein_length)
        pX = float(np.random.uniform(_min_pX, _max_pX)) if _min_pX != _max_pX else _min_pX
        print(f"\n{'=' * 60}")
        print(f"Design {design_id}: length={length}, percent_X={pX:.1f}")
        print(f"{'=' * 60}")

        df = run_design_cycles(
            designer=designer,
            args=args,
            output_path=args.output_dir,
            batch_id=args.batch_id,
            iteration=design_id,
            num_cycles=args.num_cycles,
            binder_chain=args.binder_chain,
            binder_sequence=args.binder_sequence,
            design_protein_length=length,
            protein_ids=protein_ids,
            protein_seqs=protein_seqs,
            nucleic_ids=nucleic_ids,
            nucleic_seqs=nucleic_seqs,
            nucleic_types=nucleic_types,
            ligand_ids=ligand_ids,
            ligand_smiles=ligand_smiles,
            ligand_ccd=ligand_ccd,
            seed=random.randint(1, int(1e6)),
            num_mpnn_samples=args.num_mpnn_samples,
            model_type=model_type,
            mpnn_fixed_residues=mpnn_fixed_residues,
            temperature_start=args.temperature_start,
            temperature_end=args.temperature_end,
            bias_start=args.bias_start,
            bias_end=args.bias_end,
            selection_metrics=args.selection_metric,
            selection_metric_probabilities=args.selection_metric_probability,
            include_per_residue_perplexity=args.include_per_residue_perplexity,
            binder_type=args.binder_type,
            high_iptm_threshold=args.high_iptm_threshold,
            high_plddt_threshold=args.high_plddt_threshold,
            high_ipsae_threshold=args.high_ipsae_threshold,
            percent_X=pX,
            max_alanine_percentage=args.max_alanine_percentage,
            gpu_id=args.gpu_id,
            ckpt_path=args.ckpt_path,
            protein_msa_paths=protein_msa_paths or None,
        )

        df.to_csv(csv_path, mode="a", header=(design_id == 0), index=False)
        print(f"\nDesign {design_id} complete. Metrics written to {csv_path}")

    print("\nAll designs complete.")


if __name__ == "__main__":
    main()
