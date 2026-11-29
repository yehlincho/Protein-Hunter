#!/usr/bin/env python3
"""
AF3 cross-validation for Pairformer EGFR+MET binder designs.

Reads binder sequences from a CSV (typically boltz_validation_success.csv
produced by run_pairformer_boltz_validation.py) and runs two separate AF3
predictions per design:
  1. binder (A) + EGFR (B)  → iptm_EGFR, ipsae_min_EGFR
  2. binder (A) + MET  (B)  → iptm_MET,  ipsae_min_MET

A design passes when BOTH complexes exceed the thresholds.

IMPORTANT: Run inside the af3 conda environment.

Usage:
    python run_pairformer_af3_validation.py
    python run_pairformer_af3_validation.py \\
        --input-csv  boltz_pairformer_egfr_met_validation/boltz_validation_success.csv \\
        --output-dir af3_pairformer_validation \\
        --device 0 \\
        --iptm-threshold 0.6 \\
        --ipsae-threshold 0.5
"""

# python run_pairformer_af3_validation.py --input-csv  /home/jupyter-yehlin/Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140_v3/high_iptm_designs.csv --output-dir /home/jupyter-yehlin/Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140_v3/af3_pairformer_validation --device 1 --iptm-threshold 0.6 --ipsae-threshold 0.5
# python run_pairformer_af3_validation.py --input-csv  /home/jupyter-yehlin/Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140_v2/high_iptm_designs.csv --output-dir /home/jupyter-yehlin/Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140_v2/af3_pairformer_validation --device 1 --iptm-threshold 0.6 --ipsae-threshold 0.4
# python run_pairformer_af3_validation.py --input-csv  /home/jupyter-yehlin/Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140/high_iptm_designs.csv --output-dir /home/jupyter-yehlin/Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140/af3_pairformer_validation --device 1 --iptm-threshold 0.6 --ipsae-threshold 0.4


import os
import sys
import gc
import json
import shutil
import pathlib
import datetime
import hashlib
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ── AF3 import guard ──────────────────────────────────────────────────────────
try:
    import alphafold3.cpp
    AF3_AVAILABLE = True
except ImportError as e:
    AF3_AVAILABLE = False
    print(f"WARNING: alphafold3.cpp not available: {e}")
    print("Make sure you are running in the af3 conda environment.")

# ── Project root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent

# ── Target sequences ──────────────────────────────────────────────────────────
EGFR_SEQ = (
    "RKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLL"
    "IQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKL"
    "FGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVS"
)
MET_SEQ = (
    "MKYQLPNFTAETPIQNVILHEHHIFLGATNYIYVLNEEDLQKVAEYKTGPVLEHPDCFPCQDCSSKANLSGGV"
    "WKDNINMALVVDTYYDDQLISCGSVNRGTCQRHVFPHNHTADIQSEVHCIFSPQIEEPSQCPDCVVSALGAKVL"
    "SSVKDRFINFFVGNTINSSYFPDHPLHSISVRRLKETKDGFMFLTDQSYIDVLPEFRDSYPIKYVHAFESNNFI"
    "YFLTVQRETLDAQTFHTRIIRFCSINSGLHSYMEMPLECILTEKRKKRSTKKEVFNILQAAYVSKPGAQLARQIG"
    "ASLNDDILFGVFAQSKPDSAEPMDRSAMCAFPIKYVNDFFNKIVNKNNVRCLQHFYGPNHEHCFNRTLLRNSSG"
    "CEARRDEYRTEFTTALQRVDLFMGQFSEVLLTSISTFIKGDLTIANLGTSEGRFMQVVVSRSGPSTPHVNFLLDS"
    "HPVSPEVIVEHTLNQNGYTLVITGKKITKIPLNGLGCRHFQSCSQCLSAPPFVQCGWCHDKCVRSEECLSGTWTQQICLPA"
)

TARGETS = {"EGFR": EGFR_SEQ, "MET": MET_SEQ}

# ── AF3 model paths ───────────────────────────────────────────────────────────
HOME_DIR = pathlib.Path(os.environ.get("HOME", str(Path.home())))
DEFAULT_MODEL_DIR = HOME_DIR / "alphafold3" / "models"
DEFAULT_DB_DIR    = HOME_DIR / "alphafold3" / "alphafold3_data_save"

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_INPUT_CSV  = "boltz_pairformer_egfr_met_validation/boltz_validation_success.csv"
DEFAULT_OUTPUT_DIR = "af3_pairformer_egfr_met_validation"


# ── ipSAE (binary complex: chain 0 = binder, chain 1 = target) ───────────────

def ipSAE(*, num_tokens, asym_ids, full_pae, pae_cutoff=10.0):
    """Return (ipsae_min, ipsae_max, ipsae_mean) arrays of shape (S, C, C)."""
    full_pae = full_pae[:, :num_tokens, :num_tokens]
    asym_ids = asym_ids[:num_tokens]
    unique   = np.unique(asym_ids)
    S = full_pae.shape[0]
    ipsae = np.zeros((S, len(unique), len(unique)))

    def d0(L):
        return np.clip(1.24 * (np.cbrt(L - 15)) - 1.8, 1, None)

    for i1, aid1 in enumerate(unique):
        sub = full_pae[:, asym_ids == aid1, :]
        for i2, aid2 in enumerate(unique):
            subsub  = sub[:, :, asym_ids == aid2]
            mask    = subsub < pae_cutoff
            A, B    = (mask.sum(-1) > 0), (mask.sum(-2) > 0)
            L       = A.sum(1) + B.sum(1)
            d       = d0(L)
            tmp     = 1.0 / (1.0 + (subsub / d[:, None, None]) ** 2)
            numer   = (tmp * mask).sum(-1)
            counts  = mask.sum(-1)
            res     = np.divide(numer, counts,
                                out=np.zeros_like(numer, dtype=float),
                                where=counts > 0)
            ipsae[:, i1, i2] = res.max(-1)

    t = np.transpose(ipsae, (0, 2, 1))
    return np.minimum(ipsae, t), np.maximum(ipsae, t), 0.5 * (ipsae + t)


# ── MSA helper ────────────────────────────────────────────────────────────────

def _get_target_msa(target_seq: str, label: str, msa_cache_dir: Path) -> Optional[str]:
    """
    Return path to .a3m MSA for the target.
    First checks for pre-computed AF3 MSA; falls back to MMseqs2.
    """
    # Check for pre-computed .a3m from AF3 design run
    _msa_root = ROOT / "af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v2/msas"
    pre_computed = {
        "EGFR": _msa_root / "B_env" / "msa.a3m",
        "MET":  _msa_root / "C_env" / "msa.a3m",
    }
    if label in pre_computed and pre_computed[label].exists():
        print(f"  Using pre-computed {label} MSA: {pre_computed[label]}")
        return str(pre_computed[label])

    # MMseqs2 fallback
    try:
        af3_ph_dir = str(ROOT / "af3_ph")
        if af3_ph_dir not in sys.path:
            sys.path.insert(0, af3_ph_dir)
        from af3_ph.msa import process_msa

        seq_hash  = hashlib.md5(target_seq.encode()).hexdigest()[:8]
        cache_key = f"{label}_{seq_hash}"
        msa_cache_dir.mkdir(parents=True, exist_ok=True)

        print(f"  Running MMseqs2 for {label} (len={len(target_seq)}) ...")
        msa_path = process_msa(chain_id=cache_key, sequence=target_seq, msa_dir=msa_cache_dir)
        if msa_path and Path(msa_path).exists():
            print(f"  MSA generated: {Path(msa_path).name}")
            return str(msa_path)
    except Exception as e:
        print(f"  MMseqs2 failed for {label}: {e}")

    print(f"  No MSA for {label}, using single-sequence mode.")
    return None


# ── AF3 input JSON ────────────────────────────────────────────────────────────

def _build_json(binder_seq: str, target_seq: str, name: str,
                target_msa: Optional[str] = None, seed: int = 1) -> str:
    unpaired_msa = ""
    if target_msa and Path(target_msa).exists():
        with open(target_msa, "r") as f:
            unpaired_msa = f.read()

    data = [{
        "name": name,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": binder_seq,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": target_seq,
                    "unpairedMsa": unpaired_msa,
                    "pairedMsa": "",
                    "templates": [],
                }
            },
        ],
        "modelSeeds": [seed],
        "dialect": "alphafold3",
        "version": 1,
    }]
    return json.dumps(data)


# ── Single-design AF3 prediction ──────────────────────────────────────────────

def _predict_one_af3(
    binder_seq: str,
    target_seq: str,
    target_msa: Optional[str],
    label: str,
    name: str,
    predictor,
    data_pipeline,
    buckets: tuple,
    structure_dir: Path,
    seed: int = 1,
) -> dict:
    """
    Run AF3 for one binary complex (binder + target).
    Returns a dict keyed with _{label} suffix.
    """
    prefix = label
    res = {
        f"iptm_{prefix}":        float("nan"),
        f"ipsae_min_{prefix}":   float("nan"),
        f"ipsae_mean_{prefix}":  float("nan"),
        f"plddt_{prefix}":       float("nan"),
        f"binder_plddt_{prefix}": float("nan"),
        f"target_plddt_{prefix}": float("nan"),
        f"cif_path_{prefix}":    None,
        f"error_{prefix}":       None,
    }

    out_cif = structure_dir / f"{name}_{label}.cif"
    if out_cif.exists():
        print(f"    CIF already exists, skipping AF3 prediction.")
        res[f"cif_path_{prefix}"] = str(out_cif)
        return res

    try:
        from af3_ph.pipeline import Input, predict_structure, write_outputs

        json_str   = _build_json(binder_seq, target_seq, f"{name}_{label}", target_msa, seed)
        fold_input = Input.from_json(json_str)
        fold_input = data_pipeline.process(fold_input)

        all_results = predict_structure(
            fold_input=fold_input,
            model_runner=predictor,
            buckets=buckets,
            conformer_max_iterations=None,
            print_all_paired_species=False,
        )

        # Write CIF
        tmp_dir = structure_dir.parent / "_tmp_af3_write"
        tmp_dir.mkdir(exist_ok=True)
        write_outputs(all_results, output_dir=str(tmp_dir), name=f"{name}_{label}")
        tmp_cif = tmp_dir / f"{name}_{label}.cif"
        if tmp_cif.exists():
            shutil.move(str(tmp_cif), str(out_cif))
        for f in tmp_dir.iterdir():
            shutil.move(str(f), str(structure_dir / f.name))

        result = all_results[0].inference_results[0]

        b_factors        = result.predicted_structure.atom_b_factor
        atom_chain_ids   = result.predicted_structure.chain_id
        binder_mask      = atom_chain_ids == "A"
        target_mask      = atom_chain_ids == "B"

        res[f"iptm_{prefix}"]         = float(result.metadata.get("iptm", float("nan")))
        res[f"plddt_{prefix}"]        = float(np.mean(b_factors))
        res[f"binder_plddt_{prefix}"] = float(np.mean(b_factors[binder_mask])) if binder_mask.any() else float("nan")
        res[f"target_plddt_{prefix}"] = float(np.mean(b_factors[target_mask])) if target_mask.any() else float("nan")

        if hasattr(result, "numerical_data") and "full_pae" in result.numerical_data:
            pae = result.numerical_data["full_pae"]
            if pae.ndim == 2:
                pae = pae[np.newaxis]
            asym_ids  = np.array([0] * len(binder_seq) + [1] * len(target_seq))
            num_tokens = len(asym_ids)
            try:
                i_min, _, i_mean = ipSAE(
                    num_tokens=num_tokens, asym_ids=asym_ids, full_pae=pae
                )
                res[f"ipsae_min_{prefix}"]  = float(i_min[0, 0, 1])
                res[f"ipsae_mean_{prefix}"] = float(i_mean[0, 0, 1])
            except Exception as e:
                print(f"    ipSAE failed ({label}): {e}")

        res[f"cif_path_{prefix}"] = str(out_cif)

    except Exception as exc:
        import traceback
        res[f"error_{prefix}"] = str(exc)
        traceback.print_exc()

    finally:
        gc.collect()
        try:
            import jax
            jax.clear_caches()
        except Exception:
            pass

    return res


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="AF3 cross-validation (binder+EGFR / binder+MET separately)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--input-csv",   default=DEFAULT_INPUT_CSV,
                    help="CSV with binder sequences (e.g. boltz_validation_success.csv)")
    ap.add_argument("--output-dir",  default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--device",      default="0",
                    help="CUDA_VISIBLE_DEVICES value (default: 0)")
    ap.add_argument("--iptm-threshold",  type=float, default=0.6)
    ap.add_argument("--ipsae-threshold", type=float, default=0.5)
    ap.add_argument("--num-recycles",    type=int,   default=10)
    ap.add_argument("--num-diffusion-samples", type=int, default=1)
    ap.add_argument("--seed",            type=int,   default=1)
    ap.add_argument("--model-dir",       default=None)
    ap.add_argument("--db-dir",          default=None)
    ap.add_argument("--seq-col",  default="sequence")
    ap.add_argument("--id-col",   default=None)
    args = ap.parse_args()

    if not AF3_AVAILABLE:
        raise RuntimeError("alphafold3 not importable — run in the af3 conda environment.")

    input_csv  = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    structure_dir = output_dir / "cif_structures"
    structure_dir.mkdir(exist_ok=True)
    msa_cache = output_dir / "msa_cache"

    model_dir_path = pathlib.Path(args.model_dir) if args.model_dir else DEFAULT_MODEL_DIR
    db_dir_path    = pathlib.Path(args.db_dir)    if args.db_dir    else DEFAULT_DB_DIR

    # ── Load designs ──────────────────────────────────────────────────────────
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} rows from {input_csv}")
    df = df.drop_duplicates(subset=[args.seq_col]).reset_index(drop=True)
    print(f"Unique binder sequences: {len(df)}")

    # ── AF3 setup ─────────────────────────────────────────────────────────────
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)

    from alphafold3.data import pipeline
    from af3_ph.pipeline import make_model_config, ModelRunner, Input, predict_structure, write_outputs
    import jax

    af3_ph_dir = str(ROOT / "af3_ph")
    if af3_ph_dir not in sys.path:
        sys.path.insert(0, af3_ph_dir)

    gpu_devices = jax.devices("gpu")
    jax_device  = gpu_devices[0] if gpu_devices else jax.devices("cpu")[0]
    print(f"Using JAX device: {jax_device}")

    data_pipeline_config = pipeline.DataPipelineConfig(
        jackhmmer_binary_path=shutil.which("jackhmmer"),
        nhmmer_binary_path=shutil.which("nhmmer"),
        hmmalign_binary_path=shutil.which("hmmalign"),
        hmmsearch_binary_path=shutil.which("hmmsearch"),
        hmmbuild_binary_path=shutil.which("hmmbuild"),
        small_bfd_database_path=str(db_dir_path / "bfd-first_non_consensus_sequences.fasta"),
        mgnify_database_path=str(db_dir_path / "mgy_clusters_2022_05.fa"),
        uniprot_cluster_annot_database_path=str(db_dir_path / "uniprot_all_2021_04.fa"),
        uniref90_database_path=str(db_dir_path / "uniref90_2022_05.fa"),
        ntrna_database_path=str(db_dir_path / "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta"),
        rfam_database_path=str(db_dir_path / "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"),
        rna_central_database_path=str(db_dir_path / "rnacentral_active_seq_id_90_cov_80_linclust.fasta"),
        pdb_database_path=str(db_dir_path / "mmcif_files"),
        seqres_database_path=str(db_dir_path / "pdb_seqres_2022_09_28.fasta"),
        jackhmmer_n_cpu=1,
        nhmmer_n_cpu=1,
        max_template_date=datetime.date.fromisoformat("2025-01-01"),
    )
    data_pipeline = pipeline.DataPipeline(data_pipeline_config)

    predictor = ModelRunner(
        config=make_model_config(
            flash_attention_implementation="xla",
            num_diffusion_samples=args.num_diffusion_samples,
            num_recycles=args.num_recycles,
            return_embeddings=False,
        ),
        device=jax_device,
        model_dir=model_dir_path,
    )
    print("AF3 model initialized.\n" + "=" * 60)

    buckets = (256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)

    # ── Pre-fetch MSAs (once) ─────────────────────────────────────────────────
    target_msas = {
        label: _get_target_msa(seq, label, msa_cache)
        for label, seq in TARGETS.items()
    }

    # ── Per-design loop ───────────────────────────────────────────────────────
    rows     = []
    all_csv  = output_dir / "af3_validation_all.csv"

    for idx, row in df.iterrows():
        binder_seq = str(row[args.seq_col])
        binder_id  = str(row[args.id_col]) if args.id_col and args.id_col in row else f"binder_{idx:04d}"
        print(f"\n[{idx + 1}/{len(df)}] {binder_id}  len={len(binder_seq)}")

        rec: dict = {"binder_id": binder_id, "binder_seq": binder_seq}

        for label, target_seq in TARGETS.items():
            print(f"  → AF3 {label} binary complex ...")
            pred = _predict_one_af3(
                binder_seq=binder_seq,
                target_seq=target_seq,
                target_msa=target_msas[label],
                label=label,
                name=binder_id,
                predictor=predictor,
                data_pipeline=data_pipeline,
                buckets=buckets,
                structure_dir=structure_dir,
                seed=args.seed,
            )
            rec.update(pred)
            print(
                f"    iptm={rec[f'iptm_{label}']:.3f}  "
                f"ipsae_min={rec[f'ipsae_min_{label}']:.3f}  "
                f"plddt={rec[f'plddt_{label}']:.3f}"
            )

        # ── Pass / fail ───────────────────────────────────────────────────────
        def _passes(lbl):
            return (
                not np.isnan(rec.get(f"iptm_{lbl}", float("nan")))
                and not np.isnan(rec.get(f"ipsae_min_{lbl}", float("nan")))
                and rec[f"iptm_{lbl}"]     >= args.iptm_threshold
                and rec[f"ipsae_min_{lbl}"] >= args.ipsae_threshold
            )

        rec["pass_EGFR"]   = _passes("EGFR")
        rec["pass_MET"]    = _passes("MET")
        rec["pass_filter"] = rec["pass_EGFR"] and rec["pass_MET"]

        status = (
            "PASS"      if rec["pass_filter"] else
            "EGFR-only" if rec["pass_EGFR"]   else
            "MET-only"  if rec["pass_MET"]    else
            "FAIL"
        )
        print(
            f"  EGFR {'✓' if rec['pass_EGFR'] else '✗'}  "
            f"MET {'✓' if rec['pass_MET'] else '✗'}  [{status}]"
        )

        rows.append(rec)
        pd.DataFrame(rows).to_csv(all_csv, index=False)

    # ── Final outputs ─────────────────────────────────────────────────────────
    results_df = pd.DataFrame(rows)
    results_df.to_csv(all_csv, index=False)
    print(f"\n{'='*60}")
    print(f"All results ({len(results_df)}) → {all_csv}")

    success_df  = results_df[results_df["pass_filter"]].copy()
    success_csv = output_dir / "af3_validation_success.csv"
    success_df.to_csv(success_csv, index=False)
    print(
        f"Passing (iptm>={args.iptm_threshold} AND ipsae_min>={args.ipsae_threshold} "
        f"for BOTH targets): {len(success_df)} / {len(results_df)}"
    )
    print(f"Success designs → {success_csv}")
    print(f"CIF files       → {structure_dir}")


if __name__ == "__main__":
    main()
