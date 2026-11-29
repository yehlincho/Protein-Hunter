#!/usr/bin/env python3
"""
Boltz binary validation for Pairformer EGFR+MET binder designs.

For each binder in high_iptm_designs.csv, runs TWO separate Boltz predictions:
  1. binder (A) + EGFR (B)   → reports iptm_EGFR, ipsae_min_EGFR
  2. binder (A) + MET  (B)   → reports iptm_MET,  ipsae_min_MET

A design "passes" when BOTH binary complexes exceed the thresholds.

Usage:
    python run_pairformer_boltz_validation.py
    python run_pairformer_boltz_validation.py \\
        --input-csv  Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140_v3/high_iptm_designs.csv \\
        --pdb-dir    Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140_v3/high_iptm_pdb_final \\
        --output-dir boltz_pairformer_validation \\
        --device cuda:0 \\
        --iptm-threshold 0.6 \\
        --ipsae-threshold 0.5
"""

import sys
import gc
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch

# ── Project paths ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "boltz_ph"))
sys.path.insert(0, str(ROOT / "boltz_ph" / "src"))

# ── Target sequences (same domain fragments used in AF3 design run) ───────────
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

# ── Defaults ──────────────────────────────────────────────────────────────────
_RESULTS_DIR = ROOT / "Pairformer/one_shot_diff/results/EGFR_MET_length_120_to_140_v3"
DEFAULT_INPUT_CSV = str(_RESULTS_DIR / "high_iptm_designs.csv")
DEFAULT_PDB_DIR   = str(_RESULTS_DIR / "high_iptm_pdb_final")
DEFAULT_OUTPUT_DIR = str(ROOT / "boltz_pairformer_egfr_met_validation")

# Pre-computed MSA files shared with the AF3 design run
_MSA_ROOT = ROOT / "af3_ph_results/EGFR_MET_length_120_to_140_percent_X_65_v2/msas"
EGFR_A3M  = _MSA_ROOT / "B_env" / "msa.a3m"
MET_A3M   = _MSA_ROOT / "C_env" / "msa.a3m"


# ── MSA conversion ────────────────────────────────────────────────────────────

def _a3m_to_npz(a3m_path: Path) -> Path:
    """Convert .a3m → Boltz .npz (idempotent)."""
    from boltz.data.parse.a3m import parse_a3m
    npz_path = a3m_path.with_suffix(".npz")
    if not npz_path.exists():
        print(f"  Converting {a3m_path.name} → {npz_path.name} ...")
        msa = parse_a3m(a3m_path, taxonomy=None, max_seqs=4096)
        msa.dump(npz_path)
    return npz_path


def _prepare_msas() -> tuple[str, str]:
    egfr_npz = _a3m_to_npz(EGFR_A3M) if EGFR_A3M.exists() else None
    met_npz  = _a3m_to_npz(MET_A3M)  if MET_A3M.exists()  else None
    egfr_msa = str(egfr_npz) if egfr_npz else "empty"
    met_msa  = str(met_npz)  if met_npz  else "empty"
    print(f"  EGFR MSA: {egfr_msa}")
    print(f"  MET  MSA: {met_msa}")
    return egfr_msa, met_msa


# ── Boltz input dicts ─────────────────────────────────────────────────────────

def _build_binary_dict(binder_seq: str, target_seq: str, target_msa: str) -> dict:
    """Two-chain complex: binder=A (no MSA), target=B (MSA)."""
    return {
        "sequences": [
            {"protein": {"id": ["A"], "sequence": binder_seq, "msa": "empty"}},
            {"protein": {"id": ["B"], "sequence": target_seq,  "msa": target_msa}},
        ]
    }


# ── ipSAE helper (binder=chain 0, target=chain 1) ─────────────────────────────

def _ipsae_binary(pae_matrix, asym_ids_flat):
    """Return ipsae_min for the binder–target interface (chains 0 and 1)."""
    from boltz_ph.pipeline import ipSAE
    num_tokens = len(asym_ids_flat)
    ipsae_min, _, _ = ipSAE(
        num_tokens=num_tokens,
        asym_ids=asym_ids_flat,
        full_pae=pae_matrix,
    )
    # ipsae_min shape: (S, 2, 2); index [sample=0][binder=0][target=1]
    return float(ipsae_min[0][0][1])


# ── Single-design prediction ──────────────────────────────────────────────────

def _predict_binary(
    binder_seq: str,
    target_seq: str,
    target_msa: str,
    label: str,               # "EGFR" or "MET"
    binder_id: str,
    boltz_model,
    ccd_lib,
    ccd_path: Path,
    device: str,
    output_dir: Path,
    boltz_model_version: str,
) -> dict:
    """
    Predict one binary complex (binder + target).

    Returns dict with keys:
        iptm_{label}, ipsae_min_{label}, plddt_{label},
        structure_path_{label}, error_{label}
    """
    from boltz_ph.model_utils import run_prediction, save_pdb, clean_memory
    from boltz_ph.constants import CHAIN_TO_NUMBER

    prefix = label  # "EGFR" or "MET"
    res = {
        f"iptm_{prefix}": None,
        f"ipsae_min_{prefix}": None,
        f"plddt_{prefix}": None,
        f"structure_path_{prefix}": None,
        f"error_{prefix}": None,
    }

    try:
        data = _build_binary_dict(binder_seq, target_seq, target_msa)

        output, structure, asym_ids = run_prediction(
            data,
            "A",
            randomly_kill_helix_feature=False,
            negative_helix_constant=0.0,
            boltz_model=boltz_model,
            ccd_lib=ccd_lib,
            ccd_path=ccd_path,
            logmd=False,
            device=device,
            boltz_model_version=boltz_model_version,
            pocket_conditioning=False,
        )

        if output.get("exception", False):
            res[f"error_{prefix}"] = "Boltz prediction exception (likely OOM)"
            return res

        asym_ids_flat = asym_ids.flatten()

        # ── ipSAE ─────────────────────────────────────────────────────────────
        if "pae" in output:
            pae_matrix = output["pae"].detach().cpu().numpy()
            res[f"ipsae_min_{prefix}"] = _ipsae_binary(pae_matrix, asym_ids_flat)

        # ── iPTM (binder vs target) ───────────────────────────────────────────
        pair_chains = output.get("pair_chains_iptm", [])
        binder_idx  = CHAIN_TO_NUMBER["A"]
        if len(pair_chains) >= 2:
            i = 1 - binder_idx  # the other chain index (0 or 1)
            v = (
                pair_chains[binder_idx][i].detach().cpu().numpy()
                + pair_chains[i][binder_idx].detach().cpu().numpy()
            ) / 2.0
            res[f"iptm_{prefix}"] = float(v)

        # ── pLDDT ─────────────────────────────────────────────────────────────
        complex_plddt = output.get("complex_plddt", torch.tensor([0.0]))
        res[f"plddt_{prefix}"] = float(complex_plddt.detach().cpu().numpy()[0])

        # ── Save structure ────────────────────────────────────────────────────
        if "coords" in output and "plddt" in output:
            plddts = output["plddt"].detach().cpu().numpy()[0]
            pdb_path = output_dir / f"{binder_id}_{label}_boltz.pdb"
            save_pdb(structure, output["coords"], plddts, str(pdb_path))
            res[f"structure_path_{prefix}"] = str(pdb_path)

    except Exception as exc:
        import traceback
        res[f"error_{prefix}"] = str(exc)
        traceback.print_exc()

    finally:
        clean_memory()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return res


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Boltz binary validation (binder+EGFR / binder+MET separately)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--input-csv",   default=DEFAULT_INPUT_CSV)
    ap.add_argument("--pdb-dir",     default=DEFAULT_PDB_DIR,
                    help="Folder containing design PDB/CIF files (informational; not consumed here)")
    ap.add_argument("--output-dir",  default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--device",      default="cuda:0")
    ap.add_argument("--iptm-threshold",  type=float, default=0.6,
                    help="Minimum iptm for BOTH EGFR and MET predictions (default: 0.6)")
    ap.add_argument("--ipsae-threshold", type=float, default=0.5,
                    help="Minimum ipsae_min for BOTH EGFR and MET predictions (default: 0.5)")
    ap.add_argument("--boltz-model-path",    default="~/.boltz/boltz2_conf.ckpt")
    ap.add_argument("--boltz-model-version", default="boltz2")
    ap.add_argument("--recycling-steps", type=int, default=3)
    ap.add_argument("--diffuse-steps",   type=int, default=200)
    ap.add_argument("--seq-col",  default="binder_seq",
                    help="Column in CSV that contains the binder sequence (default: binder_seq)")
    ap.add_argument("--id-col",   default=None,
                    help="Column in CSV to use as binder_id (default: row index)")
    args = ap.parse_args()

    input_csv  = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load designs ──────────────────────────────────────────────────────────
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} rows from {input_csv}")
    df = df.drop_duplicates(subset=[args.seq_col]).reset_index(drop=True)
    print(f"Unique binder sequences: {len(df)}")

    # ── Load Boltz ────────────────────────────────────────────────────────────
    from boltz_ph.model_utils import get_boltz_model, load_canonicals

    ccd_path   = Path("~/.boltz/mols").expanduser()
    model_path = str(Path(args.boltz_model_path).expanduser())

    print(f"\nLoading CCD library ...")
    ccd_lib = load_canonicals(str(ccd_path))

    predict_args = {
        "recycling_steps":         args.recycling_steps,
        "sampling_steps":          args.diffuse_steps,
        "diffusion_samples":       1,
        "write_confidence_summary": True,
        "write_full_pae":          False,
        "write_full_pde":          False,
        "max_parallel_samples":    1,
    }
    print(f"Initializing Boltz {args.boltz_model_version} on {args.device} ...")
    boltz_model = get_boltz_model(
        checkpoint=model_path,
        predict_args=predict_args,
        device=args.device,
        model_version=args.boltz_model_version,
        no_potentials=True,
        grad_enabled=False,
    )
    print(f"Boltz ready.\n{'='*60}")

    # ── Prepare MSAs ──────────────────────────────────────────────────────────
    print("Preparing MSA files ...")
    egfr_msa, met_msa = _prepare_msas()

    # ── Per-design loop ───────────────────────────────────────────────────────
    results = []
    all_csv = output_dir / "boltz_validation_all.csv"

    for idx, row in df.iterrows():
        binder_seq = str(row[args.seq_col])
        binder_id  = str(row[args.id_col]) if args.id_col and args.id_col in row else f"binder_{idx:04d}"
        print(f"\n[{idx + 1}/{len(df)}] {binder_id}  len={len(binder_seq)}")

        rec: dict = {"binder_id": binder_id, "binder_seq": binder_seq}

        # ── EGFR binary ───────────────────────────────────────────────────────
        print(f"  → EGFR binary complex ...")
        egfr_res = _predict_binary(
            binder_seq=binder_seq, target_seq=EGFR_SEQ, target_msa=egfr_msa,
            label="EGFR", binder_id=binder_id,
            boltz_model=boltz_model, ccd_lib=ccd_lib, ccd_path=ccd_path,
            device=args.device, output_dir=output_dir,
            boltz_model_version=args.boltz_model_version,
        )
        rec.update(egfr_res)

        # ── MET binary ────────────────────────────────────────────────────────
        print(f"  → MET binary complex ...")
        met_res = _predict_binary(
            binder_seq=binder_seq, target_seq=MET_SEQ, target_msa=met_msa,
            label="MET", binder_id=binder_id,
            boltz_model=boltz_model, ccd_lib=ccd_lib, ccd_path=ccd_path,
            device=args.device, output_dir=output_dir,
            boltz_model_version=args.boltz_model_version,
        )
        rec.update(met_res)

        # ── Pass / fail ───────────────────────────────────────────────────────
        egfr_ok = (
            rec.get("iptm_EGFR") is not None
            and rec.get("ipsae_min_EGFR") is not None
            and rec["iptm_EGFR"]     >= args.iptm_threshold
            and rec["ipsae_min_EGFR"] >= args.ipsae_threshold
        )
        met_ok = (
            rec.get("iptm_MET") is not None
            and rec.get("ipsae_min_MET") is not None
            and rec["iptm_MET"]     >= args.iptm_threshold
            and rec["ipsae_min_MET"] >= args.ipsae_threshold
        )
        rec["pass_EGFR"]   = egfr_ok
        rec["pass_MET"]    = met_ok
        rec["pass_filter"] = egfr_ok and met_ok

        # ── Print summary ─────────────────────────────────────────────────────
        def _fmt(v): return f"{v:.3f}" if v is not None else "N/A"
        print(
            f"  EGFR → iptm={_fmt(rec['iptm_EGFR'])}  "
            f"ipsae_min={_fmt(rec['ipsae_min_EGFR'])}  "
            f"{'✓' if egfr_ok else '✗'}"
        )
        print(
            f"  MET  → iptm={_fmt(rec['iptm_MET'])}  "
            f"ipsae_min={_fmt(rec['ipsae_min_MET'])}  "
            f"{'✓' if met_ok else '✗'}"
        )
        status = "PASS" if rec["pass_filter"] else ("EGFR-only" if egfr_ok else ("MET-only" if met_ok else "FAIL"))
        print(f"  [{status}]")

        results.append(rec)

        # Save after every design (safe resume)
        pd.DataFrame(results).to_csv(all_csv, index=False)

    # ── Final outputs ─────────────────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    results_df.to_csv(all_csv, index=False)
    print(f"\n{'='*60}")
    print(f"All results ({len(results_df)}) → {all_csv}")

    success_df = results_df[results_df["pass_filter"]].copy()
    success_csv = output_dir / "boltz_validation_success.csv"
    success_df.to_csv(success_csv, index=False)
    n_pass = len(success_df)
    print(
        f"Passing (iptm>={args.iptm_threshold} AND ipsae_min>={args.ipsae_threshold} "
        f"for BOTH targets): {n_pass} / {len(results_df)}"
    )
    print(f"Success designs → {success_csv}")

    del boltz_model, ccd_lib
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
