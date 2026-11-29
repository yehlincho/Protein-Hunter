#!/usr/bin/env python3
"""
Boltz validation of EGFR+MET binder designs.

Reads binder sequences from high_ipsae_both_designs.csv, predicts the
three-chain complex (binder=A, EGFR=B, MET=C) with Boltz, and reports
ipsae_min separately for the binder-EGFR and binder-MET interfaces.

Success criterion: ipsae_min_EGFR >= threshold AND ipsae_min_MET >= threshold
(default threshold = 0.5)

Usage:
    python run_egfr_met_boltz_validation.py
    python run_egfr_met_boltz_validation.py --device cuda:1 --ipsae-threshold 0.5
    python run_egfr_met_boltz_validation.py \
        --input-csv af3_ph_results/.../high_ipsae_both_designs.csv \
        --output-dir ./boltz_egfr_met_val
"""

import sys
import gc
import argparse
import pandas as pd
import numpy as np
from pathlib import Path

import torch

# Add project root and boltz_ph to path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "boltz_ph"))
sys.path.insert(0, str(Path(__file__).parent / "boltz_ph" / "src"))

# ── Sequences (extracted from msas/B_env and msas/C_env for v2) ──────────────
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

DEFAULT_INPUT_CSV = (
    "results/af3/EGFR_MET_length_120_to_140_percent_X_65_v2"
    "/high_ipsae_both/high_ipsae_both_designs.csv"
)
DEFAULT_OUTPUT_DIR = None  # derived from input CSV when not specified


def _a3m_to_npz(a3m_path: Path) -> Path:
    """Convert an .a3m MSA file to Boltz .npz format (idempotent)."""
    from boltz.data.parse.a3m import parse_a3m

    npz_path = a3m_path.with_suffix(".npz")
    if not npz_path.exists():
        print(f"  Converting {a3m_path.name} → {npz_path.name} ...")
        msa = parse_a3m(a3m_path, taxonomy=None, max_seqs=4096)
        msa.dump(npz_path)
    return npz_path


def _build_data_dict(binder_seq: str, egfr_msa: str, met_msa: str) -> dict:
    """Boltz input: binder=A (no MSA), EGFR=B (MSA), MET=C (MSA)."""
    return {
        "sequences": [
            {"protein": {"id": ["A"], "sequence": binder_seq, "msa": "empty"}},
            {"protein": {"id": ["B"], "sequence": EGFR_SEQ,   "msa": egfr_msa}},
            {"protein": {"id": ["C"], "sequence": MET_SEQ,    "msa": met_msa}},
        ]
    }


def _build_apo_data_dict(binder_seq: str) -> dict:
    """Boltz input: binder=A only (no targets, no MSA)."""
    return {
        "sequences": [
            {"protein": {"id": ["A"], "sequence": binder_seq, "msa": "empty"}},
        ]
    }


def validate_one(
    binder_seq: str,
    binder_id: str,
    boltz_model,
    ccd_lib,
    ccd_path: Path,
    device: str,
    output_dir: Path,
    boltz_model_version: str,
    ipsae_threshold: float,
    egfr_msa: str,
    met_msa: str,
) -> dict:
    """
    Run Boltz prediction for one binder and return per-chain ipSAE metrics.

    Returns a dict with keys:
        binder_id, binder_seq,
        ipsae_min_EGFR, ipsae_min_MET,
        iptm, plddt,
        structure_path, pass_filter, error
    """
    from boltz_ph.model_utils import run_prediction, save_pdb, clean_memory
    from boltz_ph.constants import CHAIN_TO_NUMBER
    from boltz_ph.pipeline import ipSAE

    result = dict(
        binder_id=binder_id,
        binder_seq=binder_seq,
        ipsae_min_EGFR=None,
        ipsae_min_MET=None,
        iptm=None,
        plddt=None,
        binder_plddt_holo=None,
        binder_plddt_apo=None,
        apo_holo_rmsd=None,
        structure_path=None,
        apo_structure_path=None,
        pass_filter=False,
        error=None,
    )

    try:
        from utils.metrics import get_CA_and_sequence, np_rmsd

        # ── Holo prediction: binder + EGFR + MET ─────────────────────────────
        data = _build_data_dict(binder_seq, egfr_msa, met_msa)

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
            result["error"] = "Boltz prediction exception (likely OOM)"
            return result

        # ── Per-chain ipSAE ───────────────────────────────────────────────────
        # ipsae_min shape: (S, num_chains, num_chains)
        # chain order: 0=binder(A), 1=EGFR(B), 2=MET(C)
        if "pae" in output:
            pae_matrix = output["pae"].detach().cpu().numpy()
            asym_ids_flat = asym_ids.flatten()
            num_tokens = len(asym_ids_flat)

            ipsae_min, _ipsae_max, _ipsae_mean = ipSAE(
                num_tokens=num_tokens,
                asym_ids=asym_ids_flat,
                full_pae=pae_matrix,
            )
            # [sample=0][binder chain=0][target chain idx]
            result["ipsae_min_EGFR"] = float(ipsae_min[0][0][1])  # binder vs EGFR
            result["ipsae_min_MET"]  = float(ipsae_min[0][0][2])  # binder vs MET

        # ── iPTM (averaged over binder–target pairs) ─────────────────────────
        pair_chains = output.get("pair_chains_iptm", [])
        binder_idx = CHAIN_TO_NUMBER["A"]
        if len(pair_chains) > 1:
            values = [
                (
                    pair_chains[binder_idx][i].detach().cpu().numpy()
                    + pair_chains[i][binder_idx].detach().cpu().numpy()
                ) / 2.0
                for i in range(len(pair_chains))
                if i != binder_idx
            ]
            result["iptm"] = float(np.mean(values))

        # ── pLDDT (complex average) ───────────────────────────────────────────
        complex_plddt = output.get("complex_plddt", torch.tensor([0.0]))
        result["plddt"] = float(complex_plddt.detach().cpu().numpy()[0])

        # ── Binder pLDDT (holo): average over chain A tokens only ─────────────
        if "plddt" in output:
            plddts_holo = output["plddt"].detach().cpu().numpy()[0]  # (num_tokens,)
            asym_ids_flat = asym_ids.flatten()
            binder_mask = asym_ids_flat == CHAIN_TO_NUMBER["A"]
            # Trim to actual token count (plddt may be padded)
            n_tokens = min(len(binder_mask), len(plddts_holo))
            binder_plddt_holo = plddts_holo[:n_tokens][binder_mask[:n_tokens]]
            if len(binder_plddt_holo) > 0:
                result["binder_plddt_holo"] = float(np.mean(binder_plddt_holo))

        # ── Save holo structure ───────────────────────────────────────────────
        holo_structure_path = None
        if "coords" in output and "plddt" in output:
            plddts_arr = output["plddt"].detach().cpu().numpy()[0]
            holo_structure_path = output_dir / f"{binder_id}_boltz_holo.pdb"
            save_pdb(structure, output["coords"], plddts_arr, str(holo_structure_path))
            result["structure_path"] = str(holo_structure_path)

        # ── Filter ────────────────────────────────────────────────────────────
        if result["ipsae_min_EGFR"] is not None and result["ipsae_min_MET"] is not None:
            result["pass_filter"] = (
                result["ipsae_min_EGFR"] >= ipsae_threshold
                and result["ipsae_min_MET"] >= ipsae_threshold
            )

        # ── Apo prediction: binder only ───────────────────────────────────────
        clean_memory()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        apo_data = _build_apo_data_dict(binder_seq)
        apo_output, apo_structure, apo_asym_ids = run_prediction(
            apo_data,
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

        if apo_output.get("exception", False):
            result["error"] = (result.get("error") or "") + " | Apo prediction exception"
        else:
            # ── Binder pLDDT (apo): all tokens are binder ─────────────────────
            if "plddt" in apo_output:
                plddts_apo = apo_output["plddt"].detach().cpu().numpy()[0]
                apo_asym_flat = apo_asym_ids.flatten()
                binder_mask_apo = apo_asym_flat == CHAIN_TO_NUMBER["A"]
                n_apo = min(len(binder_mask_apo), len(plddts_apo))
                binder_plddt_apo = plddts_apo[:n_apo][binder_mask_apo[:n_apo]]
                if len(binder_plddt_apo) > 0:
                    result["binder_plddt_apo"] = float(np.mean(binder_plddt_apo))

            # ── Save apo structure ─────────────────────────────────────────────
            apo_structure_path = None
            if "coords" in apo_output and "plddt" in apo_output:
                plddts_apo_arr = apo_output["plddt"].detach().cpu().numpy()[0]
                apo_structure_path = output_dir / f"{binder_id}_boltz_apo.pdb"
                save_pdb(apo_structure, apo_output["coords"], plddts_apo_arr, str(apo_structure_path))
                result["apo_structure_path"] = str(apo_structure_path)

            # ── Apo-holo RMSD: align by binder CA and compute RMSD ────────────
            if holo_structure_path is not None and apo_structure_path is not None:
                try:
                    holo_ca, _ = get_CA_and_sequence(str(holo_structure_path), chain_id="A")
                    apo_ca, _  = get_CA_and_sequence(str(apo_structure_path),  chain_id="A")
                    if len(holo_ca) == len(apo_ca) and len(holo_ca) > 0:
                        result["apo_holo_rmsd"] = float(np_rmsd(holo_ca, apo_ca))
                    else:
                        result["error"] = (result.get("error") or "") + (
                            f" | RMSD skipped: holo binder len={len(holo_ca)}, apo binder len={len(apo_ca)}"
                        )
                except Exception as rmsd_exc:
                    result["error"] = (result.get("error") or "") + f" | RMSD error: {rmsd_exc}"

    except Exception as exc:
        import traceback
        result["error"] = str(exc)
        traceback.print_exc()

    finally:
        clean_memory()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Boltz validation: binder + EGFR + MET, per-chain ipSAE_min filter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input-csv", default=DEFAULT_INPUT_CSV,
                        help="CSV with binder_seq column")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Directory for structures and result CSVs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ipsae-threshold", type=float, default=0.5,
                        help="Min ipsae_min for BOTH EGFR and MET interfaces (default: 0.5)")
    parser.add_argument("--boltz-model-path", default="~/.boltz/boltz2_conf.ckpt")
    parser.add_argument("--boltz-model-version", default="boltz2")
    parser.add_argument("--recycling-steps", type=int, default=3)
    parser.add_argument("--diffuse-steps", type=int, default=200)
    args = parser.parse_args()

    input_csv = Path(args.input_csv)

    # Derive output_dir and MSA root from the input CSV location when not specified.
    # Expected layout: af3_ph_results/{run_name}/high_ipsae_both/high_ipsae_both_designs.csv
    #                  af3_ph_results/{run_name}/msas/B_env/msa.a3m
    run_root = input_csv.parent.parent  # af3_ph_results/{run_name}
    if args.output_dir is None:
        output_dir = run_root / "boltz_validation"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    msa_root = run_root / "msas"
    egfr_a3m = msa_root / "B_env" / "msa.a3m"
    met_a3m  = msa_root / "C_env" / "msa.a3m"
    print(f"Run root : {run_root}")
    print(f"Output   : {output_dir}")
    print(f"MSA root : {msa_root}")

    # ── Load CSV ──────────────────────────────────────────────────────────────
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} rows from {input_csv}")

    df = df.drop_duplicates(subset=["binder_seq"]).reset_index(drop=True)
    print(f"Unique binder sequences: {len(df)}")

    # ── Initialize Boltz ──────────────────────────────────────────────────────
    from boltz_ph.model_utils import get_boltz_model, load_canonicals

    ccd_path = Path("~/.boltz/mols").expanduser()
    model_path = str(Path(args.boltz_model_path).expanduser())

    print(f"\nLoading CCD library from {ccd_path}...")
    ccd_lib = load_canonicals(str(ccd_path))

    predict_args = {
        "recycling_steps": args.recycling_steps,
        "sampling_steps": args.diffuse_steps,
        "diffusion_samples": 1,
        "write_confidence_summary": True,
        "write_full_pae": False,
        "write_full_pde": False,
        "max_parallel_samples": 1,
    }
    print(f"Initializing Boltz {args.boltz_model_version} on {args.device}...")
    boltz_model = get_boltz_model(
        checkpoint=model_path,
        predict_args=predict_args,
        device=args.device,
        model_version=args.boltz_model_version,
        no_potentials=True,
        grad_enabled=False,
    )
    print(f"Boltz ready.\n{'='*60}")

    # ── Convert pre-computed a3m MSAs to Boltz .npz format (once) ────────────
    print("Preparing MSA files...")
    egfr_msa = str(_a3m_to_npz(egfr_a3m))
    met_msa  = str(_a3m_to_npz(met_a3m))
    print(f"  EGFR MSA: {egfr_msa}")
    print(f"  MET  MSA: {met_msa}")

    # ── Validate each binder ──────────────────────────────────────────────────
    results = []
    for idx, row in df.iterrows():
        binder_seq = str(row["binder_seq"])
        binder_id = f"binder_{idx:04d}"
        print(f"\n[{idx + 1}/{len(df)}] {binder_id}  len={len(binder_seq)}")

        res = validate_one(
            binder_seq=binder_seq,
            binder_id=binder_id,
            boltz_model=boltz_model,
            ccd_lib=ccd_lib,
            ccd_path=ccd_path,
            device=args.device,
            output_dir=output_dir,
            boltz_model_version=args.boltz_model_version,
            ipsae_threshold=args.ipsae_threshold,
            egfr_msa=egfr_msa,
            met_msa=met_msa,
        )
        results.append(res)

        e_str    = f"{res['ipsae_min_EGFR']:.3f}"   if res["ipsae_min_EGFR"]     is not None else "N/A"
        m_str    = f"{res['ipsae_min_MET']:.3f}"    if res["ipsae_min_MET"]      is not None else "N/A"
        ph_str   = f"{res['binder_plddt_holo']:.3f}" if res["binder_plddt_holo"] is not None else "N/A"
        pa_str   = f"{res['binder_plddt_apo']:.3f}"  if res["binder_plddt_apo"]  is not None else "N/A"
        rmsd_str = f"{res['apo_holo_rmsd']:.3f}"     if res["apo_holo_rmsd"]     is not None else "N/A"
        status = "PASS" if res["pass_filter"] else ("ERROR" if res["error"] else "FAIL")
        print(f"  ipsae_min_EGFR={e_str}  ipsae_min_MET={m_str}  "
              f"binder_plddt_holo={ph_str}  binder_plddt_apo={pa_str}  "
              f"apo_holo_rmsd={rmsd_str}  [{status}]")

    # ── Save outputs ──────────────────────────────────────────────────────────
    results_df = pd.DataFrame(results)

    all_csv = output_dir / "boltz_validation_all.csv"
    results_df.to_csv(all_csv, index=False)
    print(f"\n{'='*60}")
    print(f"All results → {all_csv}")

    success_df = results_df[results_df["pass_filter"]].copy()
    success_csv = output_dir / "boltz_validation_success.csv"
    success_df.to_csv(success_csv, index=False)
    n_pass = len(success_df)
    n_total = len(results_df)
    print(f"Passing (ipsae_min_EGFR>={args.ipsae_threshold} AND ipsae_min_MET>={args.ipsae_threshold}): "
          f"{n_pass} / {n_total}")
    print(f"Success designs → {success_csv}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    del boltz_model
    del ccd_lib
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
