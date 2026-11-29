#!/usr/bin/env python3
"""
Competition Test: fold two copies of each designed binder + ligands with Chai-1.

For each design we submit:
    Chain A  – binder (copy 1)
    Chain B  – binder (copy 2)
    Chain C+ – ligand(s)

This lets us check:
  • Whether the two binder copies tend to dimerize with each other (high ipsae_AB).
  • Whether both copies still bind the ligands despite the presence of a competitor
    (high ipsae_A_lig / ipsae_B_lig).

Usage:
    python run_competition_test.py \\
        --design-output-dir /path/to/results_boltz/MY_DESIGN \\
        --output-dir /path/to/competition_results \\
        --device cuda:0

The script reads high_quality_designs.csv (or any other summary CSV) from
--design-output-dir and extracts binder sequences + ligand info automatically.
"""

import argparse
import gc
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


# ---------------------------------------------------------------------------
# ipSAE helper (copied from chai_validator.py for standalone use)
# ---------------------------------------------------------------------------

def ipSAE(*, num_tokens, asym_ids, full_pae, mask=None, pae_cutoff=10):
    """Calculate ipSAE matrix across all chain pairs."""
    if mask is None:
        mask = np.ones(shape=full_pae.shape[1:], dtype=bool)

    full_pae = full_pae[:, :num_tokens, :num_tokens]
    mask = mask[:num_tokens, :num_tokens]
    asym_ids = asym_ids[:num_tokens]

    unique_asym_ids = np.unique(asym_ids)
    num_chains = len(unique_asym_ids)
    num_samples = full_pae.shape[0]
    ipsae = np.zeros((num_samples, num_chains, num_chains))

    def d0_from_L(L):
        d0 = 1.24 * (np.cbrt(L - 15)) - 1.8
        return d0.clip(min=1)

    for idx1, asym_id_1 in enumerate(unique_asym_ids):
        subset = full_pae[:, asym_ids == asym_id_1, :]
        for idx2, asym_id_2 in enumerate(unique_asym_ids):
            subsubset = subset[:, :, asym_ids == asym_id_2]
            subsubset_pae_mask = subsubset < pae_cutoff
            A = np.sum(subsubset_pae_mask, axis=-1) > 0
            B = np.sum(subsubset_pae_mask, axis=-2) > 0
            L = A.sum(axis=1) + B.sum(axis=1)
            d0 = d0_from_L(L)
            tmp = 1.0 / (1.0 + (subsubset / d0[:, None, None]) ** 2)
            numer = (tmp * subsubset_pae_mask).sum(axis=-1)
            counts = subsubset_pae_mask.sum(axis=-1)
            res_val = np.divide(numer, counts,
                                out=np.zeros_like(numer, dtype=float),
                                where=counts > 0)
            ipsae[:, idx1, idx2] = np.max(res_val, axis=-1)

    ipsae_sym = 0.5 * (ipsae + np.transpose(ipsae, (0, 2, 1)))
    return ipsae, ipsae_sym


# ---------------------------------------------------------------------------
# CCD → SMILES lookup
# ---------------------------------------------------------------------------

def ccd_to_smiles(ccd_code: str) -> str:
    import requests
    ccd_code = ccd_code.strip().upper()
    url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd_code}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    descriptors = data.get("rcsb_chem_comp_descriptor", {})
    smiles = descriptors.get("smiles_stereo") or descriptors.get("smiles")
    if not smiles:
        raise ValueError(f"No SMILES found for CCD '{ccd_code}'")
    return smiles


def get_smiles_list(ligand_ccd=None, ligand_smiles=None):
    if ligand_smiles:
        return [s.strip() for s in ligand_smiles.split(",") if s.strip()]
    if ligand_ccd:
        ccds = [c.strip() for c in ligand_ccd.split(",") if c.strip()]
        result = []
        for ccd in ccds:
            print(f"  Looking up SMILES for CCD '{ccd}'...")
            result.append(ccd_to_smiles(ccd))
        return result
    return []


# ---------------------------------------------------------------------------
# Load designs from directory
# ---------------------------------------------------------------------------

POSSIBLE_CSV_NAMES = [
    "high_quality_designs.csv",
    "summary_high_iptm.csv",
    "summary_high_metrics.csv",
    "summary_all_runs.csv",
    "summary.csv",
    "folding_summary.csv",
    "high_iptm_summary.csv",
]

BINDER_SEQ_COLS = ["binder_seq", "binder_sequence", "sequence"]
LIGAND_CCD_COLS = ["ligand_ccd"]
LIGAND_SMILES_COLS = ["ligand_smiles"]
TARGET_SEQ_COLS = ["target_seq", "target_sequence"]
ID_COLS = ["id", "run_id", "design_id"]


def _find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_designs(design_output_dir):
    """Return (df, binder_col, id_col, ligand_ccd, ligand_smiles, target_seq)."""
    output_path = Path(design_output_dir)
    df = None
    for fname in POSSIBLE_CSV_NAMES:
        fpath = output_path / fname
        if fpath.exists():
            df = pd.read_csv(fpath)
            print(f"  Loaded {len(df)} designs from {fpath.name}")
            break

    if df is None:
        raise FileNotFoundError(
            f"No summary CSV found in {design_output_dir}. Tried: {POSSIBLE_CSV_NAMES}"
        )

    binder_col = _find_col(df, BINDER_SEQ_COLS)
    if binder_col is None:
        raise ValueError(f"No binder sequence column found. Expected one of {BINDER_SEQ_COLS}")

    id_col = _find_col(df, ID_COLS)

    # Ligand info – prefer CSV values, allow override via args later
    ligand_ccd = None
    ligand_smiles = None
    ccd_col = _find_col(df, LIGAND_CCD_COLS)
    smi_col = _find_col(df, LIGAND_SMILES_COLS)

    if ccd_col and df[ccd_col].notna().any():
        # Take first non-null value; assumed consistent across rows
        ligand_ccd = str(df[ccd_col].dropna().iloc[0])
    if smi_col and df[smi_col].notna().any():
        ligand_smiles = str(df[smi_col].dropna().iloc[0])

    target_seq = None
    tgt_col = _find_col(df, TARGET_SEQ_COLS)
    if tgt_col and df[tgt_col].notna().any():
        val = str(df[tgt_col].dropna().iloc[0]).strip()
        if val and val.lower() not in ("nan", "none", ""):
            target_seq = val

    return df, binder_col, id_col, ligand_ccd, ligand_smiles, target_seq


# ---------------------------------------------------------------------------
# Single competition prediction
# ---------------------------------------------------------------------------

def predict_competition(folder, binder_seq, binder_id, smiles_list,
                        target_seq, num_trunk_recycles, num_diffn_timesteps,
                        use_esm, output_dir):
    """
    Run Chai-1 on [binder_copy1, binder_copy2, (target_chains...), ligands...]
    and return a dict of metrics.
    """
    CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    chains = [
        [binder_seq, "A", "protein", {"use_esm": use_esm}],
        [binder_seq, "B", "protein", {"use_esm": use_esm}],
    ]
    chain_idx = 2  # next available index in CHAIN_IDS

    # Optional protein target chains
    target_chains = []
    if target_seq:
        target_parts = target_seq.split(":") if ":" in target_seq else [target_seq]
        for part in target_parts:
            part = part.strip()
            if part:
                chains.append([part, CHAIN_IDS[chain_idx], "protein", {"use_esm": use_esm}])
                target_chains.append(part)
                chain_idx += 1

    n_protein_chains = chain_idx  # 2 binders + target chains

    # Ligand chains
    for smiles in smiles_list:
        chains.append([smiles, CHAIN_IDS[chain_idx], "ligand", {}])
        chain_idx += 1

    folder.prep_inputs(chains, msa_directory=None)
    folder.get_embeddings()
    folder.run_trunk(num_trunk_recycles=num_trunk_recycles)
    folder.sample(num_diffn_timesteps=num_diffn_timesteps)

    res = folder.state.result
    num_tokens = folder.state.feature_context.structure_context.num_tokens

    # PAE
    pae_np = res["pae"].detach().cpu().numpy() if isinstance(res["pae"], torch.Tensor) else res["pae"]
    if pae_np.ndim == 2:
        pae_np = pae_np[np.newaxis, ...]

    full_asym_ids = folder.state.batch_inputs["token_asym_id"].squeeze().detach().cpu().numpy()
    asym_ids_np = full_asym_ids[:num_tokens]

    ipsae_raw, ipsae_sym = ipSAE(num_tokens=num_tokens, asym_ids=asym_ids_np, full_pae=pae_np)

    # pLDDT per chain
    plddt_all = res["plddt"].cpu().numpy() if isinstance(res["plddt"], torch.Tensor) else res["plddt"]
    unique_asym = np.unique(asym_ids_np)  # 1-indexed asym IDs

    def chain_plddt(asym_id):
        mask = asym_ids_np == asym_id
        return float(plddt_all[mask].mean()) if mask.any() else float("nan")

    binder1_plddt = chain_plddt(unique_asym[0])   # chain A
    binder2_plddt = chain_plddt(unique_asym[1])   # chain B (copy 2)

    # Scalar confidence metrics
    iptm = float(res["iptm"].cpu().item() if isinstance(res["iptm"], torch.Tensor) else res["iptm"])
    ptm_val = res.get("ptm", res.get("complex_ptm", None))
    ptm = float(ptm_val.cpu().item() if isinstance(ptm_val, torch.Tensor) else ptm_val) if ptm_val is not None else None
    ranking_val = res.get("ranking_score", None)
    ranking_score = float(ranking_val.cpu().item() if isinstance(ranking_val, torch.Tensor) else ranking_val) if ranking_val is not None else None

    # ipSAE between binder_copy1 (idx 0) and binder_copy2 (idx 1)
    ipsae_binder1_binder2 = float(ipsae_sym[0, 0, 1])

    # ipSAE between each binder copy and each ligand
    lig_metrics = {}
    for lig_i, smiles in enumerate(smiles_list):
        chain_label = CHAIN_IDS[n_protein_chains + lig_i]
        lig_chain_idx = n_protein_chains + lig_i  # 0-based index in unique_asym
        ipsae_copy1_lig = float(ipsae_sym[0, 0, lig_chain_idx])
        ipsae_copy2_lig = float(ipsae_sym[0, 1, lig_chain_idx])
        lig_metrics[f"ipsae_binder1_lig{lig_i+1}"] = ipsae_copy1_lig
        lig_metrics[f"ipsae_binder2_lig{lig_i+1}"] = ipsae_copy2_lig
        lig_metrics[f"ipsae_avg_lig{lig_i+1}"] = float(np.mean([ipsae_copy1_lig, ipsae_copy2_lig]))

    # Save structure
    structure_path = output_dir / f"{binder_id}_competition_chai.cif"
    folder.save(structure_path, use_entity_names=True)

    result = {
        "binder_id": binder_id,
        "binder_seq": binder_seq,
        "iptm": iptm,
        "ptm": ptm,
        "ranking_score": ranking_score,
        "plddt_mean": float(plddt_all.mean()),
        "binder1_plddt": binder1_plddt,
        "binder2_plddt": binder2_plddt,
        "ipsae_binder1_binder2": ipsae_binder1_binder2,
        "structure_path": str(structure_path),
    }
    result.update(lig_metrics)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Competition test: fold 2× binder + ligands with Chai-1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--design-output-dir", type=str, required=True,
                        help="Path to design output directory containing high_quality_designs.csv")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for competition results (default: <design-output-dir>/competition_test)")
    parser.add_argument("--ligand-smiles", type=str, default=None,
                        help="Override ligand SMILES (comma-separated for multiple)")
    parser.add_argument("--ligand-ccd", type=str, default=None,
                        help="Override ligand CCD codes (comma-separated for multiple)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-recycles", type=int, default=3)
    parser.add_argument("--num-diffusion-steps", type=int, default=200)
    parser.add_argument("--no-esm", action="store_true", default=False,
                        help="Disable ESM embeddings")

    args = parser.parse_args()

    design_dir = Path(args.design_output_dir)
    output_dir = Path(args.output_dir) if args.output_dir else design_dir / "competition_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load designs ----
    print("\n" + "="*60)
    print("Competition Test (2× binder + ligands)")
    print("="*60)

    df, binder_col, id_col, ligand_ccd_csv, ligand_smiles_csv, target_seq = load_designs(args.design_output_dir)

    # Command-line overrides
    ligand_ccd = args.ligand_ccd or ligand_ccd_csv
    ligand_smiles = args.ligand_smiles or ligand_smiles_csv

    smiles_list = get_smiles_list(ligand_ccd, ligand_smiles)

    print(f"  Designs: {len(df)}")
    print(f"  Ligands: {len(smiles_list)} ({ligand_ccd or ligand_smiles or 'none'})")
    print(f"  Target protein chains: {'yes' if target_seq else 'no'}")
    print(f"  Device: {args.device}")
    print(f"  Output: {output_dir}")
    print("="*60 + "\n")

    # ---- Initialize Chai ----
    from chai_ph.predict import ChaiFolder
    folder = ChaiFolder(device=args.device)

    results = []
    for i, row in df.iterrows():
        binder_seq = row[binder_col]
        binder_id = str(row[id_col]) if id_col else f"binder_{i}"

        print(f"\n[{i+1}/{len(df)}] {binder_id}")
        try:
            result = predict_competition(
                folder=folder,
                binder_seq=binder_seq,
                binder_id=binder_id,
                smiles_list=smiles_list,
                target_seq=target_seq,
                num_trunk_recycles=args.num_recycles,
                num_diffn_timesteps=args.num_diffusion_steps,
                use_esm=not args.no_esm,
                output_dir=output_dir,
            )
            results.append(result)

            # Brief per-design summary
            lig_summary = "  ".join(
                f"lig{j+1}: copy1={result.get(f'ipsae_binder1_lig{j+1}', float('nan')):.3f}"
                f" copy2={result.get(f'ipsae_binder2_lig{j+1}', float('nan')):.3f}"
                for j in range(len(smiles_list))
            )
            print(
                f"  iPTM={result['iptm']:.3f}  "
                f"ipsae_copies={result['ipsae_binder1_binder2']:.3f}  "
                f"{lig_summary}"
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({"binder_id": binder_id, "binder_seq": binder_seq, "error": str(e)})
        finally:
            folder.full_cleanup()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---- Save results ----
    results_df = pd.DataFrame(results)
    out_csv = output_dir / "competition_test_results.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nResults saved to: {out_csv}")

    # ---- Summary ----
    successful = results_df.dropna(subset=["iptm"]) if "iptm" in results_df.columns else results_df
    if not successful.empty:
        print("\n" + "="*60)
        print("Summary (successful predictions)")
        print("="*60)
        print(f"  N = {len(successful)}")
        print(f"  iPTM   mean={successful['iptm'].mean():.3f}  max={successful['iptm'].max():.3f}")
        print(f"  ipsae_binder1_binder2  mean={successful['ipsae_binder1_binder2'].mean():.3f}"
              f"  max={successful['ipsae_binder1_binder2'].max():.3f}")
        for j in range(len(smiles_list)):
            col = f"ipsae_avg_lig{j+1}"
            if col in successful.columns:
                print(f"  ipsae_avg_lig{j+1}  mean={successful[col].mean():.3f}"
                      f"  max={successful[col].max():.3f}")


if __name__ == "__main__":
    main()
