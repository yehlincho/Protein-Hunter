#!/usr/bin/env python3
"""
Simple ESMFold2 structure prediction from a dataframe.

Takes a CSV with 'id' and 'sequence' columns and folds each sequence with
ESMFold2, writing one mmCIF per row plus a `folding_summary.csv` in the
ProteinHunter standard format (id, sequence, iptm, plddt, structure_path, ptm).

Multi-chain complexes: put ':' between chains in the 'sequence' cell
(chain A, B, C, ...), matching the convention used by af3_ph / chai_ph.

    python -m esmfold2_ph.folding --input-csv designs.csv --output-dir ./folded
"""

import argparse
from pathlib import Path

import pandas as pd

from esmfold2_ph.predict import ESMFold2Folder


def _chains_from_sequence(sequence: str):
    """Split a ':'-separated sequence string into ESMFold2Folder chain specs."""
    chain_ids = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    parts = [s.strip() for s in str(sequence).split(":") if s.strip()]
    return [[seq, chain_ids[i], "protein", {}] for i, seq in enumerate(parts)]


def fold_sequence(sequence: str, seq_id: str, folder: ESMFold2Folder,
                  output_dir: str, seed: int = 0) -> dict:
    """Fold a single (optionally multi-chain) sequence and save as mmCIF."""
    print(f"\n{'='*60}")
    print(f"Folding: {seq_id}")
    print(f"Sequence length: {len(str(sequence).replace(':', ''))}")
    print(f"{'='*60}\n")

    chains = _chains_from_sequence(sequence)
    result = folder.fold(chains, seed=seed)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cif_path = out_path / f"{seq_id}.cif"
    folder.save(result, cif_path)

    metrics = folder.extract_metrics(result)
    plddt = metrics.get("plddt")
    ptm = metrics.get("ptm")
    iptm = metrics.get("iptm")

    print(f"✓ Saved: {cif_path}")
    if plddt is not None:
        print(f"  pLDDT: {plddt:.3f}")
    if ptm is not None:
        print(f"  pTM: {ptm:.3f}")
    if iptm is not None:
        print(f"  ipTM: {iptm:.3f}")

    return {
        "id": seq_id,
        "sequence": sequence,
        "iptm": iptm,
        "plddt": plddt,
        "ptm": ptm,
        "structure_path": str(cif_path),
    }


def parse_arguments():
    parser = argparse.ArgumentParser(description="Fold sequences from CSV with ESMFold2")
    parser.add_argument("--input-csv", type=str, required=True,
                        help='CSV with "id" and "sequence" columns (":" separates chains)')
    parser.add_argument("--output-dir", type=str, default="./folded_structures",
                        help="Directory to save output CIF files")
    parser.add_argument("--model-id", type=str, default="biohub/ESMFold2",
                        help="HuggingFace model id for the local ESMFold2 model")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    parser.add_argument("--num-loops", type=int, default=20)
    parser.add_argument("--num-sampling-steps", type=int, default=100)
    parser.add_argument("--num-diffusion-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    # Hosted fast-inference path
    parser.add_argument("--use-fast-api", action="store_true",
                        help="Use the hosted esmfold2-fast API instead of local weights")
    parser.add_argument("--api-url", type=str, default="https://biohub.ai")
    parser.add_argument("--api-token", type=str, default=None)
    parser.add_argument("--fast-model", type=str, default="esmfold2-fast-2026-05")
    return parser.parse_args()


def main():
    args = parse_arguments()

    print(f"Loading sequences from: {args.input_csv}")
    df = pd.read_csv(args.input_csv)
    if "id" not in df.columns or "sequence" not in df.columns:
        raise ValueError("CSV must contain 'id' and 'sequence' columns")
    print(f"Found {len(df)} sequences to fold")

    folder = ESMFold2Folder(
        device=args.device,
        model_id=args.model_id,
        num_loops=args.num_loops,
        num_sampling_steps=args.num_sampling_steps,
        num_diffusion_samples=args.num_diffusion_samples,
        seed=args.seed,
        use_fast_api=args.use_fast_api,
        api_url=args.api_url,
        api_token=args.api_token,
        fast_model=args.fast_model,
    )
    folder.initialize()

    results = []
    try:
        for _, row in df.iterrows():
            try:
                results.append(
                    fold_sequence(row["sequence"], row["id"], folder,
                                  args.output_dir, seed=args.seed)
                )
            except Exception as e:
                import traceback
                print(f"✗ Error folding {row['id']}: {e}")
                traceback.print_exc()
                results.append({
                    "id": row["id"], "sequence": row["sequence"],
                    "iptm": None, "plddt": None, "ptm": None,
                    "structure_path": None, "error": str(e),
                })
    finally:
        folder.cleanup()

    summary_path = Path(args.output_dir) / "folding_summary.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False)
    print(f"\n{'='*60}")
    print(f"✓ Complete! Summary saved to: {summary_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
