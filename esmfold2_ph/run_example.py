"""
ESMFold2 Protein Hunter — example folds covering all modalities.

Run from repo root (inside the `esmfold2` conda env — see setup_esmfold2.sh):
  python esmfold2_ph/run_example.py

Unlike boltz_ph/chai_ph/af3_ph (which run a design loop), ESMFold2 is a
structure-prediction / validation backend, so this example exercises the
folding oracle directly:

  1. Monomer fold (single protein chain)
  2. Binder + protein target complex
  3. Multimer target (binder + heterodimer target)
  4. Small-molecule complex (protein + SAH cofactor by CCD)
  5. Protein–DNA complex
  6. Cross-validation of a design CSV via ESMFold2Validator

Predicted structures are written to  results_esmfold2/<name>.cif  and the
validation run to  results_esmfold2/validation/.
"""

import os
from pathlib import Path

from esmfold2_ph.predict import ESMFold2Folder

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "results_esmfold2")).resolve()
OUT.mkdir(parents=True, exist_ok=True)
GPU = os.environ.get("ESMFOLD2_GPU", "cuda:0")

# ── sequences ─────────────────────────────────────────────────────────────────
PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)
IL17RA = (
    "LRLLDHRALVCSQPGLNCTVKNSTCLDDSWIHPRNLTPSSPKDLQIQLHFAHTQQGDLFPVAHIEWTLQT"
    "DASILYLEGAELSVLQLNTNERLCVRFEFLSKLRHHHRRWRFTFSHFVVDPDQEYEVTVHHLPKPIPDGD"
)
BINDER = "GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK"


def fold_and_report(folder, name, chains):
    print(f"\n{'='*60}\n{name}\n{'='*60}")
    result = folder.fold(chains)
    cif = folder.save(result, OUT / f"{name}.cif")
    m = folder.extract_metrics(result)
    plddt = f"{m['plddt']:.3f}" if m["plddt"] is not None else "N/A"
    ptm = f"{m['ptm']:.3f}" if m["ptm"] is not None else "N/A"
    iptm = f"{m['iptm']:.3f}" if m["iptm"] is not None else "N/A"
    print(f"  ✓ {cif.name}  pLDDT={plddt}  pTM={ptm}  ipTM={iptm}")


def main():
    folder = ESMFold2Folder(device=GPU, num_loops=20, num_sampling_steps=100)
    folder.initialize()
    try:
        # 1. Monomer
        fold_and_report(folder, "1_monomer", [[BINDER, "A", "protein", {}]])

        # 2. Binder + protein target complex
        fold_and_report(folder, "2_binder_target", [
            [BINDER, "A", "protein", {}],
            [PDL1, "B", "protein", {}],
        ])

        # 3. Multimer target (heterodimer)
        fold_and_report(folder, "3_multimer_target", [
            [BINDER, "A", "protein", {}],
            [PDL1, "B", "protein", {}],
            [IL17RA, "C", "protein", {}],
        ])

        # 4. Small-molecule complex — SAH cofactor by CCD code
        fold_and_report(folder, "4_ligand_complex", [
            [BINDER, "A", "protein", {}],
            ["SAH", "L", "ligand", {}],
        ])

        # 5. Protein–DNA complex
        fold_and_report(folder, "5_protein_dna", [
            [BINDER, "A", "protein", {}],
            ["GATAGCGCTATC", "B", "dna", {}],
        ])
    finally:
        folder.cleanup()

    # 6. Cross-validation of a small design CSV via the validation layer
    import pandas as pd
    from validation.esmfold2_validator import ESMFold2Validator
    from validation.base import ValidationInput

    csv_path = OUT / "example_designs.csv"
    pd.DataFrame({"id": ["d0", "d1"], "sequence": [BINDER, BINDER[::-1]]}).to_csv(csv_path, index=False)

    validator = ESMFold2Validator(output_dir=str(OUT / "validation"), device=GPU)
    try:
        vin = ValidationInput.from_csv(str(csv_path), target_seq=PDL1)
        results = validator.validate_batch(vin, iptm_threshold=0.6, plddt_threshold=0.7)
        print("\n6_validation results:")
        for r in results:
            print(f"  {r.binder_id}: iPTM={r.iptm}  pLDDT={r.plddt}")
    finally:
        validator.cleanup()


if __name__ == "__main__":
    main()
