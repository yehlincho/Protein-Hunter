#!/usr/bin/env python3
"""Compare designed binders against a known reference binder at the interface.

Motivation
----------
Whole-chain composition filters (validation/base.filter_by_composition) catch the
over-charged / aromatic-poor "hallucination" signature cheaply, but the
mechanistically-correct quantity is the composition of the *paratope* -- the
binder residues actually contacting the target -- plus *where* on the target the
binder lands (the epitope). This script computes both, straight from predicted
complex structures, and benchmarks every design against a real reference complex
(e.g. PDB 8Z8M: a validated TNF30 VHH bound to TNFalpha).

For each complex it reports:
  * paratope size + interface charged / aromatic / hydrophobic fractions
  * whole-chain charged / aromatic fractions and net charge
  * epitope: the set of target positions contacted (mapped to within-protomer
    sequence index, so it is robust to residue renumbering and trimer copies)
  * epitope overlap vs the reference binder (shared positions + Jaccard)

Examples
--------
  # designs listed in a CSV column, benchmarked against 8Z8M
  python scripts/interface_epitope_analysis.py \
      --ref 8Z8M.cif --ref-binder-chain B --ref-target-chains A,C,E,G,I,K \
      --csv campaigns/.../best_designs_tnf_final.csv --structure-col structure_path \
      --binder-chain A --target-chains auto \
      --out results/tnf_interface_vs_8z8m.csv

  # designs from a glob of PDBs
  python scripts/interface_epitope_analysis.py --ref 8Z8M.cif \
      --ref-binder-chain B --ref-target-chains A,C,E,G,I,K \
      --designs 'campaigns/.../structures/*.pdb'
"""
from __future__ import annotations
import argparse, csv, glob, os, sys, statistics
from dataclasses import dataclass, field
from typing import Optional

import gemmi

CHARGED = set("DEKR")
AROMATIC = set("FWY")
HYDROPHOBIC = set("AILMFVWY")


def _is_aa(resname: str) -> bool:
    info = gemmi.find_tabulated_residue(resname)
    return bool(info and info.is_amino_acid())


def _one(resname: str) -> str:
    info = gemmi.find_tabulated_residue(resname)
    return info.one_letter_code.upper() if info else "X"


def _frac(letters, group) -> float:
    letters = [a for a in letters if a and a != "X"]
    return sum(1 for a in letters if a in group) / len(letters) if letters else 0.0


def _net_charge(letters) -> int:
    return sum(letters.count(a) for a in "KR") - sum(letters.count(a) for a in "DE")


@dataclass
class ComplexResult:
    complex_id: str
    path: str
    n_paratope: int = 0
    iface_charged: float = 0.0
    iface_aromatic: float = 0.0
    iface_hydrophobic: float = 0.0
    whole_charged: float = 0.0
    whole_aromatic: float = 0.0
    whole_net_charge: int = 0
    paratope_seq: str = ""
    epitope: set = field(default_factory=set)          # within-protomer positions
    epitope_shared_vs_ref: Optional[int] = None
    epitope_jaccard_vs_ref: Optional[float] = None


def analyze_complex(path: str, binder_chain: str, target_chains, cutoff: float,
                    complex_id: Optional[str] = None) -> Optional[ComplexResult]:
    """Compute interface + epitope descriptors for one complex structure.

    The epitope is keyed on the target residue *number* (seqid.num). This assumes
    the reference and design complexes share the target's canonical numbering
    (they do when the same construct / UniProt entry is used) and it is robust to
    missing residues -- e.g. a crystal (8Z8M) missing its disordered N-terminus
    (1-8) and a loop (106-111) still aligns to a full-length predicted target,
    because a residue absent from one structure is simply absent from its set.
    All copies of a homo-oligomer share one numbering, so trimer copies collapse.
    """
    st = gemmi.read_structure(path)
    if len(st) == 0:
        return None
    model = st[0]
    chain_names = {ch.name for ch in model}
    if binder_chain not in chain_names:
        raise ValueError(f"{path}: binder chain '{binder_chain}' not found "
                         f"(chains present: {sorted(chain_names)})")
    if target_chains == "auto":
        target_chains = {c for c in chain_names if c != binder_chain}
    else:
        target_chains = set(target_chains)

    ns = gemmi.NeighborSearch(model, st.cell, cutoff).populate()

    paratope, epitope = [], set()
    for res in model[binder_chain]:
        if not _is_aa(res.name):
            continue
        contacts = False
        for atom in res:
            for mark in ns.find_atoms(atom.pos, "\0", radius=cutoff):
                cra = mark.to_cra(model)
                if cra.chain.name in target_chains:
                    contacts = True
                    epitope.add(cra.residue.seqid.num)  # canonical target numbering
        if contacts:
            paratope.append(_one(res.name))

    whole = [_one(r.name) for r in model[binder_chain] if _is_aa(r.name)]
    r = ComplexResult(
        complex_id=complex_id or os.path.basename(path),
        path=path,
        n_paratope=len(paratope),
        iface_charged=_frac(paratope, CHARGED),
        iface_aromatic=_frac(paratope, AROMATIC),
        iface_hydrophobic=_frac(paratope, HYDROPHOBIC),
        whole_charged=_frac(whole, CHARGED),
        whole_aromatic=_frac(whole, AROMATIC),
        whole_net_charge=_net_charge(whole),
        paratope_seq="".join(paratope),
        epitope=epitope,
    )
    return r


def _score_epitope(r: ComplexResult, ref_epitope: set) -> None:
    if not ref_epitope:
        return
    shared = len(r.epitope & ref_epitope)
    union = len(r.epitope | ref_epitope)
    r.epitope_shared_vs_ref = shared
    r.epitope_jaccard_vs_ref = shared / union if union else 0.0


def _iter_design_paths(args):
    if args.csv:
        with open(args.csv) as f:
            for row in csv.DictReader(f):
                p = (row.get(args.structure_col) or "").strip()
                if p:
                    yield row.get("binder_id") or os.path.basename(p), p
    if args.designs:
        for p in sorted(glob.glob(args.designs)):
            yield os.path.basename(p), p


def _fmt_stat(vals):
    if not vals:
        return "n/a"
    return f"mean {statistics.mean(vals):.2f}  range {min(vals):.2f}-{max(vals):.2f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", help="reference complex PDB/CIF (e.g. 8Z8M) with a known binder")
    ap.add_argument("--ref-binder-chain", default="B")
    ap.add_argument("--ref-target-chains", default="auto",
                    help="comma-separated chains, or 'auto' (all non-binder chains)")
    ap.add_argument("--csv", help="CSV of designs with a structure-path column")
    ap.add_argument("--structure-col", default="structure_path")
    ap.add_argument("--designs", help="glob of design complex PDB/CIF files")
    ap.add_argument("--binder-chain", default="A", help="binder chain in the DESIGN complexes")
    ap.add_argument("--target-chains", default="auto",
                    help="target chains in the DESIGN complexes, or 'auto'")
    ap.add_argument("--cutoff", type=float, default=5.0, help="contact distance in Angstrom")
    ap.add_argument("--out", help="write per-design metrics to this CSV")
    args = ap.parse_args(argv)

    def parse_chains(s):
        return "auto" if s == "auto" else [c.strip() for c in s.split(",") if c.strip()]

    ref = None
    ref_epitope = set()
    if args.ref:
        ref = analyze_complex(args.ref, args.ref_binder_chain,
                              parse_chains(args.ref_target_chains), args.cutoff,
                              complex_id="REFERENCE:" + os.path.basename(args.ref))
        ref_epitope = ref.epitope
        print(f"\n=== REFERENCE binder: {ref.complex_id} (chain {args.ref_binder_chain}) ===")
        print(f"  paratope: {ref.n_paratope} residues  [{ref.paratope_seq}]")
        print(f"  interface  charged {ref.iface_charged:.2f}   aromatic {ref.iface_aromatic:.2f}"
              f"   hydrophobic {ref.iface_hydrophobic:.2f}")
        print(f"  whole-chain charged {ref.whole_charged:.2f}   aromatic {ref.whole_aromatic:.2f}"
              f"   net charge {ref.whole_net_charge:+d}")
        print(f"  epitope: {len(ref_epitope)} target positions contacted")

    results = []
    errors = 0
    for cid, path in _iter_design_paths(args):
        if not os.path.exists(path):
            errors += 1
            continue
        try:
            r = analyze_complex(path, args.binder_chain,
                                parse_chains(args.target_chains), args.cutoff, complex_id=cid)
        except Exception as e:
            print(f"  ! {cid}: {e}", file=sys.stderr)
            errors += 1
            continue
        if r is None or r.n_paratope == 0:
            continue
        _score_epitope(r, ref_epitope)
        results.append(r)

    if not results:
        print("\nNo design complexes analysed. Check --csv/--designs and chain names.")
        return 1

    n = len(results)
    ic = [r.iface_charged for r in results]
    ia = [r.iface_aromatic for r in results]
    print(f"\n=== DESIGNS: {n} complexes (skipped {errors}) ===")
    print(f"  mean paratope size: {statistics.mean(r.n_paratope for r in results):.0f} residues")
    print(f"  interface charged : {_fmt_stat(ic)}"
          + (f"   |  ref {ref.iface_charged:.2f}" if ref else ""))
    print(f"  interface aromatic: {_fmt_stat(ia)}"
          + (f"   |  ref {ref.iface_aromatic:.2f}" if ref else ""))
    if ref:
        le = sum(1 for v in ic if v <= ref.iface_charged)
        print(f"  designs with interface charge <= reference ({ref.iface_charged:.2f}): {le}/{n}")
        ge = sum(1 for r in results if r.iface_aromatic >= ref.iface_aromatic)
        print(f"  designs with interface aromatic >= reference ({ref.iface_aromatic:.2f}): {ge}/{n}")
        jac = [r.epitope_jaccard_vs_ref for r in results if r.epitope_jaccard_vs_ref is not None]
        if jac:
            print(f"  epitope overlap vs reference (Jaccard): {_fmt_stat(jac)}")
            print(f"  designs sharing >=50% of the reference epitope: "
                  f"{sum(1 for r in results if (r.epitope_shared_vs_ref or 0) >= 0.5*len(ref_epitope))}/{n}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        cols = ["complex_id", "n_paratope", "iface_charged", "iface_aromatic",
                "iface_hydrophobic", "whole_charged", "whole_aromatic",
                "whole_net_charge", "epitope_size", "epitope_shared_vs_ref",
                "epitope_jaccard_vs_ref", "paratope_seq", "path"]
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in results:
                w.writerow([r.complex_id, r.n_paratope, f"{r.iface_charged:.4f}",
                            f"{r.iface_aromatic:.4f}", f"{r.iface_hydrophobic:.4f}",
                            f"{r.whole_charged:.4f}", f"{r.whole_aromatic:.4f}",
                            r.whole_net_charge, len(r.epitope),
                            r.epitope_shared_vs_ref,
                            "" if r.epitope_jaccard_vs_ref is None else f"{r.epitope_jaccard_vs_ref:.4f}",
                            r.paratope_seq, r.path])
        print(f"\nWrote per-design metrics -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
