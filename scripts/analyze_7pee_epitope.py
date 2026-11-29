"""
Where does the cycle-0 (randomly hallucinated) binder land on Trop2 / 7PEE chain A?

Reads the cycle-0 complexes produced by scripts/run_7pee_cycle0.py, computes the
epitope (target residues contacted by the binder) and the paratope, and reports
per-design metrics plus a per-residue epitope frequency map in Trop2 author
numbering (7PEE chain A starts at residue 32).
"""

import argparse, glob, json, os, re
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
OUT = ROOT / "campaigns" / "experiments" / "TROP2_7PEE" / "cycle0"
# Predicted complexes renumber the target chain 1..237, so residue i in the
# model is Trop2 author residue i + 31 (7PEE chain A spans 32-268 contiguously,
# 237 residues, verified against the deposited structure).
RESNUM_OFFSET = 31
CUTOFF = 5.0          # heavy-atom contact cutoff (Angstrom)

CHARGED, AROMATIC, HYDROPHOBIC = set("DEKR"), set("FWY"), set("AILMFVWY")

# Trop2 ECD domain boundaries (UniProt P09758 / 7PEE), author numbering
DOMAINS = [
    ("N-term/TY cys-rich", 32, 68),
    ("Thyroglobulin type-1", 69, 145),
    ("Cys-poor / stalk",   146, 205),
    ("C-term beta-rich",   206, 268),
]



# Chain-A residues buried at the native 7PEE Trop2 homodimer interface (A-D pair).
# A hallucinated binder landing here is suspicious: it is docking onto the
# physiological dimerisation surface rather than a fresh, druggable epitope.
NATIVE_DIMER_A = {
    40, 41, 72, 78, 79, 80, 81, 82, 83, 85, 86, 87, 88, 89, 90, 91, 92, 93, 95,
    96, 97, 98, 99, 100, 101, 102, 129, 131, 133, 134, 135, 138, 155, 159, 161,
    195, 196, 197, 200, 202, 204, 227, 228, 230, 231, 232, 233, 254, 255, 256,
    257, 258, 259, 260, 261, 262, 265, 266, 268,
}

def one(res):
    info = gemmi.find_tabulated_residue(res.name)
    return info.one_letter_code.upper() if info else "X"


def load_model(path):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    return st[0]


def _coords(chain):
    """Heavy-atom coords per residue -> (list_of_residues, Nx3 array, res_index_per_atom)."""
    res, xyz, owner = [], [], []
    for i, r in enumerate(chain):
        info = gemmi.find_tabulated_residue(r.name)
        if not (info and info.is_amino_acid()):
            continue
        res.append(r)
        for a in r:
            if a.element == gemmi.Element('H'):
                continue
            xyz.append([a.pos.x, a.pos.y, a.pos.z])
            owner.append(len(res) - 1)
    return res, np.asarray(xyz, dtype=np.float32), np.asarray(owner)


def interface(path, binder_ch, target_ch, cutoff=CUTOFF, offset=0):
    """Return (epitope {target_author_resnum: aa}, paratope {binder_idx: aa}, binder_seq).

    `offset` is added to target residue numbers to convert model numbering into
    7PEE author numbering.
    """
    model = load_model(path)
    names = [c.name for c in model]
    if binder_ch not in names or target_ch not in names:
        return None

    bres, bxyz, bown = _coords(model[binder_ch])
    tres, txyz, town = _coords(model[target_ch])
    if not len(bxyz) or not len(txyz):
        return None

    # pairwise heavy-atom distances (few thousand atoms -> cheap)
    d2 = ((bxyz[:, None, :] - txyz[None, :, :]) ** 2).sum(-1)
    bi, ti = np.nonzero(d2 <= cutoff ** 2)

    epitope, paratope = {}, {}
    for b, t in zip(bown[bi], town[ti]):
        paratope[int(b)] = one(bres[b])
        epitope[int(tres[t].seqid.num) + offset] = one(tres[t])
    return epitope, paratope, "".join(one(r) for r in bres)



def ca_sanity(path, binder_ch):
    """Median consecutive CA-CA distance on the binder, plus % of bonds > 4.5 A.

    A real polypeptide sits at ~3.8 A. Values far above that mean the backbone
    is not a connected chain, which makes any epitope read off it meaningless.
    """
    model = load_model(path)
    if binder_ch not in [c.name for c in model]:
        return None, None
    ca = []
    for r in model[binder_ch]:
        a = r.find_atom("CA", "*")
        if a is not None:
            ca.append([a.pos.x, a.pos.y, a.pos.z])
    if len(ca) < 3:
        return None, None
    ca = np.asarray(ca)
    d = np.linalg.norm(ca[1:] - ca[:-1], axis=1)
    return round(float(np.median(d)), 2), round(float((d > 4.5).mean()), 3)


def frac(letters, group):
    letters = [a for a in letters if a != "X"]
    return round(sum(1 for a in letters if a in group) / len(letters), 3) if letters else 0.0


def domain_of(num):
    for name, lo, hi in DOMAINS:
        if lo <= num <= hi:
            return name
    return "?"


def collect_boltz():
    rows = []
    csv = OUT / "boltz" / "summary_all_runs.csv"
    met = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    for pdb in sorted(glob.glob(str(OUT / "boltz" / "**" / "*predicted_cycle_0.pdb"), recursive=True)):
        if "_fixed" in os.path.basename(pdb):
            continue
        m = re.search(r"_run_(\d+)_", os.path.basename(pdb))
        run_id = int(m.group(1)) if m else -1
        r = {"pipeline": "boltz", "run_id": run_id, "path": pdb}
        if not met.empty and "run_id" in met.columns and run_id in set(met.run_id):
            row = met[met.run_id == run_id].iloc[0]
            for k in ("cycle_0_iptm", "cycle_0_ipsae", "cycle_0_plddt", "cycle_0_iplddt"):
                r[k.replace("cycle_0_", "")] = row.get(k)
        rows.append(r)
    return rows


def plddt_from_bfactor(path, chain):
    """Mean B-factor over a chain. af3 stores per-atom pLDDT there (0-100)."""
    model = load_model(path)
    if chain not in [c.name for c in model]:
        return None
    vals = [a.b_iso for r in model[chain] for a in r]
    if not vals:
        return None
    m = float(np.mean(vals))
    return round(m / 100.0 if m > 1.5 else m, 3)


def collect_af3():
    rows = []
    for pdb in sorted(glob.glob(str(OUT / "af3" / "**" / "cycle-0.pdb"), recursive=True)):
        d = os.path.dirname(pdb)
        m = re.search(r"iteration-(\d+)", d)
        r = {"pipeline": "af3", "run_id": int(m.group(1)) if m else -1, "path": pdb}
        # af3_ph.pipeline.write_outputs writes only the cif, so there is no
        # confidence json to read; iptm stays unavailable for cycle-0 folds.
        js = glob.glob(os.path.join(d, "*summary_confidences.json"))
        if js:
            with open(js[0]) as f:
                c = json.load(f)
            cp = c.get("chain_pair_iptm")
            r["iptm"] = (max(cp[0][1], cp[1][0])
                         if cp and len(cp) > 1 else c.get("iptm"))
        r["plddt"] = plddt_from_bfactor(pdb, "A")
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binder-chain", default="A")
    ap.add_argument("--target-chain", default="B")
    ap.add_argument("--cutoff", default=CUTOFF, type=float)
    ap.add_argument("--offset", default=RESNUM_OFFSET, type=int,
                    help="added to model target resnums to reach 7PEE author numbering")
    args = ap.parse_args()

    rows = collect_boltz() + collect_af3()
    if not rows:
        print(f"No cycle-0 structures found under {OUT}")
        return

    recs, epi_counter, epi_by_pipeline = [], Counter(), {}
    for r in rows:
        res = interface(r["path"], args.binder_chain, args.target_chain,
                        args.cutoff, offset=args.offset)
        if res is None:
            print(f"  [skip] chains {args.binder_chain}/{args.target_chain} not in {r['path']}")
            continue
        epitope, paratope, bseq = res
        ca_med, ca_bad = ca_sanity(r["path"], args.binder_chain)
        binder_plddt = plddt_from_bfactor(r["path"], args.binder_chain)
        target_plddt = plddt_from_bfactor(r["path"], args.target_chain)
        nums = sorted(epitope)
        epi_counter.update(nums)
        epi_by_pipeline.setdefault(r["pipeline"], Counter()).update(nums)
        doms = Counter(domain_of(n) for n in nums)
        recs.append({
            **{k: r.get(k) for k in ("pipeline", "run_id", "iptm", "ipsae", "plddt", "iplddt")},
            "binder_len": len(bseq),
            "binder_plddt": binder_plddt,
            "target_plddt": target_plddt,
            "ca_ca_median": ca_med,
            "ca_ca_broken_frac": ca_bad,
            "n_epitope": len(nums),
            "n_paratope": len(paratope),
            "epitope_charged": frac(list(epitope.values()), CHARGED),
            "paratope_charged": frac(list(paratope.values()), CHARGED),
            "paratope_aromatic": frac(list(paratope.values()), AROMATIC),
            "paratope_hydrophobic": frac(list(paratope.values()), HYDROPHOBIC),
            "top_domain": doms.most_common(1)[0][0] if doms else "-",
            "dimer_overlap": round(len(set(nums) & NATIVE_DIMER_A) / len(nums), 3) if nums else 0.0,
            "epitope": ",".join(str(n) for n in nums),
            "path": r["path"],
        })

    df = pd.DataFrame(recs).sort_values(["pipeline", "run_id"])
    outdir = OUT.parent
    df.to_csv(outdir / "cycle0_interface_metrics.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 100)
    print("Cycle-0 hallucinated interfaces on Trop2 (7PEE chain A)")
    print("=" * 100)
    # paratope composition is omitted: at cycle 0 the binder is 70-100% X,
    # so side-chain fractions come from a handful of residues and mislead.
    cols = ["pipeline", "run_id", "iptm", "ipsae", "binder_len",
            "binder_plddt", "target_plddt", "ca_ca_median", "ca_ca_broken_frac",
            "n_epitope", "dimer_overlap", "top_domain"]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))

    print("\n--- Epitope hotspots (residues hit by >=2 designs, Trop2 numbering) ---")
    hot = [(n, c) for n, c in sorted(epi_counter.items()) if c >= 2]
    for n, c in sorted(hot, key=lambda x: -x[1])[:40]:
        print(f"  {n:>4}  hits={c:<3} domain={domain_of(n)}")

    print("\n--- Domain-level epitope usage (residue-contact counts summed over designs) ---")
    for name, lo, hi in DOMAINS:
        tot = sum(c for n, c in epi_counter.items() if lo <= n <= hi)
        per = {p: sum(c for n, c in cc.items() if lo <= n <= hi) for p, cc in epi_by_pipeline.items()}
        print(f"  {name:<24} ({lo}-{hi})  total={tot:<5} " +
              "  ".join(f"{p}={v}" for p, v in sorted(per.items())))

    n_designs = len(df)
    print(f"\n--- Consensus: fraction of the {n_designs} designs contacting each hotspot ---")
    for n, c in sorted(epi_counter.items(), key=lambda x: (-x[1], x[0]))[:20]:
        flag = " [native dimer surface]" if n in NATIVE_DIMER_A else ""
        print(f"  Trop2 {n:>4}  {c}/{n_designs} designs  {domain_of(n)}{flag}")

    print(f"\nSaved {outdir/'cycle0_interface_metrics.csv'}")


if __name__ == "__main__":
    main()
