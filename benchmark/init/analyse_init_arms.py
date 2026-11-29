"""Structural diversity + fold character of CYCLE-0 seed folds, arm x target.

Generalises benchmark/init/init_diversity.py (two hard-coded arms, one target)
to the 3-arm x 4-target cycle-0 sweep produced by run_init_arms.py. The
descriptor and TM-score definitions are taken from that script unchanged:

  * diversity   = mean/median pairwise TM-score WITHIN an arm, binder chain A
                  only, USalign -TMscore 0, normalised by the shorter chain.
                  LOW TM = MORE diverse.
  * descriptors = pLDDT (mean B-factor), radius of gyration, helix %
                  (CA i->i+3 in 4.8-6.5 A), hydrophobic %, 'broken %'
                  (CA-CA virtual bonds >1 A off the physical 3.8 A).

Pairwise TM values are NOT independent -- every structure sits in many pairs --
so we report spread (sd, quantiles, bootstrap-over-structures CI) and never a
p-value over pairs.

Writes: descriptors.csv, pairwise_tm.csv, summary.csv  (plus stdout tables).
"""

import argparse
import itertools
import json
import re
import statistics as st
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
USALIGN = "/usr/local/bin/USalign"
DEFAULT_ROOT = Path("/ssd/yehlin/init_arms_cycle0")

TARGETS = [("pdl1", "protein"), ("tnf", "protein"),
           ("fad", "ligand"), ("iai", "ligand")]
ARMS = ["percentX100", "percentX70", "gumbel"]

T3 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
      'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
      'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
      'TYR': 'Y', 'VAL': 'V', 'UNK': 'X'}
HYD = set("AVILMFWYC")


def extract_binder(pdb: Path, out: Path) -> int:
    """Chain A only -- the binder. Target chains would dominate any alignment."""
    keep = [l for l in open(pdb) if l.startswith("ATOM") and l[21] == "A"]
    out.write_text("".join(keep) + "END\n")
    return len(keep)


def descriptors(pdb: Path) -> dict:
    ca, bf, seq = [], [], {}
    for l in open(pdb):
        if not l.startswith("ATOM") or l[21] != "A":
            continue
        seq[int(l[22:26])] = l[17:20].strip()
        if l[12:16].strip() == "CA":
            ca.append([float(l[30 + 8 * i:38 + 8 * i]) for i in range(3)])
            bf.append(float(l[60:66]))
    ca = np.array(ca)
    s = "".join(T3.get(v, "?") for v in seq.values())
    rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
    d13 = np.linalg.norm(ca[:-3] - ca[3:], axis=1)            # CA(i)->CA(i+3)
    helix = float(100 * ((d13 > 4.8) & (d13 < 6.5)).mean())
    bond = np.linalg.norm(ca[1:] - ca[:-1], axis=1)           # ~3.8 A in real protein
    return dict(n=len(ca), plddt=float(np.mean(bf)), rg=rg, helix=helix,
                bond=float(np.median(bond)),
                broken=float(100 * (np.abs(bond - 3.8) > 1.0).mean()),
                hyd=100 * sum(c in HYD for c in s) / max(len(s), 1), seq=s)


def tmscore(a: Path, b: Path):
    """TM-score normalised by the SHORTER chain, so unequal lengths compare fairly."""
    r = subprocess.run([USALIGN, str(a), str(b), "-TMscore", "0"],
                       capture_output=True, text=True)
    vals = re.findall(r"TM-score=\s*([0-9.]+)", r.stdout)
    return max(float(v) for v in vals) if vals else None


def cycle0_metrics(cell: Path):
    """Mean cycle-0 ipTM / pLDDT from summary_all_runs.csv, if it exists.

    The CSV is wide: pipeline.py writes cycle_0_iptm / cycle_0_plddt /
    cycle_0_ipsae for the INITIAL fold (pipeline.py:1009-1016), i.e. exactly the
    predicted_cycle_0.pdb structures analysed here.
    """
    csv = cell / "summary_all_runs.csv"
    if not csv.exists():
        return {}
    try:
        import pandas as pd
        df = pd.read_csv(csv)
    except Exception:
        return {}
    out = {"n_rows": int(len(df))}
    for key, col in (("iptm", "cycle_0_iptm"), ("plddt_csv", "cycle_0_plddt"),
                     ("ipsae", "cycle_0_ipsae")):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals):
                out[key] = float(vals.mean())
    return out


def boot_ci(structs, pair_lookup, n_boot=2000, seed=0):
    """CI on the mean pairwise TM by resampling STRUCTURES, not pairs.

    Pairs share structures, so resampling pairs would understate the spread.
    """
    rng = np.random.default_rng(seed)
    k = len(structs)
    if k < 3:
        return (float("nan"), float("nan"))
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, k, k)
        vals = [pair_lookup[(min(i, j), max(i, j))]
                for i, j in itertools.combinations(idx, 2) if i != j]
        if vals:
            means.append(float(np.mean(vals)))
    if not means:
        return (float("nan"), float("nan"))
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    root = Path(a.root)

    work = HERE / "binders_arms"
    work.mkdir(exist_ok=True)

    desc_rows, pair_rows, summary_rows = [], [], []

    for tkey, modality in TARGETS:
        for arm in ARMS:
            cell = root / f"{tkey}_{arm}"
            pdbs = sorted(cell.glob("0_protein_hunter_design/run_*/*predicted_cycle_0.pdb"))
            files, D = [], []
            for i, p in enumerate(pdbs):
                out = work / f"{tkey}_{arm}_{i:03d}.pdb"
                if extract_binder(p, out) == 0:
                    continue
                files.append(out)
                d = descriptors(p)
                d.update(target=tkey, modality=modality, arm=arm, idx=i, src=str(p))
                D.append(d)
                desc_rows.append(d)
            if len(files) < 2:
                print(f"[skip] {tkey}/{arm}: {len(files)} structure(s)")
                if files:
                    summary_rows.append(dict(target=tkey, modality=modality, arm=arm,
                                             n=len(files), pairs=0))
                continue

            pairs = list(itertools.combinations(range(len(files)), 2))
            with ThreadPoolExecutor(a.workers) as ex:
                tms = list(ex.map(lambda ij: tmscore(files[ij[0]], files[ij[1]]), pairs))
            lookup, vals = {}, []
            for (i, j), t in zip(pairs, tms):
                if t is None:
                    continue
                lookup[(i, j)] = t
                vals.append(t)
                pair_rows.append(dict(target=tkey, arm=arm, i=i, j=j, tm=t))
            if not vals:
                continue

            lo, hi = boot_ci(list(range(len(files))), lookup)
            m = lambda k: st.mean(x[k] for x in D)
            sd = lambda k: st.pstdev([x[k] for x in D])
            cm = cycle0_metrics(cell)
            summary_rows.append(dict(
                target=tkey, modality=modality, arm=arm, n=len(D), pairs=len(vals),
                tm_mean=st.mean(vals), tm_median=st.median(vals),
                tm_sd=st.pstdev(vals), tm_ci_lo=lo, tm_ci_hi=hi,
                tm_p10=float(np.percentile(vals, 10)),
                tm_p90=float(np.percentile(vals, 90)),
                frac_lt_030=100 * sum(t < 0.30 for t in vals) / len(vals),
                frac_gt_050=100 * sum(t > 0.50 for t in vals) / len(vals),
                len_mean=m("n"), len_sd=sd("n"),
                plddt=m("plddt"), plddt_sd=sd("plddt"),
                rg=m("rg"), rg_sd=sd("rg"),
                helix=m("helix"), helix_sd=sd("helix"),
                broken=m("broken"), hyd=m("hyd"),
                csv_iptm=cm.get("iptm"), csv_plddt=cm.get("plddt_csv"),
                csv_ipsae=cm.get("ipsae"), csv_rows=cm.get("n_rows"),
            ))
            print(f"[ok] {tkey}/{arm}: n={len(D)} pairs={len(vals)} "
                  f"meanTM={st.mean(vals):.3f}", flush=True)

    import pandas as pd
    pd.DataFrame(desc_rows).to_csv(HERE / "descriptors.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(HERE / "pairwise_tm.csv", index=False)
    S = pd.DataFrame(summary_rows)
    S.to_csv(HERE / "summary.csv", index=False)

    if S.empty:
        print("no cells analysed")
        return

    cols = ["target", "modality", "arm", "n", "tm_mean", "tm_median", "tm_sd",
            "tm_ci_lo", "tm_ci_hi", "frac_lt_030", "frac_gt_050",
            "helix", "rg", "plddt", "broken", "hyd", "csv_iptm", "csv_plddt"]
    with pd.option_context("display.width", 220, "display.max_columns", 50):
        print("\n", S[[c for c in cols if c in S.columns]].round(3).to_string(index=False))
    print("\nLOW mean TM-score = MORE diverse seed folds.")
    print("CI is a bootstrap over STRUCTURES (pairs are not independent); "
          "no p-value is computed over pairs.")


if __name__ == "__main__":
    main()
