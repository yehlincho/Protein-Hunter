"""Structural diversity of CYCLE-0 seed folds: percent_X random init vs softmax(Gumbel).

Cycle-0 only -- no design cycles, so this measures what the initialisation itself
produces, before MPNN has touched anything.

Diversity = how UNLIKE each other the seeds in one arm are. Reported as the mean
pairwise TM-score within an arm (binder chain A only, length-normalised by the
shorter chain so unequal binder lengths stay comparable). LOW TM = diverse.

Also reports per-structure shape descriptors so a TM difference can be read as
"different folds" vs "same fold, different size".
"""
import re, subprocess, itertools, statistics as st
from pathlib import Path
import numpy as np

ROOT = Path("/home/jupyter-yehlin/ProteinHunter/results_boltz")
ARMS = {"percent_X": ROOT / "1TNF_v3_consensus_epitope_len75_95",
        "gumbel":    ROOT / "1TNF_v3_consensus_gumbel2"}
USALIGN = "/usr/local/bin/USalign"
WORK = Path(__file__).resolve().parent / "binders"
WORK.mkdir(exist_ok=True)

T3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
      'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
      'THR':'T','TRP':'W','TYR':'Y','VAL':'V','UNK':'X'}
HYD = set("AVILMFWYC")


def extract_binder(pdb, out):
    """Chain A only -- the binder. Target chains would dominate any alignment."""
    keep = [l for l in open(pdb) if l.startswith("ATOM") and l[21] == "A"]
    out.write_text("".join(keep) + "END\n")
    return len(keep)


def descriptors(pdb):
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
    d13 = np.linalg.norm(ca[:-3] - ca[3:], axis=1)          # CA(i)->CA(i+3)
    helix = float(100 * ((d13 > 4.8) & (d13 < 6.5)).mean())
    # CA-CA virtual bond: ~3.8 A in real protein. Far off => spaghetti backbone.
    bond = np.linalg.norm(ca[1:] - ca[:-1], axis=1)
    return dict(n=len(ca), plddt=float(np.mean(bf)), rg=rg, helix=helix,
                bond=float(np.median(bond)),
                broken=float(100 * (np.abs(bond - 3.8) > 1.0).mean()),
                hyd=100 * sum(c in HYD for c in s) / max(len(s), 1), seq=s)


def tmscore(a, b):
    """TM-score normalised by the SHORTER chain, so unequal lengths compare fairly."""
    r = subprocess.run([USALIGN, str(a), str(b), "-TMscore", "0"],
                       capture_output=True, text=True)
    vals = re.findall(r"TM-score=\s*([0-9.]+)", r.stdout)
    return max(float(v) for v in vals) if vals else None


def main():
    print(f"{'arm':12s}{'n':>4s}{'len':>8s}{'pLDDT':>8s}{'Rg':>7s}"
          f"{'helix%':>8s}{'broken%':>9s}{'hyd%':>7s}")
    desc, files = {}, {}
    for arm, d in ARMS.items():
        pdbs = sorted(d.glob("**/*predicted_cycle_0.pdb"))
        files[arm], desc[arm] = [], []
        for i, p in enumerate(pdbs):
            out = WORK / f"{arm}_{i:03d}.pdb"
            if extract_binder(p, out) == 0:
                continue
            files[arm].append(out)
            desc[arm].append(descriptors(p))
        D = desc[arm]
        m = lambda k: st.mean(x[k] for x in D)
        print(f"{arm:12s}{len(D):>4d}{m('n'):>8.1f}{m('plddt'):>8.2f}{m('rg'):>7.1f}"
              f"{m('helix'):>8.1f}{m('broken'):>9.1f}{m('hyd'):>7.1f}")

    print(f"\n{'arm':12s}{'pairs':>7s}{'meanTM':>9s}{'medTM':>8s}{'<0.3':>7s}{'>0.5':>7s}"
          f"{'Rg sd':>8s}{'len sd':>8s}")
    for arm in ARMS:
        fs = files[arm]
        tms = [t for a, b in itertools.combinations(fs, 2)
               if (t := tmscore(a, b)) is not None]
        lo = 100 * sum(t < 0.3 for t in tms) / len(tms)
        hi = 100 * sum(t > 0.5 for t in tms) / len(tms)
        print(f"{arm:12s}{len(tms):>7d}{st.mean(tms):>9.3f}{st.median(tms):>8.3f}"
              f"{lo:>6.0f}%{hi:>6.0f}%"
              f"{st.pstdev([x['rg'] for x in desc[arm]]):>8.2f}"
              f"{st.pstdev([x['n'] for x in desc[arm]]):>8.1f}")

    print("\nLOW mean TM-score = MORE diverse seed folds.")
    print("'broken%' = CA-CA virtual bonds >1 A off the physical 3.8 A "
          "(the spaghetti-backbone signature).")


if __name__ == "__main__":
    main()
