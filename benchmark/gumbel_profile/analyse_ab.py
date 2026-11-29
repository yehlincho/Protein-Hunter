"""Analyse the paired A/B of the Gumbel `profile` write.

Arm A = current behaviour (res_type only), arm B = PH_GUMBEL_PROFILE=1.
Both arms ran with the same global seed, so run k of A and run k of B share the
init sequence, the Gumbel scale and the Gumbel seed.

Reports, per arm:
  * within-arm pairwise TM-score over the binder (chain A) -- LOW = MORE diverse
  * shape descriptors: helix %, radius of gyration, hydrophobic %, pLDDT, broken %
  * cycle-0 ipTM from summary_all_runs.csv
and, across arms:
  * the PAIRED per-run TM-score A_k vs B_k -- how far the fix moved each seed
  * matched-pair deltas for every descriptor

Pairwise TM-scores inside an arm are NOT independent (n structures give
n(n-1)/2 correlated pairs), so spread is reported but no p-value is computed
from them. The paired per-run deltas ARE independent across runs, so those get
a mean +- sd and a sign count, still without a parametric test on n = 12.

Descriptor/TM machinery is reused from benchmark/init/init_diversity.py.
"""
import csv
import itertools
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "init"))

from init_diversity import descriptors, extract_binder, tmscore  # noqa: E402

ROOT = Path("/ssd/yehlin/gumbel_profile_ab")
ARMS = {"A_restype_only": ROOT / "A_restype_only",
        "B_plus_profile": ROOT / "B_restype_plus_profile"}
WORK = HERE / "binders"
WORK.mkdir(exist_ok=True)

RUN_RE = re.compile(r"run_(\d+)")


def collect(arm, d):
    """{run_id: (chainA-only pdb path, descriptor dict)} for the cycle-0 seeds."""
    out = {}
    for p in sorted(d.glob("**/*predicted_cycle_0.pdb")):
        m = RUN_RE.search(str(p.parent))
        if not m:
            continue
        rid = int(m.group(1))
        chain_a = WORK / f"{arm}_run{rid:03d}.pdb"
        if extract_binder(p, chain_a) == 0:
            continue
        out[rid] = (chain_a, descriptors(p))
    return out


def iptm(d):
    """cycle-0 ipTM per run from summary_all_runs.csv."""
    vals = {}
    for csv_path in d.glob("**/summary_all_runs.csv"):
        with open(csv_path) as fh:
            for row in csv.DictReader(fh):
                try:
                    vals[int(float(row["run_id"]))] = float(row["cycle_0_iptm"])
                except (KeyError, ValueError, TypeError):
                    pass
    return vals


def fmt(xs, p=3):
    if not xs:
        return "   n/a"
    return f"{st.mean(xs):.{p}f}+-{(st.pstdev(xs) if len(xs) > 1 else 0):.{p}f}"


data = {arm: collect(arm, d) for arm, d in ARMS.items()}
iptms = {arm: iptm(d) for arm, d in ARMS.items()}

print("=" * 86)
print("CYCLE-0 SEED STRUCTURES  (PD-L1, binder length 85, gumbel scale U[0.5,2.0])")
print("=" * 86)
for arm in ARMS:
    print(f"  {arm:16s} n = {len(data[arm]):2d} runs   "
          f"run ids {sorted(data[arm])}")

# ── per-arm descriptors ──────────────────────────────────────────────────────
KEYS = [("plddt", "pLDDT", 2), ("rg", "Rg (A)", 2), ("helix", "helix %", 1),
        ("hyd", "hydrophobic %", 1), ("broken", "broken bond %", 1),
        ("n", "n residues", 1)]
print(f"\n{'descriptor':16s}" + "".join(f"{a:>22s}" for a in ARMS))
for key, label, p in KEYS:
    row = f"{label:16s}"
    for arm in ARMS:
        row += f"{fmt([v[1][key] for v in data[arm].values()], p):>22s}"
    print(row)
row = f"{'cycle-0 ipTM':16s}"
for arm in ARMS:
    row += f"{fmt(list(iptms[arm].values()), 3):>22s}"
print(row)

# ── within-arm diversity ─────────────────────────────────────────────────────
print(f"\n{'arm':16s}{'pairs':>7s}{'meanTM':>9s}{'medTM':>8s}{'sdTM':>8s}"
      f"{'minTM':>8s}{'maxTM':>8s}{'<0.3':>7s}{'>0.5':>7s}")
within = {}
for arm in ARMS:
    fs = [v[0] for v in sorted(data[arm].items())]
    tms = [t for a, b in itertools.combinations(fs, 2)
           if (t := tmscore(a, b)) is not None]
    within[arm] = tms
    if not tms:
        print(f"{arm:16s}   no pairs")
        continue
    lo = 100 * sum(t < 0.3 for t in tms) / len(tms)
    hi = 100 * sum(t > 0.5 for t in tms) / len(tms)
    print(f"{arm:16s}{len(tms):>7d}{st.mean(tms):>9.3f}{st.median(tms):>8.3f}"
          f"{st.pstdev(tms):>8.3f}{min(tms):>8.3f}{max(tms):>8.3f}"
          f"{lo:>6.0f}%{hi:>6.0f}%")
print("LOW mean TM = MORE diverse seed folds. Pairs within an arm are correlated: "
      "no p-value is computed from them.")

# ── paired across arms ───────────────────────────────────────────────────────
shared = sorted(set(data["A_restype_only"]) & set(data["B_plus_profile"]))
print(f"\nPAIRED across arms ({len(shared)} matched runs): same init sequence, "
      f"same gumbel scale, same gumbel seed")
if shared:
    cross = []
    print(f"  {'run':>4s}{'TM(A_k,B_k)':>13s}" +
          "".join(f"{lbl+' A':>14s}{lbl+' B':>14s}" for lbl, in [("pLDDT",), ("helix%",)]))
    for rid in shared:
        t = tmscore(data["A_restype_only"][rid][0], data["B_plus_profile"][rid][0])
        cross.append(t)
        da, db = data["A_restype_only"][rid][1], data["B_plus_profile"][rid][1]
        print(f"  {rid:>4d}{t:>13.3f}{da['plddt']:>14.2f}{db['plddt']:>14.2f}"
              f"{da['helix']:>14.1f}{db['helix']:>14.1f}")
    print(f"\n  TM(A_k, B_k): mean {st.mean(cross):.3f}  median {st.median(cross):.3f}  "
          f"sd {st.pstdev(cross):.3f}  min {min(cross):.3f}  max {max(cross):.3f}")
    print("  (1.00 would mean the profile write changed nothing structurally)")

    print(f"\n  {'descriptor':16s}{'mean delta B-A':>16s}{'sd':>8s}{'B>A':>6s}{'B<A':>6s}")
    for key, label, p in KEYS:
        d = [data["B_plus_profile"][r][1][key] - data["A_restype_only"][r][1][key]
             for r in shared]
        print(f"  {label:16s}{st.mean(d):>16.3f}{(st.pstdev(d) if len(d) > 1 else 0):>8.3f}"
              f"{sum(x > 0 for x in d):>6d}{sum(x < 0 for x in d):>6d}")
    both = [r for r in shared if r in iptms["A_restype_only"] and r in iptms["B_plus_profile"]]
    if both:
        d = [iptms["B_plus_profile"][r] - iptms["A_restype_only"][r] for r in both]
        print(f"  {'cycle-0 ipTM':16s}{st.mean(d):>16.3f}"
              f"{(st.pstdev(d) if len(d) > 1 else 0):>8.3f}"
              f"{sum(x > 0 for x in d):>6d}{sum(x < 0 for x in d):>6d}")

    # Is the between-arm structural difference bigger than the within-arm spread?
    for arm in ARMS:
        if within[arm]:
            print(f"\n  reference: within-{arm} mean TM = {st.mean(within[arm]):.3f}")
    print(f"  paired between-arm mean TM     = {st.mean(cross):.3f}")
