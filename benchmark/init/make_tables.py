"""Render the arm x target tables for results.md straight from summary.csv.

Every number in results.md comes out of here, so nothing in the write-up can be
a number that was not measured.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
S = pd.read_csv(HERE / "summary.csv")

ARM_ORDER = ["percentX100", "percentX70", "gumbel"]
ARM_LABEL = {"percentX100": "A  random pX=100",
             "percentX70": "B  random pX=70",
             "gumbel": "C  gumbel 0.5-2.0"}
TGT_ORDER = ["pdl1", "tnf", "fad", "iai"]
TGT_LABEL = {"pdl1": "PD-L1 (protein)", "tnf": "TNF trimer (protein)",
             "fad": "FAD (ligand)", "iai": "IAI (ligand)"}

S["arm"] = pd.Categorical(S["arm"], ARM_ORDER, ordered=True)
S["target"] = pd.Categorical(S["target"], TGT_ORDER, ordered=True)
S = S.sort_values(["target", "arm"])

lines = []

lines.append("### Main table — arm x target (cycle-0 binder folds, chain A only)\n")
lines.append("| target | arm | n | mean TM | median TM | TM 95% CI (boot over structures) | helix % | Rg (A) | pLDDT |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for _, r in S.iterrows():
    if pd.isna(r.get("tm_mean")):
        lines.append(f"| {TGT_LABEL[r.target]} | {ARM_LABEL[r.arm]} | {int(r.n)} | — | — | — | — | — | — |")
        continue
    lines.append(
        f"| {TGT_LABEL[r.target]} | {ARM_LABEL[r.arm]} | {int(r.n)} | "
        f"{r.tm_mean:.3f} | {r.tm_median:.3f} | {r.tm_ci_lo:.3f}–{r.tm_ci_hi:.3f} | "
        f"{r.helix:.1f} | {r.rg:.1f} | {r.plddt:.1f} |")

lines.append("\n### Spread and tails of the within-arm TM distribution\n")
lines.append("| target | arm | pairs | TM sd | TM p10 | TM p90 | % pairs TM<0.30 | % pairs TM>0.50 |")
lines.append("|---|---|---|---|---|---|---|---|")
for _, r in S.iterrows():
    if pd.isna(r.get("tm_mean")):
        continue
    lines.append(
        f"| {TGT_LABEL[r.target]} | {ARM_LABEL[r.arm]} | {int(r.pairs)} | {r.tm_sd:.3f} | "
        f"{r.tm_p10:.3f} | {r.tm_p90:.3f} | {r.frac_lt_030:.0f}% | {r.frac_gt_050:.0f}% |")

lines.append("\n### Fold character and cycle-0 confidence\n")
lines.append("| target | arm | helix % (sd) | Rg (sd) | hydrophobic % | broken % | pLDDT (B-factor) | cycle_0_iptm | cycle_0_plddt |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for _, r in S.iterrows():
    if pd.isna(r.get("tm_mean")):
        continue
    ip = "n/a" if pd.isna(r.get("csv_iptm")) else f"{r.csv_iptm:.3f}"
    pl = "n/a" if pd.isna(r.get("csv_plddt")) else f"{r.csv_plddt:.3f}"
    lines.append(
        f"| {TGT_LABEL[r.target]} | {ARM_LABEL[r.arm]} | {r.helix:.1f} ({r.helix_sd:.1f}) | "
        f"{r.rg:.1f} ({r.rg_sd:.1f}) | {r.hyd:.1f} | {r.broken:.1f} | {r.plddt:.1f} | {ip} | {pl} |")

lines.append("\n### Arm means pooled by modality (unweighted mean over that modality's targets)\n")
lines.append("| modality | arm | mean TM | helix % | Rg (A) | pLDDT |")
lines.append("|---|---|---|---|---|---|")
for mod in ["protein", "ligand"]:
    sub = S[(S.modality == mod) & S.tm_mean.notna()]
    for arm in ARM_ORDER:
        s2 = sub[sub.arm == arm]
        if not len(s2):
            continue
        lines.append(f"| {mod} | {ARM_LABEL[arm]} | {s2.tm_mean.mean():.3f} | "
                     f"{s2.helix.mean():.1f} | {s2.rg.mean():.1f} | {s2.plddt.mean():.1f} |")

out = "\n".join(lines) + "\n"
(HERE / "tables.md").write_text(out)
print(out)
