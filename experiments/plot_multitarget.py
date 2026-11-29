"""
Multi-target abmpnn-vs-soluble plot: 4 targets × 2 formats × 2 models × 2 pipelines.

Reads scripts/multitarget_boltz_results.csv and multitarget_af3_results.csv
(produced by run_multitarget_*.py --skip_run). Draws a 2×2 grid of panels
(pipeline rows × format cols); each panel has the 4 targets on x, with
soluble_mpnn vs abmpnn bars. Plots mean best iPTM (bar) with success% annotated.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).parent.parent

boltz = pd.read_csv(ROOT / "scripts" / "multitarget_boltz_results.csv")
af3   = pd.read_csv(ROOT / "scripts" / "multitarget_af3_results.csv")
df = pd.concat([boltz, af3], ignore_index=True)

TARGETS = ["pdl1", "il7ra", "insr", "h1ha"]
TLABELS = {"pdl1": "PD-L1", "il7ra": "IL-7Rα", "insr": "InsR", "h1ha": "H1 HA"}
PIPES   = ["boltz", "af3"]
FORMATS = ["vhh", "scfv"]
MODELS  = ["soluble_mpnn", "abmpnn"]
COLORS  = {"soluble_mpnn": "#4C72B0", "abmpnn": "#C44E52"}

fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharey=True)
x = np.arange(len(TARGETS))
width = 0.38

for r, pipe in enumerate(PIPES):
    for c, fmt in enumerate(FORMATS):
        ax = axes[r][c]
        for i, model in enumerate(MODELS):
            means, succs = [], []
            for t in TARGETS:
                row = df[(df.pipeline == pipe) & (df.target == t) & (df["format"] == fmt) & (df.model == model)]
                means.append(row["mean_best_iptm"].values[0] if len(row) else np.nan)
                succs.append(row["success_%"].values[0] if len(row) else np.nan)
            bars = ax.bar(x + (i - 0.5) * width, means, width, label=model,
                          color=COLORS[model], edgecolor="black", linewidth=0.6)
            for b, mv, sv in zip(bars, means, succs):
                if not np.isnan(mv):
                    ax.text(b.get_x() + b.get_width()/2, mv + 0.01,
                            f"{mv:.2f}\n{sv:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(0.7, ls="--", color="gray", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([TLABELS[t] for t in TARGETS])
        ax.set_title(f"{pipe}  —  {fmt.upper()}", fontsize=12, fontweight="bold")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)
        if c == 0:
            ax.set_ylabel("Mean best iPTM per design")
        if r == 0 and c == 0:
            ax.legend(title="MPNN model", fontsize=9)

fig.suptitle("Antibody CDR redesign across 4 targets — abmpnn vs soluble_mpnn\n"
             "(bars = mean best iPTM; annotation = success% at iPTM>0.7; dashed = 0.7 threshold)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = ROOT / "scripts" / "multitarget_comparison.png"
fig.savefig(out, dpi=150)
print(f"Saved plot to {out}")

# ── Summary: who wins per (pipeline, format, target) by mean best iPTM ───────────
print("\nabmpnn − soluble  (Δ mean best iPTM, + means abmpnn better):")
for pipe in PIPES:
    for fmt in FORMATS:
        deltas = []
        for t in TARGETS:
            s = df[(df.pipeline==pipe)&(df.target==t)&(df["format"]==fmt)&(df.model=="soluble_mpnn")]["mean_best_iptm"]
            a = df[(df.pipeline==pipe)&(df.target==t)&(df["format"]==fmt)&(df.model=="abmpnn")]["mean_best_iptm"]
            if len(s) and len(a):
                deltas.append(f"{TLABELS[t]}:{a.values[0]-s.values[0]:+.3f}")
        print(f"  {pipe:5} {fmt:4}  " + "  ".join(deltas))
