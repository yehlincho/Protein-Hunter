"""
Figure: af3's conservatism is antibody-specific, not general.

Compares boltz vs af3 mean best iPTM for (a) de novo protein binders and
(b) antibody VHH CDR redesign, across the shared targets (pdl1, il7ra, insr).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).parent.parent
FIGDIR = ROOT / "scripts" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

denovo = pd.read_csv(ROOT / "scripts" / "denovo_boltz_af3_results.csv")
mt_b   = pd.read_csv(ROOT / "scripts" / "multitarget_boltz_results.csv")
mt_a   = pd.read_csv(ROOT / "scripts" / "multitarget_af3_results.csv")

TARGETS = ["pdl1", "il7ra", "insr"]
TLAB = {"pdl1": "PD-L1", "il7ra": "IL-7Rα", "insr": "InsR"}


def denovo_val(pipe, t):
    r = denovo[(denovo.pipeline == pipe) & (denovo.target == t)]
    return r["mean_best_iptm"].values[0] if len(r) else np.nan


def ab_val(mt, t):  # VHH soluble_mpnn (the closest de-novo-comparable antibody condition)
    r = mt[(mt.target == t) & (mt["format"] == "vhh") & (mt.model == "soluble_mpnn")]
    return r["mean_best_iptm"].values[0] if len(r) else np.nan


fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
x = np.arange(len(TARGETS))
width = 0.38
C = {"boltz": "#55A868", "af3": "#8172B3"}

panels = [
    ("De novo protein binder", lambda p, t: denovo_val(p, t)),
    ("Antibody CDR redesign (VHH)", lambda p, t: ab_val(mt_b if p == "boltz" else mt_a, t)),
]

for ax, (title, getter) in zip(axes, panels):
    for i, pipe in enumerate(["boltz", "af3"]):
        vals = [getter(pipe, t) for t in TARGETS]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=pipe,
                      color=C[pipe], edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=9)
    ax.axhline(0.7, ls="--", color="gray", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([TLAB[t] for t in TARGETS])
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=0.3)
    ax.legend(title="predictor")
axes[0].set_ylabel("Mean best iPTM per design")

fig.suptitle("af3's conservatism is antibody-specific\n"
             "De novo binders: boltz ≈ af3.   Antibody CDR redesign: af3 ≪ boltz.",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.92])
out = FIGDIR / "fig5_denovo_vs_antibody.png"
fig.savefig(out, dpi=150)
print(f"Saved {out}")
