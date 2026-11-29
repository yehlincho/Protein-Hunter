"""
Generate a set of publication-style figures for the multi-target
abmpnn-vs-soluble CDR-redesign sweep.

Outputs (in scripts/figures/):
  fig1_success_heatmap.png   — success% heatmap (condition × target)
  fig2_iptm_heatmap.png      — mean best iPTM heatmap (condition × target)
  fig3_abmpnn_delta.png      — abmpnn − soluble Δ mean best iPTM (diverging)
  fig4_boltz_vs_af3.png      — boltz vs af3 mean best iPTM scatter (predictor agreement)
  fig5_grouped_bars.png      — 2×2 grouped bars (already the main plot, regenerated here)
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

boltz = pd.read_csv(ROOT / "scripts" / "multitarget_boltz_results.csv")
af3   = pd.read_csv(ROOT / "scripts" / "multitarget_af3_results.csv")
df = pd.concat([boltz, af3], ignore_index=True)

TARGETS = ["pdl1", "il7ra", "insr", "h1ha"]
TLAB = {"pdl1": "PD-L1", "il7ra": "IL-7Rα", "insr": "InsR", "h1ha": "H1 HA"}
PIPES = ["boltz", "af3"]
FORMATS = ["vhh", "scfv"]
MODELS = ["soluble_mpnn", "abmpnn"]
MLAB = {"soluble_mpnn": "soluble", "abmpnn": "abmpnn"}

# condition rows: (pipeline, format, model)
CONDS = [(p, f, m) for p in PIPES for f in FORMATS for m in MODELS]
COND_LABELS = [f"{p} · {f.upper()} · {MLAB[m]}" for (p, f, m) in CONDS]


def grid(metric):
    M = np.full((len(CONDS), len(TARGETS)), np.nan)
    for i, (p, f, m) in enumerate(CONDS):
        for j, t in enumerate(TARGETS):
            row = df[(df.pipeline == p) & (df["format"] == f) & (df.model == m) & (df.target == t)]
            if len(row):
                M[i, j] = row[metric].values[0]
    return M


def heatmap(M, title, fname, fmt="{:.0f}", cmap="viridis", vmin=None, vmax=None, cbar_label=""):
    fig, ax = plt.subplots(figsize=(7.5, 8))
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels([TLAB[t] for t in TARGETS])
    ax.set_yticks(range(len(CONDS))); ax.set_yticklabels(COND_LABELS)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                # choose text color for contrast
                val = M[i, j]
                norm = (val - np.nanmin(M)) / (np.nanmax(M) - np.nanmin(M) + 1e-9)
                color = "white" if norm < 0.5 else "black"
                ax.text(j, i, fmt.format(val), ha="center", va="center", color=color, fontsize=9)
    # separators between pipelines
    ax.axhline(3.5, color="white", lw=3)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGDIR / fname, dpi=150)
    plt.close(fig)
    print(f"  {fname}")


# ── Fig 1: success rate heatmap ─────────────────────────────────────────────────
heatmap(grid("success_%"), "Design success rate (% designs best iPTM > 0.7)",
        "fig1_success_heatmap.png", fmt="{:.0f}", cmap="YlGnBu", vmin=0, vmax=100,
        cbar_label="success %")

# ── Fig 2: mean best iPTM heatmap ───────────────────────────────────────────────
heatmap(grid("mean_best_iptm"), "Mean best iPTM per design",
        "fig2_iptm_heatmap.png", fmt="{:.2f}", cmap="viridis", vmin=0.1, vmax=0.95,
        cbar_label="mean best iPTM")

# ── Fig 3: abmpnn − soluble delta heatmap (rows = pipeline·format) ───────────────
delta_rows = [(p, f) for p in PIPES for f in FORMATS]
D = np.full((len(delta_rows), len(TARGETS)), np.nan)
for i, (p, f) in enumerate(delta_rows):
    for j, t in enumerate(TARGETS):
        s = df[(df.pipeline==p)&(df["format"]==f)&(df.model=="soluble_mpnn")&(df.target==t)]["mean_best_iptm"]
        a = df[(df.pipeline==p)&(df["format"]==f)&(df.model=="abmpnn")&(df.target==t)]["mean_best_iptm"]
        if len(s) and len(a):
            D[i, j] = a.values[0] - s.values[0]
fig, ax = plt.subplots(figsize=(7.5, 5))
lim = np.nanmax(np.abs(D))
im = ax.imshow(D, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels([TLAB[t] for t in TARGETS])
ax.set_yticks(range(len(delta_rows))); ax.set_yticklabels([f"{p} · {f.upper()}" for (p,f) in delta_rows])
for i in range(D.shape[0]):
    for j in range(D.shape[1]):
        if not np.isnan(D[i, j]):
            ax.text(j, i, f"{D[i,j]:+.3f}", ha="center", va="center",
                    color="black", fontsize=9)
ax.axhline(1.5, color="gray", lw=2)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Δ mean best iPTM  (abmpnn − soluble)")
ax.set_title("abmpnn vs soluble_mpnn\n(red = abmpnn better, blue = soluble better)",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(FIGDIR / "fig3_abmpnn_delta.png", dpi=150)
plt.close(fig)
print("  fig3_abmpnn_delta.png")

# ── Fig 4: boltz vs af3 scatter (per target·format·model) ───────────────────────
fig, ax = plt.subplots(figsize=(7, 7))
markers = {"vhh": "o", "scfv": "s"}
colors  = {"soluble_mpnn": "#4C72B0", "abmpnn": "#C44E52"}
for f in FORMATS:
    for m in MODELS:
        xs, ys, labs = [], [], []
        for t in TARGETS:
            b = df[(df.pipeline=="boltz")&(df["format"]==f)&(df.model==m)&(df.target==t)]["mean_best_iptm"]
            a = df[(df.pipeline=="af3")&(df["format"]==f)&(df.model==m)&(df.target==t)]["mean_best_iptm"]
            if len(b) and len(a):
                xs.append(b.values[0]); ys.append(a.values[0]); labs.append(TLAB[t])
        ax.scatter(xs, ys, marker=markers[f], c=colors[m], s=90, edgecolor="black",
                   linewidth=0.6, label=f"{f.upper()} · {MLAB[m]}", alpha=0.85)
        for xx, yy, ll in zip(xs, ys, labs):
            ax.annotate(ll, (xx, yy), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
ax.set_xlabel("boltz mean best iPTM"); ax.set_ylabel("af3 mean best iPTM")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title("Predictor agreement: boltz vs af3\n(each point = one target·format·model)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIGDIR / "fig4_boltz_vs_af3.png", dpi=150)
plt.close(fig)
print("  fig4_boltz_vs_af3.png")

print(f"\nAll figures saved in {FIGDIR}")
