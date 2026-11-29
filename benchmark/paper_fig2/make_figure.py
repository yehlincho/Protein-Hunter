#!/usr/bin/env python
"""
Build Figure 2 (panels A, C, F) from the benchmark output.

  python benchmark/paper_fig2/make_figure.py
  python benchmark/paper_fig2/make_figure.py --panels 2F --out fig2f.png

Each panel is drawn only from cells that actually produced validated designs.
Missing cells are left visibly blank and listed in the caption rather than
interpolated or dropped, so the figure never implies coverage it does not have.
"""

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from benchmark.paper_fig2.spec import (  # noqa: E402
    FIG2A_LENGTHS, FIG2F_LIGANDS, FIG2F_SUCCESS, NO_MSA_2C,
)

OUT_ROOT = os.environ.get("FIG2_OUT", "/ssd/yehlin/fig2_benchmark")
VAL_CSV = os.path.join(OUT_ROOT, "_af3_validation", "fig2_af3_all.csv")

GEN_COLOR = {
    "boltz": "#2d6cb5", "of3": "#0f7a70", "protenix": "#8b5fd6",
    "af3": "#c07a1a", "chai": "#a3403c", "esmfold2": "#5a6472",
}
ARM_HATCH = {"px100": "", "px70": "///"}


def load():
    if not os.path.exists(VAL_CSV):
        sys.exit(f"No validated results yet at {VAL_CSV}\n"
                 f"Run validate_af3.py first.")
    return pd.read_csv(VAL_CSV)


# ── 2F: success rate per ligand ───────────────────────────────────────────────

def panel_2f(ax, df):
    d = df[df["panel"] == "2F"]
    if d.empty:
        ax.text(.5, .5, "no 2F data", ha="center", transform=ax.transAxes)
        return []

    ligands = [l for l in FIG2F_LIGANDS if l in set(d["target"])]
    gens = [g for g in GEN_COLOR if g in set(d["generator"])]
    arms = sorted(set(d["arm"]), reverse=True)

    width = 0.8 / max(1, len(gens) * len(arms))
    missing = []
    for gi, gen in enumerate(gens):
        for ai, arm in enumerate(arms):
            xs, ys = [], []
            for li, lig in enumerate(ligands):
                cell = d[(d.generator == gen) & (d.arm == arm) & (d.target == lig)]
                if cell.empty:
                    missing.append(f"2F/{gen}/{arm}/{lig}")
                    continue
                xs.append(li + (gi * len(arms) + ai) * width - 0.4 + width / 2)
                ys.append(100 * cell["success"].mean())
            if xs:
                ax.bar(xs, ys, width * 0.92, color=GEN_COLOR[gen],
                       hatch=ARM_HATCH.get(arm, ""), edgecolor="white", linewidth=.6,
                       label=f"{gen} {arm}")

    ax.set_xticks(range(len(ligands)))
    ax.set_xticklabels(ligands)
    ax.set_ylabel("AF3 success rate (%)")
    ax.set_title("2F  small-molecule binders\n"
                 f"bbRMSD≤1.5Å, ligRMSD≤5Å, iPAE≤1.5, ipTM≥0.8",
                 fontsize=9, loc="left")
    ax.legend(fontsize=6, ncol=2, frameon=False)
    return missing


# ── 2C: ipTM per protein target ───────────────────────────────────────────────

def panel_2c(ax, df):
    d = df[df["panel"] == "2C"]
    if d.empty:
        ax.text(.5, .5, "no 2C data", ha="center", transform=ax.transAxes)
        return []

    targets = sorted(set(d["target"]))
    gens = [g for g in GEN_COLOR if g in set(d["generator"])]
    arms = sorted(set(d["arm"]), reverse=True)
    missing = []
    # split by percent_X arm as 2F and 2A do; averaging the arms together would
    # hide the comparison this sweep exists to make
    width = 0.8 / max(1, len(gens) * len(arms))
    for gi, gen in enumerate(gens):
        for ai, arm in enumerate(arms):
            xs, ys, es = [], [], []
            for ti, tgt in enumerate(targets):
                cell = d[(d.generator == gen) & (d.arm == arm) & (d.target == tgt)]
                if cell.empty:
                    missing.append(f"2C/{gen}/{arm}/{tgt}")
                    continue
                xs.append(ti + (gi * len(arms) + ai) * width - 0.4 + width / 2)
                ys.append(cell["iptm"].mean())
                es.append(cell["iptm"].std() if len(cell) > 1 else 0.0)
            if xs:
                lbl = f"{gen}{' (no MSA)' if gen in NO_MSA_2C else ''} {arm}"
                ax.bar(xs, ys, width * 0.9, yerr=es, capsize=1.5,
                       color=GEN_COLOR[gen], hatch=ARM_HATCH.get(arm, ""),
                       edgecolor="white", linewidth=.6, label=lbl,
                       error_kw={"lw": .6})

    ax.axhline(0.8, ls="--", lw=.8, color="#888")
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels(targets, rotation=45, ha="right")
    ax.set_ylabel("AF3 ipTM")
    ax.set_title("2C  protein binders (BindCraft panel)", fontsize=9, loc="left")
    # generator x arm is up to 12 entries; headroom keeps it clear of the bars
    ax.set_ylim(0, 1.38)
    ax.legend(fontsize=5.5, ncol=4, frameon=False, loc="upper center",
              columnspacing=1.0, handlelength=1.2)
    return missing


# ── 2A: confidence vs length ──────────────────────────────────────────────────

def panel_2a(ax, df):
    d = df[df["panel"] == "2A"]
    if d.empty:
        ax.text(.5, .5, "no 2A data", ha="center", transform=ax.transAxes)
        return []

    for arm in sorted(set(d["arm"]), reverse=True):
        xs, ys, es = [], [], []
        for L in FIG2A_LENGTHS:
            cell = d[(d.arm == arm) & (d.target == f"len{L}")]
            if cell.empty:
                continue
            col = "plddt" if "plddt" in cell else "iptm"
            xs.append(L); ys.append(cell[col].mean())
            es.append(cell[col].std() if len(cell) > 1 else 0.0)
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=4, lw=1.4, capsize=2,
                        label=arm, color="#2d6cb5" if arm == "px100" else "#0f7a70")

    ax.axhline(0.7, ls="--", lw=.8, color="#888")
    ax.set_xlabel("design length (residues)")
    ax.set_ylabel("AF3 pLDDT")
    ax.set_title("2A  unconditional generation (Boltz-2)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="2A,2C,2F")
    ap.add_argument("--out", default=os.path.join(OUT_ROOT, "figure2.png"))
    a = ap.parse_args()

    df = load()
    panels = [p.strip() for p in a.panels.split(",") if p.strip()]
    fn = {"2A": panel_2a, "2C": panel_2c, "2F": panel_2f}

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8))
    axes = np.atleast_1d(axes)
    missing = []
    for ax, p in zip(axes, panels):
        missing += fn[p](ax, df) or []
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(a.out, dpi=200, bbox_inches="tight")
    print(f"  wrote {a.out}  ({len(df)} validated designs)")

    # summary table alongside the figure
    for p in panels:
        d = df[df.panel == p]
        if d.empty:
            print(f"  {p}: no data")
            continue
        if p == "2F":
            g = d.groupby(["generator", "arm"])["success"].agg(["sum", "count"])
            g["rate_%"] = (100 * g["sum"] / g["count"]).round(1)
            print(f"\n  2F success by arm:\n{g.to_string()}")
        else:
            g = d.groupby(["generator", "arm"])["iptm"].agg(["mean", "count"]).round(3)
            print(f"\n  {p} ipTM by arm:\n{g.to_string()}")

    if missing:
        print(f"\n  {len(missing)} cells with no validated designs (left blank):")
        for m in missing[:20]:
            print(f"    {m}")
        if len(missing) > 20:
            print(f"    ... and {len(missing) - 20} more")


if __name__ == "__main__":
    main()
