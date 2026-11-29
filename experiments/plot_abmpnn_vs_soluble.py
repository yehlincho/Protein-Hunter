"""
Plot abmpnn vs soluble_mpnn CDR-redesign comparison across pipelines and formats.

Conditions (2 pipelines × 2 antibody formats × 2 MPNN models = 8 bars):
  pipeline: boltz_ph, af3_ph
  format:   VHH (single domain), scFv (VH-linker-VL)
  model:    soluble_mpnn, abmpnn

Metric = design-level best iPTM: for each independent design run, take the best
iPTM across its cycles/samples. Reports success rate (% designs > 0.7) and the
mean best-iPTM per design. Handles boltz wide format (cycle_N_iptm) and af3 long
format (one iptm per row, grouped by `iteration`).

Usage:
  conda run -n proteinhunter python experiments/plot_abmpnn_vs_soluble.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).parent.parent
THRESH = 0.7

# (pipeline, format, model) -> summary_all_runs.csv path
SOURCES = {
    ("boltz", "VHH\n(PD-L1)",  "soluble_mpnn"): "results_comparison/abmpnn_vs_solublempnn/vhh_soluble_mpnn/summary_all_runs.csv",
    ("boltz", "VHH\n(PD-L1)",  "abmpnn"):       "results_comparison/abmpnn_vs_solublempnn/vhh_abmpnn/summary_all_runs.csv",
    ("boltz", "scFv\n(HER2)",  "soluble_mpnn"): "results_comparison/abmpnn_vs_solublempnn_scfv/scfv_soluble_mpnn/summary_all_runs.csv",
    ("boltz", "scFv\n(HER2)",  "abmpnn"):       "results_comparison/abmpnn_vs_solublempnn_scfv/scfv_abmpnn/summary_all_runs.csv",
    ("boltz", "scFv\n(PD-L1)", "soluble_mpnn"): "results_comparison/abmpnn_vs_solublempnn_scfv_pdl1/scfv_soluble_mpnn/summary_all_runs.csv",
    ("boltz", "scFv\n(PD-L1)", "abmpnn"):       "results_comparison/abmpnn_vs_solublempnn_scfv_pdl1/scfv_abmpnn/summary_all_runs.csv",
    ("af3",   "VHH\n(PD-L1)",  "soluble_mpnn"): "results_comparison/af3_abmpnn_vs_solublempnn/vhh_soluble_mpnn/summary_all_runs.csv",
    ("af3",   "VHH\n(PD-L1)",  "abmpnn"):       "results_comparison/af3_abmpnn_vs_solublempnn/vhh_abmpnn/summary_all_runs.csv",
    ("af3",   "scFv\n(HER2)",  "soluble_mpnn"): "results_comparison/af3_abmpnn_vs_solublempnn/scfv_soluble_mpnn/summary_all_runs.csv",
    ("af3",   "scFv\n(HER2)",  "abmpnn"):       "results_comparison/af3_abmpnn_vs_solublempnn/scfv_abmpnn/summary_all_runs.csv",
    ("af3",   "scFv\n(PD-L1)", "soluble_mpnn"): "results_comparison/af3_abmpnn_vs_solublempnn_scfv_pdl1/scfv_soluble_mpnn/summary_all_runs.csv",
    ("af3",   "scFv\n(PD-L1)", "abmpnn"):       "results_comparison/af3_abmpnn_vs_solublempnn_scfv_pdl1/scfv_abmpnn/summary_all_runs.csv",
}


def best_iptm_per_design(csv_path):
    """Return array of best iPTM per independent design run."""
    p = ROOT / csv_path
    if not p.exists():
        return np.array([])
    df = pd.read_csv(p)

    # boltz wide format: cycle_N_iptm columns → max across cycles per row (= per run)
    cyc_cols = [c for c in df.columns if c.startswith("cycle_") and c.endswith("_iptm")]
    if cyc_cols:
        return df[cyc_cols].max(axis=1).dropna().values

    # af3 long format: one row per (design, cycle, sample) → group by design index
    if "iptm" in df.columns:
        grp = "iteration" if "iteration" in df.columns else ("batch_id" if "batch_id" in df.columns else None)
        if grp is not None:
            return df.groupby(grp)["iptm"].max().values
        return df["iptm"].values
    return np.array([])


def main():
    # Collect stats
    rows = []
    for (pipeline, fmt, model), csv in SOURCES.items():
        vals = best_iptm_per_design(csv)
        n = len(vals)
        success = float((vals > THRESH).mean() * 100) if n else np.nan
        rows.append({
            "pipeline": pipeline, "format": fmt, "model": model,
            "n_designs": n,
            "success_%": success,
            "mean_best_iptm": float(np.nanmean(vals)) if n else np.nan,
            "std_best_iptm": float(np.nanstd(vals)) if n else np.nan,
            "max_iptm": float(np.nanmax(vals)) if n else np.nan,
        })
    stats = pd.DataFrame(rows)
    print(stats.to_string(index=False))
    stats.to_csv(ROOT / "scripts" / "abmpnn_vs_soluble_plotdata.csv", index=False)

    # ── Plot: 2 panels (success rate, mean best iPTM) ───────────────────────────
    groups = [("boltz", "VHH\n(PD-L1)"), ("boltz", "scFv\n(HER2)"), ("boltz", "scFv\n(PD-L1)"),
              ("af3", "VHH\n(PD-L1)"),   ("af3", "scFv\n(HER2)"),   ("af3", "scFv\n(PD-L1)")]
    group_labels = ["boltz\nVHH/PD-L1", "boltz\nscFv/HER2", "boltz\nscFv/PD-L1",
                    "af3\nVHH/PD-L1", "af3\nscFv/HER2", "af3\nscFv/PD-L1"]
    models = ["soluble_mpnn", "abmpnn"]
    colors = {"soluble_mpnn": "#4C72B0", "abmpnn": "#C44E52"}

    x = np.arange(len(groups))
    width = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))

    def get(pipeline, fmt, model, col):
        r = stats[(stats.pipeline == pipeline) & (stats["format"] == fmt) & (stats.model == model)]
        return r[col].values[0] if len(r) else np.nan

    # Panel 1 — success rate
    ax = axes[0]
    for i, model in enumerate(models):
        vals = [get(p, f, model, "success_%") for p, f in groups]
        ns   = [get(p, f, model, "n_designs") for p, f in groups]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=model, color=colors[model], edgecolor="black", linewidth=0.6)
        for b, v, nn in zip(bars, vals, ns):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%\n(n={int(nn)})",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(group_labels)
    ax.set_ylabel(f"Design success rate (% designs best iPTM > {THRESH})")
    ax.set_title("Success rate: abmpnn vs soluble_mpnn")
    ax.set_ylim(0, max(60, np.nanmax(stats["success_%"]) * 1.25))
    ax.legend(title="MPNN model"); ax.grid(axis="y", alpha=0.3)

    # Panel 2 — mean best iPTM per design (± std)
    ax = axes[1]
    for i, model in enumerate(models):
        vals = [get(p, f, model, "mean_best_iptm") for p, f in groups]
        errs = [get(p, f, model, "std_best_iptm") for p, f in groups]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, yerr=errs, capsize=3,
                      label=model, color=colors[model], edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=8)
    ax.axhline(THRESH, ls="--", color="gray", lw=1, label=f"threshold {THRESH}")
    ax.set_xticks(x); ax.set_xticklabels(group_labels)
    ax.set_ylabel("Mean best iPTM per design (± std)")
    ax.set_title("Mean best iPTM: abmpnn vs soluble_mpnn")
    ax.set_ylim(0, 1.0)
    ax.legend(title="MPNN model"); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Antibody CDR redesign: abmpnn vs soluble_mpnn  (VHH & scFv, boltz_ph & af3_ph)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = ROOT / "scripts" / "abmpnn_vs_soluble_comparison.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved plot to {out}")


if __name__ == "__main__":
    main()
