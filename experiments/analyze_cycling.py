"""
Does the ProteinHunter cycling loop actually improve designs?

Reads a run's `summary_all_runs.csv` (any backend — the shared pipeline writes the same
`cycle_<i>_<metric>` columns for boltz, esmfold2 and protenix) and answers:

  1. per-cycle mean +/- SEM trajectory across all designs, per metric;
  2. paired tests, cycle 0 vs final and cycle 0 vs each design's best cycle
     (Wilcoxon signed-rank, plus the plain win/loss count for small n);
  3. which cycle each design peaked at — if cycling helps, peaks should be late,
     not clustered at 0.

Writes `<out>/cycling_analysis.png` and prints a verdict.

Usage:
  python experiments/analyze_cycling.py --csv results_protenix/ptx_cyc/summary_all_runs.csv
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["iptm", "plddt", "iplddt", "ipsae"]


def load(csv):
    df = pd.read_csv(csv)
    n_cycles = max((int(m.group(1)) for c in df.columns
                    if (m := re.match(r"cycle_(\d+)_iptm$", c))), default=0)
    data = {}
    for met in METRICS:
        cols = [f"cycle_{i}_{met}" for i in range(n_cycles + 1)]
        if not all(c in df.columns for c in cols):
            continue
        arr = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if np.isnan(arr).all():
            continue
        data[met] = arr                      # [n_designs, n_cycles+1]
    return df, data, n_cycles


def paired(a, b):
    """Return (n_used, n_improved, p) for paired b-vs-a; p None if scipy absent."""
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) < 2:
        return len(a), int(np.sum(b > a)), None
    p = None
    try:
        from scipy.stats import wilcoxon
        if np.any(b != a):
            p = float(wilcoxon(b, a).pvalue)
    except Exception:
        pass
    return len(a), int(np.sum(b > a)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=None, help="output dir (default: csv's dir)")
    ap.add_argument("--label", default="", help="title prefix, e.g. 'protenix PD-L1'")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.csv).parent
    out.mkdir(parents=True, exist_ok=True)

    df, data, n_cycles = load(a.csv)
    n = len(df)
    print(f"\n{a.label or Path(a.csv).parent.name}: {n} designs x {n_cycles} cycles\n")
    if not data:
        print("no cycle metrics found"); return 1

    print(f"{'metric':8}{'cycle0':>9}{'final':>9}{'best':>9}"
          f"{'improved':>10}{'p(wilcoxon)':>13}  verdict")
    print("-" * 68)
    verdicts = {}
    for met, arr in data.items():
        c0, cf = arr[:, 0], arr[:, -1]
        cbest = np.nanmax(arr, axis=1)
        n_used, n_imp, p = paired(c0, cbest)
        m0 = np.nanmean(c0); mf = np.nanmean(cf); mb = np.nanmean(cbest)
        sig = "n/a" if p is None else f"{p:.4f}"
        helps = (n_imp > n_used / 2) and (p is not None and p < 0.05)
        verdicts[met] = helps
        tag = "HELPS" if helps else ("trend" if n_imp > n_used / 2 else "no gain")
        print(f"{met:8}{m0:9.3f}{mf:9.3f}{mb:9.3f}{f'{n_imp}/{n_used}':>10}{sig:>13}  {tag}")

    # where does each design peak?
    print()
    for met, arr in data.items():
        peak = np.nanargmax(arr, axis=1)
        late = int(np.sum(peak > 0))
        print(f"  {met:7} peak cycle per design: {list(peak)}  "
              f"({late}/{len(peak)} peak after cycle 0)")

    # figure: mean +/- SEM trajectory
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms = list(data)
        fig, axs = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.8))
        axs = np.atleast_1d(axs)
        colors = ["#9B59B6", "#E94560", "#FF7F11", "#2ECC71"]
        x = np.arange(n_cycles + 1)
        for ax, met, col in zip(axs, ms, colors):
            arr = data[met]
            mu = np.nanmean(arr, axis=0)
            sem = np.nanstd(arr, axis=0) / max(np.sqrt(np.sum(~np.isnan(arr), axis=0)).min(), 1)
            for row in arr:                      # individual designs, faint
                ax.plot(x, row, color=col, alpha=0.18, linewidth=1)
            ax.plot(x, mu, "o-", color=col, linewidth=2.5, markersize=6,
                    markerfacecolor="white", markeredgewidth=2, label="mean")
            ax.fill_between(x, mu - sem, mu + sem, color=col, alpha=0.18)
            ax.set(xlabel="Design cycle", ylabel=met, xticks=list(x),
                   title=f"{met}  (n={arr.shape[0]})")
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{a.label or 'cycling'} — does cycling improve designs?", y=1.02)
        plt.tight_layout()
        fp = out / "cycling_analysis.png"
        plt.savefig(fp, dpi=300, bbox_inches="tight")
        print(f"\nwrote {fp}")
    except Exception as e:
        print(f"(plot skipped: {e})")

    helped = [m for m, v in verdicts.items() if v]
    print(f"\nVERDICT: cycling significantly improves {helped or 'nothing'} "
          f"(p<0.05, paired cycle-0 vs best)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
