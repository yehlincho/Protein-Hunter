#!/usr/bin/env python
"""
AF3 validation for the Figure 2 benchmark.

Collects every final-cycle design produced by run_fig2.py, refolds it with
AlphaFold 3, and scores it against the paper's criteria. Each (panel,
generator, percent_X arm, target) cell is validated independently and written
to its own directory, so a partial run is resumable.

  python benchmark/paper_fig2/validate_af3.py --panels 2F --gpu 0
  python benchmark/paper_fig2/validate_af3.py --panels 2F --status

2F success, verbatim from the paper:
    backbone RMSD <= 1.5 A, ligand RMSD <= 5 A, interface PAE <= 1.5, ipTM >= 0.8
2C is reported as ipTM (the paper's metric for that panel) with pLDDT alongside.
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from benchmark.paper_fig2.spec import (  # noqa: E402
    REPO, FIG2F_SUCCESS, _env, final_structure_globs,
)

OUT_ROOT = os.environ.get("FIG2_OUT", "/ssd/yehlin/fig2_benchmark")
VAL_ROOT = os.path.join(OUT_ROOT, "_af3_validation")
AF3_PY = _env("af3")
RUN_VALIDATION = os.path.join(REPO, "validation", "run_validation.py")

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def binder_sequence(path, chain="A"):
    """Read the one-letter sequence of `chain` from a PDB written by a designer."""
    seen, seq = set(), []
    with open(path) as fh:
        for line in fh:
            if not line.startswith("ATOM") or line[21] != chain:
                continue
            resi = line[22:27]
            if resi in seen:
                continue
            seen.add(resi)
            seq.append(THREE2ONE.get(line[17:20].strip().upper(), "X"))
    return "".join(seq)


def collect_cell(panel, gen, arm, key, cycles=6):
    """Find this cell's final-cycle designs; return a DataFrame of id/sequence/path."""
    cell = os.path.join(OUT_ROOT, panel, gen, arm, key)
    paths = sorted(set(
        p for g in final_structure_globs(cycles)
        if g.endswith(".pdb")
        for p in glob.glob(os.path.join(cell, "**", g), recursive=True)
    ))
    rows = []
    for i, p in enumerate(paths):
        seq = binder_sequence(p)
        if len(seq) < 20 or "X" in seq:
            continue                      # unfinished or still partly masked
        rows.append({"id": f"{gen}_{arm}_{key}_{i:03d}", "sequence": seq, "design_pdb": p})
    return pd.DataFrame(rows)


def validate_cell(panel, gen, arm, key, gpu, recycles, force=False):
    df = collect_cell(panel, gen, arm, key)
    if df.empty:
        return None, "no designs"

    vdir = os.path.join(VAL_ROOT, panel, gen, arm, key)
    res_csv = os.path.join(vdir, "af3_validation", "af3_validation_results.csv")
    if os.path.exists(res_csv) and not force:
        # A re-run of a cell overwrites run_N design files in place. Scoring a
        # cached AF3 fold against a design that has since changed compares the
        # wrong pair of structures, so the RMSDs silently become meaningless.
        # Re-validate whenever any design is newer than the cached results.
        newest = max((os.path.getmtime(p) for p in df["design_pdb"]
                      if os.path.exists(p)), default=0)
        if newest <= os.path.getmtime(res_csv):
            return pd.read_csv(res_csv), "cached"

    os.makedirs(vdir, exist_ok=True)
    in_csv = os.path.join(vdir, "input.csv")
    cols = ["id", "sequence"]
    if panel == "2F":
        df["ligand_ccd"] = key
        cols.append("ligand_ccd")
    df[cols].to_csv(in_csv, index=False)
    df.to_csv(os.path.join(vdir, "designs.csv"), index=False)   # keeps design_pdb

    cmd = [
        AF3_PY, RUN_VALIDATION, "--mode", "af3",
        "--input-csv", in_csv, "--output-dir", vdir,
        "--device", "cuda:0", "--num-recycles", str(recycles),
        "--iptm-threshold", "0.0", "--plddt-threshold", "0.0",   # score all, filter later
    ]
    if panel == "2F":
        cmd += ["--ligand-ccd", key]

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PATH"] = os.path.dirname(AF3_PY) + os.pathsep + env.get("PATH", "")

    logp = os.path.join(vdir, "af3.log")
    with open(logp, "w") as fh:
        fh.write(" ".join(cmd) + "\n\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=REPO)
    if rc != 0 or not os.path.exists(res_csv):
        return None, f"af3 rc{rc} (see {logp})"
    return pd.read_csv(res_csv), "ok"


def score_2f(val_df, designs_csv, ccd):
    """Attach backbone/ligand RMSD vs the design structure and apply the paper's gate."""
    from campaigns.benchmark.eval_benchmark_af3 import compute_rmsds  # reuse, don't fork

    designs = pd.read_csv(designs_csv).set_index("id")["design_pdb"].to_dict()
    # run_validation.py names the column binder_id; keep "id" as a fallback in
    # case a backend's results csv ever uses the input csv's own column name.
    idcol = "binder_id" if "binder_id" in val_df.columns else "id"
    bb, lig = [], []
    for _, r in val_df.iterrows():
        ref = designs.get(r[idcol])
        af3 = r.get("structure_path") or r.get("cif_path")
        if not ref or not af3 or not os.path.exists(str(af3)):
            bb.append(float("nan")); lig.append(float("nan")); continue
        # boltz writes the ligand as LIG; other backends keep the CCD code
        b = l = float("nan")
        for design_resname in ("LIG", ccd):
            try:
                b, l = compute_rmsds(str(af3), ref, ccd, design_resname)
            except Exception:                                    # noqa: BLE001
                continue
            if l is not None:
                break
        bb.append(b); lig.append(l)

    val_df = val_df.copy()
    val_df["backbone_rmsd"], val_df["ligand_rmsd"] = bb, lig
    pae = next((c for c in ("interface_pae_min", "interface_pae", "ipae")
                if c in val_df.columns), None)
    val_df["success"] = (
        (val_df["backbone_rmsd"] <= FIG2F_SUCCESS["backbone_rmsd"])
        & (val_df["ligand_rmsd"] <= FIG2F_SUCCESS["ligand_rmsd"])
        & (val_df["iptm"] >= FIG2F_SUCCESS["iptm"])
        & ((val_df[pae] <= FIG2F_SUCCESS["interface_pae"]) if pae else True)
    )
    return val_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="2F")
    ap.add_argument("--generators", default="boltz,af3,of3,protenix,chai,esmfold2")
    ap.add_argument("--percent-x", default="100,70")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from benchmark.paper_fig2.spec import FIG2A_LENGTHS, FIG2F_LIGANDS

    rows = []
    for panel in [p.strip() for p in a.panels.split(",") if p.strip()]:
        if panel == "2A":
            keys = [f"len{L}" for L in FIG2A_LENGTHS]
        elif panel == "2C":
            from benchmark.paper_fig2.targets_2c import FIG2C_TARGETS
            keys = list(FIG2C_TARGETS)
        else:
            keys = list(FIG2F_LIGANDS)

        for gen in [g.strip() for g in a.generators.split(",") if g.strip()]:
            for arm in [f"px{x.strip()}" for x in a.percent_x.split(",") if x.strip()]:
                for key in keys:
                    n = len(collect_cell(panel, gen, arm, key))
                    if a.status:
                        print(f"  {panel} {gen:9s} {arm:5s} {key:10s} {n:3d} designs")
                        continue
                    if not n:
                        continue
                    df, how = validate_cell(panel, gen, arm, key, a.gpu,
                                            a.num_recycles, a.force)
                    if df is None:
                        print(f"  {panel} {gen:9s} {arm:5s} {key:10s} SKIP {how}")
                        continue
                    if panel == "2F":
                        dcsv = os.path.join(VAL_ROOT, panel, gen, arm, key, "designs.csv")
                        df = score_2f(df, dcsv, key)
                        rate = 100 * df["success"].mean()
                        print(f"  2F {gen:9s} {arm:5s} {key:10s} "
                              f"{df['success'].sum():2d}/{len(df):2d} ({rate:5.1f}%) [{how}]")
                    else:
                        print(f"  {panel} {gen:9s} {arm:5s} {key:10s} "
                              f"n={len(df):2d} ipTM={df['iptm'].mean():.3f} [{how}]")
                    df.insert(0, "panel", panel); df.insert(1, "generator", gen)
                    df.insert(2, "arm", arm); df.insert(3, "target", key)
                    rows.append(df)

    if rows and not a.status:
        allr = pd.concat(rows, ignore_index=True)
        os.makedirs(VAL_ROOT, exist_ok=True)
        out = os.path.join(VAL_ROOT, "fig2_af3_all.csv")
        allr.to_csv(out, index=False)
        print(f"\n  {len(allr)} validated designs -> {out}")


if __name__ == "__main__":
    main()
