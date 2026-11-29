"""
Test tmol fast_relax vs PyRosetta relax on 5 validated designs.

Compares:
  1. Pure PyRosetta: pr_relax() + score_interface()
  2. Hybrid:         tmol fast_relax (GPU-ready) + PyRosetta score_interface()

Key finding: tmol replaces the RELAX step only — interface metrics
(interface_dG, sc, dSASA, packstat, unsat_hbonds) still require PyRosetta.

Usage:
  conda run --prefix ~/.conda/envs/proteinhunter_v2 \\
      bash -c "CUDA_VISIBLE_DEVICES='' python scripts/test_tmol_vs_pyrosetta.py"

  For GPU (requires CUDA 13 + PyTorch 2.8+):
      python scripts/test_tmol_vs_pyrosetta.py  (no CUDA_VISIBLE_DEVICES override)
"""

import os
import sys
import time
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

TEST_PDBS = [
    "/home/jupyter-yehlin/ProteinHunter/results_boltz/PDL1_template_binder/af3_validation/validated_designs/PDL1_template_binder_run0_cycle5_mpnn0.pdb",
    "/home/jupyter-yehlin/ProteinHunter/results_boltz/SAM_binder/af3_validation/validated_designs/SAM_binder_run0_cycle7_mpnn1.pdb",
    "/home/jupyter-yehlin/ProteinHunter/results_boltz/SAM_binder/af3_validation/validated_designs/SAM_binder_run0_cycle1_mpnn1.pdb",
    "/home/jupyter-yehlin/ProteinHunter/results_boltz/SAM_binder/af3_validation/validated_designs/SAM_binder_run0_cycle7_mpnn0.pdb",
    "/home/jupyter-yehlin/ProteinHunter/results_boltz/SAM_binder/af3_validation/validated_designs/SAM_binder_run0_cycle5_mpnn0.pdb",
]
TEST_PDBS = [p for p in TEST_PDBS if Path(p).exists()][:5]

TMPDIR = Path(tempfile.mkdtemp(prefix="tmol_vs_pyrosetta_"))
print(f"Temp dir: {TMPDIR}")


# ─────────────────────────── PyRosetta helpers ───────────────────────────────

def init_pyrosetta():
    import pyrosetta as pr
    pr.init("-mute all -ex1 -ex2 -use_input_sc -flip_HNQ -no_optH false")
    return pr


def pyrosetta_relax(pr, pdb_path: str, out_path: str):
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.core.kinematics import MoveMap

    pose = pr.pose_from_pdb(pdb_path)
    mmf = MoveMap()
    mmf.set_chi(True); mmf.set_bb(True); mmf.set_jump(False)
    sfxn = pr.get_fa_scorefxn()
    fr = FastRelax()
    fr.set_scorefxn(sfxn)
    fr.set_movemap(mmf)
    fr.max_iter(200)
    fr.min_type("lbfgs_armijo_nonmonotone")
    fr.constrain_relax_to_start_coords(True)
    fr.apply(pose)
    pose.dump_pdb(out_path)


def pyrosetta_score_interface(pr, pdb_path: str, binder_chain="A", target_chain="B"):
    """Run InterfaceAnalyzerMover and return key metrics."""
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
    from pyrosetta.rosetta.protocols.simple_filters import (
        BuriedUnsatHbondsFilter,
        ShapeComplementarityFilter,
    )

    pose = pr.pose_from_pdb(pdb_path)
    sfxn = pr.get_fa_scorefxn()
    sfxn(pose)

    interface = f"{binder_chain}_{target_chain}"
    iam = InterfaceAnalyzerMover(interface)
    iam.set_scorefunction(sfxn)
    iam.set_compute_packstat(True)
    iam.set_calc_dSASA(True)
    iam.set_compute_interface_sc(True)
    iam.set_pack_separated(True)
    iam.apply(pose)

    buns = BuriedUnsatHbondsFilter()
    buns.set_generous_hbonds(True)

    sc_filter = ShapeComplementarityFilter()
    sc_filter.jump_id(1)

    return {
        "interface_dG":        iam.get_interface_dG(),
        "interface_dSASA":     iam.get_interface_delta_sasa(),
        "interface_packstat":  iam.get_interface_packstat(),
        "interface_sc":        sc_filter.report_sm(pose),
        "interface_unsat_hb":  buns.report_sm(pose),
    }


# ─────────────────────────── tmol helpers ────────────────────────────────────

def tmol_relax(pdb_path: str, out_path: str, device: str = "cpu"):
    """Run tmol fast_relax and save relaxed PDB."""
    import torch
    import tmol
    from tmol import pose_stack_from_pdb, write_pose_stack_pdb, fast_relax
    from tmol.score.score_function import ScoreFunction
    from tmol.kinematics.fold_forest import FoldForest
    from tmol.kinematics.move_map import CartesianMoveMap
    from tmol.pack.packer_task import PackerPalette

    pose_stack = pose_stack_from_pdb(pdb_path, torch.device(device))
    sfxn = ScoreFunction.get_default_sfxn(pose_stack)
    palette = PackerPalette(pose_stack.packed_block_types)
    move_map = CartesianMoveMap.from_pose_stack(pose_stack)
    fold_forest = FoldForest.from_pose_stack(pose_stack)

    relaxed = fast_relax(pose_stack, sfxn, palette, move_map, fold_forest, num_repeats=1)
    write_pose_stack_pdb(relaxed, out_path)
    print(f"  tmol: wrote {out_path}")


# ─────────────────────────── main comparison ─────────────────────────────────

def run_comparison():
    device = "cuda:0" if __import__("torch").cuda.is_available() else "cpu"
    print(f"\ntmol device: {device}")
    print(f"Testing {len(TEST_PDBS)} designs\n")

    print("Initialising PyRosetta...")
    pr = init_pyrosetta()
    print("PyRosetta ready.\n")

    results = []

    for i, pdb in enumerate(TEST_PDBS):
        name = Path(pdb).stem
        print(f"{'='*60}")
        print(f"[{i+1}/{len(TEST_PDBS)}] {name}")
        print(f"{'='*60}")

        pr_relax_out  = str(TMPDIR / f"{name}_pr_relax.pdb")
        tmol_relax_out = str(TMPDIR / f"{name}_tmol_relax.pdb")

        # ── 1. PyRosetta relax ──────────────────────────────────────────────
        print("  [PyRosetta] relax...")
        t0 = time.perf_counter()
        try:
            pyrosetta_relax(pr, pdb, pr_relax_out)
            pr_relax_time = time.perf_counter() - t0
            print(f"  [PyRosetta] relax done in {pr_relax_time:.1f}s")
        except Exception as e:
            print(f"  [PyRosetta] relax FAILED: {e}")
            pr_relax_time = None
            pr_relax_out = pdb  # fall back to unrelaxed

        # ── 2. PyRosetta interface score (on PR-relaxed) ─────────────────────
        print("  [PyRosetta] score_interface...")
        t0 = time.perf_counter()
        try:
            pr_scores = pyrosetta_score_interface(pr, pr_relax_out)
            pr_score_time = time.perf_counter() - t0
            print(f"  [PyRosetta] score done in {pr_score_time:.1f}s  →  {pr_scores}")
        except Exception as e:
            print(f"  [PyRosetta] score FAILED: {e}")
            pr_scores = {}
            pr_score_time = None

        # ── 3. tmol relax ────────────────────────────────────────────────────
        print(f"  [tmol] fast_relax on {device}...")
        t0 = time.perf_counter()
        try:
            tmol_relax(pdb, tmol_relax_out, device=device)
            tmol_relax_time = time.perf_counter() - t0
            print(f"  [tmol] relax done in {tmol_relax_time:.1f}s")
        except Exception as e:
            print(f"  [tmol] relax FAILED: {e}")
            tmol_relax_time = None
            tmol_relax_out = pdb  # fall back

        # ── 4. PyRosetta interface score (on tmol-relaxed) ───────────────────
        print("  [hybrid] PyRosetta score_interface on tmol-relaxed structure...")
        t0 = time.perf_counter()
        try:
            tmol_scores = pyrosetta_score_interface(pr, tmol_relax_out)
            tmol_score_time = time.perf_counter() - t0
            print(f"  [hybrid] score done in {tmol_score_time:.1f}s  →  {tmol_scores}")
        except Exception as e:
            print(f"  [hybrid] score FAILED: {e}")
            tmol_scores = {}
            tmol_score_time = None

        results.append({
            "name": name,
            "pr_relax_time":    pr_relax_time,
            "pr_score_time":    pr_score_time,
            "tmol_relax_time":  tmol_relax_time,
            "tmol_score_time":  tmol_score_time,
            "pr_scores":        pr_scores,
            "tmol_scores":      tmol_scores,
        })

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Design':<35} {'PR relax':>9} {'tmol relax':>11} {'speedup':>8}  interface_dG(PR) vs (tmol)")
    print("-"*90)
    for r in results:
        pr_t = r["pr_relax_time"]
        tm_t = r["tmol_relax_time"]
        speedup = f"{pr_t/tm_t:.1f}x" if pr_t and tm_t else "N/A"
        pr_dg  = r["pr_scores"].get("interface_dG", "N/A")
        tm_dg  = r["tmol_scores"].get("interface_dG", "N/A")
        pr_ts  = f"{pr_t:.1f}s"  if pr_t  else "FAIL"
        tm_ts  = f"{tm_t:.1f}s"  if tm_t  else "FAIL"
        pr_dgs = f"{pr_dg:.2f}" if isinstance(pr_dg, float) else str(pr_dg)
        tm_dgs = f"{tm_dg:.2f}" if isinstance(tm_dg, float) else str(tm_dg)
        print(f"{r['name'][:35]:<35} {pr_ts:>9} {tm_ts:>11} {speedup:>8}  {pr_dgs} vs {tm_dgs}")

    print(f"\nNotes:")
    print(f"  • tmol device: {device}")
    print(f"  • tmol only replaces relax — interface metrics still use PyRosetta")
    print(f"  • For GPU speedup: need CUDA 13 + PyTorch 2.8+ (wheels at github.com/uw-ipd/tmol)")
    print(f"  • This system: CUDA 11.8 + glibc 2.31 — CPU JIT mode used")


if __name__ == "__main__":
    try:
        run_comparison()
    finally:
        shutil.rmtree(TMPDIR, ignore_errors=True)
