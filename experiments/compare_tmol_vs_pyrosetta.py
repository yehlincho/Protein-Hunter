"""
Compare tmol vs PyRosetta for interface_dG and FastRelax on 5 validated designs.

Run with:
    conda run --prefix ~/.conda/envs/tmol_test \
        bash -c 'export LD_LIBRARY_PATH="$HOME/.conda/envs/tmol_test/lib:$HOME/.conda/envs/tmol_test/targets/x86_64-linux/lib:$LD_LIBRARY_PATH"; \
        python experiments/compare_tmol_vs_pyrosetta.py'
"""

import os
import time
import glob
from pathlib import Path

import torch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
VALIDATED_DIR = REPO_ROOT / "results/boltz/BAND3_ECD_binder_length_76_83_v2/af3_validation/validated_designs"
DALPHABALL = str(REPO_ROOT / "utils/DAlphaBall.gcc")
TEST_PDBS = sorted(glob.glob(str(VALIDATED_DIR / "*.pdb")))[:5]
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")
print(f"Testing {len(TEST_PDBS)} PDBs:")
for p in TEST_PDBS:
    print(f"  {Path(p).name}")
print()

# ──────────────────────────────────────────────────────────────────────────────
# PyRosetta setup
# ──────────────────────────────────────────────────────────────────────────────
import pyrosetta as pr
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.simple_moves import AlignChainMover

pr.init(f"-ignore_unrecognized_res -ignore_zero_occupancy -mute all "
        f"-holes:dalphaball {DALPHABALL} -corrections::beta_nov16 true -relax:default_repeats 1")


def pyrosetta_relax_and_score(pdb_path: str, binder_chain="A", target_chain="B") -> dict:
    """Run PyRosetta FastRelax + interface scoring. Returns dict of metrics + timing."""
    t0 = time.time()

    pose = pr.pose_from_pdb(pdb_path)
    start_pose = pose.clone()

    mmf = MoveMap()
    mmf.set_chi(True)
    mmf.set_bb(True)
    mmf.set_jump(False)

    scorefxn = pr.get_fa_scorefxn()
    fr = FastRelax()
    fr.set_scorefxn(scorefxn)
    fr.set_movemap(mmf)
    fr.max_iter(200)
    fr.min_type("lbfgs_armijo_nonmonotone")
    fr.constrain_relax_to_start_coords(True)
    fr.apply(pose)

    relax_time = time.time() - t0

    # Align back
    align = AlignChainMover()
    align.source_chain(0)
    align.target_chain(0)
    align.pose(start_pose)
    align.apply(pose)

    t1 = time.time()
    iam = InterfaceAnalyzerMover()
    iam.set_interface(f"{binder_chain}_{target_chain}")
    iam.set_scorefunction(scorefxn)
    iam.set_compute_packstat(True)
    iam.set_compute_interface_energy(True)
    iam.set_calc_dSASA(True)
    iam.set_compute_interface_sc(True)
    iam.set_pack_separated(True)
    iam.apply(pose)

    interface_dG = iam.get_interface_dG()
    interface_dSASA = iam.get_interface_delta_sasa()
    interface_packstat = iam.get_interface_packstat()
    interface_sc = iam.get_all_data().sc_value
    score_time = time.time() - t1

    # Total energy of complex after relax
    total_E = scorefxn(pose)

    return {
        "pr_interface_dG": round(interface_dG, 3),
        "pr_interface_dSASA": round(interface_dSASA, 3),
        "pr_interface_packstat": round(interface_packstat, 3),
        "pr_interface_sc": round(interface_sc, 3),
        "pr_total_E": round(total_E, 3),
        "pr_relax_sec": round(relax_time, 1),
        "pr_score_sec": round(score_time, 1),
    }


# ──────────────────────────────────────────────────────────────────────────────
# tmol setup
# ──────────────────────────────────────────────────────────────────────────────
import tmol
from tmol.pose.pose_stack_builder import PoseStackBuilder
from tmol.score.score_function import ScoreFunction
from tmol.score.score_types import ScoreType
from tmol.database import ParameterDatabase


def get_tmol_sfxn(device):
    """Build tmol score function equivalent to beta_nov16."""
    param_db = ParameterDatabase.get_default()
    sfxn = ScoreFunction(param_db, device)
    # beta_nov16 weights (approximately)
    weights = {
        ScoreType.fa_ljatr:        1.0,
        ScoreType.fa_ljrep:        0.55,
        ScoreType.fa_lk:           1.0,
        ScoreType.fa_elec:         1.0,
        ScoreType.hbond:           1.0,
        ScoreType.omega:           0.48,
        ScoreType.rama:            0.1,
        ScoreType.dunbrack_rot:    0.7,
        ScoreType.dunbrack_rotdev: 0.5,
        ScoreType.ref:             1.0,
        ScoreType.lk_ball:         0.92,
        ScoreType.lk_ball_iso:    -0.38,
        ScoreType.lk_bridge:      -0.33,
        ScoreType.lk_bridge_uncpl: 0.1,
        ScoreType.cart_lengths:    1.0,
        ScoreType.cart_angles:     1.0,
        ScoreType.cart_torsions:   1.0,
        ScoreType.cart_impropers:  1.0,
        ScoreType.cart_hxltorsions:1.0,
    }
    for st, w in weights.items():
        sfxn.set_weight(st, w)
    return sfxn


def build_pose(pdb_path: str, device):
    """Load PDB as tmol PoseStack."""
    return tmol.pose_stack_from_pdb(pdb_path, device=device)


def tmol_interface_dG(pdb_path: str, binder_chain="A", device="cuda:0") -> dict:
    """
    Compute interface dG with tmol: E(complex) - E(chain_A) - E(chain_B).

    Note: no repacking of separated chains (unlike PyRosetta's IAM which
    repacks each partner). This gives a simpler decomposition.
    """
    t0 = time.time()
    device_t = torch.device(device)

    sfxn = get_tmol_sfxn(device_t)

    # Score full complex
    pose_complex = build_pose(pdb_path, device_t)
    score_complex = sfxn.score(pose_complex)
    E_complex = float(score_complex.total_scores().sum())

    # Split into individual chain PDBs for per-chain scoring
    import tempfile
    from Bio.PDB import PDBParser, PDBIO, Select

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("s", pdb_path)
    chains = [c.id for c in structure[0]]
    io = PDBIO()
    io.set_structure(structure)

    class ChainSelect(Select):
        def __init__(self, chain_id):
            self.chain_id = chain_id
        def accept_chain(self, chain):
            return chain.id == self.chain_id

    chain_energies = {}
    with tempfile.TemporaryDirectory() as tmp:
        for chain_id in chains:
            tmp_pdb = Path(tmp) / f"chain_{chain_id}.pdb"
            io.save(str(tmp_pdb), ChainSelect(chain_id))
            pose_chain = build_pose(str(tmp_pdb), device_t)
            score_chain = sfxn.score(pose_chain)
            chain_energies[chain_id] = float(score_chain.total_scores().sum())

    E_binder = chain_energies.get(binder_chain, 0.0)
    E_target_sum = sum(v for k, v in chain_energies.items() if k != binder_chain)
    interface_dG = E_complex - E_binder - E_target_sum

    elapsed = time.time() - t0

    return {
        "tmol_E_complex": round(E_complex, 3),
        "tmol_E_binder": round(E_binder, 3),
        "tmol_E_target": round(E_target_sum, 3),
        "tmol_interface_dG": round(interface_dG, 3),
        "tmol_score_sec": round(elapsed, 1),
    }


def tmol_relax_and_score(pdb_path: str, binder_chain="A", device="cuda:0",
                          max_iter: int = 200) -> dict:
    """
    GPU-accelerated relax + interface dG with tmol.
    Uses gradient-based minimization (L-BFGS).
    """
    t0 = time.time()
    device_t = torch.device(device)

    sfxn = get_tmol_sfxn(device_t)
    pose_complex = build_pose(pdb_path, device_t)

    # Minimize with tmol's CartesianMinimizer
    from tmol.optimization.lbfgs_armijo import CartesianMinimizer

    minimizer = CartesianMinimizer(sfxn, pose_complex)
    minimizer.minimize(max_iter=max_iter)
    relaxed_pose = minimizer.pose

    relax_time = time.time() - t0

    # Score relaxed complex
    t1 = time.time()
    score_relaxed = sfxn.score(relaxed_pose)
    E_relaxed = float(score_relaxed.total_scores().sum())

    # Per-chain energies from relaxed pose
    scores_per_res = score_relaxed.per_pose_scores()  # shape [n_poses, n_score_types]
    # For interface dG we need per-chain decomposition
    # tmol provides per-residue or per-chain breakdowns via block decomposition
    # Use chain_id from pose to split
    asym_ids = relaxed_pose.packed_block_types.active_block_types  # chain assignments

    # Fall back to simple: score chain A alone from relaxed coords
    import tempfile
    from Bio.PDB import PDBParser, PDBIO, Select

    # Save relaxed structure to tmp PDB
    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as tf:
        relaxed_pdb = tf.name
    tmol.dump_pdb(relaxed_pose, relaxed_pdb)

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("s", relaxed_pdb)
    chains = [c.id for c in structure[0]]
    io = PDBIO()
    io.set_structure(structure)

    class ChainSelect(Select):
        def __init__(self, chain_id):
            self.chain_id = chain_id
        def accept_chain(self, chain):
            return chain.id == self.chain_id

    chain_energies = {}
    with tempfile.TemporaryDirectory() as tmp:
        for chain_id in chains:
            tmp_pdb = Path(tmp) / f"chain_{chain_id}.pdb"
            io.save(str(tmp_pdb), ChainSelect(chain_id))
            pose_chain = build_pose(str(tmp_pdb), device_t)
            score_chain = sfxn.score(pose_chain)
            chain_energies[chain_id] = float(score_chain.total_scores().sum())

    os.unlink(relaxed_pdb)

    E_binder = chain_energies.get(binder_chain, 0.0)
    E_target_sum = sum(v for k, v in chain_energies.items() if k != binder_chain)
    interface_dG_relaxed = E_relaxed - E_binder - E_target_sum
    score_time = time.time() - t1

    return {
        "tmol_r_E_complex": round(E_relaxed, 3),
        "tmol_r_interface_dG": round(interface_dG_relaxed, 3),
        "tmol_r_relax_sec": round(relax_time, 1),
        "tmol_r_score_sec": round(score_time, 1),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Run comparison
# ──────────────────────────────────────────────────────────────────────────────
rows = []

for pdb_path in TEST_PDBS:
    name = Path(pdb_path).stem
    print(f"\n{'='*60}")
    print(f"Design: {name}")

    # 1. tmol scoring (no relax)
    print("  Running tmol scoring (no relax)...")
    try:
        tmol_scores = tmol_interface_dG(pdb_path, binder_chain="A", device=DEVICE)
        print(f"  tmol dG={tmol_scores['tmol_interface_dG']:.2f}  ({tmol_scores['tmol_score_sec']:.1f}s)")
    except Exception as e:
        print(f"  tmol FAILED: {e}")
        tmol_scores = {}

    # 2. PyRosetta scoring (with FastRelax)
    print("  Running PyRosetta FastRelax + interface scoring...")
    try:
        pr_scores = pyrosetta_relax_and_score(pdb_path, binder_chain="A", target_chain="B")
        print(f"  PyR dG={pr_scores['pr_interface_dG']:.2f}  SC={pr_scores['pr_interface_sc']:.3f}  packstat={pr_scores['pr_interface_packstat']:.3f}  ({pr_scores['pr_relax_sec']:.1f}s relax + {pr_scores['pr_score_sec']:.1f}s score)")
    except Exception as e:
        print(f"  PyRosetta FAILED: {e}")
        pr_scores = {}

    row = {"design": name, **tmol_scores, **pr_scores}
    rows.append(row)

# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame(rows)
print("\n\n" + "="*80)
print("RESULTS SUMMARY")
print("="*80)

cols_to_show = [c for c in [
    "design",
    "tmol_interface_dG", "pr_interface_dG",
    "pr_interface_sc", "pr_interface_packstat", "pr_interface_dSASA",
    "tmol_score_sec", "pr_relax_sec",
] if c in df.columns]

print(df[cols_to_show].to_string(index=False))

if "tmol_interface_dG" in df.columns and "pr_interface_dG" in df.columns:
    corr = df[["tmol_interface_dG", "pr_interface_dG"]].corr().iloc[0, 1]
    delta = (df["tmol_interface_dG"] - df["pr_interface_dG"]).abs()
    print(f"\ntmol vs PyRosetta interface_dG:")
    print(f"  Pearson correlation: {corr:.3f}")
    print(f"  Mean absolute difference: {delta.mean():.2f} REU")
    print(f"  Max absolute difference:  {delta.max():.2f} REU")

out_csv = REPO_ROOT / "scripts/tmol_vs_pyrosetta_comparison.csv"
df.to_csv(out_csv, index=False)
print(f"\nResults saved to {out_csv}")
