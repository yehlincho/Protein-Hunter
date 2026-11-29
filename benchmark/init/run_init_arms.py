"""CYCLE-0-ONLY comparison of three binder-initialisation settings.

Three arms, identical in every respect except how the binder sequence is seeded
at cycle 0:

    A  percentX100  --init_mode random --percent_X 100
    B  percentX70   --init_mode random --percent_X 70
    C  gumbel       --init_mode gumbel --percent_X 0
                    --min_gumbel_scale 0.5 --max_gumbel_scale 2.0

Four targets spanning both modalities (2 protein, 2 small molecule).
--num_cycles 1 means only the cycle-0 structure is ever folded, so what we
measure is the initialisation itself -- MPNN never touches these coordinates.

NO contact/hotspot filters: the contact-filter retry loop resamples sequences
and would silently confound the arms.

Runs strictly SEQUENTIALLY on one GPU, target-major so that an interrupted
sweep leaves WHOLE cells (one target x all three arms) finished rather than
every cell half-done.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "boltz_ph" / "design.py"
PY = Path.home() / ".conda" / "envs" / "proteinhunter" / "bin" / "python"
OUT_ROOT = Path("/ssd/yehlin/init_arms_cycle0")   # root volume is full
HERE = Path(__file__).resolve().parent

GPU_ID = "0"          # 1,2,4 are the user's campaigns
NUM_DESIGNS = 15
NUM_CYCLES = 1        # cycle-0 structure only
NUM_MPNN = 1

# ── targets ───────────────────────────────────────────────────────────────────
# TNF-alpha trimer: UniProt P01375 77-233, Asp143 form, as 3 identical chains.
# Byte-identical to campaigns/aiproteins/run_tnf_binder_v3_consensus.py:50.
TNF_SEQ = ("VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYS"
           "QVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYL"
           "GGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL")
assert len(TNF_SEQ) == 157 and TNF_SEQ[142] == "D"
TNF_3CHAIN = ":".join([TNF_SEQ] * 3)

# PD-L1 IgV domain, boltz_ph/run_example.py:29-32
PDL1 = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
        "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")

# Ligand targets: the RFdiffusionAA benchmark set used by
# campaigns/benchmark/run_benchmark_ligand.py:25 (FAD and IAI of IAI/FAD/SAM/OQO).
TARGETS = [
    # (key, modality, extra design.py args, binder length)
    ("pdl1", "protein", ["--protein_seqs", PDL1, "--msa_mode", "mmseqs"], 85),
    ("fad", "ligand", ["--ligand_ccd", "FAD", "--msa_mode", "single"], 150),
    ("tnf", "protein", ["--protein_seqs", TNF_3CHAIN, "--msa_mode", "mmseqs"], 85),
    ("iai", "ligand", ["--ligand_ccd", "IAI", "--msa_mode", "single"], 150),
]

# ── arms ──────────────────────────────────────────────────────────────────────
ARMS = [
    ("percentX100", ["--init_mode", "random", "--percent_X", "100"]),
    ("percentX70", ["--init_mode", "random", "--percent_X", "70"]),
    ("gumbel", ["--init_mode", "gumbel", "--percent_X", "0",
                "--min_gumbel_scale", "0.5", "--max_gumbel_scale", "2.0"]),
]


def cell_dir(target_key: str, arm_key: str) -> Path:
    return OUT_ROOT / f"{target_key}_{arm_key}"


def n_done(d: Path) -> int:
    return len(list(d.glob("0_protein_hunter_design/run_*/*predicted_cycle_0.pdb")))


def run_cell(target, arm, dry=False, timeout=None):
    tkey, modality, targs, blen = target
    akey, aargs = arm
    save_dir = cell_dir(tkey, akey)
    name = f"init_{tkey}_{akey}"

    cmd = [str(PY), str(DESIGN),
           "--gpu_id", GPU_ID,
           "--name", name,
           "--num_designs", str(NUM_DESIGNS),
           "--num_cycles", str(NUM_CYCLES),
           "--num_mpnn_samples", str(NUM_MPNN),
           "--min_protein_length", str(blen),
           "--max_protein_length", str(blen),
           "--save_dir", str(save_dir),
           # no AF3/AF2 re-fold: we only ever read the cycle-0 Boltz structure,
           # and the GPU is shared with the user's AF3 campaign.
           "--validate_with", "none",
           *targs, *aargs]

    if dry:
        print(" ".join(cmd))
        return {"target": tkey, "arm": akey, "cmd": cmd, "dry": True}

    save_dir.mkdir(parents=True, exist_ok=True)
    log = save_dir / "run.log"
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"   # else gpu_id 4 lands on the T1000
    print(f"\n=== {tkey} / {akey} -> {save_dir} ===", flush=True)
    t0 = time.time()
    with open(log, "w") as fh:
        fh.write(" ".join(cmd) + "\n\n")
        fh.flush()
        try:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(ROOT), env=env, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    dt = time.time() - t0
    rec = {"target": tkey, "modality": modality, "arm": akey,
           "save_dir": str(save_dir), "rc": rc, "seconds": round(dt, 1),
           "n_cycle0_pdbs": n_done(save_dir)}
    print(f"    rc={rc}  {dt/60:.1f} min  pdbs={rec['n_cycle0_pdbs']}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--only_target", default="", help="comma list of target keys")
    ap.add_argument("--timeout", type=float, default=None, help="per-cell seconds")
    a = ap.parse_args()

    targets = TARGETS
    if a.only_target:
        want = set(a.only_target.split(","))
        targets = [t for t in TARGETS if t[0] in want]

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = HERE / "run_manifest.json"
    recs = json.loads(manifest.read_text()) if manifest.exists() else []

    for target in targets:                 # target-major: whole cells finish first
        for arm in ARMS:
            recs.append(run_cell(target, arm, dry=a.dry_run, timeout=a.timeout))
            if not a.dry_run:
                manifest.write_text(json.dumps(recs, indent=2))
    print("\ndone")


if __name__ == "__main__":
    sys.exit(main())
