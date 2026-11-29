"""Paired A/B: does the Gumbel simplex need to be written into `profile` too?

THE DEFECT (confirmed by benchmark/gumbel_profile/probe_batch.py)
-----------------------------------------------------------------
apply_gumbel_res_type overwrites only batch["res_type"]. The binder chain is
single-sequence ("msa": "empty", pipeline.py:267), so the featurizer's
    profile = one_hot(msa).float().mean(dim=0)          (featurizerv2.py:1621)
collapses to the ONE-HOT of the random percent_X sequence. The trunk adds both
    res_type_encoding(res_type) + msa_profile_encoding([profile, deletion_mean])
(trunkv2.py:191-194), so it receives a soft simplex AND a hard one-hot of a
different, random sequence at the same time.

    arm A   current behaviour   res_type soft, profile = one-hot(random seq)
    arm B   PH_GUMBEL_PROFILE=1 res_type soft, profile = the same simplex

PAIRING
-------
design.py never seeds Python's `random`, so both the per-run Gumbel scale
(random.uniform, pipeline.py:878) and the random init sequence (sample_seq)
would differ between arms and swamp the effect being measured. This launcher
therefore seeds random / numpy / torch inside the design process before calling
design.main(), so run k of arm A and run k of arm B share the same init
sequence, the same Gumbel scale and the same Gumbel seed (= run_id). The ONLY
difference between the arms is the profile write.

No contact filter: its retry loop resamples the binder sequence and would
decouple the arms.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = Path.home() / ".conda" / "envs" / "proteinhunter" / "bin" / "python"
OUT_ROOT = Path("/ssd/yehlin/gumbel_profile_ab")   # root volume is 100% full

GPU_ID = os.environ.get("GPU_ID", "0")          # 0 and 4 are the user's campaigns; 3 is the T1000
NUM_DESIGNS = 12
NUM_CYCLES = 1        # cycle-0 seed structure is all we read
NUM_MPNN = 1
BINDER_LEN = 85
SEED = 1234           # global RNG seed, identical in both arms

# PD-L1 IgV domain, boltz_ph/run_example.py:29-32
PDL1 = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
        "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")

ARMS = [
    ("A_restype_only", {}),                           # current default
    ("B_restype_plus_profile", {"PH_GUMBEL_PROFILE": "1"}),
]

# Seeds the interpreter, then hands over to design.main(). Written to disk so the
# design process is a normal subprocess with its own CUDA context.
LAUNCHER = r'''
import os, sys, random
import numpy as np
SEED = int(os.environ["PH_AB_SEED"])
random.seed(SEED)
np.random.seed(SEED)
import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
sys.path.insert(0, os.environ["PH_ROOT"])
sys.path.insert(0, os.path.join(os.environ["PH_ROOT"], "boltz_ph"))
import design
design.main()
'''


def run_arm(arm_key, extra_env, dry=False, timeout=None):
    save_dir = OUT_ROOT / arm_key
    launcher = OUT_ROOT / "_seeded_design.py"

    cmd = [str(PY), str(launcher),
           "--gpu_id", GPU_ID,
           "--name", f"gp_{arm_key}",
           "--num_designs", str(NUM_DESIGNS),
           "--num_cycles", str(NUM_CYCLES),
           "--num_mpnn_samples", str(NUM_MPNN),
           "--min_protein_length", str(BINDER_LEN),
           "--max_protein_length", str(BINDER_LEN),
           "--protein_seqs", PDL1,
           "--msa_mode", "mmseqs",
           "--save_dir", str(save_dir),
           "--validate_with", "none",
           "--init_mode", "gumbel",
           "--percent_X", "0",
           "--min_gumbel_scale", "0.5",
           "--max_gumbel_scale", "2.0"]

    if dry:
        print(" ".join(cmd))
        return {"arm": arm_key, "cmd": cmd, "dry": True}

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    launcher.write_text(LAUNCHER)
    save_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"   # else gpu_id lands on the T1000
    env["PH_AB_SEED"] = str(SEED)
    env["PH_ROOT"] = str(ROOT)
    env.pop("PH_GUMBEL_PROFILE", None)
    env.update(extra_env)

    log = save_dir / "run.log"
    print(f"\n=== arm {arm_key} -> {save_dir} ===", flush=True)
    t0 = time.time()
    with open(log, "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.write(f"extra env: {extra_env}\n\n")
        fh.flush()
        try:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(ROOT), env=env, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    dt = time.time() - t0
    n = len(list(save_dir.glob("*protein_hunter_design/run_*/*predicted_cycle_0.pdb")))
    rec = {"arm": arm_key, "env": extra_env, "save_dir": str(save_dir),
           "rc": rc, "seconds": round(dt, 1), "n_cycle0_pdbs": n, "seed": SEED}
    print(f"    rc={rc}  {dt/60:.1f} min  cycle-0 pdbs={n}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--only_arm", default="")
    ap.add_argument("--timeout", type=float, default=None)
    a = ap.parse_args()

    arms = [x for x in ARMS if not a.only_arm or x[0] == a.only_arm]
    recs = []
    manifest = HERE / "run_manifest.json"
    if manifest.exists():
        recs = json.loads(manifest.read_text())
    for arm_key, extra_env in arms:
        recs.append(run_arm(arm_key, extra_env, dry=a.dry_run, timeout=a.timeout))
        if not a.dry_run:
            manifest.write_text(json.dumps(recs, indent=2))
    print("\ndone")


if __name__ == "__main__":
    sys.exit(main())
