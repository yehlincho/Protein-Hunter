"""
7PEE (human Trop2 ECD) chain A — cycle-0 interface scan.

Purpose: fold the X-masked hallucination seed ONLY (cycle 0, no MPNN
refinement) in boltz_ph and af3_ph, then look at WHERE on Trop2 the
randomly-initialised binder lands and how good that hallucinated
interface is.

  percent_X randomised per design in [70, 100]
  5 designs per model, num_cycles = 0  (cycle-0 fold only)

Usage
-----
  # boltz (proteinhunter env)
  CUDA_DEVICE_ORDER=PCI_BUS_ID conda run -n proteinhunter --no-capture-output \
      python scripts/run_7pee_cycle0.py --pipeline boltz --gpu 2

  # af3 (project af3 env + XLA flags)
  AF3_ENV="$(pwd)/.conda/envs/af3"
  CUDA_DEVICE_ORDER=PCI_BUS_ID conda run --prefix "$AF3_ENV" --no-capture-output \
      env PATH="${AF3_ENV}/bin:${PATH}" XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
      python scripts/run_7pee_cycle0.py --pipeline af3 --gpu 4
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "campaigns" / "experiments" / "TROP2_7PEE" / "cycle0"

# 7PEE chain A, human Trop2 (TACSTD2) extracellular domain.
# Author numbering 32-268 -> sequence index i maps to Trop2 residue i + 32.
TROP2_A = (
    "DNCTCPTNKMTVCSPDGPGGRCQCRALGSGMAVDCSTLTSKCLLLKARMSAPKNARTLVRPSEHALVDNDG"
    "LYDPDCDPEGRFKARQCQQTSVCWCVNSVGVRRTDKGDLSLRCDELVRTHHILIDLRHRPTAGAFNHSDLD"
    "AELRRLFRERYRLHPKFVAAVHYEQPTIQIELRQQTSQKAAGDVDIGDAAYYFERDIKGESLFQGRGGLDL"
    "RVRGEPLQVERTLIYYLDEIPPKF"
)
RESNUM_OFFSET = 32          # author resnum of TROP2_A[0]

MIN_LEN, MAX_LEN = 70, 100  # de novo minibinder length range
MIN_X, MAX_X = 70, 100      # percent_X randomised in this range
NUM_DESIGNS = 5
NUM_CYCLES = 0              # cycle-0 hallucination fold only


def run_boltz(gpu, num_designs, msa_mode):
    save = OUT / "boltz"
    cmd = [
        sys.executable, str(ROOT / "boltz_ph" / "design.py"),
        "--name",               "trop2_7pee_cycle0",
        "--binder_type",        "protein",
        "--mode",               "binder",
        "--protein_seqs",       TROP2_A,
        "--min_protein_length", str(MIN_LEN),
        "--max_protein_length", str(MAX_LEN),
        "--min_percent_X",      str(MIN_X),
        "--max_percent_X",      str(MAX_X),
        "--num_designs",        str(num_designs),
        "--num_cycles",         str(NUM_CYCLES),
        "--num_mpnn_samples",   "1",
        "--mpnn_seed",          "111",
        "--msa_mode",           msa_mode,
        "--gpu_id",             str(gpu),
        "--save_dir",           str(save),
        "--validate_with",      "none",   # cycle-0 scan only; nothing to validate
    ]
    print(f"\n{'='*72}\nboltz2 cycle-0 scan  Trop2/7PEE chain A  (GPU {gpu})\n{'='*72}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def run_af3(gpu, num_designs, msa_mode):
    # Reuse the Trop2 a3m boltz already fetched, so both pipelines see the
    # same target MSA and we do not hammer the rate-limited colabfold server.
    cache = OUT / "boltz" / "0_protein_hunter_design" / "msa_cache.json"
    if msa_mode == "mmseqs" and cache.exists():
        import json
        # boltz records its packed msa.npz; af3 needs the a3m sitting beside it
        paths = []
        for v in json.loads(cache.read_text()).values():
            if v in ("empty", None):
                continue
            a3m = Path(v).with_name("msa.a3m") if str(v).endswith(".npz") else Path(v)
            if a3m.exists():
                paths.append(str(a3m))
        if paths:
            msa_mode = ",".join(paths)
            print(f"[msa] reusing boltz MSA: {msa_mode}")
        else:
            print("[msa] no reusable a3m found; falling back to mmseqs fetch")
    save = OUT / "af3"
    cmd = [
        sys.executable, str(ROOT / "af3_ph" / "designer.py"),
        "--output-dir",         str(save),
        "--binder-type",        "protein",
        "--protein-seq",        TROP2_A,
        "--protein-msa",        msa_mode,
        "--min-protein-length", str(MIN_LEN),
        "--max-protein-length", str(MAX_LEN),
        "--min-percent-X",      str(MIN_X),
        "--max-percent-X",      str(MAX_X),
        "--num-designs",        str(num_designs),
        "--num-cycles",         str(NUM_CYCLES),
        "--num-mpnn-samples",   "1",
        "--gpu-id",             "0",   # single visible device, see env below
    ]
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"     # match nvidia-smi numbering
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)      # af3 indexes jax.devices('gpu')
    print(f"\n{'='*72}\naf3 cycle-0 scan  Trop2/7PEE chain A  (GPU {gpu})\n{'='*72}")
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True, choices=["boltz", "af3"])
    ap.add_argument("--gpu", default=2, type=int)
    ap.add_argument("--num_designs", default=NUM_DESIGNS, type=int)
    ap.add_argument("--msa_mode", default="mmseqs", choices=["single", "mmseqs"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (run_boltz if args.pipeline == "boltz" else run_af3)(
        args.gpu, args.num_designs, args.msa_mode)


if __name__ == "__main__":
    main()
