"""
Test the RFdiffusion-style antibody validation: give af3 a TEMPLATE of the antibody
framework (chain A) instead of/alongside an MSA. Literature standard for designed CDRs.

For each native complex: extract chain A (antibody) from the boltz-predicted structure,
use it as the binder framework template, run af3 (target MSA + antibody template),
and compare to the single-seq and MSA-binder results.

Usage (af3 env + XLA flags):
  CUDA_VISIBLE_DEVICES=0 conda run --prefix "$(pwd)/.conda/envs/af3" \
     env PATH=... XLA_FLAGS=... python experiments/native_binder_template_test.py --gpu 0
"""

import argparse
import glob
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, PDBIO, Select

ROOT = Path(__file__).parent.parent
RUN_VAL = ROOT / "validation" / "run_validation.py"
NCTRL = ROOT / "results_comparison" / "native_antibody_control"
MSA_TEST = ROOT / "results_comparison" / "native_binder_msa_test"
OUT = ROOT / "results_comparison" / "native_binder_template_test"

NATIVES = ["native_vhh_pdl1", "native_cablys3_lyso"]


class ChainA(Select):
    def accept_chain(self, ch):
        return ch.id == "A"


def extract_chainA(complex_pdb, out_pdb):
    s = PDBParser(QUIET=True).get_structure("x", complex_pdb)
    io = PDBIO()
    io.set_structure(s)
    io.save(str(out_pdb), ChainA())
    return out_pdb


def rescore(name, gpu, num_samples):
    design_dir = NCTRL / name
    target_a3m = design_dir / "0_protein_hunter_design" / "B_env" / "msa.a3m"
    # antibody framework template = chain A of the boltz-predicted complex
    complex_pdb = sorted(glob.glob(str(design_dir / "high_quality_structures" / "*.pdb")))[0]
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ab_template = out_dir / "antibody_chainA_template.pdb"
    extract_chainA(complex_pdb, ab_template)

    cmd = [
        sys.executable, str(RUN_VAL),
        "--mode", "af3", "--design-model", "boltz",
        "--design-output-dir", str(design_dir),
        "--output-dir", str(out_dir),
        "--device", f"cuda:{gpu}",
        "--msa-mode", str(target_a3m),              # target MSA
        "--binder-template-path", str(ab_template),  # antibody framework template
        "--num-diffusion-samples", str(num_samples),
        "--iptm-threshold", "0.0", "--plddt-threshold", "0.0",
    ]
    print(f"\n{'='*70}\n{name}: af3 with ANTIBODY TEMPLATE + target MSA\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def best_iptm(csv):
    if not Path(csv).exists():
        return np.nan
    df = pd.read_csv(csv)
    return round(float(df["iptm"].max()), 3) if "iptm" in df.columns and len(df) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=0, type=int)
    ap.add_argument("--num_samples", default=5, type=int)
    ap.add_argument("--skip_run", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for name in NATIVES:
            rescore(name, args.gpu, args.num_samples)

    print("\n" + "=" * 70)
    print("Antibody validation setting comparison — af3 native iPTM")
    print("=" * 70)
    rows = []
    for name in NATIVES:
        rows.append({
            "complex": name,
            "single_seq": best_iptm(NCTRL / name / "af3_validation" / "af3_validation_results.csv"),
            "binder_MSA": best_iptm(MSA_TEST / name / "af3_validation" / "af3_validation_results.csv"),
            "binder_template": best_iptm(OUT / name / "af3_validation" / "af3_validation_results.csv"),
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "scripts" / "native_binder_template_test_results.csv", index=False)


if __name__ == "__main__":
    main()
