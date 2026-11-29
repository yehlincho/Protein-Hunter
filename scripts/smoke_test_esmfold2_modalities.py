"""
Smoke-test esmfold2_ph modalities at the shipped settings (2 designs, 4 cycles,
2 MPNN samples, real MSA, validate_with none) — confirms each modality runs to
completion and writes a structure. NOT a quality benchmark.

esmfold2_ph had no smoke test until now, which is why its script-entry bug
(ModuleNotFoundError on direct invocation) went unnoticed.

Usage:
  conda run -n proteinhunter python scripts/smoke_test_esmfold2_modalities.py --gpu 0
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
DESIGN = ROOT / "esmfold2_ph" / "designer.py"
OUT = ROOT / "results_comparison" / "smoke_esmfold2"

PDL1 = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
        "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")
# Dummy short 2nd chain for the multimer case: the first 70 residues of PD-L1.
# Deliberately NOT a real partner protein — the multimer test only has to exercise
# `:`-separated multi-chain target parsing, so a short chain keeps the smoke test fast.
PDL1_SHORT = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL")
VHH = ("QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
       "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS")
SCFV = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
        "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
        "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
        "PEDFATYYCQQHYTTPPTFGQGTKVEIK")

VHH = ("QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
       "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS")
SCFV = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
        "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
        "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
        "PEDFATYYCQQHYTTPPTFGQGTKVEIK")

SCFV = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
        "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
        "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
        "PEDFATYYCQQHYTTPPTFGQGTKVEIK")


MODALITIES = {
    "denovo_protein": ["--binder_type", "protein", "--protein_seqs", PDL1,
                       "--min_protein_length", "60", "--max_protein_length", "70"],
    "vhh_antibody":   ["--binder_type", "antibody", "--seq", VHH, "--protein_seqs", PDL1],
    "scfv_antibody":  ["--binder_type", "antibody", "--seq", SCFV, "--protein_seqs", PDL1],
    "dna_binder":     ["--binder_type", "dna", "--protein_seqs", PDL1],
    "rna_binder":     ["--binder_type", "rna", "--protein_seqs", PDL1],
    "ligand_sam":     ["--binder_type", "protein", "--ligand_ccd", "SAM",
                       "--min_protein_length", "60", "--max_protein_length", "70"],
}


def run_modality(name, extra, gpu):
    save = OUT / name
    cmd = [sys.executable, str(DESIGN), "--name", name, *extra,
           "--num_designs", "2", "--num_cycles", "4", "--num_mpnn_samples", "2",
           "--gpu_id", str(gpu), "--validate_with", "none", "--save_dir", str(save)]
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True, cwd=str(ROOT),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=3600)
        produced = list(save.rglob("*.pdb")) + list(save.rglob("*.cif"))
        ok = len(produced) > 0
        return ok, round(time.time()-t0, 0), "" if ok else "no structure output"
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode()[-300:] if e.stderr else "nonzero exit"
        return False, round(time.time()-t0, 0), err.replace("\n", " ")[-200:]
    except subprocess.TimeoutExpired:
        return False, 3600, "TIMEOUT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated subset")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = [n.strip() for n in a.only.split(",") if n.strip()] or list(MODALITIES)
    print(f"{'modality':18} {'result':6} {'sec':>5}  note")
    print("-" * 70)
    results = {}
    for name in names:
        ok, sec, note = run_modality(name, MODALITIES[name], a.gpu)
        results[name] = ok
        print(f"{name:18} {'PASS' if ok else 'FAIL':6} {sec:>5.0f}  {note[:60]}", flush=True)
    print("-" * 70)
    print(f"{sum(results.values())}/{len(results)} modalities passed")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
