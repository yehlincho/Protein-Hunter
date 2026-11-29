"""
Smoke-test all boltz_ph modalities at the shipped defaults (2 designs, 4 cycles,
validate_with none) — confirms each modality runs to completion without erroring.
Settings are 2 designs x 4 cycles x 2 MPNN samples with a real MSA, i.e. the
shipped defaults rather than a 1x1x1 minimum, so a modality that only breaks on
multi-sample or multi-cycle paths is actually exercised.
and produces output. NOT a quality benchmark — 2 designs cannot establish yield.

Usage:
  conda run -n proteinhunter python scripts/smoke_test_boltz_modalities.py --gpu 0
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
DESIGN = ROOT / "boltz_ph" / "design.py"
OUT = ROOT / "results_comparison" / "smoke_boltz"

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

# name -> modality-specific args (common args added below)
MODALITIES = {
    "denovo_protein": ["--binder_type", "protein", "--protein_seqs", PDL1,
                       "--min_protein_length", "60", "--max_protein_length", "70"],
    "vhh_antibody":   ["--binder_type", "antibody", "--seq", VHH, "--protein_seqs", PDL1],
    "scfv_antibody":  ["--binder_type", "antibody", "--seq", SCFV, "--protein_seqs", PDL1],
    # two-chain target = PD-L1 : PD-L1(1-70) fragment
    "multimer":       ["--binder_type", "protein", "--protein_seqs", f"{PDL1}:{PDL1_SHORT}",
                       "--min_protein_length", "60", "--max_protein_length", "70"],
    "rna_binder":     ["--binder_type", "protein", "--nucleic_seq", "AGAGAGA", "--nucleic_type", "rna",
                       "--min_protein_length", "60", "--max_protein_length", "70"],
    "dna_binder":     ["--binder_type", "protein", "--nucleic_seq", "AGAGAGA", "--nucleic_type", "dna",
                       "--min_protein_length", "60", "--max_protein_length", "70"],
    "ligand_sam":     ["--binder_type", "protein", "--ligand_ccd", "SAM",
                       "--min_protein_length", "60", "--max_protein_length", "70"],
    "cyclic_peptide": ["--binder_type", "protein", "--cyclic", "--protein_seqs", PDL1,
                       "--min_protein_length", "10", "--max_protein_length", "16"],
}


def run_modality(name, extra, gpu):
    save = OUT / name
    cmd = [sys.executable, str(DESIGN), "--name", name, *extra,
           "--num_designs", "2", "--num_cycles", "4", "--num_mpnn_samples", "2",
           "--gpu_id", str(gpu), "--msa_mode", "mmseqs", "--validate_with", "none",
           "--no_contact_filter", "--save_dir", str(save)]
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True, cwd=str(ROOT),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
        # verify some structure was produced
        produced = list(save.rglob("*.pdb")) + list(save.rglob("*.cif"))
        ok = len(produced) > 0
        return ok, round(time.time()-t0, 0), "" if ok else "no structure output"
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode()[-300:] if e.stderr else "nonzero exit"
        return False, round(time.time()-t0, 0), err.replace("\n", " ")[-200:]
    except subprocess.TimeoutExpired:
        return False, 1800, "TIMEOUT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=0, type=int)
    ap.add_argument("--only", default="", help="comma-separated subset of modality names")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    mods = MODALITIES
    if args.only:
        want = set(args.only.split(","))
        mods = {k: v for k, v in MODALITIES.items() if k in want}

    print(f"{'modality':18} {'result':6} {'sec':>5}  note")
    print("-" * 70)
    results = {}
    for name, extra in mods.items():
        ok, sec, note = run_modality(name, extra, args.gpu)
        results[name] = ok
        print(f"{name:18} {'PASS' if ok else 'FAIL':6} {sec:>5.0f}  {note[:60]}")

    n_ok = sum(results.values())
    print("-" * 70)
    print(f"{n_ok}/{len(results)} modalities passed")


if __name__ == "__main__":
    main()
