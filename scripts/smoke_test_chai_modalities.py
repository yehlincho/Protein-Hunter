"""
Smoke-test chai_ph modalities at minimal settings (n_trials 1, n_cycles 1,
validate_with none). Confirms each runs to completion + produces a structure.
Usage: conda run -n proteinhunter python scripts/smoke_test_chai_modalities.py --gpu 0
"""
import argparse, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).parent.parent
DESIGN = ROOT / "chai_ph" / "design.py"
OUT = ROOT / "results_comparison" / "smoke_chai"

PDL1 = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
        "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")
VHH = ("QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
       "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS")
SCFV = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
        "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
        "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
        "PEDFATYYCQQHYTTPPTFGQGTKVEIK")
LIGAND = "O=C(NCc1cocn1)c1cnn(C)c1C(=O)Nc1ccn2cc(nc2n1)c1ccccc1"

MODALITIES = {
    "denovo_protein": ["--target_seq", PDL1, "--percent_X", "80",
                       "--min_protein_length", "60", "--max_protein_length", "70"],
    "vhh_antibody":   ["--binder_type", "antibody", "--seq", VHH, "--target_seq", PDL1],
    "scfv_antibody":  ["--binder_type", "antibody", "--seq", SCFV, "--target_seq", PDL1],
    "cyclic_peptide": ["--target_seq", PDL1, "--cyclic", "--percent_X", "80",
                       "--min_protein_length", "10", "--max_protein_length", "16"],
    "ligand_binder":  ["--target_seq", LIGAND, "--percent_X", "0",
                       "--min_protein_length", "60", "--max_protein_length", "70"],
}


def run_modality(name, extra, gpu):
    save = ROOT / "results_chai" / name   # chai auto-saves here (no --save_dir arg)
    cmd = [sys.executable, str(DESIGN), "--jobname", name, *extra,
           "--n_trials", "1", "--n_cycles", "1", "--n_recycles", "1", "--n_diff_steps", "100",
           "--gpu_id", str(gpu), "--validate_with", "none"]
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True, cwd=str(ROOT),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
        produced = list(save.rglob("*.pdb")) + list(save.rglob("*.cif")) if save.exists() else []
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
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mods = MODALITIES if not args.only else {k: v for k, v in MODALITIES.items() if k in args.only.split(",")}
    print(f"{'modality':18} {'result':6} {'sec':>5}  note")
    print("-" * 70)
    results = {}
    for name, extra in mods.items():
        ok, sec, note = run_modality(name, extra, args.gpu)
        results[name] = ok
        print(f"{name:18} {'PASS' if ok else 'FAIL':6} {sec:>5.0f}  {note[:60]}")
    print("-" * 70)
    print(f"{sum(results.values())}/{len(results)} modalities passed")


if __name__ == "__main__":
    main()
