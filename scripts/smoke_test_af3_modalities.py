"""
Smoke-test af3_ph modalities at minimal settings. Confirms each runs to completion
+ produces a structure. Antibody modalities use --msa-binder (the required setting).
Run UNDER the af3 env + XLA flags:
  AF3_ENV="$(pwd)/.conda/envs/af3"
  CUDA_VISIBLE_DEVICES=0 conda run --prefix "$AF3_ENV" \
     env PATH="${AF3_ENV}/bin:${PATH}" XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
     python scripts/smoke_test_af3_modalities.py --gpu 0
"""
import argparse, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).parent.parent
DESIGN = ROOT / "af3_ph" / "designer.py"
OUT = ROOT / "results_comparison" / "smoke_af3"

PDL1 = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
        "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")
VHH = ("QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
       "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS")
SCFV = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
        "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
        "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
        "PEDFATYYCQQHYTTPPTFGQGTKVEIK")

# name -> args (target MSA = single for speed; antibody adds --msa-binder)
MODALITIES = {
    "denovo_protein": ["--binder-type", "protein", "--protein-seq", PDL1,
                       "--min-protein-length", "60", "--max-protein-length", "70"],
    "vhh_antibody":   ["--binder-type", "antibody", "--binder-sequence", VHH,
                       "--protein-seq", PDL1, "--msa-binder"],
    "scfv_antibody":  ["--binder-type", "antibody", "--binder-sequence", SCFV,
                       "--protein-seq", PDL1, "--msa-binder"],
    "rna_binder":     ["--binder-type", "protein", "--nucleic-seq", "GGCUAGCUAACGUUAGCUAGCCUUUGGCAUAUGCAAGCUUGGCGUAAUCA", "--nucleic-type", "rna",
                       "--min-protein-length", "60", "--max-protein-length", "70"],
    "dna_binder":     ["--binder-type", "protein", "--nucleic-seq", "GGCTAGCTAACGTTAGCTAGCCTTTGGCATATGCAAGCTTGGCGTAATCA", "--nucleic-type", "dna",
                       "--min-protein-length", "60", "--max-protein-length", "70"],
}


def run_modality(name, extra, gpu):
    save = OUT / name
    cmd = [sys.executable, str(DESIGN), "--output-dir", str(save), *extra,
           "--num-designs", "1", "--num-cycles", "1", "--num-mpnn-samples", "1",
           "--validate-with", "none", "--gpu-id", str(gpu)]
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True, cwd=str(ROOT),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=2400)
        produced = list(save.rglob("*.pdb")) + list(save.rglob("*.cif")) if save.exists() else []
        ok = len(produced) > 0
        return ok, round(time.time()-t0, 0), "" if ok else "no structure output"
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode()[-300:] if e.stderr else "nonzero exit"
        return False, round(time.time()-t0, 0), err.replace("\n", " ")[-200:]
    except subprocess.TimeoutExpired:
        return False, 2400, "TIMEOUT"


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
        print(f"{name:18} {'PASS' if ok else 'FAIL':6} {sec:>5.0f}  {note[:60]}", flush=True)
    print("-" * 70)
    print(f"{sum(results.values())}/{len(results)} modalities passed")


if __name__ == "__main__":
    main()
