"""
Compare abmpnn vs soluble_mpnn for antibody CDR redesign in af3_ph,
for both VHH (single-domain nanobody) and scFv (VH-linker-VL).

VHH sequence + PD-L1 target (same as the boltz_ph comparison).
scFv sequence from germinal (https://github.com/SantiagoMille/germinal), pdbs/scfv.pdb
+ HER2 ECD target. binder_type=antibody auto-detects VHH vs scFv.

Design-time AF3 metrics (iptm / ipsae / plddt) are used for the success rate;
validation is skipped (--validate-with none) to keep runs fast.

MUST run under the af3 conda env with XLA flags, e.g.:
  AF3_ENV="$(pwd)/.conda/envs/af3"
  CUDA_VISIBLE_DEVICES=1 conda run --prefix "$AF3_ENV" \
      env PATH="${AF3_ENV}/bin:${PATH}" \
          XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
      python experiments/compare_abmpnn_vs_solublempnn_af3.py --gpu 1

Parse-only:
  ... python experiments/compare_abmpnn_vs_solublempnn_af3.py --skip_run
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
DESIGNER = ROOT / "af3_ph" / "designer.py"

# ── VHH (single domain) + PD-L1 target ──────────────────────────────────────────
PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)
VHH = (
    "QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
    "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS"
)

# ── scFv (VH-linker-VL) from germinal + HER2 ECD target ─────────────────────────
SCFV = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
    "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
    "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
    "PEDFATYYCQQHYTTPPTFGQGTKVEIK"
)
# Real trastuzumab target: HER2/erbB-2 ECD, chain C of PDB 1N8Z
# (the germinal scFv matches 1N8Z heavy+light chains exactly — it IS trastuzumab)
HER2_ECD = (
    "TQVCTGTDMKLRLPASPETHLDMLRHLYQGCQVVQGNLELTYLPTNASLSFLQDIQEVQGYVLIAHNQVRQVP"
    "LQRLRIVRGTQLFEDNYALAVLDNGDPLNNTTPVTGASPGGLRELQLRSLTEILKGGVLIQRNPQLCYQDTIL"
    "WKDIFHKNNQLALTLIDTNRSRACHPCSPMCKGSRCWGESSEDCQSLTRTVCAGGCARCKGPLPTDCCHEQCA"
    "AGCTGPKHSDCLACLHFNHSGICELHCPALVTYNTDTFESMPNPEGRYTFGASCVTACPYNYLSTDVGSCTLV"
    "CPLHNQEVTAEDGTQRCEKCSKPCARVCYGLGMEHLREVRAVTSANIQEFAGCKKIFGSLAFLPESFDGDPAS"
    "NTAPLQPEQLQVFETLEEITGYLYISAWPDSLPDLSVFQNLQVIRGRILHNGAYSLTLQGLGISWLGLRSLRE"
    "LGSGLALIHHNTHLCFVHTVPWDQLFRNPHQALLHTANRPEDECVGEGLACHQLCARGHCWGPGPTQCVNCSQ"
    "FLRGQECVEECRVLQGLPREYVNARHCLPCHPECQPQNGSVTCFGPEADQCVACAHYKDPPFCVARCPSGVKP"
    "DLSYMPIWKFPDEEGACQPCPIN"
)

TARGETS = {"pdl1": PDL1, "her2": HER2_ECD}


def build_runs(formats, scfv_target):
    """(name, binder_seq, target_seq, mpnn_model) for the requested formats."""
    runs = []
    if "vhh" in formats:
        runs += [("vhh_soluble_mpnn", VHH, PDL1, "soluble_mpnn"),
                 ("vhh_abmpnn",       VHH, PDL1, "abmpnn")]
    if "scfv" in formats:
        tgt = TARGETS[scfv_target]
        runs += [("scfv_soluble_mpnn", SCFV, tgt, "soluble_mpnn"),
                 ("scfv_abmpnn",       SCFV, tgt, "abmpnn")]
    return runs


def run_design(name, binder_seq, target_seq, mpnn_model, gpu, num_designs, num_cycles, num_mpnn_samples, out):
    cmd = [
        sys.executable, str(DESIGNER),
        "--output-dir",          str(out / name),
        "--binder-type",         "antibody",
        "--binder-sequence",     binder_seq,
        "--protein-seq",         target_seq,
        "--protein-msa",         "mmseqs",   # real target MSA — af3 is heavily MSA-dependent
        "--mpnn-type",           mpnn_model,
        "--num-designs",         str(num_designs),
        "--num-cycles",          str(num_cycles),
        "--num-mpnn-samples",    str(num_mpnn_samples),
        "--high-iptm-threshold", "0.7",
        "--validate-with",       "none",
        "--gpu-id",              str(gpu),
    ]
    print(f"\n{'='*70}\nAF3  {name}  model={mpnn_model}\nOutput: {out / name}\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def parse_results(out, name, num_designs, num_mpnn_samples):
    hq_csv = out / name / "high_quality_designs.csv"
    if not hq_csv.exists():
        print(f"  No results at {hq_csv}")
        return None
    hq = pd.read_csv(hq_csv)
    passing = len(hq)
    total = num_designs * num_mpnn_samples
    fmt = name.split("_", 1)[0]          # vhh / scfv
    model = "abmpnn" if "abmpnn" in name else "soluble_mpnn"
    r = {"format": fmt, "model": model, "passing": passing, "total": total,
         "success_rate_%": round(passing / total * 100, 1) if total else 0}
    for col in ("iptm", "ipsae_min", "ipsae", "plddt", "binder_plddt"):
        if col in hq.columns and passing > 0:
            r[f"mean_{col}"] = round(hq[col].mean(), 3)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",              default=1, type=int)
    ap.add_argument("--num_designs",      default=5, type=int)
    ap.add_argument("--num_cycles",       default=4, type=int)
    ap.add_argument("--num_mpnn_samples", default=2, type=int)
    ap.add_argument("--formats",          default="vhh,scfv",
                    help="Comma-separated formats to run: vhh, scfv")
    ap.add_argument("--scfv_target",      default="her2", choices=["her2", "pdl1"],
                    help="Target for scFv runs. her2 = native trastuzumab epitope; "
                         "pdl1 = CDR-retarget to the VHH's target.")
    ap.add_argument("--output_dir",       default=str(ROOT / "results_comparison" / "af3_abmpnn_vs_solublempnn"))
    ap.add_argument("--skip_run",         action="store_true")
    args = ap.parse_args()

    formats = [f.strip() for f in args.formats.split(",")]
    RUNS = build_runs(formats, args.scfv_target)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for name, bseq, tseq, model in RUNS:
            run_design(name, bseq, tseq, model, args.gpu,
                       args.num_designs, args.num_cycles, args.num_mpnn_samples, out)

    print("\n" + "="*70)
    print("RESULTS — AF3 antibody CDR redesign (VHH + scFv)")
    print("="*70)

    rows = [r for name, *_ in RUNS
            if (r := parse_results(out, name, args.num_designs, args.num_mpnn_samples))]
    if not rows:
        print("No results yet.")
        return

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    for fmt in ("vhh", "scfv"):
        sub = df[df["format"] == fmt]
        if len(sub) == 2:
            sol = sub[sub["model"] == "soluble_mpnn"].iloc[0]
            ab  = sub[sub["model"] == "abmpnn"].iloc[0]
            delta = ab["success_rate_%"] - sol["success_rate_%"]
            winner = "abmpnn" if delta > 0 else "soluble_mpnn"
            print(f"\n[{fmt.upper()}] abmpnn vs soluble_mpnn success rate: {delta:+.1f}%  →  {winner} wins")
            if "mean_iptm" in sub.columns:
                print(f"[{fmt.upper()}] mean iPTM delta: {ab['mean_iptm'] - sol['mean_iptm']:+.3f}")

    out_csv = ROOT / "scripts" / "abmpnn_vs_solublempnn_af3_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
