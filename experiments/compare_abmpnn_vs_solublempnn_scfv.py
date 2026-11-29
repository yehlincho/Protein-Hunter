"""
Compare abmpnn vs soluble_mpnn for scFv CDR redesign success rate.

scFv sourced from germinal (https://github.com/SantiagoMille/germinal), pdbs/scfv.pdb.
Single chain A: VH (0-119) + linker AGGGGSGGGGSGGGGS (120-134) + VL/kappa (135-241).
Both VH and VL CDRs are redesigned simultaneously via binder_type=antibody (auto-detects scFv).
Target: HER2 ECD (trastuzumab binding site).

Usage:
    conda run -n proteinhunter python experiments/compare_abmpnn_vs_solublempnn_scfv.py --gpu 0
    conda run -n proteinhunter python experiments/compare_abmpnn_vs_solublempnn_scfv.py --skip_run
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
BOLTZ_DESIGN = ROOT / "boltz_ph" / "design.py"

# scFv from germinal (https://github.com/SantiagoMille/germinal), pdbs/scfv.pdb
SCFV_SEQ = (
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

# PD-L1 (same target as the anti-PD-L1 VHH). Running the trastuzumab scFv against
# PD-L1 = redesigning its CDRs to a new epitope (framework fixed, CDRs retargeted).
PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)

TARGETS = {"her2": HER2_ECD, "pdl1": PDL1}

MODELS = [
    ("scfv_soluble_mpnn", "soluble_mpnn"),
    ("scfv_abmpnn",       "abmpnn"),
]


def run_design(name, mpnn_model, gpu, num_designs, num_cycles, num_mpnn_samples, output_dir, target_seq):
    cmd = [
        sys.executable, str(BOLTZ_DESIGN),
        "--name",             name,
        "--binder_type",      "antibody",
        "--seq",              SCFV_SEQ,
        "--protein_seqs",     target_seq,
        "--num_designs",      str(num_designs),
        "--num_cycles",       str(num_cycles),
        "--num_mpnn_samples", str(num_mpnn_samples),
        "--mpnn_model",       mpnn_model,
        "--gpu_id",           str(gpu),
        "--save_dir",         str(output_dir / name),
        "--msa_mode",         "single",
        "--temperature",      "0.1",
    ]
    print(f"\n{'='*70}")
    print(f"Running scFv  model={mpnn_model}  designs={num_designs}  cycles={num_cycles}")
    print(f"Output: {output_dir / name}")
    print(f"{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def parse_results(output_dir, name, num_designs, num_mpnn_samples):
    run_dir = output_dir / name
    hq_csv  = run_dir / "high_quality_designs.csv"
    if not hq_csv.exists():
        print(f"  No results at {hq_csv}")
        return None

    hq = pd.read_csv(hq_csv)
    passing = len(hq)
    total   = num_designs * num_mpnn_samples

    r = {
        "model":           name.replace("scfv_", ""),
        "passing":         passing,
        "total":           total,
        "success_rate_%":  round(passing / total * 100, 1) if total else 0,
    }
    for col, key in [("iptm", "mean_iptm"), ("iptm", "max_iptm"),
                     ("ipsae", "mean_ipsae"), ("ipsae", "max_ipsae"),
                     ("binder_plddt", "mean_plddt")]:
        if col in hq.columns and passing > 0:
            r[key] = round((hq[col].max() if "max" in key else hq[col].mean()), 3)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",              default=0, type=int)
    ap.add_argument("--num_designs",      default=10, type=int)
    ap.add_argument("--num_cycles",       default=5,  type=int)
    ap.add_argument("--num_mpnn_samples", default=2,  type=int)
    ap.add_argument("--target",           default="her2", choices=["her2", "pdl1"],
                    help="Target for the scFv. her2 = native trastuzumab epitope; "
                         "pdl1 = CDR-retarget to the VHH's target.")
    ap.add_argument("--output_dir",       default=None)
    ap.add_argument("--skip_run",         action="store_true")
    args = ap.parse_args()

    target_seq = TARGETS[args.target]
    if args.output_dir:
        out = Path(args.output_dir)
    elif args.target == "her2":
        out = ROOT / "results_comparison" / "abmpnn_vs_solublempnn_scfv"   # original path
    else:
        out = ROOT / "results_comparison" / f"abmpnn_vs_solublempnn_scfv_{args.target}"
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for name, mpnn_model in MODELS:
            run_design(name, mpnn_model, args.gpu, args.num_designs,
                       args.num_cycles, args.num_mpnn_samples, out, target_seq)

    print("\n" + "="*70)
    print("RESULTS — scFv (VH+VL CDR redesign)")
    print("="*70)

    rows = [r for name, _ in MODELS
            if (r := parse_results(out, name, args.num_designs, args.num_mpnn_samples))]

    if not rows:
        print("No results yet.")
        return

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    if len(df) == 2:
        delta  = df.iloc[1]["success_rate_%"] - df.iloc[0]["success_rate_%"]
        winner = "abmpnn" if delta > 0 else "soluble_mpnn"
        print(f"\nabmpnn vs soluble_mpnn success rate: {delta:+.1f}%  →  {winner} wins")
        if "mean_iptm" in df.columns:
            print(f"mean iPTM delta:  {df.iloc[1]['mean_iptm'] - df.iloc[0]['mean_iptm']:+.3f}")
        if "mean_ipsae" in df.columns:
            print(f"mean iPSAE delta: {df.iloc[1]['mean_ipsae'] - df.iloc[0]['mean_ipsae']:+.3f}")

    out_csv = ROOT / "scripts" / "abmpnn_vs_solublempnn_scfv_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
