"""
Decisive control: is boltz's antibody iPTM overfitted, or is af3 a bad antibody evaluator?

Scores NATIVE (real, experimentally-validated) antibody–antigen complexes with the
SAME pipeline used for designs: boltz folds/scores the native complex (--cdr_percent_X 0
keeps all CDRs native, redesigns nothing), and the built-in af3 validation scores the
same native complex with af3.

Interpretation:
  - native af3 iPTM HIGH (like boltz)  → af3 CAN score antibodies → low DESIGN scores
    mean the designs are genuinely weak = boltz iPTM is overfitted/overconfident.
  - native af3 iPTM LOW (unlike boltz) → af3 systematically under-scores antibody
    interfaces = af3 is a poor evaluator; design failures are false negatives.

Native complexes (real binders):
  VHH  = anti-PD-L1 nanobody + PD-L1
  scFv = trastuzumab (1N8Z) + HER2

Usage:
  conda run -n proteinhunter python experiments/native_antibody_control.py --gpu 0
  conda run -n proteinhunter python experiments/native_antibody_control.py --skip_run
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from multitarget_defs import VHH, SCFV, PDL1

BOLTZ_DESIGN = ROOT / "boltz_ph" / "design.py"
OUT = ROOT / "results_comparison" / "native_antibody_control"

# HER2 (1N8Z chain C) — trastuzumab's real target
HER2 = (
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

# Additional REAL nanobody–antigen complexes (native sequences from PDB)
# 1MEL: cAb-Lys3 camelid VHH + hen egg lysozyme
CABLYS3 = ("DVQLQASGGGSVQAGGSLRLSCAASGYTIGPYCMGWFRQAPGKEREGVAAINMGGGITYYADSVKGRFTIS"
           "QDNAKNTVYLLMNSLEPEDTAIYYCAADSTIYASYYECGHGLSTGGYGYDSWGQGTQVTVSS")
LYSOZYME = ("KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPG"
            "SRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL")
# 4GRW: nanobody 124C4 + IL-12 beta subunit
NB124C4 = ("EVQLVESGGGLVQPGGSLRLSCAASGFTLDDYAIAWFRQAPGKEREGVSGIDSGDGSAYYADSVKGRFTIS"
           "SDNAKNTVYLQMNSLRPEDTAVYYCARVRTGWGLNAPDYAMDYWGKGTLVTVSS")
IL12B = ("MCHQQLVISWFSLVFLASPLVAIWELKKDVYVVELDWYPDAPGEMVVLTCDTPEEDGITWTLDQSSEVLGSGK"
         "TLTIQVKEFGDAGQYTCHKGGEVLSHSLLLLHKKEDGIWSTDILKDQKEPKNKTFLRCEAKNYSGRFTCWWLT"
         "TISTDLTFSVKSSRGSSDPQGVTCGAATLSAERVRGDNKEYEYSVECQEDSACPAAEESLPIEVMVDAVHKLK"
         "YENYTSSFFIRDIIKPDPPKNLQLKPLKNSRQVEVSWEYPDTWSTPHSYFSLTFCVQVQGKSKREKKDRVFTD"
         "KTSATVICRKNASISVRAQDRYYSSSWSEWASVPCS")

# (name, native antibody seq, target seq)
NATIVES = [
    ("native_vhh_pdl1",      VHH,     PDL1),
    ("native_scfv_her2",     SCFV,    HER2),
    ("native_cablys3_lyso",  CABLYS3, LYSOZYME),
    ("native_nb124c4_il12",  NB124C4, IL12B),
]


def run_native(name, ab_seq, target, gpu, num_designs, validator="af3", val_threshold=0.0):
    save = OUT / (name if validator == "af3" else f"{name}_{validator}")
    cmd = [
        sys.executable, str(BOLTZ_DESIGN),
        "--name",             name,
        "--binder_type",      "antibody",
        "--seq",              ab_seq,
        "--protein_seqs",     target,
        "--mpnn_model",       "soluble_mpnn",
        "--mpnn_seed",        "111",
        "--cdr_percent_X",    "0",       # keep ALL CDRs native → fold/score the real complex
        "--num_designs",      str(num_designs),
        "--num_cycles",       "1",
        "--num_mpnn_samples", "1",
        "--gpu_id",           str(gpu),
        "--save_dir",         str(save),
        "--msa_mode",         "mmseqs",
        "--temperature",      "0.1",
        "--validate_with",    validator,
        "--high_iptm_threshold", str(val_threshold),   # 0 → validate ALL natives regardless of boltz gate
    ]
    print(f"\n{'='*70}\nNATIVE {name}  (GPU {gpu})\n{'='*70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def parse():
    rows = []
    for name, _, _ in NATIVES:
        d = OUT / name
        summ = d / "summary_all_runs.csv"
        val = d / "af3_validation" / "af3_validation_results.csv"
        boltz_iptm = af3_iptm = np.nan
        if summ.exists():
            s = pd.read_csv(summ)
            cyc = [c for c in s.columns if c.startswith("cycle_") and c.endswith("_iptm")]
            if cyc:
                boltz_iptm = np.nanmax(s[cyc].values)
        if val.exists():
            v = pd.read_csv(val)
            if "iptm" in v.columns and len(v):
                af3_iptm = v["iptm"].max()
        rows.append({"complex": name,
                     "boltz_native_iptm": round(boltz_iptm, 3) if not np.isnan(boltz_iptm) else None,
                     "af3_native_iptm": round(af3_iptm, 3) if not np.isnan(af3_iptm) else None})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=0, type=int)
    ap.add_argument("--num_designs", default=3, type=int)
    ap.add_argument("--validator", default="af3", choices=["af3", "chai", "boltz"])
    ap.add_argument("--val_threshold", default=0.0, type=float)
    ap.add_argument("--skip_run", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for name, ab, tgt in NATIVES:
            save = OUT / (name if args.validator == "af3" else f"{name}_{args.validator}")
            vdir = f"{args.validator}_validation"
            if (save / vdir / f"{args.validator}_validation_results.csv").exists():
                print(f"[skip] {name} already validated with {args.validator}")
                continue
            run_native(name, ab, tgt, args.gpu, args.num_designs, args.validator, args.val_threshold)

    df = parse()
    print("\n" + "=" * 70)
    print("NATIVE antibody control — boltz vs af3 iPTM on REAL complexes")
    print("=" * 70)
    print(df.to_string(index=False))
    print("\nIf af3_native_iptm is HIGH → af3 can score antibodies → designs failing af3 = boltz overfit.")
    print("If af3_native_iptm is LOW  → af3 under-scores antibodies → design failures = false negatives.")
    df.to_csv(ROOT / "scripts" / "native_antibody_control_results.csv", index=False)


if __name__ == "__main__":
    main()
