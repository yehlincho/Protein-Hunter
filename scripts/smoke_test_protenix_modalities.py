"""
Smoke-test all protenix_ph modalities at MINIMAL settings (1 design, 1 cycle,
validate_with none) — confirms each modality runs to completion without erroring
and produces output. NOT a quality benchmark.

Mirrors scripts/smoke_test_boltz_modalities.py so every generator backend is
exercised the same way. Protenix-specific: --no_msa is set (an mmseqs MSA search would
dominate a smoke test's runtime) but the diffusion step count is left at Protenix's
production default of 200 -- see --step for why lowering it makes the test vacuous.

Beyond "did it run", this also checks that the metrics protenix writes into the
unified CSV are on the SAME SCALE as the other backends (pLDDT/iPTM in 0-1) —
Protenix's own summary JSON reports top-level pLDDT on 0-100, so a regression in
ProtenixFolder.extract_metrics would silently make every design pass the 0.8
quality thresholds. See --check-scales.

Usage:
  conda run -n proteinhunter python scripts/smoke_test_protenix_modalities.py --gpu 2
"""

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
DESIGN = ROOT / "protenix_ph" / "designer.py"
OUT = ROOT / "results_comparison" / "smoke_protenix"

PDL1 = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
        "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")
# Dummy short 2nd chain for the multimer case: the first 70 residues of PD-L1.
# Deliberately NOT a real partner protein — the multimer test only has to exercise
# `:`-separated multi-chain target parsing, so a short chain keeps the smoke test fast.
PDL1_SHORT = "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
VHH = ("QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
       "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS")
SCFV = ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
        "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
        "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
        "PEDFATYYCQQHYTTPPTFGQGTKVEIK")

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
    "ligand_smiles":  ["--binder_type", "protein", "--ligand_smiles", "CC(=O)Oc1ccccc1C(=O)O",
                       "--min_protein_length", "60", "--max_protein_length", "70"],
}

# Metric -> allowed closed interval. These are the ProteinHunter-wide conventions the
# other backends obey. Two families of column name have to be covered:
#   * summary_all_runs.csv  -> cycle_<N>_iptm / _plddt / _ipsae   (always written)
#   * high_quality_designs.csv -> complex_plddt / binder_plddt / iptm / ptm / ipsae
#     (only written when a design clears the 0.8 thresholds, which a smoke test never does)
# Checking only the latter set silently inspects ZERO values and reports success, so both
# are covered and an empty inspection is treated as a FAILURE, not a pass.
SCALE_RULES = {
    "complex_plddt": (0.0, 1.0),
    "binder_plddt":  (0.0, 1.0),
    "iplddt":        (0.0, 1.0),
    "iptm":          (0.0, 1.0),
    "ptm":           (0.0, 1.0),
    "ipsae":         (0.0, 1.0),
}
# NOTE: i_pae / i_gpde are in ANGSTROMS (typically 0-30), not 0-1 — deliberately absent
# from SCALE_RULES so they are not flagged as out-of-range.
CYCLE_COL = re.compile(r"^cycle_\d+_(iptm|plddt|iplddt|ipsae)$")


def run_modality(name, extra, gpu, step, timeout):
    save = OUT / name
    cmd = [sys.executable, str(DESIGN), "--name", name, *extra,
           "--num_designs", "1", "--num_cycles", "1", "--num_mpnn_samples", "1",
           "--gpu_id", str(gpu), "--protenix_step", str(step), "--no_msa",
           "--validate_with", "none", "--no_contact_filter", "--save_dir", str(save)]
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True, cwd=str(ROOT),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout)
        produced = list(save.rglob("*.pdb")) + list(save.rglob("*.cif"))
        ok = len(produced) > 0
        return ok, round(time.time() - t0, 0), "" if ok else "no structure output"
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode()[-300:] if e.stderr else "nonzero exit"
        return False, round(time.time() - t0, 0), err.replace("\n", " ")[-200:]
    except subprocess.TimeoutExpired:
        return False, timeout, "TIMEOUT"


def check_scales():
    """Assert every metric protenix wrote is on the shared 0-1 scale.

    Returns (n_values_inspected, [problems]). An inspection count of 0 is itself a
    problem — it means the checker matched no columns and would otherwise "pass"
    without having verified anything.
    """
    import pandas as pd
    rows, bad, files = 0, [], 0
    for c in OUT.rglob("*.csv"):
        try:
            df = pd.read_csv(c)
        except Exception:
            continue
        files += 1
        targets = [(col, SCALE_RULES[col]) for col in df.columns if col in SCALE_RULES]
        targets += [(col, (0.0, 1.0)) for col in df.columns if CYCLE_COL.match(col)]
        for col, (lo, hi) in targets:
            v = pd.to_numeric(df[col], errors="coerce").dropna()
            rows += len(v)
            for x in v[(v < lo) | (v > hi)].tolist()[:3]:
                bad.append(f"{c.parent.name}/{c.name}:{col}={x:.4g} outside [{lo},{hi}]")
    if rows == 0:
        bad.append(f"NO metric values inspected across {files} csv file(s) — the scale "
                   f"check matched no columns, so it verified nothing")
    return rows, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=0, type=int)
    ap.add_argument("--only", default="", help="comma-separated subset of modality names")
    ap.add_argument("--step", default=200, type=int,
                    help="Protenix diffusion steps. Default 200 = Protenix's production "
                         "setting, so the smoke test exercises the same path a real run "
                         "does. Do NOT lower it much: below ~50 the structures are poor "
                         "enough that LigandMPNN returns homo-repeats and the shared "
                         "(.)\\1{5} filter skips every sample, so the redesign loop never "
                         "actually runs (boltz has the identical filter).")
    ap.add_argument("--timeout", default=2400, type=int, help="per-modality timeout, seconds")
    ap.add_argument("--check-scales", action="store_true", default=True,
                    help="after the run, assert metrics are on the shared 0-1 scale")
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
        ok, sec, note = run_modality(name, extra, args.gpu, args.step, args.timeout)
        results[name] = ok
        print(f"{name:18} {'PASS' if ok else 'FAIL':6} {sec:>5.0f}  {note[:60]}")

    n_ok = sum(results.values())
    print("-" * 70)
    print(f"{n_ok}/{len(results)} modalities passed")

    if args.check_scales:
        rows, bad = check_scales()
        print(f"\nscale check: {rows} metric values inspected")
        if bad:
            print(f"❌ {len(bad)} out-of-range value(s) — protenix metrics are NOT on the shared 0-1 scale:")
            for b in bad[:10]:
                print("   ", b)
        else:
            print("✅ all metrics within the shared 0-1 scale")
        if bad:
            sys.exit(1)
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
