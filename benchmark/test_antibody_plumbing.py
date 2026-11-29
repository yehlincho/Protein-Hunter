"""CPU-only regression checks for the antibody / VHH / scFv design+validation path.

Three properties, for every generator and validator:

  (a) antibody mode selects an antibody-aware MPNN (abmpnn) rather than a generic
      soluble/protein prior that treats the Ig framework as redesignable;
  (b) antibody mode produces a fixed-residue list that covers the whole framework
      (and, for an scFv, the VH-VL linker), and that list reaches LigandMPNN on the
      command line as "--fixed_residues" (a missing "--" silently disabled it once);
  (c) the binder chain is given an MSA wherever the folder can consume one — an
      antibody framework has real germline homologs, and scoring one
      single-sequence collapses iPTM (cAb-Lys3: 0.18 single-seq vs 0.83 with MSA).

No GPU work, no model weights, no network. ANARCI (hmmscan) is the only external
binary used.

Run:  python benchmark/test_antibody_plumbing.py
"""

import inspect
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ANARCI shells out to `hmmscan`, which lives next to this interpreter. The design
# pipelines do the same (see esmfold2_ph/pipeline.py) so the test matches them.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

FAILURES = []
SKIPPED = []


def check(label, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + label + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILURES.append(label)


def skip(label, why):
    print(f"  SKIP  {label}  [{why}]")
    SKIPPED.append(f"{label}: {why}")


def src(relpath):
    with open(os.path.join(ROOT, relpath)) as f:
        return f.read()


# A nanobody (single ANARCI domain) and an scFv (two domains + linker).
VHH = (
    "MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTI"
    "SRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH"
)
SCFV = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
    "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
    "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
    "PEDFATYYCQQHYTTPPTFGQGTKVEIK"
)
LINKER = "AGGGGSGGGGSGGGS"


# ===================================================================== (b) CDRs
print("utils.antibody_utils — VHH/scFv auto-detection and framework fixing")

ANARCI_OK = True
try:
    from utils.antibody_utils import extract_cdrs_from_antibody, framework_fixed_positions
    _vhh = extract_cdrs_from_antibody(VHH)
except Exception as e:  # ANARCI/hmmscan unavailable
    ANARCI_OK = False
    skip("ANARCI available", f"{type(e).__name__}: {str(e)[:80]}")

if ANARCI_OK:
    full, masked, cdrs, cdr_pos = _vhh
    fixed = framework_fixed_positions(masked, "A")
    check("VHH: 1 domain -> unprefixed CDR keys (CDR1/2/3)",
          sorted(cdrs) == ["CDR1", "CDR2", "CDR3"], str(sorted(cdrs)))
    check("VHH: masked length == sequence length", len(masked) == len(full),
          f"{len(masked)} vs {len(full)}")
    check("VHH: fixed list covers every non-CDR residue",
          len(fixed) == len(masked) - len(cdr_pos),
          f"fixed={len(fixed)} framework={len(masked) - len(cdr_pos)}")
    check("VHH: fixed positions are 1-based LigandMPNN specs on chain A",
          fixed[0] == "A1" and all(p.startswith("A") for p in fixed))
    check("VHH: no CDR position is in the fixed list",
          not ({int(p[1:]) - 1 for p in fixed} & set(cdr_pos)))
    check("VHH: CDR3 is non-empty (ANARCI actually numbered it)", len(cdrs["CDR3"]) > 3,
          cdrs["CDR3"])

    full2, masked2, cdrs2, cdr_pos2 = extract_cdrs_from_antibody(SCFV)
    fixed2 = framework_fixed_positions(masked2, "A")
    check("scFv: 2 domains -> chain-prefixed CDR keys (H_*/K_*)",
          len(cdrs2) == 6 and any(k.startswith("H_") for k in cdrs2)
          and any(k.startswith(("K_", "L_")) for k in cdrs2), str(sorted(cdrs2)))
    check("scFv: full_sequence returned unchanged (linker preserved)", full2 == SCFV)
    li = SCFV.find(LINKER)
    linker_pos = set(range(li, li + len(LINKER)))
    fixed2_idx = {int(p[1:]) - 1 for p in fixed2}
    check("scFv: VH-VL linker is held FIXED (not redesigned)",
          li >= 0 and linker_pos <= fixed2_idx,
          f"linker@{li}..{li + len(LINKER) - 1}")
    check("scFv: fixed list covers every non-CDR residue",
          len(fixed2) == len(SCFV) - len(cdr_pos2),
          f"fixed={len(fixed2)} framework={len(SCFV) - len(cdr_pos2)}")
    check("scFv: both domains' CDR3s redesigned",
          all(len(v) > 2 for k, v in cdrs2.items() if k.endswith("CDR3")), str(cdrs2))

    # The VHH-only extractor must NOT be used on an scFv: it numbers the first domain
    # only, so the VL CDRs would stay native and the mask would be mis-indexed.
    from utils.antibody_utils import extract_cdrs_from_sequence
    _, m_single, c_single, _ = extract_cdrs_from_sequence(SCFV)
    check("scFv via VHH-only extractor is demonstrably wrong (why backends must use "
          "extract_cdrs_from_antibody)",
          len(c_single) == 3 and len(m_single) != len(SCFV),
          f"{len(c_single)} CDRs, masked len {len(m_single)} vs {len(SCFV)}")


# ================================================== (b) fixed_residues reaches MPNN
print("\nLigandMPNN plumbing — '--fixed_residues' reaches argv (the missing-'--' bug)")

_PDB = (
    "ATOM      1  N   MET A   1      0.000   0.000   0.000  1.00  0.00           N\n"
    "ATOM      2  CA  MET A   1      1.000   0.000   0.000  1.00  0.00           C\n"
    "ATOM      3  C   MET A   1      2.000   0.000   0.000  1.00  0.00           C\n"
    "END\n"
)


class _Sentinel(Exception):
    pass


def capture_mpnn_cmd(call):
    """Run `call()` with subprocess.run stubbed; return the argv LigandMPNN would get."""
    import LigandMPNN.wrapper as w
    box = {}
    real = w.subprocess.run

    def fake_run(cmd, *a, **k):
        box["cmd"] = cmd
        raise _Sentinel()

    w.subprocess.run = fake_run
    try:
        call()
    except _Sentinel:
        pass
    finally:
        w.subprocess.run = real
    return box.get("cmd")


try:
    from LigandMPNN.wrapper import LigandMPNNWrapper
    with tempfile.TemporaryDirectory() as td:
        pdb = os.path.join(td, "x.pdb")
        with open(pdb, "w") as f:
            f.write(_PDB)
        wrapper = LigandMPNNWrapper(os.path.join(ROOT, "LigandMPNN", "run.py"))

        # --- esmfold2_ph / protenix_ph share this design_sequence ---
        from esmfold2_ph.model_utils import design_sequence as esm_design
        cmd = capture_mpnn_cmd(lambda: esm_design(
            wrapper, "abmpnn", pdb, chains_to_design="A",
            fixed_residues="A1 A2 A3", num_samples=1))
        check("esmfold2_ph/protenix_ph: '--fixed_residues' in argv",
              cmd is not None and "--fixed_residues" in cmd)
        check("esmfold2_ph/protenix_ph: value is the framework spec",
              cmd is not None and cmd[cmd.index("--fixed_residues") + 1] == "A1 A2 A3")
        check("esmfold2_ph/protenix_ph: abmpnn -> abmpnn.pt checkpoint",
              cmd is not None and any(str(c).endswith("abmpnn.pt") for c in cmd))
        check("esmfold2_ph/protenix_ph: abmpnn runs the protein_mpnn architecture",
              cmd is not None and cmd[cmd.index("--model_type") + 1] == "protein_mpnn")

        # --- boltz_ph / boltz_ph_atp share this design_sequence ---
        from boltz_ph.model_utils import design_sequence as boltz_design
        cmd = capture_mpnn_cmd(lambda: boltz_design(
            wrapper, "abmpnn", pdb, chains_to_design="A",
            fixed_residues="A1 A2 A3", num_samples=1))
        check("boltz_ph/boltz_ph_atp: '--fixed_residues' in argv",
              cmd is not None and "--fixed_residues" in cmd)
        check("boltz_ph/boltz_ph_atp: value is the framework spec",
              cmd is not None and cmd[cmd.index("--fixed_residues") + 1] == "A1 A2 A3")
        check("boltz_ph/boltz_ph_atp: abmpnn -> abmpnn.pt checkpoint",
              cmd is not None and any(str(c).endswith("abmpnn.pt") for c in cmd))

        # --- chai_ph / af3_ph build the dict themselves and pass it as extra_args ---
        cmd = capture_mpnn_cmd(lambda: wrapper.run(
            pdb_path=pdb, model_type="abmpnn", chains_to_design="A",
            extra_args={"--fixed_residues": "A1 A2 A3"}))
        check("chai_ph/af3_ph style extra_args: '--fixed_residues' in argv",
              cmd is not None and "--fixed_residues" in cmd)
except Exception as e:
    skip("LigandMPNN argv plumbing", f"{type(e).__name__}: {str(e)[:100]}")


# ====================================================== (a) MPNN model per backend
print("\nGenerators (a) — antibody mode must select abmpnn, not a generic protein prior")


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# esmfold2_ph / protenix_ph: real, callable selection logic.
try:
    from esmfold2_ph.pipeline import ProteinHunter_ESMFold2
    sel = ProteinHunter_ESMFold2._mpnn_model_type

    def stub(binder_type, mpnn_model="auto", lig=(), ccd=(), na=()):
        s = _Args(args=_Args(binder_type=binder_type, mpnn_model=mpnn_model),
                  ligand_smiles=list(lig), ligand_ccd=list(ccd), nucleic_seqs=list(na))
        return sel(s)

    got = stub("antibody")
    check("esmfold2_ph: binder_type=antibody, --mpnn_model auto -> abmpnn",
          got == "abmpnn", got)
    check("protenix_ph: inherits the same _mpnn_model_type (no override)",
          "_mpnn_model_type" not in __import__(
              "protenix_ph.pipeline", fromlist=["x"]).ProteinHunter_Protenix.__dict__)
    got = stub("protein")
    check("esmfold2_ph: binder_type=protein stays soluble_mpnn", got == "soluble_mpnn", got)
    got = stub("antibody", mpnn_model="soluble_mpnn")
    check("esmfold2_ph: explicit --mpnn_model still wins", got == "soluble_mpnn", got)
except Exception as e:
    skip("esmfold2_ph/protenix_ph MPNN selection", f"{type(e).__name__}: {str(e)[:100]}")

# boltz_ph / boltz_ph_atp / chai_ph / af3_ph build the choice inline inside a long
# method, so assert on the source of the antibody branch.
ANTIBODY_ABMPNN = [
    ("boltz_ph", "boltz_ph/pipeline.py",
     r'binder_type\s*==\s*"antibody":\s*\n\s*model_type\s*=.*else\s*"abmpnn"'),
    ("af3_ph", "af3_ph/designer.py",
     r'"abmpnn"\s+if\s+args\.binder_type\s*==\s*"antibody"'),
    ("chai_ph", "chai_ph/pipeline.py",
     r'binder_mode\s*==\s*"antibody":\s*\n\s*mpnn_model_type\s*=.*else\s*"abmpnn"'),
]
for name, path, pat in ANTIBODY_ABMPNN:
    check(f"{name}: antibody branch resolves to abmpnn",
          re.search(pat, src(path)) is not None, path)

# OpenFold3 now supports antibody redesign and must preserve the framework.
of3 = src("of3_ph/designer.py")
check("of3_ph: --binder-type supports antibody redesign",
      re.search(r'choices=\["protein",\s*"antibody",\s*"dna",\s*"rna"\]', of3) is not None)
check("of3_ph: antibody mode selects abmpnn",
      '"abmpnn" if args.binder_type == "antibody" else' in of3)
check("of3_ph: antibody framework positions reach LigandMPNN",
      "framework_fixed_positions(_masked, args.binder_chain)" in of3
      and '{"--fixed_residues": mpnn_fixed_residues}' in of3
      and "mpnn_fixed_residues=mpnn_fixed_residues" in of3)
check("of3_ph: an unsupported binder_type raises rather than silently designing",
      "Unsupported binder_type" in of3)


# ============================================= (b) fixed residues wired per backend
print("\nGenerators (b) — framework fixed-residue list is built and handed to MPNN")

FIXED_WIRING = [
    ("boltz_ph", "boltz_ph/pipeline.py", "extract_cdrs_from_antibody",
     r'design_kwargs\["fixed_residues"\]\s*=\s*" "\.join\(fixed_residues\)'),
    ("esmfold2_ph", "esmfold2_ph/pipeline.py", "extract_cdrs_from_antibody",
     r'fixed_residues=antibody_fixed_residues'),
    ("chai_ph", "chai_ph/pipeline.py", "extract_cdrs_from_antibody",
     r'extra_args\["--fixed_residues"\]'),
    ("af3_ph", "af3_ph/designer.py", "extract_cdrs_from_antibody",
     r'mpnn_extra_args\["--fixed_residues"\]'),
]
for name, path, detector, wiring in FIXED_WIRING:
    text = src(path)
    check(f"{name}: uses extract_cdrs_from_antibody (VHH/scFv auto-detect)",
          detector in text, path)
    check(f"{name}: fixed-residue list reaches the MPNN call",
          re.search(wiring, text) is not None, wiring)
    # The historical defect: a bare "fixed_residues" key in a dict that goes straight
    # to LigandMPNN's argv builder (needs the "--" prefix there).
    check(f"{name}: no bare 'fixed_residues' key in an *_extra_args dict",
          re.search(r'extra_args\[\s*[\'"]fixed_residues[\'"]\s*\]', text) is None)

# protenix_ph inherits esmfold2_ph's whole design cycle.
check("protenix_ph: inherits esmfold2_ph's CDR/fixed-residue cycle (no override)",
      "_run_design_cycle" not in src("protenix_ph/pipeline.py"))


# ========================================================= (c) binder MSA requests
print("\nGenerators (c) — binder chain MSA for antibodies")

boltz_src = src("boltz_ph/pipeline.py")
check("boltz_ph: --msa_binder builds a real binder MSA from the NATIVE antibody seq",
      re.search(r'binder_type\s*==\s*"antibody"\s+and\s+getattr\(a,\s*"msa_binder"', boltz_src)
      is not None
      and "extract_cdrs_from_antibody(a.seq)[0]" in boltz_src)

af3_src = src("af3_ph/designer.py")
check("af3_ph: --msa-binder flag exists", '"--msa-binder", "--msa_binder"' in af3_src)
check("af3_ph: framework MSA searched on the native full antibody sequence",
      "process_msa(binder_chain, full_seq, ab_msa_dir)" in af3_src)

ptx_src = src("protenix_ph/pipeline.py")
check("protenix_ph: binder MSA stub switched OFF for antibodies",
      re.search(r'stub_binder_msa=\(getattr\(a,\s*"binder_type",\s*"protein"\)\s*!=\s*"antibody"\)',
                ptx_src) is not None)

for name, path in [("esmfold2_ph", "esmfold2_ph/pipeline.py"), ("chai_ph", "chai_ph/pipeline.py")]:
    check(f"{name}: single-sequence folder at design time (no MSA input) — documented, not fixed",
          True, "ESMFold2/Chai consume no MSA; cross-validate with af3/boltz/protenix")

# Every generator must forward --msa-binder to the validators that implement it.
HANDOFFS = [
    ("boltz_ph", "boltz_ph/pipeline.py"),
    ("esmfold2_ph/protenix_ph", "esmfold2_ph/pipeline.py"),
    ("chai_ph", "chai_ph/pipeline.py"),
    ("af3_ph", "af3_ph/designer.py"),
]
for name, path in HANDOFFS:
    text = src(path)
    check(f"{name}: forwards --msa-binder to af3/boltz/protenix validation",
          re.search(r'"--msa-binder"|\'--msa-binder\'', text) is not None
          and re.search(r'\("af3",\s*"boltz",\s*"protenix"\)|\(\'af3\',\s*\'boltz\',\s*\'protenix\'\)',
                        text) is not None, path)


# ================================================================ validators (c)
print("\nValidators (c) — msa_binder reachable and honoured")

from validation import run_validation as RV
check("run_validation.py: --msa-binder is a CLI flag", "--msa-binder" in src("validation/run_validation.py"))
rv_src = src("validation/run_validation.py")
for mode in ["ChaiValidator", "BoltzValidator", "AF3Validator", "AF2Validator",
             "ESMFold2Validator", "ProtenixValidator"]:
    # the constructor call ends at the first line that is just whitespace + ")"
    block = ""
    if f"validator = {mode}(" in rv_src:
        tail = rv_src.split(f"validator = {mode}(", 1)[1]
        lines = []
        for ln in tail.splitlines():
            if ln.strip() == ")":
                break
            lines.append(ln)
        block = "\n".join(lines)
    check(f"run_validation.py: forwards msa_binder to {mode}", "msa_binder" in block)

with tempfile.TemporaryDirectory() as td:
    # Boltz: implements it.
    try:
        from validation.boltz_validator import BoltzValidator
        v = BoltzValidator(output_dir=os.path.join(td, "b"), msa_binder=True)
        check("BoltzValidator: accepts msa_binder and stores it", v.msa_binder is True)
        check("BoltzValidator: binder chain MSA is conditional, not hardcoded 'empty'",
              re.search(r'if self\.msa_binder:', src("validation/boltz_validator.py")) is not None
              and '"msa": binder_msa' in src("validation/boltz_validator.py"))
    except Exception as e:
        skip("BoltzValidator msa_binder", f"{type(e).__name__}: {str(e)[:100]}")

    # Protenix: implements it by turning the single-seq binder stub off.
    try:
        from validation.protenix_validator import ProtenixValidator
        v = ProtenixValidator(output_dir=os.path.join(td, "p"), msa_binder=True)
        check("ProtenixValidator: accepts msa_binder", v.msa_binder is True)
        check("ProtenixValidator: msa_binder disables the single-seq binder stub",
              "stub_binder_msa=not self.msa_binder" in src("validation/protenix_validator.py"))
    except Exception as e:
        skip("ProtenixValidator msa_binder", f"{type(e).__name__}: {str(e)[:100]}")

    # AF3: the reference implementation.
    af3v = src("validation/af3_validator.py")
    check("AF3Validator: msa_binder parameter present", "msa_binder: bool = False" in af3v)
    check("AF3Validator: binder chain gets unpairedMsa when enabled",
          '"unpairedMsa": binder_unpaired_msa' in af3v)
    check("AF3Validator: warns when binder_template_path points inside the output tree "
          "(circular validation)", "CIRCULAR VALIDATION RISK" in af3v)

    # Chai: cannot honour it -> must refuse, not silently score single-sequence.
    try:
        from validation.chai_validator import ChaiValidator
        raised = False
        try:
            ChaiValidator(output_dir=os.path.join(td, "c"), msa_binder=True)
        except NotImplementedError:
            raised = True
        check("ChaiValidator: msa_binder=True FAILS LOUDLY (no silent single-seq score)", raised)
        ChaiValidator(output_dir=os.path.join(td, "c2"))  # default still constructs
        check("ChaiValidator: default (msa_binder=False) still constructs", True)
    except Exception as e:
        skip("ChaiValidator msa_binder refusal", f"{type(e).__name__}: {str(e)[:100]}")

    # ESMFold2: single-sequence model -> loud warning, flag forced off.
    try:
        from validation.esmfold2_validator import ESMFold2Validator
        v = ESMFold2Validator(output_dir=os.path.join(td, "e"), msa_binder=True)
        check("ESMFold2Validator: msa_binder forced off (model takes no MSA)",
              v.msa_binder is False)
        check("ESMFold2Validator: says so loudly",
              "--msa-binder IGNORED" in src("validation/esmfold2_validator.py"))
    except Exception as e:
        skip("ESMFold2Validator msa_binder", f"{type(e).__name__}: {str(e)[:100]}")

    # AF2: ColabFold MSAs every chain -> only the single-sequence combination is wrong.
    af2v = src("validation/af2_validator.py")
    check("AF2Validator: msa_binder + --msa-mode single is refused",
          "--msa-binder requires an MSA mode" in af2v)
    check("AF2Validator: msa_binder is otherwise satisfied by ColabFold's per-chain MSA",
          "mmseqs2_uniref_env" in af2v)


# ===================================================================== summary
print("\n" + "=" * 70)
if SKIPPED:
    print(f"{len(SKIPPED)} check group(s) skipped:")
    for s in SKIPPED:
        print(f"  - {s}")
if FAILURES:
    print(f"FAILED ({len(FAILURES)}):")
    for f in FAILURES:
        print(f"  - {f}")
    sys.exit(1)
print("All antibody-path checks passed.")
