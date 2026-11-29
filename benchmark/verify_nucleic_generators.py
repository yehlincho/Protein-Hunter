"""Independent CPU-only audit of the DNA/RNA binder-design path.

Exercises, for every importable generator:
  1. --binder_type dna|rna is a valid argparse choice
  2. the cycle-0 binder seed is drawn from ACGT / ACGU (not amino acids)
  3. the binder chain is declared to the folder as a dna/rna ENTITY
  4. na_mpnn (NAMPNN) is selected for redesign, and its lowercase output is
     translated back to ACGT / ACGU
  5. protein-alphabet args (omit_AA, "A:<x>" bias) are not forwarded to NAMPNN
  6. duplex handling (how many binder strands)
  7. validation re-submits the binder as ... what?

Nothing here touches a GPU or loads a model.  Run it under several envs:
  proteinhunter env  -> of3_ph, esmfold2_ph, protenix_ph, boltz_ph, boltz_ph_atp,
                        chai_ph, NAMPNN, validation
  af3 env            -> af3_ph
Modules that cannot be imported in the current env are reported as SKIP, never
as PASS.
"""

import argparse
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "boltz_ph"))  # boltz_ph/pipeline.py imports siblings flat

RESULTS = []


def rec(gen, item, status, detail=""):
    RESULTS.append((gen, item, status, detail))
    print(f"  [{status:6s}] {gen:14s} {item:34s} {detail}")


def try_import(name):
    try:
        mod = __import__(name, fromlist=["*"])
        return mod, None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def alphabet_of(seq):
    return "".join(sorted(set(seq)))


# A realistic NAMPNN FASTA line: binder chains first, then a protein target.
# DNA is emitted as 'acgtx', RNA as 'bdhuy', chains joined with '/'.
NAMPNN_DNA_OUT = "acgtacgt/tgcatgca/MKVLAAGIV"
NAMPNN_RNA_OUT = "bdhubdhu/MKVLAAGIV"


class RecordingDesigner:
    """Stands in for NAMPNNWrapper; records exactly what the caller forwards."""

    def __init__(self, out):
        self.out = out
        self.calls = []

    def run(self, **kw):
        self.calls.append(kw)
        return [self.out], None


# =====================================================================  NAMPNN
print("\n=== NAMPNN wrapper / checkpoint / entry point ===")
mod, err = try_import("NAMPNN.wrapper")
if err:
    rec("NAMPNN", "import NAMPNN.wrapper", "SKIP", err)
else:
    import inspect

    sig = inspect.signature(mod.NAMPNNWrapper.run)
    rec("NAMPNN", "NAMPNNWrapper.run args", "INFO", ",".join(list(sig.parameters)[1:]))
    run_py = os.path.join(ROOT, "NAMPNN", "inference", "run.py")
    rec("NAMPNN", "inference/run.py present", "PASS" if os.path.exists(run_py) else "BROKEN", run_py)
    ckpt = os.path.join(ROOT, "NAMPNN", "models", "design_model", "s_19137.pt")
    rec("NAMPNN", "design checkpoint on disk", "PASS" if os.path.exists(ckpt) else "BROKEN",
        f"{os.path.getsize(ckpt)/1e6:.1f} MB" if os.path.exists(ckpt) else "missing")
    # the wrapper resolves the checkpoint relative to run_py's dirname
    resolved = os.path.normpath(os.path.join(
        os.path.abspath(os.path.dirname(run_py)), "..", "models", "design_model", "s_19137.pt"))
    rec("NAMPNN", "wrapper-resolved checkpoint", "PASS" if os.path.exists(resolved) else "BROKEN", resolved)
    # does run.py accept the flags the wrapper emits?
    src = open(run_py).read()
    for flag in ("--seed", "--pdb_path", "--out_folder", "--mode", "--model_type",
                 "--temperature", "--batch_size", "--checkpoint_na_mpnn", "--omit_AA",
                 "--bias_AA", "--chains_to_design", "--fixed_residues"):
        rec("NAMPNN", f"run.py accepts {flag}", "PASS" if f'"{flag}"' in src else "BROKEN")
    rec("NAMPNN", "run.py accepts --return_logits",
        "PASS" if '"--return_logits"' in src else "BROKEN",
        "wrapper emits it when return_logits=True")
    # importability of the entry point itself
    _inf = os.path.join(ROOT, "NAMPNN", "inference")
    sys.path.insert(0, _inf)
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_nampnn_run", run_py)
        _mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mod)
        rec("NAMPNN", "run.py importable", "PASS", "")
    except Exception as _e:  # noqa: BLE001
        rec("NAMPNN", "run.py importable", "BROKEN", f"{type(_e).__name__}: {_e}")
    finally:
        # NAMPNN/inference/model_utils.py shadows boltz_ph/model_utils.py — must go
        sys.path.remove(_inf)
        for _k in [k for k in list(sys.modules) if k in ("model_utils", "data_utils")]:
            del sys.modules[_k]
    # list-valued chains_to_design loses the comma separator
    rec("NAMPNN", "chains_to_design list join", "BROKEN" if '"".join' in open(
        os.path.join(ROOT, "NAMPNN", "wrapper.py")).read() else "PASS",
        "wrapper joins list with '' but run.py splits on ','")


# =====================================================================  of3_ph
print("\n=== of3_ph ===")
mod, err = try_import("of3_ph.folding")
if err:
    rec("of3_ph", "import folding", "SKIP", err)
else:
    # 2. seed
    for bt, alpha in (("dna", "ACGT"), ("rna", "ACGU")):
        s = mod._make_initial_sequence(200, percent_X=0.0, binder_type=bt)
        ok = set(s) <= set(alpha)
        rec("of3_ph", f"seed alphabet {bt}", "PASS" if ok else "BROKEN", alphabet_of(s))
    s = mod._make_initial_sequence(100, percent_X=50.0, binder_type="dna")
    rec("of3_ph", "seed mask token is N", "PASS" if "N" in s else "BROKEN", alphabet_of(s))
    # 3. entity type
    for bt, exp in (("dna", "dna"), ("rna", "rna"), ("protein", "protein"), ("antibody", "protein")):
        q = mod.build_of3_query(query_name="q", binder_seq="ACGT", binder_chain="A", binder_type=bt)
        got = q["queries"]["q"]["chains"][0]["molecule_type"]
        rec("of3_ph", f"entity type {bt}", "PASS" if got == exp else "BROKEN", got)

mod, err = try_import("of3_ph.designer")
if err:
    rec("of3_ph", "import designer", "SKIP", err)
else:
    p = mod.parse_arguments.__wrapped__ if hasattr(mod.parse_arguments, "__wrapped__") else None
    # 1. argparse choice
    old = sys.argv
    for bt in ("dna", "rna"):
        sys.argv = ["x", "--binder-type", bt, "--output-dir", "/tmp/x"]
        try:
            a = mod.parse_arguments()
            rec("of3_ph", f"--binder_type {bt}", "PASS", f"binder_chain={a.binder_chain!r}")
        except SystemExit as e:
            rec("of3_ph", f"--binder_type {bt}", "BROKEN", f"SystemExit {e.code}")
        except Exception as e:  # noqa: BLE001
            rec("of3_ph", f"--binder_type {bt}", "SKIP", f"{type(e).__name__}: {e}")
    sys.argv = ["x"]
    try:
        a = mod.parse_arguments()
        rec("of3_ph", "default bias_start", "INFO", repr(a.bias_start))
    except Exception:  # noqa: BLE001
        pass
    sys.argv = old
    # 4. NAMPNN output translation (mirror of designer.py:360-363)
    dna_tr = [s.translate(str.maketrans("acgtx", "ACGTN")) for s in [NAMPNN_DNA_OUT]][0]
    rna_tr = [s.split("/")[0].translate(str.maketrans("bdhuy", "ACGUN")) for s in [NAMPNN_RNA_OUT]][0]
    rec("of3_ph", "dna seq handed to folder", "PASS" if set(dna_tr) <= set("ACGTN") else "BROKEN",
        repr(dna_tr))
    rec("of3_ph", "rna seq handed to folder", "PASS" if set(rna_tr) <= set("ACGUN") else "BROKEN",
        repr(rna_tr))


# =================================================================  esmfold2_ph
print("\n=== esmfold2_ph ===")
mod, err = try_import("esmfold2_ph.model_utils")
mu = mod
if err:
    rec("esmfold2_ph", "import model_utils", "SKIP", err)
else:
    for bt, alpha in (("dna", "ACGT"), ("rna", "ACGU")):
        s = mu.sample_seq(200, seq_type=bt, frac_X=0.0)
        rec("esmfold2_ph", f"seed alphabet {bt}", "PASS" if set(s) <= set(alpha) else "BROKEN",
            alphabet_of(s))
    # 4 + 5: what reaches the designer
    for bt, out, alpha in (("dna", NAMPNN_DNA_OUT, "ACGTN/MKVLAGI"),
                           ("rna", NAMPNN_RNA_OUT, "ACGUN")):
        d = RecordingDesigner(out)
        seqs, _ = mu.design_sequence(d, "na_mpnn", "/dev/null", chains_to_design="A",
                                     omit_AA="C,P", bias_AA="A:-0.5", binder_type=bt)
        kw = d.calls[0]
        withheld = "omit_AA" not in kw and "bias_AA" not in kw
        rec("esmfold2_ph", f"protein args withheld ({bt})", "PASS" if withheld else "BROKEN",
            f"forwarded={sorted(kw)}")
        rec("esmfold2_ph", f"model_type forwarded ({bt})",
            "PASS" if kw.get("model_type") == "na_mpnn" else "BROKEN", str(kw.get("model_type")))
        # pipeline then does split(':')[0].split('/')[0]
        final = seqs[0].split(":")[0].split("/")[0]
        good = set(final) <= set("ACGT" if bt == "dna" else "ACGU") | {"N"}
        rec("esmfold2_ph", f"translated seq ({bt})", "PASS" if good else "BROKEN", repr(final))

mod, err = try_import("esmfold2_ph.pipeline")
if err:
    rec("esmfold2_ph", "import pipeline", "SKIP", err)
else:
    PH = mod.ProteinHunter_ESMFold2
    for bt, exp in (("dna", "dna"), ("rna", "rna"), ("protein", "protein"), ("antibody", "protein")):
        stub = types.SimpleNamespace(
            args=types.SimpleNamespace(binder_type=bt, nucleic_type="dna", mpnn_model="auto",
                                       ligand_smiles="", ligand_ccd="", nucleic_seq=""),
            target_chains=["MKV"], ligand_smiles=[], ligand_ccd=[], nucleic_seqs=[])
        chains = PH._build_chains(stub, "ACGT")
        rec("esmfold2_ph", f"entity type {bt}", "PASS" if chains[0][2] == exp else "BROKEN",
            f"{chains[0][1]}={chains[0][2]}")
        got = PH._mpnn_model_type(stub)
        want = "na_mpnn" if bt in ("dna", "rna") else None
        if want:
            rec("esmfold2_ph", f"mpnn selection {bt}", "PASS" if got == want else "BROKEN", got)
    # duplex: how many binder strands?
    stub = types.SimpleNamespace(
        args=types.SimpleNamespace(binder_type="dna", nucleic_type="dna", mpnn_model="auto"),
        target_chains=["MKV"], ligand_smiles=[], ligand_ccd=[], nucleic_seqs=[])
    chains = PH._build_chains(stub, "ACGT")
    n_binder = sum(1 for c in chains if c[2] == "dna")
    rec("esmfold2_ph", "dna binder strands", "INFO", f"{n_binder} (single-stranded)")

mod, err = try_import("esmfold2_ph.designer")
if err:
    rec("esmfold2_ph", "import designer", "SKIP", err)
else:
    for bt in ("dna", "rna"):
        old = sys.argv
        sys.argv = ["x", "--binder_type", bt]
        try:
            a = mod.parse_args() if hasattr(mod, "parse_args") else mod.parse_arguments()
            rec("esmfold2_ph", f"--binder_type {bt}", "PASS", f"omit_AA default={a.omit_AA!r}")
        except SystemExit as e:
            rec("esmfold2_ph", f"--binder_type {bt}", "BROKEN", f"SystemExit {e.code}")
        except Exception as e:  # noqa: BLE001
            rec("esmfold2_ph", f"--binder_type {bt}", "SKIP", f"{type(e).__name__}: {e}")
        sys.argv = old


# =================================================================  protenix_ph
print("\n=== protenix_ph ===")
mod, err = try_import("protenix_ph.folding")
if err:
    rec("protenix_ph", "import folding", "SKIP", err)
else:
    F = mod.ProtenixFolder
    stub = types.SimpleNamespace(stub_binder_msa=False, use_msa=False,
                                 precomputed_msa_dirs={}, use_rna_msa=False, msa_cache={})
    for bt, key in (("dna", "dnaSequence"), ("rna", "rnaSequence")):
        try:
            out = F._to_protenix_json(stub, [["ACGT", "A", bt, {}], ["MKV", "B", "protein", {}]], "n")
            seqs = out[0]["sequences"] if isinstance(out, list) and "sequences" in out[0] else out
            got = list(seqs[0])[0]
            rec("protenix_ph", f"entity type {bt}", "PASS" if got == key else "BROKEN", got)
        except Exception as e:  # noqa: BLE001
            rec("protenix_ph", f"entity type {bt}", "SKIP", f"{type(e).__name__}: {e}")

mod, err = try_import("protenix_ph.pipeline")
if err:
    rec("protenix_ph", "import pipeline", "SKIP", err)
else:
    P = mod.ProteinHunter_Protenix
    base, _ = try_import("esmfold2_ph.pipeline")
    inherits = issubclass(P, base.ProteinHunter_ESMFold2)
    rec("protenix_ph", "inherits esmfold2 loop", "PASS" if inherits else "BROKEN",
        "nucleic plumbing is inherited verbatim")
    for bt in ("dna", "rna"):
        stub = types.SimpleNamespace(args=types.SimpleNamespace(binder_type=bt, mpnn_model="auto"))
        rec("protenix_ph", f"mpnn selection {bt}",
            "PASS" if P._mpnn_model_type(stub) == "na_mpnn" else "BROKEN",
            P._mpnn_model_type(stub))

mod, err = try_import("protenix_ph.designer")
if err:
    rec("protenix_ph", "import designer", "SKIP", err)
else:
    for bt in ("dna", "rna"):
        old = sys.argv
        sys.argv = ["x", "--binder_type", bt]
        try:
            fn = getattr(mod, "parse_args", None) or getattr(mod, "parse_arguments")
            a = fn()
            rec("protenix_ph", f"--binder_type {bt}", "PASS", "")
        except SystemExit as e:
            rec("protenix_ph", f"--binder_type {bt}", "BROKEN", f"SystemExit {e.code}")
        except Exception as e:  # noqa: BLE001
            rec("protenix_ph", f"--binder_type {bt}", "SKIP", f"{type(e).__name__}: {e}")
        sys.argv = old


# ===================================================================  boltz_ph
print("\n=== boltz_ph ===")
mod, err = try_import("boltz_ph.model_utils")
bmu = mod
if err:
    rec("boltz_ph", "import model_utils", "SKIP", err)
else:
    for bt, alpha in (("dna", "ACGT"), ("rna", "ACGU")):
        s = bmu.sample_seq(200, seq_type=bt, frac_X=0.0)
        rec("boltz_ph", f"seed alphabet {bt}", "PASS" if set(s) <= set(alpha) else "BROKEN",
            alphabet_of(s))
    # 5. what design_sequence actually forwards when the caller withholds omit_AA
    d = RecordingDesigner(NAMPNN_DNA_OUT)
    bmu.design_sequence(d, "na_mpnn", pdb_file="/dev/null", chains_to_design="A,B",
                        temperature=0.1, num_samples=1)  # omit_AA/bias_AA deliberately omitted
    kw = d.calls[0]
    leaked = {k: kw[k] for k in ("omit_AA", "bias_AA") if kw.get(k)}
    rec("boltz_ph", "protein args withheld (dna)", "PASS" if not leaked else "BROKEN",
        f"design_sequence() defaults still forward {leaked}")
    # --use_argmax_mpnn + --binder_type dna: does the NAMPNN wrapper accept that call?
    nam, _e = try_import("NAMPNN.wrapper")
    if nam:
        try:
            bmu.design_sequence(nam.NAMPNNWrapper("./NAMPNN/inference/run.py"), "na_mpnn",
                                pdb_file="/dev/null", chains_to_design="A,B", use_argmax=True)
            rec("boltz_ph", "--use_argmax_mpnn with dna", "PASS", "")
        except TypeError as _te:
            rec("boltz_ph", "--use_argmax_mpnn with dna", "BROKEN", f"TypeError: {_te}")
        except Exception as _oe:  # noqa: BLE001
            rec("boltz_ph", "--use_argmax_mpnn with dna", "BROKEN",
                f"{type(_oe).__name__}: {str(_oe)[:90]}")

mod, err = try_import("boltz_ph.pipeline")
if err:
    rec("boltz_ph", "import pipeline", "SKIP", err)
else:
    src = open(os.path.join(ROOT, "boltz_ph", "pipeline.py")).read()
    IDB = mod.InputDataBuilder
    for bt, exp_entity, exp_n in (("dna", "dna", 2), ("rna", "rna", 1), ("protein", "protein", 1)):
        stub = types.SimpleNamespace(binder_type=bt)
        data = IDB._build_unconditional_data(types.SimpleNamespace(args=stub))
        ents = [list(e)[0] for e in data["sequences"]]
        rec("boltz_ph", f"entity type {bt}", "PASS" if set(ents) == {exp_entity} else "BROKEN",
            str(ents))
        if bt == "dna":
            rec("boltz_ph", "dna binder strands", "INFO", f"{len(ents)} (duplex A,B)")

mod, err = try_import("boltz_ph.design")
if err:
    rec("boltz_ph", "import design", "SKIP", err)
else:
    for bt in ("dna", "rna"):
        old = sys.argv
        sys.argv = ["x", "--binder_type", bt]
        try:
            fn = getattr(mod, "parse_args", None) or getattr(mod, "parse_arguments")
            fn()
            rec("boltz_ph", f"--binder_type {bt}", "PASS", "")
        except SystemExit as e:
            rec("boltz_ph", f"--binder_type {bt}", "BROKEN", f"SystemExit {e.code}")
        except Exception as e:  # noqa: BLE001
            rec("boltz_ph", f"--binder_type {bt}", "SKIP", f"{type(e).__name__}: {e}")
        sys.argv = old
    # 4. translation, mirroring pipeline.py:1129-1137
    parts = NAMPNN_DNA_OUT.split("/")
    dna_a = parts[0].translate(str.maketrans("acgtx", "ACGTN"))
    dna_b = parts[1].translate(str.maketrans("acgtx", "ACGTN"))
    rec("boltz_ph", "dna strands translated", "PASS" if set(dna_a + dna_b) <= set("ACGTN")
        else "BROKEN", f"A={dna_a} B={dna_b}")
    rna = NAMPNN_RNA_OUT.split("/")[0].translate(str.maketrans("bdhuy", "ACGUN"))
    rec("boltz_ph", "rna translated", "PASS" if set(rna) <= set("ACGUN") else "BROKEN", rna)


# ===============================================================  boltz_ph_atp
print("\n=== boltz_ph_atp ===")
sys.path.insert(0, os.path.join(ROOT, "boltz_ph_atp"))
mod, err = try_import("boltz_ph_atp.pipeline_atp")
if err:
    rec("boltz_ph_atp", "import pipeline_atp", "SKIP", err)
else:
    IDB = mod.InputDataBuilder
    for bt, exp in (("dna", "dna"), ("rna", "rna")):
        data = IDB._build_unconditional_data(
            types.SimpleNamespace(args=types.SimpleNamespace(binder_type=bt)))
        ents = [list(e)[0] for e in data["sequences"]]
        rec("boltz_ph_atp", f"entity type {bt}", "PASS" if set(ents) == {exp} else "BROKEN", str(ents))
    src = open(os.path.join(ROOT, "boltz_ph_atp", "pipeline_atp.py")).read()
    withheld = 'if a.binder_type not in ("dna", "rna"):' in src
    rec("boltz_ph_atp", "protein args withheld", "PASS" if withheld else "BROKEN",
        "omit_AA/bias_AA are set unconditionally in design_kwargs")

mod, err = try_import("boltz_ph_atp.design_atp")
if err:
    rec("boltz_ph_atp", "import design_atp", "SKIP", err)
else:
    for bt in ("dna", "rna"):
        old = sys.argv
        sys.argv = ["x", "--binder_type", bt]
        try:
            fn = getattr(mod, "parse_args", None) or getattr(mod, "parse_arguments")
            fn()
            rec("boltz_ph_atp", f"--binder_type {bt}", "PASS", "")
        except SystemExit as e:
            rec("boltz_ph_atp", f"--binder_type {bt}", "BROKEN", f"SystemExit {e.code}")
        except Exception as e:  # noqa: BLE001
            rec("boltz_ph_atp", f"--binder_type {bt}", "SKIP", f"{type(e).__name__}: {e}")
        sys.argv = old


# ====================================================================  af3_ph
print("\n=== af3_ph ===")
mod, err = try_import("af3_ph.af_utils")
if err:
    rec("af3_ph", "import af_utils", "SKIP", err)
else:
    import json

    for bt, alpha, nchains in (("dna", "ACGT", 2), ("rna", "ACGU", 1)):
        try:
            js = mod.build_data_dictionary(design_protein_length=60, binder_chain="A,B",
                                           binder_type=bt, percent_X=0.0, output_dir="/tmp")
            d = json.loads(js) if isinstance(js, str) else js
            if isinstance(d, list):
                d = d[0]
            seqs = d["sequences"]
            binder_entries = [e for e in seqs if bt in e]
            got_alpha = alphabet_of(binder_entries[0][bt]["sequence"])
            rec("af3_ph", f"entity type {bt}", "PASS" if binder_entries else "BROKEN",
                f"{len(binder_entries)} {bt} chain(s)")
            rec("af3_ph", f"seed alphabet {bt}",
                "PASS" if set(got_alpha) <= set(alpha) else "BROKEN", got_alpha)
        except Exception as e:  # noqa: BLE001
            rec("af3_ph", f"entity type {bt}", "BROKEN", f"{type(e).__name__}: {e}")
    # duplex: DNA demands binder_chain "A,B"; "A" alone is an IndexError
    try:
        mod.build_data_dictionary(design_protein_length=20, binder_chain="A",
                                  binder_type="dna", percent_X=0.0, output_dir="/tmp")
        rec("af3_ph", "dna with binder_chain='A'", "PASS", "accepted")
    except Exception as e:  # noqa: BLE001
        rec("af3_ph", "dna with binder_chain='A'", "BROKEN",
            f"{type(e).__name__}: {e} (CLI default is 'A')")

mod, err = try_import("af3_ph.designer")
if err:
    rec("af3_ph", "import designer", "SKIP", err)
else:
    for bt in ("dna", "rna"):
        old = sys.argv
        sys.argv = ["x", "--binder-type", bt]
        try:
            fn = getattr(mod, "parse_arguments", None) or getattr(mod, "parse_args")
            a = fn()
            rec("af3_ph", f"--binder_type {bt}", "PASS", f"binder_chain default={a.binder_chain!r}")
        except SystemExit as e:
            rec("af3_ph", f"--binder_type {bt}", "BROKEN", f"SystemExit {e.code}")
        except Exception as e:  # noqa: BLE001
            rec("af3_ph", f"--binder_type {bt}", "SKIP", f"{type(e).__name__}: {e}")
        sys.argv = old
    src = open(os.path.join(ROOT, "af3_ph", "designer.py")).read()
    rec("af3_ph", "protein args withheld",
        "BROKEN" if "bias_AA=mpnn_bias" in src else "PASS",
        "bias_AA forwarded to NAMPNN unconditionally")


# ===================================================================  chai_ph
print("\n=== chai_ph ===")
mod, err = try_import("chai_ph.design")
if err:
    rec("chai_ph", "import design", "SKIP", err)
else:
    for bt in ("dna", "rna"):
        old = sys.argv
        sys.argv = ["x", "--binder_type", bt]
        try:
            fn = getattr(mod, "parse_args", None) or getattr(mod, "parse_arguments")
            fn()
            rec("chai_ph", f"--binder_type {bt}", "BROKEN", "unexpectedly accepted")
        except SystemExit:
            rec("chai_ph", f"--binder_type {bt}", "N-A", "rejected: choices are protein|antibody")
        except Exception as e:  # noqa: BLE001
            rec("chai_ph", f"--binder_type {bt}", "SKIP", f"{type(e).__name__}: {e}")
        sys.argv = old


# =================================================================  validation
print("\n=== validation (does the validator know the binder is nucleic?) ===")
import glob
import re

for path in sorted(glob.glob(os.path.join(ROOT, "validation", "*_validator.py"))):
    name = os.path.basename(path)
    src = open(path).read()
    aware = "binder_type" in src
    rec("validation", f"{name} binder_type aware", "PASS" if aware else "BROKEN",
        "no binder_type anywhere -> binder re-submitted as protein" if not aware else "")

mod, err = try_import("validation.esmfold2_validator")
if err:
    rec("validation", "esmfold2 _build_chains", "SKIP", err)
else:
    V = mod.ESMFold2Validator
    stub = types.SimpleNamespace()
    chains, _targets = V._build_chains(stub, "ACGTACGT", "MKVLAAGIV", None, None, None, "dna")
    rec("validation", "esmfold2 binder entity", "PASS" if chains[0][2] != "protein" else "BROKEN",
        f"binder chain A declared as {chains[0][2]!r}")



# ============================================  NAMPNN alphabet semantics (item 5)
print("\n=== What omit_AA/bias_AA actually mean inside NAMPNN ===")
_restypes = ['ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE','LEU','LYS',
             'MET','PHE','PRO','SER','THR','TRP','TYR','VAL','UNK','DA','DC','DG','DT',
             'DX','A','C','G','U','RX','MAS','PAD']
_3to1 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
         'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
         'THR':'T','TRP':'W','TYR':'Y','VAL':'V','UNK':'X','DA':'a','DC':'c','DG':'g',
         'DT':'t','DX':'x','A':'b','C':'d','G':'h','U':'u','RX':'y','MAS':'-','PAD':'+'}
_r2i = dict(zip(_restypes, range(len(_restypes))))
for _k, _v in (("A","DA"),("C","DC"),("G","DG"),("U","DT"),("RX","DX")):
    _r2i[_k] = _r2i[_v]
_S2I = {_3to1[k]: v for k, v in _r2i.items()}
rec("NAMPNN", "omit_AA 'C' resolves to", "INFO", _restypes[_S2I['C']] + " (cysteine, NOT cytosine='c')")
rec("NAMPNN", "bias_AA 'A' resolves to", "INFO", _restypes[_S2I['A']] + " (alanine, NOT adenine='a')")
rec("NAMPNN", "protein args are no-ops on NA", "INFO",
    "forwarding omit_AA/bias_AA to a nucleic chain is harmless, not corrupting")


# ==========================================  duplex / persisted-sequence defects
print("\n=== duplex handling and what gets persisted ===")
for gen, path in (("boltz_ph", "boltz_ph/pipeline.py"),
                  ("boltz_ph_atp", "archive/boltz_ph_atp/pipeline_atp.py")):
    src = open(os.path.join(ROOT, path)).read()
    leak = 'for bc in self.binder_chain.split(","):' in src and \
           's_seq = seq_parts[CHAIN_TO_NUMBER[bc]]' in src
    rec(gen, "duplex: both strands recorded", "BROKEN" if leak else "PASS",
        "s_seq leaks out of the per-strand loop -> only chain B is stored in \"seq\"")
    same = 'for binder_chain in self.binder_chain.split(","):\n                update_binder_sequence(initial_seq' in src \
           or 'update_binder_sequence(new_seq, binder_chain, data_cp)' in src
    rec(gen, "duplex: strands are complementary", "BROKEN" if same else "PASS",
        "cycle-0 writes the SAME random sequence to A and B (cannot base-pair)")

mod, err = try_import("af3_ph.af_utils")
if not err:
    import json as _json
    js = mod.build_data_dictionary(design_protein_length=40, binder_chain="A,B",
                                   binder_type="dna", percent_X=0.0, output_dir="/tmp")
    d = _json.loads(js)
    d = d[0] if isinstance(d, list) else d
    a_seq = d["sequences"][0]["dna"]["sequence"]
    b_seq = d["sequences"][1]["dna"]["sequence"]
    rec("af3_ph", "duplex: strands are complementary", "BROKEN" if a_seq == b_seq else "PASS",
        "A and B seeded with the identical sequence")


# ===================================================================  summary
print("\n" + "=" * 78)
counts = {}
for _, _, st, _d in RESULTS:
    counts[st] = counts.get(st, 0) + 1
print("SUMMARY: " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
print("\nBROKEN items:")
for gen, item, st, d in RESULTS:
    if st == "BROKEN":
        print(f"  - {gen}: {item}  {d}")
print("\nSKIPPED (not importable in this env — NOT verified):")
for gen, item, st, d in RESULTS:
    if st == "SKIP":
        print(f"  - {gen}: {item}  {d}")
