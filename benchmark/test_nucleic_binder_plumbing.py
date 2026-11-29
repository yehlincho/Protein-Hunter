"""CPU-only regression checks for the DNA/RNA binder design path.

Covers the three backends that used to submit a nucleic binder as a protein
chain (of3_ph) or redesign it with a protein MPNN (esmfold2_ph / protenix_ph).

Run:  python benchmark/test_nucleic_binder_plumbing.py
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAILURES = []


def check(label, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + label + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILURES.append(label)


# ---------------------------------------------------------------- of3_ph
print("of3_ph.folding.build_of3_query — binder chain molecule_type")
from of3_ph.folding import build_of3_query, _make_initial_sequence

for bt, expect in [("protein", "protein"), ("antibody", "protein"),
                   ("dna", "dna"), ("rna", "rna")]:
    q = build_of3_query(query_name="q", binder_seq="ACGT", binder_chain="A", binder_type=bt)
    got = q["queries"]["q"]["chains"][0]["molecule_type"]
    check(f"binder_type={bt!r} -> molecule_type={got!r}", got == expect, f"expected {expect!r}")

# default (no binder_type) must stay protein
q = build_of3_query(query_name="q", binder_seq="MKV")
check("default (omitted binder_type) stays 'protein'",
      q["queries"]["q"]["chains"][0]["molecule_type"] == "protein")

# target nucleic chains unaffected
q = build_of3_query(query_name="q", binder_seq="ACGT", binder_type="dna",
                    nucleic_seqs=["ACGT"], nucleic_ids=["B"], nucleic_types=["rna"])
mts = [c["molecule_type"] for c in q["queries"]["q"]["chains"]]
check("binder dna + target rna -> ['dna', 'rna']", mts == ["dna", "rna"], str(mts))

print("\nof3_ph.folding._make_initial_sequence — seed alphabet")
s = _make_initial_sequence(40, 100.0, binder_type="dna")
check("dna, percent_X=100 -> all 'N'", set(s) == {"N"} and len(s) == 40, s)
s = _make_initial_sequence(200, 0.0, binder_type="dna")
check("dna, percent_X=0 -> ACGT only", set(s) <= set("ACGT"), "".join(sorted(set(s))))
s = _make_initial_sequence(200, 0.0, binder_type="rna")
check("rna, percent_X=0 -> ACGU only", set(s) <= set("ACGU"), "".join(sorted(set(s))))
s = _make_initial_sequence(200, 0.0)
check("protein default -> amino acids only", set(s) <= set("ACDEFGHIKLMNPQRSTVWY"))
s = _make_initial_sequence(40, 100.0)
check("protein default, percent_X=100 -> all 'X'", set(s) == {"X"})


# ------------------------------------------------- esmfold2_ph / protenix_ph
print("\nesmfold2_ph.pipeline._mpnn_model_type — model selection")
from esmfold2_ph.pipeline import ProteinHunter_ESMFold2
from protenix_ph.pipeline import ProteinHunter_Protenix

PROTEIN_MPNNS = {"ligand_mpnn", "abmpnn", "soluble_mpnn", "protein_mpnn"}


def fake(binder_type, mpnn_model="auto", **kw):
    """A bare object carrying just the attributes _mpnn_model_type reads."""
    obj = types.SimpleNamespace()
    obj.args = types.SimpleNamespace(binder_type=binder_type, mpnn_model=mpnn_model)
    obj.ligand_smiles = kw.get("ligand_smiles", [])
    obj.ligand_ccd = kw.get("ligand_ccd", [])
    obj.nucleic_seqs = kw.get("nucleic_seqs", [])
    return obj


for cls in (ProteinHunter_ESMFold2, ProteinHunter_Protenix):
    name = cls.__name__
    for bt in ("dna", "rna"):
        got = cls._mpnn_model_type(fake(bt))
        check(f"{name}: binder_type={bt!r} -> {got!r} (not a protein MPNN)",
              got == "na_mpnn" and got not in PROTEIN_MPNNS)
    # protein defaults must be untouched
    check(f"{name}: protein -> soluble_mpnn",
          cls._mpnn_model_type(fake("protein")) == "soluble_mpnn")
    check(f"{name}: protein + ligand -> ligand_mpnn",
          cls._mpnn_model_type(fake("protein", ligand_ccd=["SAH"])) == "ligand_mpnn")
    check(f"{name}: antibody -> abmpnn",
          cls._mpnn_model_type(fake("antibody")) == "abmpnn")
    check(f"{name}: antibody + ligand -> ligand_mpnn",
          cls._mpnn_model_type(fake("antibody", ligand_smiles=["CCO"])) == "ligand_mpnn")
    check(f"{name}: explicit --mpnn_model soluble_mpnn honoured for protein",
          cls._mpnn_model_type(fake("protein", "soluble_mpnn")) == "soluble_mpnn")
    # a protein model explicitly requested for a nucleic binder must fail loudly
    try:
        cls._mpnn_model_type(fake("dna", "ligand_mpnn"))
        check(f"{name}: dna + --mpnn_model ligand_mpnn raises", False, "no exception")
    except ValueError as e:
        check(f"{name}: dna + --mpnn_model ligand_mpnn raises ValueError", True, str(e)[:60])


print("\nesmfold2_ph.pipeline.__init__ — designer selection (no model load)")
from LigandMPNN.wrapper import LigandMPNNWrapper
from NAMPNN.wrapper import NAMPNNWrapper
import inspect

src = inspect.getsource(ProteinHunter_ESMFold2.__init__)
check("NAMPNNWrapper instantiated for dna/rna in __init__",
      "NAMPNNWrapper" in src and 'binder_type in ("dna", "rna")' in src)
check("ProteinHunter_Protenix inherits that __init__",
      ProteinHunter_Protenix.__init__ is ProteinHunter_ESMFold2.__init__)


print("\nesmfold2_ph.model_utils.design_sequence — wrapper routing")
from esmfold2_ph.model_utils import design_sequence, nampnn_to_upper

calls = []


class RecordingDesigner:
    def run(self, **kw):
        calls.append(kw)
        # what NAMPNN actually emits for DNA / RNA
        return (["acgtacgt"] if kw.get("_rna") else ["acgtacgt"]), None


d = RecordingDesigner()
import tempfile
_dummy_pdb = tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False)
_dummy_pdb.write("ATOM      1  P     N A   1      0.000   0.000   0.000  1.00  0.00           P\n")
_dummy_pdb.close()
seqs, _ = design_sequence(d, "na_mpnn", _dummy_pdb.name, chains_to_design="A",
                          omit_AA="C", bias_AA="A:-0.5", temperature=0.2,
                          fixed_residues="A1 A2", num_samples=2, seed=7,
                          binder_type="dna")
kw = calls[-1]
check("dna: omit_AA not forwarded (would omit cytosine)", "omit_AA" not in kw, str(kw.keys()))
check("dna: bias_AA not forwarded (would bias adenine)", "bias_AA" not in kw)
check("dna: no extra_args (NAMPNN sets --temperature/--batch_size itself)", "extra_args" not in kw)
check("dna: model_type passed through", kw["model_type"] == "na_mpnn")
check("dna: output uppercased to ACGT", seqs == ["ACGTACGT"], str(seqs))

calls.clear()
seqs, _ = design_sequence(d, "soluble_mpnn", _dummy_pdb.name, omit_AA="C", bias_AA="A:-0.5",
                          temperature=0.2, fixed_residues="A1", num_samples=2, seed=7)
kw = calls[-1]
check("protein: omit_AA still forwarded", kw.get("omit_AA") == "C")
check("protein: bias_AA still forwarded", kw.get("bias_AA") == "A:-0.5")
check("protein: extra_args still forwarded",
      kw.get("extra_args") == {"--temperature": 0.2, "--batch_size": 2, "--fixed_residues": "A1"})
check("protein: sequences returned untranslated", seqs == ["acgtacgt"], str(seqs))

check("nampnn_to_upper rna strips chain split and maps bdhuy",
      nampnn_to_upper(["bdhuy/bb"], "rna") == ["ACGUN"], str(nampnn_to_upper(["bdhuy/bb"], "rna")))
check("nampnn_to_upper protein is identity", nampnn_to_upper(["MKVL"], "protein") == ["MKVL"])
os.unlink(_dummy_pdb.name)


print("\nesmfold2_ph.model_utils.fix_unknown_nucleotides")
from esmfold2_ph.model_utils import fix_unknown_nucleotides
import tempfile

pdb = ("ATOM      1  P     N A   1      0.000   0.000   0.000  1.00  0.00           P\n"
       "ATOM      2  P    DN A   2      0.000   0.000   0.000  1.00  0.00           P\n"
       "ATOM      3  CA  ALA B   1      0.000   0.000   0.000  1.00  0.00           C\n")
with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as fh:
    fh.write(pdb); tmp = fh.name
fix_unknown_nucleotides(tmp)
out = open(tmp).read().splitlines()
check("N -> A", out[0][17:20] == "  A", repr(out[0][17:20]))
check("DN -> DA", out[1][17:20] == " DA", repr(out[1][17:20]))
check("protein residue untouched", out[2][17:20] == "ALA", repr(out[2][17:20]))
os.unlink(tmp)


print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("ALL CHECKS PASSED")
