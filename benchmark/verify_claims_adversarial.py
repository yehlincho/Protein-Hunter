"""Adversarial verification of today's claimed fixes.

Read-only probes -- no GPU, no network, no source edits. Each test prints
PASS (claim holds) or FAIL (defect reproduced) with the exact condition.

    python benchmark/verify_claims_adversarial.py
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"       {detail}")
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- 1
print("\n== Claim 1: norm_plddt at every pLDDT comparison ==")
from utils.unified_output import norm_plddt

# Mirror of3_ph/designer.py::_metric_ok  (lines 480-490) verbatim.
higher_is_better = ["ipsae_max", "ipsae_min", "ipsae_mean", "lis",
                    "complex_plddt", "complex_iplddt", "ptm", "iptm"]


def of3_metric_ok(metrics, selection_metric, high_iptm_threshold=0.8,
                  high_ipsae_threshold=0.8):
    _ipsae_like = {"ipsae_min", "ipsae_max", "ipsae_mean", "max_ipsae_min"}
    if selection_metric in _ipsae_like:
        return metrics.get("ipsae_min", 0.0) > high_ipsae_threshold
    elif selection_metric in higher_is_better:
        return metrics.get(selection_metric, 0.0) > high_iptm_threshold
    return metrics.get("iptm", 0.0) > high_iptm_threshold


# of3_ph/metrics.py:94-95 sets plddt AND complex_plddt to avg_plddt (0-100).
junk = {"plddt": 41.2, "complex_plddt": 41.2, "iptm": 0.11}
plddt_gate = norm_plddt(junk["plddt"]) > 0.8          # correctly False
sel_gate = of3_metric_ok(junk, "complex_plddt")        # 41.2 > 0.8 -> True
check("of3 selection_metric=complex_plddt is scale-normalised",
      not sel_gate,
      f"complex_plddt=41.2 (0-100 scale) vs threshold 0.8 -> _metric_ok()={sel_gate}; "
      f"plddt gate itself = {plddt_gate}")

# Same for the of3 sort fallback / the raw summary row.
check("norm_plddt is idempotent", norm_plddt(norm_plddt(84.6)) == norm_plddt(84.6))


# ---------------------------------------------------------------- 5 / 4
print("\n== Claim 5: utils/msa_cache.py safety ==")
from utils import msa_cache

with tempfile.TemporaryDirectory() as td:
    os.environ["PH_MSA_CACHE"] = td
    os.environ.pop("PH_MSA_REFRESH", None)

    # (a) empty/degenerate a3m is accepted into the cache and served forever
    src = Path(td) / "src.a3m"
    src.write_text("")                       # a ColabFold miss / truncated write
    msa_cache.store("MKVLAAGIVGL", src)
    dest = Path(td) / "out.a3m"
    hit = msa_cache.lookup("MKVLAAGIVGL", dest)
    check("empty a3m cannot be stored/served",
          not hit,
          f"store() accepted a 0-byte a3m and lookup() returned hit={hit}, "
          f"dest size={dest.stat().st_size if dest.exists() else 'n/a'} bytes. "
          f"store() only checks Path(src).exists(); lookup() never validates content.")

    # (b) corrupt (non-a3m) entry is served unchecked
    src2 = Path(td) / "src2.a3m"
    src2.write_text("<html>502 Bad Gateway</html>\n")
    msa_cache.store("MQIFVKTLTGK", src2)
    dest2 = Path(td) / "out2.a3m"
    hit2 = msa_cache.lookup("MQIFVKTLTGK", dest2)
    check("corrupt entry cannot poison a run",
          not hit2,
          f"lookup() returned hit={hit2} for a cached HTML error page "
          f"({dest2.read_text().strip()[:40]!r}); no '>' / query-line validation.")

    # (c) cross-entity-type key collision
    e_prot = msa_cache._entry("ACGT")
    e_dna = msa_cache._entry("acgt")
    check("protein 'ACGT' and nucleic 'acgt' key to different entries",
          e_prot != e_dna,
          f"both hash to {e_prot.name if e_prot else None}: "
          f"_entry() upper-cases and hashes the bare sequence with no "
          f"entity-type / MSA-parameter component.")

    # (d) miss falls back cleanly
    check("cache miss returns False, writes nothing",
          msa_cache.lookup("WWWWWWWWWW", Path(td) / "none.a3m") is False
          and not (Path(td) / "none.a3m").exists())

    # (e) disabled via PH_MSA_CACHE=0
    os.environ["PH_MSA_CACHE"] = "0"
    check("PH_MSA_CACHE=0 disables the cache",
          msa_cache.cache_dir() is None
          and msa_cache.lookup("MKVLAAGIVGL", Path(td) / "off.a3m") is False)

    # (f) atomic rename is a real os.replace into the same directory
    os.environ["PH_MSA_CACHE"] = td
    import inspect
    store_src = inspect.getsource(msa_cache.store)
    check("store() uses same-dir temp + os.replace",
          "os.replace(tmp, entry)" in store_src and "with_suffix" in store_src)

os.environ.pop("PH_MSA_CACHE", None)


# ---------------------------------------------------------------- af3 process_msa
print("\n== af3_ph/msa.py::process_msa new existence short-circuit ==")
# The new line is:
#     if msa_a3m_path.exists() or msa_cache.lookup(sequence, msa_a3m_path):
#         return msa_a3m_path
# msa_a3m_path is <msa_dir>/<chain_id>_env/msa.a3m -- keyed on chain_id ONLY.
src = (ROOT / "af3_ph" / "msa.py").read_text()
has_path_guard = "if msa_a3m_path.exists() or msa_cache.lookup(sequence, msa_a3m_path):" in src
print(f"       short-circuit present: {has_path_guard}")

with tempfile.TemporaryDirectory() as td:
    os.environ["PH_MSA_CACHE"] = "0"          # isolate the path-level check
    import af3_ph.msa as af3_msa

    calls = []

    def fake_run_mmseqs2(seqs, prefix, **kw):
        calls.append(seqs[0])
        return [f">query\n{seqs[0]}\n>homolog_of_{seqs[0]}\n{seqs[0]}\n"]

    orig = af3_msa.run_mmseqs2
    af3_msa.run_mmseqs2 = fake_run_mmseqs2
    try:
        msa_dir = Path(td) / "msa_cache"
        p1 = af3_msa.process_msa("A", "MKVLAAGIVGLAAAAA", msa_dir)
        p2 = af3_msa.process_msa("A", "WWWWWWWWWWWWWWWWWWWW", msa_dir)   # different design
        same_file = (p1 == p2)
        served = Path(p2).read_text()
        wrong = "WWWWWWWWWWWWWWWWWWWW" not in served
        check("af3 process_msa keys on the sequence, not just chain_id",
              not (same_file and wrong),
              f"process_msa(chain_id='A', seq=<design 2>) returned {Path(p2).name} "
              f"containing design 1's query {served.splitlines()[1][:20]!r}. "
              f"run_mmseqs2 was called {len(calls)}x for 2 distinct sequences. "
              f"Reached from validation/af3_validator.py:558 "
              f"(_run_mmseqs(binder_seq, chain_id='A') length-mismatch fallback).")
    finally:
        af3_msa.run_mmseqs2 = orig
        os.environ.pop("PH_MSA_CACHE", None)


# ---------------------------------------------------------------- 2
print("\n== Claim 2: best-trackers require beating the running best ==")


def esm_tracker(cycles, thr, metric_key):
    """Replica of esmfold2_ph/pipeline.py:249-325."""
    best_iptm, best_seq, best_cycle = float("-inf"), None, -1
    best_score = float("-inf")
    for i, s in enumerate(cycles):
        cur = s[metric_key]
        if cur > thr and cur > best_score:
            best_score = cur
            best_iptm, best_seq, best_cycle = s["iptm"], s["seq"], i + 1
    return best_iptm, best_seq, best_cycle, best_score


cyc = [{"iptm": 0.97, "ipsae": 0.40, "seq": "A"},
       {"iptm": 0.81, "ipsae": 0.95, "seq": "B"}]
bi, bs, bc, sc = esm_tracker(cyc, 0.3, "iptm")
check("esmfold2 iptm mode keeps the best, not the last",
      (bs, bc, bi) == ("A", 1, 0.97), f"got seq={bs} cycle={bc} iptm={bi}")

bi, bs, bc, sc = esm_tracker(cyc, 0.3, "ipsae")
check("esmfold2 ipsae mode: best_iptm/cycle/seq come from the ipsae-best row",
      (bs, bc, bi, sc) == ("B", 2, 0.81, 0.95),
      f"best_score={sc} (ipSAE) but best_iptm={bi} -- reported ipTM is the "
      f"selected row's ipTM, not the max ipTM (0.97). Consistent, but "
      f"esmfold2 writes no best_ipsae column (pipeline.py:413) while "
      f"boltz_ph/pipeline.py:1496 does.")

bi, bs, bc, sc = esm_tracker(cyc, 0.99, "iptm")
check("esmfold2: nothing passes -> best_seq None, best_cycle -1",
      (bs, bc) == (None, -1))

src = (ROOT / "esmfold2_ph" / "pipeline.py").read_text().splitlines()
init_line = next(i for i, l in enumerate(src) if 'best_score = float("-inf")' in l)
loop_line = next(i for i, l in enumerate(src) if "for cycle in range(a.num_cycles):" in l)
use_line = next(i for i, l in enumerate(src) if "cur > best_score" in l)
check("esmfold2 best_score initialised before the cycle loop",
      init_line < loop_line < use_line,
      f"init@{init_line+1} loop@{loop_line+1} use@{use_line+1}")


# ---------------------------------------------------------------- 3
print("\n== Claim 3: validation/base.py metadata collision guard ==")
base_src = (ROOT / "validation" / "base.py").read_text()
guard = 'col_name = f"design_{key}" if key in validation_cols else key'
n_guards = base_src.count(guard)
n_merges = base_src.count("for key, values in validation_input.metadata.items():")
check("every metadata merge is guarded",
      n_guards == n_merges == 2,
      f"{n_merges} metadata merge loops, {n_guards} guarded")


# ---------------------------------------------------------------- 6
print("\n== Claim 6: num_mpnn_samples default is 2 ==")
import re
entry_points = {
    "boltz_ph/design.py": r'--num_mpnn_samples",\s*default=(\d+)',
    "archive/boltz_ph_atp/design_atp.py": r'--num_mpnn_samples",\s*default=(\d+)',
    "esmfold2_ph/designer.py": r'--num_mpnn_samples",\s*default=(\d+)',
    "protenix_ph/designer.py": r'--num_mpnn_samples",\s*default=(\d+)',
    "af3_ph/designer.py": r'"--num-mpnn-samples".*?default=(\d+)',
    "of3_ph/designer.py": r'"--num-mpnn-samples".*?default=(\d+)',
}
for f, pat in entry_points.items():
    txt = (ROOT / f).read_text()
    m = re.search(pat, txt, re.S)
    check(f"{f} CLI default == 2", bool(m) and m.group(1) == "2",
          f"matched {m.group(1) if m else None}")

for f in ("af3_ph/designer.py", "of3_ph/designer.py"):
    txt = (ROOT / f).read_text()
    stale = re.findall(r"num_mpnn_samples: int = (\d+)", txt)
    check(f"{f} run_design_cycles() signature default matches CLI",
          stale == ["2"] or not stale,
          f"function-level default still {stale} while CLI says 2 "
          f"(only bites a programmatic caller that omits the kwarg)")


# ---------------------------------------------------------------- 7
print("\n== Claim 7 ==")
rv = (ROOT / "validation" / "run_validation.py").read_text()
blk = rv[rv.index("def run_protenix_validation"):rv.index("def run_protenix_validation") + 3000]
pv_block = blk[blk.index("ProtenixValidator("):]
for kw in ("use_msa=", "step=", "cycle=", "include_rosetta_metrics="):
    check(f"run_validation protenix forwards {kw}", kw in pv_block[:500])

pvsrc = (ROOT / "validation" / "protenix_validator.py").read_text()
sig = pvsrc[pvsrc.index("def __init__"):pvsrc.index("def __init__") + 600]
for kw in ("use_msa", "step", "cycle", "include_rosetta_metrics"):
    check(f"ProtenixValidator.__init__ accepts {kw}", f"{kw}:" in sig or f"{kw}=" in sig)

of3f = (ROOT / "of3_ph" / "designer.py").read_text()
n_calls = of3f.count("build_of3_query(")
n_bt = len(re.findall(r"build_of3_query\((?:[^()]|\([^()]*\))*binder_type=", of3f, re.S))
check("of3_ph/designer.py: every build_of3_query passes binder_type",
      n_calls == n_bt == 3, f"{n_calls} calls, {n_bt} pass binder_type")

emu = (ROOT / "esmfold2_ph" / "model_utils.py").read_text()
nuc = emu[emu.index('if binder_type in ("dna", "rna"):'):]
nuc_branch = nuc[:nuc.index("return nampnn_to_upper")]
# strip comment lines -- the branch documents the protein knobs it drops
code_only = "\n".join(l for l in nuc_branch.splitlines()
                      if not l.strip().startswith("#"))
leaked = [k for k in ("omit_AA", "bias_AA", "extra_args", "fixed_residues")
          if k in code_only]
check("esmfold2 NAMPNN branch forwards no protein-MPNN args",
      not leaked, f"leaked: {leaked}")
check("esmfold2 NAMPNN branch is unreachable with a protein designer",
      'self.designer = NAMPNNWrapper' in (ROOT / "esmfold2_ph" / "pipeline.py").read_text()
      and 'return "na_mpnn"' in (ROOT / "esmfold2_ph" / "pipeline.py").read_text(),
      "pipeline.py:82 picks NAMPNNWrapper and :156 forces na_mpnn off the same "
      "binder_type discriminator design_sequence branches on")

# claim 4 follow-up: validation_mode is no longer exclusive with MSA
avs = (ROOT / "validation" / "af3_validator.py").read_text()
dm = avs[avs.index("def _determine_validation_mode"):]
dm = dm[:dm.index("\n    def ", 10)]
check("af3 validation_mode still distinguishes template+MSA from template-only",
      'if self.template_path:' not in dm.split("\n")[2],
      "_determine_validation_mode() returns 'template' as soon as template_path "
      "is set, so a template+mmseqs run is labelled 'template' in the "
      "validation_mode column (af3_validator.py:1005). Template and MSA are no "
      "longer mutually exclusive, so the label under-reports.")
check("esmfold2 binder_type kwarg defaults to 'protein' (protein path unchanged)",
      'binder_type="protein"' in emu[:emu.index("Run LigandMPNN")])


print("\n" + "=" * 60)
print(f"{len(FAILS)} failing checks")
for f in FAILS:
    print(f"  - {f}")
