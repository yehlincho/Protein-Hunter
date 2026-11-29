#!/usr/bin/env python
"""
Regression test for the Boltz MSA-cache guard (boltz_ph/pipeline.py).

Bug: template mode forces protein_msas_list = ["empty"] * n WITHOUT changing
a.msa_mode (which defaults to "mmseqs"), so the old guard `if a.msa_mode == "mmseqs"`
let a --template_path run overwrite a good msa_cache.json with {seq: "empty"} —
exactly what its own comment said it prevented.

The fix tests the dict that is about to be written instead of the mode flag.
No GPU, no model load: this replays the guard against the three dict shapes.
"""
import json
import tempfile
from pathlib import Path


def guard_old(msa_mode, seq_to_final_msa):
    """The buggy guard: trusts the mode flag."""
    return msa_mode == "mmseqs"


def guard_new(msa_mode, seq_to_final_msa):
    """The fixed guard, copied from boltz_ph/pipeline.py."""
    return bool(seq_to_final_msa) and all(v != "empty" for v in seq_to_final_msa.values())


def write_if(guard, msa_mode, seq_to_final_msa, cache_path):
    if guard(msa_mode, seq_to_final_msa):
        cache_path.write_text(json.dumps(seq_to_final_msa))
        return True
    return False


SEQ_A = "MKTAYIAKQRQISFVKSHFSRQ"
SEQ_B = "GSHMLEEKLKAQEAELA"

CASES = [
    # name,              msa_mode,  seq_to_final_msa,                   should_write
    ("mmseqs mode",      "mmseqs",  {SEQ_A: "/msa/A.a3m", SEQ_B: "/msa/B.a3m"}, True),
    ("template mode",    "mmseqs",  {SEQ_A: "empty", SEQ_B: "empty"},           False),
    ("single mode",      "single",  {SEQ_A: "empty"},                           False),
    ("no targets",       "mmseqs",  {},                                         False),
]


def main():
    good_cache = {SEQ_A: "/msa/A.a3m", SEQ_B: "/msa/B.a3m"}
    failures = 0

    with tempfile.TemporaryDirectory() as td:
        for name, mode, d, should_write in CASES:
            for label, guard in (("old", guard_old), ("new", guard_new)):
                cache_path = Path(td) / f"msa_cache_{label}_{name.replace(' ', '_')}.json"
                cache_path.write_text(json.dumps(good_cache))  # pre-existing good cache
                wrote = write_if(guard, mode, d, cache_path)
                after = json.loads(cache_path.read_text())
                clobbered = after != good_cache
                if label == "new":
                    ok = (wrote == should_write)
                    status = "PASS" if ok else "FAIL"
                    failures += 0 if ok else 1
                else:
                    status = "    "
                print(f"{status} [{label} guard] {name:<14} wrote={str(wrote):<5} "
                      f"cache_clobbered={clobbered}")
            print()

    # The headline assertion: template mode must NOT write when every value is "empty".
    cache = dict(good_cache)
    template_mode_dict = {SEQ_A: "empty", SEQ_B: "empty"}
    assert not guard_new("mmseqs", template_mode_dict), \
        "template-mode all-empty dict must not be written to msa_cache.json"
    assert guard_new("mmseqs", good_cache), "a real mmseqs cache must still be written"
    assert not guard_new("mmseqs", {}), "an empty dict must not be written"
    assert guard_old("mmseqs", template_mode_dict), \
        "sanity: the old guard really did write the all-empty dict"
    del cache

    if failures:
        print(f"{failures} case(s) FAILED")
        raise SystemExit(1)
    print("All cases PASS: the fixed guard writes only real MSA paths; "
          "template/single mode leaves an existing cache intact.")


if __name__ == "__main__":
    main()
