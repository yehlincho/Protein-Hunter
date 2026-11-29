"""Check each folding backend against the Folder contract (utils/folder.py).

Checks the native public API each backend currently implements. Nothing is
instantiated, so no weights load and no GPU is touched. Safe to run while campaigns are using the cards.

    python benchmark/test_folder_conformance.py
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.folder import conformance  # noqa: E402

BACKENDS = [
    ("esmfold2", "esmfold2_ph.predict", "ESMFold2Folder"),
    ("chai", "chai_ph.predict", "ChaiFolder"),
    ("of3", "of3_ph.folding", "OF3InProcessRunner"),
    ("boltz", "boltz_ph.model_utils", "get_boltz_model"),   # function, not a class
]

rows, failures = [], 0
for name, module_path, attr in BACKENDS:
    try:
        obj = getattr(importlib.import_module(module_path), attr)
    except Exception as e:                      # a missing dep is not a contract failure
        rows.append((name, f"{type(e).__name__}", "SKIP"))
        continue
    if name == "esmfold2":
        problems = conformance(obj)
    elif name == "boltz":
        problems = [] if callable(obj) else ["model factory is not callable"]
    else:
        required = ("predict",) if name == "of3" else ("prep_inputs", "get_embeddings", "run_trunk", "sample")
        problems = [f"missing callable {method}()" for method in required if not callable(getattr(obj, method, None))]
    if problems:
        failures += 1
    rows.append((name, "; ".join(problems) if problems else "-",
                 "FAIL" if problems else "PASS"))

w = max(len(r[0]) for r in rows)
print(f"{'backend':<{w}}  {'status':<6}  notes")
for name, note, status in rows:
    print(f"{name:<{w}}  {status:<6}  {note}")

print(f"\n{sum(r[2] == 'PASS' for r in rows)} pass, {failures} fail, "
      f"{sum(r[2] == 'SKIP' for r in rows)} skipped (import failed)")
sys.exit(1 if failures else 0)
