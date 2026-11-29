"""Prefer the repo's vendored OpenFold3 over whatever is installed in the env.

boltz is already vendored (`boltz_ph/src/boltz`), which is what let us patch its
weight init when scipy's truncnorm dominated model construction. of3 was running
the stock site-packages build, so there was no way to change anything that was
not already exposed as a config field -- and the expensive part of of3 is not a
config field. It is the per-fold Lightning `Trainer.predict` cycle in
`InferenceExperimentRunner.run()`, which rebuilds the datamodule, dataloader,
callbacks and trainer for every single fold and round-trips structures through
disk.

Importing this module first puts `of3_ph/src` at the front of sys.path, so
`import openfold3` resolves to the vendored tree. Set PH_OF3_STOCK=1 to fall
back to the installed package (useful for A/B-ing a vendored change).
"""

import os
import sys
from pathlib import Path

VENDOR_ROOT = Path(__file__).resolve().parent / "src"


def use_vendored_openfold3() -> bool:
    """Put the vendored tree first on sys.path. Returns True if it was used."""
    if os.environ.get("PH_OF3_STOCK") == "1":
        return False
    if "openfold3" in sys.modules:
        # Too late to redirect; report what actually got imported.
        return str(VENDOR_ROOT) in getattr(sys.modules["openfold3"], "__file__", "")
    if not (VENDOR_ROOT / "openfold3" / "__init__.py").exists():
        return False
    p = str(VENDOR_ROOT)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    return True


USING_VENDORED = use_vendored_openfold3()
