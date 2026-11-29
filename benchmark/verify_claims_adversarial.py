"""Run the maintained Beta regression suite against the actual implementation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.test_beta_regressions import BetaRegressions

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BetaRegressions)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
