"""Run the maintained CPU checks for supported nucleic binder paths."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("test_nucleic_binder_plumbing.py")), run_name="__main__")
