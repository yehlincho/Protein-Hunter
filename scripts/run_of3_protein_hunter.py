#!/usr/bin/env python
"""
OpenFold3 Protein Hunter — example run script.

Mirror of run_af3_protein_hunter.py but using the of3_ph backend.

Install OpenFold3 first:
    pip install openfold3 && setup_openfold
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from of3_ph.designer import main as of3_main

if __name__ == "__main__":
    sys.argv = [
        "of3_ph/designer.py",
        "--output-dir",           "./results_of3",
        "--protein-seq",          "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSY",  # example target
        "--protein-id",           "B",
        "--num-designs",          "5",
        "--num-cycles",           "7",
        "--num-mpnn-samples",     "2",
        "--min-protein-length",   "80",
        "--max-protein-length",   "120",
        "--percent-X",            "50",
        "--bias-start",           "A:-0.5",
        "--bias-end",             "A:0.0",
        "--temperature-start",    "0.1",
        "--selection-metric",     "ipsae_min",
    ]
    of3_main()
