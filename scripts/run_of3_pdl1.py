#!/usr/bin/env python
"""
OF3 binder design against PD-L1 IgV domain (PDB 5J89 construct).

Target: human PD-L1 IgV domain, residues 19-136 (signal peptide + His-tag stripped)
        118 aa | chain B
Binder: de novo miniprotein | chain A
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from of3_ph.designer import main as of3_main

# PD-L1 IgV domain from 5J89 — signal peptide (18 aa) and His-tag (LEHHHHHH) removed
PDL1_IgV = (
    "TVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRAR"
    "LLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYAAA"
)

if __name__ == "__main__":
    sys.argv = [
        "of3_ph/designer.py",
        "--output-dir",           "./results/of3_pdl1",
        "--protein-seq",          PDL1_IgV,
        "--protein-id",           "B",
        "--protein-msa",          "mmseqs",
        "--num-designs",          "10",
        "--num-cycles",           "7",
        "--num-mpnn-samples",     "2",
        "--min-protein-length",   "60",
        "--max-protein-length",   "100",
        "--percent-X",            "50",
        "--bias-start",           "A:-0.5",
        "--bias-end",             "A:0.0",
        "--temperature-start",    "0.1",
        "--selection-metric",     "ipsae_min",
    ]
    of3_main()
