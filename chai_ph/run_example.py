"""
Chai Protein Hunter — example designs against PD-L1.

Run from repo root:
  python chai_ph/run_example.py

Covers:
  1. De-novo protein binder
  2. Re-design an existing binder
  3. VHH CDR redesign (nanobody)
  4. Cyclic peptide binder
  5. Small-molecule (ligand) binder
  6. Template-conditioned binder (structural template from PDB)

Results are saved under  results_chai/<jobname>/  and high-confidence designs
under  results_chai/<jobname>/high_quality_structures/.
"""

import os
import subprocess
import urllib.request


def download_pdb(code: str) -> str:
    """Download CIF from RCSB if not already present locally; return local path."""
    cif = f"{code}.cif"
    if not os.path.exists(cif):
        url = f"https://files.rcsb.org/download/{cif}"
        print(f"Downloading {code} from RCSB...")
        urllib.request.urlretrieve(url, cif)
    return cif

design = os.path.abspath(os.path.join(os.path.dirname(__file__), "design.py"))

# ── sequences ─────────────────────────────────────────────────────────────────
PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)
EXISTING_BINDER = "GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK"
VHH = (
    "MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTI"
    "SRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH"
)
GPU = "0"


def run(*args):
    subprocess.run(["python", design, *args], check=True)


# 1. De-novo protein binder — validated with AF3 (default)
run(
    "--jobname",             "PDL1_protein_binder",
    "--percent_X",           "80",
    "--min_protein_length",  "90",
    "--max_protein_length",  "150",
    "--target_seq",          PDL1,
    "--n_trials",            "1",
    "--n_cycles",            "7",
    "--n_recycles",          "3",
    "--n_diff_steps",        "200",
    "--hysteresis_mode",     "templates",
    "--repredict",
    "--scale_temp_by_plddt",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,
    "--alanine_bias",
)

# 2. Re-design an existing binder
run(
    "--jobname",             "PDL1_binder_refiner",
    "--percent_X",           "50",
    "--seq",                 EXISTING_BINDER,
    "--target_seq",          PDL1,
    "--n_trials",            "1",
    "--n_cycles",            "7",
    "--n_recycles",          "3",
    "--n_diff_steps",        "200",
    "--hysteresis_mode",     "templates",
    "--repredict",
    "--scale_temp_by_plddt",
    "--high_iptm_threshold", "0.8",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,
)

# 3. VHH CDR redesign — only CDR loops are redesigned each cycle
run(
    "--jobname",             "PDL1_vhh_cdr",
    "--binder_type",         "antibody",
    "--seq",                 VHH,
    "--target_seq",          PDL1,
    "--n_trials",            "1",
    "--n_cycles",            "7",
    "--n_recycles",          "3",
    "--n_diff_steps",        "200",
    "--hysteresis_mode",     "templates",
    "--repredict",
    "--scale_temp_by_plddt",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,
)

# 4. Cyclic peptide binder
run(
    "--jobname",             "PDL1_cyclic_peptide",
    "--percent_X",           "80",
    "--min_protein_length",  "10",
    "--max_protein_length",  "20",
    "--target_seq",          PDL1,
    "--n_trials",            "1",
    "--n_cycles",            "7",
    "--n_recycles",          "3",
    "--n_diff_steps",        "200",
    "--hysteresis_mode",     "templates",
    "--repredict",
    "--scale_temp_by_plddt",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,
    "--cyclic",
)

# 5. Small-molecule (ligand) binder — SMILES as target
LIGAND_SMILES = "O=C(NCc1cocn1)c1cnn(C)c1C(=O)Nc1ccn2cc(nc2n1)c1ccccc1"
run(
    "--jobname",             "ligand_binder",
    "--percent_X",           "0",
    "--min_protein_length",  "130",
    "--max_protein_length",  "150",
    "--target_seq",          LIGAND_SMILES,
    "--n_trials",            "1",
    "--n_cycles",            "7",
    "--n_recycles",          "3",
    "--n_diff_steps",        "200",
    "--hysteresis_mode",     "esm",
    "--repredict",
    "--temperature",         "0.01",
    "--scale_temp_by_plddt",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,
)

# 6. Template-conditioned binder — use known PD-L1 complex (5C3T) as structural template.
#    Chain A of 5C3T is PD-L1; target sequence is auto-extracted from the PDB.
CIF_5C3T = download_pdb("5C3T")
run(
    "--jobname",             "PDL1_template_binder",
    "--percent_X",           "80",
    "--min_protein_length",  "90",
    "--max_protein_length",  "150",
    "--target_pdb",          CIF_5C3T,
    "--target_pdb_chain",    "A",
    "--n_trials",            "1",
    "--n_cycles",            "7",
    "--n_recycles",          "3",
    "--n_diff_steps",        "200",
    "--hysteresis_mode",     "templates",
    "--repredict",
    "--scale_temp_by_plddt",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,
    "--alanine_bias",
)
