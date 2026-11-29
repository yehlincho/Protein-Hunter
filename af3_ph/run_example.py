"""
AF3 Protein Hunter — example designs covering all modalities.

Run from repo root (must be inside or call from the af3 conda env):
  AF3_ENV="$(pwd)/.conda/envs/af3"
  conda run --prefix "$AF3_ENV" \
      env PATH="${AF3_ENV}/bin:${PATH}" \
          XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
      python af3_ph/run_example.py

On a specific GPU:
  CUDA_VISIBLE_DEVICES=1 conda run --prefix "$(pwd)/.conda/envs/af3" \
      env PATH="$(pwd)/.conda/envs/af3/bin:${PATH}" \
          XLA_FLAGS="--xla_gpu_cuda_data_dir=$(pwd)/.conda/envs/af3" \
      python af3_ph/run_example.py

Covers:
  1. De-novo protein binder (PD-L1 target)
  2. Re-design an existing binder
  3. VHH CDR redesign (nanobody)
  4. Protein binder for RNA target
  5. Protein binder for DNA target
  6. Template-conditioned binder (structural template from PDB)

Results are saved under  results_af3/<name>/  and high-confidence designs
under  results_af3/<name>/high_quality_structures/.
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

design = os.path.abspath(os.path.join(os.path.dirname(__file__), "designer.py"))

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
GPU = "1"


def run(*args):
    subprocess.run(["python", design, *args], check=True)


# 1. De-novo protein binder — validated with Boltz
run(
    "--output-dir",          "results_af3/PDL1_protein_binder",
    "--num-designs",         "1",
    "--num-cycles",          "7",
    "--num-mpnn-samples",    "2",
    "--protein-seq",         PDL1,
    "--min-protein-length",  "90",
    "--max-protein-length",  "150",
    "--high-iptm-threshold", "0.7",
    "--validate-with",       "boltz",
    "--gpu-id",              GPU,
)

# 2. Re-design an existing binder
run(
    "--output-dir",          "results_af3/PDL1_binder_refiner",
    "--num-designs",         "1",
    "--num-cycles",          "7",
    "--num-mpnn-samples",    "2",
    "--binder-sequence",     EXISTING_BINDER,
    "--protein-seq",         PDL1,
    "--high-iptm-threshold", "0.8",
    "--validate-with",       "boltz",
    "--gpu-id",              GPU,
)

# 3. VHH CDR redesign — only CDR loops are redesigned each cycle
run(
    "--output-dir",          "results_af3/PDL1_vhh_cdr",
    "--num-designs",         "1",
    "--num-cycles",          "7",
    "--num-mpnn-samples",    "2",
    "--binder-type",         "antibody",
    "--binder-sequence",     VHH,
    "--protein-seq",         PDL1,
    "--protein-msa",         "mmseqs",
    "--high-iptm-threshold", "0.7",
    "--validate-with",       "boltz",
    "--gpu-id",              GPU,
)

# 4. Protein binder for RNA target — design protein that binds a short RNA
run(
    "--output-dir",          "results_af3/RNA_protein_binder",
    "--num-designs",         "1",
    "--num-cycles",          "7",
    "--nucleic-seq",         "AGAGAGA",
    "--nucleic-type",        "rna",
    "--min-protein-length",  "70",
    "--max-protein-length",  "110",
    "--high-iptm-threshold", "0.6",
    "--validate-with",       "boltz",
    "--gpu-id",              GPU,
)

# 5. Protein binder for DNA target — design protein that binds a short DNA
run(
    "--output-dir",          "results_af3/DNA_protein_binder",
    "--num-designs",         "1",
    "--num-cycles",          "7",
    "--nucleic-seq",         "AGAGAGA",
    "--nucleic-type",        "dna",
    "--min-protein-length",  "70",
    "--max-protein-length",  "110",
    "--high-iptm-threshold", "0.6",
    "--validate-with",       "boltz",
    "--gpu-id",              GPU,
)

# 6. Template-conditioned binder — use known PD-L1 complex (5C3T) as structural template
#    Chain A of 5C3T is PD-L1; its sequence is auto-extracted by the designer.
CIF_5C3T = download_pdb("5C3T")
run(
    "--output-dir",          "results_af3/PDL1_template_binder",
    "--num-designs",         "1",
    "--num-cycles",          "7",
    "--num-mpnn-samples",    "2",
    "--template-path",       CIF_5C3T,
    "--template-chain-id",   "A",
    "--min-protein-length",  "90",
    "--max-protein-length",  "150",
    "--high-iptm-threshold", "0.7",
    "--validate-with",       "boltz",
    "--gpu-id",              GPU,
)
