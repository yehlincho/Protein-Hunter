"""
Boltz Protein Hunter — example designs covering all modalities.

Run from repo root:
  python boltz_ph/run_example.py


Covers:
  1. De-novo protein binder (PD-L1 target)
  2. Re-design an existing binder
  3. VHH CDR redesign (nanobody)
  4. Multimer target binder (PD-L1 + IL-17RA heterodimer)
  5. Contact-conditioned binder
  6. Protein binder for RNA target
  7. Protein binder for DNA target
  8. Small-molecule (SAM) binder
  9. Template-conditioned binder (structural template from PDB)

Results are saved under  results_boltz/<name>/  and high-confidence designs
under  results_boltz/<name>/high_quality_structures/.
"""

import os
import subprocess

design = os.path.abspath(os.path.join(os.path.dirname(__file__), "design.py"))

# ── sequences ─────────────────────────────────────────────────────────────────
PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)
# IL-17 Receptor Alpha ECD (human, UniProt Q96F46 aa 33–320)
IL17RA = (
    "LRLLDHRALVCSQPGLNCTVKNSTCLDDSWIHPRNLTPSSPKDLQIQLHFAHTQQGDLFPVAHIEWTLQT"
    "DASILYLEGAELSVLQLNTNERLCVRFEFLSKLRHHHRRWRFTFSHFVVDPDQEYEVTVHHLPKPIPDGD"
    "PNHQSKNFLVPDCEHARMKVTTPCMSSGSLWDPNITVETLEAHQLRVSFTLWNESTHYQILLTSFPHMENHSC"
    "FEHMHHIPAPRPEEFHQRSNVTLTLRNLKGCCRHQVQIQPFFSSCLNDCLRHSATVSCPEMPDTPEPIPDYMPLW"
)
EXISTING_BINDER = "GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK"
VHH = (
    "MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTI"
    "SRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH"
)
GPU = "1"


def run(*args):
    subprocess.run(["python", design, *args], check=True)


# # 1. De-novo protein binder — mixed-AA init, alanine bias, validated with AF3
# run(
#     "--name",                "PDL1_protein_binder",
#     "--num_designs",         "1",
#     "--num_cycles",          "7",
#     "--num_mpnn_samples",    "2",
#     "--protein_seqs",        PDL1,
#     "--msa_mode",            "mmseqs",
#     "--min_protein_length",  "90",
#     "--max_protein_length",  "150",
#     "--high_iptm_threshold", "0.7",
#     "--validate_with",       "af3",
#     "--gpu_id",              GPU,

#     "--alanine_bias",
# )

# # 2. Re-design an existing binder (refiner mode)
# run(
#     "--name",                "PDL1_binder_refiner",
#     "--num_designs",         "1",
#     "--num_cycles",          "7",
#     "--num_mpnn_samples",    "2",
#     "--seq",                 EXISTING_BINDER,
#     "--protein_seqs",        PDL1,
#     "--msa_mode",            "mmseqs",
#     "--high_iptm_threshold", "0.8",
#     "--validate_with",       "af3",
#     "--gpu_id",              GPU,

# )

# # 3. VHH CDR redesign — only CDR loops are redesigned each cycle
# run(
#     "--name",                "PDL1_vhh_cdr",
#     "--num_designs",         "1",
#     "--num_cycles",          "7",
#     "--num_mpnn_samples",    "2",
#     "--binder_type",         "antibody",
#     "--seq",                 VHH,
#     "--protein_seqs",        PDL1,
#     "--msa_mode",            "mmseqs",
#     "--high_iptm_threshold", "0.7",
#     "--validate_with",       "af3",
#     "--gpu_id",              GPU,

# )

# # 4. Multimer target — PD-L1 + IL-17RA heterodimer (separated by ":")
# run(
#     "--name",                "PDL1_IL17RA_binder",
#     "--num_designs",         "1",
#     "--num_cycles",          "7",
#     "--num_mpnn_samples",    "2",
#     "--protein_seqs",        f"{PDL1}:{IL17RA}",
#     "--msa_mode",            "mmseqs",
#     "--min_protein_length",  "90",
#     "--max_protein_length",  "150",
#     "--high_iptm_threshold", "0.7",
#     "--validate_with",       "af3",
#     "--gpu_id",              GPU,

#     "--alanine_bias",
# )

# # 5. Contact-conditioned binder — pin binder to specific target residues
# run(
#     "--name",                "PDL1_contact_binder",
#     "--num_designs",         "1",
#     "--num_cycles",          "7",
#     "--num_mpnn_samples",    "2",
#     "--protein_seqs",        PDL1,
#     "--msa_mode",            "mmseqs",
#     "--contact_residues",    "29,277,279,293,294,295",
#     "--min_protein_length",  "90",
#     "--max_protein_length",  "150",
#     "--high_iptm_threshold", "0.7",
#     "--validate_with",       "af3",
#     "--gpu_id",              GPU,

#     "--alanine_bias",
# )

# # 6. Protein binder for RNA target — design protein that binds a short RNA
# run(
#     "--name",                "RNA_protein_binder",
#     "--num_designs",         "1",
#     "--num_cycles",          "7",
#     "--num_mpnn_samples",    "2",
#     "--nucleic_seq",         "AGAGAGA",
#     "--nucleic_type",        "rna",
#     "--min_protein_length",  "70",
#     "--max_protein_length",  "110",
#     "--high_iptm_threshold", "0.6",
#     "--validate_with",       "af3",
#     "--gpu_id",              GPU,

# )

# # 7. Protein binder for DNA target — design protein that binds a short DNA
# run(
#     "--name",                "DNA_protein_binder",
#     "--num_designs",         "1",
#     "--num_cycles",          "7",
#     "--num_mpnn_samples",    "2",
#     "--nucleic_seq",         "AGAGAGA",
#     "--nucleic_type",        "dna",
#     "--min_protein_length",  "70",
#     "--max_protein_length",  "110",
#     "--high_iptm_threshold", "0.6",
#     "--validate_with",       "af3",
#     "--gpu_id",              GPU,

# )

# # 8. Small-molecule binder — de novo protein that binds SAM cofactor
# run(
#     "--name",                "SAM_binder",
#     "--num_designs",         "1",
#     "--num_cycles",          "7",
#     "--num_mpnn_samples",    "2",
#     "--ligand_ccd",          "SAM",
#     "--msa_mode",            "mmseqs",
#     "--min_protein_length",  "90",
#     "--max_protein_length",  "150",
#     "--high_iptm_threshold", "0.7",
#     "--validate_with",       "af3",
#     "--gpu_id",              GPU,

#     "--alanine_bias",
# )

# 9. Template-conditioned binder — use a known PD-L1 complex (5C3T) as structural
#    template for the target; no MSA needed since the template supplies structural
#    context. Pipeline passes --template-path through to AF3 validation automatically.
run(
    "--name",                "PDL1_template_binder",
    "--num_designs",         "1",
    "--num_cycles",          "7",
    "--num_mpnn_samples",    "2",
    "--protein_seqs",        PDL1,
    "--template_path",       "5C3T",
    "--template_cif_chain_id", "A",
    "--min_protein_length",  "90",
    "--max_protein_length",  "150",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,

    "--alanine_bias",
)
