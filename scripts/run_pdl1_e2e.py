"""
End-to-end PD-L1 binder design — all modalities, with validation.

Target  : Human PD-L1 IgV domain (PDB 5J89, chain B residues 19-136)
Modalities:
  boltz_ph  — protein binder (de novo), VHH CDR redesign, RNA binder, DNA binder
  af3_ph    — protein binder (de novo), VHH CDR redesign
  chai_ph   — protein binder (de novo), VHH CDR redesign
Validation rule:
  boltz_ph  →  validate with AF3
  chai_ph   →  validate with AF3
  af3_ph    →  validate with Boltz

Usage:
  conda run -n proteinhunter python scripts/run_pdl1_e2e.py
  (AF3 sections call conda run internally — no need to pre-activate the af3 env)
"""

import os
import subprocess

ROOT  = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
boltz = os.path.join(ROOT, "boltz_ph", "design.py")
af3   = os.path.join(ROOT, "af3_ph",   "designer.py")
chai  = os.path.join(ROOT, "chai_ph",  "design.py")

AF3_ENV = os.path.join(ROOT, ".conda", "envs", "af3")

# ── sequences ────────────────────────────────────────────────────────────────
PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)

# VHH for CDR redesign — replace with your PD-L1-targeting nanobody sequence
PDL1_VHH = (
    "QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTI"
    "SRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS"
)

GPU = "4"


def af3_cmd(*args):
    """Wrap an af3_ph call so it runs inside the af3 conda env."""
    return [
        "conda", "run", "--prefix", AF3_ENV,
        "env",
        f"PATH={AF3_ENV}/bin:{os.environ.get('PATH', '')}",
        f"XLA_FLAGS=--xla_gpu_cuda_data_dir={AF3_ENV}",
        "python", af3,
        *args,
    ]


# ════════════════════════════════════════════════════════════════════════════
#  BOLTZ_PH  →  validate with AF3
# ════════════════════════════════════════════════════════════════════════════

# 1. De-novo protein binder
subprocess.run([
    "python", boltz,
    "--name",                "pdl1_protein_binder",
    "--num_designs",         "5",
    "--num_cycles",          "15",
    "--num_mpnn_samples",    "2",
    "--min_protein_length",  "80",
    "--max_protein_length",  "130",
    "--protein_seqs",        PDL1,
    "--msa_mode",            "mmseqs",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,

    "--alanine_bias",
], check=True)

# 2. VHH CDR redesign
subprocess.run([
    "python", boltz,
    "--name",                "pdl1_vhh_cdr",
    "--num_designs",         "5",
    "--num_cycles",          "15",
    "--num_mpnn_samples",    "2",
    "--binder_type",         "antibody",
    "--seq",                 PDL1_VHH,
    "--protein_seqs",        PDL1,
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,

], check=True)

# 3. RNA aptamer binder
subprocess.run([
    "python", boltz,
    "--name",                "pdl1_rna_binder",
    "--num_designs",         "5",
    "--num_cycles",          "10",
    "--binder_type",         "rna",
    "--min_protein_length",  "20",
    "--max_protein_length",  "30",
    "--protein_seqs",        PDL1,
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,

], check=True)

# 4. DNA aptamer binder
subprocess.run([
    "python", boltz,
    "--name",                "pdl1_dna_binder",
    "--num_designs",         "5",
    "--num_cycles",          "10",
    "--binder_type",         "dna",
    "--min_protein_length",  "20",
    "--max_protein_length",  "30",
    "--protein_seqs",        PDL1,
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,

], check=True)


# ════════════════════════════════════════════════════════════════════════════
#  AF3_PH  →  validate with Boltz
# ════════════════════════════════════════════════════════════════════════════

# 5. De-novo protein binder
subprocess.run(af3_cmd(
    "--output-dir",          "results_af3/pdl1_protein_binder",
    "--num-designs",         "5",
    "--num-cycles",          "15",
    "--num-mpnn-samples",    "2",
    "--min-protein-length",  "80",
    "--max-protein-length",  "130",
    "--protein-seq",         PDL1,
    "--high-iptm-threshold", "0.7",
    "--validate-with",       "boltz",
    "--gpu-id",              GPU,
), check=True)

# 6. VHH CDR redesign
subprocess.run(af3_cmd(
    "--output-dir",          "results_af3/pdl1_vhh_cdr",
    "--num-designs",         "5",
    "--num-cycles",          "15",
    "--num-mpnn-samples",    "2",
    "--binder-type",         "antibody",
    "--binder-sequence",     PDL1_VHH,
    "--protein-seq",         PDL1,
    "--high-iptm-threshold", "0.7",
    "--validate-with",       "boltz",
    "--gpu-id",              GPU,
), check=True)


# ════════════════════════════════════════════════════════════════════════════
#  CHAI_PH  →  validate with AF3
# ════════════════════════════════════════════════════════════════════════════

# 7. De-novo protein binder
subprocess.run([
    "python", chai,
    "--jobname",             "pdl1_protein_binder",
    "--percent_X",           "80",
    "--min_protein_length",  "80",
    "--max_protein_length",  "130",
    "--target_seq",          PDL1,
    "--n_trials",            "5",
    "--n_cycles",            "15",
    "--n_recycles",          "3",
    "--n_diff_steps",        "200",
    "--hysteresis_mode",     "templates",
    "--repredict",
    "--scale_temp_by_plddt",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,
    "--alanine_bias",
], check=True)

# 8. VHH CDR redesign
subprocess.run([
    "python", chai,
    "--jobname",             "pdl1_vhh_cdr",
    "--binder_type",         "antibody",
    "--seq",                 PDL1_VHH,
    "--target_seq",          PDL1,
    "--n_trials",            "5",
    "--n_cycles",            "15",
    "--n_recycles",          "3",
    "--n_diff_steps",        "200",
    "--hysteresis_mode",     "templates",
    "--repredict",
    "--scale_temp_by_plddt",
    "--high_iptm_threshold", "0.7",
    "--validate_with",       "af3",
    "--gpu_id",              GPU,
], check=True)
