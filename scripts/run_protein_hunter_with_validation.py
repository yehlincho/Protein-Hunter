import os
import subprocess

boltz_ph_script_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "boltz_ph", "design.py")
)

# PDL1 binder design + AF3 validation (msa_mode=mmseqs → AF3 validation also uses MSA)
cmd = [
    "python", boltz_ph_script_path,
    "--gpu_id", "0",
    "--name", "PDL1_binder_validated",
    "--num_designs", "2",
    "--num_cycles", "7",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "mmseqs",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--high_iptm_threshold", "0.7",
    "--validate_with", "af3",
    "--alanine_bias",
    "--plot",
]
subprocess.run(cmd, check=True)
