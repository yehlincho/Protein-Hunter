import os
import subprocess

boltz_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "boltz_ph", "design_advanced.py"))

# # contact condition design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "2",
#     "--num_cycles", "7",
#     "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "1",
#     "--ligand_ccd", "ATP",
#     "--name", "PDL1_ATP_binder",
#     "--contact_residues", "37,39,41,96,98,106,108",
#     "--contact_chains", "C,B",
#     "--min_protein_length", "80",
#     "--max_protein_length", "140",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--plot",
#     "--alanine_bias",
#     "--no_contact_filter",
# ]
# subprocess.run(cmd, check=True)




for length in [50, 100, 200, 300, 400]:
    # contact condition design
    cmd = [
        "python", boltz_ph_script_path,
        "--num_designs", "2",
        "--num_cycles", "7",
        "--binder_type", "rna",
        "--mode", "unconditional",
        # "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
        # "--msa_mode", "mmseqs",
        "--gpu_id", "1",
        "--name", "unconditional_RNA_binder",
        "--min_protein_length", "200",
        "--max_protein_length", "250",
        "--plot",
    ]
    subprocess.run(cmd, check=True)