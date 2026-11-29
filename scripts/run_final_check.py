import subprocess
import os
boltz_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "boltz_ph", "design.py"))
# # Protein Hunter (Boltz Edition ⚡) 
# # protein binding design
# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYAAALE",
#     "--protein_msas", "",   # empty string means no MSA
#     "--gpu_id", "0",
#     "--name", "PDL1_mix_aa_temp_001_percent_X_80",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.01",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYAAALE",
#     "--protein_msas", "",   # empty string means no MSA
#     "--gpu_id", "0",
#     "--name", "PDL1_mix_aa_temp_01_percent_X_80",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.1",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYAAALE",
#     "--protein_msas", "",   # empty string means no MSA
#     "--gpu_id", "0",
#     "--name", "PDL1_mix_aa_temp_01_percent_X_80_alanine_bias",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.1",
#     "--plot",
#     "--alanine_bias",
# ]
# subprocess.run(cmd, check=True)




# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYAAALE",
#     "--protein_msas", "",   # empty string means no MSA
#     "--gpu_id", "0",
#     "--name", "PDL1_mix_aa_temp_01_percent_X_100",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.1",
#     "--plot",
#     "--percent_X", "100",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYAAALE",
#     "--protein_msas", "",   # empty string means no MSA
#     "--gpu_id", "0",
#     "--name", "PDL1_mix_aa_temp_01_percent_X_100_alanine_bias",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.1",
#     "--plot",
#     "--percent_X", "100",
#     "--alanine_bias",
# ]

# subprocess.run(cmd, check=True)


# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYAAALE",
#     "--protein_msas", "",   # empty string means no MSA
#     "--gpu_id", "0",
#     "--name", "PDL1_mix_aa_temp_001_percent_X_100_alanine_bias",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.01",
#     "--plot",
#     "--percent_X", "100",
#     "--alanine_bias",
# ]

# subprocess.run(cmd, check=True)



import subprocess


# # Protein Hunter (Boltz Edition ⚡) 
# # protein binding designp
# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--ligand_ccd", "SAM",
#     "--gpu_id", "1",
#     "--name", "SAM_mix_aa_temp_001_percent_X_80",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.01",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--ligand_ccd", "SAM",
#     "--gpu_id", "1",
#     "--name", "SAM_mix_aa_temp_01_percent_X_80",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.1",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--ligand_ccd", "SAM",
#     "--gpu_id", "0",
#     "--name", "SAM_mix_aa_temp_01_percent_X_80_alanine_bias",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.1",
#     "--plot",
#     "--alanine_bias",
# ]
# subprocess.run(cmd, check=True)




# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--ligand_ccd", "SAM",
#     "--gpu_id", "0",
#     "--name", "SAM_mix_aa_temp_01_percent_X_100",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.1",
#     "--plot",
#     "--percent_X", "100",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--ligand_ccd", "SAM",
#     "--gpu_id", "0",
#     "--name", "SAM_mix_aa_temp_01_percent_X_100_alanine_bias",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.1",
#     "--plot",
#     "--percent_X", "100",
#     "--alanine_bias",
# ]

# subprocess.run(cmd, check=True)


# cmd = [
#     "python", "boltz_ph/design.py",
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--ligand_ccd", "SAM",
#     "--gpu_id", "0",
#     "--name", "SAM_mix_aa_temp_001_percent_X_100_alanine_bias",
#     "--min_protein_length", "90",
#     "--max_protein_length", "150",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--temperature", "0.01",
#     "--plot",
#     "--percent_X", "100",
#     "--alanine_bias",
# ]

# subprocess.run(cmd, check=True)




# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "70",
#     "--num_cycles", "9",
#     "--protein_seqs", "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "0",
#     "--name", "1TNF_mix_aa_percent_X_80_beta_bias",
#     "--percent_X", "80",
#     "--min_protein_length", "85",
#     "--max_protein_length", "135",
#     "--high_iptm_threshold", "0.75",
#     "--use_msa_for_af3",
#     "--use_alphafold3_validation",
#     "--plot",
#     "--alanine_bias",
# ]
# subprocess.run(cmd, check=True)



cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "70",
    "--num_cycles", "7",
    "--protein_seqs", "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL",
    "--msa_mode", "mmseqs",
    "--gpu_id", "0",
    "--name", "1TNF_cyclic_peptide_binder",
    "--cyclic",
    # "--percent_X", "80",
    "--min_protein_length", "10",
    "--max_protein_length", "18",
    "--high_iptm_threshold", "0.7",
    # "--use_msa_for_af3",
    # "--use_alphafold3_validation",
    "--plot",
    # "--alanine_bias",
]
subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "70",
#     "--num_cycles", "9",
#     "--protein_seqs", "QSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCT",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "1",
#     "--name", "2VSM_mix_aa_percent_X_80_contact_residues_v2",
#     "--percent_X", "80",
#     "--min_protein_length", "85",
#     "--max_protein_length", "135",
#     "--high_iptm_threshold", "0.75",
#     "--contact_residues", "30, 277, 278, 279, 280, 294, 295, 296, 319, 320, 321, 346, 347, 348, 372",
#     "--use_msa_for_af3",
#     "--use_alphafold3_validation",
#     "--plot",
#     "--alanine_bias",
# ]
# subprocess.run(cmd, check=True)


# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "50",
#     "--num_cycles", "7",
#     "--seq", "IVLEPIYWNSSNSKFLPGQGLVLYPQIGDKLDIICPKVDSKTVGQYEYYKVYMVDKDQADRCTIKKENTPLLNCAKPDQDIKFTIKFQEFSPNLWGLEFQKNKDYYIISTSNGSLEGLDNQEGGVCQTRAMKILMKVGHH",
#     "--protein_seqs", "QSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCT",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "1",
#     "--name", "2VSM_refiner_binder",
#     "--high_iptm_threshold", "0.8",
#     "--use_msa_for_af3",
#     "--use_alphafold3_validation",
#     "--plot",
#     "--alanine_bias",
# ]
# subprocess.run(cmd, check=True)
