import os
import subprocess

boltz_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "boltz_ph", "design_advanced.py"))
chai_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "chai_ph", "design_advanced.py"))




# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "0",
#     "--name", "6CZI_DFHBI_binder_mpnn_3_length_140_to_160",
#     "--num_designs", "50",
#     "--num_cycles", "7",
#     "--ligand_ccd", "38E",
#     "--min_protein_length", "140",
#     "--max_protein_length", "160",
#     "--num_mpnn_samples", "3",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--plot",
#     "--use_alphafold3_validation"
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "2",
#     "--name", "6CZI_DFHBI_binder_mpnn_3_length_140_to_160_50_percent_X",
#     "--num_designs", "50",
#     "--num_cycles", "7",
#     "--ligand_ccd", "38E",
#     "--min_protein_length", "140",
#     "--max_protein_length", "160",
#     "--num_mpnn_samples", "3",
#     "--alanine_bias",
#     "--percent_X", "50",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--plot",
#     "--use_alphafold3_validation"
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "Human_ORM2_P19652_msa_num_mpnn_samples_3_v3",
#     "--msa_mode", "mmseqs",
#     "--num_designs", "0",
#     "--num_cycles", "1",
#     "--protein_seqs", "MALSWVLTVLSLLPLLEAQIPLCANLVPVPITNATLDRITGKWFYIASAFRNEEYNKSVQEIQATFFYFTPNKTEDTIFLREYQTRQNQCFYNSSYLNVQRENGTVSRYEGGREHVAHLLFLRDTKTLMFGSYLDDEKNWGLSFYADKPETTKEQLGEFYEALDCLCIPRSDVMYTDWKKDKCEPLEKQHEKERKQEEGES",
#     "--min_protein_length", "80",
#     "--max_protein_length", "150",
#     "--num_mpnn_samples", "3",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--get_best_ipsae",
#     "--plot",
#     "--use_alphafold3_validation"
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", chai_ph_script_path,
#     "--gpu_id", "2",
#     "--jobname", "Human ORM2_P19652_msa_num_mpnn_samples_3_v2",
#     "--n_trials", "5",
#     "--n_cycles", "6",
#     "--target_seq", "MALSWVLTVLSLLPLLEAQIPLCANLVPVPITNATLDRITGKWFYIASAFRNEEYNKSVQEIQATFFYFTPNKTEDTIFLREYQTRQNQCFYNSSYLNVQRENGTVSRYEGGREHVAHLLFLRDTKTLMFGSYLDDEKNWGLSFYADKPETTKEQLGEFYEALDCLCIPRSDVMYTDWKKDKCEPLEKQHEKERKQEEGES",
#     "--min_protein_length", "80",
#     "--max_protein_length", "150",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--num_mpnn_samples", "3",
#     "--get_best_ipsae",
#     "--high_ipsae_threshold", "0.7",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# # contact condition design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "50",
#     "--num_cycles", "7",
#     "--protein_seqs", "GLVRDIRRRYPYYLSDITDAFSPQVLAAVIFIYFAALSPAITFGGLLGEKTRNQMGVSELLISTAVQGILFALLGAQPLLVVGFSGPLLVFEEAFFSFCETNGLEYIVGRVWIGFWLILLVVLVVAFEGSFLVRFISRYTQEIFSFLISLIFIYETFSKLIKIFQDHPLQKTYNYNVLMVPKPQGPLPNTALLSLVLMAGTFFFAMMLRKFKNSSYFPGKLRRVIGDFGVPISILIMVLVDFFIQDTYTQKLSVPDGFKVSNSSARGWVIHPLGLRSEFPIWMMFASALPALLVFILIFLESQITTLIVSKPERKMVKGSGFHLDLLLVVGMGGVAALFGMPWLSATTVRSVTHANALTVMGKASTPGAAAQIQEVKEQRISGLLVAVLVGLSILMEPILSRIPLAVLFGIFLYMGVTSLSGIQLFDRILLLFKPPKYHPDVPYVKRVKTWRMHLFTGIQIICLAVLWVVKSTPASLALPFVLILTVPLRRVLLPLIFRNVELQCLD",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "2",
#     "--name", "BAND3_ECD_binder_length_45_to_65",
#     "--contact_residues", "49,52, 100, 101, 103, 104, 105, 264, 271, 276, 277, 278, 280",
#     "--min_protein_length", "45",
#     "--max_protein_length", "65",
#     "--high_iptm_threshold", "0.7",
#     "--use_msa_for_af3",
#     "--plot",
#     "--use_alphafold3_validation",
#     # "--alanine_bias",
# ]
# subprocess.run(cmd, check=True)

# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "4",
#     "--name", "5NGV_VHH_optimized", 
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--binder_type", "antibody",
#     "--msa_mode", "mmseqs",
#     "--seq", "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSSYINWVRQAPGQGLEWMGTINPVSGSTSYAQKFQGRVTMTRDTSISTAYMELSRLRSDDTAVYYCARGGWFDYWGQGTLVTVSSHHHHHH",
#     "--protein_seqs", "GPKAMAETRECIYYNANWELERTNQSGLERCEGEQDKRLHCYASWRNSSGTIELVKKGCWLDDFNCYDRQECVATEENPQVYFCCCEGNFCNERFTHLP",
#     "--template_path", "5NGV:5NGV",
#     "--template_for_binder",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)





# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "BAND3_ECD",
#     "--msa_mode", "mmseqs",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--protein_seqs", "GLVRDIRRRYPYYLSDITDAFSPQVLAAVIFIYFAALSPAITFGGLLGEKTRNQMGVSELLISTAVQGILFALLGAQPLLVVGFSGPLLVFEEAFFSFCETNGLEYIVGRVWIGFWLILLVVLVVAFEGSFLVRFISRYTQEIFSFLISLIFIYETFSKLIKIFQDHPLQKTYNYNVLMVPKPQGPLPNTALLSLVLMAGTFFFAMMLRKFKNSSYFPGKLRRVIGDFGVPISILIMVLVDFFIQDTYTQKLSVPDGFKVSNSSARGWVIHPLGLRSEFPIWMMFASALPALLVFILIFLESQITTLIVSKPERKMVKGSGFHLDLLLVVGMGGVAALFGMPWLSATTVRSVTHANALTVMGKASTPGAAAQIQEVKEQRISGLLVAVLVGLSILMEPILSRIPLAVLFGIFLYMGVTSLSGIQLFDRILLLFKPPKYHPDVPYVKRVKTWRMHLFTGIQIICLAVLWVVKSTPASLALPFVLILTVPLRRVLLPLIFRNVELQCLD",
#     "--min_protein_length", "230",
#     "--max_protein_length", "280",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--gap_between_motifs", "10",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "Human ORM2_P19652_msa_test",
#     "--msa_mode", "mmseqs",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--protein_seqs", "MALSWVLTVLSLLPLLEAQIPLCANLVPVPITNATLDRITGKWFYIASAFRNEEYNKSVQEIQATFFYFTPNKTEDTIFLREYQTRQNQCFYNSSYLNVQRENGTVSRYEGGREHVAHLLFLRDTKTLMFGSYLDDEKNWGLSFYADKPETTKEQLGEFYEALDCLCIPRSDVMYTDWKKDKCEPLEKQHEKERKQEEGES",
#     "--min_protein_length", "230",
#     "--max_protein_length", "280",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--gap_between_motifs", "10",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "Human_RFK_Q969G6_msa_test",
#     "--msa_mode", "mmseqs",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--protein_seqs", "MRHLPYFCRGQVVRGFGRGSKQLGIPTANFPEQVVDNLPADISTGIYYGWASVGSGDVHKMVVSIGWNPYYKNTKKSMETHIMHTFKEDFYGEILNVAIVGYLRPEKNFDSLESLISAIQGDIEEAKKRLELPEHLKIKEDNFFQVSKSKIMNGH",
#     "--min_protein_length", "230",
#     "--max_protein_length", "280",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--gap_between_motifs", "10",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "5GJP_msa_test",
#     "--msa_mode", "mmseqs",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--protein_seqs", "MKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAV",
#     "--min_protein_length", "230",
#     "--max_protein_length", "280",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--gap_between_motifs", "10",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# # contact condition design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "50",
#     "--num_cycles", "7",
#     "--protein_seqs", "EVVKFMDVYQRSYCHPIETLVDIFQEYPDEIEYIFKPSCVPLMRCGGCCNDEGLECVPTEESNITMQIMRIKPHQGQHIGEMSFLQHNKCECRPKKD:AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNA",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "0",
#     "--name", "PDL1_VEGF_binder_2",
#     "--min_protein_length", "80",
#     "--max_protein_length", "140",
#     "--high_iptm_threshold", "0.7",
#     "--percent_X", "100",
#     "--plot",
#     "--alanine_bias",
#     "--use_msa_for_af3",
# ]
# subprocess.run(cmd, check=True)

# # contact condition design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "50",
#     "--num_cycles", "7",
#     "--protein_seqs", "AEFGSHHHHHHGSAPMAEGGGQNHHEVVKFMDVYQRSYCHPIETLVDIFQEYPDEIEYIFKPSCVPLMRCGGCCNDEGLECVPTEESNITMQIMRIKPHQGQHIGEMSFLQHNKCECRPKKDRARQENCDKPRR:AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNA",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "0",
#     "--name", "PDL1_VEGF_binder",
#     "--min_protein_length", "80",
#     "--max_protein_length", "140",
#     "--high_iptm_threshold", "0.7",
#     "--percent_X", "100",
#     "--plot",
#     "--alanine_bias",
#     "--use_msa_for_af3",
# ]
# subprocess.run(cmd, check=True)



# # contact condition design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "50",
#     "--num_cycles", "7",
#     "--protein_seqs", "AEFGSHHHHHHGSAPMAEGGGQNHHEVVKFMDVYQRSYCHPIETLVDIFQEYPDEIEYIFKPSCVPLMRCGGCCNDEGLECVPTEESNITMQIMRIKPHQGQHIGEMSFLQHNKCECRPKKDRARQENCDKPRR:AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNA",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "0",
#     "--name", "PDL1_VEGF_binder_50_percent_X",
#     "--min_protein_length", "80",
#     "--max_protein_length", "140",
#     "--high_iptm_threshold", "0.7",
#     "--percent_X", "50",
#     "--plot",
#     "--alanine_bias",
#     "--use_msa_for_af3",
# ]
# subprocess.run(cmd, check=True)


# # cmd = [ 
#     "python", "boltzdesigncombo_multi_motif.py",
#     "--target_name", "3kzz", 
#     "--pdb_path", "/home/jupyter-yehlin/Pairformer/inputs/snap_tag_2/fold_snap_tag_2_model_0.cif",
#     "--target_type", "small_molecule",
#     "--target_mols", "OBG",
#     "--pdb_motif_id", "A",
#     "--input_type", "pdb",
#     "--design_samples", "50",
#     "--gpu_id", "1",
#     "--suffix", "snap_tag_2_17_to_31_106_to_153_min_motif_gap_20",
#     "--use_template", "True",
#     "--motif_scaffolding", "True",
#     "--motifs", '[{"start_pos": 17, "end_pos": 31}, {"start_pos": 106, "end_pos": 153}]',
#     "--i_con_loss", "1.0", 
#     "--length_min", "95",
#     "--length_max", "135",
#     "--con_loss", "2.0",
#     "--helix_loss_max", "0.0",
#     "--helix_loss_min", "-0.3",
#     "--learning_rate_pre", "0.6",
#     "--af3_docker_name", "alphafold3_yc",
#     "--af3_database_settings", afdb_dir,
#     "--af3_hmmer_path", hmmer_path,
#     "--boltz_model_version", "boltz2",
#     "--min_motif_gap", "20",
#     "--pre_iteration", "20",
#     "--soft_iteration", "30",
#     "--temp_iteration", "20",
#     "--hard_iteration", "2",
#     "--semi_greedy_steps", "8",

# ]
# subprocess.run(cmd)









# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "Snap_tag_2_two_motifs_fix_active_site",
#     "--num_designs", "40",
#     "--num_cycles", "6",
#     "--seq", "MDKDCEMKRTTYDSPLGKLLLSGCEQGLHRIYFVGNGQGEQGPPGPEPLMQATAWLNAYFHQPEAIEEFPVPALHHPVFQQESFTRQVLWKLLKVVKFGEVISYSQLAALAGNPAATAAVKTALRGNPVPILIPCHRVVQGDGDVGGYEGPLYVKEWLLAHEGHRLGKPGLG",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "OBG",
#     "--min_protein_length", "100",
#     "--max_protein_length", "150",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--motif_positions", "26-39,102-126,133-151",
#     "--motif_fixed_positions", "29, 30, 31, 32, 33, 34, 34, 36, 104, 124, 135, 138, 147, 149",
#     "--gap_between_motifs", "8",
#     "--template_path", "/home/jupyter-yehlin/Pairformer/inputs/snap_tag_2/fold_snap_tag_2_model_0.cif",
#     "--template_cif_chain_id", "A",
#     "--high_iptm_threshold", "0.7",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "2",
#     "--name", "Snap_tag_3kzy_two_motifs",
#     "--num_designs", "40",
#     "--num_cycles", "6",
#     "--seq", "GPGSDKDCEMKRTTLDSPLGKLELSGCEQGLHEIIFLGKGTSAADAVEVPAPAAVLGGPEPLMQATAWLNAYFHQPEAIEEFPVPALHHPVFQQESFTRQVLWKLLKVVKFGEVISYSHLAALAGNPAATAAVKTALSGNPVPILIPCHRVVQGDLDVGGYEGGLAVKEWLLAHEGHRLGKR",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "OBG",
#     "--min_protein_length", "120",
#     "--max_protein_length", "150",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     # "--motif_positions", "26-39,102-126,133-151",
#     "--motif_positions", "15-55,113-161",
#     "--gap_between_motifs", "15",
#     # "--template_path", "/home/jupyter-yehlin/Pairformer/inputs/snap_tag_2/fold_snap_tag_2_model_0.cif",
#     "--template_path", "3kzy",
#     "--template_cif_chain_id", "A",
#     "--high_iptm_threshold", "0.7",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "2",
#     "--name", "Snap_tag_3kzy_two_motifs_v2",
#     "--num_designs", "40",
#     "--num_cycles", "6",
#     "--seq", "GPGSDKDCEMKRTTLDSPLGKLELSGCEQGLHEIIFLGKGTSAADAVEVPAPAAVLGGPEPLMQATAWLNAYFHQPEAIEEFPVPALHHPVFQQESFTRQVLWKLLKVVKFGEVISYSHLAALAGNPAATAAVKTALSGNPVPILIPCHRVVQGDLDVGGYEGGLAVKEWLLAHEGHRLGKR",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "OBG",
#     "--min_protein_length", "100",
#     "--max_protein_length", "140",
#     "--motif_scaffolding",
#     # "--motif_positions", "26-39,102-126,133-151",
#     "--motif_positions", "26-39,113-161",
#     "--gap_between_motifs", "10",
#     # "--template_path", "/home/jupyter-yehlin/Pairformer/inputs/snap_tag_2/fold_snap_tag_2_model_0.cif",
#     "--template_path", "3kzy",
#     "--template_cif_chain_id", "A",
#     "--high_iptm_threshold", "0.7",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "3RY2_biotin_three_motifs_fix_active_site",
#     "--num_designs", "40",
#     "--num_cycles", "6",
#     "--seq", "AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "BTN",
#     "--min_protein_length", "140",
#     "--max_protein_length", "160",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--motif_positions", "9-17,29-39,67-116",
#     "--motif_fixed_positions", "11,15,31,33,35,37,67,76,78,96,108,116",
#     "--gap_between_motifs", "8",
#     "--template_path", "3RY2",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)





# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "3RY2_biotin_two_motifs",
#     "--num_designs", "20",
#     "--num_cycles", "6",
#     "--seq", "AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "BTN",
#     "--min_protein_length", "140",
#     "--max_protein_length", "160",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-2",
#     "--alanine_bias_end", "0",
#     "--motif_positions", "11-37,67-116",
#     "--gap_between_motifs", "8",
#     "--template_path", "3RY2",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "5GJP_N2P_PLP_motifs_5_cutoff",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--seq", "MKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAVMKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAV",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "PLP,N2P",
#     "--min_protein_length", "230",
#     "--max_protein_length", "280",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--motif_positions", "49-70, 93-136, 169-178, 206-214, 245-254, 285-293, 342-350, 700-710, 741-741",
#     "--motif_fixed_positions", "49,51,52,70,93,136,171,173,174,175,209,210,211,212,247,248,249,250,251,287,290,291,344,348,671,704,705,741",
#     "--gap_between_motifs", "10",
#     "--template_path", "/home/jupyter-yehlin/ProteinHunter/mllenzyme/5GJP_combined_no_ligand.pdb",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "0",
#     "--name", "5GJP_N2P_PLP_motifs_8_cutoff",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--seq", "MKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAVMKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAV",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "PLP,N2P",
#     "--min_protein_length", "250",
#     "--max_protein_length", "300",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--motif_positions", "47-72, 91-114, 136-144, 169-214, 246-252, 286-295, 343-348, 671-707, 736-743",
#     "--motif_fixed_positions", "47,48,49,50,51,52,70,71,72,91,92,93,94,95,114,136,144,169,170,171,172,173,174,175,176,182,207,208,209,210,211,212,213,214,246,247,248,249,250,251,252,286,287,288,289,290,291,292,293,295,343,344,345,347,348,671,703,704,705,706,707,741,742",
#     "--gap_between_motifs", "8",
#     "--template_path", "/home/jupyter-yehlin/ProteinHunter/mllenzyme/5GJP_combined_no_ligand.pdb",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "0",
#     "--name", "5GJP_N2P_PLP_motifs_5_cutoff_2_motifs",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--seq", "MKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAVMKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAV",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "PLP,N2P",
#     "--min_protein_length", "400",
#     "--max_protein_length", "500",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--motif_positions", "47-348, 671-743",
#     "--motif_fixed_positions", "49,51,52,70,93,136,171,173,174,175,209,210,211,212,247,248,249,250,251,287,290,291,344,348,671,704,705,741",
#     "--gap_between_motifs", "8",
#     "--template_path", "/home/jupyter-yehlin/ProteinHunter/mllenzyme/5GJP_combined_no_ligand.pdb",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "5GJP_N2P_PLP_four_motifs_fix_active_site",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--seq", "MKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAV",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "PLP,N2P",
#     "--min_protein_length", "160",
#     "--max_protein_length", "200",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-1",
#     "--alanine_bias_end", "0",
#     "--motif_positions", "49-93, 179-219, 255-265, 290-324",
#     "--motif_fixed_positions", "49, 51, 93, 179, 182, 219, 255, 257, 258, 290, 298, 299, 323, 324",
#     "--gap_between_motifs", "8",
#     "--template_path", "5GJP",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "3RY2_biotin_two_motifs",
#     "--num_designs", "20",
#     "--num_cycles", "6",
#     "--seq", "AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "BTN",
#     "--min_protein_length", "140",
#     "--max_protein_length", "160",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-2",
#     "--alanine_bias_end", "0",
#     # "--motif_positions", "11-15,31-37,67-116",
#     "--motif_positions", "11-37,67-116",
#     "--gap_between_motifs", "8",
#     "--template_path", "3RY2",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "3RY2_biotin_three_motifs_fix_active_site_no_alanine_bias",
#     "--num_designs", "40",
#     "--num_cycles", "6",
#     "--seq", "AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "BTN",
#     "--min_protein_length", "140",
#     "--max_protein_length", "160",
#     "--motif_scaffolding",
#     "--motif_positions", "9-17,29-39,67-116",
#     "--motif_fixed_positions", "11,15,31,33,35,37,67,76,78,96,108,116",
#     "--gap_between_motifs", "8",
#     "--template_path", "3RY2",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "3RY2_biotin_two_motifs_fix_active_site"
#     "--num_designs", "40",
#     "--num_cycles", "6",
#     "--seq", "AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "BTN",
#     "--min_protein_length", "140",
#     "--max_protein_length", "160",
#     "--motif_scaffolding",
#     "--motif_positions", "11-37,67-116",
#     "--motif_fixed_positions", "11,15,31,33,35,37,67,76,78,96,108,116",
#     "--gap_between_motifs", "8",
#     "--template_path", "3RY2",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--name", "target_protein_motif",
#     "--num_designs", "10",
#     "--num_cycles", "6",
#     "--seq", "GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDRFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISEAIIQVLQSKHPGDFGADAQGAMNKALELFRKDMASNYKELGFQG",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "HEM",
#     "--min_protein_length", "120",
#     "--max_protein_length", "120",
#     "--motif_scaffolding",
#     "--motif_positions", "31-45,63-106",
#     "--gap_between_motifs", "8",
#     "--template_path", "3RGK",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)

# # contact condition design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--protein_seqs", "ETTQKLTVSHIEGYECQPIFLNVLEAIEPGVVCAGHDNNQPDSFAALLSSLNELGERQLVHVVKWAKALPGFRNLHVDDQMAVIQYSWMGLMVFAMGWRSFTNVNSRMLYFAPDLVFNEYRMHKSRMYSQCVRMRHLSQEFGWLQITPQEFLCMKALLLFSIIPVDGLKNQKFFDELRMNYIKELDRIIACKRKNPTSCSRRFYQLTKLLDSVQPIARELHQFTFDLLIKSHMVSVDFPEMMAEIISVQVPKILSGKVKPIYFHTQ",
#     "--msa_mode", "mmseqs",
#     "--gpu_id", "0",
#     # "--ligand_ccd", "DHT",
#     "--name", "2AMA_DHT_inhibitor_cyclic",
#     "--contact_residues", "48, 51, 54, 89, 92, 95, 98, 111",
#     "--contact_chains", "A,B",
#     "--min_protein_length", "10",
#     "--max_protein_length", "20",
#     "--high_iptm_threshold", "0.7",
#     "--cyclic",
#     "--use_msa_for_af3",
#     "--use_alphafold3_validation",
#     "--plot",
#     # "--alanine_bias",
#     # "--no_contact_filter",
# ]
# subprocess.run(cmd, check=True)


# contact condition design
cmd = [
    "python", boltz_ph_script_path,
    "--name", "PDL1_ATP_binder_v2_mpnn_design_3",
    "--num_designs", "2",
    "--num_cycles", "7",
    "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "mmseqs",
    "--gpu_id", "1",
    "--num_mpnn_samples", "3",
    "--ligand_ccd", "ATP",
    "--name", "PDL1_ATP_binder",
    "--contact_residues", "37,39,41,96,98,106,108",
    "--contact_chains", "C,B",
    "--min_protein_length", "80",
    "--max_protein_length", "140",
    "--high_iptm_threshold", "0.7",
    "--use_msa_for_af3",
    "--plot",
    "--alanine_bias",
    "--no_contact_filter",
]
subprocess.run(cmd, check=True)




# for length in [50, 100, 200, 300, 400]:
#     # contact condition design
#     cmd = [
#         "python", boltz_ph_script_path,
#         "--num_designs", "5",
#         "--num_cycles", "7",
#         "--binder_type", "rna",
#         "--mode", "unconditional",
#         # "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
#         # "--msa_mode", "mmseqs",
#         "--gpu_id", "1",
#         "--percent_X", "50",
#         "--name", "unconditional_RNA_length_frac_X_50_" + str(length),
#         "--min_protein_length", str(length),
#         "--max_protein_length", str(length),
#         "--plot",
#     ]
#     subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "DVVTYNTLIDGLAKAGRLEEALQLFQEMKEKGVKPDVVTYNTLIDGLAKAGRLEEALQLFQEMKEKGVKPDVVTYNTLIDGLAKAGRLEEALQLFQEMKEKGVKPDVVTYNTLIDGLAKAGRLEEALQLFQEMKEKGVKPDVVTYNTLIDGLAKAGRLEEALQLFQEMKEKGVKP",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "100",
#     "--max_protein_length", "200",
#     "--gpu_id", "0",
#     "--name", "4OZS_RNA_binding_protein_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "10",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "GFGRAVKEKRKELGLTQKEFAEKAGLSRRTIIRIERGYIVPPKATKEKIAKALGTSVEELEQA",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "100",
#     "--max_protein_length", "200",
#     "--gpu_id", "0",
#     "--name", "DBP_35_binding_protein_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "PLGSQYFLKVLIPSYAAGSIIGKGGQTIVQLQKETGATIKLSKSKDFYPGTTERVCLIQGTIEALNAVHGFIAEKIREMPQNVAKTEPVSILQPQTTVNPDRANQVKIIVPNSTAGLIIGKGGATVKAIMEQSGAWVQLSQKPDGINLQNRVVTVSGEPEQNRKAVELIIQKIQEDPQ",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "20",
#     "--max_protein_length", "40",
#     "--gpu_id", "0",
#     "--name", "2ANR_RBP_binding_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)


# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "AVPETRPNHTIYINNLNEKIKKDELKKSLHAIFSRFGQILDILVSRSLKMRGQAFVIFKEVSSATNALRSMQGFPFYDKPMRIQYAKTDSDIIAKMKGTFV",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "20",
#     "--max_protein_length", "40",
#     "--gpu_id", "0",
#     "--name", "2ANR_RBP_binding_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "MSLSTEATAKIVSEFGRDANDTGSTEVQVALLTAQINHLQGHFAEHKKDHHSRRGLLRMVSQRRKLLDYLKRKDVARYTQLIERLGLRR",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "2",
#     "--name", "8BD5_RBP_binding_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "GARASVLSGGELDKWEKIRLRPGGKKQYKLKHIVWASRELERFAVNPGLLETSEGCRQILGQLQPSLQTGSEELRSLYNTIAVLYCVHQRIDVKDTKEALDKIEEEQN",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "2",
#     "--name", "7MRL_RBP_binding_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "GAMAGRSGDSDEDSLKAVRLIKFLYQSNPPPNPEGTRQARRNRRRRWRARQRQIHSISERIRSTYLGRSAEP",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "2",
#     "--name", "4PMI_RBP_binding_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)




# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "MSLSTEATAKIVSEFGRDANDTGSTEVQVALLTAQINHLQGHFAEHKKDHHSRRGLLRMVSQRRKLLDYLKRKDVARYTQLIERLGLRR",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "0",
#     "--percent_X", "50",
#     "--name", "8BD5_RBP_binding_RNA_frac_X_50",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "GARASVLSGGELDKWEKIRLRPGGKKQYKLKHIVWASRELERFAVNPGLLETSEGCRQILGQLQPSLQTGSEELRSLYNTIAVLYCVHQRIDVKDTKEALDKIEEEQN",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "0",
#     "--percent_X", "50",
#     "--name", "7MRL_RBP_binding_RNA_frac_X_50",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "rna",
#     "--protein_seqs", "GAMAGRSGDSDEDSLKAVRLIKFLYQSNPPPNPEGTRQARRNRRRRWRARQRQIHSISERIRSTYLGRSAEP",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "0",
#     "--percent_X", "50",
#     "--name", "4PMI_RBP_binding_RNA_frac_X_50",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)






# cmd = [
#     "python", boltz_ph_script_path,
#     "--num_designs", "20",
#     "--num_cycles", "7",
#     "--binder_type", "protein",
#     "--msa_mode", "mmseqs",
#     "--min_protein_length", "100",
#     "--max_protein_length", "100",
#     "--gpu_id", "4",
#     "--name", "hallucinate_protein_rna",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)





# for length in [1000]:
#     # contact condition design
#     cmd = [
#         "python", boltz_ph_script_path,
#         "--num_designs", "10",
#         "--num_cycles", "7",
#         "--binder_type", "rna",
#         "--mode", "unconditional",
#         # "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
#         # "--msa_mode", "mmseqs",
#         "--gpu_id", "1",
#         "--name", "unconditional_RNA_length_" + str(length),
#         "--percent_X", "100",
#         "--min_protein_length", str(length),
#         "--max_protein_length", str(length),
#         "--plot",
#     ]
#     subprocess.run(cmd, check=True)


# for length in [50,100,200,300,400,500,600,700,800,900,1000]:
#     # contact condition design
#     cmd = [
#         "python", boltz_ph_script_path,
#         "--num_designs", "10",
#         "--num_cycles", "7",
#         "--binder_type", "rna",
#         "--mode", "unconditional",
#         "--percent_X", "0",
#         # "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
#         # "--msa_mode", "mmseqs",
#         "--gpu_id", "1",
#         "--name", "unconditional_RNA_random_NA_length_" + str(length),
#         "--min_protein_length", str(length),
#         "--max_protein_length", str(length),
#         "--plot",
#     ]
#     subprocess.run(cmd, check=True)




# for length in [900,1000]:
#     # contact condition design
#     cmd = [
#         "python", chai_ph_script_path, 
#         "--binder_type", "rna",
#         "--hysteresis_mode", "none",
#         "--n_trials", "10",
#         "--n_cycles", "7",
#         "--gpu_id", "3",
#         "--jobname", "unconditional_RNA_length_" + str(length),
#         "--min_protein_length", str(length),
#         "--max_protein_length", str(length),
#         "--plot",
#     ]
#     subprocess.run(cmd, check=True)




# #unconditional design
# cmd = [
#     "python", chai_ph_script_path,
#     "--jobname", "unconditional_design",
#     "--percent_X", "0",
#     "--min_protein_length", "150",
#     "--max_protein_length", "150",
#     "--n_trials", "3",
#     "--n_cycles", "7",
#     "--n_recycles", "3",
#     "--n_diff_steps", "200",
#     "--hysteresis_mode", "templates",
#     "--repredict",
#     "--omit_aa", "",
#     "--temperature", "0.1",
#     "--scale_temp_by_plddt",
#     "--render_freq", "100",
#     "--gpu_id", "0",
#     "--alanine_bias",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", chai_ph_script_path,
#     "--n_trials", "20",
#     "--n_cycles", "7",
#     "--binder_type", "rna",
#     "--target_seq", "MSLSTEATAKIVSEFGRDANDTGSTEVQVALLTAQINHLQGHFAEHKKDHHSRRGLLRMVSQRRKLLDYLKRKDVARYTQLIERLGLRR",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "2",
#     "--jobname", "8BD5_RBP_binding_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", chai_ph_script_path,
#     "--n_trials", "20",
#     "--n_cycles", "7",
#     "--binder_type", "rna",
#     "--target_seq", "GARASVLSGGELDKWEKIRLRPGGKKQYKLKHIVWASRELERFAVNPGLLETSEGCRQILGQLQPSLQTGSEELRSLYNTIAVLYCVHQRIDVKDTKEALDKIEEEQN",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "2",
#     "--jobname", "7MRL_RBP_binding_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)



# cmd = [
#     "python", chai_ph_script_path,
#     "--n_trials", "20",
#     "--n_cycles", "7",
#     "--binder_type", "rna",
#     "--target_seq", "GAMAGRSGDSDEDSLKAVRLIKFLYQSNPPPNPEGTRQARRNRRRRWRARQRQIHSISERIRSTYLGRSAEP",
#     "--min_protein_length", "20",
#     "--max_protein_length", "60",
#     "--gpu_id", "2",
#     "--jobname", "4PMI_RBP_binding_RNA",
#     "--plot",
# ]
# subprocess.run(cmd, check=True)






# for length in [200]:
#     # contact condition design
#     cmd = [
#         "python", boltz_ph_script_path,
#         "--num_designs", "10",
#         "--num_cycles", "7",
#         "--binder_type", "rna",
#         "--mode", "unconditional",
#         # "--protein_seqs", "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
#         # "--msa_mode", "mmseqs",
#         "--gpu_id", "4",
#         "--name", "test_RNA" + str(length),
#         "--percent_X", "0",
#         "--min_protein_length", str(length),
#         "--max_protein_length", str(length),
#         "--plot",
#     ]
#     subprocess.run(cmd, check=True)
