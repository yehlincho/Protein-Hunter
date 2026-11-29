import subprocess
import os




# # Example 1: BAN3_Red_Blodd_Cell_Binder
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "2",
#     "--num-cycles", "7",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/2vsm_nipha_main/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/2VSM_nipha_percent_X_90_main_trunk",
#     "--include-rosetta-metrics",
#     "--percent-X", "90",
#     "--high-iptm-threshold", "0.7",
#     "--high-plddt-threshold", "0.8",
#     "--high-ipsae-threshold", "0.7",
#     "--min-protein-length", "85",
#     "--max-protein-length", "140",
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "0"
# subprocess.run(cmd1, check=True, env=env)



# # Example 1: BAN3_Red_Blodd_Cell_Binder
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/BAN3_Red_Blodd_Cell_Binder/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/BAN3_Red_Blodd_Cell_Binder"
#     "--include-rosetta-metrics"
# ]
# subprocess.run(cmd1, check=True)

# # Example 2: Human ORM2_P19652_msa_test
# cmd2 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/Human_ORM2_P19652_msa_test/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/Human_ORM2_P19652_msa_test",
#     "--include-rosetta-metrics"
# ]
# subprocess.run(cmd2, check=True)

# # Example 3: Human_RFK_Q969G6_msa_test
# cmd3 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/Human_RFK_Q969G6_msa_test/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/Human_RFK_Q969G6_msa_test"
#     "--include-rosetta-metrics"
# ]
# subprocess.run(cmd3, check=True)


# # Example 1: BAN3_Red_Blodd_Cell_Binder
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/BAN3_Red_Blodd_Cell_Binder/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/BAN3_Red_Blodd_Cell_Binder_percent_X_70",
#     "--percent-X", "70",
#     "--include-rosetta-metrics"
# ]
# subprocess.run(cmd1, check=True)



# # Example 1: BAN3_Red_Blodd_Cell_Binder
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m:/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m:/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/1TNF_binder",
#     "--protein-id", "B:C:D",
    
#     # "--include-rosetta-metrics"

# ]
# subprocess.run(cmd1, check=True)


# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m:/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m:/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "xla",
#     "--output-dir", "af3_ph_results/1TNF_binder_percent_X_70",
#     "--percent-X", "70",
#     "--protein-id", "B:C:D",
    
#     # "--include-rosetta-metrics"
# ]
# subprocess.run(cmd1, check=True)

 
# # Example 2: Human ORM2_P19652_msa_test
# cmd2 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/Human_ORM2_P19652_msa_test/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/Human_ORM2_P19652_msa_test_percent_X_80",
#     "--percent-X", "80",
#     # "--gpu_device", "2",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "4"
# subprocess.run(cmd2, check=True, env=env)

# # Example 3: Human_RFK_Q969G6_msa_test
# cmd3 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/Human_RFK_Q969G6_msa_test/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "80",
#     # "--gpu_device", "2",
#     "--output-dir", "af3_ph_results/Human_RFK_Q969G6_msa_test_percent_X_80",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "0"
# subprocess.run(cmd3, check=True, env=env)


# # Example 1: BAN3_Red_Blodd_Cell_Binder
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/BAN3_Red_Blodd_Cell_Binder/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "50",
#     # "--gpu_device", "2",
#     "--output-dir", "af3_ph_results/BAN3_Red_Blodd_Cell_Binder_percent_X_50",
#     "--include-rosetta-metrics"
# ]
# subprocess.run(cmd1, check=True)




# # Example 1: BAN3_Red_Blodd_Cell_Binder
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-cycles", "6",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/BAND3_ECD/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--num-mpnn-samples", "2",
#     "--min-protein-length", "45",
#     "--max-protein-length", "65",
#     "--output-dir", "af3_ph_results/BAND3_ECD_boltzgen_binder_mpnn_4_length_45_to_65",
#     "--include-rosetta-metrics"
# ]

# env = os.environ.copy()
# env["GPU_ID"] = "1"
# subprocess.run(cmd1, check=True, env=env)






# for itr, sequence in enumerate(
# ["RVLVPREEVKELNKELKKELEKIDPDDVEAKKALWDKKVAKLDALKAELE",
# "RKLLPYPITVERVAEELGISVETIEKCRKIAEENPDASAEEIAKKAGVSVETVRELEALGII",
# "SLIPREKMKEIFKLIKELEEKFKDLSSEELQKILDEVDELLAKGDVEGAIKYLKELL",
# "RPPRFTQEQMKEIAELLKKLSPEEQAEVRALLADPSVTPEEVIAKAKELV",
# "EAEKLLEEAYKEAEGKSPEEVRKILGEAYDKAVEGKSIEERKKISKKYKELLAKALK",
# "GLLSREELKKIYDKLKELTKDKSEEEAQRLWDEVERMLSEGKTPEEIIKALEELAKE",
# "SEAEVDAEVAAERDAELKRRGRLSYEEARELGKRYVKRREELRKELEEKE",
# "AEAYKELGEKIKEIKKELGVDENSTDEQKDAFKEKVDKVEEELVKAGKLKPG",
# "KELIEELAKLPLPERGAECKKLKEVLVKELGLPEEVANEIVAKIRREAEDLGAPPPR",
# "EAKEKLEKDIEEVREKLEKRLKRALENPRPGVSEEEIRALYERELEEEEKLLEEKYK",
# "LEKKIKELKKRIENLKKQKPNTVVLSEEESRAMIEAEIKKLEEEIKELEKKL",
# "PPGLLTPEEIKAARELAAERLGVPVEDVRVVSVDEEEVVCEAYKDGKLVGRVRIPVEEVRAR",
# "APPVTVDVVVTKPGKYTVTVRLPDGSVVTVTLEVKEPGVYTITVT"]
# ):
#     # Example 1: BAN3_Red_Blodd_Cell_Binder
#     cmd1 = [
#         "./run_designers.sh",
#         "--num-designs", "5",
#         "--num-mpnn-samples", "1",
#         "--num-cycles", "7",
#         "--binder-sequence", sequence,
#         "--protein-msa", "/app/ProteinHunter/results_boltz/BAND3_ECD/0_protein_hunter_design/B_env/msa.a3m",
#         "--flash_attention_implementation", "cudnn",
#         "--num-mpnn-samples", "4",
#         # "--percent-X", "50",
#         # "--gpu_device", "2",
#         "--output-dir", f"af3_ph_results/BAND3_ECD_boltzgen_binder_shorter_mpnn_4_{itr}",
#         "--include-rosetta-metrics"
#     ]

#     env = os.environ.copy()
#     env["GPU_ID"] = "0"
#     subprocess.run(cmd1, check=True, env=env)



# for itr, sequence in enumerate([
#     "LSCSGLSSSAYSMGWYRQAPGKEREWVAYIDGSGTGATYYADSVKGRFTISRDNSKGTLYLQMSSLKPEDTAVYYCAQRYVGQPVTFGQGTLLTVS",
#     "VKLSCKAPSESVYAMGWYRQAPGKEREFVAEIWSSGATYYADSVKGRFTISRDTSTNTAYLQMNSLKPEDTAVYYCKAYVPGKPAVFGQGTQLTVS",
#     "DIQMTQSPSSLSASVGDRVTITCRASQSISSSSLAWYQQKPGQPPKLLIYGASNLASGVPDRFSGSGSGTDFTLTISSLEPEDEATYYCQQDGSGSIPTTFGGGTKVTIKR",
#     "QVQLVESGGGLVQAGGSLRLSCAASGITVGDAGMTWARQAPGKPPTGVAGIGSGGGGTGTGEGVGGRFTASRDNAKNTAYLQMSSLRPEDTAVYYCGAGASGSSTSGSTAVWGQGTLVTVS",
#     "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMGWFRQAPGKGRELVAAISNSGGNTYYADSVKGRFTISRDNAKNTLYLQMNSLKAEDTAVYYCAAGKGSSLGGNVYSFPYWGQGTQVTVSS"
# ]):
#     # Example 1: BAN3_Red_Blodd_Cell_Binder
#     cmd1 = [
#         "./run_designers.sh",
#         "--num-designs", "5",
#         "--num-mpnn-samples", "1",
#         "--num-cycles", "7",
#         "--binder-sequence", sequence,
#         "--protein-msa", "/app/ProteinHunter/results_boltz/BAND3_ECD/0_protein_hunter_design/B_env/msa.a3m",
#         "--flash_attention_implementation", "cudnn",
#         "--num-mpnn-samples", "4",
#         # "--percent-X", "50",
#         # "--gpu_device", "2",
#         "--output-dir", f"af3_ph_results/BAND3_ECD_boltzgen_binder_mpnn_4_{itr}",
#         "--include-rosetta-metrics"
#     ]

#     env = os.environ.copy()
#     env["GPU_ID"] = "1"
#     subprocess.run(cmd1, check=True, env=env)




# for itr, sequence in enumerate([
# # "MEEELLKKELEELEKEAKELLKTLSEEDKKRFEALYDEAVERAKTEGLEGLAYMYAVVAGLRAGASLRAYAAAREAALEASKLEDFEEALKAMREAAERAAAEEAARLAAEAA",
# # "SLEEAREGAAALARALAAALEEAAKLAGGGPEAGERSRALMDRLVALAAERVDEAQAAALRADAAALAAELGGSEEALVRLARRALRAYAETVADPEGRAYAEEAADNPAAAVEEAAAA",
# "EKEKKAEELIEKFREFIEWGRKEFEEFQKKGYKDISEFIKKAKEYIKDEEVKKALMLLLEKYYEKNKLPKDRDSLEDAILLAVLHPDAEELGEEAIREAVEA",
# "SVAIEALDRMLEAAREAVRRGRAGAERAYEVGQEEELALIESGEGGEVALEAVRRITQLAAAAARAVEERPDGEAEAAALLAEAERLAEEAKAAAEA",
# "MLRETGEWMEKLLGLPFLRSEDEFELAAEVVFNIARAGGDVFVETALEWTEEHKESKIYQLLGTAVEGGKAYYDSLYGSGVVTDEGEEALKKGADALIEADKAGYDILGIIKEIYEKAEEKKK",
# "MEESIERAKELARRVAEAMRAGEPVRFEGVAELDEEAAVRYLAEGMREAVLAGGGGEAGLAAVAALAAQAKTEVERKAAAAMALAYAAALLERGASLASVLGTFRAMAEAIGEENKAMQEGLEVLGEAVAANDAERAVRELERLIEELAK",
# "MIDELIKLAEEALKKSEEKKELAEEALELLKKLKKLIEEKSENEDELKKLLFEALAKIAELLKDEELAKKIIEELKKMAESEEEKKKAEEAIKKIKEAL",
# "MFEKAKAEVVALLKVAEDEERFEEARRAVLEAAEKALEFSKEELGEEVDKEEVQKLLKEAGELARELAESGEREHLLRAAALLHQALEEAEKLKEEKEKKIKEEEEK",
# "SEVEKFREEVIKLIKEAQTKKGEEQLKALEKLKKAIEEAGKSKELGTELAEAIIDLGTSKNTKIEKGKDTTTYTLTIELIGKEKKKKIFKITVTVREVDGKLHFVSATLEKGEEKYEVTHK",
# "MLARLPDMSEEEALEAFKEEGRRVVEELIARKDVEGLLAWADEAIALIESWTGASKRFRQVLLRVFDDIRLAAEVEDDLEVIREEALKAIENAGLVDSRVYAG"
# ]):
#     # Example 1: BAN3_Red_Blodd_Cell_Binder
#     cmd1 = [
#         "./run_designers.sh",
#         "--num-designs", "5",
#         "--num-mpnn-samples", "1",
#         "--num-cycles", "7",
#         "--binder-sequence", sequence,
#         "--protein-msa", "/app/ProteinHunter/results_boltz/BAND3_ECD/0_protein_hunter_design/B_env/msa.a3m",
#         "--flash_attention_implementation", "cudnn",
#         "--num-mpnn-samples", "4",
#         # "--percent-X", "50",
#         # "--gpu_device", "2",
#         "--output-dir", f"af3_ph_results/BAND3_ECD_boltz_ph_binder_{itr}",
#         "--include-rosetta-metrics"
#     ]

#     env = os.environ.copy()
#     env["GPU_ID"] = "2"
#     subprocess.run(cmd1, check=True, env=env)







# length = [50, 100, 200,300,400,500,600,700,800,900,1000]
# for length in length:
#     # Example 1: Uniform RNA generation
#     cmd1 = [
#         "./run_designers.sh",
#         "--num-designs", "20",
#         "--num-mpnn-samples", "1",
#         "--num-cycles", "7",
#         # "--protein-seq", "",
#         "--binder-type", "rna",
#         "--flash_attention_implementation", "cudnn",
#         "--output-dir", f"af3_ph_results/Uniform_RNA_generation_length_{length}",
#         "--percent-X", "100",
#         "--min-protein-length", str(length),
#         "--max-protein-length", str(length),
#         "--include-rosetta-metrics"
#     ]
#     env = os.environ.copy()
#     env["GPU_ID"] = "1"
#     subprocess.run(cmd1, check=True, env=env)





# length = [50, 100, 200,300,400,500,600,700,800,900,1000]
# for length in length:
#     # Example 1: Uniform RNA generation
#     cmd1 = [
#         "./run_designers.sh",
#         "--num-designs", "20",
#         "--num-mpnn-samples", "1",
#         "--num-cycles", "7",
#         "--binder-chain", "A,B",
#         # "--protein-seq", "",
#         "--binder-type", "dna",
#         "--flash_attention_implementation", "cudnn",
#         "--output-dir", f"af3_ph_results/Uniform_DNA_generation_length_{length}",
#         "--percent-X", "100",
#         "--min-protein-length", str(length),
#         "--max-protein-length", str(length),
#         "--include-rosetta-metrics"
#     ]
#     env = os.environ.copy()
#     env["GPU_ID"] = "0"
#     subprocess.run(cmd1, check=True, env=env)





# cmd = [
#     "./run_designers.sh",
#     "--num-designs", "20",
#     "--num-cycles", "7",
#     "--binder-type", "rna",
#     "--protein-seq", "MSLSTEATAKIVSEFGRDANDTGSTEVQVALLTAQINHLQGHFAEHKKDHHSRRGLLRMVSQRRKLLDYLKRKDVARYTQLIERLGLRR",
#     "--protein-msa", "mmseqs",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "50",
#     "--max-protein-length", "50",
#     "--percent-X", "50",
#     "--output-dir", "af3_ph_results/8BD5_RBP_binding_RNA_frac_X_50_length_50",
    
# ]

# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd, check=True, env=env)


# cmd = [
#     "./run_designers.sh",
#     "--num-designs", "20",
#     "--num-cycles", "7",
#     "--binder-type", "rna",
#     "--protein-seq", "GARASVLSGGELDKWEKIRLRPGGKKQYKLKHIVWASRELERFAVNPGLLETSEGCRQILGQLQPSLQTGSEELRSLYNTIAVLYCVHQRIDVKDTKEALDKIEEEQN",
#     "--protein-msa", "mmseqs",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "50",
#     "--max-protein-length", "50",
#     "--percent-X", "50",
#     "--output-dir", "af3_ph_results/7MRL_RBP_binding_RNA_frac_X_50_length_50",

# ]
# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd, check=True, env=env)



# # # Example 1: BAN3_Red_Blodd_Cell_Binder
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m:/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m:/app/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/1TNF_binder_test",
#     "--protein-id", "B:C:D",
# ]

# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd1, check=True, env=env)


# # Example 3: Human_RFK_Q969G6_msa_test
# cmd3 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/PDL1_VEGF_binder_2/0_protein_hunter_design/B_env/msa.a3m:/app/ProteinHunter/results_boltz/PDL1_VEGF_binder_2/0_protein_hunter_design/C_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/PDL1_VEGF_binder_multi_chain_percent_2",
#     "--protein-id", "B:C",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "4"
# subprocess.run(cmd3, check=True, env=env)




# # Example 3: Human_RFK_Q969G6_msa_test
# cmd3 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/PDL1_VEGF_binder_2/0_protein_hunter_design/B_env/msa.a3m:/app/ProteinHunter/results_boltz/PDL1_VEGF_binder_2/0_protein_hunter_design/C_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "100",
#     "--high-iptm-threshold", "0.7",
#     "--high-plddt-threshold", "0.8",
#     "--high-ipsae-threshold", "0.7",
#     "--min-protein-length", "160",
#     "--max-protein-length", "200",
#     "--output-dir", "af3_ph_results/PDL1_VEGF_binder_multi_chain_length_160_to_200",
#     "--protein-id", "B:C",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "1"
# subprocess.run(cmd3, check=True, env=env)


# # Example 2: Human ORM2_P19652_msa_test
# cmd2 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "7",
#     "--num-mpnn-samples", "3",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/Human_ORM2_P19652_msa_test/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/Human_ORM2_P19652_msa_test_percent_X_90_v5",
#     "--percent-X", "90",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "0"
# subprocess.run(cmd2, check=True, env=env)

# # Example 3: Human_RFK_Q969G6_msa_test
# cmd3 = [
#     "./run_designers.sh",
#     "--num-designs", "40",
#     "--num-mpnn-samples", "1",
#     "--num-mpnn-samples", "3",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/Human_RFK_Q969G6_msa_test/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "80",
#     "--output-dir", "af3_ph_results/Human_RFK_Q969G6_msa_test_percent_X_80",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd3, check=True, env=env)


# ## 4HBT
# cmd3 = [
#     "./run_designers.sh",
#     "--num-designs", "40",
#     "--num-mpnn-samples", "3",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/msas/4HBT_msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "80",
#     "--output-dir", "af3_ph_results/4HBT_binder",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd3, check=True, env=env)



# ## 3RXW
# cmd3 = [
#     "./run_designers.sh",
#     "--num-designs", "40",
#     "--num-mpnn-samples", "3",
#     "--num-cycles", "5",
#     "--protein-msa", "/app/ProteinHunter/msas/3RXW_msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "80",
#     "--output-dir", "af3_ph_results/3RXW",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd3, check=True, env=env)




# # ## 1NB0

# cmd3 = [
#     "./run_designers.sh",
#     "--num-designs", "40",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--binder-sequence", "SLLEKAEEKIKEAEKLLEEIEKNKDKYTPQEAHDRLNELLGEAHELLLEVKLKKGIKLTLEEFRGSVPVDDNDLDKILETAKNIIEYLKKELEELKK",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/1nb0_boltzgen_failed_design_1/0_protein_hunter_design/B_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "80",
#     "--output-dir", "af3_ph_results/test",
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd3, check=True, env=env)






# # ## 1NB0

# targets =[
# # '6m z1',
# #  '4hbt',
# #  '3rxw',
# #  '1btl',
# #  'target_1',
# #  'target_2',
#  'target_3',
# #  'target_4',
# #  'target_5'
# ]


# sequences = [
#     # 'QTSAVQQKLAALEKSSGGRLGVALIDTADNTQVLYRGDERFPMCSTSKVMAAAAVLKQSETQKQLLNQPVEIKPADLVNYNPIAEKHVNGTMTLAELSAAALQYSDNTAMNKLIAQLGGPGGVTAFARAIGDETFRLDRTEPTLNTAIPGDPRDTTTPRAMAQTLRQLTLGHALGETQRAQLVTWLKGNTTGAASIRAGLPTSWTVGDKTGSGDYGTTNDIAVIWPQGRAPLVLVTYFTQPQQNAESRRDVLASAARIIAEGL',
#     # 'QTADVQQKLAELERQSGGRLGVALINTADNSQILYRADERFAMCSTSKVMAAAAVLKKSESEPNLLNQRVEIKKSDLVNYNPIAEKHVNGTMSLAELSAAALQYSDNVAMNKLIAHVGGPASVTAFARQLGDETFRLDRTEPTLNTAIPGDPRDTTSPRAMAQTLRNLTLGKALGDSQRAQLVTWMKGNTTGAASIQAGLPASWVVGDKTGSGGYGTTNDIAVIWPKDRAPLILVTYFTQPQPKAESRRDVLASAAKIVTDGL',
#     # 'TNLVAEPFAKLEQDFGGSIGVYAMDTGSGATVSYRAEERFPLCSSFKGFLAAAVLARSQQQAGLLDTPIRYGKNALVPWSPISEKYLTTGMTVAELSAAAVQYSDNAAANLLLKELGGPAGLTAFMRSIGDTTFRLDRWELELNSAIPGDARDTSSPRAVTESLQKLTLGSALAAPQRQQFVDWLKGNTTGNHRIRAAVPADWAVGDKTGTCGVYGTANDYAVVWPTGRAPIVLAVYTRAPNKDDKHSEAVIAAAARLALEGLG',
#     # 'HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRIDAGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPVAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW',
#     # 'LPDLKIEKLDEGVYVHTSFEEVNGWGVVPKHGLVVLVNAEAYLIDTPFTAKDTEKLVTWFVERGYKIKGSISSHFHSDSTGGIEWLNSRSIPTYASELTNELLKKDGKVQATNSFSGVNYWLVKNKIEVFYPGPGHTPDNVVVWLPERKILFGGCFIKPYGLGNLGDANIEAWPKSAKLLKSKYGKAKLVVPSHSEVGDASLLKLTLEQAVKGLNE',
#     # 'GPGDQRFGDLVFRQLAPNVWQHTSYLDMPGFGAVASNGLIVRDGGRVLVVDTAWTDDQTAQILNWIKQEINLPVALAVVTHAHQDKMGGMDALHAAGIATYANALSNQLAPQEGMVAAQHSLTFAANGWVEPATAPNFGPLKVFYPGPGHTSDNITVGIDGTDIAFGGCLIKDSKAKSLGNLGDADTEHYAASARAFGAAFPKASMIVMSHSAPDSRAAITHTARMADKLR',
#     'EYPTVSEIPVGEVRLYQIADGVWSHIATQSFDGAVYPSNGLIVRDGDELLLIDTAWGAKNTAALLAEIEKQIGLPVTRAVSTHFHDDRVGGVDVLRAAGVATYASPSTRRLAEVEGNEIPTHSLEGLSSSGDAVRFGPVELFYPGAAHSTDNLVVYVPSASVLYGGCAIYELSRTSAGNVADADLAEWPTSIERIQQHYPEAQFVIPGHGLPGGLDLLKHTTNVVKAHTNRS',
#     # 'APQQINDIVHRTITPLIEQQKIPGMAVAVIYQGKPYYFTWGYADIAKKQPVTQQTLFELGSVSKTFTGVLGGDAIARGEIKLSDPTTKYWPELTAKQWNGITLLHLATYTAGGLPLQVPDEVKSSSDLLRFYQNWQPAWAPGTQRLYANSSIGLFGALAVKPSGLSFEQAMQTRVFQPLKLNHTWINVPPAEEKNYAWGYREGKAVHVSPGALDAEAYGVKSTIEDMARWVQSNLKPLDINEKTLQQGIQLAQSRYWQTGDMYQGLGWEMLDWPVNPDSIINGSDNKIALAARPVKAITPPTPAVRASWVHKTGATGGFGSYVAFIPEKELGIVMLANKNYPNPARVDAAWQILNALQ',
#     # 'WQENKSWNAHFTEHKSQGVVVLWNENKQQGFTNNLKRANQAFLPASTFKIPNSLIALDLGVVKDEHQVFKWDGQTRDIATWNRDHNLITAMKYSVVPVYQEFARQIGEARMSKMLHAFDYGNEDISGNVDSFWLDGGIRISATEQISFLRKLYHNKLHVSERSQRIVKQAMLTEANGDYIIRAKTGYSTRIEPKIGWWVGWVELDDNVWFFAMNMDMPTSDGLGLRQAITKEVLKQEKIIP'
#     ]


# for target, sequence in zip(targets, sequences):
#     cmd3 = [
#         "./run_designers.sh",
#         "--num-designs", "40",
#         "--num-mpnn-samples", "5",
#         "--num-cycles", "5",
#         "--protein-seq", sequence,
#         "--protein-msa", "make",
#         "--flash_attention_implementation", "cudnn",
#         "--percent-X", "80",
#         "--output-dir", f"af3_ph_results/{target}_omega_loop_v2",
#         "--include-rosetta-metrics"
#     ]
#     env = os.environ.copy()
#     env["GPU_ID"] = "1"
#     subprocess.run(cmd3, check=True, env=env)




# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "50",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/unconditional_two_chains"
#     "--include-rosetta-metrics"
# ]
# env = os.environ.copy()
# env["GPU_ID"] = "0"
# subprocess.run(cmd1, check=True, env=env)


## small molecule

# # Example 1: 6CZI DFHBI
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-cycles", "7",
#     "--flash_attention_implementation", "cudnn",
#     "--ligand-id", "B",
#     "--ligand-ccd", "38E",
#     "--num-mpnn-samples", "4",
#     "--min-protein-length", "140",
#     "--max-protein-length", "160",
#     "--output-dir", "af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_140_160_round_2",
#     "--include-rosetta-metrics"
# ]

# env = os.environ.copy()
# env["GPU_ID"] = "1"
# subprocess.run(cmd1, check=True, env=env)
# Example 1: 6CZI DFHBI
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-cycles", "7",
#     "--flash_attention_implementation", "cudnn",
#     "--ligand-id", "B",
#     "--ligand-ccd", "38E",
#     "--num-mpnn-samples", "4",
#     "--percent-X", "90",
#     "--min-protein-length", "140",
#     "--max-protein-length", "160",
#     "--output-dir", "af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_140_160_round_4_percent_X_90",
#     "--include-rosetta-metrics"
# ]

# env = os.environ.copy()
# env["GPU_ID"] = "0"
# subprocess.run(cmd1, check=True, env=env)



# # Example 1: 6CZI DFHBI
# cmd1 = [
#     "./run_designers.sh",
#     "--num-designs", "100",
#     "--num-cycles", "6",
#     "--flash_attention_implementation", "cudnn",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/PDL1_ATP_binder/0_protein_hunter_design/B_env/msa.a3m",
#     "--ligand-id", "C",
#     "--ligand-ccd", "ATP",
#     "--num-mpnn-samples", "3",
#     "--min-protein-length", "95",
#     "--max-protein-length", "140",
#     "--output-dir", "af3_ph_results/PDL1_ATP_binder_mpnn_3_length_95_140",
#     "--include-rosetta-metrics"
# ]

# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd1, check=True, env=env)


# print("Running Example 1: PDL1_ATP_binder_mpnn_3_length_95_140")
# # Example 1: 6CZI DFHBI
# cmd1 = [
#     "./run_designers_advanced.sh",
#     "--num-designs", "100",
#     "--num-cycles", "6",
#     "--flash_attention_implementation", "cudnn",
#     "--protein-msa", "/app/ProteinHunter/results_boltz/PDL1_ATP_binder/0_protein_hunter_design/B_env/msa.a3m",
#     "--ligand-id", "C",
#     "--ligand-ccd", "ATP",
#     "--num-mpnn-samples", "3",
#     "--min-protein-length", "95",
#     "--max-protein-length", "140",
#     "--output-dir", "af3_ph_results/PDL1_ATP_binder_mpnn_3_length_95_140_v2",
#     "--include-rosetta-metrics"
# ]

# env = os.environ.copy()
# env["GPU_ID"] = "2"
# subprocess.run(cmd1, check=True, env=env)
