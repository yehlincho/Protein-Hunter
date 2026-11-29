import os
import sys
import alphafold3.cpp

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
model_dir = "/home/jupyter-yehlin/alphafold3/models"

from af3_ph.designer import main

# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--num-designs", "300",
#     "--num-cycles", "7",
#     "--flash_attention_implementation", "cudnn",
#     "--ligand-id", "B",
#     "--ligand-smiles", "CCCCCCCCCCCCCCC[C@H]([C@H](CO[C@H]1[C@@H]([C@H]([C@@H]([C@H](O1)CO)O[C@H]2[C@@H]([C@H]([C@H]([C@H](O2)CO)O)O[C@@]3(C[C@@H]([C@H](C(O3)[C@@H]([C@@H](CO)O)O)NC(=O)C)O)C(=O)O)O)O)O)NC(=O)CCCCCCCCCCC)O",
#     "--num-mpnn-samples", "2",
#     "--percent-X", "80",
#     "--min-protein-length", "150",
#     "--max-protein-length", "180",
#     "--bias-start", "A:-0.8",
#     "--bias-end", "A:0.0", 
#     "--temperature-start", "0.1",
#     "--selection-metric", "iptm",
#     "--high-iptm-threshold", "0.8",
#     "--output-dir", "af3_ph_results/GM3_binder_length_140_to_160_percent_X_80",
# ]
# main()


# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--num-designs", "300",
#     "--num-cycles", "7",
#     "--flash_attention_implementation", "cudnn",
#     "--ligand-id", "B",
#     "--ligand-smiles", "CC(=O)N[C@@H]1[C@H](C[C@@](O[C@H]1[C@@H]([C@@H](CO)O)O)(C(=O)O)O[C@H]2[C@H]([C@H](O[C@H]([C@@H]2O)O[C@@H]3[C@H](O[C@H]([C@@H]([C@H]3O)O)O)CO)CO)O)O",
#     "--num-mpnn-samples", "2",
#     "--percent-X", "65",
#     "--min-protein-length", "150",
#     "--max-protein-length", "180",
#     "--bias-start", "A:-0.8",
#     "--bias-end", "A:0.0", 
#     "--temperature-start", "0.1",
#     "--selection-metric", "iptm",
#     "--high-iptm-threshold", "0.85",
#     "--output-dir", "af3_ph_results/GM3_carbohydrate_portin_binder_length_150_to_200_percent_X_65",
# ]
# main()


 

# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--output-dir", "af3_ph_results/MET_length_120_to_140_percent_X_65",
#     "--num-designs", "200",   
#     "--num-cycles", "6",
#     "--num-mpnn-samples", "2",
#     "--protein-seq", "MKYQLPNFTAETPIQNVILHEHHIFLGATNYIYVLNEEDLQKVAEYKTGPVLEHPDCFPCQDCSSKANLSGGVWKDNINMALVVDTYYDDQLISCGSVNRGTCQRHVFPHNHTADIQSEVHCIFSPQIEEPSQCPDCVVSALGAKVLSSVKDRFINFFVGNTINSSYFPDHPLHSISVRRLKETKDGFMFLTDQSYIDVLPEFRDSYPIKYVHAFESNNFIYFLTVQRETLDAQTFHTRIIRFCSINSGLHSYMEMPLECILTEKRKKRSTKKEVFNILQAAYVSKPGAQLARQIGASLNDDILFGVFAQSKPDSAEPMDRSAMCAFPIKYVNDFFNKIVNKNNVRCLQHFYGPNHEHCFNRTLLRNSSGCEARRDEYRTEFTTALQRVDLFMGQFSEVLLTSISTFIKGDLTIANLGTSEGRFMQVVVSRSGPSTPHVNFLLDSHPVSPEVIVEHTLNQNGYTLVITGKKITKIPLNGLGCRHFQSCSQCLSAPPFVQCGWCHDKCVRSEECLSGTWTQQICLPA",
#     "--protein-msa", "mmseqs",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "65",
#     "--min-protein-length", "120",
#     "--max-protein-length", "140",
#     "--bias-start", "A:-0.5",
#     "--bias-end", "A:0.0", 
#     "--temperature-start", "0.1",
# ]
# main()





# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--output-dir", "af3_ph_results/EGFR_MET_length_120_to_140_percent_X_70_v4",
#     "--num-designs", "300",   
#     "--num-cycles", "6",
#     "--num-mpnn-samples", "2",
#     "--percent-X", "65",
#     "--protein-seq", "RKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVS:MKYQLPNFTAETPIQNVILHEHHIFLGATNYIYVLNEEDLQKVAEYKTGPVLEHPDCFPCQDCSSKANLSGGVWKDNINMALVVDTYYDDQLISCGSVNRGTCQRHVFPHNHTADIQSEVHCIFSPQIEEPSQCPDCVVSALGAKVLSSVKDRFINFFVGNTINSSYFPDHPLHSISVRRLKETKDGFMFLTDQSYIDVLPEFRDSYPIKYVHAFESNNFIYFLTVQRETLDAQTFHTRIIRFCSINSGLHSYMEMPLECILTEKRKKRSTKKEVFNILQAAYVSKPGAQLARQIGASLNDDILFGVFAQSKPDSAEPMDRSAMCAFPIKYVNDFFNKIVNKNNVRCLQHFYGPNHEHCFNRTLLRNSSGCEARRDEYRTEFTTALQRVDLFMGQFSEVLLTSISTFIKGDLTIANLGTSEGRFMQVVVSRSGPSTPHVNFLLDSHPVSPEVIVEHTLNQNGYTLVITGKKITKIPLNGLGCRHFQSCSQCLSAPPFVQCGWCHDKCVRSEECLSGTWTQQICLPA",
#     "--protein-msa", "mmseqs",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "120",
#     "--max-protein-length", "140",
#     "--bias-start", "A:-0.5",
#     "--bias-end", "A:0.0", 
#     "--temperature-start", "0.1",
# ]
# main()



# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--output-dir", "af3_ph_results/RBX1_2LGV_binder_length_80_to_130_msa_2",
#     "--num-designs", "200",
#     "--num-cycles", "6",
#     "--num-mpnn-samples", "2",
#     "--protein-seq", "MAAAMDVDTPSGTNSGAGKKRFEVKKWNAVALWAWDIVVDNCAICRNHIMDLCIECQANQASATSEECTVAWGVCNHAFHFHCISRWLKTRQVCPLDNREWEFQKYGH",
#     "--protein-msa", "mmseqs",
#     # "--template-path", "/home/jupyter-yehlin/ProteinHunter/experiments/2lgv.cif",
#     # "--template-chain-id", "A",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "80",
#     "--max-protein-length", "130",
#     "--bias-start", "A:-0.7",
#     "--bias-end", "A:0.0", 
#     "--temperature-start", "0.1",
# ]
# main()



# # AF3 protein binder design
# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--num-designs", "400",
#     "--num-cycles", "7",
#     "--num-mpnn-samples", "2",
#     "--output-dir", "af3_ph_results/8BWR_P2E_binder_mpnn_3_length_140_to_160_55_to_75_percent_X_v6_revised_iptm",
#     "--ligand-ccd", "P2E",
#     "--min-protein-length", "140",
#     "--max-protein-length", "160",
#     "--min-percent-X", "55",
#     "--max-percent-X", "75",
#     "--selection-metric", "iptm",
#     "--high-iptm-threshold", "0.8",
#     "--flash_attention_implementation", "cudnn",
#     "--bias-start", "A:-0.7",
#     "--bias-end", "A:0",
# ]
# main()

# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--output-dir", "af3_ph_results/6MGP_CD137_4JJH_nectin_length_90_to_140",
#     "--num-designs", "200",   
#     "--num-cycles", "6",
#     "--num-mpnn-samples", "2",
#     "--protein-seq", "QDPCSNCPAGTFCDNNRNQICSPCPPNSFSSAGGQRTCDICRQCKGVFRTRKECSSTSNAECDCTPGFHCLGAGCSMCEQDCKQGQELTKKGCKDCCFGTFNDQKRGICRPWTNCSLDGKSVLVNGTKERDVVCGPSPENLYFQ:QDYGGGELETSDVVTVVLGQDAKLPCFYRGDSGEQVGQVAWARVDAGEGAQELALLHSKYGLHVSPAYEGRVEQPPPPRNPLDGSVLLRNAVQADEGEYECRVSTFPAGSFQARLRLRVLVPPLPSLAENLYF",
#     "--protein-msa", "mmseqs",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "90",
#     "--max-protein-length", "140",
#     "--bias-start", "A:-0.5",
#     "--bias-end", "A:0.0", 
#     "--temperature-start", "0.1",
# ]
# main()




# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--output-dir", "af3_ph_results/BAND3_ECD_binder_length_60_to_120_msa",
#     "--num-designs", "100",
#     "--num-cycles", "6",
#     "--num-mpnn-samples", "2",
#     "--protein-seq", "GLVRDIRRRYPYYLSDITDAFSPQVLAAVIFIYFAALSPAITFGGLLGEKTRNQMGVSELLISTAVQGILFALLGAQPLLVVGFSGPLLVFEEAFFSFCETNGLEYIVGRVWIGFWLILLVVLVVAFEGSFLVRFISRYTQEIFSFLISLIFIYETFSKLIKIFQDHPLQKTYNYNVLMVPKPQGPLPNTALLSLVLMAGTFFFAMMLRKFKNSSYFPGKLRRVIGDFGVPISILIMVLVDFFIQDTYTQKLSVPDGFKVSNSSARGWVIHPLGLRSEFPIWMMFASALPALLVFILIFLESQITTLIVSKPERKMVKGSGFHLDLLLVVGMGGVAALFGMPWLSATTVRSVTHANALTVMGKASTPGAAAQIQEVKEQRISGLLVAVLVGLSILMEPILSRIPLAVLFGIFLYMGVTSLSGIQLFDRILLLFKPPKYHPDVPYVKRVKTWRMHLFTGIQIICLAVLWVVKSTPASLALPFVLILTVPLRRVLLPLIFRNVELQCLD",
#     "--protein-msa", "mmseqs",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "60",
#     "--max-protein-length", "120",
#     "--bias-start", "A:-0.5",
#     "--bias-end", "A:0.0", 
#     "--temperature-start", "0.1",
# ]
# main()




# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--output-dir", "af3_ph_results/BAND3_ECD_binder_length_60_to_120_template",
#     "--num-designs", "100",
#     "--num-cycles", "6",
#     "--num-mpnn-samples", "2",
#     "--template-path", "/home/jupyter-yehlin/ProteinHunter/experiments/band3_targets/Band3_AF2_ECD_16982076_0001_best_relaxed.pdb",
#     "--template-chain-id", "A",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "60",
#     "--max-protein-length", "120",
#     "--percent-X", "80",
#     "--bias-start", "A:-0.5",
#     "--bias-end", "A:0.0", 
#     "--temperature-start", "0.1",
#     # "--include-rosetta-metrics",
# ]
# main()


# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--num-designs", "100",
#     "--num-cycles", "7",
#     "--flash_attention_implementation", "cudnn",
#     "--ligand-id", "B",
#     "--ligand-ccd", "38E",
#     "--num-mpnn-samples", "4",
#     "--min-protein-length", "140",
#     "--max-protein-length", "160",
#     "--output-dir","af3_ph_results/6CZI_DFHBI_binder",
#     "--include-rosetta-metrics",
# ]

# main()

# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--small_bfd_database_path", small_bfd_database_path,
#     "--uniref90_database_path", uniref90_database_path,
#     "--pdb_database_path", pdb_database_path,
#     "--num-designs", "30",
#     "--num-cycles", "7",
#     "--num-mpnn-samples", "4",
#     "--nucleic-seq", "GATGTGCAGATCTGCACATC:GATGTGCAGATCTGCACATC",
#     "--nucleic-type", "dna",
#     "--nucleic-id", "B:C",
#     # "--protein-msa", "mmseqs",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "90",
#     "--max-protein-length", "140",
#     "--percent-X", "100",
#     "--output-dir", "af3_ph_results/1L3L_binder_ipsae_selection",
#     # "--selection-metric", "iptm",
# ]
# main()


# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--num-designs", "600",
#     "--num-cycles", "7",
#     "--flash_attention_implementation", "cudnn",
#     "--ligand-id", "B",
#     "--ligand-ccd", "38E",
#     "--num-mpnn-samples", "2",
#     "--percent-X", "90",
#     "--min-protein-length", "120",
#     "--max-protein-length", "136",
#     "--output-dir", "af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_alanine_bias_v4",
#     "--include-rosetta-metrics",
#     "--bias-start", "A:-0.7",
#     "--bias-end", "A:0.0",
# ]
# main()


# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--small_bfd_database_path", small_bfd_database_path,
#     "--uniref90_database_path", uniref90_database_path,
#     "--pdb_database_path", pdb_database_path,
#     "--num-designs", "30",
#     "--num-cycles", "7",
#     "--num-mpnn-samples", "4",
#     "--protein-seq", "MQVSKKLIAQRVFAEFLCSCIFGFAVYSAILNTKSEEVSVSGTTVGLTVGFSGIALIYTFADHSVAHFNPAITISTILTGKIEIAMGICYVCAQLIGFLVASLLVVVCFPYGYSETLELITPAKVTEDLSTTSLFFTEFILSFILVFVAFEVGINAVREPGVTLFIGEPQKDRSILAPLTIGLTLGFLGFLASTTSGGAFNPGIVFGPAILGSNYSDFWVYIVSELSGGLLGALVQVFLLFK",
#     "--protein-msa", "mmseqs",
#     "--flash_attention_implementation", "cudnn",
#     "--min-protein-length", "90",
#     "--max-protein-length", "140",
#     "--percent-X", "100",
#     "--output-dir", "af3_ph_results/EhAQP_binder",
# ]
# main()


# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--num-designs", "200",
#     "--num-cycles", "7",
#     "--flash_attention_implementation", "cudnn",
#     "--ligand-id", "B",
#     "--ligand-ccd", "STR",
#     "--num-mpnn-samples", "3",
#     "--percent-X", "90",
#     "--min-protein-length", "140",
#     "--max-protein-length", "160",
#     "--output-dir", "af3_ph_results/Progesterone_STR_binder_mpnn_2_length_140_160_percent_X_90_v3",
#     "--include-rosetta-metrics"
# ]
# main()

# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--small_bfd_database_path", small_bfd_database_path,
#     "--uniref90_database_path", uniref90_database_path,
#     "--pdb_database_path", pdb_database_path,
#     "--num-designs", "50",
#     "--num-cycles", "6",
#     "--flash_attention_implementation", "cudnn",
#     "--num-mpnn-samples", "3",
#     "--min-protein-length", "100",
#     "--max-protein-length", "150",
#     "--percent-X", "50",
#     "--protein-msa", "/home/jupyter-yehlin/ProteinHunter/results_boltz/PDL1_VEGF_binder_2/0_protein_hunter_design/B_env/msa.a3m:/home/jupyter-yehlin/ProteinHunter/results_boltz/PDL1_VEGF_binder_2/0_protein_hunter_design/C_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--output-dir", "af3_ph_results/PDL1_VEGF_binder_multi_chain_percent_X50",
#     "--protein-id", "B:C",
#     "--include-rosetta-metrics"
# ]
# main()



# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--small_bfd_database_path", small_bfd_database_path,
#     "--uniref90_database_path", uniref90_database_path,
#     "--pdb_database_path", pdb_database_path,
#     "--num-designs", "100",
#     "--num-mpnn-samples", "1",
#     "--num-cycles", "5",
#     "--protein-msa", "/home/jupyter-yehlin/ProteinHunter/results_boltz/PDL1_VEGF_binder_2/0_protein_hunter_design/C_env/msa.a3m",
#     "--flash_attention_implementation", "cudnn",
#     "--percent-X", "100",
#     "--high-iptm-threshold", "0.7",
#     "--high-plddt-threshold", "0.8",
#     "--high-ipsae-threshold", "0.7",
#     "--min-protein-length", "100",
#     "--max-protein-length", "130",
#     "--output-dir", "af3_ph_results/PDL1_rosetta_test",
#     "--include-rosetta-metrics"
# ]
# main()


sys.argv = [
    "af3_ph/designer.py",
    "--model_dir", model_dir,
    "--num-designs", "1000",
    "--num-mpnn-samples", "2",
    "--num-cycles", "7",
    # "--template-path", "/home/jupyter-yehlin/ProteinHunter/1TNF.cif",
    # "--template-chain-id", "A:B:C",
    "--protein-msa", "/home/jupyter-yehlin/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m:/home/jupyter-yehlin/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m:/home/jupyter-yehlin/ProteinHunter/results_boltz/1TNF_mix_aa/0_protein_hunter_design/B_env/msa.a3m",
    "--flash_attention_implementation", "cudnn",
    "--percent-X", "70",
    "--bias-start", "A:-0.8",
    "--bias-end", "A:0.0",
    "--temperature-start", "0.1",
    "--temperature-end", "0.01",
    "--high-iptm-threshold", "0.65",
    "--high-plddt-threshold", "0.8",
    "--high-ipsae-threshold", "0.5",
    "--min-protein-length", "110",
    "--max-protein-length", "135",
    "--output-dir", "af3_ph_results/1TNF_binder_4_percent_X_70_alanine_bias_msa_v5_length_110_135_v5",
    "--include-rosetta-metrics"
]
main()


# sys.argv = [
#     "af3_ph/designer.py",
#     "--model_dir", model_dir,
#     "--small_bfd_database_path", small_bfd_database_path,
#     "--uniref90_database_path", uniref90_database_path,
#     "--pdb_database_path", pdb_database_path,
#     "--num-designs", "100",
#     "--num-cycles", "7",
#     "--flash_attention_implementation", "cudnn",
#     "--ligand-id", "B",
#     "--ligand-smiles", "CC(=O)C1CCC2C3CCC4=C/C(=N/OCC(=O)NCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCNC(=O)CCCCC5[C@]6([H])[C@]([H])(CS5)NC(=O)N6)/CCC4(C)C3CCC12C",
#     "--num-mpnn-samples", "3",
#     "--percent-X", "90",
#     "--min-protein-length", "140",
#     "--max-protein-length", "160",
#     "--output-dir", "af3_ph_results/Progesterone_STR_biotin_smiles_binder_mpnn_2_length_140_160_percent_X_90",
#     "--include-rosetta-metrics"
# ]
# main()



