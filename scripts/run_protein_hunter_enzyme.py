import os
import subprocess
import yaml

boltz_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "boltz_ph", "design.py"))
chai_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chai_ph", "design.py"))


name = "5GJP_N2P_PLP_monomer_1_plus_loop_2_trial5_fix_active_sites_test"
# motif scaffolding design with reversed second motif
# Order: motif1 (1-350) -> linker -> motif2_reversed (734-640, reversed)
# This creates a connection from position 350 to position 734 via a linker
cmd = [
    "python", boltz_ph_script_path,
    "--gpu_id", "2",
    "--name", f"{name}",
    "--num_designs", "30",
    "--num_cycles", "6",
    "--num_mpnn_samples", "1",
    "--seq", "MKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKMKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKK",  # A 120-residue sequence from which motifs are taken
    "--ligand_ccd", "PLP,N2P",
    "--min_protein_length", "421",
    "--max_protein_length", "421",
    "--motif_scaffolding",
    "--alanine_bias",
    "--alanine_bias_start", "-1.0",
    "--alanine_bias_end", "0",
    # Reversed motif: 734-640 (start > end) indicates reverse direction
    # This will reverse both the sequence and the template coordinates
    "--motif_positions", "45-350,640-734",  # Define the motif regions
    "--motif_fixed_positions", "49,  51,  52,  70,  93, 136, 171, 173, 174, 175, 209, 210, 211,212, 247, 248, 249, 250, 251, 287, 290, 291, 344, 348, 663, 696,697, 733",
    "--gap_between_motifs", "20",
    "--exclude_terminal_gaps",
    "--template_path", "/home/jupyter-yehlin/ProteinHunter/mllenzyme/5GJP_combined_no_ligand.pdb",
    "--template_cif_chain_id", "A",
    "--high_iptm_threshold", "0.5",
    "--plot",
]


# Save command as YAML
results_dir = f"results/boltz/{name}"
os.makedirs(results_dir, exist_ok=True)

# Convert cmd list to dict for YAML
cmd_dict = {"command": cmd}
yaml_path = os.path.join(results_dir, "command.yaml")
with open(yaml_path, 'w') as f:
    yaml.dump(cmd_dict, f, default_flow_style=False)

subprocess.run(cmd, check=True)



# # motif scaffolding design
# cmd = [
#     "python", boltz_ph_script_path,
#     "--gpu_id", "1",
#     "--name", "5GJP_N2P_PLP_motifs_5_cutoff_0209_fix_fragment_errors",
#     "--num_designs", "30",
#     "--num_cycles", "6",
#     "--num_mpnn_samples", "3",
#     "--seq", "MKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAVMKNFRLSEKEVKTLAKRIPTPFLVASLDKVEENYQFMRRHLPRAGVFYAMKANPTPEILSLLAGLGSHFDVASAGEMEILHELGVDGSQMIYANPVKDARGLKAAADYNVRRFTFDDPSEIDKMAKAVPGADVLVRIAVRNNKALVDLNTKFGAPVEEALDLLKAAQDAGLHAMGICFHVGSQSLSTAAYEEALLVARRLFDEAEEMGMHLTDLDIGGGFPVPDAKGLNVDLAAMMEAINKQIDRLFPDTAVWTEPGRYMCGTAVNLVTSVIGTKTRGEQPWYILDEGIYGCFSGIMYDHWTYPLHCFGKGNKKPSTFGGPSCDGIDVLYRDFMAPELKIGDKVLVTEMGSYTSVSATRFNGFYLAPTIIFEDQPEYAARLTEDDDVKKKAAV",  # A 120-residue sequence from which motifs are taken
#     "--ligand_ccd", "PLP,N2P",
#     "--min_protein_length", "320",
#     "--max_protein_length", "360",
#     "--motif_scaffolding",
#     "--alanine_bias",
#     "--alanine_bias_start", "-0.5",
#     "--alanine_bias_end", "0",
#     "--motif_positions", "49-70, 93-178, 206-214, 245-254, 285-293, 342-350, 640-710",
#     "--motif_fixed_positions", "49,  51,  52,  70,  93, 136, 171, 173, 174, 175, 209, 210, 211,212, 247, 248, 249, 250, 251, 287, 290, 291, 344, 348, 663, 696,697, 733",
#     "--gap_between_motifs", "8",
#     "--template_path", "/home/jupyter-yehlin/ProteinHunter/mllenzyme/5GJP_combined_no_ligand.pdb",
#     "--template_cif_chain_id", "A",
#     "--plot",
# ]

# # Save command as YAML
# import yaml
# name = "5GJP_N2P_PLP_motifs_5_cutoff_0209"
# results_dir = f"results/boltz/{name}"
# os.makedirs(results_dir, exist_ok=True)

# # Convert cmd list to dict for YAML
# cmd_dict = {"command": cmd}
# yaml_path = os.path.join(results_dir, "command.yaml")
# with open(yaml_path, 'w') as f:
#     yaml.dump(cmd_dict, f, default_flow_style=False)

# subprocess.run(cmd, check=True)


# python run_validation_example.py --design-model boltz \
#     --design-output-dir  /home/jupyter-yehlin/ProteinHunter/results_boltz/5GJP_N2P_PLP_monomer_1_plus_loop_2_trial5_fix_active_sites_test \
#     --validate-with chai --device cuda:0

