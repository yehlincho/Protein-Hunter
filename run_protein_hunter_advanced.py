import os
import subprocess

boltz_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "boltz_ph", "design_advanced.py"))
chai_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "chai_ph", "design_advanced.py"))


# motif scaffolding design
cmd = [
    "python", boltz_ph_script_path,
    "--gpu_id", "1",
    "--name", "3RY2_biotin_three_motifs_fix_active_site",
    "--num_designs", "40",
    "--num_cycles", "6",
    "--seq", "AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS",  # A 120-residue sequence from which motifs are taken
    "--ligand_ccd", "BTN",
    "--min_protein_length", "140",
    "--max_protein_length", "160",
    "--motif_scaffolding",
    "--alanine_bias",
    "--alanine_bias_start", "-1",
    "--alanine_bias_end", "0",
    "--motif_positions", "9-17,29-39,67-116",
    "--motif_fixed_positions", "11,15,31,33,35,37,67,76,78,96,108,116",
    "--gap_between_motifs", "8",
    "--template_path", "3RY2",
    "--template_cif_chain_id", "A",
    "--plot",
]
subprocess.run(cmd, check=True)





# motif scaffolding design
cmd = [
    "python", boltz_ph_script_path,
    "--gpu_id", "1",
    "--name", "3RY2_biotin_two_motifs",
    "--num_designs", "20",
    "--num_cycles", "6",
    "--seq", "AEAGITGTWYNQLGSTFIVTAGADGALTGTYESAVGNAESRYVLTGRYDSAPATDGSGTALGWTVAWKNNYRNAHSATTWSGQYVGGAEARINTQWLLTSGTTEANAWKSTLVGHDTFTKVKPSAAS",  # A 120-residue sequence from which motifs are taken
    "--ligand_ccd", "BTN",
    "--min_protein_length", "140",
    "--max_protein_length", "160",
    "--motif_scaffolding",
    "--alanine_bias",
    "--alanine_bias_start", "-2",
    "--alanine_bias_end", "0",
    "--motif_positions", "11-37,67-116",
    "--gap_between_motifs", "8",
    "--template_path", "3RY2",
    "--template_cif_chain_id", "A",
    "--plot",
]
subprocess.run(cmd, check=True)
