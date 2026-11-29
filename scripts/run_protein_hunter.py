import os
import subprocess

boltz_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "boltz_ph", "design.py"))
chai_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chai_ph", "design.py"))


# Protein Hunter (Boltz Edition ⚡)
# protein binding design
cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "2",
    "--num_cycles", "7",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "mmseqs",
    "--gpu_id", "0",
    "--name", "PDL1_mix_aa",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--high_iptm_threshold", "0.7",
    "--plot",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)


# re-designing existing binder design
cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "2",
    "--num_cycles", "7",
    "--seq", "GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "mmseqs",
    "--gpu_id", "0",
    "--name", "PDL1_mix_aa_refiner",
    "--high_iptm_threshold", "0.8",
    "--plot",
]
subprocess.run(cmd, check=True)



cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "3",
    "--num_cycles", "7",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "single",
    "--gpu_id", "0",
    "--name", "PDL1_mix_aa_template",
    "--template_path", "8ZNL",
    "--template_cif_chain_id", "B",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--high_iptm_threshold", "0.7",
    "--plot",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)

# contact condition design
cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "2",
    "--num_cycles", "7",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "mmseqs",
    "--gpu_id", "1",
    "--name", "PDL1_contact_condition",
    "--contact_residues", "1,2,5,10",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--high_iptm_threshold", "0.7",
    "--plot",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)



#multimer binding design
cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "3",
    "--num_cycles", "7",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK:FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "mmseqs",
    "--gpu_id", "0",
    "--name", "PDL1_double_mix_aa",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--high_iptm_threshold", "0.7",
    "--plot",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)

#protein binder with contact residues
cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "3",
    "--num_cycles", "7",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "mmseqs",
    "--gpu_id", "0",
    "--contact_residues", "29,277,279,293,294,295,318,319,320,371",
    "--name", "PDL1_contact_residues_mix_aa",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--high_iptm_threshold", "0.7",
    "--plot",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)

# #protein + small molecule binding design
cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "3",
    "--num_cycles", "7",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "mmseqs",
    "--gpu_id", "0",
    "--name", "PDL1_SAM_mix_aa",
    "--ligand_ccd", "SAM",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--high_iptm_threshold", "0.7",
    "--plot",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)


#nucleic acid binding design
cmd = [
    "python", boltz_ph_script_path,
    "--num_designs", "3",
    "--num_cycles", "7",
    "--gpu_id", "0",
    "--name", "rna_mix_aa",
    "--nucleic_seq", "AGAGAGA",
    "--nucleic_type", "rna",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--high_iptm_threshold", "0.7",
    "--plot",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)




#Protein Hunter (Chai Edition ☕)

#unconditional design
cmd = [
    "python", chai_ph_script_path,
    "--jobname", "unconditional_design",
    "--percent_X", "0",
    "--min_protein_length", "150",
    "--max_protein_length", "150",
    "--n_trials", "3",
    "--n_cycles", "7",
    "--n_recycles", "3",
    "--n_diff_steps", "200",
    "--hysteresis_mode", "templates",
    "--repredict",
    "--omit_aa", "",
    "--temperature", "0.1",
    "--scale_temp_by_plddt",
    "--render_freq", "100",
    "--gpu_id", "0",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)

#unconditional design
cmd = [
    "python", chai_ph_script_path,
    "--jobname", "unconditional_design_negative_alanine_bias",
    "--percent_X", "0",
    "--min_protein_length", "150",
    "--max_protein_length", "150",
    "--n_trials", "1",
    "--n_cycles", "5",
    "--n_recycles", "3",
    "--n_diff_steps", "200",
    "--hysteresis_mode", "templates",
    "--repredict",
    "--omit_aa", "",
    "--temperature", "0.1",
    "--scale_temp_by_plddt",
    "--render_freq", "100",
    "--gpu_id", "0",
    "--alanine_bias",
]
subprocess.run(cmd, check=True)

#protein binder design
cmd = [
    "python", chai_ph_script_path,
    "--jobname", "PDL1_binder",
    "--percent_X", "50",
    "--min_protein_length", "90",
    "--max_protein_length", "150",
    "--target_seq", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--n_trials", "3",
    "--n_cycles", "7",
    "--n_recycles", "3",
    "--n_diff_steps", "200",
    "--hysteresis_mode", "templates",
    "--repredict",
    "--omit_aa", "",
    "--scale_temp_by_plddt",
    "--render_freq", "100",
    "--gpu_id", "0",
]
subprocess.run(cmd, check=True)


# re-designing existing binder design
cmd = [
    "python", chai_ph_script_path,
    "--jobname", "PDL1_binder_refiner",
    "--percent_X", "50",
    "--seq", "GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK",
    "--target_seq", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--n_trials", "3",
    "--n_cycles", "7",
    "--n_recycles", "3",
    "--n_diff_steps", "200",
    "--hysteresis_mode", "templates",
    "--repredict",
    "--omit_aa", "",
    "--scale_temp_by_plddt",
    "--render_freq", "100",
    "--gpu_id", "0",
]
subprocess.run(cmd, check=True)


#protein cyclic binder design
cmd = [
    "python", chai_ph_script_path,
    "--jobname", "PDL1_cyclic_binder",
    "--percent_X", "50",
    "--seq", "",
    "--min_protein_length", "10",
    "--max_protein_length", "20",
    "--target_seq", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--n_trials", "3",
    "--n_cycles", "7",
    "--n_recycles", "3",
    "--n_diff_steps", "200",
    "--hysteresis_mode", "templates",
    "--repredict",
    "--omit_aa", "",
    "--scale_temp_by_plddt",
    "--render_freq", "100",
    "--gpu_id", "0",
]
subprocess.run(cmd, check=True)


#ligand binder design
cmd = [
    "python", chai_ph_script_path,
    "--jobname", "ligand_binder",
    "--percent_X", "50",
    "--seq", "",
    "--min_protein_length", "130",
    "--max_protein_length", "150",
    "--target_seq", "O=C(NCc1cocn1)c1cnn(C)c1C(=O)Nc1ccn2cc(nc2n1)c1ccccc1",
    "--n_trials", "3",
    "--n_cycles", "7",
    "--n_recycles", "3",
    "--n_diff_steps", "200",
    "--hysteresis_mode", "esm",
    "--repredict",
    "--omit_aa", "",
    "--temperature", "0.01",
    "--high_iptm_threshold", "0.7",
    "--scale_temp_by_plddt",
    "--render_freq", "100",
    "--gpu_id", "0",
]
subprocess.run(cmd, check=True)


# ==============================================================================
# Protein Hunter (Protenix v2 Edition 🧬)
# ==============================================================================
# Same canonical loop as boltz/esmfold2 — mask percent_X -> fold -> LigandMPNN
# redesign -> repeat num_cycles. protenix_ph inherits that loop verbatim; only the
# folding oracle differs.
#
# ⚠️ RUN WITH THE PROTENIX INTERPRETER, not "python".
#    protenix is not importable from the proteinhunter env (torch 2.5.1 vs 2.3.1),
#    so from "python" every fold spawns a subprocess and reloads the checkpoint:
#    ~90 s/fold. Run it under the protenix interpreter and the weights stay warm:
#    ~20 s/fold, a 4x speedup on the whole run. Same trick af3_ph uses for AF3.
#
# ⚠️ CUBLAS_WORKSPACE_CONFIG must be exported BEFORE the process starts for
#    --protenix_deterministic (cuBLAS reads it at CUDA-context creation).
#
# Measured on PD-L1 and IFNAR2 (8 designs x 8 cycles, MSA on, 120 aa binder):
#    iPTM 0.21 -> 0.88 and 0.10 -> 0.92, p<0.05 — boltz-competitive on both.
# See optimization/breakdown.md §5b and results/protenix_cycling/.
protenix_ph_script_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "protenix_ph", "designer.py"))
PROTENIX_PYTHON = os.environ.get("PROTENIX_PYTHON",
                                 "/ssd/yehlin/envs/protenix/bin/python3.10")
protenix_env = {
    **os.environ,
    "PYTHONPATH": os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",   # required by --protenix_deterministic
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",      # so --gpu_id matches nvidia-smi indices
}


# de-novo protein binder — the validated recipe (PD-L1)
# MSA is ON by default and searched ONCE per target, then reused for every fold
# (747 s -> 100 s per fold). The de-novo binder chain is automatically kept
# single-sequence: its own MSA search returns no homologs and is pure cost.
cmd = [
    PROTENIX_PYTHON, protenix_ph_script_path,
    "--name", "PDL1_protenix",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--num_designs", "8",
    "--num_cycles", "8",
    "--num_mpnn_samples", "4",   # >=4 at 120 aa: the homo-repeat filter rejects
                                 # many samples; 2 starved 62 cycles, 4 starved 23
    "--min_protein_length", "120",
    "--max_protein_length", "120",
    "--percent_X", "90",
    "--protenix_deterministic",  # bit-identical repeats; default drifts +/-10% iPTM
    "--high_iptm_threshold", "0.8",
    "--gpu_id", "0",
]
subprocess.run(cmd, check=True, env=protenix_env)


# cross-validate protenix designs with AF3 (the anchor validator)
cmd = [
    PROTENIX_PYTHON, protenix_ph_script_path,
    "--name", "PDL1_protenix_af3val",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--num_designs", "4",
    "--num_cycles", "8",
    "--num_mpnn_samples", "4",
    "--min_protein_length", "120",
    "--max_protein_length", "120",
    "--validate_with", "af3",    # or boltz / chai / esmfold2 / protenix
    "--gpu_id", "0",
]
subprocess.run(cmd, check=True, env=protenix_env)


# antibody CDR redesign (VHH) — framework fixed, CDRs hallucinated
# Unlike a de-novo binder, an antibody framework HAS homologs, so the binder MSA
# is meaningful here (cf. af3's --msa-binder).
cmd = [
    PROTENIX_PYTHON, protenix_ph_script_path,
    "--name", "PDL1_vhh_protenix",
    "--binder_type", "antibody",
    "--seq", "QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--cdr_percent_X", "100",    # 100 = redesign all CDRs; <100 keeps some native
    "--num_designs", "4",
    "--num_cycles", "8",
    "--num_mpnn_samples", "4",
    "--gpu_id", "0",
]
subprocess.run(cmd, check=True, env=protenix_env)
