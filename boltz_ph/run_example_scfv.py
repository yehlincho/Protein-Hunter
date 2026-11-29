"""
scFv CDR redesign example using ProteinHunter boltz_ph.

scFv structure sourced from germinal (https://github.com/SantiagoMille/germinal),
file: pdbs/scfv.pdb — single chain A, trastuzumab-like VH-linker-VL.

VH (residues 1-120) and VL/kappa (residues 136-242) CDRs are simultaneously
redesigned by ANARCI IMGT numbering; the linker (AGGGGSGGGGSGGGGS) and all
framework residues are kept fixed.

Usage:
    conda run -n proteinhunter python boltz_ph/run_example_scfv.py --gpu_id 0
"""

import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

# scFv sequence from germinal pdbs/scfv.pdb (chain A)
# VH (0-119) + linker AGGGGSGGGGSGGGGS (120-134) + VL/kappa (135-241)
SCFV_SEQ = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
    "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQS"
    "PSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQ"
    "PEDFATYYCQQHYTTPPTFGQGTKVEIK"
)

# Target: HER2 ECD (trastuzumab target)
HER2_ECD = (
    "MELAALCRWGLLLALLPPGAASTQVCTGTDMKLRLPASPETHLDMLRHLYQGCQVVQGNLELTYLPTNASLSFLNDAL"
    "YLTNTGSVLNLDDPQTGEDGNEQLQLNCQTGLEFEDPEGIHRLPTRPMDKDRSATQTLGELQLERLERLITAKERLNR"
)

cmd = [
    sys.executable, str(ROOT / "boltz_ph" / "design.py"),
    "--name",             "scfv_her2",
    "--binder_type",      "antibody",
    "--seq",              SCFV_SEQ,
    "--protein_seqs",     HER2_ECD,
    "--num_designs",      "5",
    "--num_cycles",       "3",
    "--num_mpnn_samples", "2",
    "--msa_mode",         "single",
    "--temperature",      "0.1",
    "--gpu_id",           "0",
    "--save_dir",         str(ROOT / "results_boltz" / "scfv_her2_example"),
]

print("Running scFv CDR redesign example...")
print("  VH CDRs: H_CDR1, H_CDR2, H_CDR3")
print("  VL CDRs: K_CDR1, K_CDR2, K_CDR3")
print()
subprocess.run(cmd, check=True, cwd=str(ROOT))
