


# @title 🧩 Setup and Core Imports
import os
from pathlib import Path
import glob
from tarfile import tar_filter
import warnings
import contextlib
import io
import copy
import yaml

import numpy as np
import pandas as pd
import torch
import random
from collections import defaultdict

# Suppress warnings for a cleaner output
warnings.filterwarnings("ignore")
warnings.filterwarnings(
    "ignore",
    message="torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly.*",
    category=UserWarning,
)

import py2Dmol
from LigandMPNN.wrapper import LigandMPNNWrapper

# --- New/Refactored Imports ---
from boltz_ph.constants import CHAIN_TO_NUMBER
from utils.metrics import get_CA_and_sequence # Used implicitly in design.py
from utils.convert import calculate_holo_apo_rmsd, convert_cif_files_to_pdb
# -----------------------------

from boltz_ph.model_utils import (
    binder_binds_contacts,
    extract_sequence_from_structure,
    clean_memory,
    design_sequence,
    get_boltz_model,
    get_cif,
    load_canonicals,
    plot_from_pdb,
    plot_run_metrics,
    process_msa,
    run_prediction,
    sample_seq,
    save_pdb,
    shallow_copy_tensor_dict,
    smart_split,
)
print("✅ Core functionality imported.")

# Removed second import os and subprocess, and an erroneous trailing comma import
# from boltz_ph.model_utils import extract_sequence_from_structure,   # <-- error: trailing comma

import subprocess

boltz_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "boltz_ph", "design.py"))



cand_seqs = [
"MITIAKSGGVKIEVPTTTYKVGEDLIIYVNVGGAAPVEVSLYKDGELVAREVVTGLGTLVLPNLTLEDSGKYEVVARNALTGELLARGSFELTVY",
"ASATASVPTEDSGDIVLKLRQKGDKVIATATNGFGTTIATLDTKTGEVTTNTMGSSQTVDLTLEKKGDTVTATATDVFSGATVTVSLKLTK",
"MITIAKSGGVKIQVPTTTYKVGEDLVIYVNVGGAAPVEVSLYKDGELVAKEVITGLGTLVLPNLTLEDSGKYEVVARNALTGELLAKGSFDLTVY"
]

for idx, binder_seq in enumerate(cand_seqs):
    print(f"Sequence: {binder_seq}")
    target_seq = "QNYTRSTDNQAVIKDALQGIQQQIKGLADKIGTEIGPKVSLIDTSSTITIPANIGLLGSKISQSTASINENVNEKCKFTLPPLKIHECNISCPNPLPFREYRPQTEGVSNLVGLPNNICLQKTSNQILKPKLISYTLPVVGQSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCT'"

    cmd = [
        "python", boltz_ph_script_path,
        "--num_designs", "4",
        "--num_cycles", "8",
        "--seq", binder_seq,
        "--protein_seqs", target_seq,
        "--msa_mode", "mmseqs",
        "--gpu_id", "2",
        "--name", f"2VSM_r1_refiner_high_ipsae_{idx}",
        "--get_best_ipsae",
        "--high_ipsae_threshold", "0.7",
        "--plot",
    ]
    try:
        subprocess.run(cmd, check=True)
    except Exception as e:
        print(f"Error running subprocess for {idx}: {e}")




# # @title 🧩 Setup and Core Imports
# import os
# from pathlib import Path
# import glob
# import warnings
# import contextlib
# import io
# import copy
# import yaml

# import numpy as np
# import pandas as pd
# import torch
# import random
# from collections import defaultdict

# # Suppress warnings for a cleaner output
# warnings.filterwarnings("ignore")
# warnings.filterwarnings(
#     "ignore",
#     message="torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly.*",
#     category=UserWarning,
# )

# import py2Dmol
# from LigandMPNN.wrapper import LigandMPNNWrapper

# # --- New/Refactored Imports ---
# from boltz_ph.constants import CHAIN_TO_NUMBER
# from utils.metrics import get_CA_and_sequence # Used implicitly in design.py
# from utils.convert import calculate_holo_apo_rmsd, convert_cif_files_to_pdb
# # -----------------------------

# from boltz_ph.model_utils import (
#     binder_binds_contacts,
#     extract_sequence_from_structure,
#     clean_memory,
#     design_sequence,
#     get_boltz_model,
#     get_cif,
#     load_canonicals,
#     plot_from_pdb,
#     plot_run_metrics,
#     process_msa,
#     run_prediction,
#     sample_seq,
#     save_pdb,
#     shallow_copy_tensor_dict,
#     smart_split,
# )
# print("✅ Core functionality imported.")

# # Removed second import os and subprocess, and an erroneous trailing comma import
# # from boltz_ph.model_utils import extract_sequence_from_structure,   # <-- error: trailing comma

# import subprocess

# boltz_ph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "boltz_ph", "design.py"))
# cif_folder = "/home/jupyter-yehlin/boltzgen/workbench/2vsm/final_ranked_designs/final_30_designs"

# try:
#     cif_files = os.listdir(cif_folder)
# except Exception as e:
#     print(f"Error listing files in {cif_folder}: {e}")
#     cif_files = []

# for cif_file in cif_files:
#     cif_path = os.path.join(cif_folder, cif_file)
#     cif_name = cif_file.split(".")[0]
#     try:
#         binder_seq = extract_sequence_from_structure(cif_path, "A")
#         target_seq = extract_sequence_from_structure(cif_path, "B")
#     except Exception as e:
#         print(f"Error extracting sequences from {cif_file}: {e}")
#         continue
#     print(f"Binder: {binder_seq}")
#     print(f"Target: {target_seq}")

#     cmd = [
#         "python", boltz_ph_script_path,
#         "--num_designs", "4",
#         "--num_cycles", "8",
#         "--seq", binder_seq,
#         "--protein_seqs", target_seq,
#         "--msa_mode", "mmseqs",
#         "--gpu_id", "2",
#         "--name", f"boltzgen_{cif_name}",
#         "--get_best_ipsae",
#         "--high_ipsae_threshold", "0.8",
#         "--plot",
#     ]
#     try:
#         subprocess.run(cmd, check=True)
#     except subprocess.CalledProcessError as e:
#         print(f"Error running subprocess for {cif_file}: {e}")
#     except Exception as e:
#         print(f"Unexpected error running subprocess for {cif_file}: {e}")