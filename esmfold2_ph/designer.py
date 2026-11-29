import os
import sys
"""
ESMFold2 ProteinHunter designer — CLI entry point.

Structure-hallucination + LigandMPNN redesign loop (see esmfold2_ph/pipeline.py).
Mirrors boltz_ph/design.py's interface; Boltz-diffusion-only flags are dropped
and folding is controlled by --num_loops / --num_sampling_steps instead.

Example (de-novo PD-L1 binder, self-validated with ESMFold2):
    python esmfold2_ph/designer.py --name pdl1_binder --gpu_id 0 \
        --protein_seqs FTVTVPKD... --num_designs 4 --num_cycles 5 \
        --num_mpnn_samples 2 --percent_X 90 --validate_with esmfold2
"""

import argparse


# Running this file as a script puts esmfold2_ph/ on sys.path, not the repo root,
# so "from <pkg>.pipeline import ..." below fails with ModuleNotFoundError.
# Same bootstrap of3_ph/designer.py:31-35 already uses.
_script_dir = os.path.dirname(os.path.realpath(__file__))
_root_dir = os.path.dirname(_script_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

from esmfold2_ph.pipeline import ProteinHunter_ESMFold2


def parse_args():
    p = argparse.ArgumentParser(description="ESMFold2 protein design with cycle optimization")

    # Run control
    p.add_argument("--gpu_id", default=0, type=int)
    p.add_argument("--name", default="esmfold2_design", type=str)
    p.add_argument("--num_designs", default=10, type=int)
    p.add_argument("--num_cycles", default=6, type=int)
    p.add_argument("--num_mpnn_samples", default=2, type=int)  # 2: campaign drivers pass 2 or 3 in 89 of 98 call sites; 1 was never used in practice
    p.add_argument("--save_dir", default="", type=str)

    # Binder spec
    p.add_argument("--binder_type", default="protein", choices=["protein", "antibody", "dna", "rna"], type=str)
    p.add_argument("--seq", default="", type=str,
                   help="Starting binder sequence. Empty = de novo. For --binder_type antibody, "
                        "this is the parent antibody (VHH or scFv) whose CDRs are redesigned.")
    p.add_argument("--cdr_percent_X", default=100, type=int,
                   help="Antibody CDR redesign only: percent of CDR positions masked to X (redesigned). "
                        "100 = all CDRs redesigned; <100 keeps a random (100-cdr_percent_X)%% of CDR "
                        "residues native and fixed. Framework is always fixed. Reproducible (seed 111).")
    p.add_argument("--min_protein_length", default=100, type=int)
    p.add_argument("--max_protein_length", default=150, type=int)
    p.add_argument("--percent_X", default=70, type=int,
                   help="Percent of the binder seeded as X (masked) for structure hallucination.")
    p.add_argument("--min_percent_X", default=None, type=int, help="Randomize percent_X in [min,max] per run.")
    p.add_argument("--max_percent_X", default=None, type=int)
    p.add_argument("--omit_AA", default="C", type=str)
    p.add_argument("--exclude_P", action="store_true", default=False)

    # Target spec
    p.add_argument("--protein_seqs", default="", type=str, help="Target protein sequence(s); ':' or ',' separates chains.")
    p.add_argument("--ligand_smiles", default="", type=str)
    p.add_argument("--ligand_ccd", default="", type=str)
    p.add_argument("--nucleic_type", default="dna", choices=["dna", "rna"], type=str)
    p.add_argument("--nucleic_seq", default="", type=str)

    # ESMFold2 folding params
    p.add_argument("--model_id", default="biohub/ESMFold2", type=str)
    p.add_argument("--num_loops", default=20, type=int, help="ESMFold2 recycling loops.")
    p.add_argument("--num_sampling_steps", default=100, type=int, help="ESMFold2 diffusion sampling steps.")
    p.add_argument("--esmfold_seed", default=0, type=int)
    p.add_argument("--warmstart_model", default="none", choices=["none", "boltz", "af3"], type=str,
                   help="Cycle-0 warm start: fold random-X binders + target with 'boltz' or 'af3' and "
                        "MPNN-design each clean scaffold, seeding the esmfold2 loop from a coherent "
                        "sequence. 'boltz' converges much faster/higher than random-X cycle-0; 'af3' is "
                        "exposed for comparison but tends weaker (tangled X-masked folds). Then esmfold2 "
                        "runs the cycles.")
    p.add_argument("--warmstart_python", default="", type=str,
                   help="Python interpreter of the warm-start folder's env (default: proteinhunter for "
                        "boltz / af3 env for af3; or $BOLTZ_PYTHON / $AF3_PYTHON).")
    p.add_argument("--use_fast_api", action="store_true", default=False, help="Use hosted esmfold2-fast API (needs token).")
    p.add_argument("--api_url", default="https://biohub.ai", type=str)
    p.add_argument("--api_token", default=None, type=str)

    # MPNN params
    p.add_argument("--mpnn_model", default="auto", choices=["auto", "soluble_mpnn", "abmpnn", "ligand_mpnn"], type=str)
    p.add_argument("--mpnn_seed", default=111, type=int, help="MPNN seed; -1 varies per cycle/design.")
    p.add_argument("--temperature", default=0.1, type=float)
    p.add_argument("--alanine_bias", action="store_true")
    p.add_argument("--alanine_bias_start", default=-0.5, type=float)
    p.add_argument("--alanine_bias_end", default=-0.1, type=float)
    p.add_argument("--max_alanine_percentage", default=0.2, type=float)

    # Contact conditioning
    p.add_argument("--contact_residues", default="", type=str, help="Target residues the binder must contact ('|' per chain).")
    p.add_argument("--no_contact_filter", action="store_true", default=False)
    p.add_argument("--max_contact_filter_retries", default=6, type=int)
    p.add_argument("--contact_cutoff", default=15.0, type=float)

    # Selection thresholds
    p.add_argument("--high_iptm_threshold", default=0.8, type=float)
    p.add_argument("--high_ipsae_threshold", default=0.7, type=float)
    p.add_argument("--high_plddt_threshold", default=0.8, type=float)
    p.add_argument("--get_best_ipsae", action="store_true", default=False)
    p.add_argument("--apo_iptm_threshold", default=None, type=float,
                   help="Skip the (extra) apo-stability fold when a design's iPTM/ipSAE is below "
                        "this. Default = high threshold, so only passing designs get the apo check; "
                        "set higher to spend apo folds only on top-tier candidates.")

    # Downstream validation
    p.add_argument("--validate_with", default="af3",
                   choices=["none", "esmfold2", "af3", "af2", "boltz", "chai"], type=str)
    p.add_argument("--template_path", default="", type=str)
    p.add_argument("--template_cif_chain_id", default="", type=str)

    return p.parse_args()


def print_args(args):
    print("=" * 40 + "\nESMFold2 Design Configuration:")
    for k, v in vars(args).items():
        print(f"{k:26}: {v}")
    print("=" * 40)


def main():
    args = parse_args()
    print_args(args)
    ProteinHunter_ESMFold2(args).run_pipeline()


if __name__ == "__main__":
    main()
