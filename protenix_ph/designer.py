import os
import sys
"""
Protenix ProteinHunter designer — CLI entry point.

ProteinHunter canonical pipeline (mask percent_X -> fold -> LigandMPNN redesign ->
repeat num_cycles) with Protenix as the folding oracle. Mirrors
esmfold2_ph/designer.py; ESMFold2-specific folding flags are replaced by the
Protenix CLI's --protenix_step / --protenix_seed / --no_msa.

Example (de-novo PD-L1 binder, self-validated with Protenix):
    python protenix_ph/designer.py --name pdl1_ptx --gpu_id 0 \
        --protein_seqs FTVTVPKD... --num_designs 4 --num_cycles 5 \
        --num_mpnn_samples 2 --percent_X 90 --validate_with protenix

Example (small-molecule binder, cross-validated with AF3):
    python protenix_ph/designer.py --name fad_ptx --gpu_id 0 \
        --ligand_ccd FAD --num_designs 4 --num_cycles 7 --validate_with af3
"""

import argparse


# Running this file as a script puts protenix_ph/ on sys.path, not the repo root,
# so "from <pkg>.pipeline import ..." below fails with ModuleNotFoundError.
# Same bootstrap of3_ph/designer.py:31-35 already uses.
_script_dir = os.path.dirname(os.path.realpath(__file__))
_root_dir = os.path.dirname(_script_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

from protenix_ph.pipeline import ProteinHunter_Protenix


def parse_args():
    p = argparse.ArgumentParser(description="Protenix protein design with cycle optimization")

    # Run control
    p.add_argument("--gpu_id", default=0, type=int)
    p.add_argument("--name", default="protenix_design", type=str)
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
                   help="Antibody CDR redesign only: percent of CDR positions masked to X.")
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

    # Protenix folding params
    p.add_argument("--protenix_step", default=200, type=int,
                   help="Protenix diffusion steps per fold (lower = faster, e.g. 50 for sweeps).")
    p.add_argument("--protenix_seed", default=1, type=int)
    p.add_argument("--protenix_cycle", default=0, type=int,
                   help="Protenix pairformer recycles (0 = the CLI default, currently 10).")
    p.add_argument("--protenix_timeout", default=0, type=int,
                   help="Per-fold timeout in seconds (0 = none). A hung CLI otherwise stalls the run.")
    p.add_argument("--protenix_verbose", action="store_true", default=False,
                   help="Stream the protenix CLI's stdout/stderr instead of discarding it.")
    p.add_argument("--protenix_model", default="protenix-v2",
                   choices=["protenix-v2",
                            "protenix_base_default_v1.0.0", "protenix_base_20250630_v1.0.0",
                            "protenix_base_default_v0.5.0", "protenix_base_constraint_v0.5.0",
                            "protenix_mini_default_v0.5.0", "protenix_mini_esm_v0.5.0",
                            "protenix_mini_ism_v0.5.0", "protenix_tiny_default_v0.5.0"],
                   help="Protenix checkpoint (pkg 2.0.0). 'protenix-v2' = flagship, 464M, "
                        "Apr 2026 (default) — release notes cite gains on antibody-antigen "
                        "and ligand plausibility. v1.0.0 models are 368M. The v0.5.0 family "
                        "needs the older env (PROTENIX_PYTHON=.../protenix/bin/python3.10) "
                        "and is kept as a baseline. mini/tiny force cycle/step 4/5.")
    p.add_argument("--protenix_rna_msa", action="store_true", default=False,
                   help="RNA-specific MSA (protenix v1.0.0+ only). Worth trying for RNA "
                        "targets — our RNA baseline ran without it.")
    p.add_argument("--protenix_dtype", default="bf16", choices=["bf16", "fp32"],
                   help="Diffusion dtype (protenix v1.0.0+). bf16 is the upstream default.")
    p.add_argument("--protenix_deterministic", action="store_true", default=False,
                   help="Reproducible folds. Protenix defaults to non-deterministic: it "
                        "reseeds per fold, but cuDNN autotuning still makes results drift "
                        "under varying GPU load (measured pLDDT 0.451 vs 0.467 for the same "
                        "input). Recommended for benchmark runs; costs some speed.")
    p.add_argument("--protenix_no_ipsae", action="store_true", default=False,
                   help="Skip the full-data (PAE) dump and run the plain CLI instead. "
                        "Faster/smaller but leaves ipSAE and ipAE as None. NOTE: the plain "
                        "CLI also ignores --protenix_step (--use_default_params forces 200).")
    p.add_argument("--protenix_keep_full_data", action="store_true", default=False,
                   help="Keep each fold's <name>_full_data_sample_*.json (T x T PAE matrix). "
                        "Off by default — deleted after ipSAE is computed to save disk.")
    p.add_argument("--no_msa", action="store_true", default=False,
                   help="Disable Protenix's mmseqs MSA search (single-sequence folding).")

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
    p.add_argument("--get_best_ipsae", action="store_true", default=False,
                   help="Select on ipSAE instead of iPTM. Supported: ipSAE is computed from "
                        "the full PAE matrix with the same scorer af3/boltz use. Requires the "
                        "default full-data path (i.e. not --protenix_no_ipsae).")
    p.add_argument("--apo_iptm_threshold", default=None, type=float,
                   help="Skip the extra apo-stability fold when a design is below this metric.")

    # Downstream validation
    p.add_argument("--validate_with", default="af3",
                   choices=["none", "protenix", "esmfold2", "af3", "af2", "boltz", "chai"], type=str)
    p.add_argument("--template_path", default="", type=str)
    p.add_argument("--template_cif_chain_id", default="", type=str)

    # Warm start (inherited loop supports it; default off for protenix)
    p.add_argument("--warmstart_model", default="none", choices=["none", "boltz", "af3"], type=str)
    p.add_argument("--warmstart_python", default="", type=str)

    return p.parse_args()


def print_args(args):
    print("=" * 40 + "\nProtenix Design Configuration:")
    for k, v in vars(args).items():
        print(f"{k:26}: {v}")
    print("=" * 40)


def main():
    args = parse_args()
    if args.get_best_ipsae and args.protenix_no_ipsae:
        print("⚠️  --get_best_ipsae with --protenix_no_ipsae: ipSAE will be None for every "
              "design (no PAE dumped). Drop --protenix_no_ipsae or select on iPTM.")
    print_args(args)
    ProteinHunter_Protenix(args).run_pipeline()


if __name__ == "__main__":
    main()
