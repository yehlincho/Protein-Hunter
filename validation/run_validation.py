#!/usr/bin/env python3
"""
Run Validation Script
Example usage:

1. Validate Boltz designs with Chai-1:
   python run_validation.py --mode chai \
       --input-csv /path/to/designs.csv \
       --target-sequence "MVKL..." \
       --output-dir ./chai_validation

2. Validate Chai designs with Boltz:
   python run_validation.py --mode boltz \
       --input-csv /path/to/designs.csv \
       --target-sequence "MVKL..." \
       --output-dir ./boltz_validation

3. Cross-validate with multiple models:
   python run_validation.py --mode cross \
       --design-model boltz \
       --input-csv /path/to/designs.csv \
       --target-sequence "MVKL..." \
       --output-dir ./cross_validation

4. Load from design output directory:
   python run_validation.py --mode chai \
       --design-output-dir ./boltz_results \
       --target-sequence "MVKL..." \
       --output-dir ./chai_validation
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from validation import (
    ValidationInput,
    ChaiValidator,
    BoltzValidator,
    AF3Validator,
    AF2Validator,
    ESMFold2Validator,
    ProtenixValidator,
)

try:
    from validation.cross_validator import CrossValidator, CrossValidationConfig
except ImportError:
    # validation/cross_validator.py is gone (only a stale .pyc remains). The
    # names stay None so this module still imports; --mode cross now reports
    # that instead of dying on "NoneType is not callable" further down.
    CrossValidator = None
    CrossValidationConfig = None


def get_run_dir(base_dir: str, model_name: str) -> Path:
    """Create a run directory for validation results."""
    run_dir = Path(base_dir) / f"{model_name}_validation"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def run_chai_validation(args):
    """Run Chai-1 validation."""
    print("\n" + "="*60)
    print("Running Chai-1 Validation")
    print("="*60)
    
    # Create unique run directory
    run_dir = get_run_dir(args.output_dir, "chai")
    
    # Load input
    if args.input_csv:
        input_data = ValidationInput.from_csv(
            args.input_csv,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    elif args.design_output_dir:
        input_data = ValidationInput.from_design_output(
            args.design_output_dir,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    else:
        raise ValueError("Either --input-csv or --design-output-dir required")
    
    print(f"Loaded {len(input_data.binder_sequences)} sequences")
    print(f"Output: {run_dir}")
    
    # Run validation
    validator = ChaiValidator(
        output_dir=str(run_dir),
        device=args.device,
        num_trunk_recycles=(3 if args.num_recycles is None else args.num_recycles),
        num_diffn_timesteps=args.num_diffusion_steps,
        msa_binder=getattr(args, "msa_binder", False),
        include_rosetta_metrics=args.include_rosetta_metrics,
    )
    
    try:
        results = validator.validate_batch(
            input_data,
            iptm_threshold=args.iptm_threshold,
            ipsae_threshold=args.ipsae_threshold,
            plddt_threshold=args.plddt_threshold,
            apo_rmsd_threshold=args.apo_rmsd_threshold,
        )
        
        print("\n" + "="*60)
        print("Results Summary")
        print("="*60)
        for r in results:
            if r.iptm is None or r.plddt is None or r.ipsae is None:
                print(f"{r.binder_id}: FAILED")
            else:
                print(f"{r.binder_id}: iPTM={r.iptm:.3f}, pLDDT={r.plddt:.3f}, ipSAE={r.ipsae:.3f}")
        
        print(f"\nResults saved to: {run_dir}/chai_validation_results.csv")
    finally:
        validator.cleanup()


def run_boltz_validation(args):
    """Run Boltz validation."""
    print("\n" + "="*60)
    print("Running Boltz Validation")
    print("="*60)
    
    # Create unique run directory
    run_dir = get_run_dir(args.output_dir, "boltz")
    
    # Load input
    if args.input_csv:
        input_data = ValidationInput.from_csv(
            args.input_csv,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    elif args.design_output_dir:
        input_data = ValidationInput.from_design_output(
            args.design_output_dir,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    else:
        raise ValueError("Either --input-csv or --design-output-dir required")
    
    print(f"Loaded {len(input_data.binder_sequences)} sequences")
    print(f"Output: {run_dir}")
    
    # Run validation
    validator = BoltzValidator(
        output_dir=str(run_dir),
        device=args.device,
        # --num-recycles now defaults to None (= let each validator use its own),
        # so fall back to boltz's own 3 rather than passing None through.
        recycling_steps=(3 if args.num_recycles is None else args.num_recycles),
        diffuse_steps=args.num_diffusion_steps,
        msa_mode=args.msa_mode,
        msa_binder=getattr(args, "msa_binder", False),
        binder_type=("protein" if args.binder_type == "antibody" else args.binder_type),
        include_rosetta_metrics=args.include_rosetta_metrics,
    )
    
    try:
        results = validator.validate_batch(
            input_data,
            iptm_threshold=args.iptm_threshold,
            ipsae_threshold=args.ipsae_threshold,
            plddt_threshold=args.plddt_threshold,
            apo_rmsd_threshold=args.apo_rmsd_threshold,
        )
        
        print("\n" + "="*60)
        print("Results Summary")
        print("="*60)
        for r in results:
            iptm_str = f"{r.iptm:.3f}" if r.iptm else "N/A"
            plddt_str = f"{r.plddt:.3f}" if r.plddt else "N/A"
            print(f"{r.binder_id}: iPTM={iptm_str}, pLDDT={plddt_str}")
        
        print(f"\nResults saved to: {run_dir}/boltz_validation_results.csv")
    finally:
        validator.cleanup()


def run_af3_validation(args):
    """Run AF3 validation using conda environment (no Docker)."""
    print("\n" + "="*60)
    print("Running AF3 Validation")
    print("="*60)
    
    # Create unique run directory
    run_dir = get_run_dir(args.output_dir, "af3")
    
    # Load input
    if args.input_csv:
        input_data = ValidationInput.from_csv(
            args.input_csv,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    elif args.design_output_dir:
        input_data = ValidationInput.from_design_output(
            args.design_output_dir,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    else:
        raise ValueError("Either --input-csv or --design-output-dir required")
    
    print(f"Loaded {len(input_data.binder_sequences)} sequences")
    print(f"Output: {run_dir}")
    
    # Run validation with explicit template/MSA settings
    validator = AF3Validator(
        output_dir=str(run_dir),
        device=args.device,
        template_path=args.template_path,  # Explicit template (like design module)
        template_chain_id=getattr(args, "template_cif_chain_id", None),
        msa_mode=args.msa_mode,  # "single", "mmseqs", or path to .a3m
        msa_binder=getattr(args, "msa_binder", False),
        binder_type=("protein" if args.binder_type == "antibody" else args.binder_type),
        binder_template_path=getattr(args, "binder_template_path", None),
        **({} if args.num_recycles is None else {'num_recycles': args.num_recycles}),
        num_diffusion_samples=getattr(args, "num_diffusion_samples", 5),
        include_rosetta_metrics=args.include_rosetta_metrics,
    )
    
    try:
        results = validator.validate_batch(
            input_data,
            iptm_threshold=args.iptm_threshold,
            ipsae_threshold=args.ipsae_threshold,
            plddt_threshold=args.plddt_threshold,
            apo_rmsd_threshold=args.apo_rmsd_threshold,
        )
        
        print("\n" + "="*60)
        print("Results Summary")
        print("="*60)
        for r in results:
            iptm_str = f"{r.iptm:.3f}" if r.iptm else "N/A"
            plddt_str = f"{r.plddt:.3f}" if r.plddt else "N/A"
            ipsae_str = f"{r.ipsae:.3f}" if r.ipsae else "N/A"
            print(f"{r.binder_id}: iPTM={iptm_str}, pLDDT={plddt_str}, ipSAE={ipsae_str}")
        
        print(f"\nResults saved to: {run_dir}/af3_validation_results.csv")
    finally:
        validator.cleanup()


def run_af2_validation(args):
    """Run AF2 validation using ColabFold (AF2 weights are freely available)."""
    print("\n" + "="*60)
    print("Running AF2 (ColabFold) Validation")
    print("="*60)

    run_dir = get_run_dir(args.output_dir, "af2")

    if args.input_csv:
        input_data = ValidationInput.from_csv(
            args.input_csv,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    elif args.design_output_dir:
        input_data = ValidationInput.from_design_output(
            args.design_output_dir,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    else:
        raise ValueError("Either --input-csv or --design-output-dir required")

    print(f"Loaded {len(input_data.binder_sequences)} sequences")
    print(f"Output: {run_dir}")

    validator = AF2Validator(
        output_dir=str(run_dir),
        device=args.device,
        **({} if args.num_recycles is None else {'num_recycles': args.num_recycles}),
        msa_mode=args.msa_mode,
        msa_binder=getattr(args, "msa_binder", False),
        include_rosetta_metrics=args.include_rosetta_metrics,
    )

    try:
        results = validator.validate_batch(
            input_data,
            iptm_threshold=args.iptm_threshold,
            ipsae_threshold=args.ipsae_threshold,
            plddt_threshold=args.plddt_threshold,
            apo_rmsd_threshold=args.apo_rmsd_threshold,
        )

        print("\n" + "="*60)
        print("Results Summary")
        print("="*60)
        for r in results:
            iptm_str = f"{r.iptm:.3f}" if r.iptm is not None else "N/A"
            plddt_str = f"{r.plddt:.3f}" if r.plddt is not None else "N/A"
            print(f"{r.binder_id}: iPTM={iptm_str}, pLDDT={plddt_str}")

        print(f"\nResults saved to: {run_dir}/af2_validation_results.csv")
    finally:
        validator.cleanup()


def run_esmfold2_validation(args):
    """Run ESMFold2 validation."""
    print("\n" + "="*60)
    print("Running ESMFold2 Validation")
    print("="*60)

    run_dir = get_run_dir(args.output_dir, "esmfold2")

    if args.input_csv:
        input_data = ValidationInput.from_csv(
            args.input_csv,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    elif args.design_output_dir:
        input_data = ValidationInput.from_design_output(
            args.design_output_dir,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    else:
        raise ValueError("Either --input-csv or --design-output-dir required")

    print(f"Loaded {len(input_data.binder_sequences)} sequences")
    print(f"Output: {run_dir}")

    validator = ESMFold2Validator(
        output_dir=str(run_dir),
        device=args.device,
        num_sampling_steps=args.num_diffusion_steps,
        msa_binder=getattr(args, "msa_binder", False),
        include_rosetta_metrics=args.include_rosetta_metrics,
    )

    try:
        results = validator.validate_batch(
            input_data,
            iptm_threshold=args.iptm_threshold,
            ipsae_threshold=args.ipsae_threshold,
            plddt_threshold=args.plddt_threshold,
            apo_rmsd_threshold=args.apo_rmsd_threshold,
        )

        print("\n" + "="*60)
        print("Results Summary")
        print("="*60)
        for r in results:
            iptm_str = f"{r.iptm:.3f}" if r.iptm is not None else "N/A"
            plddt_str = f"{r.plddt:.3f}" if r.plddt is not None else "N/A"
            print(f"{r.binder_id}: iPTM={iptm_str}, pLDDT={plddt_str}")

        print(f"\nResults saved to: {run_dir}/esmfold2_validation_results.csv")
    finally:
        validator.cleanup()


def run_protenix_validation(args):
    """Run Protenix validation."""
    print("\n" + "="*60)
    print("Running Protenix Validation")
    print("="*60)

    run_dir = get_run_dir(args.output_dir, "protenix")

    if args.input_csv:
        input_data = ValidationInput.from_csv(
            args.input_csv,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    elif args.design_output_dir:
        input_data = ValidationInput.from_design_output(
            args.design_output_dir,
            target_seq=args.target_sequence,
            ligand_smiles=args.ligand_smiles,
            ligand_ccd=args.ligand_ccd,
        )
    else:
        raise ValueError("Either --input-csv or --design-output-dir required")

    print(f"Loaded {len(input_data.binder_sequences)} sequences")
    print(f"Output: {run_dir}")

    # Protenix takes a boolean use_msa rather than a mode string: "single" means fold the
    # complex with no MSA, anything else (mmseqs / an .a3m path) means run Protenix's own
    # MSA search. A precomputed .a3m cannot be injected through this path, so warn instead
    # of silently ignoring it.
    use_msa = str(args.msa_mode).lower() != "single"
    if use_msa and str(args.msa_mode).lower() != "mmseqs":
        print(f"Warning: Protenix cannot consume a precomputed MSA ({args.msa_mode}); "
              f"running its own MSA search instead.")

    validator = ProtenixValidator(
        output_dir=str(run_dir),
        device=args.device,
        use_msa=use_msa,
        step=args.num_diffusion_steps,
        cycle=args.num_recycles,
        msa_binder=getattr(args, "msa_binder", False),
        include_rosetta_metrics=args.include_rosetta_metrics,
    )

    try:
        results = validator.validate_batch(
            input_data,
            iptm_threshold=args.iptm_threshold,
            ipsae_threshold=args.ipsae_threshold,
            plddt_threshold=args.plddt_threshold,
            apo_rmsd_threshold=args.apo_rmsd_threshold,
        )
        print("\n" + "="*60)
        print("Results Summary")
        print("="*60)
        for r in results:
            iptm_str = f"{r.iptm:.3f}" if r.iptm is not None else "N/A"
            plddt_str = f"{r.plddt:.3f}" if r.plddt is not None else "N/A"
            print(f"{r.binder_id}: iPTM={iptm_str}, pLDDT={plddt_str}")
        print(f"\nResults saved to: {run_dir}/protenix_validation_results.csv")
    finally:
        validator.cleanup()


def run_cross_validation(args):
    """Run cross-validation with multiple models."""
    print("\n" + "="*60)
    print("Running Cross-Validation")
    print("="*60)
    
    # Create unique run directory
    run_dir = get_run_dir(args.output_dir, f"cross_{args.design_model}")
    print(f"Output: {run_dir}")
    
    config = CrossValidationConfig(
        target_sequence=args.target_sequence,
        output_dir=str(run_dir),
        ligand_smiles=args.ligand_smiles,
        ligand_ccd=args.ligand_ccd,
        use_chai=args.use_chai,
        use_boltz=args.use_boltz,
        use_af3=args.use_af3,
        device=args.device,
        chai_num_trunk_recycles=(3 if args.num_recycles is None else args.num_recycles),
        chai_num_diffn_timesteps=args.num_diffusion_steps,
        boltz_recycling_steps=(3 if args.num_recycles is None else args.num_recycles),
        boltz_diffuse_steps=args.num_diffusion_steps,
    )
    
    cv = CrossValidator(design_model=args.design_model, config=config)
    
    try:
        if args.input_csv:
            results = cv.validate_from_csv(args.input_csv)
        elif args.design_output_dir:
            results = cv.validate_from_design_output(args.design_output_dir)
        else:
            raise ValueError("Either --input-csv or --design-output-dir required")
        
        print("\n" + "="*60)
        print("Cross-Validation Results")
        print("="*60)
        
        # Show top candidates
        if "mean_iptm" in results.aggregated_df.columns:
            top = results.get_top_candidates(n=10, sort_by="mean_iptm")
            print("\nTop 10 by mean iPTM:")
            print(top.to_string(index=False))
        
        print(f"\nResults saved to: {run_dir}/cross_validation_results.csv")
    finally:
        cv.cleanup()


def main():
    parser = argparse.ArgumentParser(
        description="Run validation with different structure prediction models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Mode selection
    parser.add_argument("--mode", type=str, required=True,
                       choices=["chai", "boltz", "af3", "af2", "esmfold2", "protenix", "cross"],
                       help="Validation mode: chai, boltz, af3, af2, esmfold2, protenix "
                            "(cross is unavailable - validation/cross_validator.py is missing)")
    
    # Input options (one required)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-csv", type=str,
                            help="Path to CSV with 'id' and 'sequence' columns")
    input_group.add_argument("--design-output-dir", type=str,
                            help="Path to design output directory")
    
    # Target info (optional if saved in design CSV)
    parser.add_argument("--target-sequence", type=str, default=None,
                       help="Target protein sequence (auto-extracted from CSV if not provided)")
    parser.add_argument("--output-dir", type=str, required=True,
                       help="Output directory for results")
    
    # Optional
    parser.add_argument("--ligand-smiles", type=str, default=None,
                       help="Ligand SMILES string (optional)")
    parser.add_argument("--ligand-ccd", type=str, default=None,
                       help="Ligand CCD code (optional)")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device (default: cuda:0)")
    # None => each validator uses its own default (AF3 = 10). The old default of 3
    # was boltz's DESIGN-loop recycle count leaking into validation via a shared flag.
    parser.add_argument("--num-recycles", type=int, default=None,
                       help="Recycles. Default: the validator's own (AF3 10, boltz 3).")
    parser.add_argument("--num-diffusion-steps", type=int, default=200,
                       help="Number of diffusion steps (default: 200)")
    parser.add_argument("--num-diffusion-samples", type=int, default=5,
                       help="AF3 diffusion samples per prediction; best-ranked is kept. "
                            "Higher helps stochastic antibody-antigen docking (default: 5).")
    parser.add_argument("--msa-binder", action="store_true",
                       help="Also generate an MSA for the binder chain A (AF3 default behavior; "
                            "REQUIRED for antibodies, whose framework has evolutionary homologs — "
                            "an antibody scored single-sequence reads as a failed binder). "
                            "Implemented for --mode af3 / boltz / protenix; af2 already MSAs every "
                            "chain (needs --msa-mode mmseqs); chai refuses it and esmfold2 ignores "
                            "it with a warning (neither consumes an MSA).")
    parser.add_argument("--binder-template-path", type=str, default=None,
                       help="Structural template (PDB/CIF) for the binder chain A — the antibody "
                            "framework. RFdiffusion-style antibody validation (de novo CDRs make "
                            "MSA of limited utility, so anchor the framework with a template).")

    # Validation thresholds for filtering passing designs
    parser.add_argument("--iptm-threshold", type=float, default=0.7,
                       help="iPTM threshold for validated designs (default: 0.7)")
    parser.add_argument("--binder-type", "--binder_type", type=str, default="protein",
                       choices=["protein", "dna", "rna", "antibody"], dest="binder_type",
                       help="Binder entity type. dna/rna must be set or the nucleic binder "
                            "is folded as a peptide (ACGT are valid amino acids).")
    parser.add_argument("--ipsae-threshold", type=float, default=None,
                       help="Optional ipSAE threshold. Off unless set; use it when the "
                            "design run selected on ipSAE (--get_best_ipsae).")
    parser.add_argument("--plddt-threshold", type=float, default=0.8,
                       help="pLDDT threshold for validated designs (default: 0.8)")
    
    # AF3-specific options
    parser.add_argument("--template-path", type=str, default=None,
                       help="Path to template structure for AF3 validation (PDB/CIF)")
    parser.add_argument("--template-cif-chain-id", type=str, default=None,
                       help="Chain ID in template CIF to use as target sequence (e.g. 'A'). "
                            "When set, the target sequence is extracted from the template so "
                            "query and template indices align perfectly.")
    parser.add_argument("--msa-mode", type=str, default="mmseqs",
                       help="MSA mode for AF3/Boltz: 'single' (no MSA), 'mmseqs' (run MMseqs2), or path to .a3m file")

    parser.add_argument("--apo-rmsd-threshold", type=float, default=2.5,
                       help="Maximum allowed apo/holo binder Cα RMSD in Å (default: 2.5).")
    
    # PyRosetta options
    parser.add_argument("--include-rosetta-metrics", action="store_true", default=False,
                       help="Run PyRosetta relaxation and interface scoring (requires PyRosetta)")
    
    # Cross-validation specific
    parser.add_argument("--design-model", type=str, default="boltz",
                       choices=["boltz", "chai", "af3"],
                       help="Model used for original design (for cross mode)")
    parser.add_argument("--use-chai", action="store_true", default=True,
                       help="Use Chai for cross-validation")
    parser.add_argument("--no-chai", action="store_false", dest="use_chai",
                       help="Don't use Chai for cross-validation")
    parser.add_argument("--use-boltz", action="store_true", default=True,
                       help="Use Boltz for cross-validation")
    parser.add_argument("--no-boltz", action="store_false", dest="use_boltz",
                       help="Don't use Boltz for cross-validation")
    parser.add_argument("--use-af3", action="store_true", default=False,
                       help="Use AF3 for cross-validation")
    
    args = parser.parse_args()
    
    # Run appropriate validation
    if args.mode == "chai":
        run_chai_validation(args)
    elif args.mode == "boltz":
        run_boltz_validation(args)
    elif args.mode == "af3":
        run_af3_validation(args)
    elif args.mode == "af2":
        run_af2_validation(args)
    elif args.mode == "esmfold2":
        run_esmfold2_validation(args)
    elif args.mode == "protenix":
        run_protenix_validation(args)
    elif args.mode == "cross":
        if CrossValidator is None or CrossValidationConfig is None:
            parser_error = ("--mode cross is unavailable: validation/cross_validator.py "
                            "is missing from this checkout (only a stale .pyc remains). "
                            "Run each model separately with --mode {boltz,af3,chai,af2,"
                            "esmfold2,protenix} and compare the resulting CSVs.")
            raise SystemExit(parser_error)
        run_cross_validation(args)

    # Exit non-zero when nothing validated. Previously this returned 0 even after
    # validating 0 of N designs, so gensup.sh and any other supervisor read a total
    # failure as success.
    _csvs = list(Path(args.output_dir).rglob("*_validation_results.csv"))
    if _csvs:
        import pandas as _pd
        _scored = 0
        for _c in _csvs:
            try:
                _df = _pd.read_csv(_c)
                if "iptm" in _df.columns:
                    _scored += int(_df["iptm"].notna().sum())
            except Exception:
                pass
        if _scored == 0:
            raise SystemExit(
                f"validation produced no scored designs (checked {len(_csvs)} result file(s)); "
                "exiting non-zero so callers do not read this as success")


if __name__ == "__main__":
    main()
