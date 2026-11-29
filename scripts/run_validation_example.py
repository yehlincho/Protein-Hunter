#!/usr/bin/env python3
"""
Example script showing how to validate designs from one model using another.

The target sequence, ligand SMILES, etc. are automatically extracted from the
design output CSV (high_quality_designs.csv) - no need to specify them manually!

Output directory defaults to the design-output-dir if not specified.

Usage Examples:
---------------

1. Validate Chai designs with Boltz (AUTOMATIC - no target-sequence needed!):
   python run_validation_example.py --design-model chai \
       --design-output-dir ./results_chai/PDL1_binder_chai_testing \
       --validate-with boltz 

2. Validate Boltz designs with Chai (AUTOMATIC):
   python run_validation_example.py --design-model boltz \
       --design-output-dir ./results_boltz/PDL1_mix_aa_testing \
       --validate-with chai

3. Cross-validate with multiple models (AUTOMATIC):
   python run_validation_example.py --design-model chai \
       --design-output-dir ./results_chai/PDL1_binder_chai_testing \
       --validate-with boltz af3

4. Override target sequence if needed (manual):
   python run_validation_example.py --design-model chai \
       --design-output-dir ./results_chai/PDL1_binder_chai_testing \
       --target-sequence "FTVTVPKDLY..." \
       --validate-with boltz 
"""

import argparse
import subprocess
import os
import sys
import tempfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(
        description="Validate protein designs from one model using another",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Required arguments
    parser.add_argument("--design-model", type=str, required=True,
                       choices=["chai", "boltz", "af3"],
                       help="Model used for original design")
    parser.add_argument("--design-output-dir", type=str, required=True,
                       help="Path to design output directory (e.g., ./results_chai/PDL1_binder)")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Output directory for validation results (default: same as design-output-dir)")
    
    # Optional - auto-extracted from CSV if not provided
    parser.add_argument("--target-sequence", type=str, default=None,
                       help="Target protein sequence (auto-extracted from CSV if not provided)")
    
    # Validation model selection
    parser.add_argument("--validate-with", type=str, nargs="+", default=["boltz"],
                       choices=["chai", "boltz", "af3"],
                       help="Model(s) to use for validation (default: boltz)")
    
    # Optional arguments
    parser.add_argument("--ligand-smiles", type=str, default=None,
                       help="Ligand SMILES string (for ligand binding designs)")
    parser.add_argument("--ligand-ccd", type=str, default=None,
                       help="Ligand CCD code (for ligand binding designs)")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device for GPU models (default: cuda:0)")
    parser.add_argument("--num-recycles", type=int, default=3,
                       help="Number of recycles (default: 3)")
    parser.add_argument("--num-diffusion-steps", type=int, default=200,
                       help="Number of diffusion steps (default: 200)")
    
    # Validation thresholds
    parser.add_argument("--iptm-threshold", type=float, default=0.6,
                       help="iPTM threshold for validated designs (default: 0.6)")
    parser.add_argument("--plddt-threshold", type=float, default=0.7,
                       help="pLDDT threshold for validated designs (default: 0.7)")
    
    # AF3-specific options (like design module)
    parser.add_argument("--template-path", type=str, default=None,
                       help="Path to template structure for AF3 validation (PDB/CIF)")
    parser.add_argument("--msa-mode", type=str, default="single",
                       help="MSA mode for AF3: 'single', 'mmseqs', or path to .a3m file")

    parser.add_argument("--apo-rmsd-threshold", type=float, default=2.5,
                       help="Max allowed apo/holo binder Cα RMSD in Å (default: 2.5)")
    
    # PyRosetta options
    parser.add_argument("--include-rosetta-metrics", action="store_true", default=False,
                       help="Run PyRosetta relaxation and interface scoring (requires PyRosetta)")
    
    # Input options
    parser.add_argument("--input-csv", type=str, default=None,
                       help="Direct path to CSV with sequences (alternative to --design-output-dir)")

    # Buriedness filter
    parser.add_argument("--buriedness-threshold", type=float, default=None,
                       help="Min buriedness to include in validation (reads from high_quality_designs.csv 'buriedness' column)")
    
    args = parser.parse_args()

    # Default output_dir to design_output_dir if not provided
    if args.output_dir is None:
        args.output_dir = args.design_output_dir

    # Apply buriedness filter: subset high_quality_designs.csv and write a temp CSV
    if args.buriedness_threshold is not None:
        import pandas as pd
        designs_csv = args.input_csv or str(Path(args.design_output_dir) / "high_quality_designs.csv")
        bur_df = pd.read_csv(designs_csv)
        if "buriedness" not in bur_df.columns:
            print(f"Warning: 'buriedness' column not found in {designs_csv}. Skipping buriedness filter.")
        else:
            before = len(bur_df)
            filtered_df = bur_df[bur_df["buriedness"] > args.buriedness_threshold]
            print(f"Buriedness filter (>{args.buriedness_threshold}): {before} → {len(filtered_df)} designs")
            tmp_csv = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w")
            filtered_df.to_csv(tmp_csv.name, index=False)
            tmp_csv.close()
            args.input_csv = tmp_csv.name
            args.design_output_dir = None  # use input_csv instead
    
    # Build the validation command
    validation_script = Path(__file__).parent / "validation" / "run_validation.py"
    
    # Determine validation mode
    validate_models = args.validate_with
    
    # Filter out the design model from validation models (no self-validation)
    validate_models = [m for m in validate_models if m != args.design_model]
    
    if not validate_models:
        print(f"Warning: All validation models filtered out. Adding default validation model.")
        # Add a default validation model
        if args.design_model == "chai":
            validate_models = ["boltz"]
        elif args.design_model == "boltz":
            validate_models = ["chai"]
        else:
            validate_models = ["boltz"]
    
    print("\n" + "="*60)
    print("Cross-Model Validation")
    print("="*60)
    print(f"Design model: {args.design_model}")
    print(f"Validation models: {validate_models}")
    print(f"Design output: {args.input_csv if args.buriedness_threshold is not None else args.design_output_dir}")
    print(f"Output dir: {args.output_dir}")
    print(f"Validation thresholds: iPTM>={args.iptm_threshold}, pLDDT>={args.plddt_threshold}")
    
    print(f"Apo RMSD filter: enabled (threshold < {args.apo_rmsd_threshold} Å)")
    print("="*60 + "\n")
    
    # Check if we should use cross-validation or single model validation
    if len(validate_models) > 1:
        # Use cross-validation mode
        cmd = [
            "python", str(validation_script),
            "--mode", "cross",
            "--design-model", args.design_model,
            "--output-dir", args.output_dir,
            "--device", args.device,
            "--num-recycles", str(args.num_recycles),
            "--num-diffusion-steps", str(args.num_diffusion_steps),
            "--iptm-threshold", str(args.iptm_threshold),
            "--plddt-threshold", str(args.plddt_threshold),
        ]
        
        # Add PyRosetta option if enabled
        if args.include_rosetta_metrics:
            cmd.append("--include-rosetta-metrics")
        
        # Add target sequence only if provided (otherwise auto-extracted from CSV)
        if args.target_sequence:
            cmd.extend(["--target-sequence", args.target_sequence])
        
        # Add model selection flags
        for model in ["chai", "boltz", "af3"]:
            if model in validate_models:
                cmd.append(f"--use-{model}")
            else:
                cmd.append(f"--no-{model}")
        
    else:
        # Single model validation
        validation_model = validate_models[0]
        cmd = [
            "python", str(validation_script),
            "--mode", validation_model,
            "--output-dir", args.output_dir,
            "--device", args.device,
            "--num-recycles", str(args.num_recycles),
            "--num-diffusion-steps", str(args.num_diffusion_steps),
            "--iptm-threshold", str(args.iptm_threshold),
            "--plddt-threshold", str(args.plddt_threshold),
        ]
        
        # Add PyRosetta option if enabled
        if args.include_rosetta_metrics:
            cmd.append("--include-rosetta-metrics")
        
        # Add target sequence only if provided (otherwise auto-extracted from CSV)
        if args.target_sequence:
            cmd.extend(["--target-sequence", args.target_sequence])
    
    # Add input source
    if args.input_csv:
        cmd.extend(["--input-csv", args.input_csv])
    else:
        cmd.extend(["--design-output-dir", args.design_output_dir])
    
    # Add optional arguments
    if args.ligand_smiles:
        cmd.extend(["--ligand-smiles", args.ligand_smiles])
    if args.ligand_ccd:
        cmd.extend(["--ligand-ccd", args.ligand_ccd])

    
    # Add AF3-specific options (for AF3 validation mode)
    if args.template_path:
        cmd.extend(["--template-path", args.template_path])
    if args.msa_mode and args.msa_mode != "single":
        cmd.extend(["--msa-mode", args.msa_mode])
    
    
    cmd.extend(["--apo-rmsd-threshold", str(args.apo_rmsd_threshold)])
    
    print(f"Running: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, check
        =True)
        print(f"\n✅ Validation complete! Results saved to: {args.output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Validation failed with error code: {e.returncode}")
        sys.exit(1)


if __name__ == "__main__":
    main()


# python run_validation_example.py --design-model boltz --device cuda:3 \
#        --design-output-dir ./results_boltz/1TNF_trimer_contact_hotspot_A113_C73_boltz_v3 \
#        --validate-with af3 --msa-mode mmseqs


# python run_validation_example.py --design-model af3 \
#        --design-output-dir ./af3_ph_results/1TNF_binder_4_percent_X_70_alanine_bias_msa_v5_length_110_135_v5 \
#        --validate-with boltz --msa-mode mmseqs --target-sequence "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL" --include-rosetta-metrics --device cuda:1

# python run_validation_example.py --design-model af3 \
#        --design-output-dir ./af3_ph_results/1TNF_binder_4_percent_X_75_alanine_bias_msa_v5_length_110_135_v2 \
#        --validate-with boltz --msa-mode mmseqs --target-sequence "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL" --include-rosetta-metrics --device cuda:1

# python run_validation_example.py --design-model af3 \
#        --design-output-dir ./af3_ph_results/1TNF_binder_4_percent_X_70_alanine_bias_msa_v5_length_110_135 \
#        --validate-with boltz --msa-mode mmseqs --target-sequence "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL" --include-rosetta-metrics --device cuda:2


# python /home/jupyter-yehlin/ProteinHunter/validation/run_validation.py --mode boltz --output-dir ./af3_ph_results/1TNF_binder_3_percent_X_50_alanine_bias_template --device cuda:1 --num-recycles 3 --num-diffusion-steps 200 --iptm-threshold 0.6 --plddt-threshold 0.7 --target-sequence VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL:VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLLFAESGQVYFGIIAL --design-output-dir ./af3_ph_results/1TNF_binder_3_per
# cent_X_50_alanine_bias_template --msa-mode mmseqs


# python run_validation_example.py --design-model boltz --design-output-dir /home/jupyter-yehlin/ProteinHunter/results_boltz/6CZI_DFHBI_binder_mpnn_3_length_120_to_136_80_percent_X_v2_kill_helix --validate-with af3 --ligand-ccd 38E --device cuda:2


# python run_validation_example.py --design-model boltz \
#        --design-output-dir ./results_boltz/BAND3_ECD_binder_length_73_82_template_percent_X_70_90_v17 \
#        --validate-with af3 --include-rosetta-metrics --device cuda:1 --target-sequence "GLVRDIRRRYPYYLSDITDAFSPQVLAAVIFIYFAALSPAITFGGLLGEKTRNQMGVSELLISTAVQGILFALLGAQPLLVVGFSGPLLVFEEAFFSFCETNGLEYIVGRVWIGFWLILLVVLVVAFEGSFLVRFISRYTQEIFSFLISLIFIYETFSKLIKIFQDHPLQKTYNYNVLMVPKPQGPLPNTALLSLVLMAGTFFFAMMLRKFKNSSYFPGKLRRVIGDFGVPISILIMVLVDFFIQDTYTQKLSVPDGFKVSNSSARGWVIHPLGLRSEFPIWMMFASALPALLVFILIFLESQITTLIVSKPERKMVKGSGFHLDLLLVVGMGGVAALFGMPWLSATTVRSVTHANALTVMGKASTPGAAAQIQEVKEQRISGLLVAVLVGLSILMEPILSRIPLAVLFGIFLYMGVTSLSGIQLFDRILLLFKPPKYHPDVPYVKRVKTWRMHLFTGIQIICLAVLWVVKSTPASLALPFVLILTVPLRRVLLPLIFRNVELQCLD" --template-path /home/jupyter-yehlin/ProteinHunter/experiments/band3_targets/Band3_AF2_ECD_16982076_0001_best_relaxed.pdb

# python run_validation_example.py --design-model boltz \
#        --design-output-dir ./results_boltz/BAND3_ECD_binder_length_73_82_template_percent_X_50_70_v5 \
#        --validate-with af3 --include-rosetta-metrics --device cuda:1 --target-sequence "GLVRDIRRRYPYYLSDITDAFSPQVLAAVIFIYFAALSPAITFGGLLGEKTRNQMGVSELLISTAVQGILFALLGAQPLLVVGFSGPLLVFEEAFFSFCETNGLEYIVGRVWIGFWLILLVVLVVAFEGSFLVRFISRYTQEIFSFLISLIFIYETFSKLIKIFQDHPLQKTYNYNVLMVPKPQGPLPNTALLSLVLMAGTFFFAMMLRKFKNSSYFPGKLRRVIGDFGVPISILIMVLVDFFIQDTYTQKLSVPDGFKVSNSSARGWVIHPLGLRSEFPIWMMFASALPALLVFILIFLESQITTLIVSKPERKMVKGSGFHLDLLLVVGMGGVAALFGMPWLSATTVRSVTHANALTVMGKASTPGAAAQIQEVKEQRISGLLVAVLVGLSILMEPILSRIPLAVLFGIFLYMGVTSLSGIQLFDRILLLFKPPKYHPDVPYVKRVKTWRMHLFTGIQIICLAVLWVVKSTPASLALPFVLILTVPLRRVLLPLIFRNVELQCLD" --template-path /home/jupyter-yehlin/ProteinHunter/experiments/band3_targets/Band3_AF2_ECD_16982076_0001_best_relaxed.pdb



 # python run_validation_example.py --design-model boltz --design-output-dir /home/jupyter-yehlin/ProteinHunter/results_boltz/8BWR_P2E_binder_mpnn_3_length_140_to_165_80_percent_X_v5_revised_iptm --validate-with af3 --ligand-ccd P2E --device cuda:3 --iptm-threshold 0.8 --plddt-threshold 0.85

# python run_validation_example.py --design-model af3 \
#        --design-output-dir ./af3_ph_results/RBX1_2LGV_binder_length_80_to_130_msa \
#        --validate-with boltz --msa-mode mmseqs --target-sequence "MAAAMDVDTPSGTNSGAGKKRFEVKKWNAVALWAWDIVVDNCAICRNHIMDLCIECQANQASATSEECTVAWGVCNHAFHFHCISRWLKTRQVCPLDNREWEFQKYGH" --include-rosetta-metrics --device cuda:0


# python run_validation_example.py --design-model af3 --design-output-dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_110_136_percent_X_80_alanine_bias_template_v3 --validate-with boltz --ligand-ccd STR --device cuda:2 --iptm-threshold 0.8 --plddt-threshold 0.85

# python run_validation_example.py --design-model boltz --design-output-dir /home/jupyter-yehlin/ProteinHunter/results_boltz/Progesterone_STR_binder_mpnn_3_length_140_to_160_80_percent_X_v2 --validate-with af3 --ligand-ccd STR --device cuda:1 --iptm-threshold 0.8 --plddt-threshold 0.85


# python run_validation_example.py --design-model af3 --design-output-dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/Progesterone_STR_binder_mpnn_2_length_140_160_percent_X_90_v4 --validate-with boltz --ligand-ccd STR --device cuda:2 --iptm-threshold 0.8 --plddt-threshold 0.85




# python run_validation_example.py --design-model af3 \
#        --design-output-dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/Progesterone_STR_binder_mpnn_2_length_140_160_percent_X_80_v3 \
#        --validate-with boltz --msa-mode mmseqs --target-sequence "SSFSWDNCDEGKDPAVIRSLTLEPDPIIVPGNVTLSVMGSTSVPLSSPLKVDLVLEKEVAGLWIKIPCTDYIGSCTFEHFCDVLDMLIPTGEPCPEPLRTYGLPCHCPFKEGTYSLPKSEFVVPDLELPSWLTTGNYRIESVLSSSGKRLGCIKIAASLKGI" --include-rosetta-metrics --device cuda:2


# python run_validation_example.py --design-model af3 \
#        --design-output-dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/Progesterone_STR_binder_mpnn_2_length_140_160_percent_X_70_v2 \
#        --validate-with boltz --msa-mode mmseqs --target-sequence "SSFSWDNCDEGKDPAVIRSLTLEPDPIIVPGNVTLSVMGSTSVPLSSPLKVDLVLEKEVAGLWIKIPCTDYIGSCTFEHFCDVLDMLIPTGEPCPEPLRTYGLPCHCPFKEGTYSLPKSEFVVPDLELPSWLTTGNYRIESVLSSSGKRLGCIKIAASLKGI" --include-rosetta-metrics --device cuda:2




# python run_validation_example.py --design-model boltz \
#        --design-output-dir /home/jupyter-yehlin/ProteinHunter/results_boltz/1G13_GM2_nectinlength_90_to_140_percent_X_70 \
#        --validate-with af3 --msa-mode mmseqs --target-sequence "SSFSWDNCDEGKDPAVIRSLTLEPDPIIVPGNVTLSVMGSTSVPLSSPLKVDLVLEKEVAGLWIKIPCTDYIGSCTFEHFCDVLDMLIPTGEPCPEPLRTYGLPCHCPFKEGTYSLPKSEFVVPDLELPSWLTTGNYRIESVLSSSGKRLGCIKIAASLKGI" --include-rosetta-metrics --device cuda:2



#  python run_validation_example.py --design-model af3 \
#     --design-output-dir  /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_af3_2 \
#     --validate-with boltz --ligand-ccd 38E --device cuda:2




#  python run_validation_example.py --design-model boltz \
#     --design-output-dir  /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz_2 \
#     --validate-with af3 --ligand-ccd 38E --device cuda:0
 


# python run_validation_example.py --design-model af3 --design-output-dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/Progesterone_STR_binder_mpnn_2_length_140_160_percent_X_90_v4 --validate-with boltz --ligand-ccd STR --device cuda:0 --iptm-threshold 0.8 --plddt-threshold 0.85
# python run_validation_example.py --design-model af3 --design-output-dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/Progesterone_STR_binder_mpnn_2_length_140_160_percent_X_90_v3 --validate-with boltz --ligand-ccd STR --device cuda:0 --iptm-threshold 0.8 --plddt-threshold 0.85



# python run_validation_example.py --design-model af3 \
#        --design-output-dir ./af3_ph_results/RBX1_2LGV_binder_length_80_to_130_msa_2 \
#        --validate-with boltz --msa-mode mmseqs --target-sequence "MAAAMDVDTPSGTNSGAGKKRFEVKKWNAVALWAWDIVVDNCAICRNHIMDLCIECQANQASATSEECTVAWGVCNHAFHFHCISRWLKTRQVCPLDNREWEFQKYGH" --include-rosetta-metrics --device cuda:1





# python run_validation_example.py --design-model boltz \
#        --design-output-dir /home/jupyter-yehlin/ProteinHunter/results_boltz/1G13_GM2_nectinlength_90_to_140_percent_X_70 \
#        --validate-with af3 --msa-mode mmseqs --target-sequence "MQSLMQAPLLIALGLLLAAPAQAHLKKPSQLSSFSWDNCDEGKDPAVIRSLTLEPDPIIVPGNVTLSVMGSTSVPLSSPLKVDLVLEKEVAGLWIKIPCTDYIGSCTFEHFCDVLDMLIPTGEPCPEPLRTYGLPCHCPFKEGTYSLPKSEFVVPDLELPSWLTTGNYRIESVLSSSGKRLGCIKIAASLKGI" --include-rosetta-metrics --device cuda:1




# python run_validation_example.py --design-model af3 \
#        --design-output-dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/1G13_GM2_nectinlength_90_to_140_percent_X_80 \
#        --validate-with boltz --msa-mode mmseqs --target-sequence "MQSLMQAPLLIALGLLLAAPAQAHLKKPSQLSSFSWDNCDEGKDPAVIRSLTLEPDPIIVPGNVTLSVMGSTSVPLSSPLKVDLVLEKEVAGLWIKIPCTDYIGSCTFEHFCDVLDMLIPTGEPCPEPLRTYGLPCHCPFKEGTYSLPKSEFVVPDLELPSWLTTGNYRIESVLSSSGKRLGCIKIAASLKGI" --include-rosetta-metrics --device cuda:0




#  python run_validation_example.py --design-model boltz \
#     --design-output-dir  /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz_3 \
#     --validate-with af3 --ligand-ccd 38E --device cuda:0
 


 # python run_validation_example.py --design-model af3 \
 #    --design-output-dir  /home/jupyter-yehlin/ProteinHunter/af3_ph_results/8BWR_P2E_binder_mpnn_3_length_140_to_160_80_percent_X_v3 \
 #    --validate-with boltz --ligand-ccd P2E --device cuda:2

 # python run_validation_example.py --design-model af3 \
 #    --design-output-dir  /home/jupyter-yehlin/ProteinHunter/af3_ph_results/8BWR_P2E_binder_mpnn_3_length_140_to_160_65_to_90_percent_X_v4 \
 #    --validate-with boltz --ligand-ccd P2E --device cuda:2


#  python run_validation_example.py --design-model af3 \
#     --design-output-dir  /home/jupyter-yehlin/ProteinHunter/af3_ph_results/8BWR_P2E_binder_mpnn_3_length_140_to_160_65_to_90_percent_X_v4 \
#     --validate-with boltz --ligand-ccd P2E --device cuda:2

#  python run_validation_example.py --design-model boltz \
#     --design-output-dir  /home/jupyter-yehlin/ProteinHunter/results_boltz/8BWR_P2E_binder_mpnn_3_length_140_to_165_80_percent_X_v3_kill_helix \
#     --validate-with af3 --ligand-ccd P2E --device cuda:1

#  python run_validation_example.py --design-model boltz \
#     --design-output-dir  /home/jupyter-yehlin/ProteinHunter/results_boltz/8BWR_P2E_binder_mpnn_3_length_140_to_165_80_percent_X_v2 \
#     --validate-with af3 --ligand-ccd P2E --device cuda:1

#  python run_validation_example.py --design-model af3 \
#     --design-output-dir  /home/jupyter-yehlin/ProteinHunter/af3_ph_results/GM3_carbohydrate_portin_binder_length_150_to_200_percent_X_65 \
#     --validate-with boltz --buriedness-threshold 0.5 --device cuda:0