"""
Boltz Validator for cross-validation.

This module provides Boltz-based validation for protein designs
from any source (AF3, Chai, or other).
"""

import os
import gc
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List

import torch
import numpy as np

# Add boltz_ph to path
sys.path.insert(0, str(Path(__file__).parent.parent / "boltz_ph"))
sys.path.insert(0, str(Path(__file__).parent.parent / "boltz_ph" / "src"))

from validation.base import BaseValidator, ValidationInput, ValidationResult


class BoltzValidator(BaseValidator):
    """
    Boltz-based validator for cross-validation.
    
    Usage:
        validator = BoltzValidator(output_dir="./validation_results")
        
        # From CSV
        input_data = ValidationInput.from_csv(
            "designs.csv", 
            target_seq="MVKL...",
            ligand_smiles="CCO"
        )
        
        # Or from design output
        input_data = ValidationInput.from_design_output(
            "chai_results/",
            target_seq="MVKL...",
        )
        
        results = validator.validate_batch(input_data)
    """
    
    def __init__(self,
                 output_dir: str,
                 device: str = "cuda:0",
                 boltz_model_path: str = "~/.boltz/boltz2_conf.ckpt",
                 boltz_model_version: str = "boltz2",
                 recycling_steps: int = 3,
                 diffuse_steps: int = 200,
                 ccd_path: str = "~/.boltz/mols",
                 msa_mode: str = "mmseqs",  # "mmseqs" (target MSA) or "single"
                 binder_type: str = "protein",  # protein|dna|rna
                 msa_binder: bool = False,  # also MSA the binder chain A — required for antibodies
                 include_rosetta_metrics: bool = False,  # Whether to run PyRosetta relaxation and scoring
                 **kwargs):
        super().__init__(output_dir=output_dir, device=device, **kwargs)
        self.boltz_model_path = boltz_model_path
        self.boltz_model_version = boltz_model_version
        self.recycling_steps = recycling_steps
        self.diffuse_steps = diffuse_steps
        self.ccd_path = Path(ccd_path).expanduser()
        self.msa_mode = msa_mode
        # Chain A is single-sequence by default, which is correct for a de novo binder
        # (no homologs exist). An ANTIBODY binder is the exception: its framework is
        # germline and scoring it single-sequence collapses iPTM, so --msa-binder
        # mmseqs-searches chain A too. Mirrors af3_validator.msa_binder.
        self.binder_type = binder_type
        self.msa_binder = msa_binder
        self.include_rosetta_metrics = include_rosetta_metrics
        self.boltz_model = None
        self.ccd_lib = None
        self._msa_cache = {}
        
    @property
    def model_name(self) -> str:
        return "boltz"
    
    def initialize(self) -> None:
        """Initialize Boltz model."""
        from boltz_ph.model_utils import get_boltz_model, load_canonicals, process_msa
        self._process_msa = process_msa  # Store for later use
        
        # Expand paths
        model_path = str(Path(self.boltz_model_path).expanduser())
        
        # Load CCD library
        self.ccd_lib = load_canonicals(str(self.ccd_path))
        
        # Initialize Boltz model
        predict_args = {
            "recycling_steps": self.recycling_steps,
            "sampling_steps": self.diffuse_steps,
            "diffusion_samples": 1,
            "write_confidence_summary": True,
            "write_full_pae": False,
            "write_full_pde": False,
            "max_parallel_samples": 1,
        }
        
        self.boltz_model = get_boltz_model(
            checkpoint=model_path,
            predict_args=predict_args,
            device=self.device,
            model_version=self.boltz_model_version,
            no_potentials=True,
            grad_enabled=False,
        )
        
        self._initialized = True
        print(f"✓ Boltz {self.boltz_model_version} initialized on {self.device}")
    
    def _build_data_dict(self,
                         target_seq: str,
                         binder_seq: str,
                         binder_id: str = "binder",
                         ligand_smiles: Optional[str] = None,
                         ligand_ccd: Optional[str] = None,
                         nucleic_seq: Optional[str] = None,
                         nucleic_type: str = "dna") -> Dict[str, Any]:
        """Build Boltz data dictionary for prediction.
        
        Target sequences can be separated by ':' to create multiple chains.
        For example: "SEQ1:SEQ2:SEQ3" creates chains B, C, D.
        
        If msa_mode is "mmseqs", will run MMseqs2 to generate MSAs for target chains.
        """
        sequences = []
        
        # Add binder as chain A. Single-sequence by default (correct for de novo
        # binders — they have no homologs). With msa_binder=True (antibody designs)
        # chain A gets a real MMseqs2 MSA: the Ig framework is germline, and an
        # antibody scored single-sequence reads as a failed binder.
        binder_msa = "empty"
        if self.msa_binder:
            try:
                key = ("binder", binder_seq)
                if key not in self._msa_cache:
                    msa_dir = self.output_dir / "msa" / "binder"
                    msa_dir.mkdir(parents=True, exist_ok=True)
                    print("  Generating MSA for binder chain A (antibody framework)...")
                    self._msa_cache[key] = str(self._process_msa("A", binder_seq, msa_dir))
                binder_msa = self._msa_cache[key]
            except Exception as e:
                print(f"  ⚠️  Could not build binder MSA (falling back to single-seq): {e}")
                binder_msa = "empty"
        # See the note in af3_validator: ACGT are valid amino acids, so a nucleic
        # binder declared as protein folds silently as a peptide.
        _bt = (getattr(self, "binder_type", "protein") or "protein").lower()
        if _bt in ("dna", "rna"):
            sequences.append({_bt: {"id": ["A"], "sequence": binder_seq}})
        else:
            sequences.append({
                "protein": {
                    "id": ["A"],
                    "sequence": binder_seq,
                    "msa": binder_msa,
                }
            })
        
        # Handle target sequence (can be None for ligand-only or nucleic-only designs)
        target_chains = []
        if target_seq is not None:
            # Split target sequence by ':' to support multiple target chains
            target_chains = target_seq.split(':') if ':' in target_seq else [target_seq]
        elif not ligand_smiles and not ligand_ccd and not nucleic_seq:
            # If no target_seq, no ligand, and no nucleic acid, we can't validate
            error_msg = f"target_seq is None for binder {binder_id} and no ligand or nucleic acid provided. Cannot validate without target sequence, ligand, or nucleic acid."
            self.logger.error(error_msg) if hasattr(self, 'logger') and self.logger else None
            raise ValueError(error_msg)
        chain_ids = "BCDEFGHIJKLMNOPQRSTUVWXYZ"  # Available chain IDs after A
        
        # Add target protein chains if present
        for i, chain_seq in enumerate(target_chains):
            if i >= len(chain_ids):
                raise ValueError(f"Too many target chains (max {len(chain_ids)})")
            chain_id = chain_ids[i]
            chain_seq_clean = chain_seq.strip()
            
            # Determine MSA setting
            if self.msa_mode == "single":
                msa_value = "empty"
            elif self.msa_mode == "mmseqs":
                # Generate MSA using MMseqs2 if not already cached (global cache across all binders)
                if chain_seq_clean not in self._msa_cache:
                    msa_dir = self.output_dir / "msa" / "target"
                    msa_dir.mkdir(parents=True, exist_ok=True)
                    print(f"  Generating MSA for target chain {chain_id} (will be reused for all binders)...")
                    msa_npz_path = self._process_msa(chain_id, chain_seq_clean, msa_dir)
                    self._msa_cache[chain_seq_clean] = str(msa_npz_path)
                else:
                    print(f"  Reusing cached MSA for chain {chain_id}")
                msa_value = self._msa_cache[chain_seq_clean]
            elif i == 0:
                # Assume it's a path to an existing MSA file. One file describes one
                # chain, so it applies to the first target chain only -- handing it to
                # chains C, D... would align each against a different protein's homologs.
                msa_value = self.msa_mode
            else:
                print(f"  ⚠️  chain {chain_id}: single-sequence (one --msa-mode file "
                      f"cannot cover multiple target chains; use --msa-mode mmseqs)")
                msa_value = "empty"
            
            sequences.append({
                "protein": {
                    "id": [chain_id],
                    "sequence": chain_seq_clean,
                    "msa": msa_value,
                }
            })
        
        # Determine next available chain ID for ligand/nucleic
        next_chain_idx = len(target_chains)
        
        # Add ligand if present
        if ligand_smiles:
            ligand_chain_id = chain_ids[next_chain_idx] if next_chain_idx < len(chain_ids) else "Z"
            sequences.append({
                "ligand": {"id": [ligand_chain_id], "smiles": ligand_smiles}
            })
            next_chain_idx += 1
        elif ligand_ccd:
            ligand_chain_id = chain_ids[next_chain_idx] if next_chain_idx < len(chain_ids) else "Z"
            sequences.append({
                "ligand": {"id": [ligand_chain_id], "ccd": ligand_ccd}
            })
            next_chain_idx += 1
        
        # Add nucleic acid if present
        if nucleic_seq:
            nucleic_chain_id = chain_ids[next_chain_idx] if next_chain_idx < len(chain_ids) else "Z"
            sequences.append({
                nucleic_type: {"id": [nucleic_chain_id], "sequence": nucleic_seq}
            })
        
        data = {"sequences": sequences}
        return data
    
    def _build_apo_data_dict(self, binder_seq: str) -> Dict[str, Any]:
        """Build Boltz data dict for the binder alone (no target, no ligand)."""
        return {
            "sequences": [
                {
                    "protein": {
                        "id": ["A"],
                        "sequence": binder_seq,
                        "msa": "empty",
                    }
                }
            ]
        }

    def validate_single(self,
                        target_seq: str,
                        binder_seq: str,
                        binder_id: str,
                        ligand_smiles: Optional[str] = None,
                        ligand_ccd: Optional[str] = None,
                        target_msa_path: Optional[str] = None,
                        original_structure_path: Optional[str] = None,
                        **kwargs) -> ValidationResult:
        """
        Validate a single binder sequence with Boltz.
        
        Args:
            target_seq: Target protein sequence
            binder_seq: Binder sequence to validate
            binder_id: Identifier for the binder
            ligand_smiles: Optional SMILES string for ligand
            ligand_ccd: Optional CCD code for ligand
            target_msa_path: Optional path to target MSA (not used directly in Boltz)
            
        Returns:
            ValidationResult with Boltz metrics
        """
        from boltz_ph.model_utils import run_prediction, save_pdb, clean_memory
        from boltz_ph.constants import CHAIN_TO_NUMBER
        from boltz_ph.pipeline import ipSAE
        
        if not self._initialized:
            self.initialize()
        
        # Build data dictionary (with MSA generation if msa_mode is "mmseqs")
        data = self._build_data_dict(
            target_seq=target_seq,
            binder_seq=binder_seq,
            binder_id=binder_id,
            ligand_smiles=ligand_smiles,
            ligand_ccd=ligand_ccd,
        )
        
        binder_chain = "A"

        try:
            # Run Boltz prediction
            output, structure, asym_ids = run_prediction(
                data,
                binder_chain,
                randomly_kill_helix_feature=False,
                negative_helix_constant=0.0,
                boltz_model=self.boltz_model,
                ccd_lib=self.ccd_lib,
                ccd_path=self.ccd_path,
                logmd=False,
                device=self.device,
                boltz_model_version=self.boltz_model_version,
                pocket_conditioning=False,
            )
            
            # Check if prediction failed (e.g., out of memory)
            if output.get("exception", False):
                error_msg = f"Boltz prediction failed for {binder_id} (likely out of memory or other runtime error)"
                print(f"  Error: {error_msg}")
                self.logger.error(error_msg)
                raise RuntimeError(error_msg)
            
            # Check if required keys exist
            if "pair_chains_iptm" not in output:
                error_msg = f"Missing 'pair_chains_iptm' in Boltz output for {binder_id}"
                print(f"  Error: {error_msg}")
                self.logger.error(error_msg)
                raise KeyError(error_msg)
            
            # Calculate native pair_chains_iptm (kept as reference)
            binder_chain_idx = CHAIN_TO_NUMBER[binder_chain]
            pair_chains = output["pair_chains_iptm"]
            if len(pair_chains) > 1:
                values = [
                    float(np.max([
                        pair_chains[binder_chain_idx][i].detach().cpu().numpy(),
                        pair_chains[i][binder_chain_idx].detach().cpu().numpy()
                    ]))
                    for i in range(len(pair_chains))
                    if i != binder_chain_idx
                ]
                iptm_native = float(np.max(values) if values else 0.0)
            else:
                iptm_native = 0.0
            iptm = iptm_native

            # Calculate ipSAE from PAE matrix
            ipsae_value = None
            if "pae" in output:
                try:
                    pae_matrix = output["pae"].detach().cpu().numpy()
                    asym_ids_flat = asym_ids.flatten()
                    num_tokens = len(asym_ids_flat)

                    ipsae_min, ipsae_max, ipsae_mean = ipSAE(
                        num_tokens=num_tokens,
                        asym_ids=asym_ids_flat,
                        full_pae=pae_matrix
                    )

                    ipsae_min_values = ipsae_min[0][0][1:]
                    ipsae_value = float(np.max(ipsae_min_values)) if len(ipsae_min_values) > 0 else None
                except Exception as e:
                    print(f"  Warning: Could not calculate ipSAE: {e}")
                    ipsae_value = None
            
            # Get pLDDT
            complex_plddt = float(
                output.get("complex_plddt", torch.tensor([0.0])).detach().cpu().numpy()[0]
            )
            
            complex_iplddt = float(
                output.get("complex_iplddt", torch.tensor([0.0])).detach().cpu().numpy()[0]
            )
            
            # Get PTM if available
            ptm_val = output.get("ptm", None)
            if ptm_val is not None:
                if isinstance(ptm_val, torch.Tensor):
                    ptm = float(ptm_val.detach().cpu().numpy()[0]) if ptm_val.numel() > 0 else None
                else:
                    ptm = float(ptm_val)
            else:
                ptm = None
            
            # Get per-residue pLDDT and use asym_ids from run_prediction for binder/target pLDDT
            if "plddt" not in output:
                error_msg = f"Missing 'plddt' in Boltz output for {binder_id}"
                print(f"  Error: {error_msg}")
                self.logger.error(error_msg)
                raise KeyError(error_msg)
            plddts = output["plddt"].detach().cpu().numpy()[0]
            
            # asym_ids is returned from run_prediction as numpy array
            asym_ids_np = asym_ids.flatten() if asym_ids is not None else None
            
            if asym_ids_np is not None:
                # Binder is chain A (asym_id = 0)
                binder_mask = asym_ids_np == 0
                # Targets are other chains (asym_id > 0)
                target_mask = asym_ids_np > 0
                
                # Calculate per-chain pLDDT (handle length mismatch)
                min_len = min(len(plddts), len(asym_ids_np))
                plddts_trimmed = plddts[:min_len]
                binder_mask_trimmed = binder_mask[:min_len]
                target_mask_trimmed = target_mask[:min_len]
                
                binder_plddt = float(plddts_trimmed[binder_mask_trimmed].mean()) if binder_mask_trimmed.any() else None
                target_plddt = float(plddts_trimmed[target_mask_trimmed].mean()) if target_mask_trimmed.any() else None
            else:
                binder_plddt = None
                target_plddt = None
            
            # Save structure - use filename from original_structure_path if available
            if "coords" not in output:
                error_msg = f"Missing 'coords' in Boltz output for {binder_id}"
                print(f"  Error: {error_msg}")
                self.logger.error(error_msg)
                raise KeyError(error_msg)
            
            boltz_struct_dir = self.output_dir / "boltz_structures"
            boltz_struct_dir.mkdir(parents=True, exist_ok=True)
            if original_structure_path:
                # Use the original filename stem but force .pdb extension (save_pdb writes PDB format).
                original_stem = Path(original_structure_path).stem
                structure_path = boltz_struct_dir / f"{original_stem}.pdb"
            else:
                structure_path = boltz_struct_dir / f"{binder_id}_boltz.pdb"
            save_pdb(structure, output["coords"], plddts, str(structure_path))
            
            # Additional metrics dict
            additional_metrics = {
                "iplddt": complex_iplddt,
                "per_chain_iptm": ";".join([f"{float(v):.4f}" for v in values]) if len(pair_chains) > 1 else "",
            }
            
            # ------------------------------------------------------------------
            # Apo structure prediction and binder Cα RMSD (always run)
            # ------------------------------------------------------------------
            binder_apo_rmsd_value = None
            try:
                print(f"\n  🔬 Predicting apo structure for {binder_id} (binder only, no target/ligand)...")
                apo_data = self._build_apo_data_dict(binder_seq)

                apo_output, apo_structure, _ = run_prediction(
                    apo_data,
                    "A",
                    randomly_kill_helix_feature=False,
                    negative_helix_constant=0.0,
                    boltz_model=self.boltz_model,
                    ccd_lib=self.ccd_lib,
                    ccd_path=self.ccd_path,
                    logmd=False,
                    device=self.device,
                    boltz_model_version=self.boltz_model_version,
                    pocket_conditioning=False,
                )

                if not apo_output.get("exception", False) and "coords" in apo_output and "plddt" in apo_output:
                    apo_plddts = apo_output["plddt"].detach().cpu().numpy()[0]
                    apo_structure_dir = self.output_dir / "boltz_structures_apo"
                    apo_structure_dir.mkdir(parents=True, exist_ok=True)
                    apo_pdb_path = apo_structure_dir / f"{binder_id}_apo_boltz.pdb"
                    save_pdb(apo_structure, apo_output["coords"], apo_plddts, str(apo_pdb_path))

                    holo_coords = self._extract_ca_coords(str(structure_path), chain_id="A")
                    apo_coords  = self._extract_ca_coords(str(apo_pdb_path), chain_id="A")
                    binder_apo_rmsd_value = self._kabsch_rmsd(holo_coords, apo_coords)

                    if binder_apo_rmsd_value is not None:
                        print(f"  ✓ Apo Cα RMSD (holo vs apo binder): {binder_apo_rmsd_value:.3f} Å")
                        additional_metrics['apo_structure_path'] = str(apo_pdb_path)
                    else:
                        print(f"  ⚠️  Could not calculate apo RMSD for {binder_id}")
                else:
                    print(f"  ⚠️  Apo Boltz prediction failed for {binder_id}")

            except Exception as _apo_err:
                print(f"  ⚠️  Apo structure prediction failed for {binder_id}: {_apo_err}")
                import traceback as _tb
                _tb.print_exc()
            # ------------------------------------------------------------------

            result = ValidationResult(
                binder_id=binder_id,
                binder_sequence=binder_seq,
                iptm=iptm,
                plddt=complex_plddt,
                ipsae=ipsae_value,
                ptm=ptm,
                binder_plddt=binder_plddt,
                target_plddt=target_plddt,
                structure_path=str(structure_path),
                binder_apo_rmsd=binder_apo_rmsd_value,
                additional_metrics=additional_metrics
            )
            
            return result
            
        finally:
            clean_memory()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def cleanup(self) -> None:
        """Clean up Boltz resources."""
        if self.boltz_model is not None:
            del self.boltz_model
            self.boltz_model = None
        if self.ccd_lib is not None:
            del self.ccd_lib
            self.ccd_lib = None
        super().cleanup()


def validate_with_boltz(
    input_csv: str = None,
    design_output_dir: str = None,
    target_sequence: str = None,
    output_dir: str = "./boltz_validation",
    ligand_smiles: str = None,
    ligand_ccd: str = None,
    device: str = "cuda:0",
    boltz_model_path: str = "boltz2",
    boltz_model_version: str = "boltz2",
    recycling_steps: int = 3,
    diffuse_steps: int = 200,
) -> str:
    """
    Convenience function to run Boltz validation.
    
    Args:
        input_csv: Path to CSV with binder sequences
        design_output_dir: Path to design output directory
        target_sequence: Target protein sequence
        output_dir: Where to save validation results
        ligand_smiles: Optional SMILES for ligand
        ligand_ccd: Optional CCD code for ligand
        device: Device to use
        boltz_model_path: Path to Boltz model checkpoint
        boltz_model_version: Boltz model version
        recycling_steps: Number of recycling steps
        diffuse_steps: Number of diffusion steps
        
    Returns:
        Path to results CSV
    """
    if target_sequence is None:
        raise ValueError("target_sequence is required")
    
    # Load input
    if input_csv:
        validation_input = ValidationInput.from_csv(
            input_csv,
            target_seq=target_sequence,
            ligand_smiles=ligand_smiles,
            ligand_ccd=ligand_ccd,
        )
    elif design_output_dir:
        validation_input = ValidationInput.from_design_output(
            design_output_dir,
            target_seq=target_sequence,
            ligand_smiles=ligand_smiles,
            ligand_ccd=ligand_ccd,
        )
    else:
        raise ValueError("Either input_csv or design_output_dir must be provided")
    
    # Run validation
    validator = BoltzValidator(
        output_dir=output_dir,
        device=device,
        boltz_model_path=boltz_model_path,
        boltz_model_version=boltz_model_version,
        recycling_steps=recycling_steps,
        diffuse_steps=diffuse_steps,
    )
    
    try:
        results = validator.validate_batch(validation_input)
        return str(Path(output_dir) / "boltz_validation_results.csv")
    finally:
        validator.cleanup()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate designs with Boltz")
    parser.add_argument("--input-csv", type=str, help="Input CSV with sequences")
    parser.add_argument("--design-output-dir", type=str, help="Design output directory")
    parser.add_argument("--target-sequence", type=str, required=True, help="Target sequence")
    parser.add_argument("--output-dir", type=str, default="./boltz_validation", help="Output directory")
    parser.add_argument("--ligand-smiles", type=str, help="Ligand SMILES")
    parser.add_argument("--ligand-ccd", type=str, help="Ligand CCD code")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    parser.add_argument("--boltz-model-path", type=str, default="~/.boltz/boltz2_conf.ckpt")
    parser.add_argument("--boltz-model-version", type=str, default="boltz2")
    parser.add_argument("--recycling-steps", type=int, default=3)
    parser.add_argument("--diffuse-steps", type=int, default=200)
    
    args = parser.parse_args()

    results_path = validate_with_boltz(
        input_csv=args.input_csv,
        design_output_dir=args.design_output_dir,
        target_sequence=args.target_sequence,
        output_dir=args.output_dir,
        ligand_smiles=args.ligand_smiles,
        ligand_ccd=args.ligand_ccd,
        device=args.device,
        boltz_model_path=args.boltz_model_path,
        boltz_model_version=args.boltz_model_version,
        recycling_steps=args.recycling_steps,
        diffuse_steps=args.diffuse_steps,
    )
    
    print(f"\n✓ Validation complete! Results: {results_path}")
