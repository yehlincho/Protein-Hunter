"""
Chai-1 Validator for cross-validation.

This module provides Chai-1 based validation for protein designs
from any source (AF3, Boltz, or other).
"""

import os
import gc
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any

import torch
import numpy as np

from validation.base import BaseValidator, ValidationInput, ValidationResult

def ipSAE(
    *,
    num_tokens: int,
    asym_ids: np.ndarray,
    full_pae: np.ndarray,
    mask: np.ndarray = None,
    pae_cutoff: float = 10,
):
    """Calculate interface predicted Structural Alignment Error (ipSAE)."""
    if mask is None:
        mask = np.ones(shape=full_pae.shape[1:], dtype=bool)
    
    full_pae = full_pae[:, :num_tokens, :num_tokens]
    mask = mask[:num_tokens, :num_tokens]
    asym_ids = asym_ids[:num_tokens]
    
    unique_asym_ids = np.unique(asym_ids)
    num_chains = len(unique_asym_ids)
    num_samples = full_pae.shape[0]
    ipsae = np.zeros((num_samples, num_chains, num_chains))
    
    def d0_from_L(L: np.ndarray) -> float:
        d0 = 1.24 * (np.cbrt(L - 15)) - 1.8
        return d0.clip(min=1)

    for idx1, asym_id_1 in enumerate(unique_asym_ids):
        subset = full_pae[:, asym_ids == asym_id_1, :]       
        subset_mask = mask[asym_ids == asym_id_1, :]         
        
        for idx2, asym_id_2 in enumerate(unique_asym_ids):
            subsubset = subset[:, :, asym_ids == asym_id_2]            
            subsubset_mask = subset_mask[:, asym_ids == asym_id_2]     
            
            subsubset_pae_mask = subsubset < pae_cutoff 
            A = np.sum(subsubset_pae_mask, axis=-1) > 0 
            B = np.sum(subsubset_pae_mask, axis=-2) > 0 
            L = A.sum(axis=1) + B.sum(axis=1)
            d0 = d0_from_L(L)
            
            tmp = 1.0 / (1.0 + (subsubset / d0[:, None, None]) ** 2)  
            numer = (tmp * subsubset_pae_mask).sum(axis=-1) 
            counts = subsubset_pae_mask.sum(axis=-1)          
            
            res_val = np.divide(numer, counts, out=np.zeros_like(numer, dtype=float), where=counts > 0) 
            ipsae[:, idx1, idx2] = np.max(res_val, axis=-1)

    ipsae_min = np.minimum(ipsae, np.transpose(ipsae, (0, 2, 1)))
    ipsae_max = np.maximum(ipsae, np.transpose(ipsae, (0, 2, 1)))
    ipsae_mean = 0.5 * (ipsae + np.transpose(ipsae, (0, 2, 1)))
    
    return ipsae_min, ipsae_max, ipsae_mean


class ChaiValidator(BaseValidator):
    """
    Chai-1 based validator for cross-validation.
    
    Usage:
        validator = ChaiValidator(output_dir="./validation_results")
        
        # From CSV
        input_data = ValidationInput.from_csv(
            "designs.csv", 
            target_seq="MVKL...",
            ligand_ccd="38E"
        )
        
        # Or from design output
        input_data = ValidationInput.from_design_output(
            "boltz_results/high_iptm_yaml",
            target_seq="MVKL...",
            ligand_ccd="38E"  
        )
        
        results = validator.validate_batch(input_data)
    """
    
    def __init__(self,
                 output_dir: str,
                 device: str = "cuda:0",
                 num_trunk_recycles: int = 3,
                 num_diffn_timesteps: int = 200,
                 use_esm: bool = True,
                 msa_binder: bool = False,
                 binder_type: str = "protein",
                 include_rosetta_metrics: bool = False,  # Whether to run PyRosetta relaxation and scoring
                 **kwargs):
        if binder_type not in ("protein", "antibody"):
            raise NotImplementedError("This validator supports protein binders only; use AF3, Boltz, or ESMFold2 for DNA/RNA.")
        super().__init__(output_dir=output_dir, device=device, **kwargs)
        # Chai is driven here with ESM embeddings and no MSA for ANY chain
        # (validate_single only builds an msa_directory when target_msa_path is
        # supplied, and run_validation.py never supplies one). There is therefore no
        # way to honour --msa-binder, and silently scoring an antibody
        # single-sequence is the exact failure mode the flag exists to prevent
        # (cAb-Lys3: 0.18 single-seq vs 0.83 with a binder MSA) — so refuse instead.
        if msa_binder:
            raise NotImplementedError(
                "ChaiValidator does not support --msa-binder: this Chai path feeds no "
                "MSA to any chain (ESM embeddings only), so an antibody binder would be "
                "scored single-sequence and its iPTM would be meaninglessly low. "
                "Validate antibody designs with --mode af3 (best supported) or boltz, "
                "which implement --msa-binder."
            )
        self.msa_binder = False
        self.num_trunk_recycles = num_trunk_recycles
        self.num_diffn_timesteps = num_diffn_timesteps
        self.use_esm = use_esm
        self.include_rosetta_metrics = include_rosetta_metrics
        self.folder = None
        
    @property
    def model_name(self) -> str:
        return "chai"
    
    def initialize(self) -> None:
        """Initialize Chai-1 model."""
        from chai_ph.predict import ChaiFolder
        self.folder = ChaiFolder(device=self.device)
        self._initialized = True
        print(f"✓ Chai-1 initialized on {self.device}")
    
    def _ccd_to_smiles(self, ccd_code: str) -> str:
        """Fetch SMILES for a single CCD code from RCSB PDB."""
        import requests
        ccd_code = ccd_code.strip().upper()
        url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd_code}"
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        descriptors = data.get("rcsb_chem_comp_descriptor", {})
        smiles = descriptors.get("smiles_stereo") or descriptors.get("smiles")
        if not smiles:
            raise ValueError(f"No SMILES found for CCD '{ccd_code}' in RCSB response")
        return smiles

    def _get_smiles_list(self, ligand_ccd: Optional[str], ligand_smiles: Optional[str]) -> List[str]:
        """Return a list of SMILES strings for all ligands.

        Handles comma-separated CCD codes and/or comma-separated SMILES strings.
        Returns an empty list if no ligand specified.
        """
        if ligand_smiles:
            # Support comma-separated SMILES
            return [s.strip() for s in ligand_smiles.split(",") if s.strip()]
        if ligand_ccd:
            ccds = [c.strip() for c in ligand_ccd.split(",") if c.strip()]
            smiles_list = []
            for ccd in ccds:
                print(f"  Looking up SMILES for CCD '{ccd}' from RCSB PDB...")
                smiles_list.append(self._ccd_to_smiles(ccd))
            return smiles_list
        return []
    
    def _prepare_msa(self, target_msa_path: Optional[str], msa_cache_dir: Path) -> Optional[Path]:
        """Prepare MSA for Chai if available."""
        if target_msa_path is None:
            return None
            
        from chai_lab.data.parsing.msas.data_source import MSADataSource
        from chai_lab.data.parsing.msas.aligned_pqt import merge_multi_a3m_to_aligned_dataframe
        
        a3m_path = Path(target_msa_path)
        msa_cache_dir.mkdir(parents=True, exist_ok=True)
        
        msa_spec = {a3m_path: MSADataSource.UNIREF90}
        df = merge_multi_a3m_to_aligned_dataframe(msa_spec)
        query_seq = df.iloc[0]["sequence"]
        hash_name = hashlib.sha256(query_seq.encode()).hexdigest()
        output_path = msa_cache_dir / f"{hash_name}.aligned.pqt"
        df.to_parquet(output_path)
        
        return msa_cache_dir
    
    def validate_single(self,
                        target_seq: str,
                        binder_seq: str,
                        binder_id: str,
                        ligand_smiles: Optional[str] = None,
                        ligand_ccd: Optional[str] = None,
                        target_msa_path: Optional[str] = None,
                        **kwargs) -> ValidationResult:
        """
        Validate a single binder sequence with Chai-1.
        
        Args:
            target_seq: Target protein sequence
            binder_seq: Binder sequence to validate
            binder_id: Identifier for the binder
            ligand_smiles: Optional SMILES string for ligand
            ligand_ccd: Optional CCD code for ligand
            target_msa_path: Optional path to target MSA (.a3m)
            
        Returns:
            ValidationResult with Chai-1 metrics
        """
        if not self._initialized:
            self.initialize()
        
        # Prepare MSA if available
        msa_dir = None
        if target_msa_path:
            msa_cache = self.output_dir / "msa_cache"
            msa_dir = self._prepare_msa(target_msa_path, msa_cache)
        
        # Get SMILES for ligand(s)
        smiles_list = self._get_smiles_list(ligand_ccd, ligand_smiles)

        # Build chain definitions
        # Chain A: Binder, Chain B+: Target(s), Chain X+: Ligand(s) (if present)
        # Target sequences can be separated by ':' to create multiple chains
        chains = [
            [binder_seq, "A", "protein", {"use_esm": self.use_esm}],
        ]

        # Split target sequence by ':' to support multiple target chains (optional)
        target_chains = target_seq.split(':') if target_seq and ':' in target_seq else ([target_seq] if target_seq else [])
        chain_ids = "BCDEFGHIJKLMNOPQRSTUVWXYZ"  # Available chain IDs after A

        for i, chain_seq in enumerate(target_chains):
            if i >= len(chain_ids):
                raise ValueError(f"Too many target chains (max {len(chain_ids)})")
            chain_id = chain_ids[i]
            chains.append([chain_seq.strip(), chain_id, "protein", {"use_esm": self.use_esm}])

        # Determine next available chain ID for ligand(s)
        next_chain_idx = len(target_chains)

        for smiles in smiles_list:
            ligand_chain_id = chain_ids[next_chain_idx] if next_chain_idx < len(chain_ids) else "Z"
            chains.append([smiles, ligand_chain_id, "ligand", {}])
            next_chain_idx += 1
        
        try:
            # Run Chai-1 prediction
            self.folder.prep_inputs(chains, msa_directory=msa_dir)
            self.folder.get_embeddings()
            self.folder.run_trunk(num_trunk_recycles=self.num_trunk_recycles)
            self.folder.sample(num_diffn_timesteps=self.num_diffn_timesteps)
            
            res = self.folder.state.result
            num_tokens = self.folder.state.feature_context.structure_context.num_tokens
            
            # Extract PAE for ipSAE calculation
            pae_np = res["pae"].detach().cpu().numpy() if isinstance(res["pae"], torch.Tensor) else res["pae"]
            if pae_np.ndim == 2:
                pae_np = pae_np[np.newaxis, ...]
            
            # Get asym IDs
            full_asym_ids = self.folder.state.batch_inputs["token_asym_id"].squeeze().detach().cpu().numpy()
            asym_ids_np = full_asym_ids[:num_tokens]
            
            # Calculate ipSAE
            i_min, i_max, i_mean = ipSAE(num_tokens=num_tokens, asym_ids=asym_ids_np, full_pae=pae_np)
            
            # Extract pLDDT for each chain
            plddt_all = res["plddt"].cpu().numpy() if isinstance(res["plddt"], torch.Tensor) else res["plddt"]
            binder_plddt = plddt_all[asym_ids_np == 1].mean()
            # Target pLDDT: average across all target chains (asym_ids 2, 3, 4, ...)
            num_target_chains = len(target_chains)
            target_plddts = [plddt_all[asym_ids_np == (i + 2)].mean() for i in range(num_target_chains)]
            target_plddt = np.mean(target_plddts) if target_plddts else 0.0
            
            # Get iptm - ensure it's a Python float
            iptm_val = res["iptm"]
            if isinstance(iptm_val, torch.Tensor):
                iptm_global = float(iptm_val.cpu().item())
            else:
                iptm_global = float(iptm_val)

            # Binder-specific iPTM from per-chain-pair matrix (chain 0 = binder, asym_id=1)
            cp_iptm = res.get("per_chain_pair_iptm", None)
            if cp_iptm is not None:
                cp_iptm = cp_iptm.squeeze()
                if cp_iptm.ndim == 2 and cp_iptm.shape[-1] > 1:
                    values = [
                        max(float(cp_iptm[0][i]), float(cp_iptm[i][0]))
                        for i in range(1, cp_iptm.shape[-1])
                    ]
                    iptm = float(np.max(values)) if values else iptm_global
                else:
                    iptm = iptm_global
            else:
                iptm = iptm_global
            
            # Get ptm - ensure it's a Python float
            ptm_val = res.get("ptm", res.get("complex_ptm", None))
            if ptm_val is not None:
                if isinstance(ptm_val, torch.Tensor):
                    ptm = float(ptm_val.cpu().item())
                else:
                    ptm = float(ptm_val)
            else:
                ptm = None
            
            # Get ranking_score - ensure it's a Python float
            ranking_val = res.get("ranking_score", None)
            if ranking_val is not None:
                if isinstance(ranking_val, torch.Tensor):
                    ranking_score = float(ranking_val.cpu().item())
                else:
                    ranking_score = float(ranking_val)
            else:
                ranking_score = None
            
            # ipSAE between binder and all target chains
            num_target_chains = len(target_chains)
            ipsae_min_vals = [float(i_min[0, 0, i+1]) for i in range(num_target_chains)]
            ipsae_binder_target = np.max(ipsae_min_vals) if ipsae_min_vals else 0.0

            ipsae_max_vals = [float(i_max[0, 0, i+1]) for i in range(num_target_chains)]
            ipsae_mean_vals = [float(i_mean[0, 0, i+1]) for i in range(num_target_chains)]

            # Save structure
            chai_struct_dir = self.output_dir / "chai_structures"
            chai_struct_dir.mkdir(parents=True, exist_ok=True)
            structure_path = chai_struct_dir / f"{binder_id}_chai.cif"
            self.folder.save(structure_path, use_entity_names=True)

            # Additional metrics dict
            additional_metrics = {
                "ipsae_min": float(np.max(ipsae_min_vals)) if ipsae_min_vals else 0.0,
                "ipsae_max": float(np.max(ipsae_max_vals)) if ipsae_max_vals else 0.0,
                "ipsae_mean": float(np.max(ipsae_mean_vals)) if ipsae_mean_vals else 0.0,
                "per_chain_ipsae": ";".join([f"{v:.4f}" for v in ipsae_mean_vals]),
                "iptm_global": iptm_global,
            }
            
            # Add ligand metrics if present (ligand chains come after all target chains)
            if smiles_list:
                ligand_ipsae_values = []
                for lig_idx in range(len(smiles_list)):
                    ligand_chain_idx = num_target_chains + 1 + lig_idx  # 0=binder, 1..N=targets, N+1..=ligands
                    ligand_ipsae_values.append(float(i_mean[0, 0, ligand_chain_idx]))
                additional_metrics["ipsae_binder_ligand"] = float(np.mean(ligand_ipsae_values))
            

            binder_apo_rmsd_value = None
            try:
                print(f"\n  🔬 Predicting apo structure for {binder_id} (binder only, no target/ligand)...")
                apo_chains = [
                    [binder_seq, "A", "protein", {"use_esm": self.use_esm}],
                ]
                self.folder.prep_inputs(apo_chains, msa_directory=None)
                self.folder.get_embeddings()
                self.folder.run_trunk(num_trunk_recycles=self.num_trunk_recycles)
                self.folder.sample(num_diffn_timesteps=self.num_diffn_timesteps)

                apo_structure_dir = self.output_dir / "chai_structures_apo"
                apo_structure_dir.mkdir(parents=True, exist_ok=True)
                apo_cif_path = apo_structure_dir / f"{binder_id}_apo_chai.cif"
                self.folder.save(apo_cif_path, use_entity_names=True)

                holo_coords = self._extract_ca_coords(str(structure_path), chain_id="A")
                apo_coords  = self._extract_ca_coords(str(apo_cif_path), chain_id="A")
                binder_apo_rmsd_value = self._kabsch_rmsd(holo_coords, apo_coords)

                if binder_apo_rmsd_value is not None:
                    print(f"  ✓ Apo Cα RMSD (holo vs apo binder): {binder_apo_rmsd_value:.3f} Å")
                    additional_metrics['apo_structure_path'] = str(apo_cif_path)
                else:
                    print(f"  ⚠️  Could not calculate apo RMSD for {binder_id}")

            except Exception as _apo_err:
                print(f"  ⚠️  Apo structure prediction failed for {binder_id}: {_apo_err}")
                import traceback as _tb
                _tb.print_exc()
            # ------------------------------------------------------------------

            result = ValidationResult(
                binder_id=binder_id,
                binder_sequence=binder_seq,
                iptm=iptm,
                plddt=float(plddt_all.mean()),
                ipsae=float(ipsae_binder_target),
                ptm=ptm,
                ranking_score=ranking_score,
                binder_plddt=float(binder_plddt),
                target_plddt=float(target_plddt),
                structure_path=str(structure_path),
                binder_apo_rmsd=binder_apo_rmsd_value,
                additional_metrics=additional_metrics
            )
            
            return result
            
        finally:
            self.folder.full_cleanup()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def cleanup(self) -> None:
        """Clean up Chai-1 resources."""
        if self.folder is not None:
            self.folder.full_cleanup()
            del self.folder
            self.folder = None
        super().cleanup()


def validate_with_chai(
    input_csv: str = None,
    design_output_dir: str = None,
    target_sequence: str = None,
    output_dir: str = "./chai_validation",
    ligand_smiles: str = None,
    ligand_ccd: str = None,
    target_msa_path: str = None,
    device: str = "cuda:0",
    num_trunk_recycles: int = 3,
    num_diffn_timesteps: int = 200,
) -> str:
    """
    Convenience function to run Chai-1 validation.
    
    Args:
        input_csv: Path to CSV with binder sequences
        design_output_dir: Path to design output directory
        target_sequence: Target protein sequence
        output_dir: Where to save validation results
        ligand_smiles: Optional SMILES for ligand
        ligand_ccd: Optional CCD code for ligand
        target_msa_path: Optional path to target MSA
        device: Device to use
        num_trunk_recycles: Number of trunk recycles
        num_diffn_timesteps: Number of diffusion timesteps
        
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
            target_msa_path=target_msa_path
        )
    elif design_output_dir:
        validation_input = ValidationInput.from_design_output(
            design_output_dir,
            target_seq=target_sequence,
            ligand_smiles=ligand_smiles,
            ligand_ccd=ligand_ccd,
            target_msa_path=target_msa_path
        )
    else:
        raise ValueError("Either input_csv or design_output_dir must be provided")
    
    # Run validation
    validator = ChaiValidator(
        output_dir=output_dir,
        device=device,
        num_trunk_recycles=num_trunk_recycles,
        num_diffn_timesteps=num_diffn_timesteps
    )
    
    try:
        results = validator.validate_batch(validation_input)
        return str(Path(output_dir) / "chai_validation_results.csv")
    finally:
        validator.cleanup()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate designs with Chai-1")
    parser.add_argument("--input-csv", type=str, help="Input CSV with sequences")
    parser.add_argument("--design-output-dir", type=str, help="Design output directory")
    parser.add_argument("--target-sequence", type=str, required=True, help="Target sequence")
    parser.add_argument("--output-dir", type=str, default="./chai_validation", help="Output directory")
    parser.add_argument("--ligand-smiles", type=str, help="Ligand SMILES")
    parser.add_argument("--ligand-ccd", type=str, help="Ligand CCD code")
    parser.add_argument("--target-msa-path", type=str, help="Path to target MSA")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    parser.add_argument("--num-trunk-recycles", type=int, default=3)
    parser.add_argument("--num-diffn-timesteps", type=int, default=200)
    
    args = parser.parse_args()
    
    results_path = validate_with_chai(
        input_csv=args.input_csv,
        design_output_dir=args.design_output_dir,
        target_sequence=args.target_sequence,
        output_dir=args.output_dir,
        ligand_smiles=args.ligand_smiles,
        ligand_ccd=args.ligand_ccd,
        target_msa_path=args.target_msa_path,
        device=args.device,
        num_trunk_recycles=args.num_trunk_recycles,
        num_diffn_timesteps=args.num_diffn_timesteps
    )
    
    print(f"\n✓ Validation complete! Results: {results_path}")
