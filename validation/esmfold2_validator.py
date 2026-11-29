"""
ESMFold2 Validator for cross-validation.

Provides ESMFold2-based validation for protein designs coming from any source
(Boltz, Chai, AF3, ...). Plugs into the shared BaseValidator machinery exactly
like ChaiValidator / AF3Validator: build a binder+target(+ligand/nucleic)
complex, fold it, and report iPTM / pLDDT / structure path (+ apo-RMSD).

ESMFold2 exposes global pTM / ipTM / pLDDT. Per-chain pLDDT is read back from
the predicted mmCIF B-factors. ipSAE (which needs the full PAE matrix) is only
reported when the result object surfaces a PAE array.
"""

import gc
from pathlib import Path
from typing import List, Optional

import numpy as np

from validation.base import BaseValidator, ValidationInput, ValidationResult


def _bfactor_mean_for_chain(cif_path: str, chain_id: str = "A") -> Optional[float]:
    """Mean CA B-factor (pLDDT proxy) for one chain of a CIF, via gemmi."""
    try:
        import gemmi

        structure = gemmi.read_structure(str(cif_path))
        vals = [
            atom.b_iso
            for model in structure
            for chain in model
            if chain.name == chain_id
            for residue in chain
            for atom in residue
            if atom.name == "CA"
        ]
        return float(np.mean(vals)) if vals else None
    except Exception:
        return None


class ESMFold2Validator(BaseValidator):
    """ESMFold2-based validator for cross-validation.

    Usage:
        validator = ESMFold2Validator(output_dir="./esmfold2_validation")
        input_data = ValidationInput.from_csv("designs.csv", target_seq="MVKL...")
        results = validator.validate_batch(input_data)
    """

    def __init__(
        self,
        output_dir: str,
        device: str = "cuda:0",
        model_id: str = "biohub/ESMFold2",
        num_loops: int = 20,
        num_sampling_steps: int = 100,
        num_diffusion_samples: int = 1,
        seed: int = 0,
        use_fast_api: bool = False,
        api_url: str = "https://biohub.ai",
        api_token: Optional[str] = None,
        fast_model: str = "esmfold2-fast-2026-05",
        compute_apo_rmsd: bool = True,
        include_rosetta_metrics: bool = False,
        msa_binder: bool = False,
        binder_type: str = "protein",
        **kwargs,
    ):
        super().__init__(output_dir=output_dir, device=device, **kwargs)
        # ESMFold2 is a single-sequence (language-model) folder — it takes no MSA for
        # any chain, so --msa-binder cannot be honoured. Say so loudly rather than
        # letting an antibody run quietly report a single-sequence iPTM as if the flag
        # had been applied.
        self.msa_binder = False
        if msa_binder:
            print(
                "  ⚠️  ESMFold2Validator: --msa-binder IGNORED — ESMFold2 is a "
                "single-sequence folder and consumes no MSA for any chain. An antibody "
                "scored here gets no framework evolutionary signal; cross-validate with "
                "--mode af3 (or boltz) before trusting the number."
            )
        if binder_type not in ("protein", "antibody", "dna", "rna"):
            raise ValueError(f"Unsupported binder_type: {binder_type}")
        self.binder_type = "protein" if binder_type == "antibody" else binder_type
        self.model_id = model_id
        self.num_loops = num_loops
        self.num_sampling_steps = num_sampling_steps
        self.num_diffusion_samples = num_diffusion_samples
        self.seed = seed
        self.use_fast_api = use_fast_api
        self.api_url = api_url
        self.api_token = api_token
        self.fast_model = fast_model
        self.compute_apo_rmsd = compute_apo_rmsd and self.binder_type == "protein"
        self.include_rosetta_metrics = include_rosetta_metrics
        self.folder = None

    @property
    def model_name(self) -> str:
        return "esmfold2"

    def initialize(self) -> None:
        """Initialize the ESMFold2 model / client."""
        from esmfold2_ph.predict import ESMFold2Folder

        self.folder = ESMFold2Folder(
            device=self.device,
            model_id=self.model_id,
            num_loops=self.num_loops,
            num_sampling_steps=self.num_sampling_steps,
            num_diffusion_samples=self.num_diffusion_samples,
            seed=self.seed,
            use_fast_api=self.use_fast_api,
            api_url=self.api_url,
            api_token=self.api_token,
            fast_model=self.fast_model,
        )
        self.folder.initialize()
        self._initialized = True
        print(f"✓ ESMFold2 initialized on {self.device}")

    # ------------------------------------------------------------------
    def _build_chains(
        self,
        binder_seq: str,
        target_seq: Optional[str],
        ligand_smiles: Optional[str],
        ligand_ccd: Optional[str],
        nucleic_seq: Optional[str],
        nucleic_type: str,
    ):
        """Chain A = binder, B.. = target(s), then ligand(s), then nucleic strand(s)."""
        chains = [[binder_seq, "A", self.binder_type, {}]]
        chain_ids = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
        next_idx = 0

        target_chains = (
            [s.strip() for s in target_seq.split(":") if s.strip()] if target_seq else []
        )
        for seq in target_chains:
            chains.append([seq, chain_ids[next_idx], "protein", {}])
            next_idx += 1

        # Ligands: SMILES (comma-separated) or CCD codes (comma/colon-separated).
        if ligand_smiles:
            for smi in [s.strip() for s in ligand_smiles.split(",") if s.strip()]:
                chains.append([smi, chain_ids[next_idx], "ligand", {"smiles": smi}])
                next_idx += 1
        elif ligand_ccd:
            ccds = [c.strip() for c in ligand_ccd.replace(":", ",").split(",") if c.strip()]
            for ccd in ccds:
                chains.append([ccd, chain_ids[next_idx], "ligand", {}])
                next_idx += 1

        # Nucleic-acid strands (":"-separated for e.g. dsDNA).
        if nucleic_seq:
            etype = (nucleic_type or "dna").lower()
            for strand in [s.strip() for s in nucleic_seq.split(":") if s.strip()]:
                chains.append([strand, chain_ids[next_idx], etype, {}])
                next_idx += 1

        return chains, target_chains

    def validate_single(
        self,
        target_seq: Optional[str],
        binder_seq: str,
        binder_id: str,
        ligand_smiles: Optional[str] = None,
        ligand_ccd: Optional[str] = None,
        target_msa_path: Optional[str] = None,
        nucleic_seq: Optional[str] = None,
        nucleic_type: str = "dna",
        **kwargs,
    ) -> ValidationResult:
        """Validate a single binder sequence with ESMFold2."""
        if not self._initialized:
            self.initialize()

        if target_seq is None and not ligand_smiles and not ligand_ccd and not nucleic_seq:
            raise ValueError(
                f"target_seq is None for {binder_id} and no ligand/nucleic acid provided."
            )

        chains, target_chains = self._build_chains(
            binder_seq, target_seq, ligand_smiles, ligand_ccd, nucleic_seq, nucleic_type
        )

        try:
            result = self.folder.fold(chains, seed=self.seed)

            # Save structure
            struct_dir = self.output_dir / "esmfold2_structures"
            struct_dir.mkdir(parents=True, exist_ok=True)
            structure_path = struct_dir / f"{binder_id}_esmfold2.cif"
            self.folder.save(result, structure_path)

            # Global + interface metrics (binder iPTM from pair_chains_iptm, ipSAE from PAE)
            from esmfold2_ph.model_utils import extract_result_metrics
            num_partner_chains = len(target_chains) + (
                len([s for s in (ligand_smiles or "").split(",") if s.strip()]) if ligand_smiles else
                len([c for c in (ligand_ccd or "").replace(":", ",").split(",") if c.strip()]) if ligand_ccd else 0
            ) + (len([s for s in (nucleic_seq or "").split(":") if s.strip()]) if nucleic_seq else 0)
            metrics = extract_result_metrics(result, num_partner_chains)
            plddt = metrics.get("plddt")
            ptm = metrics.get("ptm")
            iptm_global = metrics.get("iptm_global") or 0.0
            iptm = metrics.get("iptm") if metrics.get("iptm") is not None else iptm_global
            ipsae = metrics.get("ipsae")

            # Per-chain pLDDT from the saved CIF B-factors
            binder_plddt = _bfactor_mean_for_chain(structure_path, "A")
            target_plddts = [
                p for cid in "BCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(target_chains)]
                if (p := _bfactor_mean_for_chain(structure_path, cid)) is not None
            ]
            target_plddt = float(np.mean(target_plddts)) if target_plddts else None

            # Normalize plddt/binder/target to 0-1 to match the rest of the suite
            def _norm(v):
                return v / 100.0 if (v is not None and v > 1.0) else v

            plddt = _norm(plddt)
            binder_plddt = _norm(binder_plddt)
            target_plddt = _norm(target_plddt)

            additional_metrics = {"iptm_global": float(iptm_global)}
            for k in ("ipsae_min", "ipsae_max", "ipsae_mean"):
                if metrics.get(k) is not None:
                    additional_metrics[k] = metrics[k]

            # Apo (binder-only) prediction + Cα RMSD vs holo binder
            binder_apo_rmsd_value = None
            if self.compute_apo_rmsd:
                try:
                    print(f"\n  🔬 Predicting apo structure for {binder_id} (binder only)...")
                    apo_result = self.folder.fold([[binder_seq, "A", "protein", {}]], seed=self.seed)
                    apo_dir = self.output_dir / "esmfold2_structures_apo"
                    apo_dir.mkdir(parents=True, exist_ok=True)
                    apo_path = apo_dir / f"{binder_id}_apo_esmfold2.cif"
                    self.folder.save(apo_result, apo_path)

                    holo_coords = self._extract_ca_coords(str(structure_path), chain_id="A")
                    apo_coords = self._extract_ca_coords(str(apo_path), chain_id="A")
                    binder_apo_rmsd_value = self._kabsch_rmsd(holo_coords, apo_coords)
                    if binder_apo_rmsd_value is not None:
                        print(f"  ✓ Apo Cα RMSD (holo vs apo binder): {binder_apo_rmsd_value:.3f} Å")
                        additional_metrics["apo_structure_path"] = str(apo_path)
                except Exception as apo_err:
                    print(f"  ⚠️  Apo prediction failed for {binder_id}: {apo_err}")

            iptm_str = f"{iptm:.3f}" if iptm is not None else "N/A"
            plddt_str = f"{plddt:.3f}" if plddt is not None else "N/A"
            print(f"  ✓ iPTM: {iptm_str}, pLDDT: {plddt_str}")

            return ValidationResult(
                binder_id=binder_id,
                binder_sequence=binder_seq,
                iptm=iptm,
                plddt=plddt,
                ipsae=ipsae,
                ptm=ptm,
                binder_plddt=binder_plddt,
                target_plddt=target_plddt,
                structure_path=str(structure_path),
                binder_apo_rmsd=binder_apo_rmsd_value,
                additional_metrics=additional_metrics,
            )

        finally:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def cleanup(self) -> None:
        """Clean up ESMFold2 resources."""
        if self.folder is not None:
            self.folder.cleanup()
            self.folder = None
        super().cleanup()


def validate_with_esmfold2(
    input_csv: str = None,
    design_output_dir: str = None,
    target_sequence: str = None,
    output_dir: str = "./esmfold2_validation",
    ligand_smiles: str = None,
    ligand_ccd: str = None,
    device: str = "cuda:0",
    num_loops: int = 20,
    num_sampling_steps: int = 100,
) -> str:
    """Convenience function to run ESMFold2 validation."""
    if input_csv:
        validation_input = ValidationInput.from_csv(
            input_csv, target_seq=target_sequence,
            ligand_smiles=ligand_smiles, ligand_ccd=ligand_ccd,
        )
    elif design_output_dir:
        validation_input = ValidationInput.from_design_output(
            design_output_dir, target_seq=target_sequence,
            ligand_smiles=ligand_smiles, ligand_ccd=ligand_ccd,
        )
    else:
        raise ValueError("Either input_csv or design_output_dir must be provided")

    validator = ESMFold2Validator(
        output_dir=output_dir, device=device,
        num_loops=num_loops, num_sampling_steps=num_sampling_steps,
    )
    try:
        validator.validate_batch(validation_input)
        return str(Path(output_dir) / "esmfold2_validation_results.csv")
    finally:
        validator.cleanup()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate designs with ESMFold2")
    parser.add_argument("--input-csv", type=str, help="Input CSV with sequences")
    parser.add_argument("--design-output-dir", type=str, help="Design output directory")
    parser.add_argument("--target-sequence", type=str, default=None, help="Target sequence")
    parser.add_argument("--output-dir", type=str, default="./esmfold2_validation")
    parser.add_argument("--ligand-smiles", type=str, default=None)
    parser.add_argument("--ligand-ccd", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-loops", type=int, default=20)
    parser.add_argument("--num-sampling-steps", type=int, default=100)
    args = parser.parse_args()

    results_path = validate_with_esmfold2(
        input_csv=args.input_csv,
        design_output_dir=args.design_output_dir,
        target_sequence=args.target_sequence,
        output_dir=args.output_dir,
        ligand_smiles=args.ligand_smiles,
        ligand_ccd=args.ligand_ccd,
        device=args.device,
        num_loops=args.num_loops,
        num_sampling_steps=args.num_sampling_steps,
    )
    print(f"\n✓ Validation complete! Results: {results_path}")
