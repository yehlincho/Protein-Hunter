#!/usr/bin/env python
"""
DFHBI Planarity + Alanine Content Filter

Filters PDB structures based on DFHBI ligand ring coplanarity AND
balks if the binder (chain A) sequence has >= 20% alanine.
Only structures with planar ligand AND <20% alanine in chain A are kept.

Usage:
    python dfhbi_planarity_filter.py --input_dir /path/to/pdbs --ligand_resname 38E
    python dfhbi_planarity_filter.py --input_dir /path/to/pdbs --output_dir /path/to/output --threshold 8.0
"""

import os
import sys
import glob
import argparse
import shutil
import zipfile
import numpy as np
from collections import Counter

from Bio.PDB import PDBParser, Polypeptide


def fit_plane(points: np.ndarray) -> np.ndarray:
    """Fit a plane to 3D points using SVD, return the normal vector."""
    centroid = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - centroid)
    normal = vh[-1]
    return normal / np.linalg.norm(normal)


def angle_between_normals(n1: np.ndarray, n2: np.ndarray) -> float:
    """Calculate angle (in degrees) between two normal vectors."""
    cosang = np.dot(n1, n2)
    cosang = np.clip(cosang, -1.0, 1.0)
    # Use abs() since parallel or antiparallel planes are both "coplanar"
    return np.degrees(np.arccos(abs(cosang)))


def check_ligand_planarity(
    pdb_path: str,
    ligand_resname: str = "38E",
    ring1_atoms: list = None,
    ring2_atoms: list = None,
) -> tuple[bool, float]:
    """
    Check if the two rings of a DFHBI-like ligand are coplanar.
    
    Args:
        pdb_path: Path to PDB file
        ligand_resname: Residue name of the ligand (e.g., "38E", "LIG", "DFHBI")
        ring1_atoms: List of atom names for the first ring
        ring2_atoms: List of atom names for the second ring
    
    Returns:
        Tuple of (is_found, angle_degrees)
        - is_found: False if ligand not found or not enough atoms
        - angle_degrees: Angle between ring planes (0 = perfectly coplanar)
    """
    # Default DFHBI ring atoms
    if ring1_atoms is None:
        ring1_atoms = ["C2", "C3", "C4", "C5", "C", "C1"]
    if ring2_atoms is None:
        ring2_atoms = ["C7", "C9", "N1", "C8", "N", "C11"]
    
    parser = PDBParser(QUIET=True)
    
    try:
        structure = parser.get_structure("ligand", pdb_path)
    except Exception as e:
        print(f"Error parsing {pdb_path}: {e}")
        return False, float('nan')
    
    coords1 = []
    coords2 = []
    
    # Iterate over all heteroatom residues (ligands)
    for model in structure:
        for chain in model:
            for residue in chain:
                # Check if it's a heteroatom residue matching our ligand
                if residue.id[0] != " " and residue.get_resname().strip().upper() == ligand_resname.strip().upper():
                    for atom in residue:
                        atom_name = atom.get_name().strip()
                        if atom_name in ring1_atoms:
                            coords1.append(atom.get_coord())
                        if atom_name in ring2_atoms:
                            coords2.append(atom.get_coord())
    
    # Need at least 3 points to fit a plane
    if len(coords1) < 3 or len(coords2) < 3:
        return False, float('nan')
    
    coords1 = np.array(coords1)
    coords2 = np.array(coords2)
    
    n1 = fit_plane(coords1)
    n2 = fit_plane(coords2)
    
    angle = angle_between_normals(n1, n2)
    
    return True, angle


def _three_to_one_wrapper(resname: str) -> str:
    """
    Convert a three-letter amino acid code to one letter.
    For standard amino acids, use a lookup; for unknowns, return 'X'.
    This is required due to Bio.PDB.Polypeptide.three_to_one being unavailable in some Biopython versions.
    """
    _aa_table = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
        'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }
    return _aa_table.get(resname.upper(), 'X')


def calculate_alanine_content(pdb_path: str, chain_id: str = 'A') -> float:
    """
    Calculate the alanine percentage (by residue count) for the specified chain in the PDB.
    Returns nan if chain is not found or not a protein chain.
    """
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("binder", pdb_path)
    except Exception as e:
        return float('nan')

    # Find chain with the given chain_id
    chain = None
    for model in structure:
        if chain is not None:
            break
        for chn in model:
            if chn.id == chain_id:
                chain = chn
                break
    
    if chain is None:
        return float('nan')
    
    # Build a polypeptide sequence for the chain
    # Use only residues classified as standard amino acids
    residues = [res for res in chain if res.get_id()[0] == ' ' and Polypeptide.is_aa(res, standard=True)]
    # Use patched 3-to-1 conversion for each residue
    sequence = [_three_to_one_wrapper(res.get_resname()) for res in residues if Polypeptide.is_aa(res, standard=True)]
    # Remove unknown residues from counting
    sequence_filtered = [aa for aa in sequence if aa != 'X']
    if not sequence_filtered:
        return float('nan')
    total = len(sequence_filtered)
    alanines = sequence_filtered.count("A")
    return 100. * alanines / total  # Percentage


def filter_planar_structures(
    input_dir: str,
    output_dir: str = None,
    ligand_resname: str = "38E",
    threshold_angle: float = 8.0,
    create_zip: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Filter PDB structures based on DFHBI ligand planarity AND alanine content.
    
    Args:
        input_dir: Directory containing PDB files
        output_dir: Output directory for planar structures (default: input_dir + "_planar")
        ligand_resname: Residue name of the ligand
        threshold_angle: Maximum angle (degrees) between ring planes to be considered planar
        create_zip: Whether to create a zip file of the output
        verbose: Print progress information
    
    Returns:
        Dictionary with statistics and list of planar files
    """
    # Set default output directory
    if output_dir is None:
        output_dir = input_dir.rstrip("/").rstrip("\\") + "_planar"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all PDB files
    pdb_files = sorted(glob.glob(os.path.join(input_dir, "*.pdb")))
    
    if not pdb_files:
        print(f"No PDB files found in {input_dir}")
        return {"total": 0, "planar": 0, "not_found": 0, "non_planar": 0, "high_ala": 0, "planar_files": []}
    
    stats = {
        "total": len(pdb_files),
        "planar": 0,
        "not_found": 0,
        "non_planar": 0,
        "high_ala": 0,
        "planar_files": [],
        "angles": [],
        "alanine_percents": [],
    }
    
    if verbose:
        print(f"Checking {len(pdb_files)} PDB files for DFHBI planarity and alanine content...")
        print(f"Ligand residue name: {ligand_resname}")
        print(f"Threshold angle: {threshold_angle}°")
        print(f"Alanine content threshold: 20%")
        print("-" * 60)
    
    for pdb in pdb_files:
        basename = os.path.basename(pdb)
        found, angle = check_ligand_planarity(pdb, ligand_resname)
        
        if not found:
            stats["not_found"] += 1
            if verbose:
                print(f"{basename}: ligand not found or insufficient atoms")
            continue
        
        stats["angles"].append((basename, angle))
        
        if angle < threshold_angle:
            aln_content = calculate_alanine_content(pdb, chain_id='A')
            stats["alanine_percents"].append((basename, aln_content))
            if np.isnan(aln_content):
                stats["high_ala"] += 1
                if verbose:
                    print(f"{basename}: Unable to determine alanine content (possible missing chain A) - Skipped")
                continue
            if aln_content >= 20.0:
                stats["high_ala"] += 1
                if verbose:
                    print(f"{basename}: angle = {angle:.2f}° (PLANAR) but Alanine {aln_content:.2f}% (FAIL: >=20%)")
                continue
            # Passes both planarity and alanine content
            stats["planar"] += 1
            stats["planar_files"].append(basename)
            dest_path = os.path.join(output_dir, basename)
            shutil.copy2(pdb, dest_path)
            if verbose:
                print(f"✓ {basename}: angle = {angle:.2f}° (PLANAR), Alanine {aln_content:.2f}% (PASS)")
        else:
            stats["non_planar"] += 1
            if verbose:
                print(f"✗ {basename}: angle = {angle:.2f}° (non-planar)")
    
    # Print summary
    if verbose:
        print("-" * 60)
        print(f"Summary:")
        print(f"  Total files: {stats['total']}")
        print(f"  Planar (angle < {threshold_angle}° & Alanine < 20%): {stats['planar']}")
        print(f"  Non-planar: {stats['non_planar']}")
        print(f"  High alanine content (>=20% or undetected): {stats['high_ala']}")
        print(f"  Ligand not found: {stats['not_found']}")
        print(f"  Output directory: {output_dir}")
    
    # Always create zip file for output_dir regardless of planar files,
    # as per instructions
    zip_path = output_dir.rstrip("/").rstrip("\\") + ".zip"
    if verbose:
        print(f"Creating zip: {zip_path}")
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                abs_file = os.path.join(root, file)
                rel_file = os.path.relpath(abs_file, output_dir)
                zipf.write(abs_file, rel_file)
    
    stats["zip_path"] = zip_path
    if verbose:
        print(f"Zip created: {zip_path}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Filter PDB structures based on DFHBI ligand ring coplanarity and alanine content (<20% in chain A)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--input_dir", "--input-dir", "-i",
        type=str,
        required=True,
        help="Input directory containing PDB files"
    )
    parser.add_argument(
        "--output_dir", "--output-dir", "-o",
        type=str,
        default=None,
        help="Output directory for planar structures (default: input_dir + '_planar')"
    )
    parser.add_argument(
        "--ligand_resname", "--ligand-resname", "-l",
        type=str,
        default="38E",
        help="Residue name of the DFHBI ligand (e.g., '38E', 'LIG', 'DFHBI')"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=8.0,
        help="Maximum angle (degrees) between ring planes to be considered planar"
    )
    # Remove --no-zip option, always zip
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory does not exist: {args.input_dir}")
        sys.exit(1)
    
    # Run filter
    stats = filter_planar_structures(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        ligand_resname=args.ligand_resname,
        threshold_angle=args.threshold,
        create_zip=True,      # Always zip the output directory
        verbose=not args.quiet,
    )
    
    # Exit with error code if no planar (and low-Ala) structures found
    if stats["planar"] == 0:
        sys.exit(1)
    
    sys.exit(0)


if __name__ == "__main__":
    main()



# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_alanine_bias_template/high_quality_structures \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_alanine_bias_template/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 20.0



# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_80_alanine_bias_template/high_quality_structures \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_80_alanine_bias_template/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 20.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_v2/high_iptm_plddt_ipsae_pdb \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_v2/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 20.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_v2/high_iptm_plddt_ipsae_pdb \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_v2/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 20.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_85_v2/high_iptm_plddt_ipsae_pdb \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_85_v2/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 20.0




# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_80_v3/high_iptm_plddt_ipsae_pdb \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_80_v3/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 20.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_v3/high_iptm_plddt_ipsae_pdb \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_100_136_percent_X_90_v3/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 20.0

# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/results_boltz/6CZI_DFHBI_binder_mpnn_3_length_120_to_136_80_percent_X_v2_kill_helix/high_quality_structures \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/results_boltz/6CZI_DFHBI_binder_mpnn_3_length_120_to_136_80_percent_X_v2_kill_helix/high_quality_structures_planar \
#     --ligand_resname LIG \
#     --threshold 20.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/results_boltz/6CZI_DFHBI_binder_mpnn_3_length_110_to_136_70_percent_X/high_quality_structures \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/results_boltz/6CZI_DFHBI_binder_mpnn_3_length_110_to_136_70_percent_X/high_quality_structures_planar \
#     --ligand_resname LIG \
#     --threshold 25.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_110_136_percent_X_80_alanine_bias_template_v3/high_quality_structures \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_110_136_percent_X_80_alanine_bias_template_v3/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 25.0

# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_110_136_percent_X_80_alanine_bias_template_v2/high_quality_structures \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/af3_ph_results/6CZI_DFHBI_binder_mpnn_2_length_110_136_percent_X_80_alanine_bias_template_v2/high_quality_structures_planar \
#     --ligand_resname 38E \
#     --threshold 20.0




# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_af3/boltz_validation/validated_designs \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_af3/boltz_validation/validated_designs_planar \
#     --ligand_resname LIG \
#     --threshold 27.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz_3/af3_validation/validated_designs \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz_3/af3_validation/validated_designs_planar \
#     --ligand_resname 38E \
#     --threshold 27.0



# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/results_boltz/6CZI_DFHBI_binder_mpnn_3_length_120_to_136_85_percent_X_v4/high_quality_structures \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/results_boltz/6CZI_DFHBI_binder_mpnn_3_length_120_to_136_85_percent_X_v4/high_quality_structures_planar \
#     --ligand_resname LIG \
#     --threshold 25.0





# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_af3/boltz_validation/validated_designs \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_af3/boltz_validation/validated_designs_planar \
#     --ligand_resname LIG \
#     --threshold 29.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_af3_2/boltz_validation/validated_designs \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_af3_2/boltz_validation/validated_designs_planar \
#     --ligand_resname LIG \
#     --threshold 29.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz/af3_validation/validated_designs \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz/af3_validation/validated_designs_planar \
#     --ligand_resname 38E \
#     --threshold 29.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz_2/af3_validation/validated_designs \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz_2/af3_validation/validated_designs_planar \
#     --ligand_resname 38E \
#     --threshold 29.0


# python utils/dfhbi_planarity_filter.py \
#     --input_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz_3/af3_validation/validated_designs \
#     --output_dir /home/jupyter-yehlin/ProteinHunter/experiments/DFHBI/DFHBI_planar_outputs_collected_boltz_3/af3_validation/validated_designs_planar \
#     --ligand_resname 38E \
#     --threshold 29.0
