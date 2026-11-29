import os
import numpy as np
import torch
from scipy import stats
import time


import pyrosetta as pr
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.select.residue_selector import ChainSelector
from pyrosetta.rosetta.protocols.simple_moves import AlignChainMover
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.core.simple_metrics.metrics import RMSDMetric
from pyrosetta.rosetta.core.select import get_residues_from_subset
from pyrosetta.rosetta.core.io import pose_from_pose

import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.scoring import CA_rmsd, all_atom_rmsd
from pyrosetta.rosetta.numeric import xyzVector_double_t

pr.init(f'-ignore_unrecognized_res -ignore_zero_occupancy -mute all  -corrections::beta_nov16 true')

chain_to_number = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
    "F": 5,
    "G": 6,
    "H": 7,
    "I": 8,
    "J": 9,
}

def align_and_calculate_rmsd(
    pdb1_path,
    pdb2_path,
    align_chain='B',
    rmsd_chain='A',
    backbone_only=True,
    atom_types=['CA', 'C', 'N', 'O']
):
    """
    Align two PDB structures based on a shared chain and calculate RMSD on another chain.
    
    Parameters
    ----------
    pdb1_path : str
        Path to first PDB file (reference structure)
    pdb2_path : str
        Path to second PDB file (mobile structure)
    align_chain : str
        Chain ID to use for alignment (e.g., 'B')
    rmsd_chain : str
        Chain ID to calculate RMSD on (e.g., 'A')
    backbone_only : bool
        If True, only use backbone atoms for RMSD calculation
    atom_types : list
        List of atom names to include if backbone_only=True
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'aligned_rmsd': RMSD of rmsd_chain after alignment
        - 'ca_rmsd': C-alpha only RMSD of rmsd_chain
        - 'align_chain_rmsd': RMSD of the chain used for alignment (sanity check)
    """

    # Load structures
    pose1 = pose_from_pdb(pdb1_path)
    pose2 = pose_from_pdb(pdb2_path)
    
    # Get chain information
    info1 = pose1.pdb_info()
    info2 = pose2.pdb_info()
    
    # Get residue ranges for each chain
    def get_chain_residues(pose, chain_id):
        """Get residue numbers for a specific chain."""
        residues = []
        for i in range(1, pose.total_residue() + 1):
            if pose.pdb_info().chain(i) == chain_id:
                residues.append(i)
        return residues
    
    align_residues_1 = get_chain_residues(pose1, align_chain)
    align_residues_2 = get_chain_residues(pose2, align_chain)
    rmsd_residues_1 = get_chain_residues(pose1, rmsd_chain)
    rmsd_residues_2 = get_chain_residues(pose2, rmsd_chain)
    
    if not align_residues_1 or not align_residues_2:
        raise ValueError(f"Chain {align_chain} not found in one or both structures")
    if not rmsd_residues_1 or not rmsd_residues_2:
        raise ValueError(f"Chain {rmsd_chain} not found in one or both structures")
    
    # Check that chains have same length
    if len(align_residues_1) != len(align_residues_2):
        raise ValueError(f"Alignment chain {align_chain} has different lengths: "
                        f"{len(align_residues_1)} vs {len(align_residues_2)}")
    if len(rmsd_residues_1) != len(rmsd_residues_2):
        raise ValueError(f"RMSD chain {rmsd_chain} has different lengths: "
                        f"{len(rmsd_residues_1)} vs {len(rmsd_residues_2)}")
    
    # Extract coordinates for alignment chain
    def get_backbone_coords(pose, residues, atom_names=['CA', 'C', 'N', 'O']):
        """Extract backbone atom coordinates."""
        coords = []
        for res_num in residues:
            residue = pose.residue(res_num)
            for atom_name in atom_names:
                if residue.has(atom_name):
                    atom_xyz = residue.xyz(atom_name)
                    coords.append([atom_xyz.x, atom_xyz.y, atom_xyz.z])
        return np.array(coords)
    
    # Get coordinates for alignment
    align_coords_1 = get_backbone_coords(pose1, align_residues_1, atom_types)
    align_coords_2 = get_backbone_coords(pose2, align_residues_2, atom_types)
    
    # Calculate rotation and translation using Kabsch algorithm
    def kabsch_alignment(P, Q):
        """
        Calculate optimal rotation matrix using Kabsch algorithm.
        P: reference coordinates (Nx3)
        Q: coordinates to align (Nx3)
        Returns: rotation matrix, translation vector
        """
        # Center the coordinates
        centroid_P = np.mean(P, axis=0)
        centroid_Q = np.mean(Q, axis=0)
        
        P_centered = P - centroid_P
        Q_centered = Q - centroid_Q
        
        # Calculate covariance matrix
        H = Q_centered.T @ P_centered
        
        # SVD
        U, S, Vt = np.linalg.svd(H)
        
        # Calculate rotation matrix
        R = Vt.T @ U.T
        
        # Ensure right-handed coordinate system
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        
        # Calculate translation
        t = centroid_P - R @ centroid_Q
        
        return R, t
    
    # Calculate alignment transformation
    R, t = kabsch_alignment(align_coords_1, align_coords_2)
    
    # Apply transformation to pose2
    for i in range(1, pose2.total_residue() + 1):
        residue = pose2.residue(i)
        for j in range(1, residue.natoms() + 1):
            atom_xyz = residue.xyz(j)
            coords = np.array([atom_xyz.x, atom_xyz.y, atom_xyz.z])
            
            # Apply rotation and translation
            new_coords = R @ coords + t
            
            # Update atom position
            pose2.set_xyz(
                pyrosetta.rosetta.core.id.AtomID(j, i),
                xyzVector_double_t(new_coords[0], new_coords[1], new_coords[2])
            )
    
    # Calculate RMSD on the target chain after alignment
    def calculate_backbone_rmsd(pose1, pose2, residues1, residues2, atom_names):
        """Calculate backbone RMSD between corresponding residues."""
        coords1 = get_backbone_coords(pose1, residues1, atom_names)
        coords2 = get_backbone_coords(pose2, residues2, atom_names)
        
        diff = coords1 - coords2
        rmsd = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        return rmsd
    
    # Calculate C-alpha only RMSD
    def calculate_ca_rmsd(pose1, pose2, residues1, residues2):
        """Calculate C-alpha RMSD."""
        coords1 = get_backbone_coords(pose1, residues1, ['CA'])
        coords2 = get_backbone_coords(pose2, residues2, ['CA'])
        
        diff = coords1 - coords2
        rmsd = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        return rmsd
    
    # Calculate RMSDs
    if backbone_only:
        rmsd_chain_rmsd = calculate_backbone_rmsd(
            pose1, pose2, rmsd_residues_1, rmsd_residues_2, atom_types
        )
        align_chain_rmsd = calculate_backbone_rmsd(
            pose1, pose2, align_residues_1, align_residues_2, atom_types
        )
    else:
        # All-atom RMSD (more complex, requires atom mapping)
        rmsd_chain_rmsd = calculate_backbone_rmsd(
            pose1, pose2, rmsd_residues_1, rmsd_residues_2, atom_types
        )
        align_chain_rmsd = calculate_backbone_rmsd(
            pose1, pose2, align_residues_1, align_residues_2, atom_types
        )
    
    ca_rmsd = calculate_ca_rmsd(pose1, pose2, rmsd_residues_1, rmsd_residues_2)
    
    return {
        'aligned_rmsd': rmsd_chain_rmsd,
        'ca_rmsd': ca_rmsd,
        'align_chain_rmsd': align_chain_rmsd,
        'aligned_pose': pose2  # Return aligned pose if needed for visualization
    }

def ipSAE(
  *,
  num_tokens: int,
  asym_ids: np.ndarray,
  full_pae: np.ndarray,
  mask: np.ndarray | None = None,
  pae_cutoff: float = 10,
):
  if mask is None:
    mask = np.ones(shape=full_pae.shape[1:], dtype=bool)
  assert mask.shape == full_pae.shape[1:]

  # print(f"full pae: {full_pae.shape}")
  full_pae = full_pae[:, :num_tokens, :num_tokens]
  mask = mask[:num_tokens, :num_tokens]
  asym_ids = asym_ids[:num_tokens]
  
  unique_asym_ids = np.unique(asym_ids)
  num_chains = len(unique_asym_ids)
  num_samples = full_pae.shape[0]
  ipsae = np.zeros((num_samples, num_chains, num_chains))
  ipsae_mean = np.zeros((num_samples, num_chains, num_chains))
  ipsae_min = np.zeros((num_samples, num_chains, num_chains))
  ipsae_max = np.zeros((num_samples, num_chains, num_chains))
  
  def d0_from_L(L: np.ndarray, scheme: str="dom3", alpha: float=0.5) -> float:
    if scheme == "sqrt":
        return alpha * np.sqrt(L.clip(min=0)).clip(min=1)
    # default: "dom3": cubic-root formula you provided
    else:
        d0 = 1.24 * (np.cbrt(L - 15)) - 1.8
        return d0.clip(min=1)

  for idx1, asym_id_1 in enumerate(unique_asym_ids):
    subset = full_pae[:, asym_ids == asym_id_1, :]       # [S, n1, T]
    subset_mask = mask[asym_ids == asym_id_1, :]         # [n1, T]
    
    for idx2, asym_id_2 in enumerate(unique_asym_ids):
      subsubset = subset[:, :, asym_ids == asym_id_2]            # [S, n1, n2]
      
      # print(f"subsubset:{subsubset.shape}")
      
      subsubset_mask = subset_mask[:, asym_ids == asym_id_2]     # [n1, n2]
      
      (flat_mask_idxs,) = np.where(subsubset_mask.flatten() > 0)
      # A ligand chain will have no valid frames if it contains fewer than
      # three non-colinear atoms (e.g. a sodium ion).
      
      subsubset_pae_mask = subsubset < pae_cutoff # [S, n1, n2]
      # print(subsubset_pae_mask)
      A = np.sum(subsubset_pae_mask, axis=-1) > 0 # [S, n1]
      B = np.sum(subsubset_pae_mask, axis=-2) > 0 # [S, n2]
      L = A.sum(axis=1) + B.sum(axis=1)
      d0 = d0_from_L(L)
      
      # print(f"A:{A.sum(axis=1)} B:{B.sum(axis=1)} d0: {d0}")
      
      tmp = 1.0 / (1.0 + ( subsubset / d0[:, None, None]) ** 2)  # [S, n1, n2]
      numer = (tmp * subsubset_pae_mask).sum(axis=-1) # [S, n1]
      counts = subsubset_pae_mask.sum(axis=-1)          # [S, n1]
      
      ipsae_idx1_idx2_res = np.divide(numer, counts,
                                out=np.zeros_like(numer, dtype=float),
                                where=counts > 0) # [S, n1]
      ipsea_idx1_idx2 = np.max(ipsae_idx1_idx2_res, axis=-1) # [S,]
      # print(f"id1: {idx1}, idx2: {idx2}, ipsae: {ipsea_idx1_idx2}")
      
      if not flat_mask_idxs.size:
        ipsae[:, idx1, idx2] = np.nan
      else:
        ipsae[:, idx1, idx2] = ipsea_idx1_idx2
  
  for idx1, asym_id_1 in enumerate(unique_asym_ids):
    for idx2, asym_id_2 in enumerate(unique_asym_ids):
      ipsae_min[:, idx1, idx2] = np.minimum(ipsae[:, idx1, idx2], ipsae[:, idx2, idx1])
      ipsae_max[:, idx1, idx2] = np.maximum(ipsae[:, idx1, idx2], ipsae[:, idx2, idx1])
      ipsae_mean[:, idx1, idx2] = 0.5 * (ipsae[:, idx1, idx2] + ipsae[:, idx2, idx1])
  
#   return ipsae_min[0][0][1], ipsae_max[0][0][1], ipsae_mean[0][0][1]
    return ipsae_min, ipsae_max, ipsae_mean

def LIS(
  *,
  num_tokens: int,
  asym_ids: np.ndarray,
  full_pae: np.ndarray,
  mask: np.ndarray | None = None,
  lis_cutoff: float = 12,
):
  if mask is None:
    mask = np.ones(shape=full_pae.shape[1:], dtype=bool)
  assert mask.shape == full_pae.shape[1:]

  full_pae = full_pae[:, :num_tokens, :num_tokens]
  mask = mask[:num_tokens, :num_tokens]
  asym_ids = asym_ids[:num_tokens]
  
  unique_asym_ids = np.unique(asym_ids)
  num_chains = len(unique_asym_ids)
  num_samples = full_pae.shape[0]
  lis = np.zeros((num_samples, num_chains, num_chains))

  for idx1, asym_id_1 in enumerate(unique_asym_ids):
    subset = full_pae[:, asym_ids == asym_id_1, :]       # [S, n1, T]
    subset_mask = mask[asym_ids == asym_id_1, :]         # [n1, T]
    
    for idx2, asym_id_2 in enumerate(unique_asym_ids):
      subsubset = subset[:, :, asym_ids == asym_id_2]            # [S, n1, n2]
      subsubset_mask = subset_mask[:, asym_ids == asym_id_2]     # [n1, n2]
      
      (flat_mask_idxs,) = np.where(subsubset_mask.flatten() > 0)
      # A ligand chain will have no valid frames if it contains fewer than
      # three non-colinear atoms (e.g. a sodium ion).
      
      subsubset_lis_mask = subsubset < lis_cutoff # [S, n1, n2]
      lis_idx1_idx2_res = (1 - subsubset[subsubset_lis_mask] / lis_cutoff).clip(min=0) # [S, n1_mask, n2_mask]
      lis_idx1_idx2 = np.mean(lis_idx1_idx2_res)
      
      if not flat_mask_idxs.size:
        lis[:, idx1, idx2] = np.nan
      else:
        lis[:, idx1, idx2] = lis_idx1_idx2
  
  return lis.squeeze()[0][1]

def pae_distribution_descriptor(pae, mask, prefix='AB'):
    ipAE = pae[mask]
    desc_dict = {f'{prefix}_ipAE_mean': ipAE.mean(),
                 f'{prefix}_ipAE_geometric_mean': stats.gmean(ipAE),
                 f'{prefix}_ipAE_harmonic_mean': stats.hmean(ipAE),
                 f'{prefix}_ipAE_min': ipAE.min(),
                 f'{prefix}_ipAE_Q1': np.quantile(ipAE, 0.25),
                 f'{prefix}_ipAE_median': np.median(ipAE),
                 f'{prefix}_ipAE_Q3': np.quantile(ipAE, 0.75),
                 f'{prefix}_ipAE_max': ipAE.max(),
                 f'{prefix}_ipAE_skewness': stats.skew(ipAE),
    }
    return desc_dict

def mpnn_logit_perplexity(logits, epsilon = 1e-10, include_per_residue_perplexity=True):

    # Convert logits to probabilities 
    probs = torch.clamp(torch.softmax(logits, dim=-1), min=epsilon)

    # Calculate Shannon entropy: H = -sum(p * log(p))
    entropy = -torch.sum(probs * torch.log2(probs), dim=-1)

    perplexity = 2**entropy.cpu().numpy()

    perplexity_summary_dict = {f'mpnn_perplexity_mean': perplexity.mean(),
                               f'mpnn_perplexity_min': perplexity.min(),
                               f'mpnn_perplexity_Q1': np.quantile(perplexity, 0.25),
                               f'mpnn_perplexity_median': np.median(perplexity),
                               f'mpnn_perplexity_Q3': np.quantile(perplexity, 0.75),
                               f'mpnn_perplexity_max': perplexity.max(),
                               f'mpnn_perplexity_skewness': stats.skew(perplexity)}

    per_res_perplexity_dict = {f'binder_perplexity_resi_{i+1}':p for i, p in enumerate(perplexity)}

    if include_per_residue_perplexity:
        return perplexity_summary_dict | per_res_perplexity_dict
    else:
        return perplexity_summary_dict

def score_interface(pdb_file, num_pack_rounds=15, binder_chain="A"):
    # load pose
    start_time = time.time()
    pose = pr.pose_from_pdb(pdb_file)

    # analyze interface statistics
    iam = InterfaceAnalyzerMover()
    iam.set_interface("A_B")
    scorefxn = pr.get_fa_scorefxn()
    iam.set_scorefunction(scorefxn)
    iam.set_compute_packstat(True)
    iam.set_compute_interface_energy(True)
    iam.set_calc_dSASA(True)
    iam.set_calc_hbond_sasaE(True)
    iam.set_compute_interface_sc(True)
    iam.set_pack_separated(True)
    iam.set_pack_rounds(15)
    iam.set_compute_separated_sasa(True)
    iam.apply(pose)
        

    # retrieve statistics
    interfacescore = iam.get_all_data()
    interface_sc = interfacescore.sc_value 
    interface_interface_hbonds = interfacescore.interface_hbonds 
    interface_dG = iam.get_interface_dG() 
    interface_dSASA = iam.get_interface_delta_sasa() 
    interface_packstat = iam.get_interface_packstat() 
    separated_interface_energy_ratio = iam.get_separated_interface_energy_ratio()
    separated_interface_energy = iam.get_separated_interface_energy()
    interface_dG_SASA_ratio = interfacescore.dG_dSASA_ratio * 100 

    # output interface score array and amino acid counts at the interface
    interface_scores = {
    'rosetta_analysis_duration':time.time()-start_time,
    'num_pack_rounds':num_pack_rounds,
    'interface_sc': interface_sc,
    'interface_packstat': interface_packstat,
    'separated_interface_energy_ratio':separated_interface_energy_ratio,
    'separated_interface_energy':separated_interface_energy,
    'interface_dG': interface_dG,
    'interface_dSASA': interface_dSASA,
    'interface_dG_SASA_ratio': interface_dG_SASA_ratio,
    'interface_interface_hbonds': interface_interface_hbonds,
    }

    return interface_scores
    

    
# def get_metrics(results,
#                 chain_a_seq='',
#                 chain_b_seq='',
#                 mpnn_logits=None,
#                 identifier_dict={},
#                 pdb_file=None,
#                 include_per_residue_perplexity=True):
    
#     # Extract chain information from results
#     # First chain (A) is binder, all subsequent chains (B, C, D, etc.) are target
#     pae = np.expand_dims(results.numerical_data['full_pae'], axis=0)
#     plddt = np.mean(results.predicted_structure.atom_b_factor.tolist())
    
#     print(f"chain_a_seq: {chain_a_seq}")
#     print(f"chain_b_seq: {chain_b_seq}")
    
#     # Get chain sequences from results structure
#     if (chain_a_seq!='') & (chain_b_seq!=''):
#         chain_sequences = {}
#         target_chain_sequences = chain_b_seq.split(':')
#         chain_sequences['A'] = chain_a_seq
#         for chain_idx, chain_seq in enumerate(target_chain_sequences):
#             chain_id = chr(ord('B') + chain_idx)
#             chain_sequences[chain_id] = chain_seq
#             # Get sorted chain IDs (A, B, C, D, etc.)
#         chain_ids = sorted(chain_sequences.keys())
        
#         # First chain (A) is binder, all others (B, C, D, etc.) are target
#         binder_chain_id = chain_ids[0]  # 'A'
#         target_chain_ids = chain_ids[1:]  # ['B', 'C', 'D', ...]
        
#         binder_seq = chain_sequences[binder_chain_id]
#         target_seq = ''.join([chain_sequences[cid] for cid in target_chain_ids])
        
#         # Create asym_ids array: 0 for binder (A), 1,2,3... for each target chain
#         asym_ids = []
#         asym_ids.extend([0] * len(binder_seq))  # Binder chain gets ID 0
#         for idx, cid in enumerate(target_chain_ids):
#             asym_ids.extend([idx + 1] * len(chain_sequences[cid]))  # Target chains get IDs 1, 2, 3, ...
#         asym_ids = np.array(asym_ids)

#         token_chain_ids = []
#         token_chain_ids.extend([binder_chain_id]*len(binder_seq))
#         for cid in target_chain_ids:
#             token_chain_ids.extend([cid]*len(chain_sequences[cid]))
#         token_chain_ids = np.array(token_chain_ids, dtype=str)
        
#         # Create mask for binder (chain A)
#         chain_a_mask = (token_chain_ids == 'A')
        
#         # Create masks for each individual target chain and compute pairwise interactions
#         pae_distribution_descriptors = {}
        
#         # Get all unique target chain IDs (excluding A)
#         unique_target_chains = [cid for cid in chain_ids if cid != 'A']
        
#         # Compute interaction masks for A vs each target chain
#         for target_chain_id in unique_target_chains:
#             chain_target_mask = (token_chain_ids == target_chain_id)
            
#             # Create interaction masks between binder and this specific target chain
#             ab_mask = chain_a_mask[:, None] & chain_target_mask[None, :]
#             ba_mask = chain_target_mask[:, None] & chain_a_mask[None, :]
            
#             # Compute PAE distribution descriptors for this chain pair
#             pae_squeezed = pae.squeeze()
#             pae_ave = (pae_squeezed + pae_squeezed.T)/2
            
#             prefix = f'A{target_chain_id}'
#             ave_distribution_descriptors = pae_distribution_descriptor(pae_ave, ab_mask, prefix=f'{prefix}_averaged')
#             ab_distribution_descriptors = pae_distribution_descriptor(pae_squeezed, ab_mask, prefix=f'{prefix}_A{target_chain_id}')
#             ba_distribution_descriptors = pae_distribution_descriptor(pae_squeezed, ba_mask, prefix=f'{prefix}_{target_chain_id}A')
            
#             # Merge descriptors for this chain pair
#             pae_distribution_descriptors.update(ave_distribution_descriptors)
#             pae_distribution_descriptors.update(ab_distribution_descriptors)
#             pae_distribution_descriptors.update(ba_distribution_descriptors)
        
#         ipsae_min, ipsae_max, ipsae_mean = ipSAE(num_tokens=len(asym_ids),
#                                                 asym_ids=asym_ids,
#                                                 full_pae=pae)

    
#         ipsae_min_values = []
#         ipsae_max_values = []
#         ipsae_mean_values = []
#         for idx2, chain_id in enumerate(chain_ids):
#             if chain_id != 'A':
#                 ipsae_min_value = ipsae_min[0][0][idx2]
#                 ipsae_max_value = ipsae_max[0][0][idx2]
#                 ipsae_mean_value = ipsae_mean[0][0][idx2]
#                 ipsae_min_values.append(ipsae_min_value)
#                 ipsae_max_values.append(ipsae_max_value)
#                 ipsae_mean_values.append(ipsae_mean_value)
        
#         lis = LIS(num_tokens=len(asym_ids),
#                 asym_ids=asym_ids,
#                 full_pae=pae)
    
#         if len(chain_ids) == 2:
#             confidence_metrics = {'ipsae_max':ipsae_max_values[0], 
#                                 'ipsae_min':ipsae_min_values[0], 
#                                 'ipsae_mean':ipsae_mean_values[0], 
#                                 'lis':lis,  
#                                 'predicted_distance_error': results.metadata['predicted_distance_error'], 
#                                 'ptm': results.metadata['ptm'], 
#                                 'iptm': results.metadata['iptm'],
#                                 'plddt': plddt}
    
#         else:
#             confidence_metrics = {f'ipsae_max_A{chain_id}':ipsae_max_values[idx] for idx, chain_id in enumerate(target_chain_ids)}
#             confidence_metrics.update({f'ipsae_min_A{chain_id}':ipsae_min_values[idx] for idx, chain_id in enumerate(target_chain_ids)})
#             confidence_metrics.update({f'ipsae_mean_A{chain_id}':ipsae_mean_values[idx] for idx, chain_id in enumerate(target_chain_ids)})
#             confidence_metrics['lis'] = lis
#             confidence_metrics['predicted_distance_error'] = results.metadata['predicted_distance_error']
#             confidence_metrics['ptm'] = results.metadata['ptm']
#             confidence_metrics['iptm'] = results.metadata['iptm']
#             confidence_metrics['plddt'] = plddt

#         rosetta_metrics = {}
#         if pdb_file is not None:
#             rosetta_metrics = score_interface(pdb_file)
    

#         if mpnn_logits is not None:
#             mpnn_perplexity = mpnn_logit_perplexity(mpnn_logits, 
#                         include_per_residue_perplexity=include_per_residue_perplexity)
#             return identifier_dict | confidence_metrics | rosetta_metrics | pae_distribution_descriptors | mpnn_perplexity
#         else:
#             return identifier_dict | confidence_metrics | rosetta_metrics | pae_distribution_descriptors
            
#     else:
#         pae = results.numerical_data['full_pae'].flatten()
        
#         confidence_metrics = {'ptm': results.metadata['ptm'],
#                               f'pAE_mean': pae.mean(),
#                               f'pAE_geometric_mean': stats.gmean(pae),
#                               f'pAE_harmonic_mean': stats.hmean(pae),
#                               f'pAE_min': pae.min(),
#                               f'pAE_Q1': np.quantile(pae, 0.25),
#                               f'pAE_median': np.median(pae),
#                               f'pAE_Q3': np.quantile(pae, 0.75),
#                               f'pAE_max': pae.max(),
#                               f'pAE_skewness': stats.skew(pae),
#                               'plddt': plddt}
#         mpnn_perplexity = {}
#         if mpnn_logits is not None:
#             mpnn_perplexity = mpnn_logit_perplexity(mpnn_logits, 
#                         include_per_residue_perplexity=include_per_residue_perplexity)

#         return identifier_dict | confidence_metrics | mpnn_perplexity



def get_metrics(results,
                chain_a_seq='',
                chain_b_seq='',
                mpnn_logits=None,
                identifier_dict={},
                pdb_file=None,
                include_per_residue_perplexity=True):
    
    
    # Extract basic data from results
    # results.numerical_data['full_pae'] is expected to be [N, N]
    total_tokens = results.numerical_data['full_pae'].shape[-1]
    pae = np.expand_dims(results.numerical_data['full_pae'], axis=0)
    plddt = np.mean(results.predicted_structure.atom_b_factor.tolist())
    
    print(f"chain_a_seq: {chain_a_seq}")
    print(f"chain_b_seq: {chain_b_seq}")
    
    if (chain_a_seq != '') and (chain_b_seq != ''):
        chain_lengths = {}
        target_chain_parts = chain_b_seq.split(':')
        
        # Chain A is always the binder/protein
        binder_len = len(chain_a_seq)
        chain_lengths['A'] = binder_len
        
        # Calculate remaining tokens for Chain B (and others)
        remaining_tokens = total_tokens - binder_len
        
        # Logic to distribute remaining tokens
        if len(target_chain_parts) == 1:
            # Single target (could be one protein or one small molecule)
            chain_lengths['B'] = remaining_tokens
        else:
            # Multiple target chains (e.g., Protein:Ligand or Protein:Protein)
            # We assume proteins have fixed lengths; the last item gets the 'remainder' 
            # if it's a small molecule, otherwise we use string lengths.
            current_sum = 0
            for i, part in enumerate(target_chain_parts):
                cid = chr(ord('B') + i)
                if i == len(target_chain_parts) - 1:
                    # Last chain takes whatever is left in the matrix
                    chain_lengths[cid] = remaining_tokens - current_sum
                else:
                    # If it's a protein, use length. If it looks like SMILES, 
                    # we have a token mismatch risk; usually ligands are at the end.
                    p_len = len(part)
                    chain_lengths[cid] = p_len
                    current_sum += p_len

        target_chain_ids = [cid for cid in chain_lengths.keys() if cid != 'A']
        chain_ids = sorted(chain_lengths.keys())
        
        # Create asym_ids array: 0 for binder (A), 1, 2, 3... for targets
        asym_ids = []
        token_chain_ids = []
        
        # Add Binder (Chain A)
        asym_ids.extend([0] * chain_lengths['A'])
        token_chain_ids.extend(['A'] * chain_lengths['A'])
        
        # Add Targets (Chains B, C, etc.)
        for idx, cid in enumerate(target_chain_ids):
            asym_ids.extend([idx + 1] * chain_lengths[cid])
            token_chain_ids.extend([cid] * chain_lengths[cid])
            
        asym_ids = np.array(asym_ids)
        token_chain_ids = np.array(token_chain_ids, dtype=str)
        
        # Create mask for binder (chain A)
        chain_a_mask = (token_chain_ids == 'A')
        
        # Compute PAE distribution descriptors for interaction pairs
        pae_distribution_descriptors = {}
        unique_target_chains = [cid for cid in chain_ids if cid != 'A']
        
        pae_squeezed = pae.squeeze()
        pae_ave = (pae_squeezed + pae_squeezed.T) / 2
        
        for target_chain_id in unique_target_chains:
            chain_target_mask = (token_chain_ids == target_chain_id)
            
            # Interaction masks
            ab_mask = chain_a_mask[:, None] & chain_target_mask[None, :]
            ba_mask = chain_target_mask[:, None] & chain_a_mask[None, :]
            
            prefix = f'A{target_chain_id}'
            # Note: pae_distribution_descriptor and ipSAE/LIS must be defined in your environment
            ave_dist = pae_distribution_descriptor(pae_ave, ab_mask, prefix=f'{prefix}_averaged')
            ab_dist = pae_distribution_descriptor(pae_squeezed, ab_mask, prefix=f'{prefix}_A{target_chain_id}')
            ba_dist = pae_distribution_descriptor(pae_squeezed, ba_mask, prefix=f'{prefix}_{target_chain_id}A')
            
            pae_distribution_descriptors.update(ave_dist)
            pae_distribution_descriptors.update(ab_dist)
            pae_distribution_descriptors.update(ba_dist)
        
        # Complex metrics
        ipsae_min, ipsae_max, ipsae_mean = ipSAE(num_tokens=len(asym_ids),
                                                asym_ids=asym_ids,
                                                full_pae=pae)

        ipsae_min_values = []
        ipsae_max_values = []
        ipsae_mean_values = []
        
        for idx2, chain_id in enumerate(chain_ids):
            if chain_id != 'A':
                # ipsae_min[sample][i][j] is indexed by position in unique_asym_ids=[0,1,2,...].
                # chain A=asym_id 0 → index 0; chain B=asym_id 1 → index 1; etc.
                # idx2 in sorted(chain_lengths) equals the asym_id for that chain.
                target_idx = idx2
                ipsae_min_values.append(ipsae_min[0][0][target_idx])
                ipsae_max_values.append(ipsae_max[0][0][target_idx])
                ipsae_mean_values.append(ipsae_mean[0][0][target_idx])
        
        lis = LIS(num_tokens=len(asym_ids),
                  asym_ids=asym_ids,
                  full_pae=pae)
    
        # Consolidate confidence metrics
        if len(chain_ids) == 2:
            confidence_metrics = {
                'ipsae_max': ipsae_max_values[0], 
                'ipsae_min': ipsae_min_values[0], 
                'ipsae_mean': ipsae_mean_values[0], 
                'lis': lis,  
                'predicted_distance_error': results.metadata.get('predicted_distance_error'), 
                'ptm': results.metadata.get('ptm'), 
                'iptm': results.metadata.get('iptm'),
                'plddt': plddt
            }
            
        else:
            confidence_metrics = {f'ipsae_max_A{cid}': val for cid, val in zip(target_chain_ids, ipsae_max_values)}
            confidence_metrics.update({f'ipsae_min_A{cid}': val for cid, val in zip(target_chain_ids, ipsae_min_values)})
            confidence_metrics.update({f'ipsae_mean_A{cid}': val for cid, val in zip(target_chain_ids, ipsae_mean_values)})

            confidence_metrics.update({
                    f'iptm_A{cid}': (
                        results.metadata.get('chain_pair_iptm')[0][idx+1] + 
                        results.metadata.get('chain_pair_iptm')[idx+1][0]
                    ) / 2
                    for idx, cid in enumerate(target_chain_ids)
                })

            confidence_metrics['lis'] = lis
            confidence_metrics['predicted_distance_error'] = results.metadata.get('predicted_distance_error')
            confidence_metrics['ptm'] = results.metadata.get('ptm')
            confidence_metrics['iptm_global'] = results.metadata.get('iptm')
            cp_iptm = results.metadata.get('chain_pair_iptm')
            if cp_iptm is not None and cp_iptm.shape[-1] > 1:
                _values = [(float(cp_iptm[0][i]) + float(cp_iptm[i][0])) / 2.0 for i in range(1, cp_iptm.shape[-1])]
                confidence_metrics['iptm'] = float(np.max(_values)) if _values else results.metadata.get('iptm')
            else:
                confidence_metrics['iptm'] = results.metadata.get('iptm')
            confidence_metrics['plddt'] = plddt

        # print("iptm: ",results.metadata['iptm'])
        print("chain pair iptm: ",results.metadata['chain_pair_iptm'])
        # print("chain ptm: ",results.metadata['iptm_ichain'])
        # print("chain iptm: ",results.metadata['iptm_xchain'])
        rosetta_metrics = {}
        if pdb_file is not None:
            # score_interface must be defined in your environment
            rosetta_metrics = score_interface(pdb_file)
    
        final_results = identifier_dict | confidence_metrics | rosetta_metrics | pae_distribution_descriptors
        
        if mpnn_logits is not None:
            # mpnn_logit_perplexity must be defined in your environment
            mpnn_perplexity = mpnn_logit_perplexity(mpnn_logits, 
                                                   include_per_residue_perplexity=include_per_residue_perplexity)
            final_results.update(mpnn_perplexity)
            
        return final_results
            
    else:
        # Fallback for single chain / no sequences provided
        pae_flat = results.numerical_data['full_pae'].flatten()
        
        confidence_metrics = {
            'ptm': results.metadata.get('ptm'),
            'pAE_mean': pae_flat.mean(),
            'pAE_geometric_mean': stats.gmean(pae_flat[pae_flat > 0]),
            'pAE_harmonic_mean': stats.hmean(pae_flat[pae_flat > 0]),
            'pAE_min': pae_flat.min(),
            'pAE_Q1': np.quantile(pae_flat, 0.25),
            'pAE_median': np.median(pae_flat),
            'pAE_Q3': np.quantile(pae_flat, 0.75),
            'pAE_max': pae_flat.max(),
            'pAE_skewness': stats.skew(pae_flat),
            'plddt': plddt
        }
        
        mpnn_perplexity = {}
        if mpnn_logits is not None:
            mpnn_perplexity = mpnn_logit_perplexity(mpnn_logits, 
                                                   include_per_residue_perplexity=include_per_residue_perplexity)

        return identifier_dict | confidence_metrics | mpnn_perplexity