import os
import torch
import pandas as pd
from tqdm import tqdm
import hashlib
from pathlib import Path
import numpy as np
from chai_ph.predict import ChaiFolder
from chai_lab.data.parsing.msas.data_source import MSADataSource
from chai_lab.data.parsing.msas.aligned_pqt import merge_multi_a3m_to_aligned_dataframe

# --- Helper for CCD to SMILES ---
# 38E is (Z)-4-(4-hydroxybenzylidene)-1,2-dimethyl-1H-imidazol-5(4H)-one
CCD_SMILES = {
    "38E": "O=C(N(C)C(C)=N/1)C1=C\\C2=CC(F)=C(O)C(F)=C2"
}

def ipSAE(
  *,
  num_tokens: int,
  asym_ids: np.ndarray,
  full_pae: np.ndarray,
  mask: np.ndarray | None = None,
  pae_cutoff: float = 10,
):
    # Ensure full_pae has 3 dimensions: (samples, N, N)
    if mask is None:
        mask = np.ones(shape=full_pae.shape[1:], dtype=bool)
    
    full_pae = full_pae[:, :num_tokens, :num_tokens]
    mask = mask[:num_tokens, :num_tokens]
    asym_ids = asym_ids[:num_tokens]
    
    unique_asym_ids = np.unique(asym_ids)
    num_chains = len(unique_asym_ids)
    num_samples = full_pae.shape[0]
    ipsae = np.zeros((num_samples, num_chains, num_chains))
    
    def d0_from_L(L: np.ndarray) -> np.ndarray:
        d0 = 1.24 * (np.cbrt(L - 15)) - 1.8
        return np.clip(d0, a_min=1, a_max=None)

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
            
            # Avoid division by zero or NaN, ensure d0 shape matches subsubset sample axis
            with np.errstate(divide='ignore', invalid='ignore'):
                tmp = 1.0 / (1.0 + (subsubset / d0[:, None, None]) ** 2)  
                numer = (tmp * subsubset_pae_mask).sum(axis=-1) 
                counts = subsubset_pae_mask.sum(axis=-1)          
                res_val = np.divide(numer, counts, out=np.zeros_like(numer, dtype=float), where=counts > 0)
                ipsae[:, idx1, idx2] = np.max(res_val, axis=-1)

    ipsae_min = np.minimum(ipsae, np.transpose(ipsae, (0, 2, 1)))
    ipsae_max = np.maximum(ipsae, np.transpose(ipsae, (0, 2, 1)))
    ipsae_mean = 0.5 * (ipsae + np.transpose(ipsae, (0, 2, 1)))
    
    return ipsae_min, ipsae_max, ipsae_mean

def prepare_msa_for_chai(a3m_path: str, output_dir: Path):
    a3m_path = Path(a3m_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    msa_spec = {a3m_path: MSADataSource.UNIREF90}
    df = merge_multi_a3m_to_aligned_dataframe(msa_spec)
    query_seq = df.iloc[0]["sequence"]
    hash_name = hashlib.sha256(query_seq.encode()).hexdigest()
    output_path = output_dir / f"{hash_name}.aligned.pqt"
    df.to_parquet(output_path)
    return output_dir

def run_batch_prediction(
    target_seq: str,
    target_msa_path: str,
    binder_sequences: list,
    ligand_ccd: str,
    output_dir: str,
    gpu_id: int = 0
):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    folder = ChaiFolder(device=device)
    
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    msa_cache_dir = out_path / "msa_cache"
    if target_msa_path:
        prepare_msa_for_chai(target_msa_path, msa_cache_dir)
    
    # Get SMILES for the CCD code
    smiles = CCD_SMILES.get(ligand_ccd)
    if not smiles:
        raise ValueError(f"SMILES for CCD {ligand_ccd} not found in dictionary.")

    results = []

    for idx, b_seq in enumerate(tqdm(binder_sequences, desc=f"Chai-1 + {ligand_ccd} (GPU {gpu_id})")):
        try:
            # Chain A: Binder, Chain B: Target, Chain C: Ligand
            if target_seq is None:
                chains = [
                    [b_seq, "A", "protein", {"use_esm": True}],
                    [smiles, "B", "ligand", {}]  # Only binder and ligand if target_seq is None
                ]
            else:
                chains = [
                    [b_seq, "A", "protein", {"use_esm": True}],
                    [target_seq, "B", "protein", {"use_esm": True}],
                    [smiles, "C", "ligand", {}]
                ]

            folder.prep_inputs(chains, msa_directory=msa_cache_dir if target_msa_path else None)
            folder.get_embeddings()
            folder.run_trunk(num_trunk_recycles=3)
            folder.sample(num_diffn_timesteps=200)

            res = folder.state.result
            num_tokens = folder.state.feature_context.structure_context.num_tokens 
            
            pae_np = res["pae"].detach().cpu().numpy() 
            if pae_np.ndim == 2:
                pae_np = pae_np[np.newaxis, ...]

            full_asym_ids = folder.state.batch_inputs["token_asym_id"].squeeze().detach().cpu().numpy()
            asym_ids_np = full_asym_ids[:num_tokens] 

            # Calculate metrics
            i_min, i_max, i_mean = ipSAE(num_tokens=num_tokens, asym_ids=asym_ids_np, full_pae=pae_np)

            # Find the indices in unique_asym_ids for entity assignment
            unique_asym_ids = np.unique(asym_ids_np)
            try:
                binder_idx = np.where(unique_asym_ids == 1)[0][0]
            except Exception:
                binder_idx = 0
            try:
                target_idx = np.where(unique_asym_ids == 2)[0][0]
            except Exception:
                # If target_idx not present (no target), fallback or NaN
                target_idx = 1 if len(unique_asym_ids) > 1 else None
            try:
                ligand_idx = np.where(unique_asym_ids == 3)[0][0]
            except Exception:
                ligand_idx = 2 if len(unique_asym_ids) > 2 else None

            # --- Begin Contextualized Change for Error Fix ---
            try:
                binder_plddt = res["plddt"][asym_ids_np == 1].mean().item()
            except Exception:
                binder_plddt = float("nan")
            try:
                target_plddt = res["plddt"][asym_ids_np == 2].mean().item()
            except Exception:
                target_plddt = float("nan")
            try:
                iptm = res["iptm"].item()
            except Exception:
                iptm = float("nan")
            # Guard for i_mean shape in case index errors arise
            try:
                ipsae_binder_target = i_mean[0, binder_idx, target_idx] if target_idx is not None else float("nan")
                ipsae_binder_ligand = i_mean[0, binder_idx, ligand_idx] if ligand_idx is not None else float("nan")
            except Exception:
                ipsae_binder_target = float("nan")
                ipsae_binder_ligand = float("nan")
            # --- End Contextualized Change for Error Fix ---

            this_result = {
                "binder_id": f"binder_{idx}",
                "binder_plddt": binder_plddt,
                "target_plddt": target_plddt,
                "iptm": iptm,
                "ipsae_binder_target": ipsae_binder_target,  # Binder-Target
                "ipsae_binder_ligand": ipsae_binder_ligand,  # Binder-Ligand
                "ranking_score": res.get("ranking_score", 0)
            }
            results.append(this_result)

            # Save results
            summary_csv_path = out_path / "summary.csv"
            df = pd.DataFrame([this_result])
            write_header = not summary_csv_path.exists()
            df.to_csv(summary_csv_path, mode="a", header=write_header, index=False)

            folder.save(out_path / f"binder_{idx}.cif", use_entity_names=True)

        except Exception as e:
            print(f"\nError on binder {idx}: {e}")
        finally:
            folder.full_cleanup()

if __name__ == "__main__":
    # csv_path = "/home//Protein-Hunter-Beta/validation_EhSLP_all5/EhSLP_filtered_contacts.csv"
    df = pd.read_csv("/home/jupyter-yehlin/ProteinHunter/experiments/DFHBI_binder_af3_planar/merged_metrics.csv")
    BINDERS = df['binder_seq'].tolist()
    output_dir = "/home/jupyter-yehlin/ProteinHunter/experiments/DFHBI_binder_af3_planar/chai_validation"
    run_batch_prediction(
        target_seq=None,
        binder_sequences=BINDERS,
        target_msa_path=None,
        ligand_ccd="38E",
        output_dir=output_dir,
        gpu_id=0
    )