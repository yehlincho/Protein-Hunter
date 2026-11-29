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
    "38E": "CC1=NC(=C(C(=O)N1C)C=C2C=CC(O)=CC2)C"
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
            
            tmp = 1.0 / (1.0 + ( subsubset / d0[:, None, None]) ** 2)  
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
    prepare_msa_for_chai(target_msa_path, msa_cache_dir)
    
    # Get SMILES for the CCD code
    smiles = CCD_SMILES.get(ligand_ccd)
    if not smiles:
        raise ValueError(f"SMILES for CCD {ligand_ccd} not found in dictionary.")

    results = []

    for idx, b_seq in enumerate(tqdm(binder_sequences, desc=f"Chai-1 + {ligand_ccd} (GPU {gpu_id})")):
        try:
            # Chain A: Binder, Chain B: Target, Chain C: Ligand
            chains = [
                [b_seq, "A", "protein", {"use_esm": True}],
                [target_seq, "B", "protein", {"use_esm": True}],
                [smiles, "C", "ligand"]
            ]

            folder.prep_inputs(chains, msa_directory=msa_cache_dir)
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

            # index 0=Binder, 1=Target, 2=Ligand
            binder_plddt = res["plddt"][asym_ids_np == 1].mean().item()
            target_plddt = res["plddt"][asym_ids_np == 2].mean().item()
            structure_filename = f"binder_{idx}.cif"
            
            # Standard format (compatible with validation module)
            this_result = {
                # === REQUIRED STANDARD COLUMNS ===
                "id": f"binder_{idx}",
                "sequence": binder_seqs[idx],
                "iptm": res["iptm"].item(),
                "plddt": (binder_plddt + target_plddt) / 2,  # complex plddt
                "structure_path": str(out_path / structure_filename),
                # === OPTIONAL STANDARD COLUMNS ===
                "binder_plddt": binder_plddt,
                "target_plddt": target_plddt,
                "ranking_score": res.get("ranking_score", 0),
                # === MODEL-SPECIFIC METRICS ===
                "ipsae_binder_target": i_mean[0, 0, 1], # Binder-Target
                "ipsae_binder_ligand": i_mean[0, 0, 2], # Binder-Ligand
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
    TARGET = "MNFKNIFWNSYLTYNVIIQGNKNIFEVLDMYRITDFKVLDEIKVEECALSLYKLNLNRKNANKITSDKNVFVEENNVVNAFDYPKSNQLSVLTNFHNKKQAVFEKQKSNNIFLKEKTKHWNLSLISGVKNIKYNLSTKFNDVIIYILDTGIDKTHDEFKNAQIEGFNILKNNKNYHDDNGHGTHVAGIIAGKTTGVLSNFAKLKILKVLDKNGKGEMFDLYKALLIIVKDKVKKKESHFVVNISIAGKRENLLNKLINIIANKFNIHFVTAAGNSNKNSCRFSPGSSCASITVGAIDKNCQIPDFNNNGNCVDIYAPGDKITSANFQHNKIFGYFSFPSLFYPKHIKMSGTSMAAPHVSGVVAFYLLLAKFSPLELKNKIIKDSETITANDIKINVVSLRKIIKRLESNKL"
    
    # csv_path = "/home//Protein-Hunter-Beta/validation_EhSLP_all5/EhSLP_filtered_contacts.csv"
    # EhSLP_filtered_contacts = pd.read_csv(csv_path)
    # BINDERS = EhSLP_filtered_contacts['sequence'].tolist()
    BINDERS = ["MNFKNIFWNSYLTYNVIIQGNKNIFEVLDMYRITDFKVLDEIKVEECALSLYKLNLNRKNANKITSDKNVFVEENNVVNAFDYPKSNQLSVLTNFHNKKQAVFEKQKSNNIFLKEKTKHWNLSLISGVKNIKYNLSTKFNDVIIYILDTGIDKTHDEFKNAQIEGFNILKNNKNYHDDNGHGTHVAGIIAGKTTGVLSNFAKLKILKVLDKNGKGEMFDLYKALLIIVKDKVKKKESHFVVNISIAGKRENLLNKLINIIANKFNIHFVTAAGNSNKNSCRFSPGSSCASITVGAIDKNCQIPDFNNNGNCVDIYAPGDKITSANFQHNKIFGYFSFPSLFYPKHIKMSGTSMAAPHVSGVVAFYLLLAKFSPLELKNKIIKDSETITANDIKINVVSLRKIIKRLESNKL"]
    output_dir = "/home/yonin/Protein-Hunter-Beta/chai_validation_with_38E"
    
    run_batch_prediction(
        target_seq=TARGET,
        binder_sequences=BINDERS,
        ligand_ccd="38E",
        output_dir=output_dir,
        gpu_id=0
    )