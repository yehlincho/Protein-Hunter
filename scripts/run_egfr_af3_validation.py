"""
Standalone AF3 validation script for EGFR binder competition entries.

Predicts EGFR + binder complex using AF3 with MMseqs2 MSA for the target.
Saves per-design CIF files and a summary CSV with:
  iptm, ipsae_min, ipsae_mean, ipsae_max,
  binder_plddt, target_plddt, avg_ca_plddt (all CA atoms)

Usage:
    python run_egfr_af3_validation.py [--output-dir OUTPUT_DIR] [--device DEVICE]

IMPORTANT: Run in the af3 conda environment.
"""

import os
import sys
import gc
import json
import shutil
import pathlib
import datetime
import hashlib
import argparse
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd

# ── Import AF3 cpp binding FIRST (required) ──────────────────────────────────
try:
    import alphafold3.cpp
    AF3_AVAILABLE = True
except ImportError as e:
    AF3_AVAILABLE = False
    print(f"WARNING: alphafold3.cpp not available: {e}")
    print("Make sure you are running in the af3 conda environment.")

# ── Paths ─────────────────────────────────────────────────────────────────────
HOME_DIR = pathlib.Path(os.environ.get("HOME", str(Path.home())))
DEFAULT_MODEL_DIR = HOME_DIR / "alphafold3" / "models"
DEFAULT_DB_DIR = HOME_DIR / "alphafold3" / "alphafold3_data_save"

EGFR_SEQ = (
    "LEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKT"
    "GLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCA"
    "AGCTGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGE"
    "FKDSLSINATNIKH FKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGL"
    "RSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQ"
    "CHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPS"
)
# Remove any spaces that may have crept in
EGFR_SEQ = EGFR_SEQ.replace(" ", "")

CSV1_PATH = "/home/jupyter-yehlin/ThermoMPNN/data_all/new_baseline/egfr_competition_1_result_summary.csv"
CSV2_PATH = "/home/jupyter-yehlin/ThermoMPNN/data_all/new_baseline/adaptyvbio/competition_2.csv"


# ── ipSAE helper ─────────────────────────────────────────────────────────────
def ipSAE(*, num_tokens, asym_ids, full_pae, pae_cutoff=10.0):
    """Return (ipsae_min, ipsae_max, ipsae_mean) arrays of shape (S, C, C)."""
    full_pae = full_pae[:, :num_tokens, :num_tokens]
    asym_ids = asym_ids[:num_tokens]

    unique = np.unique(asym_ids)
    num_chains = len(unique)
    S = full_pae.shape[0]
    ipsae = np.zeros((S, num_chains, num_chains))

    def d0(L):
        return np.clip(1.24 * (np.cbrt(L - 15)) - 1.8, 1, None)

    for i1, aid1 in enumerate(unique):
        sub = full_pae[:, asym_ids == aid1, :]
        for i2, aid2 in enumerate(unique):
            subsub = sub[:, :, asym_ids == aid2]
            mask = subsub < pae_cutoff
            A = (mask.sum(-1) > 0)
            B = (mask.sum(-2) > 0)
            L = A.sum(1) + B.sum(1)
            d = d0(L)
            tmp = 1.0 / (1.0 + (subsub / d[:, None, None]) ** 2)
            numer = (tmp * mask).sum(-1)
            counts = mask.sum(-1)
            res = np.divide(numer, counts,
                            out=np.zeros_like(numer, dtype=float),
                            where=counts > 0)
            ipsae[:, i1, i2] = res.max(-1)

    t = np.transpose(ipsae, (0, 2, 1))
    return np.minimum(ipsae, t), np.maximum(ipsae, t), 0.5 * (ipsae + t)


# ── MSA helper ────────────────────────────────────────────────────────────────
def run_mmseqs_for_target(target_seq: str, msa_cache_dir: Path) -> Optional[str]:
    """Run MMseqs2 MSA for the target sequence and return path to .a3m file."""
    try:
        # Add af3_ph to path
        af3_ph_dir = str(Path(__file__).parent / "af3_ph")
        if af3_ph_dir not in sys.path:
            sys.path.insert(0, af3_ph_dir)
        from af3_ph.msa import process_msa

        seq_hash = hashlib.md5(target_seq.encode()).hexdigest()[:8]
        cache_key = f"B_{seq_hash}"
        msa_cache_dir.mkdir(parents=True, exist_ok=True)

        print(f"  Running MMseqs2 for EGFR (seq_len={len(target_seq)})...")
        msa_path = process_msa(chain_id=cache_key, sequence=target_seq, msa_dir=msa_cache_dir)

        if msa_path and Path(msa_path).exists():
            print(f"  MSA generated: {Path(msa_path).name}")
            return str(msa_path)
        else:
            print("  MMseqs2 did not produce MSA, falling back to single-seq mode.")
            return None
    except Exception as e:
        print(f"  MMseqs2 failed: {e}, falling back to single-seq mode.")
        return None


# ── Build AF3 input JSON ──────────────────────────────────────────────────────
def build_json(binder_seq: str, target_seq: str, name: str,
               target_msa: Optional[str] = None, seed: int = 1) -> str:
    unpaired_msa = ""
    if target_msa and Path(target_msa).exists():
        with open(target_msa, "r") as f:
            unpaired_msa = f.read()

    data = [{
        "name": name,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": binder_seq,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": target_seq,
                    "unpairedMsa": unpaired_msa,
                    "pairedMsa": "",
                    "templates": [],
                }
            },
        ],
        "modelSeeds": [seed],
        "dialect": "alphafold3",
        "version": 1,
    }]
    return json.dumps(data)


# ── Main prediction loop ──────────────────────────────────────────────────────
def run_validation(output_dir: str, device: str = "0",
                   model_dir: str = None, db_dir: str = None,
                   num_recycles: int = 10, num_diffusion_samples: int = 1,
                   seed: int = 1):

    if not AF3_AVAILABLE:
        raise RuntimeError("alphafold3 package not importable. Run in the af3 conda environment.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    structure_dir = output_path / "cif_structures"
    structure_dir.mkdir(parents=True, exist_ok=True)
    msa_cache = output_path / "msa_cache"

    model_dir_path = pathlib.Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    db_dir_path = pathlib.Path(db_dir) if db_dir else DEFAULT_DB_DIR

    # ── Load binder sequences ─────────────────────────────────────────────────
    designs = []  # list of (name, sequence)

    if Path(CSV1_PATH).exists():
        df1 = pd.read_csv(CSV1_PATH)
        for _, row in df1.iterrows():
            designs.append((str(row["name"]), str(row["aa_seq"])))
        print(f"Loaded {len(df1)} designs from competition_1 CSV.")
    else:
        print(f"WARNING: {CSV1_PATH} not found, skipping.")

    if Path(CSV2_PATH).exists():
        df2 = pd.read_csv(CSV2_PATH)
        for _, row in df2.iterrows():
            designs.append((str(row["name"]), str(row["sequence"])))
        print(f"Loaded {len(df2)} designs from competition_2 CSV.")
    else:
        print(f"WARNING: {CSV2_PATH} not found, skipping.")

    print(f"\nTotal designs to validate: {len(designs)}")
    print(f"EGFR length: {len(EGFR_SEQ)}")

    # ── Set up AF3 ───────────────────────────────────────────────────────────
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)

    from alphafold3.data import pipeline
    from alphafold3.jax.attention import attention
    import jax

    af3_ph_dir = str(Path(__file__).parent / "af3_ph")
    if af3_ph_dir not in sys.path:
        sys.path.insert(0, af3_ph_dir)
    from af3_ph.pipeline import make_model_config, ModelRunner, Input, predict_structure, write_outputs

    gpu_devices = jax.devices("gpu")
    jax_device = gpu_devices[0] if gpu_devices else jax.devices("cpu")[0]
    print(f"Using device: {jax_device}")

    data_pipeline_config = pipeline.DataPipelineConfig(
        jackhmmer_binary_path=shutil.which("jackhmmer"),
        nhmmer_binary_path=shutil.which("nhmmer"),
        hmmalign_binary_path=shutil.which("hmmalign"),
        hmmsearch_binary_path=shutil.which("hmmsearch"),
        hmmbuild_binary_path=shutil.which("hmmbuild"),
        small_bfd_database_path=str(db_dir_path / "bfd-first_non_consensus_sequences.fasta"),
        mgnify_database_path=str(db_dir_path / "mgy_clusters_2022_05.fa"),
        uniprot_cluster_annot_database_path=str(db_dir_path / "uniprot_all_2021_04.fa"),
        uniref90_database_path=str(db_dir_path / "uniref90_2022_05.fa"),
        ntrna_database_path=str(db_dir_path / "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta"),
        rfam_database_path=str(db_dir_path / "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"),
        rna_central_database_path=str(db_dir_path / "rnacentral_active_seq_id_90_cov_80_linclust.fasta"),
        pdb_database_path=str(db_dir_path / "mmcif_files"),
        seqres_database_path=str(db_dir_path / "pdb_seqres_2022_09_28.fasta"),
        jackhmmer_n_cpu=1,
        nhmmer_n_cpu=1,
        max_template_date=datetime.date.fromisoformat("2025-01-01"),
    )

    predictor = ModelRunner(
        config=make_model_config(
            flash_attention_implementation="xla",
            num_diffusion_samples=num_diffusion_samples,
            num_recycles=num_recycles,
            return_embeddings=False,
        ),
        device=jax_device,
        model_dir=model_dir_path,
    )
    print("AF3 model initialized.")

    # ── MSA for EGFR (cached, computed once) ─────────────────────────────────
    egfr_msa_path = run_mmseqs_for_target(EGFR_SEQ, msa_cache)

    # ── Per-design prediction ─────────────────────────────────────────────────
    buckets = tuple([256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120])
    rows = []

    for idx, (name, binder_seq) in enumerate(designs):
        print(f"\n[{idx+1}/{len(designs)}] {name}  (binder_len={len(binder_seq)})")

        # Skip if CIF already exists
        out_cif = structure_dir / f"{name}.cif"
        if out_cif.exists():
            print(f"  CIF already exists, skipping prediction.")
            # Still try to read metrics if we saved a partial CSV row
            rows.append({"name": name, "binder_sequence": binder_seq, "status": "skipped_existing"})
            continue

        try:
            json_str = build_json(binder_seq, EGFR_SEQ, name,
                                   target_msa=egfr_msa_path, seed=seed)
            fold_input = Input.from_json(json_str)
            fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)

            all_results = predict_structure(
                fold_input=fold_input,
                model_runner=predictor,
                buckets=buckets,
                conformer_max_iterations=None,
                print_all_paired_species=False,
            )

            # Save CIF named after sequence name
            tmp_dir = output_path / "_tmp_write"
            tmp_dir.mkdir(exist_ok=True)
            write_outputs(all_results, output_dir=str(tmp_dir), name=name)

            tmp_cif = tmp_dir / f"{name}.cif"
            if tmp_cif.exists():
                shutil.move(str(tmp_cif), str(out_cif))
            # move any other files (JSON, etc.) to structure_dir too
            for f in tmp_dir.iterdir():
                dst = structure_dir / f.name
                shutil.move(str(f), str(dst))

            # ── Extract metrics ───────────────────────────────────────────────
            result = all_results[0].inference_results[0]

            b_factors = result.predicted_structure.atom_b_factor
            avg_ca_plddt = float(np.mean(b_factors))

            atom_chain_ids = result.predicted_structure.chain_id
            binder_mask = atom_chain_ids == "A"
            target_mask = atom_chain_ids == "B"
            binder_plddt = float(np.mean(b_factors[binder_mask])) if binder_mask.any() else float("nan")
            target_plddt = float(np.mean(b_factors[target_mask])) if target_mask.any() else float("nan")

            iptm = float(result.metadata.get("iptm", float("nan")))
            ptm  = float(result.metadata.get("ptm", float("nan")))

            # ipSAE
            ipsae_min_val = ipsae_mean_val = ipsae_max_val = float("nan")
            if hasattr(result, "numerical_data") and "full_pae" in result.numerical_data:
                pae = result.numerical_data["full_pae"]
                if pae.ndim == 2:
                    pae = pae[np.newaxis]
                asym_ids = np.array([0] * len(binder_seq) + [1] * len(EGFR_SEQ))
                num_tokens = len(asym_ids)
                try:
                    i_min, i_max, i_mean = ipSAE(
                        num_tokens=num_tokens, asym_ids=asym_ids, full_pae=pae
                    )
                    # index [0, chain_A=0, chain_B=1]
                    ipsae_min_val  = float(i_min[0, 0, 1])
                    ipsae_max_val  = float(i_max[0, 0, 1])
                    ipsae_mean_val = float(i_mean[0, 0, 1])
                except Exception as e:
                    print(f"  ipSAE calculation failed: {e}")

            print(f"  iptm={iptm:.3f}  plddt={avg_ca_plddt:.3f}  "
                  f"binder_plddt={binder_plddt:.3f}  target_plddt={target_plddt:.3f}")
            print(f"  ipsae_min={ipsae_min_val:.3f}  ipsae_mean={ipsae_mean_val:.3f}  "
                  f"ipsae_max={ipsae_max_val:.3f}")

            rows.append({
                "name": name,
                "binder_sequence": binder_seq,
                "cif_path": str(out_cif),
                "iptm": iptm,
                "ptm": ptm,
                "avg_ca_plddt": avg_ca_plddt,
                "binder_plddt": binder_plddt,
                "target_plddt": target_plddt,
                "ipsae_min": ipsae_min_val,
                "ipsae_mean": ipsae_mean_val,
                "ipsae_max": ipsae_max_val,
                "status": "success",
            })

        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            traceback.print_exc()
            rows.append({
                "name": name,
                "binder_sequence": binder_seq,
                "status": f"error: {e}",
            })

        finally:
            gc.collect()
            try:
                import jax
                jax.clear_caches()
            except Exception:
                pass

        # Save intermediate CSV after each design
        df_out = pd.DataFrame(rows)
        csv_path = output_path / "egfr_af3_validation_results.csv"
        df_out.to_csv(csv_path, index=False)

    # ── Final CSV ─────────────────────────────────────────────────────────────
    df_out = pd.DataFrame(rows)
    csv_path = output_path / "egfr_af3_validation_results.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\nDone! Results saved to: {csv_path}")
    print(f"CIF files saved to:     {structure_dir}")
    return str(csv_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AF3 EGFR binder validation")
    parser.add_argument("--output-dir", default="./results/egfr_af3_validation",
                        help="Output directory for CIFs and CSV")
    parser.add_argument("--device", default="0",
                        help="CUDA device ID (default: 0)")
    parser.add_argument("--model-dir", default=None,
                        help="AF3 model directory (default: ~/alphafold3/models)")
    parser.add_argument("--db-dir", default=None,
                        help="AF3 database directory (default: ~/alphafold3/alphafold3_data_save)")
    parser.add_argument("--num-recycles", type=int, default=10)
    parser.add_argument("--num-diffusion-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    run_validation(
        output_dir=args.output_dir,
        device=args.device,
        model_dir=args.model_dir,
        db_dir=args.db_dir,
        num_recycles=args.num_recycles,
        num_diffusion_samples=args.num_diffusion_samples,
        seed=args.seed,
    )
