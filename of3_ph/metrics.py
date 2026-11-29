"""
OpenFold3 metrics extraction for ProteinHunter.

Reads the JSON confidence files produced by OpenFold3 and computes the same
set of interface quality metrics (iPSAE, LIS, PAE distribution descriptors,
pLDDT, iPTM, pTM) used by the AF3 / Boltz / Chai pipelines.

The PAE matrix in OF3 is per-residue (NxN), matching the AF3 convention.
Chain residue counts are read from the output PDB file.
"""

import json
import os
import sys
import numpy as np
from pathlib import Path

# Re-use the AF3 iPSAE, LIS, and PAE distribution computations
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from af3_ph.metrics import (
    ipSAE,
    LIS,
    pae_distribution_descriptor,
    mpnn_logit_perplexity,
    align_and_calculate_rmsd,
)


def parse_pdb_chain_residue_counts(pdb_path: str) -> dict:
    """Return {chain_id: n_residues} by counting unique (chain, resnum) pairs."""
    seen: set = set()
    counts: dict = {}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            chain_id = line[21].strip()
            res_num = line[22:26].strip()
            key = (chain_id, res_num)
            if key not in seen:
                seen.add(key)
                counts[chain_id] = counts.get(chain_id, 0) + 1
    return counts


def get_metrics(
    pdb_path: str,
    conf_aggregated_path: str,
    conf_full_path: str,
    binder_chain: str = "A",
    chain_a_seq: str = "",
    chain_b_seq: str = "",
    mpnn_logits=None,
    identifier_dict=None,
    include_per_residue_perplexity: bool = False,
) -> dict:
    """Compute interface metrics from OpenFold3 output files.

    Args:
        pdb_path:               Path to the model PDB file.
        conf_aggregated_path:   Path to ``*_confidences_aggregated.json``.
        conf_full_path:         Path to ``*_confidences.json``.
        binder_chain:           Chain ID of the designed binder (default "A").
        chain_a_seq:            Binder sequence (used for PAE chain mapping).
        chain_b_seq:            Target sequence(s) joined by ":" (same
                                convention as AF3 designer).
        mpnn_logits:            Optional MPNN logit tensor for perplexity.
        identifier_dict:        Extra key-value pairs to merge into result.
        include_per_residue_perplexity: Include per-residue MPNN perplexity.

    Returns:
        Dict of metric name → value, with ``identifier_dict`` merged in.
    """
    identifier_dict = identifier_dict or {}

    # ── Load JSON outputs ──────────────────────────────────────────
    with open(conf_aggregated_path) as f:
        conf_agg = json.load(f)
    with open(conf_full_path) as f:
        conf_full = json.load(f)

    avg_plddt = float(conf_agg.get("avg_plddt", 0.0))
    iptm = float(conf_agg.get("iptm", 0.0) or 0.0)
    ptm = float(conf_agg.get("ptm", 0.0) or 0.0)
    gpde = conf_agg.get("gpde")
    chain_pair_iptm = conf_agg.get("chain_pair_iptm", {})

    pae_raw = conf_full.get("pae")

    metrics: dict = {
        "plddt": avg_plddt,
        "complex_plddt": avg_plddt,
        "iptm": iptm,
        "ptm": ptm,
    }
    if gpde is not None:
        metrics["gpde"] = float(gpde)

    # Per chain-pair iPTM entries from OF3 aggregated output
    for pair_key, val in chain_pair_iptm.items():
        safe_key = f"chain_pair_iptm_{pair_key.replace('(', '').replace(')', '').replace(', ', '_')}"
        if val is not None:
            metrics[safe_key] = float(val)

    # ── iPSAE / LIS from PAE matrix ───────────────────────────────
    if pae_raw is not None and chain_a_seq:
        pae = np.array(pae_raw, dtype=np.float32)  # [N, N]
        pae_3d = pae[np.newaxis]                     # [1, N, N]

        chain_res_counts = parse_pdb_chain_residue_counts(pdb_path)

        # Chain order: binder first, then all others in the order they appear
        other_chains = [c for c in chain_res_counts if c != binder_chain]
        chain_order = [binder_chain] + other_chains

        # Build asym_ids and token_chain_ids arrays
        asym_ids: list = []
        token_chain_ids: list = []
        for idx, cid in enumerate(chain_order):
            n = chain_res_counts.get(cid, 0)
            asym_ids.extend([idx] * n)
            token_chain_ids.extend([cid] * n)

        asym_ids_arr = np.array(asym_ids, dtype=np.int32)
        token_chain_ids_arr = np.array(token_chain_ids, dtype="U1")
        num_tokens = len(asym_ids_arr)

        target_cids = other_chains

        if len(chain_order) >= 2 and num_tokens > 0:
            try:
                ipsae_min_t, ipsae_max_t, ipsae_mean_t = ipSAE(
                    num_tokens=num_tokens,
                    asym_ids=asym_ids_arr,
                    full_pae=pae_3d,
                )

                ipsae_min_vals = [float(ipsae_min_t[0][0][i + 1]) for i in range(len(target_cids))]
                ipsae_max_vals = [float(ipsae_max_t[0][0][i + 1]) for i in range(len(target_cids))]
                ipsae_mean_vals = [float(ipsae_mean_t[0][0][i + 1]) for i in range(len(target_cids))]

                lis_val = LIS(
                    num_tokens=num_tokens,
                    asym_ids=asym_ids_arr,
                    full_pae=pae_3d,
                )

                if len(target_cids) == 1:
                    metrics.update({
                        "ipsae_min": ipsae_min_vals[0],
                        "ipsae_max": ipsae_max_vals[0],
                        "ipsae_mean": ipsae_mean_vals[0],
                        "lis": float(lis_val),
                    })
                else:
                    for cid, vmin, vmax, vmean in zip(
                        target_cids, ipsae_min_vals, ipsae_max_vals, ipsae_mean_vals
                    ):
                        metrics[f"ipsae_min_A{cid}"] = vmin
                        metrics[f"ipsae_max_A{cid}"] = vmax
                        metrics[f"ipsae_mean_A{cid}"] = vmean
                    metrics["ipsae_min"] = float(np.nanmax(ipsae_min_vals))
                    metrics["ipsae_max"] = float(np.nanmax(ipsae_max_vals))
                    metrics["ipsae_mean"] = float(np.nanmax(ipsae_mean_vals))
                    metrics["lis"] = float(lis_val)

            except Exception as e:
                print(f"[of3_ph] iPSAE computation failed: {e}")
                metrics.setdefault("ipsae_min", 0.0)
                metrics.setdefault("ipsae_max", 0.0)
                metrics.setdefault("ipsae_mean", 0.0)

            # PAE distribution descriptors (inter-chain)
            try:
                pae_sq = pae_3d.squeeze()
                pae_ave = (pae_sq + pae_sq.T) / 2.0
                chain_a_mask = token_chain_ids_arr == binder_chain

                for target_cid in target_cids:
                    chain_t_mask = token_chain_ids_arr == target_cid
                    ab_mask = chain_a_mask[:, None] & chain_t_mask[None, :]
                    ba_mask = chain_t_mask[:, None] & chain_a_mask[None, :]
                    prefix = f"A{target_cid}"
                    metrics.update(pae_distribution_descriptor(pae_ave, ab_mask, prefix=f"{prefix}_averaged"))
                    metrics.update(pae_distribution_descriptor(pae_sq, ab_mask, prefix=f"{prefix}_A{target_cid}"))
                    metrics.update(pae_distribution_descriptor(pae_sq, ba_mask, prefix=f"{prefix}_{target_cid}A"))
            except Exception as e:
                print(f"[of3_ph] PAE distribution computation failed: {e}")

    elif pae_raw is not None:
        pae = np.array(pae_raw, dtype=np.float32)
        metrics["pae_mean"] = float(np.mean(pae))

    # ── MPNN perplexity ────────────────────────────────────────────
    if mpnn_logits is not None:
        try:
            metrics.update(
                mpnn_logit_perplexity(
                    mpnn_logits,
                    include_per_residue_perplexity=include_per_residue_perplexity,
                )
            )
        except Exception as e:
            print(f"[of3_ph] MPNN perplexity computation failed: {e}")

    return identifier_dict | metrics
