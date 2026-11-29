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



tmp_p = f"{run_save_dir}/tmp_s{s_idx}.pdb"
save_pdb(s_struct, s_out["coords"], s_out["plddt"].numpy()[0], tmp_p)
ipsae_min, ipsae_max, ipsae_mean = ipSAE(num_tokens=len(asym_ids[0]),
                                    asym_ids=asym_ids[0],
                                    full_pae=pae) 

ipsae_min_values = ipsae_min[0][0][1:]
ipsae_max_values = ipsae_max[0][0][1:]
ipsae_mean_values = ipsae_mean[0][0][1:]
s_ipsae = np.max(ipsae_min_values)
s_ipsae_min = np.max(ipsae_min_values)
s_ipsae_max = np.max(ipsae_max_values)
s_ipsae_mean = np.max(ipsae_mean_values)
os.remove(tmp_p)


## Chai IPSAE


def compute_ipsae_from_pdb(pdb_path, pae_matrix, pae_cutoff=10.0):
    print(f"pae_matrix: {pae_matrix.shape}")

    # ----------- READ PDB CA/CB ATOMS ----------------
    residues = []
    cb_residues = []
    chains = []

    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue

            atom, res, ch, rn, coor = parse_pdb_atom_line(line)

            # CA atoms → residues
            if atom == "CA":
                residues.append({"res": res, "chain": ch, "resnum": rn, "coor": coor})
                chains.append(ch)

            # CB (CA for GLY) → sidechain proxy for distances
            if atom == "CB" or (res == "GLY" and atom == "CA"):
                cb_residues.append({"coor": coor})

    # Convert chains to simple string (not np.str_)
    chains = np.array([str(ch) for ch in chains])
    coords = np.array([c["coor"] for c in cb_residues])
    numres = len(residues)
    uniq_chains = [str(c) for c in np.unique(chains)]

    # ----------- DISTANCE MATRIX ----------------------
    dist = np.sqrt(((coords[:,None,:] - coords[None,:,:])**2).sum(2))

    # -------- classify chains (protein or nucleic acid) --------
    chain_type = {}
    for c in uniq_chains:
        idx = np.where(chains == c)[0]
        resnames = [residues[i]["res"] for i in idx]
        chain_type[c] = (
            "nucleic_acid" if any(r in NA_RES for r in resnames) else "protein"
        )

    chain_pair_type = {
        c1: {c2: ("nucleic_acid" if (chain_type[c1]=="nucleic_acid" or chain_type[c2]=="nucleic_acid")
                 else "protein")
             for c2 in uniq_chains if c1 != c2}
        for c1 in uniq_chains
    }

    # ----------- STORAGE OUTPUT -----------------------
    ipsae_d0res_asym = {}
    ipsae_d0chn_asym = {}
    ipsae_d0dom_asym = {}

    # ----------- MAIN LOOP ----------------------------

    print("uniq_chains: ", uniq_chains)
    for c1 in uniq_chains:
        ipsae_d0res_asym[c1] = {}
        ipsae_d0chn_asym[c1] = {}
        ipsae_d0dom_asym[c1] = {}

        for c2 in uniq_chains:
            if c1 == c2:
                continue

            # residue indices by chain
            idx1 = np.where(chains == c1)[0]
            idx2 = np.where(chains == c2)[0]

            # ---------- d0chn (chain-pair full length) ----------
            Lpair = len(idx1) + len(idx2)
            d0chn = calc_d0(Lpair, chain_pair_type[c1][c2])

            ptm_d0chn = ptm_func_vec(pae_matrix, d0chn)
            valid = pae_matrix < pae_cutoff

            vals_chn = []
            for i in idx1:
                mask = valid[i] & (chains == c2)
                if mask.any():
                    vals_chn.append(ptm_d0chn[i, mask].mean())

            ipsae_d0chn_asym[c1][c2] = float(max(vals_chn) if vals_chn else 0.0)

            # ---------- d0dom (residues passing PAE cutoff) ----------
# ----------- d0dom (residues passing PAE cutoff) ----------
            n_good = 0
            # Ensure 'valid' is a numpy array to avoid the sum() TypeError
            valid_np = valid.detach().cpu().numpy() if hasattr(valid, "detach") else valid

            for i in idx1:
                # Use valid_np instead of valid
                n_good += np.sum(valid_np[i] & (chains == c2))
            for i in idx2:
                n_good += np.sum(valid_np[i] & (chains == c1))

            d0dom = calc_d0(n_good, chain_pair_type[c1][c2])
            ptm_d0dom = ptm_func_vec(pae_matrix, d0dom)

            vals_dom = []
            for i in idx1:
                mask = valid_np[i] & (chains == c2) # Use valid_np here too
                if mask.any():
                    vals_dom.append(ptm_d0dom[i, mask].mean())

            ipsae_d0dom_asym[c1][c2] = float(max(vals_dom) if vals_dom else 0.0)

            # ---------- d0res (per-residue) ----------
            vals_res = []
            for i in idx1:
                mask = valid_np[i] & (chains == c2) # And here
                if not mask.any():
                    continue

                d0_res = calc_d0(mask.sum(), chain_pair_type[c1][c2])
                ptm_local = ptm_func_vec(pae_matrix[i], d0_res)
                vals_res.append(ptm_local[mask].mean())

            ipsae_d0res_asym[c1][c2] = float(max(vals_res) if vals_res else 0.0)

    print("ipsae_d0res_asym: ", ipsae_d0res_asym)
    return {
        "ipsae_d0res_asym": ipsae_d0res_asym,
        "ipsae_d0chn_asym": ipsae_d0chn_asym,
        "ipsae_d0dom_asym": ipsae_d0dom_asym,
    }
