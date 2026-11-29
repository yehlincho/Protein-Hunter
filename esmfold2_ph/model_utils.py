"""
Model / sequence utilities for the ESMFold2 design pipeline.

Mirrors the reusable helpers in boltz_ph/model_utils.py (percent_X sequence
init, LigandMPNN wrapping, ipSAE, apo RMSD) but works off ESMFold2's
`MolecularComplexResult` and mmCIF output instead of Boltz tensors. Kept free of
Boltz/prody/pyrosetta imports so it runs in the lean `esmfold2` conda env.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Sequence initialisation (structure hallucination seed)
# ---------------------------------------------------------------------------
def sample_seq(length: int, seq_type: str = "protein", exclude_P: bool = True,
               frac_X: float = 0.0) -> str:
    """Random sequence of `length`, with a `frac_X` fraction masked to X/N.

    The masked ('X') positions are what ESMFold2 hallucinates a fold for and
    LigandMPNN subsequently designs — identical semantics to boltz_ph.
    """
    if seq_type in ("protein", "antibody"):
        aas = "ACDEFGHIKLMNQRSTVWY" + ("" if exclude_P else "P")
        num_x = round(length * frac_X)
        seq_list = ["X"] * num_x + random.choices(aas, k=length - num_x)
        random.shuffle(seq_list)
        return "".join(seq_list)
    nas = "ACGT" if seq_type == "dna" else "AUCG"
    num_n = round(length * frac_X)
    seq_list = ["N"] * num_n + random.choices(nas, k=length - num_n)
    random.shuffle(seq_list)
    return "".join(seq_list)


def smart_split(s: str) -> List[str]:
    if not s:
        return []
    if "," in s:
        return [x.strip() for x in s.split(",") if x.strip()]
    if ":" in s:
        return [x.strip() for x in s.split(":") if x.strip()]
    return [x.strip() for x in s.split() if x.strip()]


# ---------------------------------------------------------------------------
# Structure I/O (gemmi — no prody dependency)
# ---------------------------------------------------------------------------
def cif_to_pdb(cif_path: str, pdb_path: str) -> str:
    """Convert an ESMFold2 mmCIF to PDB so LigandMPNN (PDB parser) can read it."""
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    Path(pdb_path).parent.mkdir(parents=True, exist_ok=True)
    st.write_pdb(str(pdb_path))
    return str(pdb_path)


def get_ca_and_sequence(structure_path: str, chain_id: str = "A") -> Tuple[np.ndarray, str]:
    """Return (CA coords [N,3], one-letter sequence) for one chain via gemmi."""
    import gemmi

    st = gemmi.read_structure(str(structure_path))
    coords, seq = [], []
    for model in st:
        for chain in model:
            if chain.name != chain_id:
                continue
            for res in chain:
                ca = res.find_atom("CA", "*")
                if ca is not None:
                    coords.append([ca.pos.x, ca.pos.y, ca.pos.z])
                    info = gemmi.find_tabulated_residue(res.name)
                    seq.append(info.one_letter_code.upper() if info else "X")
        break
    return np.array(coords, dtype=float), "".join(seq)


def bfactor_mean_for_chain(cif_path: str, chain_id: str = "A") -> Optional[float]:
    """Mean CA B-factor (pLDDT proxy) for one chain."""
    try:
        import gemmi

        st = gemmi.read_structure(str(cif_path))
        vals = [
            atom.b_iso
            for model in st for chain in model if chain.name == chain_id
            for res in chain for atom in res if atom.name == "CA"
        ]
        return float(np.mean(vals)) if vals else None
    except Exception:
        return None


def interface_plddt(cif_path: str, binder_chain: str = "A",
                    cutoff: float = 5.0) -> Optional[float]:
    """Interface pLDDT: mean per-residue pLDDT over binder residues in contact with any
    partner chain (any heavy atom within `cutoff` A).

    Computed from the structure's B-factor column, so it is defined **identically for
    every backend** (boltz reports its own `complex_iplddt` from the model; this gives
    the same quantity for models that do not, and is directly comparable across the
    5x5 matrix). Returns None if no interface residue is found.

    Scale: normalised to 0-1 (predictors that write 0-100 B-factors are divided down),
    matching the ProteinHunter-wide convention.
    """
    try:
        import gemmi
    except ImportError:
        return None
    try:
        st = gemmi.read_structure(str(cif_path))
        st.setup_entities()
        st.remove_hydrogens()
        model = st[0]
        chains = [ch.name for ch in model]
        if binder_chain not in chains or len(chains) < 2:
            return None

        # partner heavy-atom coordinates
        partner = np.array([[a.pos.x, a.pos.y, a.pos.z]
                            for ch in model if ch.name != binder_chain
                            for res in ch for a in res], dtype=float)
        if partner.size == 0:
            return None

        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(partner)
        except ImportError:
            tree = None

        vals = []
        for ch in model:
            if ch.name != binder_chain:
                continue
            for res in ch:
                atoms = list(res)
                if not atoms:
                    continue
                xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in atoms], dtype=float)
                if tree is not None:
                    touching = len(tree.query_ball_point(xyz, r=cutoff, return_length=True).nonzero()[0]) > 0
                else:
                    d2 = ((xyz[:, None, :] - partner[None, :, :]) ** 2).sum(-1)
                    touching = bool((d2 <= cutoff * cutoff).any())
                if touching:
                    vals.append(float(np.mean([a.b_iso for a in atoms])))
        if not vals:
            return None
        v = float(np.mean(vals))
        return v / 100.0 if v > 1.0 else v
    except Exception:
        return None


def kabsch_rmsd(P: Optional[np.ndarray], Q: Optional[np.ndarray]) -> Optional[float]:
    """Minimum CA RMSD between two equal-length coord sets (Kabsch)."""
    if P is None or Q is None or len(P) != len(Q) or len(P) == 0:
        return None
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=1))))


def binder_binds_contacts(cif_path: str, binder_chain: str, target_chain: str,
                          contact_residues, cutoff: float = 10.0) -> bool:
    """True if >=2 target contact residues have a binder CA within `cutoff` Å."""
    if isinstance(contact_residues, str):
        if not contact_residues.strip():
            return True
        contact_residues = [int(x) for x in contact_residues.split(",") if x.strip()]
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    model = st[0]

    def cas(chain_id):
        out = {}
        if chain_id in [c.name for c in model]:
            for res in model[chain_id]:
                ca = res.find_atom("CA", "*")
                if ca is not None:
                    out[res.seqid.num] = np.array([ca.pos.x, ca.pos.y, ca.pos.z])
        return out

    b = list(cas(binder_chain).values())
    t = cas(target_chain)
    if not b or not t:
        return False
    b = np.array(b)
    contacted = sum(
        1 for rn in contact_residues if rn in t and np.min(np.linalg.norm(b - t[rn], axis=1)) < cutoff
    )
    return contacted >= 2


# ---------------------------------------------------------------------------
# LigandMPNN / NAMPNN redesign
# ---------------------------------------------------------------------------
def nampnn_to_upper(seqs: List[str], binder_type: str) -> List[str]:
    """Translate NAMPNN's lowercase output into the canonical nucleotide alphabet.

    NAMPNN emits DNA as 'acgt' and RNA as 'bdhuy' (and concatenates chains with
    '/'), so the raw strings must be mapped before they are fed back to a folding
    model. Same translation as af3_ph/designer.py and of3_ph/designer.py.
    """
    if binder_type == "dna":
        return [s.translate(str.maketrans("acgtx", "ACGTN")) for s in seqs]
    if binder_type == "rna":
        return [s.split("/")[0].translate(str.maketrans("bdhuy", "ACGUN")) for s in seqs]
    return seqs


def fix_unknown_nucleotides(pdb_file: str) -> str:
    """Rename unknown-nucleotide residues (N / DN) to a canonical base in place.

    The percent_X seed masks bases to 'N', so the folded structure carries N / DN
    residues that NAMPNN's PDB parser cannot handle. Mirrors af3_ph/designer.py.
    """
    with open(pdb_file) as f:
        lines = f.readlines()
    with open(pdb_file, "w") as f:
        for line in lines:
            if line.startswith(("ATOM", "HETATM")):
                resname = line[17:20].strip()
                if resname == "N":        # unknown ribonucleotide
                    line = line[:17] + "  A" + line[20:]
                elif resname == "DN":     # unknown deoxyribonucleotide
                    line = line[:17] + " DA" + line[20:]
            f.write(line)
    return pdb_file


def design_sequence(designer, model_type, pdb_file, chains_to_design="A",
                    omit_AA="C", bias_AA="", temperature=0.1, fixed_residues="",
                    num_samples=1, seed=111, binder_type="protein"):
    """Run LigandMPNN/SolubleMPNN (or NAMPNN) and return designed sequences."""
    if binder_type in ("dna", "rna"):
        # NAMPNN works in the nucleotide alphabet, so the protein-side knobs must
        # NOT be forwarded: omit_AA="C" would omit cytosine, bias "A:x" would bias
        # adenine, and NAMPNNWrapper already puts --temperature/--batch_size on its
        # own command line. Call it exactly like of3_ph/designer.py does.
        seqs, _ = designer.run(
            model_type=model_type,
            pdb_path=fix_unknown_nucleotides(pdb_file),
            seed=seed,
            chains_to_design=chains_to_design,
            temperature=temperature,
            num_samples=num_samples,
        )
        return nampnn_to_upper(seqs, binder_type), None

    seqs, _ = designer.run(
        model_type=model_type,
        pdb_path=pdb_file,
        seed=seed,
        chains_to_design=chains_to_design,
        bias_AA=bias_AA,
        omit_AA=omit_AA,
        num_samples=num_samples,
        extra_args={
            "--temperature": temperature,
            "--batch_size": num_samples,
            "--fixed_residues": fixed_residues,
        },
    )
    return seqs, None


# ---------------------------------------------------------------------------
# Metrics from ESMFold2 MolecularComplexResult
# ---------------------------------------------------------------------------
def _to_float(x) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x.item()) if hasattr(x, "item") and getattr(x, "ndim", 0) == 0 else float(x)
    except Exception:
        try:
            return float(x)
        except Exception:
            return None


def _np(x):
    if x is None:
        return None
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def ipSAE(*, num_tokens, asym_ids, full_pae, pae_cutoff: float = 10):
    """Interface predicted Structural Alignment Error (min/max/mean matrices)."""
    if full_pae.ndim == 2:
        full_pae = full_pae[np.newaxis, ...]
    full_pae = full_pae[:, :num_tokens, :num_tokens]
    asym_ids = asym_ids[:num_tokens]
    uniq = np.unique(asym_ids)
    nC, nS = len(uniq), full_pae.shape[0]
    ipsae = np.zeros((nS, nC, nC))

    def d0(L):
        return (1.24 * np.cbrt(L - 15) - 1.8).clip(min=1)

    for i, a1 in enumerate(uniq):
        sub = full_pae[:, asym_ids == a1, :]
        for j, a2 in enumerate(uniq):
            ss = sub[:, :, asym_ids == a2]
            m = ss < pae_cutoff
            L = (np.sum(m, -1) > 0).sum(1) + (np.sum(m, -2) > 0).sum(1)
            tmp = 1.0 / (1.0 + (ss / d0(L)[:, None, None]) ** 2)
            numer = (tmp * m).sum(-1)
            counts = m.sum(-1)
            res = np.divide(numer, counts, out=np.zeros_like(numer, float), where=counts > 0)
            ipsae[:, i, j] = np.max(res, axis=-1)

    ipsae_min = np.minimum(ipsae, np.transpose(ipsae, (0, 2, 1)))
    ipsae_max = np.maximum(ipsae, np.transpose(ipsae, (0, 2, 1)))
    ipsae_mean = 0.5 * (ipsae + np.transpose(ipsae, (0, 2, 1)))
    return ipsae_min, ipsae_max, ipsae_mean


def binder_iptm_from_pair_chains(pair_chains_iptm, binder_idx: int = 0) -> Optional[float]:
    """Binder-specific iPTM: best cross-chain pair involving the binder chain."""
    m = _np(pair_chains_iptm)
    if m is None:
        return None
    m = np.squeeze(m)
    if m.ndim != 2 or m.shape[-1] < 2:
        return None
    vals = [max(float(m[binder_idx][i]), float(m[i][binder_idx]))
            for i in range(m.shape[-1]) if i != binder_idx]
    return float(np.max(vals)) if vals else None


def extract_result_metrics(result, num_target_chains: int) -> Dict[str, Optional[float]]:
    """Pull iptm(binder)/iptm_global/ptm/plddt/ipsae from a MolecularComplexResult."""
    plddt = _np(getattr(result, "plddt", None))
    plddt_mean = float(np.mean(plddt)) if plddt is not None else None
    iptm_global = _to_float(getattr(result, "iptm", None))
    ptm = _to_float(getattr(result, "ptm", None))

    iptm = binder_iptm_from_pair_chains(getattr(result, "pair_chains_iptm", None), 0)
    if iptm is None:
        iptm = iptm_global

    out = {
        "plddt": plddt_mean, "ptm": ptm, "iptm": iptm, "iptm_global": iptm_global,
        "ipsae": None, "ipsae_min": None, "ipsae_max": None, "ipsae_mean": None,
    }

    # ipSAE from PAE + per-token chain ids (entity_id), if available
    pae = _np(getattr(result, "pae", None))
    asym = _np(getattr(result, "entity_id", None))
    if asym is None:
        asym = _np(getattr(getattr(result, "complex", None), "chain_id", None))
    if pae is not None and asym is not None and num_target_chains >= 1:
        try:
            asym = np.squeeze(asym).astype(int)
            n = min(len(asym), pae.shape[-1])
            i_min, i_max, i_mean = ipSAE(num_tokens=n, asym_ids=asym, full_pae=pae)
            uniq = np.unique(asym[:n])
            if len(uniq) > 1:
                mins = [float(i_min[0, 0, k]) for k in range(1, len(uniq))]
                maxs = [float(i_max[0, 0, k]) for k in range(1, len(uniq))]
                means = [float(i_mean[0, 0, k]) for k in range(1, len(uniq))]
                out["ipsae"] = float(np.max(mins)) if mins else None
                out["ipsae_min"] = out["ipsae"]
                out["ipsae_max"] = float(np.max(maxs)) if maxs else None
                out["ipsae_mean"] = float(np.max(means)) if means else None
        except Exception as e:
            print(f"  ⚠️  ipSAE calc failed: {e}")

    return out


def load_seed_fasta(path):
    """Load warm-start seed sequences from a FASTA (foldable seeds, e.g. Boltz binders).
    Returns list[str] or None. Used to warm-start apo-first design instead of random-X."""
    import os as _os
    if not path or not _os.path.exists(path):
        return None
    seqs = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith(">"):
            seqs.append(line)
    return seqs or None


def plot_run_metrics(run_save_dir: str, name: str, run_id, num_cycles: int,
                     run_metrics: dict) -> Optional[str]:
    """Per-run metrics across design cycles — iPTM / pLDDT / ipLDDT / alanine.

    Same four panels and the same `<name>_run_<id>_design_cycle_results.png` filename as
    boltz_ph.model_utils.plot_run_metrics, so a protenix or esmfold2 run is directly
    comparable with the boltz plots. Lives here rather than being imported from boltz_ph
    because that module pulls in the `boltz` package, which is absent from the protenix env.

    Returns the written path, or None if plotting was unavailable.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    def _val(i, suffix):
        v = run_metrics.get(f"cycle_{i}_{suffix}")
        try:
            v = float(v)
        except (TypeError, ValueError):
            return float("nan")
        return v

    cycles = list(range(num_cycles + 1))
    ala = [_val(i, "alanine") for i in cycles]
    ala_max = max([a for a in ala if a == a], default=0) + 2
    panels = [("iPTM", [_val(i, "iptm") for i in cycles], 0, 1, "{:.3f}"),
              ("pLDDT", [_val(i, "plddt") for i in cycles], 0, 1, "{:.3f}"),
              ("ipLDDT", [_val(i, "iplddt") for i in cycles], 0, 1, "{:.3f}"),
              ("Alanine Count", ala, 0, ala_max, "{:.0f}")]
    colors = ["#9B59B6", "#E94560", "#FF7F11", "#2ECC71"]

    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (label, values, ymin, ymax, fmt), color in zip(axs, panels, colors):
        idx = [i for i, y in enumerate(values) if y == y]
        ax.plot([cycles[i] for i in idx], [values[i] for i in idx], "o-", color=color,
                linewidth=2, markersize=6, markerfacecolor="white", markeredgewidth=2)
        ax.set(xlabel="Design Iteration", ylabel=label,
               title=f"{label} (Run {run_id})", xticks=cycles, ylim=(ymin, ymax))
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        for x, y in zip(cycles, values):
            if y == y:
                ax.annotate(fmt.format(y), (x, y), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=9)
    plt.tight_layout()
    out = os.path.join(run_save_dir, f"{name}_run_{run_id}_design_cycle_results.png")
    plt.savefig(out, dpi=300)
    plt.close(fig)
    return out
