"""
ProteinHunter — TWO-PARATOPE (bispecific) dual-target design.  [OPTIONAL MODE]

Motivation (measured):
  A single binder can bind two unrelated targets in two ways —
    * SHARED paratope : the same binder face contacts both targets. Requires one
      surface to be chemically complementary to two unrelated surfaces at once —
      near-impossible, and honest folders (ESMFold2/AF3/Protenix) reject it.
    * TWO paratopes   : the binder presents a DIFFERENT patch to each target.
      A real bispecific geometry, and far more achievable.
  On our Boltz "hits" the binder-interface overlap (Jaccard of the two contact
  sets) anti-correlated with honest ESMFold2 iPTM (Pearson -0.55): shared-paratope
  designs scored 0.166, two-paratope 0.274. So we should STEER toward two paratopes.

This mode is a thin subclass of ProteinHunter_DualTarget that ONLY adds:
  1. interface-overlap measurement  (Jaccard of binder contacts vs A and vs B),
  2. overlap-aware selection        (carry forward + archive prefer low overlap),
  3. (optional) a per-residue surface bias on conflicting positions, via the
     existing LigandMPNN `--bias_AA_per_residue` flag — no LigandMPNN changes.

Nothing here touches the default dual pipeline: dual_target.py behaviour is
byte-identical unless you run THIS module.

    PYTHONPATH=$(pwd) python -m esmfold2_ph.dual_bispecific \
        --name AB_bispec --gpu_id 1 --start_mode apo \
        --target_a <SEQ_A> --target_b <SEQ_B> \
        --target_a3m_a <a3m> --target_a3m_b <a3m> \
        --num_designs 8 --max_iface_overlap 0.25 --iface_bias
"""

import json
import os
import tempfile

import numpy as np

from esmfold2_ph.dual_target import ProteinHunter_DualTarget, build_parser
from esmfold2_ph.model_utils import extract_result_metrics

# hydrophilic / surface-favouring residues used to bias conflict positions away
# from forming a second interface on the same face.
_SURFACE_AA = "DEKRNQSTH"


def _chain_atoms(model, chain_name):
    """Return (resid_1based_list, coords[N,3]) for all atoms of a chain."""
    resids, xyz = [], []
    ch = None
    for c in model:
        if c.name == chain_name:
            ch = c
            break
    if ch is None:
        return [], np.zeros((0, 3))
    for ri, res in enumerate(ch, start=1):
        for at in res:
            resids.append(ri)
            xyz.append([at.pos.x, at.pos.y, at.pos.z])
    return resids, np.asarray(xyz, dtype=float)


def binder_interface_residues(struct_path, binder_chain, target_chains, cut=5.0):
    """1-based binder residue indices with any atom within `cut` Å of any target atom."""
    import gemmi

    model = gemmi.read_structure(str(struct_path))[0]
    b_resids, b_xyz = _chain_atoms(model, binder_chain)
    if len(b_xyz) == 0:
        return set()
    t_xyz = np.concatenate(
        [_chain_atoms(model, tc)[1] for tc in target_chains if _chain_atoms(model, tc)[1].shape[0]]
        or [np.zeros((0, 3))]
    )
    if t_xyz.shape[0] == 0:
        return set()
    hit = set()
    b_resids = np.asarray(b_resids)
    # per-atom min distance to target, then collapse to residues
    for i in range(0, b_xyz.shape[0], 2048):
        chunk = b_xyz[i:i + 2048]
        d = np.linalg.norm(chunk[:, None, :] - t_xyz[None, :, :], axis=-1).min(axis=1)
        for j, close in enumerate(d < cut):
            if close:
                hit.add(int(b_resids[i + j]))
    return hit


def _non_binder_chain_names(struct_path, binder_chain):
    import gemmi
    model = gemmi.read_structure(str(struct_path))[0]
    return [c.name for c in model if c.name != binder_chain]


def tied_pdb_patches(tied_pdb, iface_cut=5.0):
    """Discover binder paratopes on a tied combined PDB (chains A,tgtA…,W,tgtB…):
    returns (patchA, patchB) = binder residues contacting target A (via chain A) and
    target B (via chain W). Shared by the ESMFold2/Protenix/AF3 bispecific paths."""
    import gemmi
    order = [c.name for c in gemmi.read_structure(str(tied_pdb))[0]]
    wi = order.index("W")
    pA = binder_interface_residues(tied_pdb, "A", order[1:wi], iface_cut)
    pB = binder_interface_residues(tied_pdb, "W", order[wi + 1:], iface_cut)
    return pA, pB


def buried_residues(struct_path, binder_chain, frac=0.4, radius=10.0):
    """The most BURIED (core / fold-determining) binder residues: top `frac` by number
    of Cβ neighbours within `radius` Å. Fixing these during dual design keeps the
    miniprotein fold rigid (its own 'framework') so it can't collapse into a different
    conformation against each target — while the surface (incl. the two paratopes)
    stays free to be redesigned. Returns 1-based residue indices."""
    import gemmi
    model = gemmi.read_structure(str(struct_path))[0]
    ch = next((c for c in model if c.name == binder_chain), None)
    if ch is None:
        return set()
    ids, xyz = [], []
    for ri, res in enumerate(ch, start=1):
        at = next((a for a in res if a.name == "CB"), None) or next((a for a in res if a.name == "CA"), None)
        if at is not None:
            ids.append(ri); xyz.append([at.pos.x, at.pos.y, at.pos.z])
    if not ids:
        return set()
    xyz = np.asarray(xyz)
    nbrs = (np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1) < radius).sum(axis=1) - 1
    order = np.argsort(-nbrs)  # most buried first
    ncore = int(round(frac * len(ids)))
    return {ids[i] for i in order[:ncore]}


def ca_distogram(struct_path, chain):
    """[L,L] matrix of CA-CA distances (Å) for `chain` — the fold restraint passed to
    ESMFold2 as distogram conditioning. Constraining a binder to its APO CA distogram
    in BOTH complexes forces it to keep one fold (fixes fold-collapse at the folding
    stage, where MPNN --fixed_residues cannot reach). Returns None if chain absent."""
    import gemmi
    model = gemmi.read_structure(str(struct_path))[0]
    ch = next((c for c in model if c.name == chain), None)
    if ch is None:
        return None
    ca = []
    for res in ch:
        a = next((at for at in res if at.name == "CA"), None)
        if a is not None:
            ca.append([a.pos.x, a.pos.y, a.pos.z])
    if not ca:
        return None
    ca = np.asarray(ca)
    return np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1).astype(np.float32)


def complex_overlap(pdb_a, pdb_b, iface_cut=5.0):
    """Jaccard overlap of the binder's interface residues between the two SEPARATE
    complexes (A·binder vs B·binder). 0 = disjoint two-paratope, high = shared face."""
    if not (pdb_a and pdb_b):
        return 0.0
    pA = binder_interface_residues(pdb_a, "A", _non_binder_chain_names(pdb_a, "A"), iface_cut)
    pB = binder_interface_residues(pdb_b, "A", _non_binder_chain_names(pdb_b, "A"), iface_cut)
    u = len(pA | pB)
    return (len(pA & pB) / u) if u else 0.0


def paratope_symmetry_weights(symmetry_residues, patchA, patchB, off=0.1):
    """Per-position tie weights that make each interface position optimise against
    ITS OWN target instead of the 1:1 average of both contexts (the two-paratope tie).

    For a tied group "A{i},W{i}" (A-copy sees target A, W-copy sees target B):
      * i contacts A only  -> (hi, lo)  : optimise this residue for target A
      * i contacts B only  -> (lo, hi)  : optimise this residue for target B
      * both / neither      -> (1.0, 1.0) : shared (conflict or scaffold core)
    The cognate:non-cognate weight ratio is 1:off, but each group is kept at a
    CONSTANT total (=2.0, matching the uniform 1.0,1.0 baseline). LigandMPNN sums
    `total_logits += w*logits` without normalising, so holding the total fixed means
    per-target weighting changes only WHICH context drives a position, not the
    sampling sharpness. The tie still forces one identical residue in both copies,
    so it stays ONE sequence. Weights are emitted in the SAME group order as
    `symmetry_residues` so they line up positionally in LigandMPNN.

    Magnitude (`off`): a clean paratope residue is a SPECIFIC interface residue in its
    cognate complex and just a generic soluble-surface residue in the other. Surface
    logits are peaked/confident and, left at 1:1, dominate and dilute the interface
    signal — so `off` should be small. An empirical off-sweep (non-cognate surface
    leakage at clean positions) drops 0.71->0.36 at off=0.2 and 0.71->0.29 at off=0.1,
    with ~nothing gained by 0.0 (which also removes the light "stay soluble in the other
    complex" safeguard). Hence default off=0.1: near-pure cognate routing, tiny safeguard."""
    hi = 2.0 / (1.0 + off)          # cognate context weight   (off=0.2 -> 1.667)
    lo = 2.0 * off / (1.0 + off)    # non-cognate context weight(off=0.2 -> 0.333); hi+lo == 2.0
    out = []
    for group in symmetry_residues.split("|"):
        first = group.split(",")[0]                       # e.g. "A34"
        idx = int("".join(ch for ch in first if ch.isdigit()))
        inA, inB = idx in patchA, idx in patchB
        if inA and not inB:
            wA, wW = hi, lo
        elif inB and not inA:
            wA, wW = lo, hi
        else:
            wA, wW = 1.0, 1.0
        out.append(f"{round(wA, 4)},{round(wW, 4)}")
    return "|".join(out)


class ProteinHunter_Bispecific(ProteinHunter_DualTarget):
    # ---------------------------------------------------- fold (+optional distogram)
    def _fold_vs(self, binder_seq, targets, out_cif, target_msas=None, binder_distogram=None):
        """Same as base, but optionally condition the binder chain (A) on a fixed CA
        distogram so its fold is held constant. Passthrough of everything else."""
        if binder_distogram is None:
            return super()._fold_vs(binder_seq, targets, out_cif, target_msas)
        chains = [[binder_seq, "A", "protein", {}]]
        cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
        for i, t in enumerate(targets):
            opts = {}
            if target_msas and i < len(target_msas) and target_msas[i]:
                opts["msa"] = target_msas[i]
            chains.append([t, cid[i], "protein", opts])
        result = self.folder.fold(chains, distogram_conditioning={"A": binder_distogram})
        self.folder.save(result, out_cif)
        m = extract_result_metrics(result, len(targets))
        return out_cif, m

    # ------------------------------------------------------------- scoring (+overlap)
    def _score_dual(self, binder_seq, run_dir, tag):
        # --fix_fold: fold binder APO once, then condition BOTH complexes on that apo
        # fold so the binder keeps ONE fold vs A and vs B (fixes fold-collapse at the
        # folding stage). This replaces the base's two independent folds.
        if getattr(self.args, "fix_fold", False):
            return self._score_dual_fixed_fold(binder_seq, run_dir, tag)
        sc = super()._score_dual(binder_seq, run_dir, tag)
        tgtA = _non_binder_chain_names(sc["cif_a"], "A")
        tgtB = _non_binder_chain_names(sc["cif_b"], "A")
        pA = binder_interface_residues(sc["cif_a"], "A", tgtA, self.args.iface_cut)
        pB = binder_interface_residues(sc["cif_b"], "A", tgtB, self.args.iface_cut)
        union = len(pA | pB)
        sc["iface_A"] = len(pA)
        sc["iface_B"] = len(pB)
        sc["patch_A"] = pA
        sc["patch_B"] = pB
        sc["overlap"] = (len(pA & pB) / union) if union else 0.0
        return sc

    def _score_dual_fixed_fold(self, binder_seq, run_dir, tag):
        """Fold binder apo → distogram; fold vs A and vs B BOTH conditioned on it."""
        from esmfold2_ph.model_utils import get_ca_and_sequence, kabsch_rmsd
        apo_cif, _ = self._fold_vs(binder_seq, [], f"{run_dir}/{tag}_apo.cif", None)  # binder alone
        disto = ca_distogram(apo_cif, "A")
        cif_a, ma = self._fold_vs(binder_seq, self.target_a, f"{run_dir}/{tag}_vsA.cif", self.msa_a3m_a, binder_distogram=disto)
        cif_b, mb = self._fold_vs(binder_seq, self.target_b, f"{run_dir}/{tag}_vsB.cif", self.msa_a3m_b, binder_distogram=disto)
        xa, _ = get_ca_and_sequence(cif_a, "A"); xb, _ = get_ca_and_sequence(cif_b, "A")
        rmsd = kabsch_rmsd(xa, xb)
        tgtA = _non_binder_chain_names(cif_a, "A"); tgtB = _non_binder_chain_names(cif_b, "A")
        pA = binder_interface_residues(cif_a, "A", tgtA, self.args.iface_cut)
        pB = binder_interface_residues(cif_b, "A", tgtB, self.args.iface_cut)
        union = len(pA | pB)
        return {
            "iptm_A": ma["iptm"] or 0.0, "iptm_B": mb["iptm"] or 0.0,
            "ipsae_A": ma["ipsae"] or 0.0, "ipsae_B": mb["ipsae"] or 0.0,
            "plddt_A": ma["plddt"] or 0.0, "plddt_B": mb["plddt"] or 0.0,
            "binder_rmsd": rmsd if rmsd is not None else 999.0,
            "cif_a": cif_a, "cif_b": cif_b,
            "min_iptm": min(ma["iptm"] or 0.0, mb["iptm"] or 0.0),
            "iface_A": len(pA), "iface_B": len(pB), "patch_A": pA, "patch_B": pB,
            "overlap": (len(pA & pB) / union) if union else 0.0,
        }

    # --------------------------------------------------- selection prefers two-paratope
    def _carry_key(self, sc):
        # reward binding both AND low interface overlap; RMSD as final tie-break.
        return (sc["min_iptm"] - self.args.overlap_lambda * sc.get("overlap", 0.0),
                -sc.get("overlap", 0.0), -sc["binder_rmsd"])

    # ------------------------------------------------------------ archive gate (+overlap)
    def _maybe_archive(self, run_id, cyc, si, seq, sc):
        if sc.get("overlap", 1.0) > self.args.max_iface_overlap:
            return  # reject shared-paratope designs; keep only two-paratope geometry
        super()._maybe_archive(run_id, cyc, si, seq, sc)
        print(f"       (bispecific: overlap={sc.get('overlap', 0):.2f} "
              f"ifaceA={sc.get('iface_A', 0)} ifaceB={sc.get('iface_B', 0)})")

    # ----------------------- per-target tie weights (+ optional surface bias on conflicts)
    def _tied_mpnn(self, combined_pdb, symmetry_residues, symmetry_weights, seed, temperature, num_samples):
        a = self.args
        if not (a.paratope_weights or a.iface_bias or getattr(a, "fix_core", False)):
            return super()._tied_mpnn(combined_pdb, symmetry_residues, symmetry_weights,
                                      seed, temperature, num_samples)

        # In the tied PDB: chain A = binder-copy vs A (targets before "W"),
        # chain W = binder-copy vs B (targets after "W").
        import gemmi
        order = [c.name for c in gemmi.read_structure(str(combined_pdb))[0]]
        w_idx = order.index("W")
        tgtA_chains = [c for c in order[1:w_idx]]          # between A and W
        tgtB_chains = [c for c in order[w_idx + 1:]]        # after W
        pA = binder_interface_residues(combined_pdb, "A", tgtA_chains, a.iface_cut)
        pB = binder_interface_residues(combined_pdb, "W", tgtB_chains, a.iface_cut)
        conflict = pA & pB  # positions trying to be an interface for BOTH → break them

        # (1) per-target tie weights: optimise each paratope residue for its own target
        if a.paratope_weights:
            symmetry_weights = paratope_symmetry_weights(symmetry_residues, pA, pB, a.offtarget_weight)
            print(f"    [bispecific] per-target tie weights: {len(pA - pB)} A-only, "
                  f"{len(pB - pA)} B-only, {len(conflict)} shared (off={a.offtarget_weight})")

        # (2) optional surface bias on conflict positions
        bias_path = None
        if a.iface_bias and conflict:
            bias = {}
            for i in sorted(conflict):
                surf = {aa: float(self.args.iface_bias_weight) for aa in _SURFACE_AA}
                bias[f"A{i}"] = surf            # discourage 2nd interface on either copy
                bias[f"W{i}"] = dict(surf)
            fd, bias_path = tempfile.mkstemp(suffix="_biasres.json", prefix="bispec_")
            with os.fdopen(fd, "w") as fh:
                json.dump(bias, fh)
            print(f"    [bispecific] {len(conflict)} conflict positions → surface-biased "
                  f"(w={self.args.iface_bias_weight})")

        extra = {
            "--temperature": temperature, "--batch_size": num_samples,
            "--symmetry_residues": symmetry_residues,
            "--symmetry_weights": symmetry_weights,
        }
        if bias_path:
            extra["--bias_AA_per_residue"] = bias_path

        # (3) rigid core: fix the buried fold-determining residues so the miniprotein
        # can't collapse into a different conformation vs A and vs B. Never fix a
        # paratope residue (those must stay free); core is buried so they're disjoint.
        if getattr(a, "fix_core", False):
            core = buried_residues(combined_pdb, "A", a.core_frac) - pA - pB
            if core:
                extra["--fixed_residues"] = " ".join(
                    [f"A{i}" for i in sorted(core)] + [f"W{i}" for i in sorted(core)])
                print(f"    [bispecific] fixing {len(core)} buried core residues "
                      f"(rigid miniprotein scaffold, core_frac={a.core_frac})")
        try:
            seqs, _ = self.designer.run(
                model_type="soluble_mpnn", pdb_path=combined_pdb, seed=seed,
                chains_to_design="A,W", omit_AA="C", temperature=temperature,
                num_samples=num_samples, extra_args=extra,
            )
        finally:
            if bias_path and os.path.exists(bias_path):
                os.remove(bias_path)
        return [s.split("/")[0].split(":")[0] for s in seqs]


def parse_args():
    p = build_parser()
    p.add_argument("--max_iface_overlap", default=0.25, type=float,
                   help="archive only designs whose binder A/B interface Jaccard overlap is <= this "
                        "(0=disjoint two-paratope, 1=fully shared). Steers toward real bispecific geometry.")
    p.add_argument("--overlap_lambda", default=0.5, type=float,
                   help="weight of the overlap penalty in the carry-forward selection score.")
    p.add_argument("--iface_cut", default=5.0, type=float, help="Å cutoff for a binder-residue interface contact.")
    p.add_argument("--paratope_weights", action="store_true", default=True,
                   help="per-target tie weights: optimise each paratope residue against its own target "
                        "(not the 1:1 average of both). The core two-paratope mechanism. On by default.")
    p.add_argument("--no_paratope_weights", dest="paratope_weights", action="store_false",
                   help="disable per-target tie weights (fall back to uniform 1:1 tie).")
    p.add_argument("--offtarget_weight", default=0.1, type=float,
                   help="tie weight given to the NON-cognate context of a paratope residue (0=ignore it "
                        "entirely, 1=equal average). Lower = more specialised paratopes.")
    p.add_argument("--iface_bias", action="store_true", default=False,
                   help="(experimental) surface-bias positions that contact BOTH targets, via "
                        "LigandMPNN --bias_AA_per_residue, to push the two paratopes apart.")
    p.add_argument("--iface_bias_weight", default=1.5, type=float, help="log-space bias added to surface AAs at conflict positions.")
    p.add_argument("--fix_core", action="store_true", default=False,
                   help="fix the buried core residues during dual design so the miniprotein fold stays "
                        "rigid (its own 'framework') and can't collapse between the two complexes. "
                        "Recommended for de-novo miniproteins — gives two-paratope geometry + fold rigidity.")
    p.add_argument("--core_frac", default=0.4, type=float,
                   help="fraction of the binder (most buried by Cβ neighbour count) to fix as rigid core.")
    p.add_argument("--fix_fold", action="store_true", default=False,
                   help="constrain the binder to keep ONE fold across both complexes via ESMFold2 distogram "
                        "conditioning (fold binder apo, then condition vs-A and vs-B folds on its apo CA "
                        "distogram). Fixes fold-collapse at the FOLDING stage. Adds 1 apo fold per candidate.")
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 40 + "\nBispecific (two-paratope) Dual-target Configuration:")
    for k, v in vars(args).items():
        print(f"{k:22}: {v}")
    print("=" * 40)
    ProteinHunter_Bispecific(args).run_pipeline()


if __name__ == "__main__":
    main()
