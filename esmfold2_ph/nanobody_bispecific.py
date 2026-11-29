"""
Nanobody TWO-PARATOPE (bispecific) dual-target CDR design — ESMFold2.  [OPTIONAL]

Combines two ideas we validated separately:
  * NANOBODY CDR redesign (esmfold2_ph/nanobody_dual_esm.py): a fixed VHH framework
    keeps the fold RIGID, so the binder cannot collapse into a different conformation
    against each target (the de-novo bispecific run failed with 12-20 A binder RMSD;
    a fixed framework makes RMSD ~ 0 by construction).
  * TWO-PARATOPE steering (esmfold2_ph/dual_bispecific.py): measure the binder-
    interface overlap, prefer low-overlap designs, and — the key mechanism — give
    each CDR position a PER-TARGET tie weight so it is optimised against its own
    target instead of the 1:1 average of both contexts.

Multiple inheritance: interface scoring / overlap-aware selection / archive gate
come from ProteinHunter_Bispecific; the CDR tie + framework-fixed design loop
come from NanobodyDualESM. Nothing here changes either parent's default behaviour.

    PYTHONPATH=$(pwd) python -m esmfold2_ph.nanobody_bispecific \
        --name nb_bispec --gpu_id 1 --vhh <VHH_SEQ> \
        --target_a <SEQ_A> --target_b <SEQ_B> \
        --target_a3m_a <a3m> --target_a3m_b <a3m> \
        --num_designs 8 --max_iface_overlap 0.25 --offtarget_weight 0.2
"""

import json
import os

from esmfold2_ph.dual_bispecific import (
    ProteinHunter_Bispecific, binder_interface_residues, paratope_symmetry_weights,
    _SURFACE_AA,
)
from esmfold2_ph.nanobody_dual_esm import NanobodyDualESM, build_parser as nb_build_parser


class NanobodyBispecificESM(ProteinHunter_Bispecific, NanobodyDualESM):
    """MRO: NanobodyBispecificESM -> ProteinHunter_Bispecific -> NanobodyDualESM
    -> ProteinHunter_DualTarget. So __init__ / _run_design / _cdr_tie come from the
    nanobody parent, while _score_dual / _carry_key / _maybe_archive (overlap-aware)
    come from the bispecific parent."""

    def _cdr_tied_extra_args(self, sym, w, fixed_both, tied_pdb=None):
        # start from the plain nanobody tied+fixed args (NanobodyDualESM)
        extra = super()._cdr_tied_extra_args(sym, w, fixed_both, tied_pdb)
        if tied_pdb is None:
            return extra
        a = self.args
        import gemmi
        order = [c.name for c in gemmi.read_structure(str(tied_pdb))[0]]
        w_idx = order.index("W")
        pA = binder_interface_residues(tied_pdb, "A", order[1:w_idx], a.iface_cut)
        pB = binder_interface_residues(tied_pdb, "W", order[w_idx + 1:], a.iface_cut)
        conflict = pA & pB
        extra = dict(extra)

        # (1) per-target tie weights over the CDR groups (the two-paratope mechanism)
        if getattr(a, "paratope_weights", True):
            extra["--symmetry_weights"] = paratope_symmetry_weights(sym, pA, pB, a.offtarget_weight)
            print(f"    [nb-bispecific] per-target CDR weights: {len(pA - pB)} A-only, "
                  f"{len(pB - pA)} B-only, {len(conflict)} shared (off={a.offtarget_weight})")

        # (2) optional surface bias on CDR positions contacting BOTH targets
        if getattr(a, "iface_bias", False) and conflict:
            bias = {}
            for i in sorted(conflict):
                surf = {aa: float(a.iface_bias_weight) for aa in _SURFACE_AA}
                bias[f"A{i}"] = surf
                bias[f"W{i}"] = dict(surf)
            bpath = os.path.join(os.path.dirname(tied_pdb),
                                 f"biasres_{os.path.basename(tied_pdb)}.json")
            with open(bpath, "w") as fh:
                json.dump(bias, fh)
            extra["--bias_AA_per_residue"] = bpath
            print(f"    [nb-bispecific] {len(conflict)} conflict CDR positions surface-biased")
        return extra


def parse_args():
    p = nb_build_parser()
    p.add_argument("--max_iface_overlap", default=0.25, type=float,
                   help="archive only designs with binder A/B interface Jaccard overlap <= this.")
    p.add_argument("--overlap_lambda", default=0.5, type=float,
                   help="weight of the overlap penalty in carry-forward selection.")
    p.add_argument("--iface_cut", default=5.0, type=float, help="Å cutoff for an interface contact.")
    p.add_argument("--paratope_weights", action="store_true", default=True,
                   help="per-target tie weights on CDR positions (two-paratope mechanism). On by default.")
    p.add_argument("--no_paratope_weights", dest="paratope_weights", action="store_false",
                   help="disable per-target tie weights (uniform 1:1 tie).")
    p.add_argument("--offtarget_weight", default=0.1, type=float,
                   help="tie weight for the non-cognate context of a CDR paratope residue (0..1).")
    p.add_argument("--iface_bias", action="store_true", default=False,
                   help="(experimental) also surface-bias CDR positions contacting BOTH targets.")
    p.add_argument("--iface_bias_weight", default=1.5, type=float, help="bias added to surface AAs at conflict CDR positions.")
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 40 + "\nNanobody Bispecific (two-paratope) Configuration:")
    for k, v in vars(args).items():
        print(f"{k:22}: {str(v)[:48]}")
    print("=" * 40)
    NanobodyBispecificESM(args).run_pipeline()


if __name__ == "__main__":
    main()
