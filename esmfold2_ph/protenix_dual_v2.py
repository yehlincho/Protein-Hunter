"""
Dual-target two-paratope design with **Protenix v2** (in-process ProtenixFolder).

Reuses the full two-paratope + separation-fix machinery from dual_bispecific
(ProteinHunter_Bispecific) but swaps the folder to protenix_ph.ProtenixFolder —
the in-process, warm-weights, MSA-on implementation (much faster and stronger than
the old CLI-per-fold protenix_dual). Targets get a real mmseqs MSA (use_msa=True);
the de-novo binder stays single-sequence (stub_binder_msa).

    <protenix-env>/python -m esmfold2_ph.protenix_dual_v2 \
        --name ptxv2_dual --gpu_id 0 --start_mode apo --init_seq_file <seeds.fasta> \
        --target_a <A> --target_b <B> --num_designs 4 --paratope_weights
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esmfold2_ph.dual_bispecific import ProteinHunter_Bispecific
from esmfold2_ph.dual_target import build_parser
from esmfold2_ph.model_utils import smart_split
from LigandMPNN.wrapper import LigandMPNNWrapper
from protenix_ph.folding import ProtenixFolder


class ProtenixV2Bispecific(ProteinHunter_Bispecific):
    """Two-paratope dual design driven by Protenix v2 (in-process, MSA-on)."""

    def __init__(self, args):
        self.args = args
        self.device = f"cuda:{args.gpu_id}"
        self.save_dir = args.save_dir or f"./results/protenix/dual_{args.name}"
        self.design_dir = f"{self.save_dir}/0_protein_hunter_design"
        os.makedirs(self.design_dir, exist_ok=True)
        self.target_a = [s for s in smart_split(args.target_a)] if args.target_a else []
        self.target_b = [s for s in smart_split(args.target_b)] if args.target_b else []
        if not self.target_a or not self.target_b:
            raise ValueError("Both --target_a and --target_b are required.")

        self.folder = ProtenixFolder(gpu_id=args.gpu_id, step=getattr(args, "step", 200),
                                     use_msa=True, work_dir=f"{self.save_dir}/protenix_work",
                                     in_process=True, stub_binder_msa=True, full_data=True)
        self.folder.initialize()
        self.designer = LigandMPNNWrapper("./LigandMPNN/run.py", python=sys.executable, gpu_id=args.gpu_id)
        self.msa_a3m_a = [None] * len(self.target_a)
        self.msa_a3m_b = [None] * len(self.target_b)
        # Option A: harvest each TARGET's MSA ONCE (real mmseqs search), cache it, and
        # reuse for every design fold — with the de-novo binder stubbed single-seq — so
        # design folds issue ZERO remote MSA calls (the binder search alone costs ~640s).
        self._stub_dir = f"{self.save_dir}/msa_stub"
        self._tmsa = self._harvest_target_msas()
        # warm-start seeds
        self._init_seqs = None
        isf = getattr(args, "init_seq_file", "")
        if isf and os.path.exists(isf):
            seqs = [l.strip() for l in open(isf) if l.strip() and not l.startswith(">")]
            self._init_seqs = seqs or None
            print(f"  [warm-start] loaded {len(seqs)} init seeds from {isf}")
        print("✅ ProtenixV2Bispecific initialized (Protenix v2, MSA-on).")

    def _harvest_target_msas(self):
        """Fold each unique target ONCE (real MSA search) and harvest {seq -> msa_dir}."""
        tmsa = {}
        for t in list(self.target_a) + list(self.target_b):
            if t in tmsa:
                continue
            self.folder.precomputed_msa_dirs = {}  # allow the (one-time) real search
            res = self.folder.fold([[t, "A", "protein", {}]])
            harvested = ProtenixFolder.find_msa_dirs(self.folder.work_dir)
            if t in harvested:
                tmsa[t] = harvested[t]
                print(f"  [msa-cache] harvested target MSA (len {len(t)}) -> {harvested[t]}")
            else:
                print(f"  [msa-cache] ⚠️ could not harvest MSA for target len {len(t)} (will search live)")
        return tmsa

    def _fold_vs(self, binder_seq, targets, out_cif, target_msas=None, binder_distogram=None):
        """Fold binder (chain A, single-seq STUB) + targets (CACHED MSA) via Protenix v2 —
        zero remote MSA calls per design fold."""
        chains = [[binder_seq, "A", "protein", {}]]
        cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
        for i, t in enumerate(targets):
            chains.append([t, cid[i], "protein", {}])
        # per-fold precomputed MSA: binder (idx 0) = single-seq stub; targets (idx 1+) = cache
        pmd = {0: ProtenixFolder.write_single_seq_msa_dir(binder_seq, self._stub_dir)}
        for i, t in enumerate(targets):
            if t in self._tmsa:
                pmd[i + 1] = self._tmsa[t]
        self.folder.precomputed_msa_dirs = pmd
        result = self.folder.fold(chains)
        self.folder.save(result, out_cif)
        m = ProtenixFolder.extract_metrics(result, len(targets))
        return out_cif, m


def parse_args():
    p = build_parser()
    p.add_argument("--step", default=200, type=int, help="Protenix diffusion steps")
    p.add_argument("--max_iface_overlap", default=1.0, type=float)
    p.add_argument("--overlap_lambda", default=0.0, type=float)
    p.add_argument("--iface_cut", default=5.0, type=float)
    p.add_argument("--paratope_weights", action="store_true", default=True)
    p.add_argument("--no_paratope_weights", dest="paratope_weights", action="store_false")
    p.add_argument("--offtarget_weight", default=0.1, type=float)
    p.add_argument("--iface_bias", action="store_true", default=False)
    p.add_argument("--iface_bias_weight", default=1.5, type=float)
    p.add_argument("--fix_core", action="store_true", default=False)
    p.add_argument("--core_frac", default=0.4, type=float)
    p.add_argument("--fix_fold", action="store_true", default=False)
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 40 + "\nProtenix v2 Dual (two-paratope) Config:")
    for k, v in vars(args).items():
        print(f"{k:22}: {str(v)[:48]}")
    print("=" * 40)
    ProtenixV2Bispecific(args).run_pipeline()


if __name__ == "__main__":
    main()
