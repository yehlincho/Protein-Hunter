"""
Dual-target NANOBODY (VHH) CDR redesign — Boltz-only.

Design a single nanobody whose **CDR loops** are redesigned to bind **target A**
AND **target B** (two separate complexes), keeping the framework fixed. Combines:
  • antibody CDR machinery (ANARCI: extract CDRs, fix framework), and
  • dual multistate tied LigandMPNN (tie CDR positions across the A- and B-complex
    copies via --symmetry_residues; framework fixed in BOTH copies).

Flow (all Boltz, targets use mmseqs MSA):
  phase 1 : fold VHH vs A → MPNN redesign CDRs only (framework fixed) → optimize vs A
  bridge  : fold the VHH vs B
  phase 2 : merge A-complex + B-complex; tie CDR_i(chainA) ↔ CDR_i(chainW),
            fix framework in both; MPNN → one CDR set binding both; fold vs A and
            vs B; keep min(iptm_A,iptm_B) high AND binder_rmsd low.

    <boltz-env>/python -m esmfold2_ph.nanobody_dual --name nb_dual --gpu_id 0 \
        --vhh <VHH_SEQ> --target_a <SEQ_A> --target_b <SEQ_B> \
        --num_designs 8 --num_cycles 6 --switch_cycle 2 --binder_rmsd_max 3.0
"""

import argparse
import os
import re
import sys

from esmfold2_ph.dual_boltz import BoltzDualTarget
from esmfold2_ph.dual_target import ProteinHunter_DualTarget


class NanobodyDualTarget(BoltzDualTarget):
    def __init__(self, args):
        # ANARCI needs hmmscan on PATH even without env activation
        os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
        from utils.antibody_utils import extract_cdrs_from_antibody
        full, masked, cdr_seqs, cdr_pos = extract_cdrs_from_antibody(args.vhh)
        self.vhh_full = full
        self.vhh_masked = masked                      # CDRs = X
        self.cdr_pos_1b = sorted(p + 1 for p in cdr_pos)   # 1-based CDR positions
        self.framework_1b = [i + 1 for i in range(len(full)) if (i + 1) not in set(self.cdr_pos_1b)]
        print(f"[nanobody] VHH len {len(full)} | CDRs {cdr_seqs} | "
              f"{len(self.cdr_pos_1b)} CDR positions redesigned, {len(self.framework_1b)} framework fixed")
        super().__init__(args)

    # ---- CDR-only tie + framework fix over the merged A/W tied PDB ----
    def _cdr_tie(self):
        sym = "|".join(f"A{p},W{p}" for p in self.cdr_pos_1b)          # tie CDRs across copies
        w = "|".join("1.0,1.0" for _ in self.cdr_pos_1b)
        fixed = " ".join([f"A{p}" for p in self.framework_1b] + [f"W{p}" for p in self.framework_1b])
        return sym, w, fixed

    def _run_design(self, run_id):
        a = self.args
        run_dir = os.path.join(self.design_dir, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        rm = {"run_id": run_id}
        # seed = VHH with CDRs masked to X (Boltz hallucinates CDR loops onto the framework)
        seq = self.vhh_masked
        fixed_fw = " ".join(f"A{p}" for p in self.framework_1b)
        print(f"\n=== Nanobody-dual Run {run_id}: VHH len {len(seq)} (CDR redesign) ===")

        # Phase 1: optimize CDRs vs A (framework fixed)
        pdb_a, ma = self._fold_vs(seq, self.target_a, self.msa_a, f"{run_dir}/cyc0_vsA.pdb")
        iptmA = ma["iptm"]
        for cyc in range(a.switch_cycle):
            best = None
            for s in self._mpnn(pdb_a, "A", 111 + int(run_id) * 1000 + cyc,
                                extra={"--fixed_residues": fixed_fw}):
                s = s.split(":")[0].split("/")[0]
                if re.search(r"(.)\1{5}", s):
                    continue
                p, m = self._fold_vs(s, self.target_a, self.msa_a, f"{run_dir}/p1_c{cyc}.pdb")
                if best is None or m["iptm"] > best[1]:
                    best = (s, m["iptm"], p)
            if best:
                seq, iptmA, pdb_a = best
                print(f"  [phase1 CDR vsA] cycle {cyc+1}: iptm_A={iptmA:.3f}")
        rm["phase1_iptm_A"] = iptmA

        # Bridge: fold vs B
        pdb_b, _ = self._fold_vs(seq, self.target_b, self.msa_b, f"{run_dir}/bridge_vsB.pdb")
        print("  [bridge] folded vs B")

        # Phase 2: tied CDR dual (framework fixed in both copies)
        sym, w, fixed_both = self._cdr_tie()
        best_dual = None
        for cyc in range(a.switch_cycle, a.num_cycles):
            tied_pdb = f"{run_dir}/tied_c{cyc}.pdb"
            ProteinHunter_DualTarget._build_tied_pdb(pdb_a, pdb_b, tied_pdb)
            mseed = 111 + int(run_id) * 1000 + cyc
            w_use = w
            if getattr(a, "paratope_weights", False):
                from esmfold2_ph.dual_bispecific import tied_pdb_patches, paratope_symmetry_weights
                pA, pB = tied_pdb_patches(tied_pdb, getattr(a, "iface_cut", 5.0))
                w_use = paratope_symmetry_weights(sym, pA, pB, getattr(a, "offtarget_weight", 0.1))
                print(f"    [bispecific] per-target CDR weights: A-only={len(pA - pB)} B-only={len(pB - pA)} shared={len(pA & pB)}")
            extra = {"--symmetry_residues": sym, "--symmetry_weights": w_use, "--fixed_residues": fixed_both}
            raw = [s.split(":")[0].split("/")[0] for s in self._mpnn(tied_pdb, "A,W", mseed, extra=extra)]
            raw = [s for s in raw if not re.search(r"(.)\1{5}", s)]
            pool = []
            for si, s in enumerate(raw):
                sc = self._score_dual(s, run_dir, f"c{cyc}_s{si}")
                pool.append((s, sc))
                print(f"    cand {si}: iptm_A={sc['iptm_A']:.3f} iptm_B={sc['iptm_B']:.3f} "
                      f"min={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
                self._maybe_archive(run_id, cyc, si, s, sc)
            if not pool:
                continue
            s, sc = max(pool, key=lambda x: (x[1]["min_iptm"], -x[1]["binder_rmsd"]))
            seq, pdb_a, pdb_b = s, sc["pdb_a"], sc["pdb_b"]
            rm[f"cycle_{cyc+1}_iptm_A"] = sc["iptm_A"]; rm[f"cycle_{cyc+1}_iptm_B"] = sc["iptm_B"]
            rm[f"cycle_{cyc+1}_min_iptm"] = sc["min_iptm"]; rm[f"cycle_{cyc+1}_binder_rmsd"] = sc["binder_rmsd"]
            print(f"  [phase2 CDR dual] cycle {cyc+1} best -> min_iptm={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
            if best_dual is None or sc["min_iptm"] > best_dual["min_iptm"]:
                best_dual = {**sc, "seq": seq}
        rm["best_min_iptm"] = best_dual["min_iptm"] if best_dual else float("nan")
        rm["best_binder_rmsd"] = best_dual["binder_rmsd"] if best_dual else float("nan")
        rm["best_sequence"] = best_dual["seq"] if best_dual else None
        if getattr(a, "cleanup_intermediates", True):
            self._cleanup_run_intermediates(run_dir)
        return rm


def parse_args():
    p = argparse.ArgumentParser(description="Dual-target nanobody (VHH) CDR redesign — Boltz-only")
    p.add_argument("--name", default="nb_dual", type=str)
    p.add_argument("--gpu_id", default=0, type=int)
    p.add_argument("--vhh", required=True, type=str, help="parent VHH/nanobody sequence")
    p.add_argument("--paratope_weights", action="store_true", default=False)
    p.add_argument("--offtarget_weight", default=0.1, type=float)
    p.add_argument("--iface_cut", default=5.0, type=float)
    p.add_argument("--target_a", required=True, type=str)
    p.add_argument("--target_b", required=True, type=str)
    p.add_argument("--num_designs", default=8, type=int)
    p.add_argument("--num_cycles", default=6, type=int)
    p.add_argument("--switch_cycle", default=2, type=int)
    p.add_argument("--num_mpnn_samples", default=2, type=int)
    p.add_argument("--temperature", default=0.1, type=float)
    p.add_argument("--use_target_msa", action="store_true", default=True)
    p.add_argument("--no_target_msa", dest="use_target_msa", action="store_false")
    p.add_argument("--high_iptm_threshold", default=0.6, type=float)
    p.add_argument("--high_plddt_threshold", default=0.7, type=float)
    p.add_argument("--binder_rmsd_max", default=3.0, type=float)
    p.add_argument("--cleanup_intermediates", action="store_true", default=True)
    p.add_argument("--no_cleanup", dest="cleanup_intermediates", action="store_false")
    p.add_argument("--save_dir", default="", type=str)
    # unused-by-nanobody but referenced by BoltzDualTarget paths/argparse parity
    p.add_argument("--min_protein_length", default=0, type=int)
    p.add_argument("--max_protein_length", default=0, type=int)
    p.add_argument("--percent_X", default=100, type=int)
    p.add_argument("--exclude_P", action="store_true", default=False)
    p.add_argument("--first_target", default="A", choices=["A", "B"])
    p.add_argument("--start_mode", default="optimize_a", choices=["optimize_a", "apo"])
    p.add_argument("--select_by", default="min_iptm", choices=["min_iptm", "entropy"])
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 40 + "\nNanobody Dual-target Configuration:")
    for k, v in vars(args).items():
        vs = v if not (isinstance(v, str) and len(v) > 40) else v[:40] + "..."
        print(f"{k:22}: {vs}")
    print("=" * 40)
    NanobodyDualTarget(args).run_pipeline()


if __name__ == "__main__":
    main()
