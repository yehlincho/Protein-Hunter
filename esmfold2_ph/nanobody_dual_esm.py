"""
Dual-target NANOBODY CDR redesign — ESMFold2 variant (cross-model test of Q6).

Same method as esmfold2_ph/nanobody_dual.py (Boltz) but folds with ESMFold2:
fixed VHH framework, tie only CDR positions across the A- and B-complex copies,
redesign CDRs to bind both targets. Runs in the `esmfold2` env.

    PYTHONPATH=$(pwd) python -m esmfold2_ph.nanobody_dual_esm --name nb_esm --gpu_id 0 \
        --vhh <VHH> --target_a <SEQ_A> --target_b <SEQ_B> \
        --target_a3m_a <a3m> --target_a3m_b <a3m> --num_designs 6
"""

import argparse
import os
import re
import sys

from esmfold2_ph.dual_target import ProteinHunter_DualTarget
from esmfold2_ph.model_utils import cif_to_pdb


class NanobodyDualESM(ProteinHunter_DualTarget):
    def __init__(self, args):
        os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
        from utils.antibody_utils import extract_cdrs_from_antibody
        full, masked, cdr_seqs, cdr_pos = extract_cdrs_from_antibody(args.vhh)
        self.vhh_masked = masked
        self.cdr_pos_1b = sorted(p + 1 for p in cdr_pos)
        self.framework_1b = [i + 1 for i in range(len(full)) if (i + 1) not in set(self.cdr_pos_1b)]
        print(f"[nanobody-esm] VHH {len(full)}aa | CDRs {cdr_seqs} | {len(self.cdr_pos_1b)} tied, {len(self.framework_1b)} fixed")
        super().__init__(args)

    def _cdr_tie(self):
        sym = "|".join(f"A{p},W{p}" for p in self.cdr_pos_1b)
        w = "|".join("1.0,1.0" for _ in self.cdr_pos_1b)
        fixed = " ".join([f"A{p}" for p in self.framework_1b] + [f"W{p}" for p in self.framework_1b])
        return sym, w, fixed

    def _cdr_tied_extra_args(self, sym, w, fixed_both, tied_pdb=None):
        """Extra CLI args for the tied CDR MPNN call. Seam so a subclass (bispecific)
        can inject a per-residue bias; default is the plain tied + fixed-framework args."""
        return {"--temperature": self.args.temperature, "--batch_size": self.args.num_mpnn_samples,
                "--symmetry_residues": sym, "--symmetry_weights": w,
                "--fixed_residues": fixed_both}

    def _run_design(self, run_id, phase1=None):
        a = self.args
        run_dir = os.path.join(self.design_dir, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        rm = {"run_id": run_id}
        seq = self.vhh_masked                          # CDRs = X
        fixed_fw = " ".join(f"A{p}" for p in self.framework_1b)
        print(f"\n=== Nanobody-dual-ESM Run {run_id}: VHH {len(seq)}aa (CDR redesign) ===")

        # Phase 1: optimize CDRs vs A (framework fixed)
        cif_a, m = self._fold_vs(seq, self.target_a, f"{run_dir}/cyc0_vsA.cif", self.msa_a3m_a)
        pdb_a = cif_to_pdb(cif_a, cif_a.replace(".cif", ".pdb"))
        iptmA = m["iptm"] or 0.0
        for cyc in range(a.switch_cycle):
            seed = 111 + int(run_id) * 1000 + cyc
            seqs, _ = self.designer.run(model_type="soluble_mpnn", pdb_path=pdb_a, seed=seed,
                                        chains_to_design="A", omit_AA="C", temperature=a.temperature,
                                        num_samples=a.num_mpnn_samples,
                                        extra_args={"--temperature": a.temperature, "--batch_size": a.num_mpnn_samples,
                                                    "--fixed_residues": fixed_fw})
            best = None
            for s in seqs:
                s = s.split("/")[0].split(":")[0]
                if re.search(r"(.)\1{5}", s):
                    continue
                c, mm = self._fold_vs(s, self.target_a, f"{run_dir}/p1_c{cyc}.cif", self.msa_a3m_a)
                if best is None or (mm["iptm"] or 0) > best[1]:
                    best = (s, mm["iptm"] or 0, c)
            if best:
                seq, iptmA, cif_a = best
                pdb_a = cif_to_pdb(cif_a, cif_a.replace(".cif", ".pdb"))
                print(f"  [phase1 CDR vsA] cycle {cyc+1}: iptm_A={iptmA:.3f}")
        rm["phase1_iptm_A"] = iptmA

        cif_b, _ = self._fold_vs(seq, self.target_b, f"{run_dir}/bridge_vsB.cif", self.msa_a3m_b)
        print("  [bridge] folded vs B")

        # Phase 2: tied CDR dual (framework fixed in both copies)
        sym, w, fixed_both = self._cdr_tie()
        best_dual = None
        for cyc in range(a.switch_cycle, a.num_cycles):
            tied_pdb = f"{run_dir}/tied_c{cyc}.pdb"
            self._build_tied_pdb(cif_a, cif_b, tied_pdb)
            seed = 111 + int(run_id) * 1000 + cyc
            seqs, _ = self.designer.run(model_type="soluble_mpnn", pdb_path=tied_pdb, seed=seed,
                                        chains_to_design="A,W", omit_AA="C", temperature=a.temperature,
                                        num_samples=a.num_mpnn_samples,
                                        extra_args=self._cdr_tied_extra_args(sym, w, fixed_both, tied_pdb))
            pool = []
            for si, s in enumerate([x.split("/")[0].split(":")[0] for x in seqs]):
                if re.search(r"(.)\1{5}", s):
                    continue
                sc = self._score_dual(s, run_dir, f"c{cyc}_s{si}")
                pool.append((s, sc))
                print(f"    cand {si}: iptm_A={sc['iptm_A']:.3f} iptm_B={sc['iptm_B']:.3f} "
                      f"min={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
                self._maybe_archive(run_id, cyc, si, s, sc)
            if not pool:
                continue
            s, sc = max(pool, key=lambda x: self._carry_key(x[1]))
            cif_a, cif_b = sc["cif_a"], sc["cif_b"]
            rm[f"cycle_{cyc+1}_min_iptm"] = sc["min_iptm"]; rm[f"cycle_{cyc+1}_binder_rmsd"] = sc["binder_rmsd"]
            print(f"  [phase2 CDR dual] cycle {cyc+1} best -> min_iptm={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
            if best_dual is None or sc["min_iptm"] > best_dual["min_iptm"]:
                best_dual = {**sc, "seq": s}
        rm["best_min_iptm"] = best_dual["min_iptm"] if best_dual else float("nan")
        rm["best_binder_rmsd"] = best_dual["binder_rmsd"] if best_dual else float("nan")
        rm["best_sequence"] = best_dual["seq"] if best_dual else None
        return rm


def build_parser():
    p = argparse.ArgumentParser(description="Dual-target nanobody CDR redesign — ESMFold2")
    p.add_argument("--name", default="nb_esm", type=str)
    p.add_argument("--gpu_id", default=0, type=int)
    p.add_argument("--vhh", required=True, type=str)
    p.add_argument("--target_a", required=True, type=str)
    p.add_argument("--target_b", required=True, type=str)
    p.add_argument("--target_a3m_a", default="", type=str)
    p.add_argument("--target_a3m_b", default="", type=str)
    p.add_argument("--num_designs", default=6, type=int)
    p.add_argument("--num_cycles", default=7, type=int)
    p.add_argument("--switch_cycle", default=3, type=int)
    p.add_argument("--num_mpnn_samples", default=2, type=int)
    p.add_argument("--temperature", default=0.1, type=float)
    p.add_argument("--high_iptm_threshold", default=0.6, type=float)
    p.add_argument("--high_plddt_threshold", default=0.7, type=float)
    p.add_argument("--binder_rmsd_max", default=3.0, type=float)
    p.add_argument("--model_id", default="biohub/ESMFold2", type=str)
    p.add_argument("--num_loops", default=20, type=int)
    p.add_argument("--num_sampling_steps", default=100, type=int)
    p.add_argument("--esmfold_seed", default=0, type=int)
    p.add_argument("--save_dir", default="", type=str)
    # parity args referenced by base
    p.add_argument("--min_protein_length", default=0, type=int)
    p.add_argument("--max_protein_length", default=0, type=int)
    p.add_argument("--percent_X", default=100, type=int)
    p.add_argument("--exclude_P", action="store_true", default=False)
    p.add_argument("--phase1_folder", default="esmfold2", type=str)
    p.add_argument("--start_mode", default="optimize_a", type=str)
    return p


def main():
    args = build_parser().parse_args()
    print("=" * 40 + "\nNanobody Dual-ESM Config"); [print(f"{k:20}: {str(v)[:40]}") for k, v in vars(args).items()]
    NanobodyDualESM(args).run_pipeline()


if __name__ == "__main__":
    main()
