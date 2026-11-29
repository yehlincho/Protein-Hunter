"""
Dual-target binder design with **Protenix** as the folder (cross-model test).

Protenix (ByteDance AF3 reproduction) has no in-process fold API we use here, so
each fold shells out to the `protenix predict` CLI (env on /ssd/yehlin), parses
the predicted mmCIF + confidence JSON (chain_pair_iptm, chain_plddt). Everything
else (tied LigandMPNN, RMSD, apo/nanobody logic) is the shared model-agnostic
machinery. Runs in the `proteinhunter` env (LigandMPNN + gemmi + ANARCI).

Folds are ~100 s each, so use small --num_designs / --num_cycles.

  python -m esmfold2_ph.protenix_dual --mode apo|nanobody --name ptx_apo \
     --target_a <A> --target_b <B> [--vhh <VHH>] --num_designs 2 --num_cycles 5
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from LigandMPNN.wrapper import LigandMPNNWrapper
from esmfold2_ph.dual_target import ProteinHunter_DualTarget
from esmfold2_ph.model_utils import (sample_seq, smart_split, cif_to_pdb, load_seed_fasta,
                                     get_ca_and_sequence, kabsch_rmsd)
from utils.unified_output import (create_output_directories, create_metrics_dict,
                                  save_to_csv, get_csv_path, generate_structure_filename)

PROTENIX_BIN = os.environ.get("PROTENIX_BIN", "/ssd/yehlin/envs/protenix/bin/protenix")
PROTENIX_HOME = os.environ.get("PROTENIX_HOME", "/ssd/yehlin/protenix_home")


class ProtenixDual:
    def __init__(self, args):
        self.args = args
        self.save_dir = args.save_dir or f"./results/boltz/multi-targets/{args.name}"
        self.design_dir = f"{self.save_dir}/0_protein_hunter_design"
        os.makedirs(self.design_dir, exist_ok=True)
        self.target_a = smart_split(args.target_a)
        self.target_b = smart_split(args.target_b)
        self.designer = LigandMPNNWrapper("./LigandMPNN/run.py", python=sys.executable, gpu_id=args.gpu_id)
        self._fold_i = 0
        # nanobody CDR bookkeeping
        if args.mode == "nanobody":
            os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
            from utils.antibody_utils import extract_cdrs_from_antibody
            full, masked, cdr_seqs, cdr_pos = extract_cdrs_from_antibody(args.vhh)
            self.vhh_masked = masked
            self.cdr_pos_1b = sorted(p + 1 for p in cdr_pos)
            self.framework_1b = [i + 1 for i in range(len(full)) if (i + 1) not in set(self.cdr_pos_1b)]
            print(f"[protenix-nanobody] VHH {len(full)}aa | {len(self.cdr_pos_1b)} CDR tied, {len(self.framework_1b)} fixed")
        print("✅ ProtenixDual initialized.")

    # ---------------------------------------------------------------- protenix fold
    def _fold_vs(self, binder, targets, out_prefix):
        """Fold binder(chain A) + targets via protenix CLI. Returns (pdb_path, {iptm,plddt})."""
        self._fold_i += 1
        seqs = [{"proteinChain": {"sequence": binder, "count": 1}}]
        for t in targets:
            seqs.append({"proteinChain": {"sequence": t, "count": 1}})
        name = f"f{self._fold_i}"
        wd = Path(out_prefix + "_ptx"); wd.mkdir(parents=True, exist_ok=True)
        jf = wd / f"{name}.json"
        json.dump([{"sequences": seqs, "name": name}], open(jf, "w"))
        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": str(self.args.gpu_id), "PROTENIX_HOME": PROTENIX_HOME,
                    "HF_HOME": f"{PROTENIX_HOME}/hf"})
        # use_msa true → mmseqs-search each chain: targets get real MSA; de-novo binder finds
        # ~no homologs (effectively single-seq, correct). Apo folds (no target) skip MSA.
        use_msa = "true" if (self.args.use_msa and targets) else "false"
        subprocess.run([PROTENIX_BIN, "predict", "--input", str(jf), "--out_dir", str(wd),
                        "--seeds", "1", "--sample", "1", "--use_msa", use_msa, "--use_default_params", "true",
                        "--step", str(self.args.step)], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        cif = list(wd.glob(f"{name}/seed_1/predictions/*sample_0.cif"))
        conf = list(wd.glob(f"{name}/seed_1/predictions/*summary_confidence*.json"))
        if not cif or not conf:
            return None, {"iptm": 0.0, "plddt": 0.0}
        d = json.load(open(conf[0]))
        cpi = d.get("chain_pair_iptm", [[0]])
        iptm = float(cpi[0][1]) if len(cpi) > 1 else float(d.get("iptm", 0.0))  # binder(0)-first target(1)
        plddt = float(d.get("chain_plddt", [d.get("plddt", 0)])[0])  # binder chain plddt (0..1)
        pdb = str(cif[0]).replace(".cif", ".pdb")
        cif_to_pdb(str(cif[0]), pdb)
        return pdb, {"iptm": iptm, "plddt": plddt}

    def _score_dual(self, binder, run_dir, tag):
        pa, ma = self._fold_vs(binder, self.target_a, f"{run_dir}/{tag}_A")
        pb, mb = self._fold_vs(binder, self.target_b, f"{run_dir}/{tag}_B")
        rmsd = 999.0
        if pa and pb:
            xa, _ = get_ca_and_sequence(pa, "A"); xb, _ = get_ca_and_sequence(pb, "A")
            r = kabsch_rmsd(xa, xb); rmsd = r if r is not None else 999.0
        ov = 0.0
        try:
            from esmfold2_ph.dual_bispecific import complex_overlap
            ov = complex_overlap(pa, pb, getattr(self.args, "iface_cut", 5.0))
        except Exception:
            ov = 0.0
        return {"iptm_A": ma["iptm"], "iptm_B": mb["iptm"], "plddt_A": ma["plddt"], "plddt_B": mb["plddt"],
                "binder_rmsd": rmsd, "pdb_a": pa, "pdb_b": pb, "min_iptm": min(ma["iptm"], mb["iptm"]), "overlap": ov}

    def _mpnn(self, pdb, chains, seed, extra=None):
        ea = {"--temperature": 0.1, "--batch_size": self.args.num_mpnn_samples}
        if extra:
            ea.update(extra)
        seqs, _ = self.designer.run(model_type="soluble_mpnn", pdb_path=pdb, seed=seed, chains_to_design=chains,
                                    omit_AA="C", temperature=0.1, num_samples=self.args.num_mpnn_samples, extra_args=ea)
        return [s.split(":")[0].split("/")[0] for s in seqs]

    # ---------------------------------------------------------------- design loop
    def _run_design(self, run_id):
        a = self.args
        run_dir = os.path.join(self.design_dir, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        rm = {"run_id": run_id}
        nano = (a.mode == "nanobody")

        if nano:
            seq = self.vhh_masked
            fixed_fw = " ".join(f"A{p}" for p in self.framework_1b)
            print(f"\n=== Protenix-{a.mode} Run {run_id}: VHH {len(seq)}aa ===")
            pdb_a, _ = self._fold_vs(seq, self.target_a, f"{run_dir}/cyc0_A")
            for cyc in range(a.switch_cycle):
                best = None
                for s in self._mpnn(pdb_a, "A", 111 + int(run_id) * 100 + cyc, extra={"--fixed_residues": fixed_fw}):
                    if re.search(r"(.)\1{5}", s):
                        continue
                    p, m = self._fold_vs(s, self.target_a, f"{run_dir}/p1_c{cyc}_A")
                    if p and (best is None or m["iptm"] > best[1]):
                        best = (s, m["iptm"], p)
                if best:
                    seq, pdb_a = best[0], best[2]
                    print(f"  [phase1 CDR vsA] cycle {cyc+1}: iptm_A={best[1]:.3f}")
        else:  # apo-first (de novo)
            _ws = load_seed_fasta(getattr(a, "init_seq_file", ""))
            seq = _ws[int(run_id) % len(_ws)] if _ws else sample_seq(np_randlen(a), "protein", exclude_P=False, frac_X=a.percent_X / 100)
            print(f"\n=== Protenix-{a.mode} Run {run_id}: binder {len(seq)}aa (apo-first) ===")
            apo_pdb, _ = self._fold_vs(seq, [], f"{run_dir}/apo0")
            for cyc in range(a.switch_cycle):
                best = None
                for s in self._mpnn(apo_pdb, "A", 111 + int(run_id) * 100 + cyc):
                    if re.search(r"(.)\1{5}", s):
                        continue
                    p, m = self._fold_vs(s, [], f"{run_dir}/apo_c{cyc}")
                    if p and (best is None or m["plddt"] > best[1]):
                        best = (s, m["plddt"], p)
                if best:
                    seq, apo_pdb = best[0], best[2]
                    print(f"  [apo] cycle {cyc+1}: apo pLDDT={best[1]:.3f}")
            pdb_a, _ = self._fold_vs(seq, self.target_a, f"{run_dir}/cyc0_A")

        pdb_b, _ = self._fold_vs(seq, self.target_b, f"{run_dir}/bridge_B")
        print("  [bridge] folded vs B")

        # tied dual
        if nano:
            sym = "|".join(f"A{p},W{p}" for p in self.cdr_pos_1b)
            w = "|".join("1.0,1.0" for _ in self.cdr_pos_1b)
            fixed_both = " ".join([f"A{p}" for p in self.framework_1b] + [f"W{p}" for p in self.framework_1b])
            extra = {"--symmetry_residues": sym, "--symmetry_weights": w, "--fixed_residues": fixed_both}
        best_dual = None
        for cyc in range(a.switch_cycle, a.num_cycles):
            tied = f"{run_dir}/tied_c{cyc}.pdb"
            if not (pdb_a and pdb_b):
                break
            ProteinHunter_DualTarget._build_tied_pdb(pdb_a, pdb_b, tied)
            L = len(get_ca_and_sequence(pdb_a, "A")[1])
            if not nano:
                sym = "|".join(f"A{i},W{i}" for i in range(1, L + 1)); w = "|".join("1.0,1.0" for _ in range(L))
                extra = {"--symmetry_residues": sym, "--symmetry_weights": w}
            # two-paratope: per-target tie weights (opt-in; default off preserves behavior)
            if getattr(a, "paratope_weights", False):
                from esmfold2_ph.dual_bispecific import tied_pdb_patches, paratope_symmetry_weights
                pA, pB = tied_pdb_patches(tied, getattr(a, "iface_cut", 5.0))
                extra = dict(extra)
                extra["--symmetry_weights"] = paratope_symmetry_weights(sym, pA, pB, getattr(a, "offtarget_weight", 0.2))
                print(f"    [bispecific] per-target weights: A-only={len(pA - pB)} B-only={len(pB - pA)} shared={len(pA & pB)}")
            pool = []
            for si, s in enumerate(self._mpnn(tied, "A,W", 111 + int(run_id) * 100 + cyc, extra=extra)):
                if re.search(r"(.)\1{5}", s):
                    continue
                sc = self._score_dual(s, run_dir, f"c{cyc}_s{si}")
                pool.append((s, sc))
                print(f"    cand {si}: iptm_A={sc['iptm_A']:.3f} iptm_B={sc['iptm_B']:.3f} min={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
                self._maybe_archive(run_id, cyc, si, s, sc)
            if not pool:
                continue
            s, sc = max(pool, key=lambda x: (x[1]["min_iptm"] - getattr(a, "overlap_lambda", 0.0) * x[1].get("overlap", 0.0),
                                             -x[1].get("overlap", 0.0), -x[1]["binder_rmsd"]))
            seq, pdb_a, pdb_b = s, sc["pdb_a"], sc["pdb_b"]
            print(f"  [phase2 dual] cycle {cyc+1} best -> min_iptm={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
            if best_dual is None or sc["min_iptm"] > best_dual["min_iptm"]:
                best_dual = {**sc, "seq": s}
        rm["best_min_iptm"] = best_dual["min_iptm"] if best_dual else float("nan")
        rm["best_binder_rmsd"] = best_dual["binder_rmsd"] if best_dual else float("nan")
        rm["best_sequence"] = best_dual["seq"] if best_dual else None
        return rm

    def _maybe_archive(self, run_id, cyc, si, seq, sc):
        a = self.args
        if sc.get("overlap", 0.0) > getattr(a, "max_iface_overlap", 1.0):
            return  # bispecific: reject shared-paratope designs (default 1.0 = no gate)
        if not (sc["min_iptm"] >= a.high_iptm_threshold and sc["binder_rmsd"] < a.binder_rmsd_max):
            return
        dirs = create_output_directories(self.save_dir)
        fn = generate_structure_filename(a.name, int(run_id), cyc + 1, si, seed=111,
                                         iptm=sc["min_iptm"], rmsd=sc["binder_rmsd"], extension="pdb")
        import shutil
        for tag, p in [("_vsA", sc["pdb_a"]), ("_vsB", sc["pdb_b"])]:
            if p:
                shutil.copy2(p, os.path.join(dirs["structure_dir"], fn.replace(".pdb", tag + ".pdb")))
        md = create_metrics_dict(jobname=a.name, run_id=int(run_id), cycle=cyc + 1, seed=111, mpnn_sample_idx=si,
                                 binder_seq=seq, target_seq=f"{a.target_a} || {a.target_b}", target_type="dual_protein",
                                 structure_path=os.path.join(dirs["structure_dir"], fn.replace(".pdb", "_vsA.pdb")),
                                 iptm=sc["min_iptm"], selection_metric="min_iptm", iptm_A=sc["iptm_A"], iptm_B=sc["iptm_B"],
                                 plddt_A=sc["plddt_A"], plddt_B=sc["plddt_B"], binder_rmsd=sc["binder_rmsd"])
        save_to_csv(md, get_csv_path(self.save_dir))
        print(f"    ✅ Dual-binder saved: {fn} (min_iptm {sc['min_iptm']:.3f}, rmsd {sc['binder_rmsd']:.2f})")

    def run_pipeline(self):
        import pandas as pd
        rows = [self._run_design(str(d)) for d in range(self.args.num_designs)]
        pd.DataFrame(rows).to_csv(os.path.join(self.save_dir, "summary_all_runs.csv"), index=False)
        print(f"\n✅ Summary saved to {self.save_dir}/summary_all_runs.csv")


def np_randlen(a):
    import random
    return random.randint(a.min_protein_length, a.max_protein_length)


def main():
    p = argparse.ArgumentParser(description="Dual-target design with Protenix folder")
    p.add_argument("--mode", default="apo", choices=["apo", "nanobody"])
    p.add_argument("--name", default="ptx_dual", type=str)
    p.add_argument("--gpu_id", default=0, type=int)
    p.add_argument("--target_a", required=True, type=str)
    p.add_argument("--target_b", required=True, type=str)
    p.add_argument("--vhh", default="", type=str, help="required for --mode nanobody")
    p.add_argument("--num_designs", default=2, type=int)
    p.add_argument("--num_cycles", default=5, type=int)
    p.add_argument("--switch_cycle", default=2, type=int)
    p.add_argument("--num_mpnn_samples", default=2, type=int)
    p.add_argument("--min_protein_length", default=60, type=int)
    p.add_argument("--max_protein_length", default=80, type=int)
    p.add_argument("--percent_X", default=90, type=int)
    p.add_argument("--step", default=200, type=int, help="protenix diffusion steps (lower=faster)")
    p.add_argument("--use_msa", action="store_true", default=True, help="mmseqs MSA for target chains (recommended)")
    p.add_argument("--no_msa", dest="use_msa", action="store_false")
    p.add_argument("--high_iptm_threshold", default=0.6, type=float)
    p.add_argument("--binder_rmsd_max", default=3.0, type=float)
    # two-paratope (bispecific) options — all default to preserve original dual behavior
    p.add_argument("--paratope_weights", action="store_true", default=False,
                   help="per-target tie weights (two-paratope mechanism). Off by default.")
    p.add_argument("--offtarget_weight", default=0.1, type=float)
    p.add_argument("--max_iface_overlap", default=1.0, type=float, help="archive gate on A/B interface overlap (1.0=off)")
    p.add_argument("--overlap_lambda", default=0.0, type=float, help="overlap penalty weight in selection (0=off)")
    p.add_argument("--iface_cut", default=5.0, type=float)
    p.add_argument("--init_seq_file", default="", type=str, help="FASTA warm-start seeds for apo-first")
    p.add_argument("--save_dir", default="", type=str)
    args = p.parse_args()
    if args.mode == "nanobody" and not args.vhh:
        raise SystemExit("--vhh required for --mode nanobody")
    print("=" * 40 + "\nProtenix Dual Config"); [print(f"{k:20}: {str(v)[:40]}") for k, v in vars(args).items()]
    ProtenixDual(args).run_pipeline()


if __name__ == "__main__":
    main()
