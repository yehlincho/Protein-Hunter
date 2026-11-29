"""
Dual-target (multispecific) binder design — **Boltz-only** variant.

Runs the ENTIRE dual loop (phase-1 optimize-vs-A, bridge, phase-2 tied dual) in
Boltz-2, so there is no cross-model handoff (avoids the Boltz→ESMFold2 score
collapse seen in the hybrid). Runs in the Boltz env (`proteinhunter`).

Targets get a real **mmseqs MSA** (binder stays single-sequence, correct for de
novo). Selection is identical to the ESMFold2 pipeline: keep designs where
min(iptm_A, iptm_B) is high AND the binder folds within `--binder_rmsd_max` Å
across the A- and B-states (same fold in both = real dual binder).

⚠️ Boltz iPTM is optimistic (docks weak binders high) — treat min_iptm as a
ranking signal and CONFIRM final hits with af3.

    <boltz-env>/python -m esmfold2_ph.dual_boltz \
        --name AB_dual_boltz --gpu_id 0 --target_a <SEQ_A> --target_b <SEQ_B> \
        --num_designs 8 --num_cycles 6 --switch_cycle 2 --binder_rmsd_max 3.0
"""

import argparse
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "boltz_ph"))

from esmfold2_ph.dual_target import ProteinHunter_DualTarget  # reuse _build_tied_pdb (static)
from esmfold2_ph.model_utils import sample_seq, smart_split, get_ca_and_sequence, kabsch_rmsd, load_seed_fasta
from LigandMPNN.wrapper import LigandMPNNWrapper
from utils.unified_output import (create_output_directories, create_metrics_dict,
                                  save_to_csv, get_csv_path, generate_structure_filename)


class BoltzDualTarget:
    def __init__(self, args):
        self.args = args
        self.device = f"cuda:{args.gpu_id}"
        self.save_dir = args.save_dir or f"./results/esmfold2/dualboltz_{args.name}"
        self.design_dir = f"{self.save_dir}/0_protein_hunter_design"
        os.makedirs(self.design_dir, exist_ok=True)
        ta, tb = smart_split(args.target_a), smart_split(args.target_b)
        # Q4: --first_target B optimizes B first (swap roles). "A" = whichever is optimized in phase 1.
        if getattr(args, "first_target", "A") == "B":
            ta, tb = tb, ta
            print("  [order] first_target=B → phase-1 optimizes the B sequence (roles swapped)")
        self.target_a, self.target_b = ta, tb

        from boltz_ph.model_utils import get_boltz_model, load_canonicals, process_msa
        self._process_msa = process_msa
        self.ccd_path = Path("~/.boltz/mols").expanduser()
        self.ccd_lib = load_canonicals(str(self.ccd_path))
        self.model = get_boltz_model(
            checkpoint=str(Path("~/.boltz/boltz2_conf.ckpt").expanduser()),
            predict_args={"recycling_steps": 3, "sampling_steps": 200, "diffusion_samples": 1,
                          "write_confidence_summary": True, "write_full_pae": False,
                          "write_full_pde": False, "max_parallel_samples": 1},
            device=self.device, model_version="boltz2", no_potentials=True, grad_enabled=False)
        self.designer = LigandMPNNWrapper("./LigandMPNN/run.py", python=sys.executable, gpu_id=args.gpu_id)

        # Pre-compute target MSAs (mmseqs) once — binder stays single-seq.
        self.msa_a, self.msa_b = self._prepare_target_msas()
        print("✅ BoltzDualTarget initialized (targets use mmseqs MSA).")

    def _prepare_target_msas(self):
        if not self.args.use_target_msa:
            return ["empty"] * len(self.target_a), ["empty"] * len(self.target_b)
        msa_dir = Path(self.design_dir) / "target_msa"
        msa_dir.mkdir(parents=True, exist_ok=True)
        a, b = [], []
        for i, s in enumerate(self.target_a):
            print(f"  [msa] target A chain {i} (len {len(s)})..."); a.append(str(self._process_msa(f"A{i}", s, msa_dir)))
        for i, s in enumerate(self.target_b):
            print(f"  [msa] target B chain {i} (len {len(s)})..."); b.append(str(self._process_msa(f"B{i}", s, msa_dir)))
        return a, b

    # ---------------------------------------------------------------- boltz fold
    def _fold_vs(self, binder, targets, target_msas, out_pdb):
        from boltz_ph.model_utils import run_prediction, save_pdb
        cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
        seqs = [{"protein": {"id": ["A"], "sequence": binder, "msa": "empty"}}]
        for i, (t, m) in enumerate(zip(targets, target_msas)):
            seqs.append({"protein": {"id": [cid[i]], "sequence": t, "msa": m}})
        out, struct, _ = run_prediction({"sequences": seqs}, "A", boltz_model=self.model,
                                        ccd_lib=self.ccd_lib, ccd_path=self.ccd_path, device=self.device,
                                        boltz_model_version="boltz2")
        save_pdb(struct, out["coords"], out["plddt"].detach().cpu().numpy()[0], out_pdb)
        pcm = out["pair_chains_iptm"]
        iptm = float(np.max([max(float(pcm[0][i]), float(pcm[i][0])) for i in range(1, len(pcm))])) if len(pcm) > 1 else 0.0
        plddt = float(out.get("complex_plddt", __import__("torch").tensor([0.0])).detach().cpu().numpy()[0])
        import torch; del out; torch.cuda.empty_cache()
        return out_pdb, {"iptm": iptm, "plddt": plddt}

    def _score_dual(self, binder, run_dir, tag):
        pdb_a, ma = self._fold_vs(binder, self.target_a, self.msa_a, f"{run_dir}/{tag}_vsA.pdb")
        pdb_b, mb = self._fold_vs(binder, self.target_b, self.msa_b, f"{run_dir}/{tag}_vsB.pdb")
        xyz_a, _ = get_ca_and_sequence(pdb_a, "A")
        xyz_b, _ = get_ca_and_sequence(pdb_b, "A")
        rmsd = kabsch_rmsd(xyz_a, xyz_b)
        return {"iptm_A": ma["iptm"], "iptm_B": mb["iptm"], "plddt_A": ma["plddt"], "plddt_B": mb["plddt"],
                "binder_rmsd": rmsd if rmsd is not None else 999.0, "pdb_a": pdb_a, "pdb_b": pdb_b,
                "min_iptm": min(ma["iptm"], mb["iptm"])}

    def _mpnn(self, pdb, chains, seed, extra=None):
        ea = {"--temperature": self.args.temperature, "--batch_size": self.args.num_mpnn_samples}
        if extra:
            ea.update(extra)
        seqs, _ = self.designer.run(model_type="soluble_mpnn", pdb_path=pdb, seed=seed, chains_to_design=chains,
                                    omit_AA="C", temperature=self.args.temperature,
                                    num_samples=self.args.num_mpnn_samples, extra_args=ea)
        return seqs

    def _seq_perplexity(self, pdb, chains, seed, sampled_seqs, extra=None):
        """Q2: per-sampled-sequence pseudo-perplexity from LigandMPNN marginal log-probs.
        Lower = the MPNN is more confident in that sequence. Used for --select_by entropy."""
        try:
            import numpy as _np
            ea = {"--temperature": self.args.temperature, "--batch_size": 1}
            if extra:
                ea.update(extra)
            S, probs = self.designer.run(model_type="soluble_mpnn", pdb_path=pdb, seed=seed,
                                         chains_to_design=chains, omit_AA="C", temperature=self.args.temperature,
                                         return_logits=True, extra_args=ea)
            probs = probs.numpy() if hasattr(probs, "numpy") else _np.asarray(probs)  # [L_total,21]
            from LigandMPNN.wrapper import _designed_positions_from_pdb, _MPNN_ALPHABET
            mask = _designed_positions_from_pdb(pdb, chains)
            didx = [i for i, m in enumerate(mask) if m]
            aa2i = {a: i for i, a in enumerate(_MPNN_ALPHABET)}
            out = []
            for s in sampled_seqs:
                n = min(len(s), len(didx))
                nll = []
                for k in range(n):
                    ai = aa2i.get(s[k])
                    if ai is not None:
                        p = float(probs[didx[k], ai])
                        nll.append(-_np.log(max(p, 1e-9)))
                out.append(float(_np.mean(nll)) if nll else 99.0)
            return out
        except Exception as e:
            print(f"    ⚠️  perplexity calc failed ({e}); falling back to uniform")
            return [1.0] * len(sampled_seqs)

    @staticmethod
    def _cleanup_run_intermediates(run_dir):
        """Delete per-cycle candidate PDBs to conserve disk (keep tied_/bridge/cyc0 refs minimal)."""
        import glob
        for pat in ("c*_s*_vsA.pdb", "c*_s*_vsB.pdb", "p1_c*.pdb"):
            for f in glob.glob(os.path.join(run_dir, pat)):
                try:
                    os.remove(f)
                except OSError:
                    pass

    # ---------------------------------------------------------------- design loop
    def _run_design(self, run_id):
        a = self.args
        run_dir = os.path.join(self.design_dir, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        rm = {"run_id": run_id}
        L = random.randint(a.min_protein_length, a.max_protein_length)
        _ws = load_seed_fasta(getattr(a, "init_seq_file", ""))
        seq = _ws[int(run_id) % len(_ws)] if _ws else sample_seq(L, "protein", exclude_P=a.exclude_P, frac_X=a.percent_X / 100)
        print(f"\n=== Boltz-dual Run {run_id}: binder len {L} ===")

        if a.start_mode == "apo":
            # Q5: skip A-optimization. Design an apo monomer (fold binder ALONE → MPNN → refine),
            # then immediately predict vs A and vs B and go straight to tied dual.
            apo_pdb, _ = self._fold_vs(seq, [], [], f"{run_dir}/apo0.pdb")  # binder alone
            for cyc in range(a.switch_cycle):
                best = None
                for s in self._mpnn(apo_pdb, "A", 111 + int(run_id) * 1000 + cyc):
                    s = s.split(":")[0].split("/")[0]
                    if re.search(r"(.)\1{5}", s):
                        continue
                    p, m = self._fold_vs(s, [], [], f"{run_dir}/apo_c{cyc}.pdb")
                    if best is None or m["plddt"] > best[1]:   # apo has no iptm → select by fold confidence
                        best = (s, m["plddt"], p)
                if best:
                    seq = best[0]
                    print(f"  [apo] cycle {cyc+1}: apo pLDDT={best[1]:.3f}")
            rm["phase1_iptm_A"] = 0.0
            pdb_a, _ = self._fold_vs(seq, self.target_a, self.msa_a, f"{run_dir}/cyc0_vsA.pdb")
        else:
            # Phase 1: optimize vs A (boltz)
            pdb_a, ma = self._fold_vs(seq, self.target_a, self.msa_a, f"{run_dir}/cyc0_vsA.pdb")
            iptmA = ma["iptm"]
            for cyc in range(a.switch_cycle):
                best = None
                for s in self._mpnn(pdb_a, "A", 111 + int(run_id) * 1000 + cyc):
                    s = s.split(":")[0].split("/")[0]
                    if re.search(r"(.)\1{5}", s):
                        continue
                    p, m = self._fold_vs(s, self.target_a, self.msa_a, f"{run_dir}/p1_c{cyc}.pdb")
                    if best is None or m["iptm"] > best[1]:
                        best = (s, m["iptm"], p)
                if best is None:
                    continue
                seq, iptmA, pdb_a = best
                print(f"  [phase1 vsA] cycle {cyc+1}: iptm_A={iptmA:.3f}")
            rm["phase1_iptm_A"] = iptmA

        # Bridge: fold vs B
        pdb_b, _ = self._fold_vs(seq, self.target_b, self.msa_b, f"{run_dir}/bridge_vsB.pdb")
        print("  [bridge] folded vs B")

        # Phase 2: tied dual (boltz)
        best_dual = None
        for cyc in range(a.switch_cycle, a.num_cycles):
            tied_pdb = f"{run_dir}/tied_c{cyc}.pdb"
            sym, w, _ = ProteinHunter_DualTarget._build_tied_pdb(pdb_a, pdb_b, tied_pdb)
            mseed = 111 + int(run_id) * 1000 + cyc
            # two-paratope per-target weights (opt-in; default off preserves behavior)
            if getattr(a, "paratope_weights", False):
                from esmfold2_ph.dual_bispecific import tied_pdb_patches, paratope_symmetry_weights
                pA, pB = tied_pdb_patches(tied_pdb, getattr(a, "iface_cut", 5.0))
                w = paratope_symmetry_weights(sym, pA, pB, getattr(a, "offtarget_weight", 0.1))
                print(f"    [bispecific] per-target weights: A-only={len(pA - pB)} B-only={len(pB - pA)} shared={len(pA & pB)}")
            extra = {"--symmetry_residues": sym, "--symmetry_weights": w}
            raw = [s.split(":")[0].split("/")[0] for s in self._mpnn(tied_pdb, "A,W", mseed, extra=extra)]
            raw = [s for s in raw if not re.search(r"(.)\1{5}", s)]
            ppl = self._seq_perplexity(tied_pdb, "A,W", mseed, raw, extra=extra) if a.select_by == "entropy" else [None] * len(raw)
            pool = []
            for si, s in enumerate(raw):
                sc = self._score_dual(s, run_dir, f"c{cyc}_s{si}")
                sc["perplexity"] = ppl[si]
                pool.append((s, sc))
                pstr = f" ppl={ppl[si]:.3f}" if ppl[si] is not None else ""
                print(f"    cand {si}: iptm_A={sc['iptm_A']:.3f} iptm_B={sc['iptm_B']:.3f} "
                      f"min={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}{pstr}")
                self._maybe_archive(run_id, cyc, si, s, sc)
            if not pool:
                continue
            # Q2: carry-forward selection — by MPNN entropy (lowest perplexity) or by best min_iptm
            if a.select_by == "entropy":
                s, sc = min(pool, key=lambda x: (x[1]["perplexity"] if x[1]["perplexity"] is not None else 99.0))
            else:
                s, sc = max(pool, key=lambda x: (x[1]["min_iptm"], -x[1]["binder_rmsd"]))
            seq, pdb_a, pdb_b = s, sc["pdb_a"], sc["pdb_b"]
            rm[f"cycle_{cyc+1}_iptm_A"] = sc["iptm_A"]; rm[f"cycle_{cyc+1}_iptm_B"] = sc["iptm_B"]
            rm[f"cycle_{cyc+1}_min_iptm"] = sc["min_iptm"]; rm[f"cycle_{cyc+1}_binder_rmsd"] = sc["binder_rmsd"]
            print(f"  [phase2 dual] cycle {cyc+1} best -> min_iptm={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
            if best_dual is None or sc["min_iptm"] > best_dual["min_iptm"]:
                best_dual = {**sc, "seq": seq}
        rm["best_min_iptm"] = best_dual["min_iptm"] if best_dual else float("nan")
        rm["best_binder_rmsd"] = best_dual["binder_rmsd"] if best_dual else float("nan")
        rm["best_sequence"] = best_dual["seq"] if best_dual else None
        if getattr(a, "cleanup_intermediates", True):
            self._cleanup_run_intermediates(run_dir)  # conserve disk; hits already in high_quality_structures
        return rm

    def _maybe_archive(self, run_id, cyc, si, seq, sc):
        a = self.args
        if not (sc["min_iptm"] >= a.high_iptm_threshold and sc["binder_rmsd"] < a.binder_rmsd_max
                and sc["plddt_A"] > a.high_plddt_threshold and sc["plddt_B"] > a.high_plddt_threshold):
            return
        dirs = create_output_directories(self.save_dir)
        fname = generate_structure_filename(a.name, int(run_id), cyc + 1, si, seed=111,
                                            iptm=sc["min_iptm"], rmsd=sc["binder_rmsd"], extension="pdb")
        import shutil
        shutil.copy2(sc["pdb_a"], os.path.join(dirs["structure_dir"], fname.replace(".pdb", "_vsA.pdb")))
        shutil.copy2(sc["pdb_b"], os.path.join(dirs["structure_dir"], fname.replace(".pdb", "_vsB.pdb")))
        md = create_metrics_dict(jobname=a.name, run_id=int(run_id), cycle=cyc + 1, seed=111, mpnn_sample_idx=si,
                                 binder_seq=seq, target_seq=f"{a.target_a} || {a.target_b}", target_type="dual_protein",
                                 structure_path=os.path.join(dirs["structure_dir"], fname.replace(".pdb", "_vsA.pdb")),
                                 iptm=sc["min_iptm"], complex_plddt=sc["plddt_A"], selection_metric="min_iptm",
                                 iptm_A=sc["iptm_A"], iptm_B=sc["iptm_B"], plddt_A=sc["plddt_A"],
                                 plddt_B=sc["plddt_B"], binder_rmsd=sc["binder_rmsd"])
        save_to_csv(md, get_csv_path(self.save_dir))
        print(f"    ✅ Dual-binder saved: {fname} (min_iptm {sc['min_iptm']:.3f}, rmsd {sc['binder_rmsd']:.2f})")

    def run_pipeline(self):
        import pandas as pd
        rows = [self._run_design(str(d)) for d in range(self.args.num_designs)]
        pd.DataFrame(rows).to_csv(os.path.join(self.save_dir, "summary_all_runs.csv"), index=False)
        print(f"\n✅ Summary saved to {self.save_dir}/summary_all_runs.csv")


def parse_args():
    p = argparse.ArgumentParser(description="Dual-target binder design — Boltz-only")
    p.add_argument("--name", default="dual", type=str)
    p.add_argument("--gpu_id", default=0, type=int)
    p.add_argument("--target_a", required=True, type=str)
    p.add_argument("--target_b", required=True, type=str)
    p.add_argument("--num_designs", default=8, type=int)
    p.add_argument("--num_cycles", default=6, type=int)
    p.add_argument("--switch_cycle", default=2, type=int, help="cycles vs A before dual")
    p.add_argument("--num_mpnn_samples", default=2, type=int)
    p.add_argument("--min_protein_length", default=60, type=int)
    p.add_argument("--max_protein_length", default=80, type=int)
    p.add_argument("--percent_X", default=90, type=int)
    p.add_argument("--exclude_P", action="store_true", default=False)
    p.add_argument("--temperature", default=0.1, type=float)
    p.add_argument("--use_target_msa", action="store_true", default=True, help="mmseqs MSA for targets (default on)")
    p.add_argument("--no_target_msa", dest="use_target_msa", action="store_false")
    p.add_argument("--high_iptm_threshold", default=0.6, type=float)
    p.add_argument("--high_plddt_threshold", default=0.7, type=float)
    p.add_argument("--binder_rmsd_max", default=3.0, type=float)
    p.add_argument("--save_dir", default="", type=str)
    # two-paratope (bispecific) — default off preserves original behavior
    p.add_argument("--paratope_weights", action="store_true", default=False,
                   help="per-target tie weights (two-paratope mechanism). Off by default.")
    p.add_argument("--offtarget_weight", default=0.1, type=float)
    p.add_argument("--iface_cut", default=5.0, type=float)
    p.add_argument("--init_seq_file", default="", type=str, help="FASTA warm-start seeds for apo-first")
    # experiment knobs
    p.add_argument("--first_target", default="A", choices=["A", "B"],
                   help="Q4: which target to optimize in phase 1 (B = swap order)")
    p.add_argument("--start_mode", default="optimize_a", choices=["optimize_a", "apo"],
                   help="Q5: 'apo' skips phase-1-vs-A — design an apo monomer, then go straight to tied dual")
    p.add_argument("--select_by", default="min_iptm", choices=["min_iptm", "entropy"],
                   help="Q2: phase-2 carry-forward selection — best folded min_iptm, or lowest MPNN perplexity")
    p.add_argument("--cleanup_intermediates", action="store_true", default=True,
                   help="delete per-cycle candidate PDBs after each run to conserve disk (hits kept)")
    p.add_argument("--no_cleanup", dest="cleanup_intermediates", action="store_false")
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 40 + "\nBoltz Dual-target Configuration:")
    for k, v in vars(args).items():
        print(f"{k:22}: {v}")
    print("=" * 40)
    BoltzDualTarget(args).run_pipeline()


if __name__ == "__main__":
    main()
