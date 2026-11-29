"""
Dual-target binder design with **AlphaFold3** as the folder (cross-model test).

AF3 folds in-process (ModelRunner loaded once — much faster than Protenix's
CLI-per-fold). Targets get their MSA via cached a3m (--target_a3m_a/_b); the
de-novo binder stays single-sequence. Supports apo-first and nanobody CDR dual.
Runs in the `af3` env; LigandMPNN runs on CPU (JAX holds the GPU).

  <af3-env>/python -m esmfold2_ph.af3_dual --mode apo|nanobody --name af3_apo \
     --target_a <A> --target_b <B> [--vhh VHH] --target_a3m_a <a3m> --target_a3m_b <a3m>
"""

import argparse
import json
import os
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import alphafold3.cpp  # noqa: F401  (must import before other af3 imports)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from LigandMPNN.wrapper import LigandMPNNWrapper
from esmfold2_ph.dual_target import ProteinHunter_DualTarget
from esmfold2_ph.model_utils import (sample_seq, smart_split, get_ca_and_sequence, kabsch_rmsd, load_seed_fasta)
from utils.unified_output import (create_output_directories, create_metrics_dict,
                                  save_to_csv, get_csv_path, generate_structure_filename)


class AF3Dual:
    def __init__(self, args):
        self.args = args
        self.save_dir = args.save_dir or f"./results/boltz/multi-targets/{args.name}"
        self.design_dir = f"{self.save_dir}/0_protein_hunter_design"
        os.makedirs(self.design_dir, exist_ok=True)
        self.target_a = smart_split(args.target_a)
        self.target_b = smart_split(args.target_b)
        self.a3m_a = self._read(args.target_a3m_a, len(self.target_a))
        self.a3m_b = self._read(args.target_a3m_b, len(self.target_b))
        self._fi = 0

        import jax
        from af3_ph.pipeline import make_model_config, ModelRunner
        from alphafold3.data import pipeline
        self._pipeline = pipeline
        gpu = jax.devices("gpu")[0]
        from pathlib import Path as _P
        self.predictor = ModelRunner(config=make_model_config(
            flash_attention_implementation="xla", num_diffusion_samples=1,
            num_recycles=args.num_recycles, return_embeddings=False),
            device=gpu, model_dir=_P(os.path.expanduser("~/alphafold3/models")))
        import datetime, shutil
        from pathlib import Path
        db = Path.home() / "alphafold3" / "alphafold3_data_save"
        self._dpcfg = pipeline.DataPipelineConfig(
            jackhmmer_binary_path=shutil.which('jackhmmer'), nhmmer_binary_path=shutil.which('nhmmer'),
            hmmalign_binary_path=shutil.which('hmmalign'), hmmsearch_binary_path=shutil.which('hmmsearch'),
            hmmbuild_binary_path=shutil.which('hmmbuild'),
            small_bfd_database_path=str(db/'x'), mgnify_database_path=str(db/'x'),
            uniprot_cluster_annot_database_path=str(db/'x'), uniref90_database_path=str(db/'x'),
            ntrna_database_path=str(db/'x'), rfam_database_path=str(db/'x'),
            rna_central_database_path=str(db/'x'), pdb_database_path=str(db/'x'),
            seqres_database_path=str(db/'x'), jackhmmer_n_cpu=1, nhmmer_n_cpu=1,
            max_template_date=datetime.date.fromisoformat('2025-01-01'))
        self.designer = LigandMPNNWrapper("./LigandMPNN/run.py", python=sys.executable, gpu_id=None, force_cpu=True)
        if args.mode == "nanobody":
            os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
            from utils.antibody_utils import extract_cdrs_from_antibody
            full, masked, cdr_seqs, cdr_pos = extract_cdrs_from_antibody(args.vhh)
            self.vhh_masked = masked
            self.cdr_pos_1b = sorted(p + 1 for p in cdr_pos)
            self.framework_1b = [i + 1 for i in range(len(full)) if (i + 1) not in set(self.cdr_pos_1b)]
            print(f"[af3-nanobody] {len(self.cdr_pos_1b)} CDR tied, {len(self.framework_1b)} fixed")
        print("✅ AF3Dual initialized.")

    @staticmethod
    def _read(paths, n):
        out = []
        for p in (smart_split(paths) if paths else []):
            out.append(open(p).read() if os.path.exists(p) else "")
        while len(out) < n:
            out.append("")
        return out

    def _fold_vs(self, binder, targets, target_a3m, out_prefix):
        from af3_ph.pipeline import Input, predict_structure, write_outputs
        self._fi += 1
        name = f"f{self._fi}"
        seqs = [{"protein": {"id": "A", "sequence": binder, "unpairedMsa": "", "pairedMsa": "", "templates": []}}]
        cid = "BCDEFGHIJKLMNOP"
        for i, t in enumerate(targets):
            seqs.append({"protein": {"id": cid[i], "sequence": t,
                                     "unpairedMsa": (target_a3m[i] if i < len(target_a3m) else ""),
                                     "pairedMsa": "", "templates": []}})
        js = json.dumps([{"name": name, "sequences": seqs, "modelSeeds": [1], "dialect": "alphafold3", "version": 1}])
        try:
            fi = Input.from_json(js)
            fi = self._pipeline.DataPipeline(self._dpcfg).process(fi)
            res = predict_structure(fold_input=fi, model_runner=self.predictor,
                                    buckets=(256, 512, 768, 1024), conformer_max_iterations=None,
                                    print_all_paired_species=False)
            ir = res[0].inference_results[0]
            outdir = os.path.dirname(out_prefix) or "."
            write_outputs(res, output_dir=outdir, name=name)
            cif = os.path.join(outdir, f"{name}.cif")
            plddt = float(np.mean(ir.predicted_structure.atom_b_factor.tolist())) / 100.0
            iptm = float(ir.metadata.get('iptm', 0.0))
            cp = ir.metadata.get('chain_pair_iptm', None)
            if cp is not None and getattr(cp, 'shape', [0])[-1] > 1:
                iptm = float(np.max([max(float(cp[0][i]), float(cp[i][0])) for i in range(1, cp.shape[-1])]))
            from af3_ph.af_utils import cif_to_pdb as _c2p
            pdb = cif.replace(".cif", ".pdb")
            try:
                _c2p(cif, pdb, remove_cif=False)
            except Exception:
                pdb = cif
            return pdb, {"iptm": iptm, "plddt": plddt}
        except Exception as e:
            print(f"    ⚠️ af3 fold failed: {e}")
            return None, {"iptm": 0.0, "plddt": 0.0}

    def _score_dual(self, binder, run_dir, tag):
        pa, ma = self._fold_vs(binder, self.target_a, self.a3m_a, f"{run_dir}/{tag}_A")
        pb, mb = self._fold_vs(binder, self.target_b, self.a3m_b, f"{run_dir}/{tag}_B")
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

    def _run_design(self, run_id):
        a = self.args
        run_dir = os.path.join(self.design_dir, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        rm = {"run_id": run_id}
        nano = (a.mode == "nanobody")
        if nano:
            seq = self.vhh_masked
            fixed_fw = " ".join(f"A{p}" for p in self.framework_1b)
            print(f"\n=== AF3-{a.mode} Run {run_id}: VHH {len(seq)}aa ===")
            pdb_a, _ = self._fold_vs(seq, self.target_a, self.a3m_a, f"{run_dir}/cyc0_A")
            for cyc in range(a.switch_cycle):
                best = None
                for s in (self._mpnn(pdb_a, "A", 111+int(run_id)*100+cyc, extra={"--fixed_residues": fixed_fw}) if pdb_a else []):
                    if re.search(r"(.)\1{5}", s): continue
                    p, m = self._fold_vs(s, self.target_a, self.a3m_a, f"{run_dir}/p1_c{cyc}_A")
                    if p and (best is None or m["iptm"] > best[1]): best = (s, m["iptm"], p)
                if best: seq, pdb_a = best[0], best[2]; print(f"  [phase1 CDR vsA] cycle {cyc+1}: iptm_A={best[1]:.3f}")
        else:
            import random
            _ws = load_seed_fasta(getattr(a, "init_seq_file", ""))
            seq = _ws[int(run_id) % len(_ws)] if _ws else sample_seq(random.randint(a.min_protein_length, a.max_protein_length), "protein", exclude_P=False, frac_X=a.percent_X/100)
            print(f"\n=== AF3-{a.mode} Run {run_id}: binder {len(seq)}aa (apo-first) ===")
            apo, _ = self._fold_vs(seq, [], [], f"{run_dir}/apo0")
            for cyc in range(a.switch_cycle):
                best = None
                for s in (self._mpnn(apo, "A", 111+int(run_id)*100+cyc) if apo else []):
                    if re.search(r"(.)\1{5}", s): continue
                    p, m = self._fold_vs(s, [], [], f"{run_dir}/apo_c{cyc}")
                    if p and (best is None or m["plddt"] > best[1]): best = (s, m["plddt"], p)
                if best: seq, apo = best[0], best[2]; print(f"  [apo] cycle {cyc+1}: pLDDT={best[1]:.3f}")
            pdb_a, _ = self._fold_vs(seq, self.target_a, self.a3m_a, f"{run_dir}/cyc0_A")

        pdb_b, _ = self._fold_vs(seq, self.target_b, self.a3m_b, f"{run_dir}/bridge_B")
        print("  [bridge] folded vs B")
        if nano:
            sym = "|".join(f"A{p},W{p}" for p in self.cdr_pos_1b); w = "|".join("1.0,1.0" for _ in self.cdr_pos_1b)
            fixed_both = " ".join([f"A{p}" for p in self.framework_1b] + [f"W{p}" for p in self.framework_1b])
        best_dual = None
        for cyc in range(a.switch_cycle, a.num_cycles):
            if not (pdb_a and pdb_b): break
            tied = f"{run_dir}/tied_c{cyc}.pdb"
            ProteinHunter_DualTarget._build_tied_pdb(pdb_a, pdb_b, tied)
            if nano:
                extra = {"--symmetry_residues": sym, "--symmetry_weights": w, "--fixed_residues": fixed_both}
            else:
                L = len(get_ca_and_sequence(pdb_a, "A")[1])
                sym = "|".join(f"A{i},W{i}" for i in range(1, L+1))
                extra = {"--symmetry_residues": sym, "--symmetry_weights": "|".join("1.0,1.0" for _ in range(L))}
            # two-paratope: per-target tie weights (opt-in; default off preserves behavior)
            if getattr(a, "paratope_weights", False):
                from esmfold2_ph.dual_bispecific import tied_pdb_patches, paratope_symmetry_weights
                _sym = sym if not nano else "|".join(f"A{p},W{p}" for p in self.cdr_pos_1b)
                pA, pB = tied_pdb_patches(tied, getattr(a, "iface_cut", 5.0))
                extra = dict(extra)
                extra["--symmetry_weights"] = paratope_symmetry_weights(_sym, pA, pB, getattr(a, "offtarget_weight", 0.2))
                print(f"    [bispecific] per-target weights: A-only={len(pA - pB)} B-only={len(pB - pA)} shared={len(pA & pB)}")
            pool = []
            for si, s in enumerate(self._mpnn(tied, "A,W", 111+int(run_id)*100+cyc, extra=extra)):
                if re.search(r"(.)\1{5}", s): continue
                sc = self._score_dual(s, run_dir, f"c{cyc}_s{si}")
                pool.append((s, sc))
                print(f"    cand {si}: iptm_A={sc['iptm_A']:.3f} iptm_B={sc['iptm_B']:.3f} min={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
                self._maybe_archive(run_id, cyc, si, s, sc)
            if not pool: continue
            s, sc = max(pool, key=lambda x: (x[1]["min_iptm"] - getattr(a, "overlap_lambda", 0.0) * x[1].get("overlap", 0.0),
                                             -x[1].get("overlap", 0.0), -x[1]["binder_rmsd"]))
            seq, pdb_a, pdb_b = s, sc["pdb_a"], sc["pdb_b"]
            print(f"  [phase2 dual] cycle {cyc+1} best -> min_iptm={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
            if best_dual is None or sc["min_iptm"] > best_dual["min_iptm"]: best_dual = {**sc, "seq": s}
        rm["best_min_iptm"] = best_dual["min_iptm"] if best_dual else float("nan")
        rm["best_binder_rmsd"] = best_dual["binder_rmsd"] if best_dual else float("nan")
        rm["best_sequence"] = best_dual["seq"] if best_dual else None
        return rm

    def _maybe_archive(self, run_id, cyc, si, seq, sc):
        a = self.args
        if sc.get("overlap", 0.0) > getattr(a, "max_iface_overlap", 1.0): return  # bispecific overlap gate (1.0=off)
        if not (sc["min_iptm"] >= a.high_iptm_threshold and sc["binder_rmsd"] < a.binder_rmsd_max): return
        dirs = create_output_directories(self.save_dir)
        fn = generate_structure_filename(a.name, int(run_id), cyc+1, si, seed=111, iptm=sc["min_iptm"], rmsd=sc["binder_rmsd"], extension="pdb")
        import shutil
        for tag, p in [("_vsA", sc["pdb_a"]), ("_vsB", sc["pdb_b"])]:
            if p: shutil.copy2(p, os.path.join(dirs["structure_dir"], fn.replace(".pdb", tag+".pdb")))
        save_to_csv(create_metrics_dict(jobname=a.name, run_id=int(run_id), cycle=cyc+1, seed=111, mpnn_sample_idx=si,
                    binder_seq=seq, target_seq=f"{a.target_a} || {a.target_b}", target_type="dual_protein",
                    structure_path=os.path.join(dirs["structure_dir"], fn.replace(".pdb","_vsA.pdb")),
                    iptm=sc["min_iptm"], selection_metric="min_iptm", iptm_A=sc["iptm_A"], iptm_B=sc["iptm_B"],
                    plddt_A=sc["plddt_A"], plddt_B=sc["plddt_B"], binder_rmsd=sc["binder_rmsd"]), get_csv_path(self.save_dir))
        print(f"    ✅ Dual-binder saved: {fn}")

    def run_pipeline(self):
        import pandas as pd
        rows = [self._run_design(str(d)) for d in range(self.args.num_designs)]
        pd.DataFrame(rows).to_csv(os.path.join(self.save_dir, "summary_all_runs.csv"), index=False)
        print(f"\n✅ Summary saved to {self.save_dir}/summary_all_runs.csv")


def main():
    p = argparse.ArgumentParser(description="Dual-target design with AlphaFold3 folder")
    p.add_argument("--mode", default="apo", choices=["apo", "nanobody"])
    p.add_argument("--name", default="af3_dual"); p.add_argument("--gpu_id", default=0, type=int)
    p.add_argument("--target_a", required=True); p.add_argument("--target_b", required=True)
    p.add_argument("--vhh", default=""); p.add_argument("--target_a3m_a", default=""); p.add_argument("--target_a3m_b", default="")
    p.add_argument("--num_designs", default=2, type=int); p.add_argument("--num_cycles", default=5, type=int)
    p.add_argument("--switch_cycle", default=2, type=int); p.add_argument("--num_mpnn_samples", default=2, type=int)
    p.add_argument("--min_protein_length", default=60, type=int); p.add_argument("--max_protein_length", default=80, type=int)
    p.add_argument("--percent_X", default=90, type=int); p.add_argument("--num_recycles", default=10, type=int)
    p.add_argument("--high_iptm_threshold", default=0.6, type=float); p.add_argument("--binder_rmsd_max", default=3.0, type=float)
    # two-paratope (bispecific) options — all default to preserve original dual behavior
    p.add_argument("--paratope_weights", action="store_true", default=False, help="per-target tie weights (two-paratope). Off by default.")
    p.add_argument("--offtarget_weight", default=0.1, type=float)
    p.add_argument("--max_iface_overlap", default=1.0, type=float); p.add_argument("--overlap_lambda", default=0.0, type=float)
    p.add_argument("--iface_cut", default=5.0, type=float)
    p.add_argument("--init_seq_file", default="", type=str, help="FASTA warm-start seeds (Boltz binders) for apo-first")
    p.add_argument("--save_dir", default="")
    args = p.parse_args()
    if args.mode == "nanobody" and not args.vhh: raise SystemExit("--vhh required for nanobody")
    print("="*40+"\nAF3 Dual Config"); [print(f"{k:20}: {str(v)[:40]}") for k,v in vars(args).items()]
    AF3Dual(args).run_pipeline()


if __name__ == "__main__":
    main()
