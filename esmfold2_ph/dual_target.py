"""
ProteinHunter — dual-target (multispecific) binder design with ESMFold2.

Goal: one binder sequence that binds **target A** *and* **target B** — not
simultaneously, but as two separate binary complexes (A·binder, B·binder).

Strategy (multistate design via tied LigandMPNN):
  cycle 0-1 : design a binder for A only (random-X → fold A·binder → MPNN → refine).
  bridge    : fold that binder against B → get the B·binder structure.
  cycle 2+  : merge A·binder + B·binder into ONE structure with two binder copies
              (chains A,C) and the two targets (B,D); tie the binder copies
              position-by-position via LigandMPNN `--symmetry_residues` so it
              designs ONE sequence from the AVERAGED logits of both binding
              contexts (`total_logits += w * logits`, model_utils.py:462). Then
              fold each candidate vs A and vs B, score:
                iptm_A, iptm_B                       (must bind both)
                binder_rmsd = Kabsch CA RMSD of the binder in state-A vs state-B
                              (low ⇒ same fold in both ⇒ a real dual binder)
              select on min(iptm_A, iptm_B) high AND binder_rmsd < threshold.

tied_mpnn = `--symmetry_residues`/`--symmetry_weights` (equal 1:1 by default).

Run from repo root, esmfold2 env:
    PYTHONPATH=$(pwd) python -m esmfold2_ph.dual_target \
        --name AB_dual --gpu_id 0 --target_a <SEQ_A> --target_b <SEQ_B> \
        --num_designs 8 --num_cycles 6 --num_mpnn_samples 2 --binder_rmsd_max 3.0
"""

import argparse
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from LigandMPNN.wrapper import LigandMPNNWrapper
from esmfold2_ph.predict import ESMFold2Folder
from esmfold2_ph.model_utils import (
    sample_seq, smart_split, cif_to_pdb, get_ca_and_sequence, kabsch_rmsd,
    extract_result_metrics,
)
from utils.unified_output import (
    create_output_directories, create_metrics_dict, save_to_csv, get_csv_path,
    generate_structure_filename,
)


class ProteinHunter_DualTarget:
    def __init__(self, args):
        self.args = args
        self.device = f"cuda:{args.gpu_id}"
        self.save_dir = args.save_dir or f"./results/esmfold2/dual_{args.name}"
        self.design_dir = f"{self.save_dir}/0_protein_hunter_design"
        os.makedirs(self.design_dir, exist_ok=True)

        self.target_a = [s for s in smart_split(args.target_a)] if args.target_a else []
        self.target_b = [s for s in smart_split(args.target_b)] if args.target_b else []
        if not self.target_a or not self.target_b:
            raise ValueError("Both --target_a and --target_b are required.")

        self.folder = ESMFold2Folder(device=self.device, model_id=args.model_id,
                                     num_loops=args.num_loops, num_sampling_steps=args.num_sampling_steps,
                                     num_diffusion_samples=1, seed=args.esmfold_seed)
        self.folder.initialize()
        self.designer = LigandMPNNWrapper("./LigandMPNN/run.py", python=sys.executable, gpu_id=args.gpu_id)
        # Per-target-chain a3m MSA paths (from Boltz phase-1 OR --target_a3m_a/_b). None = single-seq.
        # Targets get their MSA; the binder always stays single-sequence (de novo).
        self.msa_a3m_a = ([p for p in smart_split(args.target_a3m_a)] if getattr(args, "target_a3m_a", "") else [None] * len(self.target_a))
        self.msa_a3m_b = ([p for p in smart_split(args.target_a3m_b)] if getattr(args, "target_a3m_b", "") else [None] * len(self.target_b))
        # Optional warm-start seeds (FASTA): use provided foldable seqs instead of random-X.
        self._init_seqs = None
        isf = getattr(args, "init_seq_file", "")
        if isf and os.path.exists(isf):
            seqs = []
            for line in open(isf):
                line = line.strip()
                if line and not line.startswith(">"):
                    seqs.append(line)
            self._init_seqs = seqs or None
            print(f"  [warm-start] loaded {len(seqs)} init seeds from {isf}")
        print("✅ ProteinHunter_DualTarget initialized.")

    # ------------------------------------------------------------------ folding
    def _fold_vs(self, binder_seq, targets, out_cif, target_msas=None):
        """Fold binder (chain A, single-seq) against a target set (chains B.., each with its MSA)."""
        chains = [[binder_seq, "A", "protein", {}]]
        cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
        for i, t in enumerate(targets):
            opts = {}
            if target_msas and i < len(target_msas) and target_msas[i]:
                opts["msa"] = target_msas[i]  # a3m path → ESMFold2 MSA.from_a3m in predict.py
            chains.append([t, cid[i], "protein", opts])
        result = self.folder.fold(chains)
        self.folder.save(result, out_cif)
        m = extract_result_metrics(result, len(targets))
        return out_cif, m

    # --------------------------------------------------------- tied combined PDB
    @staticmethod
    def _build_tied_pdb(cif_a, cif_b, out_pdb):
        """Merge A-complex + B-complex into one PDB:
             chain A = binder (from A-complex)   chain B.. = target A
             chain C = binder (from B-complex)   chain D.. = target B
        Returns (symmetry_residues, symmetry_weights, binder_len) for tying A_i<->C_i."""
        import gemmi

        sa = gemmi.read_structure(str(cif_a))
        sb = gemmi.read_structure(str(cif_b))
        ma, mb = sa[0], sb[0]

        out = gemmi.Structure(); out.name = "tied"
        model = gemmi.Model("1")

        def copy_chain(src_chain, new_name, shift=0.0):
            # `shift` translates the whole chain along +x so the two complexes (A- and
            # B-) don't OVERLAP in space. Both folds come from independent ESMFold runs
            # centred near the origin; merging them raw makes all 4 chains interpenetrate
            # (binder-A ~1Å from binder-B and from target-B), which corrupts MPNN's
            # k-NN encoder graph (it "sees" the binder contacting the wrong target and
            # its own copy). Separating complex-B keeps each complex internally docked
            # while removing all spurious cross-complex edges. The tie (A_i<->W_i) still
            # couples the SEQUENCE; only the STRUCTURE is de-jumbled.
            ch = gemmi.Chain(new_name)
            for res in src_chain:
                if shift:
                    for at in res:
                        at.pos = gemmi.Position(at.pos.x + shift, at.pos.y, at.pos.z)
                ch.add_residue(res)
            return ch

        a_chain_names = [c.name for c in ma]
        b_chain_names = [c.name for c in mb]
        binder_src_a = ma[a_chain_names[0]]   # binder is chain A (first) by construction
        binder_src_b = mb[b_chain_names[0]]

        SEP = 200.0  # Å: separate complex-B from complex-A (>> any interaction range)
        # binder copy 1 (vs A) -> chain A ; targets A -> B,C-of-target...
        model.add_chain(copy_chain(binder_src_a, "A"))
        tgtA_labels = "BCDEFGH"
        for i, cn in enumerate(a_chain_names[1:]):
            model.add_chain(copy_chain(ma[cn], tgtA_labels[i]))
        # binder copy 2 (vs B) -> chain W ; targets B -> X,Y...  (labels far from A/B/C to avoid clash)
        # translated by +SEP so complex-B never spatially contaminates complex-A in the encoder.
        binder2_label = "W"
        model.add_chain(copy_chain(binder_src_b, binder2_label, shift=SEP))
        tgtB_labels = "XYZ"
        for i, cn in enumerate(b_chain_names[1:]):
            model.add_chain(copy_chain(mb[cn], tgtB_labels[i], shift=SEP))

        out.add_model(model)
        out.setup_entities()
        Path(out_pdb).parent.mkdir(parents=True, exist_ok=True)
        out.write_pdb(str(out_pdb))

        # binder length from CA count of chain A
        binder_len = sum(1 for r in binder_src_a for at in r if at.name == "CA")
        # tie A_i <-> W_i  (LigandMPNN residue ids are 1-based, per-chain)
        groups, wgroups = [], []
        for i in range(1, binder_len + 1):
            groups.append(f"A{i},{binder2_label}{i}")
            wgroups.append("1.0,1.0")
        return "|".join(groups), "|".join(wgroups), binder_len

    def _tied_mpnn(self, combined_pdb, symmetry_residues, symmetry_weights, seed, temperature, num_samples):
        """Run tied LigandMPNN on both binder copies (chains A,W) → one sequence for both states."""
        seqs, _ = self.designer.run(
            model_type="soluble_mpnn", pdb_path=combined_pdb, seed=seed,
            chains_to_design="A,W", omit_AA="C", temperature=temperature, num_samples=num_samples,
            extra_args={
                "--temperature": temperature, "--batch_size": num_samples,
                "--symmetry_residues": symmetry_residues,
                "--symmetry_weights": symmetry_weights,
            },
        )
        # designed chains are '/'-joined; A and W are tied → identical, take the first
        return [s.split("/")[0].split(":")[0] for s in seqs]

    # ------------------------------------------------------------------- metrics
    def _score_dual(self, binder_seq, run_dir, tag):
        """Fold binder vs A and vs B; return dict with iptm_A/iptm_B/binder_rmsd/plddt."""
        cif_a, ma = self._fold_vs(binder_seq, self.target_a, f"{run_dir}/{tag}_vsA.cif", self.msa_a3m_a)
        cif_b, mb = self._fold_vs(binder_seq, self.target_b, f"{run_dir}/{tag}_vsB.cif", self.msa_a3m_b)
        xyz_a, _ = get_ca_and_sequence(cif_a, "A")
        xyz_b, _ = get_ca_and_sequence(cif_b, "A")
        rmsd = kabsch_rmsd(xyz_a, xyz_b)
        return {
            "iptm_A": ma["iptm"] or 0.0, "iptm_B": mb["iptm"] or 0.0,
            "ipsae_A": ma["ipsae"] or 0.0, "ipsae_B": mb["ipsae"] or 0.0,
            "plddt_A": ma["plddt"] or 0.0, "plddt_B": mb["plddt"] or 0.0,
            "binder_rmsd": rmsd if rmsd is not None else 999.0,
            "cif_a": cif_a, "cif_b": cif_b,
            "min_iptm": min(ma["iptm"] or 0.0, mb["iptm"] or 0.0),
        }

    # --------------------------------------------------------------- design loop
    def _run_design(self, run_id, phase1=None):
        a = self.args
        run_dir = os.path.join(self.design_dir, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        rm = {"run_id": run_id}

        if phase1 is not None:
            # ---- Phase 1 = Boltz (done upstream in the Boltz env): strong A-binder + its A-complex ----
            seq = phase1["seq"]
            cif_a = phase1["a_pdb"]  # a PDB path; gemmi/tied-builder read it fine
            iptmA = phase1.get("iptm_A", 0.0)
            print(f"\n=== Dual-target Run {run_id}: binder len {len(seq)} (Boltz phase-1 iptm_A={iptmA:.3f}) ===")
        elif getattr(a, "start_mode", "optimize_a") == "apo":
            # ---- Q5 apo-first (ESMFold2): design a stable apo monomer, skip A-optimization ----
            init_seqs = getattr(self, "_init_seqs", None)
            if init_seqs:
                # warm-start from a provided foldable sequence (e.g. Boltz binder) instead
                # of random-X — Boltz seqs are fold-consistent, so ESMFold2 keeps the fold.
                seq = init_seqs[int(run_id) % len(init_seqs)]
                L = len(seq)
                print(f"\n=== Dual-target Run {run_id}: binder len {L} (apo-first, warm-start) ===")
            else:
                L = random.randint(a.min_protein_length, a.max_protein_length)
                seq = sample_seq(L, "protein", exclude_P=a.exclude_P, frac_X=a.percent_X / 100)
                print(f"\n=== Dual-target Run {run_id}: binder len {L} (apo-first) ===")
            apo_cif, _ = self._fold_vs(seq, [], f"{run_dir}/apo0.cif", None)  # binder alone
            apo_pdb = cif_to_pdb(apo_cif, apo_cif.replace(".cif", ".pdb"))
            for cyc in range(a.switch_cycle):
                seed = 111 + int(run_id) * 1000 + cyc
                seqs, _ = self.designer.run(model_type="soluble_mpnn", pdb_path=apo_pdb, seed=seed,
                                            chains_to_design="A", omit_AA="C", temperature=a.temperature,
                                            num_samples=a.num_mpnn_samples,
                                            extra_args={"--temperature": a.temperature, "--batch_size": a.num_mpnn_samples})
                best = None
                for s in seqs:
                    s = s.split("/")[0].split(":")[0]
                    if re.search(r"(.)\1{5}", s):
                        continue
                    c, m = self._fold_vs(s, [], f"{run_dir}/apo_c{cyc}.cif", None)
                    if best is None or (m["plddt"] or 0) > best[1]:   # apo → select by fold confidence
                        best = (s, m["plddt"] or 0, c)
                if best:
                    seq, apo_pdb = best[0], cif_to_pdb(best[2], best[2].replace(".cif", ".pdb"))
                    print(f"  [apo] cycle {cyc+1}: apo pLDDT={best[1]:.3f}")
            iptmA = 0.0
            cif_a, _ = self._fold_vs(seq, self.target_a, f"{run_dir}/cyc0_vsA.cif", self.msa_a3m_a)
        else:
            L = random.randint(a.min_protein_length, a.max_protein_length)
            seq = sample_seq(L, "protein", exclude_P=a.exclude_P, frac_X=a.percent_X / 100)
            print(f"\n=== Dual-target Run {run_id}: binder len {L} ===")

            # ---- Phase 1 = ESMFold2: cycles 0..(switch-1) optimize vs A only ----
            cif_a, _ = self._fold_vs(seq, self.target_a, f"{run_dir}/cyc0_vsA.cif", self.msa_a3m_a)
            pdb_a = cif_to_pdb(cif_a, cif_a.replace(".cif", ".pdb"))
            iptmA = 0.0
            for cyc in range(a.switch_cycle):
                seed = 111 + int(run_id) * 1000 + cyc
                seqs, _ = self.designer.run(model_type="soluble_mpnn", pdb_path=pdb_a, seed=seed,
                                            chains_to_design="A", omit_AA="C", temperature=a.temperature,
                                            num_samples=a.num_mpnn_samples,
                                            extra_args={"--temperature": a.temperature, "--batch_size": a.num_mpnn_samples})
                best = None
                for s in seqs:
                    s = s.split("/")[0].split(":")[0]
                    if re.search(r"(.)\1{5}", s):
                        continue
                    cif, m = self._fold_vs(s, self.target_a, f"{run_dir}/p1_c{cyc}_{len(s)}.cif", self.msa_a3m_a)
                    it = m["iptm"] or 0.0
                    if best is None or it > best[1]:
                        best = (s, it, cif)
                if best is None:
                    continue
                seq, iptmA, cif_a = best
                pdb_a = cif_to_pdb(cif_a, cif_a.replace(".cif", ".pdb"))
                print(f"  [phase1 vsA] cycle {cyc+1}: iptm_A={iptmA:.3f}")
        rm["phase1_iptm_A"] = iptmA

        # ---- Bridge: fold current binder vs B (ESMFold2 — entry to phase 2) ----
        cif_b, _ = self._fold_vs(seq, self.target_b, f"{run_dir}/bridge_vsB.cif", self.msa_a3m_b)
        print(f"  [bridge] folded vs B")

        # ---- Phase 2: tied dual design cycles ----
        best_dual = None
        for cyc in range(a.switch_cycle, a.num_cycles):
            sym_res, sym_w, blen = self._build_tied_pdb(cif_a, cif_b, f"{run_dir}/tied_c{cyc}.pdb")
            seed = 111 + int(run_id) * 1000 + cyc
            cands = self._tied_mpnn(f"{run_dir}/tied_c{cyc}.pdb", sym_res, sym_w, seed, a.temperature, a.num_mpnn_samples)
            pool = []
            for si, s in enumerate(cands):
                if re.search(r"(.)\1{5}", s):
                    continue
                sc = self._score_dual(s, run_dir, f"c{cyc}_s{si}")
                pool.append((s, sc))
                print(f"    cand {si}: iptm_A={sc['iptm_A']:.3f} iptm_B={sc['iptm_B']:.3f} "
                      f"min={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
                self._maybe_archive(run_id, cyc, si, s, sc)
            if not pool:
                print("    (all candidates skipped)"); continue
            # carry forward the best dual candidate (max min_iptm, tie-break low rmsd)
            s, sc = max(pool, key=lambda x: self._carry_key(x[1]))
            seq, cif_a, cif_b = s, sc["cif_a"], sc["cif_b"]
            rm[f"cycle_{cyc+1}_iptm_A"] = sc["iptm_A"]; rm[f"cycle_{cyc+1}_iptm_B"] = sc["iptm_B"]
            rm[f"cycle_{cyc+1}_min_iptm"] = sc["min_iptm"]; rm[f"cycle_{cyc+1}_binder_rmsd"] = sc["binder_rmsd"]
            rm[f"cycle_{cyc+1}_sequence"] = seq
            print(f"  [phase2 dual] cycle {cyc+1} best -> min_iptm={sc['min_iptm']:.3f} rmsd={sc['binder_rmsd']:.2f}")
            if best_dual is None or sc["min_iptm"] > best_dual["min_iptm"]:
                best_dual = {**sc, "seq": seq, "cycle": cyc + 1}

        rm["best_min_iptm"] = best_dual["min_iptm"] if best_dual else float("nan")
        rm["best_binder_rmsd"] = best_dual["binder_rmsd"] if best_dual else float("nan")
        rm["best_sequence"] = best_dual["seq"] if best_dual else None
        return rm

    def _carry_key(self, sc):
        """Sort key for choosing the best candidate to carry forward each cycle.
        Default: max min_iptm, tie-break on low RMSD. Subclasses may override
        (e.g. bispecific mode adds an interface-overlap term)."""
        return (sc["min_iptm"], -sc["binder_rmsd"])

    def _maybe_archive(self, run_id, cyc, si, seq, sc):
        a = self.args
        passes = (sc["min_iptm"] >= a.high_iptm_threshold and sc["binder_rmsd"] < a.binder_rmsd_max
                  and sc["plddt_A"] > a.high_plddt_threshold and sc["plddt_B"] > a.high_plddt_threshold)
        if not passes:
            return
        dirs = create_output_directories(self.save_dir)
        fname = generate_structure_filename(a.name, int(run_id), cyc + 1, si, seed=111,
                                            iptm=sc["min_iptm"], rmsd=sc["binder_rmsd"], extension="cif")
        import shutil
        shutil.copy2(sc["cif_a"], os.path.join(dirs["structure_dir"], fname.replace(".cif", "_vsA.cif")))
        shutil.copy2(sc["cif_b"], os.path.join(dirs["structure_dir"], fname.replace(".cif", "_vsB.cif")))
        md = create_metrics_dict(
            jobname=a.name, run_id=int(run_id), cycle=cyc + 1, seed=111, mpnn_sample_idx=si,
            binder_seq=seq, target_seq=f"{a.target_a} || {a.target_b}", target_type="dual_protein",
            structure_path=os.path.join(dirs["structure_dir"], fname.replace(".cif", "_vsA.cif")),
            iptm=sc["min_iptm"], ipsae=sc["ipsae_A"], complex_plddt=sc["plddt_A"],
            selection_metric="min_iptm",
            iptm_A=sc["iptm_A"], iptm_B=sc["iptm_B"], ipsae_A=sc["ipsae_A"], ipsae_B=sc["ipsae_B"],
            plddt_A=sc["plddt_A"], plddt_B=sc["plddt_B"], binder_rmsd=sc["binder_rmsd"],
        )
        save_to_csv(md, get_csv_path(self.save_dir))
        print(f"    ✅ Dual-binder saved: {fname} (min_iptm {sc['min_iptm']:.3f}, rmsd {sc['binder_rmsd']:.2f})")

    def _boltz_phase1(self):
        """Run Phase-1 (Boltz) for all designs in the Boltz env → list of {seq,a_pdb,iptm_A}."""
        a = self.args
        out = os.path.join(self.save_dir, "phase1_boltz.json")
        pdb_dir = os.path.join(self.design_dir, "phase1_boltz_pdb")
        root = Path(__file__).parent.parent
        python = getattr(a, "phase1_python", "") or os.environ.get(
            "BOLTZ_PYTHON", str(Path.home() / ".conda" / "envs" / "proteinhunter" / "bin" / "python"))
        msa_dir = os.path.join(self.design_dir, "target_msa")
        cmd = [python, "-m", "esmfold2_ph.dual_phase1", "--n", str(a.num_designs),
               "--protein_seqs", a.target_a, "--target_b", a.target_b, "--msa_dir", msa_dir,
               "--min_len", str(a.min_protein_length),
               "--max_len", str(a.max_protein_length), "--percent_X", str(a.percent_X),
               "--phase1_cycles", str(a.switch_cycle), "--num_mpnn_samples", str(a.num_mpnn_samples),
               "--temperature", str(a.temperature), "--gpu_id", str(a.gpu_id),
               "--pdb_dir", pdb_dir, "--out", out]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        print(f"\n{'='*55}\nBoltz Phase-1 (cycles 1-{a.switch_cycle}) + target MSA via {python}...\n{'='*55}")
        subprocess.run(cmd, env=env, check=True)
        import json as _json
        data = _json.load(open(out))
        # Adopt the target MSAs (a3m) that Boltz phase-1 generated, so ESMFold2 phase-2
        # also folds the targets WITH their MSA (binder stays single-seq).
        if data.get("msa_a3m_a"):
            self.msa_a3m_a = [m if os.path.exists(m) else None for m in data["msa_a3m_a"]]
        if data.get("msa_a3m_b"):
            self.msa_a3m_b = [m if os.path.exists(m) else None for m in data["msa_a3m_b"]]
        print(f"  [msa] ESMFold2 phase-2 targets: A={self.msa_a3m_a} B={self.msa_a3m_b}")
        return data["designs"]

    def run_pipeline(self):
        import pandas as pd
        phase1_results = None
        if self.args.phase1_folder == "boltz":
            phase1_results = self._boltz_phase1()
        rows = []
        for d in range(self.args.num_designs):
            p1 = phase1_results[d] if (phase1_results and d < len(phase1_results)) else None
            rows.append(self._run_design(str(d), phase1=p1))
        pd.DataFrame(rows).to_csv(os.path.join(self.save_dir, "summary_all_runs.csv"), index=False)
        print(f"\n✅ Summary saved to {self.save_dir}/summary_all_runs.csv")


def build_parser():
    p = argparse.ArgumentParser(description="Dual-target (multispecific) binder design with ESMFold2")
    p.add_argument("--name", default="dual", type=str)
    p.add_argument("--gpu_id", default=0, type=int)
    p.add_argument("--target_a", required=True, type=str, help="target A sequence(s), ':' separated")
    p.add_argument("--target_b", required=True, type=str, help="target B sequence(s), ':' separated")
    p.add_argument("--num_designs", default=8, type=int)
    p.add_argument("--num_cycles", default=6, type=int)
    p.add_argument("--switch_cycle", default=2, type=int, help="cycles optimizing vs A before switching to dual")
    p.add_argument("--phase1_folder", default="esmfold2", choices=["esmfold2", "boltz"], type=str,
                   help="Model for phase-1 (optimize vs A). 'boltz' gives stronger, cleaner A-binders "
                        "to enter the dual phase with (recommended); phase-2 dual cycles always use esmfold2.")
    p.add_argument("--phase1_python", default="", type=str,
                   help="Python interpreter of the Boltz env for phase-1 (default: proteinhunter / $BOLTZ_PYTHON).")
    p.add_argument("--start_mode", default="optimize_a", choices=["optimize_a", "apo"], type=str,
                   help="Q5: 'apo' designs a stable apo monomer first (ESMFold2), then goes straight to tied dual.")
    p.add_argument("--init_seq_file", default="", type=str,
                   help="FASTA of foldable seed sequences to warm-start apo-first from (e.g. Boltz binders), "
                        "one per design (cycled by run_id). Empty = random-X start (default).")
    p.add_argument("--target_a3m_a", default="", type=str, help="a3m MSA path(s) for target A chains (','-sep); reuse cached mmseqs MSA")
    p.add_argument("--target_a3m_b", default="", type=str, help="a3m MSA path(s) for target B chains")
    p.add_argument("--num_mpnn_samples", default=2, type=int)
    p.add_argument("--min_protein_length", default=60, type=int)
    p.add_argument("--max_protein_length", default=80, type=int)
    p.add_argument("--percent_X", default=90, type=int)
    p.add_argument("--exclude_P", action="store_true", default=False)
    p.add_argument("--temperature", default=0.1, type=float)
    p.add_argument("--model_id", default="biohub/ESMFold2", type=str)
    p.add_argument("--num_loops", default=20, type=int)
    p.add_argument("--num_sampling_steps", default=100, type=int)
    p.add_argument("--esmfold_seed", default=0, type=int)
    p.add_argument("--high_iptm_threshold", default=0.6, type=float, help="min(iptm_A,iptm_B) to archive")
    p.add_argument("--high_plddt_threshold", default=0.7, type=float)
    p.add_argument("--binder_rmsd_max", default=3.0, type=float, help="max binder CA RMSD between A/B states (Å)")
    p.add_argument("--save_dir", default="", type=str)
    return p


def parse_args():
    return build_parser().parse_args()


def main():
    args = parse_args()
    print("=" * 40 + "\nDual-target Design Configuration:")
    for k, v in vars(args).items():
        print(f"{k:22}: {v}")
    print("=" * 40)
    ProteinHunter_DualTarget(args).run_pipeline()


if __name__ == "__main__":
    main()
