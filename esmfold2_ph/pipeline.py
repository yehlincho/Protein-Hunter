"""
ProteinHunter — ESMFold2 design pipeline.

Structure-hallucination + MPNN redesign loop, following the boltz_ph approach
but with ESMFold2 as a black-box folding oracle (no gradients):

  cycle 0 : binder seeded with `percent_X` masked residues -> ESMFold2 folds the
            binder+target complex -> hallucinated backbone.
  cycle k : LigandMPNN redesigns the binder chain on the predicted structure ->
            ESMFold2 re-folds each candidate -> keep the best by iPTM/ipSAE ->
            carry forward. High-confidence designs (+ apo-stable) are archived.

Outputs match the unified ProteinHunter layout (high_quality_designs.csv,
high_quality_structures/, summary_all_runs.csv) so the shared validation layer
consumes them unchanged.
"""

import copy
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from LigandMPNN.wrapper import LigandMPNNWrapper
from NAMPNN.wrapper import NAMPNNWrapper
from esmfold2_ph.predict import ESMFold2Folder
from esmfold2_ph.model_utils import (
    sample_seq, smart_split, cif_to_pdb, get_ca_and_sequence, bfactor_mean_for_chain,
    kabsch_rmsd, binder_binds_contacts, design_sequence, extract_result_metrics,
    interface_plddt, plot_run_metrics,
)
from utils.unified_output import (
    create_output_directories, create_metrics_dict, save_to_csv, get_csv_path,
    generate_structure_filename,
)


class ProteinHunter_ESMFold2:
    """Manages the ESMFold2 fold + LigandMPNN redesign cycle pipeline."""

    RESULTS_PREFIX = "results_esmfold2"
    BACKEND = "esmfold2"

    def __init__(self, args):
        self.args = args
        self.device = f"cuda:{args.gpu_id}" if _cuda() else "cpu"
        print("Using device:", self.device)

        self.save_dir = args.save_dir if args.save_dir else f"./{self.RESULTS_PREFIX}/{args.name}"
        self.design_save_dir = f"{self.save_dir}/0_protein_hunter_design"
        os.makedirs(self.design_save_dir, exist_ok=True)
        self.binder_chain = "A"

        # Fold oracle (loaded once, reused across all runs/cycles).
        # _make_folder() is the single seam a sibling backend overrides — see
        # protenix_ph/pipeline.py. Everything below (the canonical mask -> fold ->
        # LigandMPNN redesign loop) is shared verbatim so the benchmark's generator
        # rows cannot drift apart.
        self.folder = self._make_folder()
        self.folder.initialize()

        # Sequence designer (same subprocess wrapper as boltz_ph; run in THIS env).
        # A dna/rna binder MUST go through NAMPNN: LigandMPNN only ever emits amino
        # acids, so redesigning a nucleic binder with it wrote a protein sequence
        # into a DNA/RNA entity from cycle 1 on — wrong without ever erroring.
        # Same selection as boltz_ph/pipeline.py, af3_ph/designer.py, of3_ph/designer.py.
        if args.binder_type in ("dna", "rna"):
            # Checked here as well as in _mpnn_model_type so an impossible
            # combination fails at startup, not after the first fold.
            if args.mpnn_model not in ("auto", "na_mpnn"):
                raise ValueError(
                    f"--mpnn_model {args.mpnn_model} is a protein model and cannot design a "
                    f"{args.binder_type} binder; use --mpnn_model auto (na_mpnn)."
                )
            self.designer = NAMPNNWrapper("./NAMPNN/inference/run.py", python=sys.executable)
        elif args.binder_type in ("protein", "antibody"):
            self.designer = LigandMPNNWrapper("./LigandMPNN/run.py", python=sys.executable, gpu_id=args.gpu_id)
        else:
            raise ValueError(f"Invalid binder_type: {args.binder_type}")

        # Parse target / ligand / nucleic inputs once
        self.target_chains = smart_split(args.protein_seqs) if args.protein_seqs else []
        self.ligand_smiles = smart_split(args.ligand_smiles) if args.ligand_smiles else []
        self.ligand_ccd = smart_split(args.ligand_ccd) if args.ligand_ccd else []
        self.nucleic_seqs = [s.strip() for s in args.nucleic_seq.split(":") if s.strip()] if args.nucleic_seq else []
        print(f"✅ ProteinHunter ({self.BACKEND}) initialized.")

    # ------------------------------------------------------------------
    def _make_folder(self):
        """Build the folding oracle. Override in a sibling backend package."""
        a = self.args
        return ESMFold2Folder(
            device=self.device,
            model_id=a.model_id,
            num_loops=a.num_loops,
            num_sampling_steps=a.num_sampling_steps,
            num_diffusion_samples=1,
            seed=getattr(a, "esmfold_seed", 0),
            use_fast_api=getattr(a, "use_fast_api", False),
            api_url=getattr(a, "api_url", "https://biohub.ai"),
            api_token=getattr(a, "api_token", None),
        )

    def _extract_metrics(self, result):
        """Map a folder result to {plddt, ptm, iptm, ipsae, ...}. Override per backend."""
        return extract_result_metrics(result, self._num_partner_chains())

    def _build_chains(self, binder_seq):
        """Chain A = binder, B.. = targets, then ligands, then nucleic strands."""
        a = self.args
        chains = [[binder_seq, "A", a.binder_type if a.binder_type in ("dna", "rna") else "protein", {}]]
        cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
        i = 0
        for seq in self.target_chains:
            chains.append([seq, cid[i], "protein", {}]); i += 1
        for smi in self.ligand_smiles:
            chains.append([smi, cid[i], "ligand", {"smiles": smi}]); i += 1
        for ccd in self.ligand_ccd:
            chains.append([ccd, cid[i], "ligand", {}]); i += 1
        for strand in self.nucleic_seqs:
            chains.append([strand, cid[i], a.nucleic_type, {}]); i += 1
        return chains

    def _num_partner_chains(self):
        return len(self.target_chains) + len(self.ligand_smiles) + len(self.ligand_ccd) + len(self.nucleic_seqs)

    def _fold(self, binder_seq, out_cif):
        """Fold the current binder+target complex; save CIF; return (result, metrics)."""
        result = self.folder.fold(self._build_chains(binder_seq))
        self.folder.save(result, out_cif)
        metrics = self._extract_metrics(result)
        # Interface pLDDT computed from the structure, so it is defined identically for
        # every backend and is comparable with boltz's model-reported complex_iplddt.
        if metrics.get("iplddt") is None and self._num_partner_chains() >= 1:
            metrics["iplddt"] = interface_plddt(out_cif, self.binder_chain)
        return result, metrics

    def _mpnn_model_type(self):
        a = self.args
        # Nucleic binders have exactly one usable model (NAMPNN's na_mpnn); none of
        # the --mpnn_model choices are valid for them, so refuse rather than hand a
        # protein model a DNA/RNA chain.
        if a.binder_type in ("dna", "rna"):
            if a.mpnn_model not in ("auto", "na_mpnn"):
                raise ValueError(
                    f"--mpnn_model {a.mpnn_model} is a protein model and cannot design a "
                    f"{a.binder_type} binder; use --mpnn_model auto (na_mpnn)."
                )
            return "na_mpnn"
        if a.mpnn_model != "auto":
            return a.mpnn_model
        if a.binder_type == "antibody":
            return "ligand_mpnn" if (self.ligand_smiles or self.ligand_ccd or self.nucleic_seqs) else "abmpnn"
        if self.ligand_smiles or self.ligand_ccd or self.nucleic_seqs:
            return "ligand_mpnn"
        return "soluble_mpnn"

    # ------------------------------------------------------------------
    def _run_design_cycle(self, run_id, warm_seq=None):
        a = self.args
        run_dir = os.path.join(self.design_save_dir, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        run_metrics = {"run_id": run_id}

        # warm_seq: a Boltz-warm-started binder (from --warmstart_model boltz) used as the
        # cycle-0 seed instead of a random-X seq. Applies to de-novo protein binders.
        eff_seq = warm_seq if (warm_seq and a.binder_type != "antibody") else a.seq
        if a.binder_type in ("dna", "rna") and \
                (a.min_protein_length, a.max_protein_length) == (100, 150):
            # protein-sized default applied to an aptamer; real ones are ~20-80 nt
            a.min_protein_length, a.max_protein_length = 20, 30
        binder_length = len(eff_seq) if eff_seq else random.randint(a.min_protein_length, a.max_protein_length)
        if a.min_percent_X is not None and a.max_percent_X is not None:
            current_percent_X = random.randint(a.min_percent_X, a.max_percent_X)
        else:
            current_percent_X = a.percent_X

        # --- initial (hallucination seed) sequence ---
        # antibody_fixed_residues: LigandMPNN "--fixed_residues" spec (e.g. "A1 A2 ...")
        # for framework positions in CDR-redesign mode; "" = redesign whole chain.
        antibody_fixed_residues = ""
        if a.binder_type == "antibody" and a.seq:
            # CDR redesign: mask CDR loops to X (ESMFold2 hallucinates them), fix the
            # framework so only CDRs are redesigned each cycle. Auto-detects VHH vs scFv.
            # ANARCI shells out to `hmmscan` — make sure this env's bin is on PATH even
            # when the env isn't activated (e.g. `python -m esmfold2_ph.designer`).
            os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
            from utils.antibody_utils import extract_cdrs_from_antibody
            full_seq, masked_seq, cdr_seqs, cdr_positions_list = extract_cdrs_from_antibody(a.seq)
            cdr_pct_x = getattr(a, "cdr_percent_X", 100)
            if cdr_pct_x < 100 and cdr_positions_list:
                rng = random.Random(111)  # reproducible choice of kept native CDR positions
                n_keep = round(len(cdr_positions_list) * (100 - cdr_pct_x) / 100.0)
                keep = set(rng.sample(list(cdr_positions_list), n_keep))
                ml = list(masked_seq)
                for p in keep:
                    ml[p] = full_seq[p]  # restore native residue (becomes fixed below)
                masked_seq = "".join(ml)
            seq = masked_seq
            binder_length = len(seq)
            antibody_fixed_positions = [i + 1 for i, aa in enumerate(masked_seq) if aa != "X"]
            antibody_fixed_residues = " ".join(f"A{p}" for p in antibody_fixed_positions)
            n_cdr = len(masked_seq) - len(antibody_fixed_positions)
            print(f"[CDR redesign] CDRs: {', '.join(f'{k}={v}' for k, v in cdr_seqs.items())}")
            print(f"[CDR redesign] cdr_percent_X={cdr_pct_x}: {len(antibody_fixed_positions)} fixed "
                  f"(framework{'' if cdr_pct_x == 100 else ' + kept native CDRs'}); {n_cdr} CDR residues redesigned")
        elif eff_seq:
            seq = eff_seq
            if warm_seq:
                print(f"[warmstart] seeding cycle 0 from {a.warmstart_model}-warm-started binder (len {len(seq)})")
        else:
            seq = sample_seq(binder_length, seq_type=a.binder_type,
                             exclude_P=a.exclude_P, frac_X=current_percent_X / 100)
        print(f"Binder initial length={binder_length}, percent_X={current_percent_X}")

        # --- cycle 0 fold, with optional contact-filter retries ---
        cif0 = f"{run_dir}/{a.name}_run_{run_id}_cycle_0.cif"
        for attempt in range(a.max_contact_filter_retries + 1):
            _, m0 = self._fold(seq, cif0)
            ok = True
            if a.contact_residues.strip() and not a.no_contact_filter and self.target_chains:
                cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
                ok = all(
                    binder_binds_contacts(cif0, "A", cid[i], cres, cutoff=a.contact_cutoff)
                    for i, cres in enumerate(a.contact_residues.split("|"))
                )
                if not ok:
                    print(f"❌ Binder does not contact required residues (attempt {attempt}). Retrying...")
            if ok:
                break
            seq = sample_seq(binder_length, seq_type=a.binder_type,
                             exclude_P=a.exclude_P, frac_X=current_percent_X / 100)

        # NOTE: `x if x is not None else nan` rather than `x or 0.0` — a metric that is
        # genuinely 0.0 (e.g. ipSAE with no residue pair under the PAE cutoff) must stay
        # distinguishable from one that could not be computed at all.
        run_metrics.update({"cycle_0_iptm": _keep(m0.get("iptm")),
                            "cycle_0_ipsae": _keep(m0.get("ipsae")),
                            "cycle_0_plddt": _keep(m0.get("plddt")),
                            "cycle_0_iplddt": _keep(m0.get("iplddt")),
                            "cycle_0_alanine": 0, "cycle_0_sequence": seq})
        print(f"Cycle 0 -> iPTM {_f(m0.get('iptm'))} ipSAE {_f(m0.get('ipsae'))} "
              f"pLDDT {_f(m0.get('plddt'))} ipLDDT {_f(m0.get('iplddt'))}")
        pdb_filename = cif_to_pdb(cif0, cif0.replace(".cif", ".pdb"))

        best_iptm, best_seq, best_cycle = float("-inf"), None, -1
        # Whichever metric drives selection (ipSAE or ipTM), tracked so a later
        # passing cycle cannot displace a better earlier one.
        best_score = float("-inf")

        # --- design cycles ---
        for cycle in range(a.num_cycles):
            print(f"\n--- Run {run_id}, Cycle {cycle + 1}/{a.num_cycles} [{a.num_mpnn_samples} MPNN samples] ---")
            cycle_norm = (cycle / (a.num_cycles - 1)) if a.num_cycles > 1 else 0.0
            alpha = a.alanine_bias_start - cycle_norm * (a.alanine_bias_start - a.alanine_bias_end)
            model_type = self._mpnn_model_type()
            mpnn_seed = (111 + int(run_id) * 1000 + cycle) if a.mpnn_seed < 0 else a.mpnn_seed

            raw_sequences, _ = design_sequence(
                self.designer, model_type, pdb_filename,
                chains_to_design=self.binder_chain,
                omit_AA=f"{a.omit_AA},P" if cycle == 0 else a.omit_AA,
                bias_AA=f"A:{alpha}" if a.alanine_bias else "",
                temperature=a.temperature, num_samples=a.num_mpnn_samples, seed=mpnn_seed,
                fixed_residues=antibody_fixed_residues,  # CDR mode: only CDRs redesigned
                # routes dna/rna through NAMPNN and translates its lowercase
                # nucleotide alphabet back to ACGT/ACGU
                binder_type=a.binder_type,
            )

            pool = []
            for s_idx, seq_str in enumerate(raw_sequences):
                s_seq = seq_str.split(":")[0].split("/")[0]
                if a.binder_type == "protein" and re.search(r"(.)\1{5}", s_seq):
                    print(f"  > Sample {s_idx}: homo-repeat, skipped"); continue
                print(f"  > Folding sample {s_idx + 1}/{len(raw_sequences)}")

                s_cif = f"{run_dir}/{a.name}_run_{run_id}_c{cycle + 1}_s{s_idx}.cif"
                _, sm = self._fold(s_seq, s_cif)
                s_iptm = sm["iptm"] or 0.0
                s_ipsae = sm["ipsae"] or 0.0
                s_plddt = sm["plddt"] or 0.0
                s_iplddt = sm.get("iplddt")
                s_ala = s_seq.count("A") if a.binder_type == "protein" else 0
                s_ala_pct = s_ala / binder_length if binder_length else 0.0

                self._maybe_archive(a, run_id, cycle, s_idx, s_seq, s_cif, sm,
                                    s_iptm, s_ipsae, s_plddt, s_ala, s_ala_pct, model_type, alpha, binder_length)
                pool.append({"seq": s_seq, "iptm": s_iptm, "ipsae": s_ipsae,
                             "plddt": s_plddt, "iplddt": s_iplddt,
                             "cif": s_cif, "ala_pct": s_ala_pct})

            if not pool:
                print("  ⚠️  All samples skipped; retaining previous best."); continue

            metric_key = "ipsae" if a.get_best_ipsae else "iptm"
            low_ala = [s for s in pool if s["ala_pct"] <= a.max_alanine_percentage]
            best_s = max(low_ala or pool, key=lambda x: x[metric_key])
            seq = best_s["seq"]
            pdb_filename = cif_to_pdb(best_s["cif"], best_s["cif"].replace(".cif", ".pdb"))

            run_metrics.update({f"cycle_{cycle + 1}_iptm": best_s["iptm"],
                                f"cycle_{cycle + 1}_ipsae": best_s["ipsae"],
                                f"cycle_{cycle + 1}_plddt": best_s["plddt"],
                                f"cycle_{cycle + 1}_iplddt": _keep(best_s.get("iplddt")),
                                f"cycle_{cycle + 1}_alanine": seq.count("A"),
                                f"cycle_{cycle + 1}_sequence": seq})
            cur = best_s[metric_key]
            print(f"Cycle {cycle + 1} best -> iPTM {best_s['iptm']:.3f} "
                  f"ipSAE {best_s['ipsae']:.3f} pLDDT {best_s['plddt']:.3f} "
                  f"ipLDDT {_f(best_s.get('iplddt'))}")
            thr = a.high_ipsae_threshold if a.get_best_ipsae else a.high_iptm_threshold
            # `cur > best_so_far` as well as `> thr`: comparing against the absolute
            # threshold alone kept the LAST passing cycle rather than the best one.
            if ((seq.count("A") / binder_length) <= a.max_alanine_percentage
                    and cur > thr and cur > best_score):
                best_score = cur
                best_iptm, best_seq, best_cycle = best_s["iptm"], seq, cycle + 1

        run_metrics.update({"best_iptm": float(best_iptm) if best_seq else float("nan"),
                            "best_cycle": best_cycle, "best_sequence": best_seq,
                            "best_plddt": run_metrics.get(f"cycle_{best_cycle}_plddt", float("nan"))})

        # Per-run cycle plot, same 4 panels / filename as boltz produces.
        try:
            p = plot_run_metrics(run_dir, a.name, run_id, a.num_cycles, run_metrics)
            if p:
                print(f"  📈 cycle plot: {p}")
        except Exception as e:
            print(f"  ⚠️  cycle plot failed: {e}")
        return run_metrics

    # ------------------------------------------------------------------
    def _maybe_archive(self, a, run_id, cycle, s_idx, s_seq, s_cif, sm,
                       s_iptm, s_ipsae, s_plddt, s_ala, s_ala_pct, model_type, alpha, binder_length):
        """Save a high-quality, apo-stable design to the unified output layout."""
        passes = (s_ala_pct <= a.max_alanine_percentage) and s_plddt > a.high_plddt_threshold and \
            ((s_ipsae > a.high_ipsae_threshold) if a.get_best_ipsae else (s_iptm > a.high_iptm_threshold))
        if not passes:
            return

        # Apo stability: fold binder alone, compare CA RMSD to holo chain A.
        # Skip the (extra) apo fold for weak designs — matches AF3's _skip_apo_below.
        # apo_iptm_threshold defaults to high_iptm_threshold (so passing designs still
        # get checked); set it higher to spend apo folds only on top-tier candidates.
        apo_plddt = apo_rmsd = None
        apo_ok = True
        metric = s_ipsae if a.get_best_ipsae else s_iptm
        apo_thr = getattr(a, "apo_iptm_threshold", None)
        if apo_thr is None:
            apo_thr = a.high_ipsae_threshold if a.get_best_ipsae else a.high_iptm_threshold
        if a.binder_type == "protein" and metric >= apo_thr:
            try:
                apo_cif = f"{s_cif[:-4]}_apo.cif"
                _, am = self._fold(s_seq, apo_cif)
                apo_plddt = am["plddt"]
                holo_xyz, _ = get_ca_and_sequence(s_cif, "A")
                apo_xyz, _ = get_ca_and_sequence(apo_cif, "A")
                apo_rmsd = kabsch_rmsd(holo_xyz, apo_xyz)
                apo_ok = (apo_rmsd is not None and apo_rmsd < 2.5) and (apo_plddt is not None and apo_plddt > a.high_plddt_threshold)
                print(f"  Apo check: pLDDT={apo_plddt}, RMSD={apo_rmsd} -> {'pass' if apo_ok else 'fail'}")
            except Exception as e:
                print(f"  ⚠️  Apo check failed: {e}"); apo_ok = False
        elif a.binder_type == "protein":
            print(f"  ⏭️  Skipping apo fold (metric {metric:.3f} < apo threshold {apo_thr:.3f}); archiving on complex metrics")
        if not apo_ok:
            print("  ❌ High-quality design NOT saved (apo filter)"); return

        dirs = create_output_directories(self.save_dir)
        seed_val = a.mpnn_seed if a.mpnn_seed >= 0 else 111
        fname = generate_structure_filename(a.name, int(run_id), cycle + 1, s_idx,
                                            seed=seed_val, iptm=s_iptm, ipsae=s_ipsae, extension="cif")
        struct_path = os.path.join(dirs["structure_dir"], fname)
        __import__("shutil").copy2(s_cif, struct_path)

        yaml_path = os.path.join(dirs["yaml_dir"], fname.replace(".cif", ".yaml"))
        with open(yaml_path, "w") as f:
            yaml.dump({"binder": s_seq, "targets": self.target_chains,
                       "ligand_ccd": self.ligand_ccd, "ligand_smiles": self.ligand_smiles}, f)

        target_type = "protein" if self.target_chains else (
            "ligand" if (self.ligand_smiles or self.ligand_ccd) else ("nucleic" if self.nucleic_seqs else None))
        metrics_dict = create_metrics_dict(
            jobname=a.name, run_id=int(run_id), cycle=cycle + 1, seed=seed_val, mpnn_sample_idx=s_idx,
            binder_seq=s_seq,
            target_seq=a.protein_seqs or None, target_type=target_type,
            ligand_smiles=a.ligand_smiles or None, ligand_ccd=a.ligand_ccd or None,
            nucleic_seq=a.nucleic_seq or None, nucleic_type=a.nucleic_type if a.nucleic_seq else None,
            structure_path=struct_path, yaml_path=yaml_path,
            iptm=s_iptm, ipsae=s_ipsae, ipsae_min=sm.get("ipsae_min"),
            ipsae_max=sm.get("ipsae_max"), ipsae_mean=sm.get("ipsae_mean"),
            iptm_global=sm.get("iptm_global"),  # so iptm(pair) vs iptm_global vs ipsae are all visible
            binder_plddt=_norm01(bfactor_mean_for_chain(s_cif, "A")), complex_plddt=s_plddt,
            ptm=sm.get("ptm"), mpnn_temperature=alpha, mpnn_aa_bias=f"A:{alpha}" if a.alanine_bias else "",
            mpnn_model_type=model_type, alanine_count=s_ala,
            selection_metric="ipsae" if a.get_best_ipsae else "iptm",
            apo_plddt=apo_plddt, apo_rmsd=apo_rmsd,
        )
        save_to_csv(metrics_dict, get_csv_path(self.save_dir))
        print(f"  ✅ High-quality design saved: {fname}")

    # ------------------------------------------------------------------
    def _save_summary_metrics(self, all_run_metrics):
        a = self.args
        columns = ["run_id"]
        for i in range(a.num_cycles + 1):
            # column set matches boltz_ph/pipeline.py::_save_summary_metrics
            columns += [f"cycle_{i}_iptm", f"cycle_{i}_ipsae", f"cycle_{i}_plddt",
                        f"cycle_{i}_iplddt", f"cycle_{i}_alanine", f"cycle_{i}_sequence"]
        columns += ["best_iptm", "best_cycle", "best_plddt", "best_sequence"]
        df = pd.DataFrame(all_run_metrics)
        for col in columns:
            if col not in df.columns:
                df[col] = float("nan")
        df = df[[c for c in columns if c in df.columns]]
        out = os.path.join(self.save_dir, "summary_all_runs.csv")
        df.to_csv(out, index=False)
        print(f"\n✅ Summary saved to {out}")

    def _run_validation(self):
        a = self.args
        script = Path(__file__).parent.parent / "validation" / "run_validation.py"
        python = _validation_python(a.validate_with)
        cmd = [python, str(script), "--mode", a.validate_with,
               "--design-output-dir", self.save_dir, "--output-dir", self.save_dir,
               "--device", f"cuda:{a.gpu_id}",
               "--iptm-threshold", str(a.high_iptm_threshold),
               "--plddt-threshold", str(a.high_plddt_threshold)]
        if getattr(a, "template_path", ""):
            cmd += ["--template-path", a.template_path]
        # An antibody binder's framework has real germline homologs, so the validator
        # must give chain A an MSA too — scoring an antibody single-sequence collapses
        # iPTM (cAb-Lys3 measured 0.18 single-seq -> 0.83 with a binder MSA). Sent only
        # to the validators that implement it (af3/boltz/protenix).
        if a.binder_type == "antibody" and a.validate_with in ("af3", "boltz", "protenix"):
            cmd += ["--msa-binder"]
        env = os.environ.copy()
        if a.validate_with == "af3":
            af3_env = str(Path(__file__).parent.parent / ".conda" / "envs" / "af3")
            env["PATH"] = f"{af3_env}/bin:{env.get('PATH', '')}"
            env.setdefault("XLA_FLAGS", f"--xla_gpu_cuda_data_dir={af3_env}")
        print(f"\n{'='*50}\nRunning {a.validate_with} validation...\n{'='*50}")
        subprocess.run(cmd, env=env, check=True)

    def _generate_warmstart_seeds(self):
        """Cycle-0 warm start: fold N random-X binders + target with Boltz or AF3, MPNN each
        clean scaffold → coherent seed sequences (see esmfold2_ph/warmstart.py). Runs in the
        folder's env via subprocess. Returns a list[str|None] of length num_designs."""
        a = self.args
        folder = a.warmstart_model  # "boltz" | "af3"
        out = os.path.join(self.save_dir, "warmstart_seeds.json")
        os.makedirs(self.save_dir, exist_ok=True)
        root = Path(__file__).parent.parent
        if getattr(a, "warmstart_python", ""):
            python = a.warmstart_python
        elif folder == "af3":
            python = os.environ.get("AF3_PYTHON", str(root / ".conda" / "envs" / "af3" / "bin" / "python"))
        else:
            python = os.environ.get("BOLTZ_PYTHON", str(Path.home() / ".conda" / "envs" / "proteinhunter" / "bin" / "python"))
        cmd = [python, "-m", "esmfold2_ph.warmstart", "--folder", folder,
               "--n", str(a.num_designs), "--protein_seqs", a.protein_seqs or "",
               "--ligand_ccd", a.ligand_ccd or "",
               "--min_len", str(a.min_protein_length), "--max_len", str(a.max_protein_length),
               "--percent_X", str(a.percent_X), "--gpu_id", str(a.gpu_id), "--out", out]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        if folder == "af3":
            af3_env = str(root / ".conda" / "envs" / "af3")
            env["PATH"] = f"{af3_env}/bin:{env.get('PATH', '')}"
            env.setdefault("XLA_FLAGS", f"--xla_gpu_cuda_data_dir={af3_env}")
        print(f"\n{'='*50}\n{folder} warm-start ({python})...\n{'='*50}")
        subprocess.run(cmd, env=env, check=True)
        import json as _json
        return _json.load(open(out))

    def run_pipeline(self):
        warm_seeds = None
        if getattr(self.args, "warmstart_model", "none") != "none":
            warm_seeds = self._generate_warmstart_seeds()
        all_run_metrics = []
        for design_id in range(self.args.num_designs):
            print(f"\n{'='*55}\n=== Design Run {design_id}/{self.args.num_designs - 1} ===\n{'='*55}")
            ws = warm_seeds[design_id] if (warm_seeds and design_id < len(warm_seeds)) else None
            all_run_metrics.append(self._run_design_cycle(str(design_id), warm_seq=ws))
        self._save_summary_metrics(all_run_metrics)
        if getattr(self.args, "validate_with", "none") != "none":
            # Free the ESMFold2 model (24 GB ESMC) before validation so a different
            # framework (af3/JAX, boltz) doesn't OOM sharing the GPU.
            if self.args.validate_with != self.BACKEND and self.folder is not None:
                self.folder.cleanup(); self.folder = None
            self._run_validation()


# ---------------------------------------------------------------------------
def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _norm01(v):
    return (v / 100.0) if (v is not None and v > 1.0) else v


def _keep(v):
    """Preserve a genuine 0.0 while mapping an uncomputable metric to NaN."""
    return float("nan") if v is None else float(v)


def _f(v, nd: int = 3):
    return "n/a" if v is None else f"{float(v):.{nd}f}"


PROTENIX_PYTHON_DEFAULT = "/ssd/yehlin/envs/protenix/bin/python3.10"


def _validation_python(mode: str) -> str:
    root = Path(__file__).parent.parent
    if mode == "af3":
        return os.environ.get("AF3_PYTHON", str(root / ".conda" / "envs" / "af3" / "bin" / "python"))
    if mode == "af2":
        return os.environ.get("AF2_PYTHON", "/home/jupyter-yehlin/localcolabfold/colabfold-conda/bin/python")
    if mode == "protenix":
        return os.environ.get("PROTENIX_PYTHON",
                              PROTENIX_PYTHON_DEFAULT)
    if mode in ("boltz", "chai"):
        return os.environ.get("PROTEINHUNTER_PYTHON", sys.executable)
    return sys.executable  # esmfold2 self-validation runs in this env
