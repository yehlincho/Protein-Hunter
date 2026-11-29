"""
Dual-target design — Phase 1 (Boltz), runs in the Boltz env (`proteinhunter`).

For each of N designs: seed a random-X binder, fold it against **target A** with
Boltz-2 (clean scaffolds), then run `phase1_cycles` of LigandMPNN→refold-vs-A,
keeping the best by iptm_A. Writes each best A-binder sequence + its A-complex
PDB so the ESMFold2 phase-2 (tied dual) picks up from a strong, well-folded
A-binder instead of a weak esmfold2 cycle-0.

    <boltz-env>/python -m esmfold2_ph.dual_phase1 --n 8 --protein_seqs <SEQ_A> \
        --min_len 60 --max_len 80 --percent_X 90 --phase1_cycles 3 \
        --gpu_id 0 --pdb_dir <dir> --out phase1.json
"""

import argparse
import json
import os
import random
import re
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "boltz_ph"))

from esmfold2_ph.model_utils import sample_seq, smart_split  # noqa: E402
from LigandMPNN.wrapper import LigandMPNNWrapper  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Dual-target Phase-1 (Boltz) A-binder optimizer")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--protein_seqs", required=True, type=str, help="target A sequence(s), ':' separated")
    p.add_argument("--target_b", default="", type=str, help="target B sequence(s) — for MSA gen (a3m) reused by phase-2")
    p.add_argument("--msa_dir", default="", type=str, help="dir to write target MSAs (npz+a3m)")
    p.add_argument("--min_len", type=int, default=60)
    p.add_argument("--max_len", type=int, default=80)
    p.add_argument("--percent_X", type=int, default=90)
    p.add_argument("--phase1_cycles", type=int, default=3)
    p.add_argument("--num_mpnn_samples", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--seed", type=int, default=500)
    p.add_argument("--pdb_dir", required=True, type=str)
    p.add_argument("--out", required=True, type=str)
    a = p.parse_args()

    from pathlib import Path
    from boltz_ph.model_utils import (get_boltz_model, run_prediction, load_canonicals,
                             save_pdb, design_sequence, process_msa)

    device = f"cuda:{a.gpu_id}"
    ccd_path = Path("~/.boltz/mols").expanduser()
    ccd_lib = load_canonicals(str(ccd_path))
    model = get_boltz_model(
        checkpoint=str(Path("~/.boltz/boltz2_conf.ckpt").expanduser()),
        predict_args={"recycling_steps": 3, "sampling_steps": 200, "diffusion_samples": 1,
                      "write_confidence_summary": True, "write_full_pae": False,
                      "write_full_pde": False, "max_parallel_samples": 1},
        device=device, model_version="boltz2", no_potentials=True, grad_enabled=False)
    mpnn = LigandMPNNWrapper("./LigandMPNN/run.py", python=sys.executable, gpu_id=a.gpu_id)
    targets = smart_split(a.protein_seqs)
    targets_b = smart_split(a.target_b) if a.target_b else []
    cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
    os.makedirs(a.pdb_dir, exist_ok=True)

    # ---- Generate target MSAs once (mmseqs): npz drives Boltz here, a3m reused by ESMFold2 phase-2 ----
    msa_dir = Path(a.msa_dir) if a.msa_dir else Path(a.pdb_dir).parent / "target_msa"
    msa_dir.mkdir(parents=True, exist_ok=True)
    msa_npz_a, msa_a3m_a, msa_npz_b, msa_a3m_b = [], [], [], []
    for i, s in enumerate(targets):
        npz = process_msa(f"tgtA{i}", s, msa_dir)
        msa_npz_a.append(str(npz)); msa_a3m_a.append(str(Path(npz).with_name("msa.a3m")))
        print(f"[phase1:boltz] MSA target A{i}: {npz}", flush=True)
    for i, s in enumerate(targets_b):
        npz = process_msa(f"tgtB{i}", s, msa_dir)
        msa_npz_b.append(str(npz)); msa_a3m_b.append(str(Path(npz).with_name("msa.a3m")))
        print(f"[phase1:boltz] MSA target B{i}: {npz}", flush=True)

    def build(binder):
        seqs = [{"protein": {"id": ["A"], "sequence": binder, "msa": "empty"}}]
        for i, t in enumerate(targets):
            seqs.append({"protein": {"id": [cid[i]], "sequence": t, "msa": msa_npz_a[i]}})
        return {"sequences": seqs}

    def fold_vs_a(binder, pdb):
        out, struct, _ = run_prediction(build(binder), "A", boltz_model=model, ccd_lib=ccd_lib,
                                        ccd_path=ccd_path, device=device, boltz_model_version="boltz2")
        save_pdb(struct, out["coords"], out["plddt"].detach().cpu().numpy()[0], pdb)
        pcm = out["pair_chains_iptm"]
        iptm = float(np.max([max(float(pcm[0][i]), float(pcm[i][0])) for i in range(1, len(pcm))])) if len(pcm) > 1 else 0.0
        return iptm

    results = []
    for d in range(a.n):
        random.seed(a.seed + d)
        seq = sample_seq(random.randint(a.min_len, a.max_len), "protein", exclude_P=False, frac_X=a.percent_X / 100)
        pdb = os.path.join(a.pdb_dir, f"phase1_d{d}.pdb")
        iptm = fold_vs_a(seq, pdb)
        for cyc in range(a.phase1_cycles):
            des, _ = design_sequence(mpnn, "soluble_mpnn", pdb, chains_to_design="A", omit_AA="C",
                                     temperature=a.temperature, num_samples=a.num_mpnn_samples,
                                     seed=111 + d * 100 + cyc)
            best = None
            for s in des:
                s = s.split(":")[0].split("/")[0]
                if re.search(r"(.)\1{5}", s):
                    continue
                cand_pdb = os.path.join(a.pdb_dir, f"phase1_d{d}_c{cyc}.pdb")
                it = fold_vs_a(s, cand_pdb)
                if best is None or it > best[1]:
                    best = (s, it, cand_pdb)
            if best is None:
                continue
            seq, iptm = best[0], best[1]
            import shutil; shutil.copy2(best[2], pdb)
            print(f"[phase1:boltz] design {d} cycle {cyc+1}: iptm_A={iptm:.3f}", flush=True)
        results.append({"seq": seq, "a_pdb": pdb, "iptm_A": iptm})
        print(f"[phase1:boltz] design {d} DONE: iptm_A={iptm:.3f} len={len(seq)}", flush=True)

    out = {"designs": results, "msa_a3m_a": msa_a3m_a, "msa_a3m_b": msa_a3m_b}
    json.dump(out, open(a.out, "w"))
    print(f"[phase1:boltz] wrote {len(results)} A-binders + target MSAs to {a.out}", flush=True)


if __name__ == "__main__":
    main()
