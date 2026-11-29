"""
Cycle-0 warm-start generator for the ESMFold2 designer.

Folds N random, percent_X-masked binders + target with a chosen folder
(**Boltz-2** or **AlphaFold3**), runs LigandMPNN on each scaffold, and writes the
resulting **coherent binder sequences** to JSON. The ESMFold2 designer then seeds
each design run from one of these instead of a random-X seed.

Runs inside the folder's own conda env (Boltz → `proteinhunter`; AF3 → `af3`),
invoked by esmfold2_ph.pipeline via subprocess. Empirically the **Boltz** warm
start converges far faster / higher than an esmfold2-only random cycle-0 (PD-L1:
3/4 designs ≥0.70 iPTM, 2/4 at cycle 1, vs 1/4 at cycle 6). **AF3** warm start is
exposed for comparison but tends to be weaker — AF3 produces tangled backbones
from X-masked seeds (see results/cycle0_scan/analysis.md).

    <folder-env>/python -m esmfold2_ph.warmstart --folder boltz|af3 --n 4 \
        --protein_seqs <SEQ> --min_len 60 --max_len 80 --percent_X 90 --out warm.json
"""

import argparse
import json
import os
import random
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "boltz_ph"))

# Env-agnostic helpers (no Boltz/AF3 import needed for these)
from esmfold2_ph.model_utils import sample_seq, design_sequence, cif_to_pdb, smart_split  # noqa: E402
from LigandMPNN.wrapper import LigandMPNNWrapper  # noqa: E402


def _fold_boltz(a, targets, ligands, tmp_dir):
    """Yield (design_idx, pdb_path) folding random-X binders + target with Boltz-2."""
    from pathlib import Path
    from boltz_ph.model_utils import get_boltz_model, run_prediction, load_canonicals, save_pdb
    device = f"cuda:{a.gpu_id}"
    ccd_path = Path("~/.boltz/mols").expanduser()
    ccd_lib = load_canonicals(str(ccd_path))
    model = get_boltz_model(
        checkpoint=str(Path("~/.boltz/boltz2_conf.ckpt").expanduser()),
        predict_args={"recycling_steps": 3, "sampling_steps": 200, "diffusion_samples": 1,
                      "write_confidence_summary": True, "write_full_pae": False,
                      "write_full_pde": False, "max_parallel_samples": 1},
        device=device, model_version="boltz2", no_potentials=True, grad_enabled=False)
    cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
    for d in range(a.n):
        random.seed(a.seed + d)
        binder = sample_seq(random.randint(a.min_len, a.max_len), "protein", exclude_P=False, frac_X=a.percent_X / 100)
        seqs = [{"protein": {"id": ["A"], "sequence": binder, "msa": "empty"}}]
        i = 0
        for t in targets:
            seqs.append({"protein": {"id": [cid[i]], "sequence": t, "msa": "empty"}}); i += 1
        for lg in ligands:
            seqs.append({"ligand": {"id": [cid[i]], "ccd": lg}}); i += 1
        out, struct, _ = run_prediction({"sequences": seqs}, "A", boltz_model=model, ccd_lib=ccd_lib,
                                        ccd_path=ccd_path, device=device, boltz_model_version="boltz2")
        pdb = str(tmp_dir / f"warm_d{d}.pdb")
        save_pdb(struct, out["coords"], out["plddt"].detach().cpu().numpy()[0], pdb)
        yield d, pdb


def _fold_af3(a, targets, ligands, tmp_dir):
    """Yield (design_idx, pdb_path) folding random-X binders + target with AlphaFold3."""
    import datetime, shutil
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(a.gpu_id))
    import alphafold3.cpp  # noqa: F401  (must import before others)
    from pathlib import Path
    from alphafold3.data import pipeline as af3pipe
    import jax
    from af3_ph.pipeline import make_model_config, ModelRunner, Input, predict_structure, write_outputs
    db = Path.home() / "alphafold3" / "alphafold3_data_save"
    cfg = af3pipe.DataPipelineConfig(
        jackhmmer_binary_path=shutil.which('jackhmmer'), nhmmer_binary_path=shutil.which('nhmmer'),
        hmmalign_binary_path=shutil.which('hmmalign'), hmmsearch_binary_path=shutil.which('hmmsearch'),
        hmmbuild_binary_path=shutil.which('hmmbuild'),
        small_bfd_database_path=str(db / 'x'), mgnify_database_path=str(db / 'x'),
        uniprot_cluster_annot_database_path=str(db / 'x'), uniref90_database_path=str(db / 'x'),
        ntrna_database_path=str(db / 'x'), rfam_database_path=str(db / 'x'),
        rna_central_database_path=str(db / 'x'), pdb_database_path=str(db / 'x'),
        seqres_database_path=str(db / 'x'), jackhmmer_n_cpu=1, nhmmer_n_cpu=1,
        max_template_date=datetime.date.fromisoformat('2025-01-01'))
    predictor = ModelRunner(config=make_model_config(flash_attention_implementation="xla",
                            num_diffusion_samples=1, num_recycles=10, return_embeddings=False),
                            device=jax.devices('gpu')[0], model_dir=Path.home() / "alphafold3" / "models")
    cid = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
    for d in range(a.n):
        random.seed(a.seed + d)
        binder = sample_seq(random.randint(a.min_len, a.max_len), "protein", exclude_P=False, frac_X=a.percent_X / 100)
        seqs = [{"protein": {"id": "A", "sequence": binder, "unpairedMsa": "", "pairedMsa": "", "templates": []}}]
        i = 0
        for t in targets:
            seqs.append({"protein": {"id": cid[i], "sequence": t, "unpairedMsa": "", "pairedMsa": "", "templates": []}}); i += 1
        for lg in ligands:
            seqs.append({"ligand": {"id": cid[i], "ccdCodes": [lg]}}); i += 1
        js = json.dumps([{"name": f"warm_d{d}", "sequences": seqs, "modelSeeds": [1],
                          "dialect": "alphafold3", "version": 1}])
        fi = Input.from_json(js); fi = af3pipe.DataPipeline(cfg).process(fi)
        res = predict_structure(fold_input=fi, model_runner=predictor, buckets=(256, 512),
                                conformer_max_iterations=None, print_all_paired_species=False)
        write_outputs(res, output_dir=str(tmp_dir), name=f"warm_d{d}")
        cif = str(tmp_dir / f"warm_d{d}.cif")
        pdb = cif_to_pdb(cif, str(tmp_dir / f"warm_d{d}.pdb"))
        yield d, pdb


def main():
    p = argparse.ArgumentParser(description="Cycle-0 warm-start seed generator for ESMFold2 designer")
    p.add_argument("--folder", default="boltz", choices=["boltz", "af3"], help="model to fold cycle-0 with")
    p.add_argument("--n", type=int, required=True, help="number of warm-start sequences (= num_designs)")
    p.add_argument("--protein_seqs", default="", type=str, help="target protein sequence(s), ':' separated")
    p.add_argument("--ligand_ccd", default="", type=str)
    p.add_argument("--min_len", type=int, default=100)
    p.add_argument("--max_len", type=int, default=150)
    p.add_argument("--percent_X", type=int, default=90)
    p.add_argument("--mpnn_model", default="soluble_mpnn", type=str)
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--seed", type=int, default=500)
    p.add_argument("--out", required=True, type=str)
    a = p.parse_args()

    from pathlib import Path
    targets = smart_split(a.protein_seqs) if a.protein_seqs else []
    ligands = smart_split(a.ligand_ccd) if a.ligand_ccd else []
    tmp_dir = Path(a.out).parent / f"{a.folder}_warmstart_pdb"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # AF3 (JAX) holds the GPU, so run LigandMPNN on CPU there; Boltz frees enough to share.
    mpnn = LigandMPNNWrapper("./LigandMPNN/run.py", python=sys.executable,
                             gpu_id=(None if a.folder == "af3" else a.gpu_id),
                             force_cpu=(a.folder == "af3"))
    mtype = "ligand_mpnn" if ligands else a.mpnn_model
    fold_iter = _fold_af3 if a.folder == "af3" else _fold_boltz

    warm = [None] * a.n
    for d, pdb in fold_iter(a, targets, ligands, tmp_dir):
        try:
            des, _ = design_sequence(mpnn, mtype, pdb, chains_to_design="A",
                                     omit_AA="C,P", temperature=0.1, num_samples=1, seed=111 + d)
            warm[d] = des[0].split(":")[0].split("/")[0]  # chain A only
            print(f"[warmstart:{a.folder}] design {d}: fold->MPNN binder len={len(warm[d])}", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()

    json.dump(warm, open(a.out, "w"))
    print(f"[warmstart:{a.folder}] wrote {sum(x is not None for x in warm)}/{a.n} seeds to {a.out}", flush=True)


if __name__ == "__main__":
    main()
