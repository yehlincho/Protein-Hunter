"""Does AF3 accept a ColabFold MMseqs2 a3m, and does it beat single-sequence?

AF3's JSON schema has unpairedMsa/pairedMsa per protein chain. alphafold3/data/
pipeline.py:510 shows that if unpaired_msa, paired_msa AND templates are all set
(empty string / empty list count as "set"), the pipeline skips its own jackhmmer
search and uses what it was handed. So a ColabFold a3m can be dropped straight in
without touching the 627 GB local DBs.

Two conditions, same target, same weights, same recycles:
  single   -> unpairedMsa ""           (AF3 builds a depth-1 MSA from the query)
  colabfold-> unpairedMsa <a3m text>   (5110 seqs from api.colabfold.com)

Two seeds per condition so a condition effect can be told apart from sampling
noise. Monomer first (pLDDT/pTM), then the PD-L1 + 86-aa designed binder complex
(ipTM too); the binder chain is always single-sequence in both conditions, so the
only thing that changes is the target chain's MSA.

  AF3_ENV=/home/jupyter-yehlin/ProteinHunter/.conda/envs/af3
  CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
    conda run --prefix "$AF3_ENV" env PATH="${AF3_ENV}/bin:$PATH" \
    XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" python bench_af3_msa.py
"""
import os, sys, json, time, shutil, datetime

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import alphafold3.cpp  # noqa: F401  must import before the rest of alphafold3
sys.path.insert(0, "/home/jupyter-yehlin/ProteinHunter")
from pathlib import Path
import numpy as np
from alphafold3.data import pipeline
import jax
from af3_ph.pipeline import make_model_config, ModelRunner, Input, predict_structure

HERE = Path(__file__).resolve().parent

# 114-aa PD-L1 ectodomain, the same constant the boltz example uses.
PDL1 = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
        "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")

# The complex uses the exact 118-aa target the binder below was designed against
# (results/of3_pdl1/high_quality_designs.csv), so a low ipTM would mean the MSA
# hurt rather than that the pair was never meant to dock.
PDL1_TARGET118 = ("TVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
                  "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYAAA")
BINDER = ("SVTVKIIAGENKDEKVVSFNVSGLGTETKDVTITLSDGSKIELTVTVTRLPSSSTPIYKVTVTPKETGKE"
          "YTTLVLEGETKTIVLD")  # 86 aa, ipTM 0.759 under of3

SEEDS = [1, 2]
N_RECYCLES = 10

MSA_MONOMER = HERE / "msas" / "A_env" / "msa.a3m"
MSA_TARGET118 = HERE / "msas" / "T_env" / "msa.a3m"


def a3m_depth(text):
    return sum(1 for line in text.splitlines() if line.startswith(">"))


def protein(chain_id, seq, msa_text):
    """One protein chain. msa_text='' means single-sequence."""
    return {"protein": {"id": chain_id, "sequence": seq,
                        "unpairedMsa": msa_text, "pairedMsa": "",
                        "templates": []}}


def run(name, chains, runner, cfg):
    js = json.dumps([{"name": name, "sequences": chains, "modelSeeds": SEEDS,
                      "dialect": "alphafold3", "version": 1}])
    t0 = time.time()
    fi = pipeline.DataPipeline(cfg).process(Input.from_json(js))
    results = predict_structure(fold_input=fi, model_runner=runner,
                                buckets=(256, 512, 768, 1024),
                                conformer_max_iterations=None,
                                print_all_paired_species=False)
    wall = time.time() - t0
    out = []
    for rs in results:
        r = rs.inference_results[0]
        out.append({
            "seed": rs.seed,
            # AF3 writes per-atom pLDDT into the B-factor column.
            "plddt": float(np.mean(r.predicted_structure.atom_b_factor)),
            "ptm": float(r.metadata["ptm"]),
            "iptm": (None if r.metadata.get("iptm") is None
                     else float(r.metadata["iptm"])),
            "ranking_score": float(r.metadata.get("ranking_score", float("nan"))),
        })
    return out, wall


def main():
    model_dir = Path.home() / "alphafold3" / "models"
    db = Path.home() / "alphafold3" / "alphafold3_data_save"
    # Every DB path points at a nonexistent file on purpose: with MSAs and
    # templates supplied the pipeline never opens them, so a crash here would
    # prove AF3 had silently fallen back to jackhmmer.
    cfg = pipeline.DataPipelineConfig(
        jackhmmer_binary_path=shutil.which("jackhmmer"),
        nhmmer_binary_path=shutil.which("nhmmer"),
        hmmalign_binary_path=shutil.which("hmmalign"),
        hmmsearch_binary_path=shutil.which("hmmsearch"),
        hmmbuild_binary_path=shutil.which("hmmbuild"),
        small_bfd_database_path=str(db / "x"), mgnify_database_path=str(db / "x"),
        uniprot_cluster_annot_database_path=str(db / "x"),
        uniref90_database_path=str(db / "x"),
        ntrna_database_path=str(db / "x"), rfam_database_path=str(db / "x"),
        rna_central_database_path=str(db / "x"), pdb_database_path=str(db / "x"),
        seqres_database_path=str(db / "x"), jackhmmer_n_cpu=1, nhmmer_n_cpu=1,
        max_template_date=datetime.date.fromisoformat("2025-01-01"))

    mono_a3m = MSA_MONOMER.read_text()
    print(f"[msa] monomer a3m {MSA_MONOMER} depth={a3m_depth(mono_a3m)}", flush=True)
    tgt_a3m = MSA_TARGET118.read_text() if MSA_TARGET118.exists() else None
    if tgt_a3m:
        print(f"[msa] target118 a3m depth={a3m_depth(tgt_a3m)}", flush=True)
    else:
        print("[msa] target118 a3m MISSING - complex MSA arm will be skipped", flush=True)

    runner = ModelRunner(
        config=make_model_config(flash_attention_implementation="triton",
                                 num_diffusion_samples=1,
                                 num_recycles=N_RECYCLES,
                                 return_embeddings=False),
        device=jax.devices("gpu")[0], model_dir=model_dir)

    jobs = [
        ("monomer", "single", [protein("A", PDL1, "")]),
        ("monomer", "colabfold", [protein("A", PDL1, mono_a3m)]),
    ]
    if tgt_a3m:
        jobs += [
            ("complex", "single",
             [protein("A", BINDER, ""), protein("B", PDL1_TARGET118, "")]),
            ("complex", "colabfold",
             [protein("A", BINDER, ""), protein("B", PDL1_TARGET118, tgt_a3m)]),
        ]

    rows = []
    for system, cond, chains in jobs:
        print(f"\n########## {system} / {cond} ##########", flush=True)
        try:
            res, wall = run(f"{system}_{cond}", chains, runner, cfg)
        except Exception as e:
            print(f"!!! FAILED {system}/{cond}: {type(e).__name__}: {e}", flush=True)
            rows.append({"system": system, "condition": cond, "seed": None,
                         "error": f"{type(e).__name__}: {e}"})
            continue
        for r in res:
            r.update(system=system, condition=cond, wall_s_for_both_seeds=round(wall, 1))
            rows.append(r)
            ip = "n/a" if r["iptm"] is None else f"{r['iptm']:.4f}"
            print(f"RESULT {system:8s} {cond:10s} seed={r['seed']} "
                  f"pLDDT={r['plddt']:.2f} pTM={r['ptm']:.4f} ipTM={ip}", flush=True)

    (HERE / "results.json").write_text(json.dumps(rows, indent=2))

    print("\n=== summary ===")
    print(f"{'system':10s}{'condition':12s}{'seed':>6s}{'pLDDT':>9s}{'pTM':>9s}{'ipTM':>9s}")
    for r in rows:
        if r.get("error"):
            print(f"{r['system']:10s}{r['condition']:12s}  ERROR {r['error'][:60]}")
            continue
        ip = "n/a" if r["iptm"] is None else f"{r['iptm']:.4f}"
        print(f"{r['system']:10s}{r['condition']:12s}{r['seed']:>6d}"
              f"{r['plddt']:>9.2f}{r['ptm']:>9.4f}{ip:>9s}")


if __name__ == "__main__":
    main()
