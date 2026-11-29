"""AF3 recycle sweep: how long is one fold at 3 vs 10 recycles, warm weights?

Measures steady-state s/fold. Weights load once per config; the first fold of each
config absorbs the XLA compile for that graph and is reported separately, never
averaged in. Run on a GPU that is otherwise idle -- AF3 is latency-bound on many
small kernels, so a contended SM inflates every number.

  CUDA_VISIBLE_DEVICES=0 python bench_af3_recycles.py
"""
import os, sys, time, json, shutil, datetime

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # cuda:N must match nvidia-smi

import alphafold3.cpp  # noqa: F401  must import before the others
sys.path.insert(0, "/home/jupyter-yehlin/ProteinHunter")
from pathlib import Path
from alphafold3.data import pipeline
import jax
from af3_ph.pipeline import make_model_config, ModelRunner, Input, predict_structure

# Same 114-aa PD-L1 ectodomain monomer as results/speed_check, so the numbers are
# directly comparable to the 15.6 s af3 row in raw_timings.csv.
SEQ = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
       "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")

N_WARM = 3  # timed folds after the compile fold

model_dir = Path.home() / "alphafold3" / "models"
db = Path.home() / "alphafold3" / "alphafold3_data_save"
cfg = pipeline.DataPipelineConfig(
    jackhmmer_binary_path=shutil.which("jackhmmer"),
    nhmmer_binary_path=shutil.which("nhmmer"),
    hmmalign_binary_path=shutil.which("hmmalign"),
    hmmsearch_binary_path=shutil.which("hmmsearch"),
    hmmbuild_binary_path=shutil.which("hmmbuild"),
    small_bfd_database_path=str(db / "x"), mgnify_database_path=str(db / "x"),
    uniprot_cluster_annot_database_path=str(db / "x"), uniref90_database_path=str(db / "x"),
    ntrna_database_path=str(db / "x"), rfam_database_path=str(db / "x"),
    rna_central_database_path=str(db / "x"), pdb_database_path=str(db / "x"),
    seqres_database_path=str(db / "x"), jackhmmer_n_cpu=1, nhmmer_n_cpu=1,
    max_template_date=datetime.date.fromisoformat("2025-01-01"))

js = json.dumps([{"name": "bench",
                  "sequences": [{"protein": {"id": "A", "sequence": SEQ,
                                             "unpairedMsa": "", "pairedMsa": "",
                                             "templates": []}}],
                  "modelSeeds": [1], "dialect": "alphafold3", "version": 1}])

jax_dev = jax.devices("gpu")[0]
rows = []

# triton is the designer's default (af3_ph/designer.py:664); xla is what the Aug
# speed_check used. Sweeping both separates the attention effect from the recycle
# effect instead of confounding them.
for attn in ("triton", "xla"):
    for n_rec in (10, 5, 3):
        t0 = time.time()
        predictor = ModelRunner(
            config=make_model_config(flash_attention_implementation=attn,
                                     num_diffusion_samples=1, num_recycles=n_rec,
                                     return_embeddings=False),
            device=jax_dev, model_dir=model_dir)
        load_s = time.time() - t0

        folds = []
        for i in range(N_WARM + 1):
            t = time.time()
            fi = pipeline.DataPipeline(cfg).process(Input.from_json(js))
            predict_structure(fold_input=fi, model_runner=predictor,
                              buckets=(256, 512, 768, 1024),
                              conformer_max_iterations=None,
                              print_all_paired_species=False)
            folds.append(time.time() - t)

        compile_s, warm = folds[0], folds[1:]
        steady = sum(warm) / len(warm)
        rows.append((attn, n_rec, load_s, compile_s, steady, min(warm), max(warm)))
        print(f"{attn:7s} rec={n_rec:<3d} load={load_s:6.1f}s  "
              f"compile_fold={compile_s:6.1f}s  steady={steady:5.2f}s  "
              f"(min {min(warm):.2f} / max {max(warm):.2f})", flush=True)
        del predictor

print("\n=== s/fold, steady state, warm weights ===")
print(f"{'attn':8s}{'recycles':>10s}{'s/fold':>10s}{'vs rec=10':>12s}")
base = {a: next(r[4] for r in rows if r[0] == a and r[1] == 10) for a in ("triton", "xla")}
for attn, n_rec, _, _, steady, _, _ in rows:
    print(f"{attn:8s}{n_rec:>10d}{steady:>10.2f}{base[attn] / steady:>11.2f}x")
