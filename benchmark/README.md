# benchmark/ — v2 benchmarks

A **new, separate home for the v2 benchmarks only**. Nothing was moved here from the
existing benchmark work; the legacy locations below are still live and still referenced
by scripts elsewhere in the repo.

Scope: measurements that justify a v2 change — a speedup, a default, an initialisation.
Campaign results and the paper's figures do not belong here.

```
benchmark/
├── speed/   wall-clock measurements (what a setting costs)
├── init/    cycle-0 initialisation studies (what a seed produces)
└── results/ outputs, one subdirectory per run
```

## What is here

| script | question it answers | needs GPU |
|---|---|:--:|
| `speed/bench_af3_recycles.py` | How long is one AF3 fold at 10 vs 5 vs 3 recycles, warm weights, `triton` vs `xla` attention? | yes, **idle** |
| `init/init_diversity.py` | Do `percent_X` and `softmax(Gumbel)` cycle-0 seeds differ in structural diversity and fold character? | no — reads existing PDBs |

### `speed/bench_af3_recycles.py`
Sweeps `{10, 5, 3}` recycles × `{triton, xla}` attention on the 114-aa PD-L1 monomer, so
results are directly comparable to the af3 row in `results/speed_check/raw_timings.csv`.
Weights load once per config; the first fold absorbs that config's XLA compile and is
reported separately, never averaged in.

AF3 is latency-bound on many small kernels, so **a contended GPU inflates every number**.
Absolute s/fold is only meaningful on an idle device; ratios within one run survive
contention because all configs share it.

```bash
AF3_ENV="$(pwd)/.conda/envs/af3"
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  conda run --prefix "$AF3_ENV" \
  env PATH="${AF3_ENV}/bin:$PATH" XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
  python benchmark/speed/bench_af3_recycles.py
```

`PATH` must be set with `env` *inside* `conda run`: the system `ptxas` is CUDA 11.8 while
the af3 env is 12.6, and the mismatch fails at compile time.

### `init/init_diversity.py`
Compares cycle-0 seed folds between the two initialisations. Diversity is the mean
pairwise TM-score **within** an arm (binder chain A only, USalign, normalised by the
shorter chain so unequal binder lengths stay comparable) — **low TM = more diverse**.
Also reports Rg, helix %, hydrophobic %, and `broken%`, the fraction of CA-CA virtual
bonds more than 1 Å off the physical 3.8 Å, which is the spaghetti-backbone signature.

```bash
python benchmark/init/init_diversity.py
```

**Current limitation: only 1TNF has both arms on disk** (26 `percent_X`, 23 `gumbel`), and
they come from two separate campaign runs rather than one controlled experiment — same
driver, same target, same length range, but matched seeds were not verified. The
`results_boltz/gscan_*` sweep covers 10 Gumbel scales at **N=1 each**, which is too few for
a pairwise statistic. A clean multi-target answer needs a fresh cycle-0-only run with both
arms sharing one seed set.

## Legacy benchmark locations (not moved, not v2)

| path | what it is |
|---|---|
| `campaigns/benchmark/run_benchmark_ligand.py` | protein–small molecule set: CCD **IAI, FAD, SAM, OQO**; 40 seeds × 6 cycles, 150 aa |
| `results/benchmark_ligand/` | its outputs, plus `paper_results.ipynb` |
| `campaigns/benchmark/run_benchmark_af3.py` | AF3 arm of the ligand benchmark |
| `results/speed_check/` | Aug 2026 cross-backend speed check — **stale**, see below |
| `results_boltz/bench_{baseline_fp32,bf16,tf32,tf32_bf16}/` | Sep 2026 Boltz precision sweep behind the 1.39×/1.56× figures |
| `optimization/plan.md`, `breakdown.md` | the full benchmark-matrix design and its GPU-hour costing |

`results/speed_check/speed_check.md` should not be quoted as-is: its boltz2 row predates
the bf16 fix, and its af3 row used `xla` attention while the designer defaults to `triton`.
OpenFold3 and Protenix are absent from it entirely.

⚠️ `campaigns/benchmark/run_benchmark_ligand.py` currently **fails on launch** — it invokes
`boltz_ph/design_advanced.py`, which was renamed to `boltz_ph_atp/design_atp.py`. Nine other
scripts share the same stale path.
