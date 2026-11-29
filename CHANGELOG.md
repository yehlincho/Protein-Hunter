# Changelog
All notable changes to this project will be documented in this file.

## [Unreleased]

### Fixed
- **Homo-repeat filter could deadlock a design run.** The pre-filter that skips sequences
  with 6+ identical consecutive residues ran inside the sample loop and could reject every
  sample in a cycle. With nothing predicted, the best structure never updated, so the next
  cycle redesigned onto the same bad structure and was rejected identically — runs span
  indefinitely at 0 designs while holding a GPU (observed: 9 h, "Run 24, Cycle 6", no
  output). Filtering now happens before the loop and can never empty a cycle: if every
  sample is a homo-repeat the cycle predicts anyway and says so.
  `boltz_ph/pipeline.py`.
- **Boltz-2 ran in fp32 instead of bf16.** `run_prediction()` calls
  `boltz_model.predict_step()` directly, bypassing Lightning's `Trainer` and therefore the
  `precision="bf16-mixed"` that upstream boltz sets for boltz2
  (github.com/jwohlwend/boltz, `src/boltz/main.py:1149`). Inference is now wrapped in
  `torch.autocast("cuda", bfloat16)` for boltz2 and left in fp32 for boltz1, matching
  upstream. Measured on the TNF-α trimer + 85 aa binder, one model load, same input:
  **44.63 → 32.11 s/prediction (1.39×)**. Revert: `PH_AUTOCAST=off`.
  `boltz_ph/model_utils.py`.
- **OpenFold3 multi-seed scoring used one seed.** `of3_ph/folding.py` hardcoded the model
  seed to 42; the `seed` argument only reached the query dict, which does not drive
  sampling. Every "different seed" returned a bit-identical structure. The runner now takes
  a real `model_seed` that sets `experiment_settings.seeds`, the output path follows it, and
  the cached runner is keyed on it (loop seed-outer / design-inner so the checkpoint loads
  once per seed, not once per prediction). `of3_ph/folding.py`.

### Added
- **`--init_mode {random,gumbel}`** — how the binder is seeded for the **cycle-0 structure
  prediction only**. From cycle 1 on the binder is always the discrete one-hot sequence
  MPNN designed; the Gumbel init never re-fires and never overwrites a designed sequence.
  Default `random`, so existing campaigns are unchanged.
  - `random` — `percent_X` UNK placeholders + random amino acids (the long-standing path).
  - `gumbel` — `res_type` seeded with `softmax(scale · Gumbel)` over the 20 canonical amino
    acids, as in BoltzDesign / BoltzHunter (`boltzhunter/pose.py::_gumbel_res_type`).
- **`--gumbel_scale`** (default 2.0), **`--gumbel_omit`** (default `C`), **`--gumbel_seed`**.
  BoltzHunter uses 2.0 for protein targets and 1.0 for ligand/metal. Scale controls how
  committed the seed is: at 1.0 each position is a ~41% blur over 19 amino acids, at 3.0 it
  is ~78% one-hot.
- **`--min_gumbel_scale` / `--max_gumbel_scale`** — draw a fresh scale per design run,
  overriding `--gumbel_scale`. Mirrors the existing `--min/--max_percent_X`. Seed structures
  vary substantially with scale, so sampling a range explores more starting folds.
- **`PH_MATMUL_PRECISION`** — override `torch.set_float32_matmul_precision`. Default
  `highest`, matching upstream (`src/boltz/main.py:1046`). `high` (TF32) measures 1.50× on
  its own and 1.56× stacked with bf16, but it is a deviation from upstream, so it is opt-in.

### Measured
TNF-α trimer + 85 aa binder, one model load, 2 timed predictions per config
(`campaigns/aiproteins/bench_one_prediction.py`):

| config | matmul | autocast | s/pred | speedup |
|---|---|---|---|---|
| previous ProteinHunter default | highest | off | 44.63 | 1.00× |
| TF32 only | high | off | 29.74 | 1.50× |
| **bf16 (= upstream boltz2)** | highest | bf16 | **32.11** | **1.39×** |
| bf16 + TF32 | high | bf16 | 28.64 | 1.56× |

Gumbel vs random initialisation, 1,007 designs scored by OpenFold3 (out of loop):

| init | scored | > OF3 0.5 | rate |
|---|---|---|---|
| `softmax(Gumbel)` | 907 | 94 | **10.4%** |
| `percent_X` random | 100 | 4 | 4.0% |

Fisher exact OR 2.77, p = 0.046.

### Performance — v2 vs. original
Per-component measurements on an A100. **No end-to-end v1-vs-v2 campaign has been timed**,
so these rows should not be multiplied into a single headline number.

| component | original | v2 | speedup |
|---|---|---|---|
| Boltz-2 inference (bf16) | 44.63 s/pred | **32.11 s** | **1.39×** |
| Boltz-2 inference (bf16 + TF32, opt-in) | 44.63 s/pred | **28.64 s** | **1.56×** |
| Protenix fold (warm weights) | 85.7 s | **19.6 s** | **4.4×** |
| Protenix fold (MSA cache) | 747 s | **100 s** | **7.5×** |
| Protenix `fold_batch`, n=3 | ~270 s | **129.5 s** | **2.1×** |
| AF3 XLA compile inside the loop | 122 s per bucket | **0 s** (prepaid) | — |

Warm weights are now the default for every in-process backend (AF3, Boltz-1/2, Boltz-ATP,
Chai-1, ESMFold2, OpenFold3; Protenix when run under its own interpreter). AF2/ColabFold
stays subprocess-per-call and is amortised by batching instead.

Startup, not inference, was the original bottleneck: boltz2 loads in 37 s, af3
JAX-compiles in 122 s, esmfold2 loads ESMC-6B in 229 s, against 3.3-15.6 s per fold
(`results/speed_check/raw_timings.csv`).

### Known limitations
- **No end-to-end v1-vs-v2 campaign timing exists.** The performance table above is
  assembled from per-component benchmarks run on different inputs and dates; treat it as
  evidence that each change helps, not as a validated total.
- **`results/speed_check/speed_check.md` (Aug 2026) is stale.** Its boltz2 row (11.6 s/fold)
  predates the bf16 fix, and its af3 row used `flash_attention_implementation="xla"`
  (`results/speed_check/logs/bench_af3.py:26`) while the designer defaults to `triton`
  (`af3_ph/designer.py:664`). OpenFold3 and Protenix are absent entirely. The cross-model
  ranking in that document should not be quoted until it is re-run.
- **The AF3 generator runs 10 recycles** (`af3_ph/designer.py:672`) against Boltz's 3
  (`boltz_ph/design.py:72`). This is the dominant cost in AF3 generation and is untested at
  lower settings; recycles change the structure MPNN redesigns onto, so it needs a quality
  comparison, not just a timing one.
- The bf16 speedup is measured; **score equivalence is not**. Per-config ipTM differences
  (−0.021, −0.008, +0.078) scattered in both directions, which is the signature of unseeded
  diffusion sampling rather than a precision effect. Designs are kept on `ipTM >= 0.65`, so
  before running a production campaign on bf16, re-score an existing batch under both
  settings with a fixed diffusion seed and compare distributions.
- **Batching is not a viable speedup here.** BoltzHunter's `cycle_batch.py` (lockstep batched
  cycling) measures 1.5-1.9x, but its own CLI defaults `--batch 1` with "KEEP THIS AT 1":
  matched controls lose 25-50 points of yield (IAI 75% -> 25%, p=0.0003) and AF3
  independently scores the same designs worse. The padding-induced drift looks negligible
  (<=0.021 ipTM) and is not -- the save gate and the selection both sit on that metric.
  Pairformer does not batch either. Running several design processes per GPU is also the
  wrong fix: at one ~550-token complex the A100 is latency-bound on thousands of small
  diffusion kernels, not memory-bound (7 GB of 80 GB in use), so extra processes multiply
  memory and context switching without addressing the stall.
- `src/boltz/` carries local modifications (`mmseqs2.py`, `parse/schema.py`, `main.py`,
  `models/boltz2.py`, `modules/diffusionv2.py`, `potentials/potentials.py`). Inference
  precision and the sampling arguments (`recycling_steps` 3, `sampling_steps` 200,
  `diffusion_samples` 1) match upstream; the model internals are a fork.
