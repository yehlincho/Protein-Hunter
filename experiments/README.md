# Antibody / binder design experiments — replication guide

All experiments compare MPNN models, antibody formats, targets, and structure
predictors for CDR redesign and de novo binder design. Results/plots land in
`results_comparison/` and `scripts/*.csv` / `scripts/figures/`.

## Environments
- **boltz_ph**: `conda run -n proteinhunter python ...`
- **af3_ph**: needs the af3 env + XLA flags:
  ```bash
  AF3_ENV="$(pwd)/.conda/envs/af3"
  CUDA_VISIBLE_DEVICES=<gpu> conda run --prefix "$AF3_ENV" \
      env PATH="${AF3_ENV}/bin:${PATH}" XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
      python <script> ...
  ```

## GPU note (important)
PyTorch/CUDA order this box as **cuda:0-3 = A100 80GB, cuda:4 = T1000 8GB**
(NOT nvidia-smi order). Use boltz `--gpu_id` / af3 `CUDA_VISIBLE_DEVICES` = **0-3 only**;
index 4 is the 8GB card and OOMs. See memory `project_gpu_device_ordering`.

## Shared definitions
- `experiments/multitarget_defs.py` — binder sequences (VHH = anti-PD-L1 nanobody,
  scFv = trastuzumab) and the 4 target sequences (pdl1, il7ra, insr, h1ha).

## Key conventions (locked in)
- **MPNN seed = 111** in both pipelines (boltz default; af3 fixed at designer.py:945).
- **mmseqs target MSA** in both (colabfold; needs the UA fix — see below).
- abmpnn maps to protein_mpnn architecture + `abmpnn.pt` checkpoint (LigandMPNN/wrapper.py).

---

## Experiments

### 1. abmpnn vs soluble_mpnn — single target (VHH, PD-L1)
`experiments/compare_abmpnn_vs_solublempnn.py`
```bash
conda run -n proteinhunter python experiments/compare_abmpnn_vs_solublempnn.py --gpu 0 \
    --num_designs 10 --num_cycles 5 --num_mpnn_samples 2
```

### 2. abmpnn vs soluble — scFv, target selectable
`experiments/compare_abmpnn_vs_solublempnn_scfv.py`  (`--target her2|pdl1`)
```bash
conda run -n proteinhunter python experiments/compare_abmpnn_vs_solublempnn_scfv.py \
    --gpu 0 --target pdl1 --num_designs 10 --num_cycles 5 --num_mpnn_samples 2
```

### 3. abmpnn vs soluble — af3, VHH + scFv
`experiments/compare_abmpnn_vs_solublempnn_af3.py`  (`--formats vhh,scfv --scfv_target her2|pdl1`)
Run under the af3 env (see above).

### 4. Fixed vs varying MPNN seed
`experiments/compare_seed_fixed_vs_varying.py`  — seed=111 vs `--mpnn_seed -1` (varying).
Conclusion: fixed 111 ≥ varying on the tested case.

### 5. Multi-target sweep (4 targets × 2 formats × 2 models × 2 pipelines = 32 runs)
Boltz (one target per GPU, cuda 0-3 = A100s):
```bash
for t in pdl1 il7ra insr; do g=...; conda run -n proteinhunter python \
  experiments/run_multitarget_boltz.py --targets $t --gpu $g \
  --num_designs 10 --num_cycles 5 --num_mpnn_samples 2 & done
# h1ha on --gpu 3 (A100), never --gpu 4 (T1000)
```
AF3 (af3 env, CUDA_VISIBLE_DEVICES 0-3):
```bash
CUDA_VISIBLE_DEVICES=0 conda run --prefix "$AF3_ENV" env PATH=... XLA_FLAGS=... \
  python experiments/run_multitarget_af3.py --targets pdl1 --gpu 0 \
  --num_designs 5 --num_cycles 4 --num_mpnn_samples 2
```
Parse: add `--skip_run`. Plots: `experiments/plot_multitarget.py`, `experiments/make_multitarget_figures.py`.

### 6. De novo protein binder — boltz vs af3 (is af3 also more conservative?)
`experiments/compare_denovo_boltz_af3.py`  (`--pipeline boltz|af3 --targets pdl1,il7ra,insr`)
De novo protein binder (no antibody framework), soluble_mpnn, length 70-100.
```bash
conda run -n proteinhunter python experiments/compare_denovo_boltz_af3.py \
    --pipeline boltz --targets pdl1 --gpu 0
```

### 7. CDR percent-X sweep (does keeping some native CDRs help?)
`experiments/compare_cdr_percent_X.py`  — sweeps `--cdr_percent_X` ∈ {100, 70, 50}.
100 = all CDRs masked to X (default); lower keeps a random (100-X)% of CDR
residues native AND fixed, redesigning only the masked fraction (reproducible, seed 111).
```bash
conda run -n proteinhunter python experiments/compare_cdr_percent_X.py \
    --targets h1ha --formats vhh,scfv --gpu 3 \
    --num_designs 10 --num_cycles 5 --num_mpnn_samples 2
```
The `--cdr_percent_X` flag lives on `boltz_ph/design.py` (default 100 = original behavior).

---

### 8. Is boltz iPTM overfit, or is af3 a bad antibody evaluator? (native control)
`experiments/native_antibody_control.py` — folds/scores REAL antibody complexes
(anti-PD-L1 VHH, trastuzumab scFv, cAb-Lys3+lysozyme, Nb124C4+IL-12) with
`--cdr_percent_X 0` (fold native) + a chosen validator (`--validator af3|chai|boltz`,
`--val_threshold 0` to score all). Triangulates boltz vs chai vs af3.

### 9. AF3 antibody-chain MSA / template setting (THE key finding)
By default our validation ran the antibody chain single-sequence, which crippled af3
(cAb-Lys3 real complex scored 0.18). Matching AF3's default fixes it:
- `experiments/native_binder_msa_test.py` — antibody gets an MSA (`--msa-binder`): cAb-Lys3 0.18 → **0.83**
- `experiments/native_binder_template_test.py` — antibody framework template
  (`--binder-template-path`, RFdiffusion-style): cAb-Lys3 → **0.83** (equivalent to MSA)
More diffusion samples did NOT help (5 ≈ 1); only the antibody MSA/template did.
New validator flags: `--msa-binder`, `--binder-template-path`, `--num-diffusion-samples`
(default 5, best-of-samples). Antibody design validation now auto-adds `--msa-binder`
in boltz_ph/pipeline.py. Re-validating pdl1_vhh designs: 1/40 → 6/40 pass (best iPTM 0.855).
See memory `project_af3_antibody_msa`. Literature: RFdiffusion antibodies (Nature 2025)
uses target MSA+template, antibody template only.

### 10. af3 DESIGNER antibody framework MSA (design-time, not just validation)
`experiments/compare_af3designer_binder_msa.py` — A/B: af3 antibody CDR design with vs
without `--msa-binder` (af3_ph/designer.py). The framework MSA is generated once and
reused every cycle (query-swap; framework fixed). Result (VHH+PD-L1, design-time iPTM):
single-seq mean 0.295 / 1-of-30 pass 0.7  →  binder MSA mean 0.474 / max 0.868 / 7-of-30.
Use `--msa-binder` when designing antibodies with af3; leave off for de novo binders.

## Fixes required for these to work (already applied)
- **colabfold "boltz" User-Agent tarpit**: MSA server hangs on UA "boltz". Fixed to
  `ProteinHunter/1.0` in `af3_ph/msa.py` and `boltz_ph/src/boltz/data/msa/mmseqs2.py`.
  (memory `project_msa_useragent_bug`)
- **af3 MPNN seed** fixed to 111 at `af3_ph/designer.py` (was random).
- **scFv support**: antibody mode auto-detects VHH vs scFv via ANARCI domain count
  (`utils/antibody_utils.py::extract_cdrs_from_antibody`).

## Result CSVs / figures
- `scripts/multitarget_boltz_results.csv`, `scripts/multitarget_af3_results.csv`
- `scripts/abmpnn_vs_soluble_plotdata.csv`, `scripts/seed_fixed_vs_varying_results.csv`
- `scripts/denovo_boltz_af3_results.csv`, `scripts/cdr_percent_X_results.csv`
- `scripts/figures/fig1..4_*.png`, `scripts/multitarget_comparison.png`
