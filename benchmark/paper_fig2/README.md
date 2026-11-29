# Figure 2 benchmark — Protein Hunter paper reproduction

Reproduces panels **2A**, **2C** and **2F** of bioRxiv [2025.10.10.681530](https://doi.org/10.1101/2025.10.10.681530)
across every generator in this repo, validated with AlphaFold 3.

| panel | task | targets | paper protocol | metric |
|---|---|---|---|---|
| **2A** | unconditional generation | 100–700 residues | Boltz-2 | designability (TM-score vs AF3) |
| **2C** | protein binder design | 11 BindCraft targets | vs RFdiffusion | ipTM, pLDDT |
| **2F** | small-molecule binder design | 4 ligands × 40 designs | vs RFdiffusion-AA, BoltzDesign | success rate |

**2F success**, verbatim from the paper: backbone RMSD ≤ 1.5 Å, ligand RMSD ≤ 5 Å,
interface PAE ≤ 1.5, and ipTM ≥ 0.8 — all measured by AF3.

## Running

```bash
# generate (resumable; one worker per GPU)
python benchmark/paper_fig2/run_fig2.py --panels 2F --generators boltz --gpus 1,2,4

python benchmark/paper_fig2/run_fig2.py --dry-run    # print the job table
python benchmark/paper_fig2/run_fig2.py --status     # structures produced per cell

# validate with AF3 and score against the paper's criteria
python benchmark/paper_fig2/validate_af3.py --panels 2F --gpu 0
```

Output lands in `$FIG2_OUT` (default `/ssd/yehlin/fig2_benchmark`), laid out as
`{panel}/{generator}/{arm}/{target}/`. A cell whose final-cycle structures are
already on disk is skipped, so re-running after a crash resumes rather than restarts.

## Arms

Every cell runs at two initialisations: **`px100`** (`percent_X 100`, the paper's
setting) and **`px70`** (`percent_X 70`, the current repo default). The cycle-0
diversity study found 70 the most structurally diverse starting point; this
benchmark is what tests whether that converts into a better final design.

## Generator coverage

Not every backend can run every panel. `spec.py:supports()` refuses the
combination up front and the runner prints it, rather than quietly running
something else:

| generator | 2A | 2C | 2F | note |
|---|---|---|---|---|
| boltz | ✅ | ✅ | ✅ | the paper's model |
| af3 | — | ✅ | ✅ | no `--mode unconditional` |
| of3 | — | ✅ | ✅ | no `--mode unconditional` |
| protenix | — | ✅ | ✅ | no `--mode unconditional` |
| chai | — | ✅ | ❌ | no `--ligand_ccd`; also no `--num_mpnn_samples` |
| esmfold2 | — | ✅ | ✅ | **currently blocked**: `linalg.svd` in the structure module |

`--mode unconditional` exists only on `boltz_ph`, which matches the paper — 2A is
reported for Boltz-2 alone. Extending 2A to the other backends means adding an
unconditional data path to each.

## Where the targets come from

- **2F** — the four RFdiffusion-AA ligands, the same set BoltzDesign1 benchmarks
  on: IAI (5sdv), FAD (7bkc), OQO (7v11), SAM (7c7m). Protocol copied verbatim
  from `campaigns/benchmark/run_benchmark_ligand.py`.
- **2C** — the 11-target BindCraft panel, in `targets_2c.py`. The paper's PDF is
  truncated before the figure data, so the roster is identified indirectly: the
  paper states its protein targets follow BoltzDesign1, BoltzDesign1 takes them
  from BindCraft, and Figure 2D zooms into BBF-14, a BindCraft benchmark target.
  BindCraft's experimental panel has exactly 11 members.

## Scoring

`validate_af3.py` reuses `campaigns/benchmark/eval_benchmark_af3.compute_rmsds`
rather than forking it — backbone RMSD from a Cα superposition of the design onto
the AF3 model, ligand RMSD from RDKit `GetBestRMS` after that transform. Designs
whose RMSD cannot be computed are recorded as `NaN`, not as failures, so a
systematic parsing problem shows up as missing data instead of a depressed
success rate.
