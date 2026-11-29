# Antibody design assays — summary (July 2026)

A record of the experiments run over the past few days on antibody (VHH & scFv) CDR
redesign, MPNN model choice, and structure-prediction oracle behavior. Scripts live
in `scripts/` (see `scripts/EXPERIMENTS_README.md` for exact commands); results in
`results_comparison/` and `scripts/*.csv`; figures in `scripts/figures/`.

---

## 1. scFv support added (VHH + scFv, auto-detected)
`--binder_type antibody` now handles **both** VHH (1 domain) and scFv (VH-linker-VL,
2 domains) — auto-detected by ANARCI domain count. scFv redesigns all 6 CDRs (H+L),
keeps the linker fixed. Wired into boltz_ph, af3_ph, chai_ph. Test scFv = trastuzumab
(germinal `pdbs/scfv.pdb` = PDB 1N8Z). `utils/antibody_utils.py::extract_cdrs_from_antibody`.

## 2. abmpnn vs soluble_mpnn (MPNN model for CDR redesign)
Added `--mpnn_model abmpnn` (antibody-specific checkpoint). **abmpnn edges soluble_mpnn**,
modestly and target-dependently:
- boltz VHH/PD-L1: 100% vs 90%; scFv/PD-L1: 90% vs 50%; strongest on hard cases (H1-HA scFv 60% vs 30%).
- Now the default for antibody mode.

## 3. Multi-target sweep (4 targets × VHH/scFv × soluble/abmpnn × boltz/af3 = 32 runs)
Targets: PD-L1, IL-7Rα, InsR (L1 domain), H1 HA. Findings:
- **VHH works nearly everywhere on boltz (~100%)**; scFv is target-dependent (great on
  PD-L1/InsR, weak on IL-7Rα/H1-HA).
- abmpnn's edge is **real but modest and target-specific** — not a blanket win.
- The **target matters more than the MPNN model**.
- Figures: `scripts/figures/fig1..4`, `scripts/multitarget_comparison.png`.

## 4. CDR percent-X (does keeping some native CDRs help?)
New `--cdr_percent_X` (100 = all CDRs→X default; lower keeps native CDRs fixed).
**Keeping ~half the native CDRs helps**, esp. VHH: H1-HA VHH 80%→100% at cdr_percent_X=50.

## 5. Fixed vs varying MPNN seed
boltz hardcoded `seed=111`. A/B: fixed 111 ≥ varying (100% vs 80% on the saturated
VHH/PD-L1 case). Kept 111 default; `--mpnn_seed -1` to vary.

## 6. De novo binder: is af3 more conservative than boltz? → NO (antibody-specific)
De novo protein binders (PD-L1, IL-7Rα, InsR): **boltz ≈ af3** (both ~0.85 iPTM). But
antibody CDR redesign: **af3 ≪ boltz**. So af3's low antibody scores are NOT a general
conservatism — they're antibody-specific. Figure: `scripts/figures/fig5_denovo_vs_antibody.png`.

## 7. THE key finding — af3 antibody scores were a validation misconfiguration, not a real weakness
Investigating "is boltz iPTM overfit or is af3 a bad antibody evaluator", the native
control (scoring REAL antibody complexes) revealed the cause:

**We were running the antibody chain single-sequence in af3.** AF3's default (and the
literature) gives every protein chain an MSA. Single-seq is correct only for de novo
designs. Fixing it:

| Real complex | af3 single-seq | af3 + antibody MSA | af3 + framework template |
|---|---|---|---|
| **cAb-Lys3 + lysozyme** (real 1MEL) | 0.13 | **0.83** | **0.83** |
| anti-PD-L1 VHH | 0.19 | 0.38 | 0.27 |

- More diffusion samples did **not** help (5 ≈ 1); only the antibody MSA/template did.
- boltz (0.93) and chai (0.81) both recognized cAb-Lys3 with single-seq binder — af3 was the outlier.
- Design validation pass rate: **1/40 → 6/40** (best iPTM 0.855) after the fix.

**Conclusion:** af3 is fine for antibodies when run its normal way (framework MSA/template).
Design with boltz, validate with af3 **using `--msa-binder` or `--binder-template-path`** —
never single-sequence. AF3 iPTM predicts antibody binding (literature AUC 0.86, threshold 0.85).

## 8. Reference-code alignment (germinal, RFdiffusion)
- **Germinal** (`filters/af3.py`): framework MSA with **query-line-swap caching**, **no CDR masking**,
  strip lowercase insertions. Our implementation independently matches this exactly.
- **RFdiffusion antibodies**: target MSA+template, antibody **template only** (de novo CDRs make MSA
  limited-utility). Our `--binder-template-path` supports this.
- Neither masks CDRs in the MSA.

## 9. Efficiency — one MSA per run
The framework is fixed during CDR redesign, so the antibody MSA is generated **once per
run** and reused for every design/cycle via query-line swap (insertions stripped, depth
capped at 4096 to avoid af3 OOM). Verified: 3 designs → 1 mmseqs call, ~7× faster per
subsequent design. Implemented in both the af3 designer and validator.

## 10. af3 designer antibody MSA (design-time, not just validation)
The af3 *designer* had the same single-seq issue → compressed design-time iPTM. Adding
`--msa-binder` (cached framework MSA): design-time iPTM mean **0.30 → 0.47**, best 0.755 →
0.868, 1/30 → 7/30 pass 0.7. Needed if designing antibodies with af3.

---

## Supporting infrastructure fixes (enabled the above)
- **colabfold "boltz" User-Agent tarpit** — MSA server hung on UA "boltz"; fixed to
  `ProteinHunter/1.0` in af3_ph/msa.py + boltz mmseqs2.py. This had silently broken all mmseqs MSA.
- **af3 validator best-of-samples** — took `inference_results[0]` (first sample) instead of
  best-ranked; fixed. `num_diffusion_samples` default 1→5.
- **GPU device ordering** — torch `cuda:4` = the T1000 8GB card, not an A100; use gpu 0–3.

## Practical recommendations
1. **Design antibodies with boltz** (fast, reliable oracle; `--mpnn_model abmpnn`).
2. **Validate with af3 using the antibody framework MSA** (`--msa-binder`, auto-enabled) or template.
3. Try `--cdr_percent_X 50` on hard targets.
4. Never validate antibodies with single-sequence af3 — it produces false negatives.
