# Protein-Hunter 😈

<p align="center">
  <img src="./docs/assets/protein_hunter.png" alt="Protein Hunter" width="500"/>
</p>

<p align="center" style="font-size:90%">
  <em>
    <strong>Note:</strong> Logo is a ChatGPT-modified version of the Netflix animation and is for illustration only.
  </em>
</p>

> 📄 **Paper**: [Protein Hunter: exploiting structure hallucination within diffusion for protein design](https://www.biorxiv.org/content/10.1101/2025.10.10.681530v2.full.pdf)

---

## 🎯 What ProteinHunter can do

One algorithm — *mask the binder to `X` → fold the complex → LigandMPNN redesigns on the
hallucinated backbone → re-fold → keep the best* — run against six interchangeable folding
backends, with a second independent model re-scoring whatever passes.

**What you can design**

| | Supported on |
|---|---|
| **De-novo protein binders** | all five backends |
| **Antibody CDR redesign** — VHH *and* scFv, format auto-detected by ANARCI (IMGT numbering, framework fixed) | boltz, chai, af3, esmfold2 |
| **DNA / RNA binders** (`--binder_type dna\|rna`, NAMPNN) | boltz, af3, esmfold2, of3 |
| **Cyclic peptide binders** (`--cyclic`) | boltz, chai |
| **Motif scaffolding** (`--motif_scaffolding`) | boltz |
| **Dual-target / bispecific binders** — one sequence that binds A *and* B | esmfold2 (`dual_target.py`, `dual_bispecific.py`) |

**What you can design *against***: a protein monomer, a multimer (`:`-separated chains), a
small molecule (CCD code or SMILES), a DNA or RNA strand, or a structural template — plus
contact/pocket conditioning on named target residues (full pocket potential on boltz; a
contact-rejection filter on esmfold2).

**Folding backends**: Boltz-2, AlphaFold 3, Chai-1, ESMFold2 (+ESMFold2-Fast), OpenFold3. AlphaFold 2 / ColabFold is available as a validator.

**Cross-validation**: design with one model, re-score with another (`--validate_with`). Every
backend defaults to validating with AF3 — except `af3_ph`, which validates with Boltz, since
scoring AF3 designs with AF3 is self-validation.

Per-backend detail is in the [feature support matrix](#feature-support-matrix).

---

## 📝 Colab Notebook

[![Open Protein Hunter (Chai)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yehlincho/Protein-Hunter/blob/beta/notebooks/protein_hunter_chai_colab.ipynb)
[![Open Protein Hunter (Boltz)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yehlincho/Protein-Hunter/blob/beta/notebooks/protein_hunter_boltz_colab.ipynb)

> **Where the notebooks live:** local and Colab notebooks are in **`notebooks/`**.
> The badges above open the notebooks from the `beta` branch.

---


## Repository layout

| Location | Contents |
|---|---|
| `boltz_ph/`, `chai_ph/`, `af3_ph/`, `esmfold2_ph/`, `of3_ph/` | Design and folding backends |
| `validation/`, `utils/` | Shared validation and utilities |
| `scripts/` | Design launchers, refinement tools, and GPU smoke checks |
| `experiments/` | Research comparisons, control runs, and plotting scripts |
| `benchmark/` | Benchmark drivers and CPU regression checks |
| `notebooks/` | Local and Colab notebooks, saved without execution outputs |
| `docs/`, `docker/`, `envs/` | Documentation, container files, and environment locks |
| `LigandMPNN/`, `NAMPNN/` | Sequence-design implementations |


## 🚀 Quick Start

### Option A — uv (Boltz + Chai, Linux x86_64)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone --branch beta https://github.com/yehlincho/Protein-Hunter.git
cd Protein-Hunter
bash setup_uv.sh
source .venv/bin/activate
export PROTEINHUNTER_PYTHON="$PWD/.venv/bin/python"
python -m boltz_ph.design --help
```

`setup_uv.sh` creates a Python 3.11 environment from `uv.lock`, installs the
Boltz/Chai stack with CUDA 12.1 PyTorch, verifies imports, and downloads standard
MPNN/Boltz weights. It leaves existing conda environments alone.

For CPU-only dependency and CLI checks:

```bash
bash setup_uv.sh --cpu --skip-weights
```

The equivalent package-only uv commands are:

```bash
uv sync --locked --extra design --extra cuda    # NVIDIA GPU
# or: uv sync --locked --extra design --extra cpu
```

Use `--env /path/to/env` to choose another environment location, `--with-md` for
LogMD/OpenMM, or `--with-rosetta` for PyRosetta. PyRosetta is installed separately;
use `uv sync --inexact` if syncing again to retain it. Models and licensed weights
are not stored in `uv.lock`.

This profile pins the Chai fork used by ProteinHunter and a
[pyHMMER ANARCI fork](https://github.com/cmoscy/ANARCI-pyhmmr) with bundled HMM data.
Antibody numbering does not require a separate `hmmscan` binary in this profile.
Supply ABMPNN weights for antibody redesign as described below.

AF3 and ESMFold2 retain their separate environments (`setup_af3.sh` and
`setup_esmfold2.sh`). Pass `--validate_with none` for Boltz/Chai design until an
AF3 validation environment is ready; automatic validation otherwise defaults to AF3.

### Option B — Conda (Boltz/Chai + AF3)

```bash
git clone --branch beta https://github.com/yehlincho/Protein-Hunter.git
cd Protein-Hunter

# 1) main design env: Boltz-2 + Chai-1 + LigandMPNN + PyRosetta + ANARCI
bash setup_proteinhunter.sh

# 2) AF3 env (separate — its jax/CUDA/C++ stack is isolated for robustness)
bash setup_af3.sh          # clones alphafold3 source automatically

conda activate proteinhunter
python boltz_ph/run_example.py   # Boltz designs against PD-L1
python chai_ph/run_example.py    # Chai designs against PD-L1
```

**Two envs by design:** `proteinhunter` (boltz/chai/rosetta) + `af3` (AlphaFold3).
Cross-validation bridges them automatically via `conda run --prefix .conda/envs/af3` —
you never switch envs manually. AF3 is isolated because its stack is the most fragile;
this keeps a boltz/chai upgrade from breaking AF3 and vice-versa.

> **Single unified env (optional):** `setup.sh` builds one `proteinhunter_v2` env with
> all four tools — but it copies AF3's compiled package from an existing `af3` env, so
> run `setup_af3.sh` first. The 2-env layout above is the tested default.

> AF3 sequence DBs (~600 GB) are optional (pipelines use the colabfold MSA server by
> default). For local MSA: `cd af3_ph/alphafold3 && ./fetch_databases.sh`.
> AF3 weights must be requested from Google DeepMind — place at `af3_ph/alphafold3/models/`.

### Option C — Docker

```bash
# Build image (~15 min on first run)
./docker/docker-ops.sh build

# Run Boltz + Chai examples (PD-L1 target)
./docker/docker-ops.sh run

# Run per-pipeline example scripts
./docker/docker-ops.sh run proteinhunter python boltz_ph/run_example.py   # Boltz
./docker/docker-ops.sh run proteinhunter python chai_ph/run_example.py    # Chai
# AF3 must be run natively — see the AlphaFold3 section below

# Run full PD-L1 E2E — all three pipelines with cross-validation
./docker/docker-ops.sh run pdl1_e2e
```

> ⚠️ **AlphaFold3** is not included in either setup option and must be installed separately.
> AF3 model weights are **for academic / non-commercial use only** and must be requested from Google DeepMind — they are **not** distributed with this repository.
> 1. Apply for weights at the [AF3 model page](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters)
> 2. Follow the [official installation guide](https://github.com/google-deepmind/alphafold3)
> 3. Follow **[af3_ph/INSTALL.md](af3_ph/INSTALL.md)** to create the conda env at `.conda/envs/af3`
> 4. Place weights under `~/alphafold3/`

---

## 🌍 Environment Setup

Each model family lives in its **own conda env** (their CUDA / JAX / torch stacks conflict).
Set up only the ones you need — `proteinhunter` (Boltz + Chai) is the core; the rest are
opt-in backends. Every setup script is idempotent and self-documents its prerequisites.

| Env | Setup command | Backends it provides | Weights / notes |
|-----|---------------|----------------------|-----------------|
| **`proteinhunter`** | `bash setup_proteinhunter.sh` | Boltz-2, Chai-1, LigandMPNN, PyRosetta, ANARCI | Boltz weights auto to `~/.boltz`; Chai ESM2 auto |
| **`af3`** | `bash setup_af3.sh` | AlphaFold 3 (+ PyRosetta) | clones AF3 source; **you provide AF3 weights** (licensed) — see [af3_ph/INSTALL.md](af3_ph/INSTALL.md) |
| **`esmfold2`** | `bash setup_esmfold2.sh` | ESMFold2 (+ ESMFold2-Fast), LigandMPNN, ANARCI | ESMC-6B (~24 GB) persists in `~/esmfold2_weights` (survives cache cleanups) |
| **`pymol_env`** | `conda create -n pymol_env -c conda-forge pymol-open-source` | headless structure rendering (figures) | used by the figure/render helpers, not design |

> **Repo-local envs:** `af3`, `esmfold2` are created under `.conda/envs/<name>`
> (repo dir). `proteinhunter` and `pymol_env` live in `~/.conda/envs`. The pipelines locate
> sibling envs automatically (override with `$BOLTZ_PYTHON` / `$AF3_PYTHON`).

**Quick start (minimum):**
```bash
bash setup_proteinhunter.sh          # Boltz + Chai + LigandMPNN + PyRosetta
conda activate proteinhunter
python boltz_ph/run_example.py        # smoke test
```

**Add backends as needed:**
```bash
bash setup_af3.sh                     # AlphaFold3 (place licensed weights per INSTALL.md)
bash setup_esmfold2.sh                # ESMFold2 (fastest oracle; ~30 GB disk for ESMC)
```

**Optional sequence-design weights:** for DNA/RNA binders, run
`bash scripts/setup_nampnn_weights.sh` once, or set `NAMPNN_CHECKPOINT` to your
existing NA-MPNN checkpoint. Antibody redesign requires `LigandMPNN/model_params/abmpnn.pt`
or an `ABMPNN_CHECKPOINT` path. Standard protein/ligand MPNN weights are downloaded
by `setup_proteinhunter.sh`. Model weights stay outside Git.

**Nucleic-acid validation:** AF3, Boltz, and ESMFold2 accept DNA/RNA binder types.
AF2 and Chai validation accept protein binders only and reject nucleic binders explicitly.

### Which backends provide what

| | `proteinhunter` | `af3` | `esmfold2` | Docker |
|---|---|---|---|---|
| Boltz-2 design | ✅ | — | — | ✅ |
| Chai-1 design | ✅ | — | — | ✅ |
| AF3 design | — | ✅ | — | ❌ (native) |
| ESMFold2 design | — | — | ✅ | ❌ (native) |
| PyRosetta metrics | ✅ | ✅ | — | — |
| Cross-validation | ✅ auto | ✅ auto | ✅ auto | Boltz/Chai only |

> **OpenFold3** (`of3_ph`) has no setup script and no env here — `pip install openfold3 &&
> setup_openfold` into an env of your own. It also has no `--validate_with` hook; validate its
> output by calling `validation/run_validation.py` directly.

**Disk:** budget ~30 GB free for ESMFold2 (ESMC) and ~15 GB for AF3 weights. Clear
`~/.conda/pkgs` and pip caches when tight — **not** the persisted weight dirs.

**Cross-validation is automatic** — when a design passes the iPTM threshold the pipeline calls
the validator's env via `conda run --prefix .conda/envs/<env>` without you switching manually.

---

## Design Pipelines

Five independent pipelines share the same output structure and cross-validate each other.
| Pipeline | Model | Entry point | Example script |
|----------|-------|-------------|----------------|
| **boltz_ph** | Boltz-2 | `boltz_ph/design.py` | `python boltz_ph/run_example.py` |
| **chai_ph** | Chai-1 | `chai_ph/design.py` | `python chai_ph/run_example.py` |
| **af3_ph** | AlphaFold 3 | `af3_ph/designer.py` | `conda run --prefix .conda/envs/af3 ... python af3_ph/run_example.py` (native only) |
| **esmfold2_ph** | ESMFold2 | `python -m esmfold2_ph.designer` | `python esmfold2_ph/run_example.py` |
| **of3_ph** | OpenFold3 | `python of3_ph/designer.py` | `python scripts/run_of3_pdl1.py` |

Each `run_example.py` covers all modalities for that pipeline with recommended defaults. See `scripts/run_pdl1_e2e.py` for a combined script running the Boltz/Chai/AF3 trio.

> `of3_ph` has no setup script and no conda env in this repo — install it yourself with
> `pip install openfold3 && setup_openfold`.

### Feature support matrix

| Feature | boltz_ph | chai_ph | af3_ph | esmfold2_ph | of3_ph |
|---|:---:|:---:|:---:|:---:|:---:|
| De-novo protein binder | ✅ | ✅ | ✅ | ✅ | ✅ |
| Refine existing binder | ✅ `--seq` | ✅ `--seq` | ✅ `--binder-sequence` | ✅ `--seq` | ✅ `--binder-sequence` |
| **Antibody CDR redesign** (VHH + scFv) | ✅ | ✅ | ✅ | ✅ | — |
| Multimer target (`:`-separated) | ✅ | — | ✅ | ✅ | ✅ |
| Small-molecule / ligand | ✅ | SMILES only | ✅ | ✅ | ✅ |
| RNA / DNA target (`--nucleic_seq`) | ✅ | — | ✅ | ✅ | ✅ |
| RNA / DNA **binder** (`--binder_type rna\|dna`) | ✅ | — | ✅ | ✅ | ✅ |
| Contact / pocket conditioning | ✅ pocket potential | — | — | filter only | — |
| Cyclic peptide | ✅ | ✅ | — | — | — |
| Motif scaffolding | ✅ | — | — | — | — |
| Structural template | ✅ | ✅ `--target_pdb` | ✅ | ✅ | — |
| Built-in `--validate_with` | ✅ | ✅ | ✅ | ✅ | — |
| Target MSA | `--msa_mode` (default `mmseqs`) | single-seq | `--protein-msa` (default off) | single-seq | `--protein-msa` (default off) |
| Relative fold speed (A100, 114-mer) | ~12 s | not measured | ~16 s (+compile) | **~3 s (fast: ~2.4 s)** | not measured |

ESMFold2 is the fastest oracle (single-sequence, no MSA search) — full benchmark in `results/speed_check/speed_check.md`.

**Reading the matrix.** *Contact conditioning* is not one feature: boltz feeds
`--contact_residues` into a Boltz pocket potential that steers the fold, while esmfold2
only **reject and retry** designs whose binder misses the named residues
(`--no_contact_filter` turns that off). chai, af3 and of3 expose no contact flag at all.
*Target MSA* describes the **design** loop — chai folds with an empty MSA and only builds one
when it hands designs to the AF3 validator.

---

### Shared defaults (all generators agree)

Every design entry point now ships the same defaults, so the examples in this README pass
only the flags that *differ* from them. Override any of these explicitly when you need to.

| Flag | Default | Note |
|------|---------|------|
| `--num_designs` | `10` | independent design runs; raise it for a real campaign |
| `--num_cycles` | `5` | fold → MPNN → re-fold iterations per design |
| `--num_mpnn_samples` | `2` | MPNN sequences per cycle — each is folded separately |
| `--percent_X` | `70` | % of the binder seeded as `X` for hallucination |
| `--cdr_percent_X` | `100` | antibody mode only: % of CDR positions redesigned |
| `--high_iptm_threshold` | `0.8` | iPTM gate for "high quality" |
| `--high_ipsae_threshold` | `0.7` | ipSAE gate |
| `--msa_mode` | `mmseqs` | boltz / boltz_atp only (`single` for no MSA) |
| `--validate_with` | `af3` | **except `af3_ph`, which defaults to `boltz`** |
| `--mpnn_model` | `auto` | `soluble_mpnn` for protein/antibody, `ligand_mpnn` with a ligand |
| `--mpnn_seed` | `111` | `-1` varies the seed per cycle/design |

**Spelling and coverage caveats.** `af3_ph` and `of3_ph` use hyphenated flags
(`--num-designs`, `--percent-X`, …) and accept the underscore spellings as aliases.
`chai_ph` names its design count `--n_trials` (default `10`) and its cycle count `--n_cycles`
(default `8`), and has no `--num_mpnn_samples`, `--high_ipsae_threshold`, `--cdr_percent_X`,
`--mpnn_model`, `--mpnn_seed` or `--msa_mode`. `--msa_mode` exists on `boltz_ph` and
`boltz_ph_atp` only — the other backends spell it `--protein-msa` or `--no_msa`, or take no
MSA at all (see the matrix above).

---

## 1️⃣ Boltz Protein Hunter ⚡

### De-novo protein binder

```bash
python boltz_ph/design.py \
  --name PDL1_binder \
  --num_cycles 15 \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --min_protein_length 90 --max_protein_length 150 \
  --high_iptm_threshold 0.7 --gpu_id 0 --alanine_bias
```

### Re-design an existing binder

```bash
python boltz_ph/design.py \
  --name PDL1_refiner \
  --seq GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --num_cycles 10 --gpu_id 0
```

### Antibody CDR redesign — VHH & scFv

`--binder_type antibody` redesigns the CDR loops (IMGT numbering) while keeping the
framework fixed. The format is **auto-detected** by ANARCI:
- **1 domain → VHH / nanobody** — redesigns CDR1/2/3
- **2 domains → scFv** (VH-linker-VL single chain) — redesigns all 6 CDRs (H + L), keeps the linker fixed

You don't pick the format — just pass the sequence.

**VHH (nanobody)** — anti-PD-L1:
```bash
python boltz_ph/design.py \
  --name PDL1_vhh_cdr --binder_type antibody --mpnn_model abmpnn \
  --seq QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --num_cycles 15 \
  --high_iptm_threshold 0.7 --gpu_id 0
```

**scFv** — one chain including the VH-linker-VL (trastuzumab example):
```bash
python boltz_ph/design.py \
  --name HER2_scfv_cdr --binder_type antibody --mpnn_model abmpnn \
  --seq EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK \
  --protein_seqs <TARGET_SEQ> \
  --num_cycles 15 \
  --high_iptm_threshold 0.7 --gpu_id 0
```

**Key antibody flags:**
| Flag | Purpose |
|---|---|
| `--mpnn_model abmpnn` | **Recommended for antibodies** — antibody-specific MPNN checkpoint; edges soluble_mpnn on CDR redesign (VHH/PD-L1 100% vs 90%; strongest on hard scFv cases). `soluble_mpnn`/`auto` also available. |
| `--cdr_percent_X 100` | % of CDR positions masked to X and redesigned. **100** = all CDRs (default). Lower (**50/70**) keeps some native CDR residues fixed — often *improves* success on hard targets (VHH/H1-HA: 80%→100% at 50). |
| validation | Antibody designs auto-validate with **af3 + antibody framework MSA** (`--msa-binder` auto-enabled). Single-sequence af3 severely under-scores antibodies — see [Antibody validation](#-antibody-validation-important). |

### Multimer binder (chains separated by `:`)

```bash
python boltz_ph/design.py \
  --name PDL1_dimer_binder \
  --protein_seqs "SEQ_CHAIN1:SEQ_CHAIN2" \
  --num_designs 30 --num_cycles 10 \
  --min_protein_length 90 --max_protein_length 150 \
  --high_iptm_threshold 0.7 --gpu_id 0 --alanine_bias
```

### Contact-conditioned binder

```bash
python boltz_ph/design.py \
  --name PDL1_contact \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --contact_residues 29,277,279,293,294,295 \
  --num_cycles 15 \
  --min_protein_length 90 --max_protein_length 150 \
  --high_iptm_threshold 0.7 --gpu_id 0 --alanine_bias
```

Contacts on a multimer target are separated by `|`, one group per target chain, paired
positionally with `--contact_chains` (binder first):
`--contact_chains "A,B,C" --contact_residues "29,277 | 14,15"`. All groups are merged into a
*single* Boltz pocket constraint — several independent constraints are still on the to-do
list. The binder is re-sampled when it misses the named residues
(`--max_contact_filter_retries`); `--no_contact_filter` keeps the conditioning but drops the check.

### Cyclic peptide binder

```bash
python boltz_ph/design.py \
  --name PDL1_cyclic --cyclic \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --min_protein_length 10 --max_protein_length 20 \
  --num_cycles 15 \
  --gpu_id 0 --alanine_bias
```

### RNA / DNA aptamer binder

```bash
python boltz_ph/design.py --name PDL1_rna --binder_type rna \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --min_protein_length 20 --max_protein_length 30 \
  --num_designs 30 --num_cycles 10 --gpu_id 0

python boltz_ph/design.py --name PDL1_dna --binder_type dna  # same args
```

(The reverse case — a *protein* binder against an RNA/DNA **target** — is
`--nucleic_seq AGAGAGA --nucleic_type rna`.)

### Small-molecule co-design

```bash
python boltz_ph/design.py \
  --name PDL1_SAM --ligand_ccd SAM \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --num_cycles 15 \
  --min_protein_length 90 --max_protein_length 150 \
  --high_iptm_threshold 0.7 --gpu_id 0 --alanine_bias
```

### H-bond network refinement with HBDesigner (optional)

[HBDesigner](https://github.com/RosettaCommons/HBDesigner) designs buried H-bond networks on fixed backbones using Rosetta. When enabled, ProteinHunter runs it after each MPNN round and adds the top redesigned sequence to the candidate pool — giving the Boltz scoring step one extra H-bond-optimised variant per cycle.

**Install** (requires PyRosetta):

```bash
pip install "git+https://github.com/RosettaCommons/HBDesigner.git"
```

**Run** (add `--use_hbdesigner` to any Boltz design command):

```bash
python boltz_ph/design.py \
  --name PDL1_hbnet_binder \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --min_protein_length 90 --max_protein_length 150 \
  --num_cycles 7 \
  --use_hbdesigner \
  --hbdesigner_n_res 3 \
  --hbdesigner_n_samples 100 \
  --high_iptm_threshold 0.7 \
  --gpu_id 0 --alanine_bias
```

| Flag | Default | Description |
|------|---------|-------------|
| `--use_hbdesigner` | off | Enable HBDesigner refinement each cycle |
| `--hbdesigner_n_res` | 3 | H-bond network size in residues (2–6) |
| `--hbdesigner_n_samples` | 100 | Rotamer samples before packing |
| `--hbdesigner_top_k` | 1 | Top-k designs to keep (best one is used) |

If `run_hbdesigner` is not found in `PATH` the flag is silently ignored — the rest of the pipeline runs normally.

---

## 2️⃣ AlphaFold3 Protein Hunter 🧬

> ⚠️ **Academic / non-commercial use only.** AF3 weights must be requested from Google DeepMind and cannot be distributed here. AF3 must always be run **natively** — Docker is not supported for AF3.

> See **[af3_ph/INSTALL.md](af3_ph/INSTALL.md)** for full installation steps (conda env, databases, weights, PyRosetta).

> **Note:** `./docker/docker-ops.sh run af3` will fail with `conda: not found` — AF3 must be run natively as shown below.

AF3 commands must be wrapped with the correct CUDA path to avoid ptxas version mismatches:

```bash
AF3_ENV="$(pwd)/.conda/envs/af3"
conda run --prefix "$AF3_ENV" \
    env PATH="${AF3_ENV}/bin:${PATH}" \
        XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
    python af3_ph/designer.py \
    --output-dir results_af3/PDL1_binder \
    --num-cycles 15 \
    --protein-seq FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
    --protein-msa mmseqs --min-protein-length 90 --max-protein-length 150 \
    --high-iptm-threshold 0.7 --gpu-id 0
```

> **AF3 flag spellings differ from boltz/chai.** The target MSA is `--protein-msa`
> (`mmseqs`, `empty`, or a path) — there is **no** `--msa-mode` on `af3_ph/designer.py`.
> There is also no `--alanine-bias`; the alanine control AF3 exposes is
> `--max-alanine-percentage` (default `0.20`). `--gpu-id` works as an alias for
> `--gpu_device`. Both `--flag-name` and `--flag_name` spellings are accepted.
>
> AF3 defaults to `--validate-with boltz` **on purpose** — re-scoring AF3 designs with AF3
> would be self-validation. Its choices are `none | boltz | chai | af2`.

### Run the example script

```bash
cd ~/ProteinHunter
AF3_ENV="$(pwd)/.conda/envs/af3"
conda run --prefix "$AF3_ENV" \
    env PATH="${AF3_ENV}/bin:${PATH}" \
        XLA_FLAGS="--xla_gpu_cuda_data_dir=${AF3_ENV}" \
    python af3_ph/run_example.py
```

On a specific GPU:
```bash
CUDA_VISIBLE_DEVICES=1 conda run --prefix "$(pwd)/.conda/envs/af3" \
    env PATH="$(pwd)/.conda/envs/af3/bin:${PATH}" \
        XLA_FLAGS="--xla_gpu_cuda_data_dir=$(pwd)/.conda/envs/af3" \
    python af3_ph/run_example.py
```

See `af3_ph/run_example.py` for all modalities. `scripts/run_pdl1_e2e.py` handles the env wrapping automatically.

---

## 3️⃣ Chai Protein Hunter ☕

### Protein binder design

```bash
python chai_ph/design.py \
  --jobname PDL1_binder \
  --target_seq FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --n_cycles 15 --n_recycles 3 --n_diff_steps 200 \
  --hysteresis_mode templates --repredict --scale_temp_by_plddt \
  --min_protein_length 90 --max_protein_length 150 \
  --high_iptm_threshold 0.7 --gpu_id 0 --alanine_bias
```

### VHH CDR redesign

```bash
python chai_ph/design.py \
  --jobname PDL1_vhh_cdr --binder_type antibody \
  --seq QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS \
  --target_seq FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --n_cycles 15 --n_recycles 3 --n_diff_steps 200 \
  --hysteresis_mode templates --repredict --scale_temp_by_plddt \
  --high_iptm_threshold 0.7 --gpu_id 0
```

### Cyclic peptide binder

```bash
python chai_ph/design.py \
  --jobname PDL1_cyclic --cyclic \
  --min_protein_length 10 --max_protein_length 20 \
  --target_seq FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --n_cycles 15 --n_recycles 3 --n_diff_steps 200 \
  --hysteresis_mode templates --repredict --scale_temp_by_plddt \
  --high_iptm_threshold 0.7 --gpu_id 0
```

### Small-molecule (ligand) binder

```bash
python chai_ph/design.py \
  --jobname ligand_binder \
  --target_seq "O=C(NCc1cocn1)c1cnn(C)c1C(=O)Nc1ccn2cc(nc2n1)c1ccccc1" \
  --min_protein_length 130 --max_protein_length 150 \
  --n_cycles 10 --n_recycles 3 --n_diff_steps 200 \
  --hysteresis_mode esm --repredict --temperature 0.01 --scale_temp_by_plddt \
  --high_iptm_threshold 0.7 --gpu_id 0
```

> Chai takes the ligand through `--target_seq` as a SMILES string — it has no
> `--ligand_ccd` / `--ligand_smiles` flag, and no `--nucleic_seq`, no multimer target and no
> `--contact_residues`. Chai folds with an empty MSA during design; the MSA it builds is for
> the AF3 validator only.

---

## 4️⃣ ESMFold2 Protein Hunter ⚡🧬

ESMFold2 (ESMC-6B + diffusion) is the **fastest** oracle (~3 s/fold, single-sequence, no
MSA search). Design is **MPNN-cycle hallucination** (no gradients): a `percent_X`-masked
binder is folded, LigandMPNN redesigns it on the predicted backbone, and it re-folds and
iterates. Runs in its own env — `bash setup_esmfold2.sh` (weights persist in
`~/esmfold2_weights`). Run as a module from the repo root.

### De-novo protein binder
```bash
PYTHONPATH=$(pwd) python -m esmfold2_ph.designer \
  --name PDL1_binder --gpu_id 0 \
  --protein_seqs FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK \
  --num_designs 40 --num_cycles 6 \
  --min_protein_length 60 --max_protein_length 80 --percent_X 90 --mpnn_seed -1 \
  --num_loops 20 --num_sampling_steps 100 \
  --high_iptm_threshold 0.6 --high_plddt_threshold 0.7
```

(`--percent_X 90` is a deliberate override of the `70` default — see the flag table below.
`--validate_with` now defaults to `af3`, which is what you want here; pass
`--validate_with esmfold2` only if you explicitly want the self-score.)

### Warm start (recommended for de-novo) ⭐
ESMFold2 starting from a random-X cycle-0 is honest but slow to nucleate. **Warm-starting** —
a stronger folder (Boltz or AF3) folds random-X binders + target, LigandMPNN designs on each
*clean* scaffold, and those coherent sequences seed the esmfold2 loop; ESMFold2 then runs the
cycles. This converges **much faster and to a higher hit rate**:

| | esmfold2-only | **`--warmstart_model boltz`** |
|---|---|---|
| designs reaching ≥0.70 iPTM | 1/4 (at cycle 6) | **3/4** (2 at **cycle 1**) |
| peak iPTM / ipSAE | 0.79 / 0.93 | 0.80 / 0.94 |

```bash
PYTHONPATH=$(pwd) python -m esmfold2_ph.designer \
  --name PDL1_warmstart --gpu_id 0 --protein_seqs <TARGET_SEQ> \
  --warmstart_model boltz \                 # or: af3
  --num_designs 8 --num_cycles 6 \
  --min_protein_length 60 --max_protein_length 80 \
  --high_iptm_threshold 0.6
```

- **`--warmstart_model boltz`** (recommended) — uses the Boltz env (`proteinhunter`).
- **`--warmstart_model af3`** — uses the `af3` env; exposed for comparison but **tends weaker**
  (AF3 makes tangled backbones from X-masked seeds → weaker MPNN seed; see
  `results/cycle0_scan/analysis.md`).
- Override the folder's interpreter with `--warmstart_python` (or `$BOLTZ_PYTHON` / `$AF3_PYTHON`).

⚠️ esmfold2's own iPTM is optimistic — always confirm hits with `--validate_with af3`
(a 0.7 self-score can be ~0.35 in AF3).

### Dual-target (multispecific) binder — binds A *and* B 🎯
Design one binder that binds **target A** and **target B** as two separate complexes (not
simultaneously). Uses **multistate tied LigandMPNN** (`--symmetry_residues`, logit-averaging):
optimize vs A first, fold vs B, then merge both complexes into one PDB with two tied binder
copies so MPNN designs a single sequence for both. Each cycle folds binder-vs-A and
binder-vs-B, keeping designs with **both** iPTMs high **and** a low binder **RMSD across the two
states** (same fold in both = real dual binder).

```bash
PYTHONPATH=$(pwd) python -m esmfold2_ph.dual_target \
  --name AB_dual --gpu_id 0 --target_a <SEQ_A> --target_b <SEQ_B> \
  --min_protein_length 60 --max_protein_length 80
```
`dual_target.py` carries its own defaults tuned for the harder dual problem
(`--num_designs 8 --num_cycles 6 --switch_cycle 2 --high_iptm_threshold 0.6
--binder_rmsd_max 3.0`) — the command above takes all of them.
Output: `high_quality_designs.csv` (with `iptm_A`, `iptm_B`, `binder_rmsd`) + `_vsA.cif`/`_vsB.cif`
structures. Selection = `min(iptm_A,iptm_B)` high AND `binder_rmsd < --binder_rmsd_max`. Dual is
harder than single-target — expect lower yield, use more designs. ⚠️ confirm hits with af3.

### Antibody CDR redesign — VHH & scFv
```bash
PYTHONPATH=$(pwd) python -m esmfold2_ph.designer \
  --name PDL1_vhh_cdr --binder_type antibody --mpnn_model abmpnn \
  --seq QVQLQESGGGLVQPGGSLRLSCAASGFTLNSYAMGWYRQAPGKQRELVAGISGSGGSTYYPDSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTQVTVSS \
  --protein_seqs <TARGET_SEQ> --gpu_id 0 \
  --num_designs 40 --num_cycles 6 --high_iptm_threshold 0.6
```
Same auto-detect (VHH vs scFv via ANARCI) and `--cdr_percent_X` control as the other pipelines; CDRs are masked to X (hallucinated) and only they are redesigned, framework fixed.

### Key ESMFold2 flags
| Flag | Purpose |
|---|---|
| `--warmstart_model boltz\|af3` | **⭐ Cycle-0 warm start** — fold with Boltz (recommended) or AF3, then esmfold2 cycles. Much faster/higher convergence for de-novo (see above). |
| `--percent_X` (default **70**) | % of binder seeded as X for hallucination. **Higher is better for de novo** (lower just adds random-AA noise); 90–100 is cleanest/most reproducible, so override the shared `70` default here. |
| `--num_loops` / `--num_sampling_steps` | Folding recycles / diffusion steps (default 20 / 100). Lower = faster, rougher. |
| `--model_id biohub/ESMFold2-Fast` | Use the **fast** checkpoint (half folding layers, ~2.4 s/fold) for high-throughput. |
| `--cdr_percent_X` | Antibody mode: % of CDR positions redesigned (100 = all; <100 keeps some native). |
| `--apo_iptm_threshold` | Skip the apo-stability fold for designs below this iPTM/ipSAE (saves folds). |
| `--use_fast_api` | Use the hosted `esmfold2-fast` API instead of local weights (needs `--api_token`). |

### Modality folding / validation
`python -m esmfold2_ph.folding --input-csv seqs.csv --output-dir ./folded` folds sequences
(`:`-separated chains). ESMFold2 is also a cross-validator: `--mode esmfold2` in
`validation/run_validation.py`, or `--validate_with esmfold2` from any design pipeline.

---

## ✅ Built-in Cross-Validation

Designs that pass the ipTM threshold are automatically re-predicted by a second independent model.

| Design pipeline | Default validator | Available choices |
|-----------------|------------------|---------|
| `boltz_ph` | **AlphaFold 3** | `none` / `af3` / `af2` / `boltz` / `chai` / `esmfold2` |
| `chai_ph` | **AlphaFold 3** | `none` / `af3` / `af2` / `boltz` / `chai` |
| `af3_ph` | **Boltz-2** (self-validation would be meaningless) | `none` / `boltz` / `chai` / `af2` |
| `esmfold2_ph` | **AlphaFold 3** | `none` / `esmfold2` / `af3` / `af2` / `boltz` / `chai` |
| `of3_ph` | — | no built-in validation hook; run `validation/run_validation.py` yourself |

Add `--validate_with none` to skip validation entirely. Note: ESMFold2's ipSAE runs on a
more optimistic scale than AF3/Boltz (its PAE is low) — compare within a model, not across.

### Standalone validator — `validation/run_validation.py`

`--mode` picks the predictor: `chai`, `boltz`, `af3`, `af2`, `esmfold2`
(`cross` is listed but unavailable — `validation/cross_validator.py` is missing).

| Flag | Default | Meaning |
|---|---|---|
| `--msa-mode` | **`mmseqs`** | `single`, `mmseqs`, or a path to an `.a3m`. Single-sequence badly under-scores AF3, so `mmseqs` is the default. |
| `--iptm-threshold` | **`0.7`** | iPTM gate for a validated design. |
| `--ipsae-threshold` | **off** | *New, optional.* Unset by default; set it when the design run selected on ipSAE (`--get_best_ipsae`). |
| `--plddt-threshold` | `0.8` | pLDDT gate. |
| `--apo-rmsd-threshold` | `2.5` Å | Max apo/holo binder Cα RMSD. |
| `--num-diffusion-samples` | `5` | AF3 samples per prediction; best-ranked is kept. |

### 🧬 Antibody validation (important)

**af3 must be given an MSA (or template) for the antibody chain when validating
antibody designs** — otherwise it severely under-scores them (a real anti-PD-L1
nanobody complex scores iPTM **0.13 single-sequence vs 0.83 with the framework MSA**).
Single-sequence is only correct for *de novo* binders.

For `--binder_type antibody`, the pipeline **auto-enables `--msa-binder`** in af3
validation — it generates the antibody framework MSA **once per run** and reuses it
for every design via a query-line swap (matching germinal's `cache_binder_msa`), so
there's no per-design MSA cost. Options on `validation/run_validation.py`:

| Flag | Meaning |
|---|---|
| `--msa-binder` | Give the antibody chain a framework MSA (auto-on for antibodies). |
| `--binder-template-path <cif>` | RFdiffusion-style: anchor the antibody with a framework **template** instead of an MSA. |
| `--num-diffusion-samples N` | AF3 samples per prediction (default 5, best-ranked kept) — antibody docking is stochastic. |

Rule of thumb: **antibody → framework MSA/template; de novo binder → single-sequence.**

**This is af3-specific — boltz and chai do NOT need a binder MSA** (measured, not assumed):

| Predictor | antibody, single-seq binder | + framework MSA |
|---|---|---|
| **af3** | 0.13 ❌ (must add MSA/template) | **0.83** |
| **boltz** | **0.93 ✅ (fine as-is)** | 0.95 (marginal +0.02) |
| chai | 0.81 (decent) | not A/B-tested |

(iPTM on the real cAb-Lys3+lysozyme complex.) So boltz/chai run the binder single-sequence
by default; `boltz_ph/design.py --msa_binder` exists for testing but isn't needed. Only af3
requires the antibody MSA/template.

---

## 🔬 Rosetta Interface Metrics

Add `--include-rosetta-metrics` to any validation call to run PyRosetta relax + interface scoring (`interface_dG`, `interface_sc`, `dSASA`, etc.) on passing designs:

```bash
python validation/run_validation.py --mode boltz ... --include-rosetta-metrics
```

Relaxed PDBs go to `<output-dir>/relaxed/`; scores are added as columns in the results CSV. PyRosetta is pre-installed in both `proteinhunter` and `af3` envs.

For post-hoc scoring of existing validated designs, edit the `CAMPAIGNS` list in `campaigns/aiproteins/run_band3_rosetta_metrics.py` and run:

```bash
conda run -n proteinhunter python campaigns/aiproteins/run_band3_rosetta_metrics.py
```

---

## 💾 Global MSA cache

`utils/msa_cache.py` caches ColabFold/MMseqs2 alignments **across runs, keyed on the query
sequence** — so a second campaign against the same target skips the search instead of
re-deriving it.

**It is on by default**, at `~/.cache/proteinhunter/msa`. One file per sequence hash
(`<sha256[:32]>.a3m`) written by atomic rename, so the parallel design arms `gensup.sh` keeps
alive can share it without a lock. Every failure path falls back to searching, and a cached
body that isn't a valid a3m (a 0-byte response, a ColabFold 502 HTML page) is evicted rather
than served.

| Env var | Effect |
|---|---|
| `PH_MSA_CACHE=<dir>` | Relocate the cache (e.g. to a fast local SSD). |
| `PH_MSA_CACHE=0` | Disable it entirely — every run searches. |
| `PH_MSA_REFRESH=1` | Force a fresh search and overwrite the stored entry. |

The cache is wired into both MSA clients — `af3_ph/msa.py` (used by af3_ph, and by chai_ph
when it pre-builds a target MSA) and `boltz_ph/model_utils.py`. Note that a cached alignment
is **frozen** against later ColabFold database updates: a feature for benchmarks, so use
`PH_MSA_REFRESH=1` in production when a fresh search matters.

---

## 📁 Output Structure

Every pipeline automatically creates a named subfolder so runs never overwrite each other:

```
results_boltz/
└── <name>/                        # --name PDL1_binder → results_boltz/PDL1_binder/
    ├── 0_protein_hunter_design/   # per-cycle PDB files and intermediate outputs
    ├── high_quality_structures/   # PDB files passing ipTM / pLDDT thresholds
    ├── high_quality_structures_relaxed/  # PyRosetta-relaxed versions (if enabled)
    ├── high_quality_yaml/         # YAML inputs for passing designs
    ├── high_quality_designs.csv   # metrics for high-confidence designs
    └── summary_all_runs.csv       # metrics for every design attempted

results_af3/
└── <output-dir>/                  # --output-dir results_af3/PDL1_binder

results_chai/
└── <jobname>/                     # --jobname PDL1_binder

results_esmfold2/
└── <name>/                        # --name PDL1_binder (override with --save_dir)
```

> Do **not** pass `--save_dir results_boltz` — that makes boltz_ph treat `results_boltz/` itself as the job folder and dumps everything flat. Omit it and the default `results_boltz/<name>/` subfolder is created automatically.

---

## 🐳 Docker

The image includes Boltz-2 and Chai-1. AlphaFold 3 is mounted from the host at runtime — not baked into the image.

### Build

```bash
./docker/docker-ops.sh build           # normal build
./docker/docker-ops.sh build --clean   # rebuild from scratch
```

### Run

```bash
./docker/docker-ops.sh run                                              # Boltz + Chai examples
./docker/docker-ops.sh run pdl1_e2e                                    # PD-L1 E2E, all pipelines
./docker/docker-ops.sh run proteinhunter python boltz_ph/run_example.py  # Boltz examples
./docker/docker-ops.sh run proteinhunter python chai_ph/run_example.py   # Chai examples
./docker/docker-ops.sh run af3                                           # AF3 examples (af3 conda env)
```

Containers are always removed after exit (`--rm` is hardcoded).

### Other commands

```bash
./docker/docker-ops.sh attach            # open a shell in a running container
./docker/docker-ops.sh attach pdl1_e2e  # attach to a specific service
./docker/docker-ops.sh stop             # stop a running container
./docker/docker-ops.sh --help           # full usage
```

### Required volumes (pre-download on host)

| Host path | Purpose |
|-----------|---------|
| `LigandMPNN/model_params` | MPNN weights — run `bash LigandMPNN/get_model_params.sh ./LigandMPNN/model_params` |
| `~/.boltz` | Boltz-2 weights (downloaded automatically on first run) |
| `~/alphafold3` | AF3 weights + DBs — **academic-only**, request from Google DeepMind |

---

## ♻️ Refine existing designs

Use the refiner notebooks (`notebooks/refiner_boltz.ipynb`, `notebooks/refiner_chai.ipynb`) to iteratively redesign and re-predict an existing binder structure.

---

## 🎥 Trajectory Visualization

Implemented via LogMD and py3Dmol. See `visualizer/`.

---

## GPU workflow verification

Run `A5VC-12QAH` on 2026-11-29 verified the following on A100 80GB GPUs:

| Check | Result |
|---|---|
| AF3: two design cycles, two MPNN candidates per cycle | Passed |
| Chai: two design cycles and final refold in a fresh CUDA uv environment | Passed |
| ESMFold2: two design cycles, two MPNN candidates per cycle | Passed |
| OpenFold3: two design cycles with the target retained, two candidates per cycle | Passed |
| Independent AF3 validation of Chai/ESMFold2 candidates | 2 successful, 0 failed |
| Independent Boltz validation of AF3/OpenFold3 candidates | 2 successful, 0 failed |
| Fresh CUDA uv install, GPU kernel, real MPNN sampling, dependency checks | Passed |
| CPU regression suite | 18 passed |

These are execution checks for one PD-L1 protein-binder case (64-residue binder,
single-sequence inputs), not an all-modality or binding-quality benchmark. Saved
structures were checked for finite coordinates and the complete binder/target pair.
See [the machine-readable report](benchmark/gpu_validation.json) for counts and settings.

## 📝 To-Do

- [ ] Chai RNA/DNA aptamer support (NAMPNN integration)
- [ ] Multi-target support for Chai pipeline
- [ ] Multiple contact constraints across different target chains

Collaboration always welcome — email: yehlin@mit.edu

---

## 📄 License & Citation

**License**: MIT — see `LICENSE` for details.

```bibtex
@article{cho2025protein,
  title={Protein Hunter: exploiting structure hallucination within diffusion for protein design},
  author={Cho, Yehlin and Rangel, Griffin and Bhardwaj, Gaurav and Ovchinnikov, Sergey},
  journal={bioRxiv},
  pages={2025--10},
  year={2025},
  publisher={Cold Spring Harbor Laboratory}
}
```

---

## 📧 Contact

**Questions or collaboration**: yehlin@mit.edu  
**Bugs**: [GitHub Issues](https://github.com/yehlincho/Protein-Hunter/issues)

---

> **EXPERIMENTAL SOFTWARE**: This pipeline is under active development and has not been experimentally validated in laboratory settings. Use at your own discretion.
