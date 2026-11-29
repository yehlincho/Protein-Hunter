"""
Generator adapters and panel protocols for the Protein Hunter Figure 2 benchmark.

Paper: bioRxiv 2025.10.10.681530, Figure 2A / 2C / 2F.

  2A  unconditional generation, 100-700 residues          (paper: Boltz-2 only)
  2C  protein binder design, 11 BindCraft targets          vs RFdiffusion, by ipTM
  2F  small-molecule binder design, 4 ligands x 40 designs vs RFdiffusion-AA / BoltzDesign

Every generator exposes the same concepts under different flag names; CAPS below is
the one place that mapping lives. A None value means "this backend has no such flag"
and the runner records the job as unsupported rather than silently dropping the
setting.
"""

import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _env(name):
    """Resolve a conda env to a python executable, preferring the repo-local prefix.

    Envs on this box live in three places: the repo-local prefix, the user's
    ~/.conda, and /ssd/yehlin/envs. protenix exists only in the last one, and the
    repo-local protenix directory is a stub holding just `lib` -- so the search
    has to test for the interpreter itself, not the directory.
    """
    for base in (os.path.join(REPO, ".conda", "envs"),
                 os.path.join(os.path.expanduser("~"), ".conda", "envs"),
                 "/ssd/yehlin/envs"):
        cand = os.path.join(base, name, "bin", "python")
        if os.path.exists(cand):
            return cand
    return os.path.join(os.path.expanduser("~"), ".conda", "envs", name, "bin", "python")


# ── Generator adapters ────────────────────────────────────────────────────────
# script   : entrypoint, relative to repo root
# python   : interpreter (env is baked in; no `conda run` wrapper needed)
# flags    : concept -> CLI flag name
# extra    : always-appended argv
# uncond   : argv enabling unconditional mode, or None if unsupported
# ligand   : flag for a CCD code, or None if the backend cannot take a ligand
# needs_path_override : af3 resolves binaries from PATH inside its own env

GENERATORS = {
    "boltz": {
        "script": "boltz_ph/design.py",
        "python": _env("proteinhunter"),
        "flags": {
            "recycles": "--recycling_steps",
            "target": "--protein_seqs", "name": "--name", "out": "--save_dir",
            "gpu": "--gpu_id", "cycles": "--num_cycles", "designs": "--num_designs",
            "mpnn": "--num_mpnn_samples", "minlen": "--min_protein_length",
            "maxlen": "--max_protein_length", "percent_x": "--percent_X",
            "temperature": "--temperature", "msa": "--msa_mode",
        },
        "ligand": "--ligand_ccd",
        "uncond": ["--mode", "unconditional"],
        "extra": [],
    },
    "af3": {
        "script": "af3_ph/designer.py",
        "python": _env("af3"),
        "flags": {
            "recycles": "--num_recycles",
            "target": "--protein_seq", "name": None, "out": "--output_dir",
            "gpu": "--gpu_id", "cycles": "--num_cycles", "designs": "--num_designs",
            "mpnn": "--num_mpnn_samples", "minlen": "--min_protein_length",
            "maxlen": "--max_protein_length", "percent_x": "--percent_X",
            "temperature": None, "msa": None,
        },
        "ligand": "--ligand_ccd",
        "uncond": None,
        "extra": [],
        "needs_path_override": True,
    },
    "of3": {
        "script": "of3_ph/designer.py",
        "python": _env("proteinhunter"),
        # of3's alanine bias ramps A:-0.5 -> A:0.0, so the final cycle (the one
        # whose structure is kept) has no alanine penalty at all and every design
        # landed at 24-26% alanine -- above the pipeline's 20% cap, which threw
        # all of them away. Boltz's equivalent ramp ends at -0.1; matching it
        # keeps a mild penalty through the last cycle so the two backends are
        # filtered on equal terms instead of relaxing the cap for of3.
        "gen_extra": ["--bias-end", "A:-0.1"],
        "flags": {
            "recycles": None,
            "target": "--protein_seq", "name": None, "out": "--output_dir",
            "gpu": "--gpu_id", "cycles": "--num_cycles", "designs": "--num_designs",
            "mpnn": "--num_mpnn_samples", "minlen": "--min_protein_length",
            "maxlen": "--max_protein_length", "percent_x": "--percent_X",
            "temperature": None, "msa": None,
        },
        "ligand": "--ligand_ccd",
        "uncond": None,
        "extra": [],
    },
    "protenix": {
        "script": "protenix_ph/designer.py",
        "python": _env("protenix"),
        "flags": {
            "recycles": "--protenix_cycle",
            "target": "--protein_seqs", "name": "--name", "out": "--save_dir",
            "gpu": "--gpu_id", "cycles": "--num_cycles", "designs": "--num_designs",
            "mpnn": "--num_mpnn_samples", "minlen": "--min_protein_length",
            "maxlen": "--max_protein_length", "percent_x": "--percent_X",
            "temperature": "--temperature", "msa": None,
        },
        "ligand": "--ligand_ccd",
        "uncond": None,
        "extra": [],
    },
    "chai": {
        "script": "chai_ph/design.py",
        "python": _env("proteinhunter"),
        "flags": {
            "recycles": "--n_recycles",
            "target": "--target_seq", "name": "--jobname", "out": None,
            "gpu": "--gpu_id", "cycles": "--n_cycles", "designs": "--n_trials",
            "mpnn": None, "minlen": "--min_protein_length",
            "maxlen": "--max_protein_length", "percent_x": "--percent_X",
            "temperature": "--temperature", "msa": None,
        },
        "ligand": None,          # chai_ph/design.py has no --ligand_ccd: 2F impossible
        "uncond": None,
        "extra": [],
        "cwd_is_out": True,      # no --save_dir; run it inside the output directory
    },
    "esmfold2": {
        "script": "esmfold2_ph/designer.py",
        "python": _env("esmfold2"),
        "flags": {
            "recycles": None,
            "target": "--protein_seqs", "name": "--name", "out": "--save_dir",
            "gpu": "--gpu_id", "cycles": "--num_cycles", "designs": "--num_designs",
            "mpnn": "--num_mpnn_samples", "minlen": "--min_protein_length",
            "maxlen": "--max_protein_length", "percent_x": "--percent_X",
            "temperature": "--temperature", "msa": None,
        },
        "ligand": "--ligand_ccd",
        "uncond": None,
        "extra": [],
        "ld_library_path": True,   # env numpy needs the env's newer libstdc++
    },
}


# ── Panel 2F: small-molecule targets ──────────────────────────────────────────
# The four RFdiffusion-AA ligands, same set BoltzDesign1 benchmarks on
# (boltz/examples/rfdiffusion_small_molecule/ in yehlincho/BoltzDesign1).
FIG2F_LIGANDS = {
    "IAI": {"pdb": "5sdv", "name": "IAI"},
    "FAD": {"pdb": "7bkc", "name": "FAD"},
    "OQO": {"pdb": "7v11", "name": "OQO"},
    "SAM": {"pdb": "7c7m", "name": "SAM"},
}

# Paper protocol for 2F, from campaigns/benchmark/run_benchmark_ligand.py.
# Deliberate improvement on the paper: num_mpnn is 2, not the paper's 1.
FIG2F_PROTOCOL = dict(
    num_designs=40, num_mpnn=2, num_cycles=6,
    min_len=150, max_len=150, percent_x=100,
    temperature=0.1, msa="single",
    extra=["--use_argmax_mpnn", "--omit_AA", ""],
)

# Success criteria, verbatim from the paper:
#   "backbone RMSD <= 1.5 A, ligand RMSD <= 5 A, interface PAE <= 1.5, and ipTM >= 0.8"
FIG2F_SUCCESS = dict(backbone_rmsd=1.5, ligand_rmsd=5.0, interface_pae=1.5, iptm=0.8)


# ── Panel 2A: unconditional generation ────────────────────────────────────────
FIG2A_LENGTHS = [100, 200, 300, 400, 500, 600, 700]
FIG2A_PROTOCOL = dict(num_designs=8, num_mpnn=2, num_cycles=6, percent_x=100)


# ── Panel 2C: protein binder design ───────────────────────────────────────────
# Targets live in targets_2c.py (the 11-member BindCraft panel). Binder length
# follows the minibinder convention used by BindCraft/RFdiffusion.
FIG2C_PROTOCOL = dict(
    num_designs=10, num_mpnn=2, num_cycles=6,
    min_len=65, max_len=100, percent_x=70, msa="mmseqs",
)


# Panel 2C targets are real proteins, so they need a real MSA. Each backend
# spells that differently, and two have no way to say it at all:
#   boltz     --msa_mode mmseqs
#   af3/of3   --protein_msa mmseqs   (af3's --help omits the keyword; it works)
#   protenix  on by default (it has --no_msa to turn it off)
#   chai      no MSA flag: 2C runs single-sequence, which depresses its scores
#   esmfold2  single-sequence model by design
MSA_2C = {
    "boltz": ("--msa_mode", "mmseqs"),
    "af3": ("--protein_msa", "mmseqs"),
    "of3": ("--protein_msa", "mmseqs"),
    "protenix": (None, None),
    "chai": (None, None),
    "esmfold2": (None, None),
}
NO_MSA_2C = {"chai", "esmfold2"}      # reported alongside their 2C numbers


def supports(gen, panel):
    """Return (ok, reason). Honest refusal beats a job that silently does the wrong thing."""
    g = GENERATORS[gen]
    if panel == "2A" and g["uncond"] is None:
        return False, "no unconditional mode"
    if panel == "2F" and g["ligand"] is None:
        return False, "no --ligand_ccd flag"
    return True, ""


def final_structure_globs(cycles):
    """Filename patterns for a design's final-cycle structure.

    Backends disagree on naming: boltz writes `..._predicted_cycle_6.pdb`
    (1-indexed, underscore) while of3 writes `design_iteration-N/cycle-5.pdb`
    (0-indexed, hyphen). Matching only the boltz form made of3's cells read as
    zero structures even when the designs were good, which both marks the cell
    empty and hides it from AF3 validation. Keep this list in one place so the
    runner and the validator can never disagree about what "finished" means.
    """
    return [
        f"*cycle_{cycles}.pdb", f"*cycle_{cycles}.cif",
        f"*cycle-{cycles - 1}.pdb", f"*cycle-{cycles - 1}.cif",
        "*_final.pdb", "*_final.cif",
    ]


# Folding-trunk recycles, applied to every generator that exposes the knob.
# Left to their own defaults the backends were not comparable: boltz and chai
# run 3, but af3 defaults to 10 and protenix's CLI default is also 10, so those
# two were doing >3x the trunk compute per fold. of3 and esmfold2 expose no
# equivalent (esmfold2's --num_loops is a different mechanism), so they keep
# their internal defaults and that is a stated caveat, not a silent one.
RECYCLES = 3
