"""
OpenFold3 folding wrapper for ProteinHunter.

Loads the OF3 model once into a module-level singleton and re-uses it across
all prediction calls in the same process — eliminating the per-call checkpoint
reload that made the subprocess approach ~5-10× slower.

Install:  pip install openfold3 && setup_openfold
"""

import json
# Resolve `openfold3` to the repo's vendored tree before anything imports it.
# Run as a script, sys.path[0] is of3_ph/, not the repo root, so add it first.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import of3_ph._vendor  # noqa: F401  (import for side effect: sys.path)
import os
import random
import shutil
from pathlib import Path


_AA = list("ACDEFGHIKLMNPQRSTVWY")
# Nucleotide alphabets for DNA/RNA binder seeds. The "unknown" token differs from
# protein ('X'): a nucleic chain uses 'N', which is what NAMPNN and the structure
# predictors expect for a masked base.
_NA = {"dna": list("ACGT"), "rna": list("ACGU")}

_RUNNER_YAML = Path(__file__).parent / "runner_no_deepspeed.yml"

# Cached properties on InferenceExperimentRunner that are output-dir or
# query-specific and must be evicted before each new prediction call so that
# the new output_dir / inference_query_set is picked up.
_PER_CALL_CACHED = (
    "output_dir",
    "log_dir",
    "data_module_config",
    "lightning_data_module",
    "callbacks",
    "trainer",
)


def _make_initial_sequence(length: int, percent_X: float = 100.0,
                           binder_type: str = "protein") -> str:
    """Build an initial sequence with `percent_X` unknown residues.

    Unknown residues are represented as 'X'; the rest are drawn uniformly
    from the 20 canonical amino acids (matching the AF3 designer convention).

    For a DNA/RNA binder the seed must live in the nucleotide alphabet instead —
    an amino-acid seed handed to a nucleic chain is silently mis-tokenised by the
    structure predictor, so cycle 0 hallucinates from garbage.
    """
    if binder_type in _NA:
        num_n = round(length * percent_X / 100.0)
        seq = ["N"] * num_n + [random.choice(_NA[binder_type]) for _ in range(length - num_n)]
    else:
        num_x = round(length * percent_X / 100.0)
        seq = ["X"] * num_x + [random.choice(_AA) for _ in range(length - num_x)]
    random.shuffle(seq)
    return "".join(seq)


def process_msa_for_of3(chain_id: str, sequence: str, msa_dir: Path) -> Path:
    """Fetch mmseqs2 MSA and save as mmseqs_colabfold.a3m.

    OF3's MSA parser filters files by basename against max_seq_counts, which
    only recognises specific names including 'mmseqs_colabfold'.  The upstream
    process_msa() saves as 'msa.a3m'; this wrapper renames it so OF3 picks it
    up correctly.
    """
    from af3_ph.msa import process_msa

    src = process_msa(chain_id, sequence, msa_dir)   # → .../B_env/msa.a3m
    dst = src.parent / "mmseqs_colabfold.a3m"
    # process_msa may replace the same chain's source file for a new sequence.
    # Refresh the OF3 basename too, rather than retaining an older target's MSA.
    shutil.copyfile(src, dst)
    return dst


def resolve_protein_chain_ids(protein_seqs, protein_ids=None, binder_chain="A", reserved_ids=()):
    """Assign IDs to every target rather than silently dropping unlabelled targets."""
    if not protein_seqs:
        return []
    ids = list(protein_ids or [])
    used = {binder_chain, *reserved_ids}
    if ids:
        if len(ids) != len(protein_seqs):
            raise ValueError("Target protein sequence and chain-ID counts must match.")
        if any(not cid or cid in used for cid in ids) or len(set(ids)) != len(ids):
            raise ValueError("Target protein chain IDs must be nonempty and unique across the query.")
        return ids
    available = [cid for cid in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if cid not in used]
    if len(protein_seqs) > len(available):
        raise ValueError("Too many target proteins for the available chain IDs.")
    return available[:len(protein_seqs)]


def build_of3_query(
    query_name: str,
    binder_seq: str,
    binder_chain: str = "A",
    protein_seqs=None,
    protein_ids=None,
    protein_msa_paths: dict | None = None,
    nucleic_seqs=None,
    nucleic_ids=None,
    nucleic_types=None,
    ligand_smiles=None,
    ligand_ccd=None,
    ligand_ids=None,
    seed: int = 42,
    use_msas: bool = False,
    binder_type: str = "protein",
) -> dict:
    """Build an OpenFold3 inference query dict.

    The returned dict can be serialised to JSON and passed to
    `run_openfold predict --query_json`.

    Args:
        query_name:     Unique name for this prediction (used as output sub-dir).
        binder_seq:     Protein sequence for the binder chain.
        binder_chain:   Chain ID label for the binder (default "A").
        protein_seqs:   Target protein sequence(s).
        protein_ids:    Corresponding chain ID(s) for target proteins.
        nucleic_seqs:   Nucleic-acid sequence(s).
        nucleic_ids:    Corresponding chain ID(s).
        nucleic_types:  "dna" or "rna" per nucleic chain.
        ligand_smiles:  SMILES string(s) for small-molecule chains.
        ligand_ccd:     CCD code(s) for small-molecule chains.
        ligand_ids:     Chain IDs for ligand entries.
        protein_msa_paths: Dict mapping chain_id → path to .a3m file for that
                        target chain. When provided the .a3m is passed as
                        main_msa_file_paths in the OF3 query (unpaired MSA).
                        Binder chain never gets an MSA.
        seed:           Diffusion seed stored in the query (does not affect the
                        output directory name — that uses the model seed, 42).
        use_msas:       Query-level flag; set True when passing msa_paths.
        binder_type:    "protein" | "antibody" | "dna" | "rna". Decides the binder
                        chain's molecule_type.
    """
    chains = []

    # ── Binder chain ──────────────────────────────────────────────
    # `--binder-type dna|rna` designs the binder with NAMPNN, which emits a
    # nucleotide sequence. Declaring it "protein" here made OF3 tokenise that
    # sequence as amino acids — a silently wrong fold, not an error. An antibody
    # binder is still an ordinary protein chain.
    binder_molecule_type = binder_type if binder_type in ("dna", "rna") else "protein"
    chains.append({
        "molecule_type": binder_molecule_type,
        "chain_ids": [binder_chain],
        "sequence": binder_seq,
    })

    # ── Target protein chains ──────────────────────────────────────
    protein_msa_paths = protein_msa_paths or {}
    reserved_ids = list(nucleic_ids or []) if nucleic_seqs else []
    if ligand_smiles or ligand_ccd:
        reserved_ids.extend(ligand_ids or [])
    protein_ids = resolve_protein_chain_ids(protein_seqs, protein_ids, binder_chain, reserved_ids)
    if protein_seqs:
        for seq, cid in zip(protein_seqs, protein_ids):
            if seq and cid:
                chain: dict = {
                    "molecule_type": "protein",
                    "chain_ids": [cid],
                    "sequence": seq,
                }
                if cid in protein_msa_paths:
                    chain["main_msa_file_paths"] = [str(protein_msa_paths[cid])]
                chains.append(chain)

    # ── Nucleic acid chains ────────────────────────────────────────
    if nucleic_seqs and nucleic_ids and nucleic_types:
        for seq, cid, nt in zip(nucleic_seqs, nucleic_ids, nucleic_types):
            if seq and cid:
                chains.append({
                    "molecule_type": nt.lower(),
                    "chain_ids": [cid],
                    "sequence": seq,
                })

    # ── Ligand chains ──────────────────────────────────────────────
    assigned_ligand_ids = set()
    if ligand_smiles and ligand_ids:
        for smiles, cid in zip(ligand_smiles, ligand_ids):
            if smiles and cid and cid not in assigned_ligand_ids:
                chains.append({
                    "molecule_type": "ligand",
                    "chain_ids": [cid],
                    "smiles": smiles,
                })
                assigned_ligand_ids.add(cid)

    if ligand_ccd and ligand_ids:
        for ccd, cid in zip(ligand_ccd, ligand_ids):
            if ccd and cid and cid not in assigned_ligand_ids:
                chains.append({
                    "molecule_type": "ligand",
                    "chain_ids": [cid],
                    "ccd_codes": [ccd],
                })
                assigned_ligand_ids.add(cid)

    return {
        "seeds": [seed],
        "queries": {
            query_name: {
                "chains": chains,
                "use_msas": use_msas,
            }
        },
    }


class OF3InProcessRunner:
    """Loads OF3 model weights once; runs predictions in-process.

    Eliminates the per-call checkpoint reload that made the subprocess approach
    slow.  The model seed is fixed at 42 (OF3 default), so output paths always
    use seed_42/.
    """

    def __init__(
        self,
        gpu_id: int = 0,
        ckpt_path=None,
        runner_yaml: str | None = str(_RUNNER_YAML),
        model_seed: int | None = None,
    ):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu_id))

        from openfold3.core.config import config_utils
        from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
        from openfold3.entry_points.validator import InferenceExperimentConfig

        runner_args = config_utils.load_yaml(runner_yaml) if runner_yaml else {}
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=ckpt_path,
            **runner_args,
        )
        # The MODEL seed lives in experiment_settings.seeds; the query-level "seeds" field is
        # stored but does not drive sampling, so varying it alone reproduces the same structure
        # bit-for-bit. Set it here to get genuinely different diffusion draws.
        if model_seed is not None:
            expt_config.experiment_settings.seeds = [int(model_seed)]
        self.model_seed = int(model_seed) if model_seed is not None else 42
        # output_dir is required by the config; use a tmp placeholder — it will
        # be overridden on every predict() call before anything reads it.
        expt_config.experiment_settings.output_dir = Path("/tmp/of3_ph_placeholder")

        self._inner = InferenceExperimentRunner(
            expt_config,
            num_diffusion_samples=1,
            output_dir=Path("/tmp/of3_ph_placeholder"),
        )
        self._inner.setup()
        print("[OF3] Model loaded in-process — weights will be reused across all predictions.")

    def predict(
        self,
        query_dict: dict,
        output_dir: str,
        query_name: str,
        num_diffusion_samples: int = 1,
    ) -> dict:
        """Run one OF3 prediction in-process and return output file paths."""
        from openfold3.projects.of3_all_atom.config.inference_query_format import (
            InferenceQuerySet,
        )

        out = Path(output_dir)

        # Write query JSON for traceability
        query_dir = out / "of3_queries"
        query_dir.mkdir(parents=True, exist_ok=True)
        (query_dir / f"{query_name}_query.json").write_text(
            json.dumps(query_dict, indent=2)
        )

        # Point the config at the new output directory, then evict all
        # cached properties that depend on output_dir or inference_query_set
        # so they are recomputed for this call.  lightning_module is NOT
        # evicted — that is the expensive part we want to keep.
        self._inner.experiment_config.experiment_settings.output_dir = out
        for attr in _PER_CALL_CACHED:
            self._inner.__dict__.pop(attr, None)

        if num_diffusion_samples != 1:
            self._inner.set_num_diffusion_samples(num_diffusion_samples)

        query_set = InferenceQuerySet.model_validate(query_dict)
        self._inner.run(query_set)
        self._inner.cleanup()

        # Output sub-dir uses the model seed (InferenceExperimentSettings default = 42),
        # not the diffusion seed stored in query_dict["seeds"].
        model_seed = getattr(self, "model_seed", 42)
        sample_dir = out / query_name / f"seed_{model_seed}"
        prefix = f"{query_name}_seed_{model_seed}_sample_1"

        return {
            "structure": str(sample_dir / f"{prefix}_model.pdb"),
            "conf_aggregated": str(sample_dir / f"{prefix}_confidences_aggregated.json"),
            "conf_full": str(sample_dir / f"{prefix}_confidences.json"),
        }


# Module-level singleton — created on first call to run_of3_predict().
_global_runner: OF3InProcessRunner | None = None
_global_runner_seed: int | None = None


def run_of3_predict(
    query_dict: dict,
    output_dir: str,
    query_name: str,
    seed: int = 42,
    num_diffusion_samples: int = 1,
    gpu_id: int = 0,
    ckpt_path=None,
    use_msa_server: bool = False,
    use_templates: bool = False,
    runner_yaml: str | None = str(_RUNNER_YAML),
) -> dict:
    """Run OpenFold3 in-process and return output file paths.

    On the first call the model is loaded from disk (once).  Subsequent calls
    skip the checkpoint load and go straight to inference.

    Args:
        query_dict:            Output of `build_of3_query`.
        output_dir:            Root directory where OF3 writes its results.
        query_name:            Query name (must match the key in query_dict).
        seed:                  Diffusion seed stored in query_dict.
        num_diffusion_samples: Diffusion samples to generate.
        gpu_id:                Index of GPU (sets CUDA_VISIBLE_DEVICES once at
                               model load; ignored on subsequent calls).
        ckpt_path:             Optional path to model checkpoint.
        use_msa_server:        Unused (MSA off for binder design).
        use_templates:         Unused (templates off for binder design).
        runner_yaml:           Runner YAML override; defaults to
                               runner_no_deepspeed.yml.

    Returns:
        Dict with keys "structure" (.pdb), "conf_aggregated", "conf_full".
    """
    # The singleton is keyed on the model seed: changing the seed needs a new runner, because
    # experiment_settings.seeds is baked into the config at construction. Callers that want
    # several seeds should loop seed-outer / design-inner so the checkpoint loads once per
    # seed rather than once per prediction.
    global _global_runner, _global_runner_seed
    _want = int(seed)
    if _global_runner is None or _global_runner_seed != _want:
        _global_runner = OF3InProcessRunner(
            gpu_id=gpu_id,
            ckpt_path=ckpt_path,
            runner_yaml=runner_yaml,
            model_seed=_want,
        )
        _global_runner_seed = _want
    return _global_runner.predict(
        query_dict=query_dict,
        output_dir=output_dir,
        query_name=query_name,
        num_diffusion_samples=num_diffusion_samples,
    )
