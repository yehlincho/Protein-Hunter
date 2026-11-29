#!/usr/bin/env python
"""
EGFR-MET Bridging Binder Design Pipeline

Designs binders that bridge two protein targets (e.g., EGFR and MET) positioned
at a specified distal distance (default 12.5 nm = 125 Å, range 10–15 nm).

How the distal positioning works
---------------------------------
1. A combined CIF template is created from individual target CIFs.
   - Target 1 centroid is moved to the origin.
   - Target 2 centroid is placed along the X-axis at *target_distance_nm* × 10 Å.
2. Per-chain single-chain CIFs are extracted from the combined template.
   AF3 sees each target's 3D coordinates (including the global offset) as
   structural constraints, so the two targets are effectively anchored at
   the specified separation.
3. The binder (chain A, length min/max controlled by existing args) is
   then designed to fill the space between them.

Usage (two-target template mode)
---------------------------------
    python run_egfr_met_binder.py \\
        --target1-cif  path/to/egfr_domain.cif --target1-chain A \\
        --target2-cif  path/to/met_domain.cif  --target2-chain A \\
        --target-distance-nm 12.5 \\
        --output-dir   af3_ph_results/EGFR_MET_distal_binder \\
        --num-designs  300 --num-cycles 6 --num-mpnn-samples 2 \\
        --percent-X 65 --protein-msa mmseqs \\
        --min-protein-length 120 --max-protein-length 140 \\
        --flash_attention_implementation cudnn \\
        --bias-start "A:-0.5" --bias-end "A:0.0" --temperature-start 0.1

Usage (sequence-only mode, no templates – identical to original pipeline)
---------------------------------------------------------------------------
    python run_egfr_met_binder.py \\
        --protein-seq  "EGFR_SEQ:MET_SEQ" --protein-msa mmseqs \\
        --output-dir   af3_ph_results/EGFR_MET_seq_only \\
        ... (all other designer.py flags work unchanged)
"""

import copy
import os
import sys
import argparse
import numpy as np

# ── runtime paths ──────────────────────────────────────────────────────────
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
MODEL_DIR = "/home/jupyter-yehlin/alphafold3/models"

package_dir = os.path.expanduser("~/alphafold3/src")
sys.path.insert(0, package_dir)

# ── imports (lightweight – heavy AF3 deps loaded inside designer.main()) ──
from af3_ph.af_utils import add_release_date_to_cif, sequence_from_structure, pdb_to_cif


# ───────────────────────────────────────────────────────────────────────────
# Core utility: build a combined CIF with two targets at a specified distance
# ───────────────────────────────────────────────────────────────────────────

def create_distal_combined_template(
    cif1_path: str,
    chain1_id: str,
    cif2_path: str,
    chain2_id: str,
    target_distance_nm: float = 12.5,
    output_cif: str | None = None,
    output_chain1_id: str = "B",
    output_chain2_id: str = "C",
) -> tuple[str, str, str]:
    """
    Build a single CIF file that contains two target chains separated by
    *target_distance_nm* nanometres (centroid-to-centroid along the X-axis).

    Parameters
    ----------
    cif1_path        : path to the CIF/PDB template for target 1
    chain1_id        : chain ID of the target 1 domain inside cif1_path
    cif2_path        : path to the CIF/PDB template for target 2
    chain2_id        : chain ID of the target 2 domain inside cif2_path
    target_distance_nm : separation in nanometres (1 nm = 10 Å). Default 12.5 nm.
    output_cif       : path for the combined output CIF
    output_chain1_id : chain letter for target 1 in the combined CIF (default "B")
    output_chain2_id : chain letter for target 2 in the combined CIF (default "C")

    Returns
    -------
    (combined_cif_path, seq1, seq2)
        combined_cif_path – path to the written combined CIF
        seq1              – amino-acid sequence of target 1 extracted from CIF
        seq2              – amino-acid sequence of target 2 extracted from CIF
    """
    import gemmi

    target_distance_A = target_distance_nm * 10.0

    # --- helpers -----------------------------------------------------------

    def _read_chain(cif_path: str, chain_id: str) -> tuple:
        """Return (gemmi.Structure, first model, named chain)."""
        # Convert PDB → CIF on-the-fly if needed (pdb_to_cif is already imported)
        if cif_path.lower().endswith(".pdb"):
            cif_path = pdb_to_cif(cif_path)
        st = gemmi.read_structure(cif_path)
        model = st[0]
        try:
            chain = model[chain_id]
        except Exception:
            raise ValueError(
                f"Chain '{chain_id}' not found in {cif_path}. "
                f"Available chains: {[c.name for c in model]}"
            )
        return st, model, chain

    def _ca_centroid(chain) -> np.ndarray:
        """Mean position of all Cα atoms in the chain."""
        coords = [
            [a.pos.x, a.pos.y, a.pos.z]
            for res in chain
            for a in res
            if a.name == "CA"
        ]
        if not coords:
            raise ValueError(
                f"No Cα atoms found in chain '{chain.name}'. "
                "Is this a protein chain?"
            )
        return np.mean(coords, axis=0)

    def _translate_chain(chain, t: np.ndarray) -> None:
        """Shift every atom in *chain* by translation vector *t* (in Å)."""
        for residue in chain:
            for atom in residue:
                atom.pos = gemmi.Position(
                    atom.pos.x + t[0],
                    atom.pos.y + t[1],
                    atom.pos.z + t[2],
                )

    # --- load chains -------------------------------------------------------
    _, _, chain1_orig = _read_chain(cif1_path, chain1_id)
    _, _, chain2_orig = _read_chain(cif2_path, chain2_id)

    # deep-copy so we don't mutate the original structures
    chain1 = chain1_orig.clone()
    chain2 = chain2_orig.clone()

    # --- compute centroids & translations ----------------------------------
    c1 = _ca_centroid(chain1)
    c2 = _ca_centroid(chain2)

    # Center target 1 at origin; place target 2 at (D, 0, 0)
    t1 = -c1
    t2 = np.array([target_distance_A, 0.0, 0.0]) - c2

    _translate_chain(chain1, t1)
    _translate_chain(chain2, t2)

    # Verify
    c1_after = _ca_centroid(chain1)
    c2_after = _ca_centroid(chain2)
    actual_dist = np.linalg.norm(c2_after - c1_after)
    print(
        f"[create_distal_combined_template] "
        f"Target 1 centroid: {c1_after.round(1)}, "
        f"Target 2 centroid: {c2_after.round(1)}, "
        f"Distance: {actual_dist/10:.2f} nm ({actual_dist:.1f} Å)"
    )

    # --- rename chains & build combined structure --------------------------
    chain1.name = output_chain1_id
    chain2.name = output_chain2_id

    combined_st = gemmi.Structure()
    combined_st.name = "combined_distal_template"
    combined_model = gemmi.Model("1")
    combined_model.add_chain(chain1)
    combined_model.add_chain(chain2)
    combined_st.add_model(combined_model)

    # --- write CIF ---------------------------------------------------------
    if output_cif is None:
        output_cif = f"combined_distal_template_{int(target_distance_nm)}nm.cif"

    combined_st.make_mmcif_document().write_file(output_cif)
    add_release_date_to_cif(output_cif)

    # --- extract sequences -------------------------------------------------
    seqs = sequence_from_structure(output_cif)
    seq1 = seqs.get(output_chain1_id, "")
    seq2 = seqs.get(output_chain2_id, "")

    print(
        f"[create_distal_combined_template] Saved combined template → {output_cif}\n"
        f"  Chain {output_chain1_id}: {len(seq1)} residues (target 1)\n"
        f"  Chain {output_chain2_id}: {len(seq2)} residues (target 2)\n"
        f"  Requested separation: {target_distance_nm} nm"
    )

    return output_cif, seq1, seq2


# ───────────────────────────────────────────────────────────────────────────
# Argument parsing
# ───────────────────────────────────────────────────────────────────────────

def parse_egfr_met_args() -> tuple[argparse.Namespace, list[str]]:
    """
    Parse EGFR-MET–specific args; leave everything else for designer.main().
    Returns (egfr_met_args, remaining_argv_for_designer).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,  # allow unknown args to pass through
    )

    grp = parser.add_argument_group("Two-target template positioning")
    grp.add_argument(
        "--target1-cif", "--target1_cif",
        type=str, default="", dest="target1_cif",
        help="CIF or PDB template for target 1 (e.g., EGFR binding domain). "
             "If omitted, no structure template is used for target 1.",
    )
    grp.add_argument(
        "--target1-chain", "--target1_chain",
        type=str, default="A", dest="target1_chain",
        help="Chain ID inside --target1-cif to use as target 1.",
    )
    grp.add_argument(
        "--target2-cif", "--target2_cif",
        type=str, default="", dest="target2_cif",
        help="CIF or PDB template for target 2 (e.g., MET binding domain). "
             "If omitted, no structure template is used for target 2.",
    )
    grp.add_argument(
        "--target2-chain", "--target2_chain",
        type=str, default="A", dest="target2_chain",
        help="Chain ID inside --target2-cif to use as target 2.",
    )
    grp.add_argument(
        "--target-distance-nm", "--target_distance_nm",
        type=float, default=12.5, dest="target_distance_nm",
        help="Centroid-to-centroid distance between target 1 and target 2 in nm. "
             "10–15 nm is recommended for a bridging binder that fills the gap "
             "between two distal targets. Default: 12.5 nm (125 Å).",
    )
    grp.add_argument(
        "--combined-template-dir", "--combined_template_dir",
        type=str, default=None, dest="combined_template_dir",
        help="Directory in which to save the combined positioning template CIF. "
             "Default: <output-dir>/templates/",
    )

    parser.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS)

    args, remaining = parser.parse_known_args()
    return args, remaining


# ───────────────────────────────────────────────────────────────────────────
# Helper: pull a flag value out of an argv list without modifying it
# ───────────────────────────────────────────────────────────────────────────

def _get_flag_value(argv: list[str], *flag_names) -> str | None:
    for i, arg in enumerate(argv):
        if arg in flag_names and i + 1 < len(argv):
            return argv[i + 1]
    return None


def _remove_flags(argv: list[str], *flag_names) -> list[str]:
    """Remove --flag value pairs (or bare flags) from argv."""
    result = []
    skip = False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg in flag_names:
            skip = True
            continue
        result.append(arg)
    return result


# ───────────────────────────────────────────────────────────────────────────
# Main entry point
# ───────────────────────────────────────────────────────────────────────────

def main():
    two_target_args, designer_argv = parse_egfr_met_args()

    # ── resolve output_dir (needed for template sub-directory) ─────────────
    output_dir = _get_flag_value(
        designer_argv, "--output-dir", "--output_dir"
    ) or "af3_ph_results/EGFR_MET_distal_binder"

    template_dir = two_target_args.combined_template_dir or os.path.join(
        output_dir, "templates"
    )
    os.makedirs(template_dir, exist_ok=True)

    # ── build combined positioning template if both CIFs are provided ──────
    combined_cif_path = None
    seq1 = ""
    seq2 = ""

    has_t1 = bool(two_target_args.target1_cif)
    has_t2 = bool(two_target_args.target2_cif)

    if has_t1 and has_t2:
        combined_cif_name = os.path.join(
            template_dir,
            f"combined_distal_{int(two_target_args.target_distance_nm)}nm.cif",
        )
        print(
            f"\n[run_egfr_met_binder] Positioning targets:\n"
            f"  Target 1: {two_target_args.target1_cif}  chain={two_target_args.target1_chain}\n"
            f"  Target 2: {two_target_args.target2_cif}  chain={two_target_args.target2_chain}\n"
            f"  Separation: {two_target_args.target_distance_nm} nm\n"
        )
        combined_cif_path, seq1, seq2 = create_distal_combined_template(
            cif1_path=two_target_args.target1_cif,
            chain1_id=two_target_args.target1_chain,
            cif2_path=two_target_args.target2_cif,
            chain2_id=two_target_args.target2_chain,
            target_distance_nm=two_target_args.target_distance_nm,
            output_cif=combined_cif_name,
            output_chain1_id="B",
            output_chain2_id="C",
        )
    elif has_t1 or has_t2:
        print(
            "[run_egfr_met_binder] WARNING: Only one target CIF provided. "
            "Provide both --target1-cif and --target2-cif to enable "
            "distal positioning. Running in sequence-only mode."
        )

    # ── inject template args into designer argv ────────────────────────────
    # Remove any pre-existing template/protein-seq args that we'll override
    flags_to_remove = (
        "--template-path", "--template_path",
        "--template-chain-id", "--template_chain_id",
    )

    if combined_cif_path:
        designer_argv = _remove_flags(designer_argv, *flags_to_remove)
        designer_argv += [
            "--template-path",    f"{combined_cif_path}:{combined_cif_path}",
            "--template-chain-id", "B:C",
        ]

        # Inject sequences only if --protein-seq not already set
        has_protein_seq = _get_flag_value(
            designer_argv, "--protein-seq", "--protein_seq"
        )
        if not has_protein_seq and seq1 and seq2:
            designer_argv += ["--protein-seq", f"{seq1}:{seq2}"]
            print(
                f"[run_egfr_met_binder] Injected protein sequences from templates:\n"
                f"  Target 1 ({len(seq1)} aa): {seq1[:60]}...\n"
                f"  Target 2 ({len(seq2)} aa): {seq2[:60]}..."
            )

    # ── ensure model_dir is set ────────────────────────────────────────────
    if not _get_flag_value(designer_argv, "--model-dir", "--model_dir"):
        designer_argv += ["--model_dir", MODEL_DIR]

    # ── hand off to designer.main() ────────────────────────────────────────
    sys.argv = ["af3_ph/designer.py"] + designer_argv

    print(
        "\n[run_egfr_met_binder] Launching designer with:\n  "
        + " \\\n  ".join(sys.argv)
        + "\n"
    )

    from af3_ph.designer import main as designer_main
    designer_main()


# ───────────────────────────────────────────────────────────────────────────
# Example configurations (uncomment one block and run with `python run_egfr_met_binder.py`)
# ───────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Example 1: Two-target template mode with distal positioning ─────────
    # Provide CIF templates for each target; the script automatically builds a
    # combined template with the two targets 12.5 nm apart, then designs a
    # bridging binder between them.
    #
    # sys.argv = [
    #     "run_egfr_met_binder.py",
    #     # ── Two-target positioning ──
    #     "--target1-cif",         "EGFR_MET/egfr_domain.cif",
    #     "--target1-chain",       "A",
    #     "--target2-cif",         "EGFR_MET/met_domain.cif",
    #     "--target2-chain",       "A",
    #     "--target-distance-nm",  "12.5",   # 10–15 nm, i.e., 100–150 Å
    #     # ── Output ──
    #     "--output-dir",    "af3_ph_results/EGFR_MET_distal_binder_12nm",
    #     # ── Design settings ──
    #     "--num-designs",         "300",
    #     "--num-cycles",          "6",
    #     "--num-mpnn-samples",    "2",
    #     "--percent-X",           "65",
    #     "--min-protein-length",  "120",
    #     "--max-protein-length",  "140",
    #     # ── MSA for targets ──
    #     "--protein-msa",         "mmseqs",
    #     # ── AF3 settings ──
    #     "--flash_attention_implementation", "cudnn",
    #     "--bias-start",          "A:-0.5",
    #     "--bias-end",            "A:0.0",
    #     "--temperature-start",   "0.1",
    # ]

    # ── Example 2: Sequence-only mode (no distal template) ─────────────────
    # Falls back to the original designer pipeline; --target1/2-cif not set.
    # Identical to calling af3_ph/designer.py directly.
    #
    # sys.argv = [
    #     "run_egfr_met_binder.py",
    #     "--output-dir",   "af3_ph_results/EGFR_MET_seq_only",
    #     "--num-designs",  "300",
    #     "--num-cycles",   "6",
    #     "--num-mpnn-samples", "2",
    #     "--percent-X",    "65",
    #     "--protein-seq",
    #         "RKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILK"
    #         "TVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDG"
    #         "DVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVS"
    #         ":"
    #         "MKYQLPNFTAETPIQNVILHEHHIFLGATNYIYVLNEEDLQKVAEYKTGPVLEHPDCFPCQDC"
    #         "SSKANLSGGVWKDNINMALVVDTYYDDQLISCGSVNRGTCQRHVFPHNHTADIQSEVHCIFSPQ"
    #         "IEEPSQCPDCVVSALGAKVLSSVKDRFINFFVGNTINSSYFPDHPLHSISVRRLKETKDGFMFL"
    #         "TDQSYIDVLPEFRDSYPIKYVHAFESNNFIYFLTVQRETLDAQTFHTRIIRFCSINSGLHSYME"
    #         "MPLECILTEKRKKRSTKKEVFNILQAAYVSKPGAQLARQIGASLNDDILFGVFAQSKPDSAEPM"
    #         "DRSAMCAFPIKYVNDFFNKIVNKNNVRCLQHFYGPNHEHCFNRTLLRNSSGCEARRDEYRTEFT"
    #         "TALQRVDLFMGQFSEVLLTSISTFIKGDLTIANLGTSEGRFMQVVVSRSGPSTPHVNFLLDSHP"
    #         "VSPEVIVEHTLNQNGYTLVITGKKITKIPLNGLGCRHFQSCSQCLSAPPFVQCGWCHDKCVRSE"
    #         "ECLSGTWTQQICLPA",
    #     "--protein-msa",  "mmseqs",
    #     "--flash_attention_implementation", "cudnn",
    #     "--min-protein-length", "120",
    #     "--max-protein-length", "140",
    #     "--bias-start",   "A:-0.5",
    #     "--bias-end",     "A:0.0",
    #     "--temperature-start", "0.1",
    # ]

    main()
