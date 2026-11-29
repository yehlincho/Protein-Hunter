import sys
import os
"""Shared nanobody/antibody/scFv CDR utilities used by boltz_ph, af3_ph, and chai_ph."""

from anarci import anarci

# ANARCI shells out to `hmmscan`. It lives in the active conda env's bin, which is
# NOT on PATH when ProteinHunter is launched as a subprocess (gensup.sh, the modality
# smoke tests, any wrapper that does not activate the env) -- ANARCI then dies with a
# bare FileNotFoundError and every antibody design fails for a reason that looks
# nothing like a PATH problem. Put the interpreter's own bin on PATH at import time.
def _ensure_hmmer_on_path() -> None:
    import shutil as _sh
    if _sh.which("hmmscan"):
        return
    _bin = os.path.join(os.path.dirname(sys.executable))
    if os.path.exists(os.path.join(_bin, "hmmscan")):
        os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")


_ensure_hmmer_on_path()

# IMGT CDR definitions (inclusive residue range)
IMGT_CDRS = {
    "CDR1": (27, 38),
    "CDR2": (56, 65),
    "CDR3": (105, 117),
}


def extract_cdrs_from_sequence(sequence, cdr_def=None):
    """Run ANARCI IMGT numbering and return CDR info for a nanobody/antibody.

    Returns:
        full_sequence   (str): canonical sequence from ANARCI (gaps removed)
        masked_sequence (str): framework residues kept, CDR positions replaced with 'X'
        cdr_sequences   (dict): {CDR_name: sequence_string}
        cdr_positions   (list[int]): 0-based indices of all CDR residues
    """
    if cdr_def is None:
        cdr_def = IMGT_CDRS

    results = anarci([("seq1", sequence)], scheme="imgt")
    numbering = results[0][0][0][0]

    full_sequence = []
    imgt_to_actual = {}
    actual_pos = 0

    for (pos, ins), aa in numbering:
        if aa == "-":
            continue
        full_sequence.append(aa)
        imgt_to_actual[(pos, ins)] = actual_pos
        actual_pos += 1

    full_sequence = "".join(full_sequence)

    cdr_sequences = {}
    cdr_positions = {}

    for cdr, (start, end) in cdr_def.items():
        seq = []
        positions = []
        for (pos, ins), aa in numbering:
            if aa == "-":
                continue
            if start <= pos <= end:
                seq.append(aa)
                positions.append(imgt_to_actual[(pos, ins)])
        cdr_sequences[cdr] = "".join(seq)
        cdr_positions[cdr] = (min(positions), max(positions)) if positions else None

    # Build flat list of all CDR 0-based positions and masked sequence
    cdr_positions_list = []
    for k, v in cdr_positions.items():
        if v:
            cdr_positions_list.extend(range(v[0], v[1] + 1))

    masked = list(full_sequence)
    for pos in cdr_positions.values():
        if pos:
            for i in range(pos[0], pos[1] + 1):
                masked[i] = "X"

    masked_sequence = "".join(masked)
    return full_sequence, masked_sequence, cdr_sequences, cdr_positions_list


def extract_cdrs_from_antibody(sequence, cdr_def=None):
    """Auto-detect antibody format and extract CDRs.

    Handles both single-domain (VHH/nanobody) and two-domain (scFv: VH-linker-VL)
    by counting domains found by ANARCI. Returns the same interface as
    extract_cdrs_from_sequence / extract_cdrs_from_scfv.

    CDR keys are prefixed with chain type for scFv (e.g. 'H_CDR1', 'K_CDR3')
    and plain for single-domain (e.g. 'CDR1').
    """
    numbered, alignment, _ = anarci([("ab", sequence)], scheme="imgt")
    hits = numbered[0]
    if not hits:
        raise ValueError("ANARCI found no antibody domains in the sequence.")
    if len(hits) == 1:
        # Single domain (VHH / nanobody)
        return extract_cdrs_from_sequence(sequence, cdr_def=cdr_def)
    else:
        # Two-domain scFv (VH + VL)
        return extract_cdrs_from_scfv(sequence, cdr_def=cdr_def)


def extract_cdrs_from_scfv(sequence, cdr_def=None):
    """Run ANARCI IMGT numbering on a single-chain scFv (VH-linker-VL) and return
    CDR info for both the heavy and light variable domains.

    # scFv example from germinal (https://github.com/SantiagoMille/germinal)
    # PDB: pdbs/scfv.pdb — single chain A, VH(0-119) + linker(120-134) + VL(135-241)

    Returns:
        full_sequence   (str): original sequence unchanged (linker residues kept)
        masked_sequence (str): CDR positions in both VH and VL replaced with 'X';
                               linker and framework residues kept as-is
        cdr_sequences   (dict): {domain_CDR_name: sequence_string} e.g. 'H_CDR1', 'K_CDR3'
        cdr_positions   (list[int]): 0-based indices of all CDR residues (both domains)
    """
    if cdr_def is None:
        cdr_def = IMGT_CDRS

    numbered, alignment, _ = anarci([("scfv", sequence)], scheme="imgt")
    hits = numbered[0]
    details = alignment[0]

    if not hits or len(hits) < 2:
        raise ValueError(
            f"ANARCI found {len(hits) if hits else 0} domain(s); expected 2 (VH + VL). "
            "Check that --seq is a valid VH-linker-VL scFv sequence."
        )

    cdr_sequences = {}
    all_cdr_positions = set()

    for hit, det in zip(hits, details):
        numbering = hit[0]
        q_start = det["query_start"]
        chain_type = det["chain_type"]  # 'H', 'K', or 'L'

        # Map IMGT position → 0-based index in the full scFv sequence
        imgt_to_query = {}
        actual = 0
        for (pos, ins), aa in numbering:
            if aa == "-":
                continue
            imgt_to_query[(pos, ins)] = q_start + actual
            actual += 1

        for cdr_name, (start, end) in cdr_def.items():
            positions = []
            seq = []
            for (pos, ins), aa in numbering:
                if aa == "-":
                    continue
                if start <= pos <= end:
                    q = imgt_to_query[(pos, ins)]
                    positions.append(q)
                    seq.append(sequence[q])
            key = f"{chain_type}_{cdr_name}"
            cdr_sequences[key] = "".join(seq)
            all_cdr_positions.update(positions)

    masked = list(sequence)
    for idx in all_cdr_positions:
        masked[idx] = "X"

    return sequence, "".join(masked), cdr_sequences, sorted(all_cdr_positions)


def framework_fixed_positions(masked_sequence, binder_chain="A"):
    """Return LigandMPNN-style fixed residue strings for framework positions.

    Args:
        masked_sequence: output of extract_cdrs_from_sequence — X at CDR positions
        binder_chain: chain letter for the binder (default 'A')

    Returns:
        list[str]: e.g. ['A1', 'A2', 'A5', ...] — 1-based, CDR positions excluded
    """
    return [
        f"{binder_chain}{i + 1}"
        for i, aa in enumerate(masked_sequence)
        if aa != "X"
    ]
