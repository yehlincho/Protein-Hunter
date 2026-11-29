"""Process-wide MSA cache, keyed on the query sequence.

Both MSA clients (`af3_ph/msa.py` and `boltz_ph/model_utils.py`) write their a3m
into the *run's* output directory, so a second campaign against the same target
re-runs the ColabFold search from scratch. There are 63 `msa_cache.json` files in
this repo, most of them re-derivations of a handful of targets. Caching by
sequence instead of by run directory removes those searches
(measured on protenix: 747 s live -> 100 s cached, identical pLDDT/pTM).

**On by default**, at `~/.cache/proteinhunter/msa`. Every failure path falls back
to searching, so the worst case is today's behaviour.

    PH_MSA_CACHE=/ssd/yehlin/msa_cache   # use a different directory
    PH_MSA_CACHE=0                       # disable entirely
    PH_MSA_REFRESH=1                     # re-search and overwrite the entry

One file per sequence hash, never one shared JSON: `gensup.sh` keeps several
design arms alive at once, and concurrent writers to a single JSON would
interleave and corrupt it. Per-sequence files plus an atomic rename make
concurrent writers safe without a lock -- the loser of a race overwrites an
identical file.

A cached MSA is frozen against later ColabFold database updates. For a benchmark
that is a feature (the input stops moving between runs); for production, use
`PH_MSA_REFRESH=1` when a fresh search is wanted.
"""
import hashlib
import os
import shutil
from pathlib import Path
from typing import Optional

_DEFAULT = Path.home() / ".cache" / "proteinhunter" / "msa"
_TRUTHY = {"1", "on", "true", "yes"}
_FALSEY = {"0", "off", "false", "no"}


def cache_dir() -> Optional[Path]:
    """The active cache directory, or None when the cache is disabled."""
    raw = os.environ.get("PH_MSA_CACHE", "").strip()
    if not raw or raw.lower() in _TRUTHY:
        return _DEFAULT                       # default: on
    if raw.lower() in _FALSEY:
        return None                           # PH_MSA_CACHE=0 opts out
    return Path(raw).expanduser()


def _entry(sequence: str) -> Optional[Path]:
    d = cache_dir()
    if d is None:
        return None
    # Hash the bare sequence: the same target reached through different chain ids
    # or run directories must land on one entry.
    digest = hashlib.sha256(sequence.strip().upper().encode()).hexdigest()[:32]
    return d / f"{digest}.a3m"


def _looks_like_a3m(path: Path) -> bool:
    """Cheap sanity check before an alignment is cached or served.

    ColabFold can return a 0-byte body or an HTML error page (502s are common under
    load). Either would otherwise be stored under the sequence hash and served as a
    hit forever, with no TTL -- one transient failure permanently pinning a bad
    alignment for that target. Checks the first line only, so it stays O(1).
    """
    try:
        if path.stat().st_size == 0:
            return False
        with open(path, "r", errors="replace") as fh:
            first = fh.readline().lstrip()
        return first.startswith(">")
    except OSError:
        return False


def refresh_requested() -> bool:
    return os.environ.get("PH_MSA_REFRESH", "").strip().lower() in _TRUTHY


def lookup(sequence: str, dest: Path) -> bool:
    """Copy a cached a3m for `sequence` to `dest`. True when it was a hit.

    Copies rather than symlinks so callers stay free to rewrite their own copy
    (and so a later cache wipe cannot empty a live run's inputs).
    """
    entry = _entry(sequence)
    if entry is None or refresh_requested() or not entry.exists():
        return False
    if not _looks_like_a3m(entry):
        # Evict rather than serve a truncated or HTML-error body.
        print(f"[MSA] cached {entry.name} is not a valid a3m; discarding and re-searching")
        try:
            entry.unlink()
        except OSError:
            pass
        return False
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry, dest)
        print(f"[MSA] cache hit {entry.name} -> {dest}")
        return True
    except OSError as e:          # unreadable cache must never fail the run
        print(f"[MSA] cache read failed ({e}); searching instead")
        return False


def store(sequence: str, src: Path) -> None:
    """Add `src` to the cache under `sequence`. Never raises."""
    entry = _entry(sequence)
    if entry is None or not Path(src).exists():
        return
    if not _looks_like_a3m(Path(src)):
        print(f"[MSA] refusing to cache {Path(src).name}: not a valid a3m")
        return
    try:
        entry.parent.mkdir(parents=True, exist_ok=True)
        # Same-directory temp + atomic replace: a concurrent writer either sees
        # the old file or the new one, never a half-written a3m.
        tmp = entry.with_suffix(f".a3m.tmp.{os.getpid()}")
        shutil.copyfile(src, tmp)
        os.replace(tmp, entry)
        print(f"[MSA] cached {entry.name} ({entry.stat().st_size / 1e6:.1f} MB)")
    except OSError as e:          # a full disk must not kill a design run
        print(f"[MSA] cache write failed ({e}); continuing")
