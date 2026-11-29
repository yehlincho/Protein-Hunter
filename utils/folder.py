"""The folding-backend adapter contract.

ESMFold2 exposes initialize() and fold() as described below. Chai, Boltz,
and OpenFold3 currently use their native prediction APIs; they need adapters
before they can be passed to code expecting this protocol.

This module declares that contract so new backends have something to implement
against, and `conformance()` can check an existing one without running it.

A Protocol is structural and requires no inheritance. This is a specification and a test target,
not a base class to inherit.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

try:                                    # 3.8+ in some envs, 3.9 is the repo default
    from typing import Protocol, runtime_checkable
except ImportError:                     # pragma: no cover
    from typing_extensions import Protocol, runtime_checkable  # type: ignore


# [sequence, chain_id, entity_type, opts] -- as the pipelines build it.
# entity_type is one of "protein" | "dna" | "rna" | "ligand".
ChainSpec = Sequence[Any]


@dataclass
class FoldResult:
    """Normalised view of one fold.

    Backends return their own native objects (ESMFold2 hands back a model result
    with `.plddt`/`.ptm`/`.iptm`).
    An adapter converts to this so downstream code stops special-casing.

    `ok=False` means the prediction failed and every metric is meaningless --
    callers must check it rather than reading a zeroed score as a real one, which
    is how a failed fold turns into a design silently ranked at the bottom.
    """

    ok: bool
    cif_path: Optional[str] = None
    cif_text: Optional[str] = None
    plddt: Optional[float] = None
    ptm: Optional[float] = None
    iptm: Optional[float] = None
    ipsae: Optional[float] = None
    # Anything backend-specific: PAE matrices, per-residue arrays, raw confidence.
    extra: Dict[str, Any] = field(default_factory=dict)
    native: Any = None                  # the untouched backend object, if needed


@runtime_checkable
class Folder(Protocol):
    """What a folding backend must provide.

    Weights load in `initialize()`, never in `fold()` -- every in-process backend
    here keeps one model for the whole campaign, and reloading per fold costs
    substantial startup time per prediction.
    """

    def initialize(self) -> None:
        """Load weights. Idempotent: calling twice must not reload."""
        ...

    def fold(self, chains: List[ChainSpec], seed: Optional[int] = None, **kwargs: Any) -> Any:
        """Fold the chains. Chain A is the binder by convention.

        Should not raise on a failed prediction -- return a result whose `ok` is
        False so one bad design cannot kill a campaign mid-run.
        """
        ...


REQUIRED = ("initialize", "fold")


def conformance(obj: Any) -> List[str]:
    """Return the reasons `obj` fails the Folder contract; empty list means it passes.

    Checks shape, not behaviour -- it cannot tell whether `initialize()` is really
    idempotent or whether `fold()` swallows its errors.
    """
    import inspect

    problems = []
    for name in REQUIRED:
        attr = getattr(obj, name, None)
        if attr is None:
            problems.append(f"missing {name}()")
        elif not callable(attr):
            problems.append(f"{name} is not callable")

    fold = getattr(obj, "fold", None)
    if callable(fold):
        params = inspect.signature(fold).parameters
        if "chains" not in params:
            problems.append("fold() takes no 'chains' argument")
        # seed may arrive via **kwargs; only flag when neither is possible
        if "seed" not in params and not any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            problems.append("fold() accepts neither 'seed' nor **kwargs")
    return problems
