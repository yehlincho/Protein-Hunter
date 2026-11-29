"""
ESMFold2 folding wrapper for ProteinHunter.

`ESMFold2Folder` gives ESMFold2 the same clean, chain-list interface used by
`chai_ph.predict.ChaiFolder`, so the validation layer can drive all backends the
same way:

    folder = ESMFold2Folder(device="cuda:0")
    result = folder.fold([
        ["MEEIK...", "A", "protein", {}],          # binder
        ["MSHHW...", "B", "protein", {}],          # target
        ["SAH",      "L", "ligand",  {}],          # ligand by CCD code
    ])
    folder.save(result, "complex.cif")
    print(result.plddt.mean(), result.ptm, result.iptm)

A chain is a 4-tuple ``[sequence, chain_id, entity_type, opts]`` where
``entity_type`` is one of ``protein | dna | rna | ligand``. For a ligand the
"sequence" field carries the CCD code(s) (comma-separated); pass a SMILES
string instead via ``opts={"smiles": "..."}``.

Because ESMFold2 is a single-shot predictor (no separate embed/trunk/diffuse
phases exposed), this wrapper is much thinner than ChaiFolder — the heavy model
is loaded once and reused across `fold()` calls.
"""

import gc
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# The env's numpy (rebuilt when cuequivariance landed) needs GLIBCXX_3.4.29,
# which this host's /lib/x86_64-linux-gnu/libstdc++.so.6 does not provide; the
# conda env ships a newer one. glibc reads LD_LIBRARY_PATH once at process
# start, so setting os.environ here would be too late for the import below --
# re-exec instead. Export PH_NO_LD_REEXEC=1 to opt out.
# ---------------------------------------------------------------------------
_env_lib = Path(sys.prefix) / "lib"
if (
    (_env_lib / "libstdc++.so.6").exists()
    and str(_env_lib) not in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    and os.environ.get("PH_NO_LD_REEXEC") != "1"
    and sys.argv[0] not in ("", "-")
):
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(_env_lib)] + [p for p in [os.environ.get("LD_LIBRARY_PATH", "")] if p]
    )
    # During package import for ``python -m``, sys.argv starts with "-m"
    # and no longer contains the module name. orig_argv preserves it, along
    # with interpreter flags and the source passed to ``python -c``.
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])

# ---------------------------------------------------------------------------
# Persist model weights OUTSIDE ~/.cache so routine cache cleanups don't wipe
# the 24 GB ESMC-6B and force an ~8-minute re-download every run. Point HF_HOME
# at a stable dir (overridable by exporting HF_HOME yourself). MUST be set
# before huggingface_hub / transformers / esm are imported below.
# ---------------------------------------------------------------------------
os.environ.setdefault("HF_HOME", os.path.expanduser("~/esmfold2_weights"))

# ---------------------------------------------------------------------------
# Optional imports — ESMFold2 ships in the (not-yet-on-PyPI) `esm` package.
# Guard so importing this module never hard-fails when ESMFold2 is absent;
# `initialize()` raises a clear error instead.
# ---------------------------------------------------------------------------
ESMFOLD2_AVAILABLE = False
ESMFOLD2_IMPORT_ERROR = None
try:
    from esm.models.esmfold2 import (  # type: ignore
        ESMFold2InputBuilder,
        LigandInput,
        ProteinInput,
        StructurePredictionInput,
    )

    # These are optional across releases — import defensively.
    try:
        from esm.models.esmfold2 import DNAInput  # type: ignore
    except Exception:  # pragma: no cover
        DNAInput = None
    try:
        from esm.models.esmfold2 import RNAInput  # type: ignore
    except Exception:  # pragma: no cover
        RNAInput = None
    try:
        from esm.models.esmfold2 import Modification  # type: ignore
    except Exception:  # pragma: no cover
        Modification = None

    ESMFOLD2_AVAILABLE = True
except Exception as _e:  # pragma: no cover - depends on environment
    ESMFOLD2_IMPORT_ERROR = str(_e)
    ProteinInput = DNAInput = RNAInput = LigandInput = None
    Modification = StructurePredictionInput = ESMFold2InputBuilder = None


ChainSpec = Sequence[Any]  # [sequence, chain_id, entity_type, opts]


# Last biohub/ESMFold2 revision exported by transformers 4.57.6; HEAD requires a 5.x
# fork that is not installable (github.com/Biohub/transformers 404s).
_ESMFOLD2_PINNED_REVISION = "8fc3ff471022fdce52c77030685eb775de0c00a3"

# biohub/ESMC-6B HEAD was re-exported with renamed submodules (embed_tokens/layers);
# transformers 4.57.6's ESMCModel still expects embed/transformer.blocks, so HEAD
# matches zero keys and from_pretrained silently hands back a RANDOM 6B trunk --
# whose garbage embeddings NaN the diffusion coords and kill the Kabsch SVD.
# This is the last revision whose keys match the installed module layout.
_ESMC_PINNED_REVISION = "45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a"


def _pinned_esmc_path(esmc_id: str) -> Optional[str]:
    """Resolve the pinned ESMC-6B snapshot dir, or None to fall back to HEAD."""
    rev = os.environ.get("PH_ESMC_REVISION", _ESMC_PINNED_REVISION)
    if not rev:
        return None
    from huggingface_hub import snapshot_download  # type: ignore

    path = None
    for offline in (False, True):
        try:
            path = snapshot_download(esmc_id, revision=rev, local_files_only=offline)
            break
        except Exception as e:
            err = e
    if path is None:
        print(f"  ⚠️  Could not resolve ESMC revision {rev[:8]} ({err}); using {esmc_id}@HEAD")
        return None

    # A layout mismatch here loads nothing and leaves a random 6B trunk behind with
    # only a warning, so fail loudly instead.
    index = Path(path) / "model.safetensors.index.json"
    if index.exists():
        import json

        keys = json.loads(index.read_text()).get("weight_map", {})
        if not any(k.startswith("esmc.transformer.blocks.") for k in keys):
            raise RuntimeError(
                f"ESMC checkpoint {esmc_id}@{rev[:8]} uses a module layout this "
                f"transformers build cannot load (expected esmc.transformer.blocks.*, "
                f"got e.g. {next(iter(keys), '?')}). Set PH_ESMC_REVISION to a "
                f"compatible revision."
            )
    return path


class ESMFold2Folder:
    """Thin, reusable wrapper around the ESMFold2 model (or hosted fast API)."""

    def __init__(
        self,
        device: str = "cuda:0",
        model_id: str = "biohub/ESMFold2",
        num_loops: int = 20,
        num_sampling_steps: int = 100,
        num_diffusion_samples: int = 1,
        seed: int = 0,
        use_fast_api: bool = False,
        api_url: str = "https://biohub.ai",
        api_token: Optional[str] = None,
        fast_model: str = "esmfold2-fast-2026-05",
    ):
        self.device = device
        self.model_id = model_id
        self.num_loops = num_loops
        self.num_sampling_steps = num_sampling_steps
        self.num_diffusion_samples = num_diffusion_samples
        self.seed = seed

        # Hosted "fast" inference path
        self.use_fast_api = use_fast_api
        self.api_url = api_url
        self.api_token = api_token
        self.fast_model = fast_model

        self._model = None
        self._builder = None
        self._client = None
        self._initialized = False

    # ------------------------------------------------------------------
    # Model / client lifecycle
    # ------------------------------------------------------------------
    def initialize(self) -> None:
        """Load the ESMFold2 model (local) or connect the fast API client."""
        if self._initialized:
            return

        if not ESMFOLD2_AVAILABLE:
            raise ImportError(
                "ESMFold2 is not installed. Install with:\n"
                "    pip install esm@git+https://github.com/Biohub/esm.git@main\n"
                f"Original import error: {ESMFOLD2_IMPORT_ERROR}"
            )

        if self.use_fast_api:
            # Hosted fast inference — no local weights required.
            from esm.sdk import SequenceStructureForgeInferenceClient  # type: ignore

            self._client = SequenceStructureForgeInferenceClient(
                model=self.fast_model,
                url=self.api_url,
                token=self.api_token,
            )
            print(f"✓ ESMFold2 fast API client connected ({self.fast_model} @ {self.api_url})")
        else:
            from transformers.models.esmfold2.modeling_esmfold2 import (  # type: ignore
                ESMFold2Model,
            )

            # Pin the revision: biohub/ESMFold2 HEAD was re-exported by a transformers
            # 5.16.0.dev0 fork whose config nests fields (inference_sigma_*,
            # num_diffusion_samples, ...) that PyPI transformers 4.57.6 -- the version
            # esm 3.4.1 pins (<5.0.0) -- does not accept, so loading HEAD dies with
            #   TypeError: DiffusionStructureHeadConfig.__init__() got an unexpected
            #   keyword argument 'architectures'
            # This revision is the last one exported by 4.57.6 itself. Override with
            # PH_ESMFOLD2_REVISION once upstream and the pinned transformers agree.
            _rev = os.environ.get("PH_ESMFOLD2_REVISION", _ESMFOLD2_PINNED_REVISION)
            # Defer the ESMC trunk so it can be pinned too (see _ESMC_PINNED_REVISION)
            # and so it lands straight on the target device.
            model = ESMFold2Model.from_pretrained(
                self.model_id, revision=_rev, load_esmc=False
            ).eval()
            # `.cuda()` / `.to(device)` — honour an explicit cuda:N selection.
            try:
                model = model.to(self.device)
            except Exception:
                if "cuda" in str(self.device):
                    model = model.cuda()
            model.load_esmc(
                _pinned_esmc_path(model.config.esmc_id) or model.config.esmc_id
            )
            self._model = model
            self._builder = ESMFold2InputBuilder()
            print(f"✓ ESMFold2 model '{self.model_id}' loaded on {self.device}")

        self._initialized = True

    # ------------------------------------------------------------------
    # Input construction
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_opts(opts: Any) -> Dict[str, Any]:
        return dict(opts) if isinstance(opts, dict) else {}

    def _build_modifications(self, opts: Dict[str, Any]):
        """Translate opts['modifications'] -> [Modification(position, ccd), ...]."""
        mods = opts.get("modifications")
        if not mods or Modification is None:
            return None
        out = []
        for m in mods:
            if isinstance(m, Modification):
                out.append(m)
            elif isinstance(m, dict):
                out.append(Modification(position=m["position"], ccd=m["ccd"]))
            elif isinstance(m, (tuple, list)) and len(m) == 2:
                out.append(Modification(position=m[0], ccd=m[1]))
        return out or None

    def _make_entity(self, sequence: str, chain_id: str, entity_type: str, opts: Dict[str, Any]):
        etype = (entity_type or "protein").lower()

        if etype == "protein":
            kwargs: Dict[str, Any] = {}
            # Optional MSA: accept an a3m path (built into an ESMFold2 MSA object),
            # a pre-built MSA object, or None (single-sequence).
            msa = opts.get("msa") or opts.get("msa_a3m_path")
            if msa is not None:
                if isinstance(msa, str) and os.path.exists(msa):
                    try:
                        from esm.models.esmfold2 import MSA as _MSA  # type: ignore
                        msa = _MSA.from_a3m(msa, remove_insertions=True)
                    except Exception as _e:
                        print(f"  ⚠️  Could not load MSA {msa} ({_e}); folding single-seq")
                        msa = None
                if msa is not None:
                    kwargs["msa"] = msa
            try:
                return ProteinInput(id=chain_id, sequence=sequence, **kwargs)
            except TypeError:
                # MSA kwarg not supported by this ESMFold2 build — fall back.
                return ProteinInput(id=chain_id, sequence=sequence)

        if etype == "dna":
            if DNAInput is None:
                raise ValueError("This ESMFold2 build does not expose DNAInput")
            mods = self._build_modifications(opts)
            return (
                DNAInput(id=chain_id, sequence=sequence, modifications=mods)
                if mods
                else DNAInput(id=chain_id, sequence=sequence)
            )

        if etype == "rna":
            if RNAInput is None:
                raise ValueError("This ESMFold2 build does not expose RNAInput")
            return RNAInput(id=chain_id, sequence=sequence)

        if etype == "ligand":
            # SMILES takes precedence when supplied via opts; otherwise treat the
            # "sequence" field as comma-separated CCD code(s).
            smiles = opts.get("smiles")
            if smiles:
                return LigandInput(id=chain_id, smiles=smiles)
            ccd_codes = [c.strip() for c in str(sequence).split(",") if c.strip()]
            return LigandInput(id=chain_id, ccd=ccd_codes)

        raise ValueError(f"Unknown entity_type '{entity_type}' for chain {chain_id}")

    def _make_spi(self, chains: List[ChainSpec],
                  distogram_conditioning: "Optional[Dict[str, Any]]" = None) -> "StructurePredictionInput":
        sequences = []
        for chain in chains:
            seq, chain_id, entity_type = chain[0], chain[1], chain[2]
            opts = self._parse_opts(chain[3]) if len(chain) > 3 else {}
            sequences.append(self._make_entity(seq, chain_id, entity_type, opts))
        kwargs: Dict[str, Any] = {}
        if distogram_conditioning:
            # {chain_id: [L,L] ndarray of raw CA-CA distances (Å)} -> DistogramConditioning list.
            # ESMFold2 bins internally (2–22 Å, 64 bins); we pass raw distances.
            from esm.models.esmfold2 import DistogramConditioning  # type: ignore
            kwargs["distogram_conditioning"] = [
                DistogramConditioning(chain_id=cid, distogram=dg)
                for cid, dg in distogram_conditioning.items() if dg is not None
            ]
        return StructurePredictionInput(sequences=sequences, **kwargs)

    # ------------------------------------------------------------------
    # Folding
    # ------------------------------------------------------------------
    def fold(self, chains: List[ChainSpec], seed: Optional[int] = None,
             distogram_conditioning: "Optional[Dict[str, Any]]" = None) -> Any:
        """Fold a set of chains and return the native ESMFold2 result object.

        The result exposes ``.plddt`` (tensor), ``.ptm``, ``.iptm`` and
        ``.complex.to_mmcif()``; ``.pae`` may also be present depending on the
        build.

        ``distogram_conditioning``: optional {chain_id: [L,L] ndarray of raw CA-CA
        distances (Å)} that constrains those chains to a target fold (e.g. keep a
        binder's apo fold constant across different complexes). Ignored on fast API.
        """
        if not self._initialized:
            self.initialize()

        spi = self._make_spi(chains, distogram_conditioning=distogram_conditioning)
        seed = self.seed if seed is None else seed

        if self.use_fast_api:
            from esm.models.esmfold2 import FoldingConfig  # type: ignore

            config = FoldingConfig(
                num_loops=self.num_loops,
                num_sampling_steps=self.num_sampling_steps,
            )
            return self._client.fold_all_atom(spi, config=config)

        return self._builder.fold(
            self._model,
            spi,
            num_loops=self.num_loops,
            num_sampling_steps=self.num_sampling_steps,
            num_diffusion_samples=self.num_diffusion_samples,
            seed=seed,
        )

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    @staticmethod
    def save(result: Any, filename: Union[str, Path]) -> Path:
        """Write the predicted complex to an mmCIF file."""
        filename = Path(filename).with_suffix(".cif")
        filename.parent.mkdir(parents=True, exist_ok=True)
        with open(filename, "w") as f:
            f.write(result.complex.to_mmcif())
        return filename

    @staticmethod
    def _to_float(x: Any) -> Optional[float]:
        if x is None:
            return None
        try:
            # torch scalar / tensor
            return float(x.item()) if hasattr(x, "item") else float(x)
        except Exception:
            try:
                return float(x)
            except Exception:
                return None

    def extract_metrics(self, result: Any) -> Dict[str, Optional[float]]:
        """Pull global confidence metrics out of a result into plain floats."""
        plddt = getattr(result, "plddt", None)
        plddt_mean = None
        if plddt is not None:
            try:
                plddt_mean = float(plddt.mean().item()) if hasattr(plddt, "mean") else float(plddt)
            except Exception:
                plddt_mean = self._to_float(plddt)
        return {
            "plddt": plddt_mean,
            "ptm": self._to_float(getattr(result, "ptm", None)),
            "iptm": self._to_float(getattr(result, "iptm", None)),
        }

    # ------------------------------------------------------------------
    def cleanup(self) -> None:
        """Free the loaded model / client and clear GPU memory."""
        self._model = None
        self._builder = None
        self._client = None
        self._initialized = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
