"""Lazy soft-import bridge for optional ``ariax-formers`` acceleration."""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
from typing import Any, Callable, Iterator

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})
_VALID_BACKENDS = frozenset({"auto", "cuda", "mps", "tpu", "cpu"})
_WARNED: set[str] = set()
_TARGET_PACKAGES: dict[str, tuple[str, ...]] = {
    "boltz2": ("boltz",),
    "mpnn": ("LigandMPNN", "protein_mpnn_utils"),
    "chai1_eager": ("chai_lab",),
}
_DEFAULT_EXPLICIT_TARGETS: tuple[str, ...] = ("boltz", "LigandMPNN", "protein_mpnn_utils", "chai_lab")
# Yield `ariax-formers activate` (.pth autoloader) until Protein-Hunter enters its
# scoped context, preventing import-time double-patching and honoring --no_ariax_formers.
__ariax_formers_explicit_api_targets__: tuple[str, ...] = _DEFAULT_EXPLICIT_TARGETS


def _warn_once(key: str, msg: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        print(msg)


def _set_scoped_env(updates: dict[str, str]) -> Callable[[], None]:
    if not updates:
        return lambda: None
    prev = {k: os.environ.get(k) for k in updates}
    os.environ.update(updates)

    def _restore() -> None:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    return _restore


def _scope_explicit_api_targets(allow_targets: tuple[str, ...]) -> Callable[[], None]:
    global __ariax_formers_explicit_api_targets__
    prev = __ariax_formers_explicit_api_targets__
    unblock = {pkg for t in allow_targets for pkg in _TARGET_PACKAGES.get(t, ())}
    __ariax_formers_explicit_api_targets__ = tuple(p for p in prev if p not in unblock)

    def _restore() -> None:
        global __ariax_formers_explicit_api_targets__
        __ariax_formers_explicit_api_targets__ = prev

    return _restore


def _unpatch_active_plugins(targets: tuple[str, ...]) -> Callable[[], None]:
    """Temporarily unpatch pre-active plugins (e.g. from .pth activate) without eager imports."""
    plugins = sys.modules.get("ariax_formers.plugins")
    if plugins is None or not targets:
        return lambda: None
    unpatched: list[str] = []
    try:
        report = plugins.status_report()
        for name in targets:
            if report.get(name, {}).get("active"):
                plugins.unpatch_target(name)
                unpatched.append(name)
    except Exception:
        pass

    def _restore() -> None:
        for name in reversed(unpatched):
            try:
                plugins.patch_target(name, strict=False)
            except Exception:
                pass

    return _restore


def is_afm_disabled() -> bool:
    return os.environ.get("AFM_DISABLE", "").strip().lower() in _TRUTHY


def is_afm_available() -> bool:
    if "ariax_formers" in sys.modules:
        return sys.modules["ariax_formers"] is not None
    try:
        return importlib.util.find_spec("ariax_formers") is not None
    except (ImportError, ValueError):
        return False


def resolve_device(
    backend: str = "auto",
    gpu_id: int = 0,
    *,
    use_ariax_formers: bool = True,
) -> tuple[Any, str]:
    """Resolve ``(device, normalized_backend)`` without eager top-level imports."""
    norm = (backend or "auto").strip().lower()
    if norm not in _VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}.")
    if norm == "cpu":
        return "cpu", "cpu"
    if norm == "tpu":
        try:
            import torch_xla
            if hasattr(torch_xla, "device"):
                return torch_xla.device(), "tpu"
            import torch_xla.core.xla_model as xm
            return xm.xla_device(), "tpu"
        except Exception as exc:
            _warn_once("tpu_unavail", f"WARNING: TPU/torch_xla unavailable ({type(exc).__name__}); falling back to CPU.")
            return "cpu", "cpu"

    import torch
    cuda_ok = torch.cuda.is_available()
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if norm == "cuda":
        if cuda_ok:
            return f"cuda:{int(gpu_id)}", "cuda"
        _warn_once("cuda_unavail", "WARNING: CUDA unavailable; falling back to CPU.")
        return "cpu", "cpu"
    if norm == "mps":
        if mps_ok:
            return "mps", "metal"
        _warn_once("mps_unavail", "WARNING: MPS unavailable; falling back to CPU.")
        return "cpu", "cpu"
    if cuda_ok:
        return f"cuda:{int(gpu_id)}", "cuda"
    mps_env_ok = os.environ.get("AFM_MPS", "").strip().lower() not in _FALSY
    if use_ariax_formers and mps_ok and mps_env_ok and not is_afm_disabled() and is_afm_available():
        return "mps", "metal"
    return "cpu", "cpu"


def format_dispatch_summary(model: Any = None) -> str | None:
    if is_afm_disabled() or "ariax_formers" not in sys.modules:
        return None
    parts: list[str] = []
    try:
        from ariax_formers.core.contract import get_dispatch_stats
        ds = get_dispatch_stats()
        parts.append(f"dispatches={ds.get('total_dispatches', 0)} declines={ds.get('total_declines', 0)}")
    except Exception:
        pass
    if model is not None and "ariax_formers.torch" in sys.modules:
        try:
            from ariax_formers import torch as afm_torch
            cs = afm_torch.conversion_stats(model)
            if cs.get("modules") or cs.get("native_hits"):
                parts.append(f"convert_hits={cs.get('native_hits', 0)} convert_fallbacks={cs.get('fallback_hits', 0)}")
        except Exception:
            pass
    if "ariax_formers.plugins.boltz2" in sys.modules:
        try:
            from ariax_formers.plugins.boltz2 import get_diff_graph_stats
            dg = get_diff_graph_stats()
            if dg:
                caps = sum(int(v.get("captures", 0)) for v in dg.values())
                reps = sum(int(v.get("replays", 0)) for v in dg.values())
                parts.append(f"diff_graphs=captures:{caps},replays:{reps}")
        except Exception:
            pass
    return f"[ariax-formers] {' | '.join(parts)}" if parts else None


@contextlib.contextmanager
def ariax_acceleration_context(
    enabled: bool,
    resolved_backend: str,
    *,
    targets: tuple[str, ...] = ("boltz2", "mpnn"),
    model: Any = None,
    model_version: str = "boltz2",
    grad_enabled: bool = False,
    print_summary: bool = True,
) -> Iterator[dict[str, Any]]:
    """Scoped, double-patch-safe activation context for ``ariax-formers``."""
    status: dict[str, Any] = {"active": False, "backend": resolved_backend, "mode": "stock", "reason": "", "results": {}}
    if not enabled or is_afm_disabled():
        status["reason"] = "disabled_by_flag" if not enabled else "disabled_by_env"
        restore_env = _set_scoped_env({"AFM_DISABLE": "1"}) if not is_afm_disabled() else (lambda: None)
        restore_plugins = _unpatch_active_plugins(targets)
        try:
            yield status
        finally:
            restore_env()
            restore_plugins()
        return

    eff_targets = tuple(
        t for t in targets
        if not (t == "boltz2" and (model_version != "boltz2" or (resolved_backend == "metal" and grad_enabled)))
    )
    if not eff_targets or resolved_backend == "cpu":
        status["reason"] = "empty_targets" if not eff_targets else "cpu_backend"
        yield status
        return
    try:
        import ariax_formers as afm
    except ImportError:
        status["reason"] = "not_installed"
        yield status
        return

    use_plugin_accel = resolved_backend == "cuda"
    if resolved_backend == "metal":
        try:
            from ariax_formers.core import backends as _afm_backends
            mps_plugins = getattr(_afm_backends, "MPS_CAPABLE_PLUGINS", frozenset())
            use_plugin_accel = all(t in mps_plugins for t in eff_targets)
        except Exception:
            use_plugin_accel = False

    if use_plugin_accel:
        stack = contextlib.ExitStack()
        stack.callback(_scope_explicit_api_targets(eff_targets))
        try:
            res = stack.enter_context(
                afm.accelerated(backend=resolved_backend, precision="exact", targets=set(eff_targets), strict=False)
            )
        except Exception as exc:
            stack.close()
            _warn_once(f"act_{type(exc).__name__}", f"WARNING: ariax-formers activation failed ({type(exc).__name__}: {exc}); continuing with stock PyTorch path.")
            status["reason"] = f"activation_error:{type(exc).__name__}"
            yield status
            return
        status.update(active=True, mode="accelerated", reason="ok", results=dict(res or {}))
        try:
            yield status
        finally:
            if print_summary:
                summary = format_dispatch_summary(model)
                if summary:
                    print(summary)
            stack.close()
        return

    if resolved_backend in ("metal", "tpu"):
        if "boltz2" not in eff_targets or (model is not None and (model_version != "boltz2" or grad_enabled)):
            status["reason"] = "no_native_target_for_backend"
            yield status
            return
        env_upd: dict[str, str] = {}
        if os.environ.get("AFM_BACKEND", "").strip().lower() != resolved_backend:
            env_upd["AFM_BACKEND"] = resolved_backend
        if resolved_backend == "metal" and "AFM_MPS_EXPERIMENTAL" not in os.environ:
            env_upd["AFM_MPS_EXPERIMENTAL"] = "1"
        restore_env = _set_scoped_env(env_upd)
        # Ensure Boltz2Plugin (e.g. from pre-existing .pth activate) is unpatched before convert().
        restore_plugins = _unpatch_active_plugins(("boltz2",))
        converted, afm_torch = False, None
        if model is not None:
            try:
                from ariax_formers import torch as afm_torch
                verify = os.environ.get("AFM_VERIFY", "1").strip().lower() not in _FALSY
                rep = afm_torch.convert(model, mode="exact", verify=verify)
                converted = bool(getattr(rep, "converted", ()))
            except Exception as exc:
                restore_env()
                restore_plugins()
                _warn_once(f"conv_{type(exc).__name__}", f"WARNING: ariax-formers convert() failed ({type(exc).__name__}: {exc}); continuing with stock PyTorch path.")
                status["reason"] = f"convert_error:{type(exc).__name__}"
                yield status
                return
        status.update(active=True, mode="tier1_convert", reason="ok")
        try:
            yield status
        finally:
            if print_summary:
                summary = format_dispatch_summary(model)
                if summary:
                    print(summary)
            if converted and afm_torch is not None:
                try:
                    afm_torch.unconvert(model)
                except Exception:
                    pass
            restore_env()
            restore_plugins()
        return

    status["reason"] = "unsupported_backend"
    yield status
