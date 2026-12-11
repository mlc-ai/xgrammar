"""Resolve an optional diffusion-window adapter without initializing a grammar runtime."""

from importlib import import_module

__all__ = ["resolve"]

_WINDOW_BACKENDS = {
    ("sglang", "llada2_moe"): "xgrammar.dlm.adapters.sglang.window",
    ("vllm", "diffusion_gemma"): "xgrammar.dlm.adapters.vllm.window",
}


def resolve(engine, model_type):
    """Return the DLM adapter for this execution path, or None if unsupported."""
    name = _WINDOW_BACKENDS.get((engine, model_type))
    if name is None:
        return None
    from ._native_library import has_native_extensions

    if not has_native_extensions():
        return None
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name and (name + ".").startswith(exc.name + "."):
            return None
        raise
