"""vLLM integration for windowed diffusion decoding."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .requests import adapt_json_sampling_params, build_extra_args
    from .worker import DiffusionGemmaMaxLegalCommitWorker, DiffusionGemmaWorker

_EXPORTS = {
    "adapt_json_sampling_params": ".requests",
    "build_extra_args": ".requests",
    "DiffusionGemmaMaxLegalCommitWorker": ".worker",
    "DiffusionGemmaWorker": ".worker",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
