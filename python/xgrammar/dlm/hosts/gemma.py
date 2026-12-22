"""Compatibility imports for xgrammar.dlm.adapters.vllm.diffusion_gemma."""

from ..adapters.vllm.diffusion_gemma import DiffusionGemmaHost as GemmaHost
from ..adapters.vllm.diffusion_gemma import DiffusionGemmaWindow as _Window
from ..adapters.vllm.diffusion_gemma import DiffusionGemmaWindowPolicy as GemmaWindowPolicy
from ..adapters.vllm.diffusion_gemma import _copy_draft, _GemmaTile, _Request, _Sampler
from .requests import REQUEST_KEY, WORKER_CLS
from .requests import vllm_extra_args as request_args

__all__ = [
    "GemmaHost",
    "GemmaWindowPolicy",
    "REQUEST_KEY",
    "WORKER_CLS",
    "_GemmaTile",
    "_Request",
    "_Sampler",
    "_Window",
    "_copy_draft",
    "request_args",
]
