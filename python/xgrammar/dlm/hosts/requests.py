"""Compatibility request helpers for earlier host integrations."""

from ..adapters.sglang.requests import build_sampling_params as sglang_sampling_params
from ..adapters.vllm.requests import REQUEST_KEY
from ..adapters.vllm.requests import adapt_json_sampling_params as window_sampling_params
from ..adapters.vllm.requests import build_extra_args as vllm_extra_args

WORKER_CLS = "xgrammar.dlm.hosts.gemma_worker.GemmaWorker"

__all__ = [
    "REQUEST_KEY",
    "WORKER_CLS",
    "sglang_sampling_params",
    "vllm_extra_args",
    "window_sampling_params",
]
