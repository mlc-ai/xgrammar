"""Compatibility imports for xgrammar.dlm.adapters.vllm.native_sampling."""

from ..adapters.vllm.native_sampling import (
    DISPATCH_SHA256,
    SAMPLER_SHA256,
    observed_step,
    sampler_call,
)

__all__ = ["DISPATCH_SHA256", "SAMPLER_SHA256", "observed_step", "sampler_call"]
