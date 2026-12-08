"""Compatibility imports for xgrammar.dlm.adapters.vllm.worker."""

from ..adapters.vllm.worker import DiffusionGemmaMaxLegalCommitWorker as GemmaMaxLegalCommitWorker
from ..adapters.vllm.worker import DiffusionGemmaWorker as GemmaWorker

__all__ = ["GemmaMaxLegalCommitWorker", "GemmaWorker"]
