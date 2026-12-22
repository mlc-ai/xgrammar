"""Borrowed model output and owned denoising-step results."""

from __future__ import annotations

from dataclasses import dataclass

import torch


class NoAcceptingPathError(ValueError):
    """The current window has no legal completion with finite model score."""


def check_tape(scores, tokens, mask):
    if (
        tokens is None
        or mask is None
        or tokens.shape != scores.shape[:-1]
        or mask.shape != tokens.shape
    ):
        raise ValueError("tokens and mask must match the score horizon")
    if tokens.device != scores.device or mask.device != scores.device:
        raise ValueError("tokens, mask and scores must share a device")
    if tokens.layout != torch.strided or mask.layout != torch.strided:
        raise ValueError("tokens and mask must be dense tensors")
    if tokens.dtype != torch.long or mask.dtype != torch.bool:
        raise TypeError("tokens must be int64 and the mask must be bool")


@dataclass(frozen=True)
class ModelOutput:
    log_scores: torch.Tensor
    proposed_tokens: torch.Tensor | None = None
    candidate_mask: torch.Tensor | None = None
    confidence: torch.Tensor | None = None
    temperature_applied: bool = False
    # Opaque sampler-owned context. Row views share the same object.
    prepared_scores: object | None = None

    def check_tapes(self, canvas, frozen_mask):
        check_tape(self.log_scores, canvas, frozen_mask)
        check_tape(self.log_scores, self.proposed_tokens, self.candidate_mask)

    def row(self, index):
        return ModelOutput(
            self.log_scores[index],
            None if self.proposed_tokens is None else self.proposed_tokens[index],
            None if self.candidate_mask is None else self.candidate_mask[index],
            None if self.confidence is None else self.confidence[index],
            self.temperature_applied,
            self.prepared_scores,
        )


@dataclass(frozen=True)
class _StepTokens:
    tokens: torch.Tensor
    accepted_mask: torch.Tensor

    def apply_to(self, fallback):
        """Write accepted IDs. A host supplies the previous canvas or newly sampled noise."""
        return torch.where(self.accepted_mask, self.tokens, fallback)

    @property
    def accepted_count(self):
        return int(self.accepted_mask.sum().item())


@dataclass(frozen=True)
class NativeStepResult(_StepTokens):
    """Write only accepted_mask positions to the model canvas.

    With FastMap, a certified proposal has no witness or confidences. A miss returns its MAP
    completion and two vectors of token marginals on that same conditioned graph,
    one for the MAP tape and one for the input canvas. All tensors are owned.
    """

    witness: torch.Tensor | None = None
    selected_confidence: torch.Tensor | None = None
    current_confidence: torch.Tensor | None = None
    selected_delete: bool = False


@dataclass(frozen=True)
class BatchStepResult(_StepTokens):
    witnesses: tuple[torch.Tensor | None, ...]
    rows: tuple[NativeStepResult, ...]
