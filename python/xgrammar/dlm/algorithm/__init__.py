"""The stack's native policy and the public, caller-owned sampler protocol."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Protocol

import torch

from ..contracts import ModelOutput, NativeStepResult, check_tape

if TYPE_CHECKING:
    from ..decoder import BlockDecoder


@dataclass(frozen=True)
class AlgorithmInfo:
    name: str
    stochastic: bool
    devices: tuple[str, ...]
    requires_proposals: bool = False


class ConfidenceSource(Enum):
    MODEL_LOGIT = "model_logit"
    MODEL_PROBABILITY = "model_probability"
    SEMANTIC_CONDITIONAL = "semantic_conditional"
    SEMANTIC_MARGINAL = "semantic_marginal"


@dataclass(frozen=True)
class ConfidenceValues:
    source: ConfidenceSource
    values: object


@dataclass(frozen=True)
class SamplerSelection:
    tokens: object
    confidence: ConfidenceValues | None = None


class Sampler(Protocol):
    """Select a grammar witness, optionally providing select for confidence-ranked commits."""

    info: AlgorithmInfo

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ): ...


class PendingStep(Protocol):
    receipt: torch.Tensor

    def finish(self, receipt: list[int]) -> NativeStepResult: ...


class StepSampler(Protocol):
    """Optional strategy that owns the entire proposal decision for a denoising step."""

    def submit_step(
        self,
        decoder: "BlockDecoder",
        output: ModelOutput,
        canvas: torch.Tensor,
        frozen: torch.Tensor,
        reserved: tuple[int, ...],
        generator: torch.Generator | None,
    ) -> NativeStepResult | PendingStep: ...


@dataclass(frozen=True)
class FastMapSampler:
    """Certify proposals in a native step. Direct solve/select return a complete MAP tape."""

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("fast_map", False, ("cpu", "cuda"), True)
    confidence: str = "posterior"

    def __post_init__(self):
        if self.confidence != "posterior":
            raise ValueError("the stack fast_map policy uses posterior confidence")

    @staticmethod
    def _validate_direct(log_scores, proposed_tokens, candidate_mask, generator):
        if proposed_tokens is not None or candidate_mask is not None:
            check_tape(log_scores, proposed_tokens, candidate_mask)
            if ((proposed_tokens < 0) | (proposed_tokens >= log_scores.shape[-1])).any():
                raise ValueError("native proposal contains an out-of-vocabulary token")
        if generator is not None:
            if not isinstance(generator, torch.Generator):
                raise TypeError("generator must be a torch.Generator")
            if generator.device != log_scores.device:
                raise ValueError("generator and log_scores must share a device")

    def select(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        self._validate_direct(log_scores, proposed_tokens, candidate_mask, generator)
        tokens, values = decoder.maximize_with_posterior(
            log_scores, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask
        )
        return SamplerSelection(
            tokens, ConfidenceValues(ConfidenceSource.SEMANTIC_MARGINAL, values)
        )

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        self._validate_direct(log_scores, proposed_tokens, candidate_mask, generator)
        return decoder.maximize(
            log_scores, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask
        )


_DEFAULT = FastMapSampler()


def get_sampler(name):
    if name == _DEFAULT.info.name:
        return _DEFAULT
    raise ValueError(f"unknown built-in sampler {name!r}")


def resolve_sampler(specification):
    return get_sampler(specification) if isinstance(specification, str) else specification


def select_tokens(sampler, decoder, scores, reserved, **kwargs):
    select = getattr(sampler, "select", None)
    if select is not None:
        return select(decoder, scores, reserved, **kwargs)
    return SamplerSelection(sampler.solve(decoder, scores, reserved, **kwargs))


def confidence_mask(values, frozen, candidates):
    """Keep the host's quota and break confidence ties in physical position order."""
    order = values.argsort(descending=True, stable=True)
    eligible = ~frozen[order]
    accepted = torch.empty_like(frozen)
    accepted[order] = eligible & (eligible.cumsum(0) <= candidates.sum())
    return accepted


def _selection_step(sampler, decoder, output, canvas, frozen, reserved, generator):
    scores = output.log_scores
    decoder._check_scores(scores)
    candidates = output.candidate_mask & ~frozen
    base = torch.where(frozen, canvas, output.proposed_tokens)
    if not candidates.any():
        return NativeStepResult(base, candidates)
    kwargs = {"fixed_tokens": canvas, "fixed_mask": frozen, "generator": generator}
    if sampler.info.requires_proposals:
        kwargs.update(proposed_tokens=output.proposed_tokens, candidate_mask=candidates)
    selection = select_tokens(sampler, decoder, scores, reserved, **kwargs)
    if selection.confidence is not None:
        candidates = confidence_mask(selection.confidence.values, frozen, candidates)
    return NativeStepResult(
        torch.where(candidates, selection.tokens, base), candidates, selection.tokens
    )


def _fast_map_step(decoder, output, canvas, frozen, reserved, generator):
    scores = output.log_scores
    backend = decoder._backend(scores, reserved)
    return backend.submit(scores, canvas, frozen, output.proposed_tokens, output.candidate_mask)


def bind_step(algorithm):
    """Bind once per forward. A solve/select override on a FastMapSampler subclass stays effective."""
    sampler = resolve_sampler(algorithm)
    if type(sampler) is FastMapSampler:
        return _fast_map_step
    submit = getattr(sampler, "submit_step", None)
    return submit if submit is not None else partial(_selection_step, sampler)


def algorithm_catalog(device=None):
    return (
        (_DEFAULT.info,)
        if device is None or str(device).split(":")[0] in _DEFAULT.info.devices
        else ()
    )


def sampling_algorithms(device="cpu"):
    return tuple(info.name for info in algorithm_catalog(device))
