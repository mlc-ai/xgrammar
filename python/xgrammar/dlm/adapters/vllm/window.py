"""vLLM window grammar provider for the standard DiffusionGemma sampler."""

import json
from functools import lru_cache, wraps

from .backend import DiffusionGemmaWindowBackend
from .requests import (
    REQUEST_KEY,
    adapt_json_sampling_params,
    require_retention_tool,
    thinking_enabled,
    thinking_header,
)

__all__ = ["adapt_json_sampling_params", "bind_request_processor", "create_window_backend"]


def create_window_backend(sampler, model_config):
    return DiffusionGemmaWindowBackend(sampler, model_config, "fast_map")


def bind_request_processor(processor):
    """Adapt standard JSON on the input processor paired with the selected worker."""
    from vllm.exceptions import VLLMValidationError
    from vllm.model_executor.model_loader.utils import get_model_architecture
    from vllm.model_executor.models.diffusion_gemma import (
        DiffusionGemmaForConditionalGeneration,
        DiffusionSampler,
    )
    from vllm.sampling_params import SamplingParams

    model_cls, _ = get_model_architecture(processor.model_config)
    if model_cls is not DiffusionGemmaForConditionalGeneration:
        raise ValueError(
            "The selected DiffusionGemmaWorker requires the registered DiffusionGemma model"
        )
    process = processor.process_inputs
    per_request_canvas = hasattr(DiffusionSampler, "discard_window_logprobs")
    worker = processor.vllm_config.parallel_config.worker_cls
    max_legal = worker.rsplit(".", 1)[-1] == "DiffusionGemmaMaxLegalCommitWorker"

    @lru_cache(maxsize=1)
    def header():
        return thinking_header(processor.get_tokenizer())

    @wraps(process)
    def process_json(request_id, prompt, params, *args, **kwargs):
        spec = params.structured_outputs if isinstance(params, SamplingParams) else None
        if spec is not None and spec.json is not None:
            try:
                params = adapt_json_sampling_params(params)
            except (TypeError, ValueError) as exc:
                raise VLLMValidationError(str(exc), parameter="structured_outputs") from exc
        extra = params.extra_args if isinstance(params, SamplingParams) else None
        if not per_request_canvas or not extra or REQUEST_KEY not in extra:
            return process(request_id, prompt, params, *args, **kwargs)
        unsupported = ("diffusion_read_only", "diffusion_pinned", "diffusion_constrained")
        if any(extra.get(key) for key in unsupported):
            raise VLLMValidationError(
                "A window grammar requires a generative canvas without pinned positions "
                "or a fixed token allowlist.",
                parameter="extra_args",
            )
        request = process(request_id, prompt, params, *args, **kwargs)
        if max_legal:
            try:
                options = extra[REQUEST_KEY]
                if isinstance(options, str):
                    options = json.loads(options)
                if not isinstance(options, dict):
                    raise ValueError("Expected an object for xgrammar_dlm options")
                tokenizer = processor.get_tokenizer()
                thinking = thinking_enabled(
                    request.prompt_token_ids or (),
                    options.get("enable_thinking"),
                    tokenizer.bos_token_id,
                    header(),
                )
                require_retention_tool(
                    options.get("protocol", "gemma"),
                    options.get("property_order", "schema"),
                    thinking,
                )
            except (TypeError, ValueError) as exc:
                raise VLLMValidationError(str(exc), parameter="extra_args") from exc
        return request

    processor.process_inputs = process_json
