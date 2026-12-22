"""Build and normalize request-local vLLM parameters for diffusion decoding."""

import json

REQUEST_KEY = "xgrammar_dlm"


def request_options(value):
    spec = json.loads(value) if isinstance(value, str) else value
    if not isinstance(spec, dict):
        raise ValueError("Expected an object for xgrammar_dlm options.")
    if "request_tag" in spec and not isinstance(spec["request_tag"], str):
        raise ValueError("xgrammar_dlm request_tag must be a string")
    return spec


def thinking_header(tokenizer):
    return tuple(tokenizer.encode("<|turn>system\n<|think|>", add_special_tokens=False))


def thinking_enabled(prompt, override, bos_token_id, header):
    if override is None:
        offset = int(bool(prompt) and prompt[0] == bos_token_id)
        return tuple(prompt[offset : offset + len(header)]) == header
    if type(override) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    return override


def require_retention_tool(protocol, order, thinking):
    if protocol != "gemma" or order != "schema" or thinking:
        raise ValueError(
            "DiffusionGemmaMaxLegalCommitWorker requires a non-thinking "
            "Gemma tool call with schema property order"
        )


def build_extra_args(
    schema,
    *,
    protocol="gemma",
    property_order="schema",
    allow_empty_thought_header=False,
    request_tag=None,
    enable_thinking=None,
    max_thinking_tokens=None,
):
    """Pass this mapping as SamplingParams.extra_args or /v1/completions vllm_xargs."""
    spec = {"schema": schema, "protocol": protocol, "property_order": property_order}
    if allow_empty_thought_header:
        spec["allow_empty_thought_header"] = True
    if max_thinking_tokens is not None:
        spec["max_thinking_tokens"] = max_thinking_tokens
    if enable_thinking is not None:
        spec["enable_thinking"] = enable_thinking
    if request_tag is not None:
        spec["request_tag"] = request_tag
    return {
        REQUEST_KEY: json.dumps(spec, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    }


def adapt_json_sampling_params(params, model_type="diffusion_gemma", model_runner_v2=True):
    """Route standard vLLM JSON to the opt-in window backend on a request-local copy."""
    if model_type != "diffusion_gemma" or not model_runner_v2:
        raise ValueError(
            "The diffusion window grammar requires DiffusionGemma with Model Runner V2."
        )
    structured = params.structured_outputs
    if (
        structured.json is None
        or structured.whitespace_pattern is not None
        or structured.disable_any_whitespace
        or structured.disable_additional_properties
    ):
        raise ValueError(
            "The diffusion window backend accepts JSON Schema without AR formatting options."
        )
    schema = structured.json
    if isinstance(schema, str):
        schema = json.loads(schema)
    if not isinstance(schema, (dict, bool)):
        raise ValueError("Expected a JSON schema object or boolean.")
    extra = dict(params.extra_args or {})
    options = dict(request_options(extra.get(REQUEST_KEY, {})))
    # In fixed order even the insertion order of properties is part of the language.
    if "schema" in options and json.dumps(options["schema"]) != json.dumps(schema):
        raise ValueError("Conflicting structured-output and diffusion schemas.")
    options.setdefault("protocol", "json")
    options["schema"] = schema
    extra[REQUEST_KEY] = json.dumps(options, separators=(",", ":"), allow_nan=False)
    request = params.clone()
    request.extra_args = extra
    request.structured_outputs = None
    return request
