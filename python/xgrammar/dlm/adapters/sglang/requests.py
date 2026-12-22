"""Build request-local sampling parameters for SGLang /generate."""

import json


def build_sampling_params(
    schema,
    *,
    output_format=None,
    enable_thinking=None,
    max_thinking_tokens=None,
    max_any_order_fields=None,
):
    """Fields to merge into /generate sampling_params for an opt-in DLM backend."""
    if isinstance(schema, str):
        schema = json.loads(schema)
    if not isinstance(schema, (dict, bool)):
        raise TypeError("schema must be a JSON Schema object or boolean")
    if max_any_order_fields is not None:
        from ...limits import check_any_order_fields

        check_any_order_fields(schema, max_any_order_fields)
    options = {
        "x-xgrammar-dlm-format": output_format,
        "x-xgrammar-dlm-thinking": enable_thinking,
        "x-xgrammar-dlm-max-thinking-tokens": max_thinking_tokens,
    }
    options = {key: value for key, value in options.items() if value is not None}
    if options:
        body = dict(schema) if isinstance(schema, dict) else {"allOf": [schema]}
        if options.keys() & body.keys():
            raise ValueError("conflicting DLM request options in the schema")
        schema = {**body, **options}
    return {
        "json_schema": json.dumps(schema, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    }


def open_decoder(job, stats, thinking_limit=None, prompt=()):
    """Resolve at the first generation window, before publishing any token."""
    try:
        grammar = job.result()
        stats.is_cache_hit = job.cache_hit
        stats.compilation_time = 0.0 if job.cache_hit else job.compile_seconds
        return grammar.new_decoder(
            prompt_token_ids=prompt, max_thinking_tokens=thinking_limit, stop_at_eos=True
        )
    except (KeyError, TypeError, RuntimeError, OverflowError) as exc:
        # Both host APIs handle invalid client grammars as a per-row ValueError.
        raise ValueError(str(exc)) from exc
