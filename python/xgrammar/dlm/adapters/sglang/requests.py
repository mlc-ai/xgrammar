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
