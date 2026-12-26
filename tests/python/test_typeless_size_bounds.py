import json

import pytest

import xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string


@pytest.mark.parametrize("strict_mode", [True, False])
@pytest.mark.parametrize(
    "schema,allowed,rejected",
    [
        ({"minLength": 2}, ["ab", "abc", 1, [], {}], ["", "a"]),
        ({"maxLength": 1}, ["", "a", 1, [1], {"a": 1}], ["ab"]),
        ({"minItems": 1}, [[1], ["x", {}], "x", 1, {}], [[]]),
        ({"maxItems": 1}, [[], [1], "x", 1, {"a": 1}], [[1, 2]]),
        ({"minProperties": 1}, [{"a": 1}, {"a": [], "b": {}}, "x", 1, []], [{}]),
        ({"maxProperties": 1}, [{}, {"a": 1}, "x", 1, [1, 2]], [{"a": 1, "b": 2}]),
        (
            {"minLength": 2, "maxItems": 1, "minProperties": 1, "minimum": 2},
            ["ab", [], [1], {"a": 1}, 2, 3],
            ["a", [1, 2], {}, 1],
        ),
        ({"minLength": 3, "maxLength": 1}, [1, [], {}], ["", "ab", "abc"]),
        ({"minItems": 2, "maxItems": 1}, [1, "x", {}], [[], [1], [1, 2]]),
        ({"minProperties": 2, "maxProperties": 1}, [1, "x", []], [{}, {"a": 1}, {"a": 1, "b": 2}]),
    ],
)
def test_typeless_size_bounds(strict_mode, schema, allowed, rejected):
    grammar = xgr.Grammar.from_json_schema(schema, strict_mode=strict_mode)
    for value in allowed + [True, False, None]:
        assert _is_grammar_accept_string(grammar, json.dumps(value)), (schema, value)
    for value in rejected:
        assert not _is_grammar_accept_string(grammar, json.dumps(value)), (schema, value)


@pytest.mark.parametrize("strict_mode", [True, False])
def test_typeless_size_bounds_nested(strict_mode):
    schema = {
        "type": "object",
        "properties": {"value": {"minItems": 1, "maxLength": 2}},
        "required": ["value"],
    }
    grammar = xgr.Grammar.from_json_schema(schema, strict_mode=strict_mode)
    for value in [[1], "ab", 1, {"a": 1}]:
        assert _is_grammar_accept_string(grammar, json.dumps({"value": value})), value
    for value in [[], "abc"]:
        assert not _is_grammar_accept_string(grammar, json.dumps({"value": value})), value


@pytest.mark.parametrize(
    "keyword", ["minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"]
)
def test_typeless_size_bounds_invalid(keyword):
    with pytest.raises(RuntimeError, match=keyword):
        xgr.Grammar.from_json_schema({keyword: "bad"})


def test_typeless_size_bounds_token_matcher():
    eos = 256
    tokenizer = xgr.TokenizerInfo(
        [bytes([i]) for i in range(eos)] + [b"<eos>"], stop_token_ids=[eos]
    )
    compiler = xgr.GrammarCompiler(tokenizer, max_threads=1, cache_enabled=True)
    cases = [
        ({"minLength": 2}, '"a"', False),
        ({"minLength": 2}, '"ab"', True),
        ({"minItems": 1}, "[]", False),
        ({"minItems": 1}, "[1]", True),
        ({"minProperties": 1}, "{}", False),
        ({"minProperties": 1}, '{"a":1}', True),
        ({"minLength": 4}, '"ab"', False),
        ({"minLength": 2}, '"ab"', True),
        ({"minLength": 2}, "123", True),
    ]
    for schema, text, expected in cases:
        grammar = compiler.compile_json_schema(json.dumps(schema), strict_mode=True)
        matcher = xgr.GrammarMatcher(grammar)
        accepted = all(matcher.accept_token(b) for b in text.encode()) and matcher.accept_token(eos)
        assert accepted == expected, (schema, text)
