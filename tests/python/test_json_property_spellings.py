"""Regression coverage for decoded JSON property identity (#1074)."""

import itertools
import json

import pytest

import xgrammar as xgr
from xgrammar.structural_tag import JSONSchemaFormat, StructuralTag
from xgrammar.testing import _is_grammar_accept_string


def grammar_for(schema, excludes=(), **options):
    return xgr.Grammar.from_structural_tag(
        StructuralTag(
            format=JSONSchemaFormat(json_schema=schema, excludes=list(excludes), **options)
        )
    )


@pytest.mark.parametrize("excludes", [[], ["forbidden"]])
@pytest.mark.parametrize("keyword", ["additionalProperties", "unevaluatedProperties"])
def test_property_spelling_partition(keyword, excludes):
    names = ["", "a", "ab", "é", "😀", "\0", "a\0b", "\0a", "a\0", '"', "\\", "/", *"\b\f\n\r\t"]
    schema = {
        "type": "object",
        "properties": {k: {"type": "integer"} for k in names},
        keyword: {"type": "string"},
    }
    grammar = grammar_for(schema, excludes)
    for key in [
        *[json.dumps(k, ensure_ascii=False)[1:-1] for k in names],
        r"\u0061",
        r"\u0061b",
        r"a\u0062",
        r"\u0061\u0062",
        r"\u00E9",
        r"\uD83d\udE00",
        r"\u0022",
        r"\u005c",
        r"\/",
        r"\u002F",
        r"\u0008",
        r"\u000c",
        r"\u000a",
        r"\u000d",
        r"\u0009",
        r"\\u0061",
        r"\u0062",
        r"\ud83d\ude01",
        r"\ud83d",
        r"\ude00",
        r"e\u0301",
        "abc",
    ]:
        declared = json.loads('"' + key + '"') in names
        for value, expected in [("1", declared), ('"s"', not declared)]:
            assert _is_grammar_accept_string(grammar, '{"' + key + '":' + value + "}") == expected
    for bad in [r"\u01G0", r"\uD83D\uDE0X", r"\U0061", r"\v"]:
        assert not _is_grammar_accept_string(grammar, '{"' + bad + '":"s"}')


def test_spelling_excludes_cross_character_boundaries():
    schema = {
        "type": "object",
        "properties": {"abc": {"type": "integer"}},
        "additionalProperties": True,
    }
    grammar = grammar_for(schema, ["61b", "abc"])
    for parts in itertools.product(("a", r"\u0061"), ("b", r"\u0062"), ("c", r"\u0063")):
        body = "".join(parts)
        assert _is_grammar_accept_string(grammar, '{"' + body + '":1}') == (
            "61b" not in body and "abc" not in body
        )
        assert not _is_grammar_accept_string(grammar, '{"' + body + '":"s"}')
    assert not _is_grammar_accept_string(grammar, r'{"\u0061bx":"s"}')


def test_split_and_crossing_tokens():
    schema = {
        "type": "object",
        "properties": {"😀": {"type": "integer"}},
        "required": ["😀"],
        "additionalProperties": False,
    }
    grammar = xgr.Grammar.from_json_schema(json.dumps(schema))
    vocab = [r'{"\uD83D', r'\uDE00":1}', r'\uDE00":"s"}', "[EOS]"]
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, stop_token_ids=[3]))
    for candidate in [grammar, xgr.Grammar.from_ebnf(str(grammar))]:
        compiled = compiler.compile_grammar(candidate)
        text = "".join(vocab[:2])
        for cut in range(1, len(text)):
            matcher = xgr.GrammarMatcher(compiled)
            assert matcher.accept_string(text[:cut]) and matcher.accept_string(text[cut:])
            assert matcher.is_completed()
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_token(0)
        mask = xgr.allocate_token_bitmask(1, len(vocab))
        matcher.fill_next_token_bitmask(mask)
        assert int(mask[0, 0]) & 2 and not int(mask[0, 0]) & 4
        assert matcher.accept_token(1) and matcher.is_completed()


@pytest.mark.parametrize("any_order", [False, True])
@pytest.mark.parametrize("excludes", [[], ["unused"]])
def test_optional_open_object(any_order, excludes):
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "additionalProperties": True,
    }
    grammar = grammar_for(schema, excludes, any_order=any_order)
    for key in ["a", r"\u0061"]:
        assert _is_grammar_accept_string(grammar, '{"' + key + '":1}')
        assert not _is_grammar_accept_string(grammar, '{"' + key + '":"wrong"}')
    for key in [r"\u0062", r"\\u0061"]:
        assert _is_grammar_accept_string(grammar, '{"' + key + '":"additional"}')


def test_nested_json_key_in_xml():
    child = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "additionalProperties": True,
    }
    grammar = grammar_for(
        {"type": "object", "properties": {"value": child}, "required": ["value"]},
        ["unused"],
        style="kimi_k3_xml",
    )
    prefix = '<|open|>argument key="value" type="object"<|sep|>'
    suffix = "<|close|>argument<|sep|>"
    assert _is_grammar_accept_string(grammar, prefix + r'{"\u0061":1}' + suffix)
    assert not _is_grammar_accept_string(grammar, prefix + r'{"\u0061":"s"}' + suffix)
    assert not _is_grammar_accept_string(
        grammar, prefix.replace("value", r"\u0076alue") + "{}" + suffix
    )


@pytest.mark.xfail(
    strict=True, reason="Pattern and propertyNames overrides skip named-key exclusion"
)
@pytest.mark.parametrize(
    "override", [{"patternProperties": {"^z$": {}}}, {"propertyNames": {"type": "string"}}]
)
def test_named_key_with_override(override):
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "additionalProperties": True,
        **override,
    }
    assert not _is_grammar_accept_string(grammar_for(schema), '{"a":"s"}')


@pytest.mark.parametrize("key", [r"\ud800", r"\udfff"])
def test_unpaired_surrogate_in_schema_name(key):
    with pytest.raises(RuntimeError, match="Failed to parse JSON"):
        xgr.Grammar.from_json_schema('{"type":"object","properties":{"' + key + '":{}}}')


@pytest.mark.parametrize("excludes", [[], ["forbidden"]])
def test_shared_suffix_preserves_property_types_and_terminal_nodes(excludes):
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "a_id": {"type": "integer"},
            "b_id": {"type": "string"},
        },
        "additionalProperties": {"type": "boolean"},
    }
    grammar = grammar_for(schema, excludes)
    # Both prefixes have the same outgoing suffix; only "a" is itself declared.
    for key, accepted_value in [
        (r"\u0061", "1"),
        (r"\u0062", "true"),
        (r"a_\u0069d", "1"),
        (r"b_\u0069d", '"s"'),
    ]:
        for value in ["1", '"s"', "true"]:
            assert _is_grammar_accept_string(grammar, f'{{"{key}":{value}}}') == (
                value == accepted_value
            )


def test_unicode_siblings_with_shared_suffix_and_distinct_values():
    names = ["a_tail", "b_tail", "é_tail", "ê_tail", "😀_tail", "😁_tail"]
    schema = {
        "type": "object",
        "properties": {name: {"const": i} for i, name in enumerate(names)},
        "additionalProperties": {"type": "string"},
    }
    grammar = grammar_for(schema)
    for i, name in enumerate(names):
        escaped = json.dumps(name, ensure_ascii=True).replace("_", r"\u005F")
        prefix = "{" + escaped + ":"
        assert _is_grammar_accept_string(grammar, prefix + str(i) + "}")
        assert not _is_grammar_accept_string(grammar, prefix + str(i + 1) + "}")
        assert not _is_grammar_accept_string(grammar, prefix + '"other"}')
    assert _is_grammar_accept_string(grammar, r'{"\ud83d\ude02_tail":"other"}')


@pytest.mark.parametrize("dynamic", [False, True])
def test_additional_key_escape_prefix_masks(dynamic):
    names = ["a", "aé", "a😀", "a😁", "a\n", "a/"]
    schema = {
        "type": "object",
        "properties": {name: {"type": "integer"} for name in names},
        "additionalProperties": {"type": "string"},
    }
    # Tokens end the key and cross into a value whose type distinguishes the two paths.
    cases = [
        (r'{"\u0061\u', ["00e9", "000a", "002F", "0062", "0123", "1234", "00eX", "12G4"]),
        (r'{"a\uD83D', [r"\uDE00", r"\ude01", r"\uDe02", "x", "", r"\uDEx0"]),
        ('{"a' + "\\", ["n", "/", "t", "v", "u0062", "u0Z11"]),
    ]
    for prefix, endings in cases:
        vocab = [end + '":' + value + "}" for end in endings for value in ["1", '"s"']]
        info = xgr.TokenizerInfo(vocab + ["[EOS]"], stop_token_ids=[len(vocab)])
        compiler = xgr.GrammarCompiler(info, enable_dynamic_compilation=dynamic)
        grammar = grammar_for(schema)
        for candidate in [grammar, xgr.Grammar.from_ebnf(str(grammar))]:
            matcher = xgr.GrammarMatcher(compiler.compile_grammar(candidate))
            assert matcher.accept_string(prefix)
            mask = xgr.allocate_token_bitmask(1, len(vocab) + 1)
            matcher.fill_next_token_bitmask(mask)
            for i, token in enumerate(vocab):
                try:
                    key, value = next(iter(json.loads(prefix + token).items()))
                    expected = (key in names) == isinstance(value, int)
                except json.JSONDecodeError:
                    expected = False
                assert bool(int(mask[0, 0]) & (1 << i)) == expected, (prefix, token)
                assert matcher.accept_token(i) == expected, (prefix, token)
                if expected:
                    assert matcher.is_completed()
                    matcher.rollback(1)
