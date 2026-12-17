# Regression coverage for length-bounded DeepSeek XML tool arguments.
import json

import pytest
import torch

import xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string, _json_schema_to_ebnf

DEEPSEEK_XML_STYLES = [
    ("deepseek_xml", "｜DSML｜parameter"),
    ("deepseek_v4_1_xml", "｜DSML｜ parameter"),
]


def _param_xml(param_tag: str, name: str, value: str, is_string: bool = True) -> str:
    flag = "true" if is_string else "false"
    return f'<{param_tag} name="{name}" string="{flag}">{value}</{param_tag}>'


@pytest.mark.parametrize("style,param_tag", DEEPSEEK_XML_STYLES)
def test_length_boundaries_and_unicode(style, param_tag):
    closing_tag = f"</{param_tag}>"
    partial_closing_tag = closing_tag[:-2]
    for lo, hi in [(0, 0), (0, 1), (1, 1), (1, 4), (2, 4), (1, 16), (0, 64), (3, -1)]:
        prop = {"type": "string", "minLength": lo}
        if hi >= 0:
            prop["maxLength"] = hi
        schema = {
            "type": "object",
            "properties": {"query": prop},
            "required": ["query"],
            "additionalProperties": False,
        }
        grammar = _json_schema_to_ebnf(schema, json_format=style)
        for value in [
            "",
            "a",
            "ab",
            "abcd",
            "abcde",
            " ",
            "  ",
            " a ",
            "\n",
            "é",
            "你",
            "😀",
            "a😀",
            "<",
            "a < b",
            "<div>",
            partial_closing_tag,
            closing_tag,
            f"a{closing_tag}b",
            "x" * 16,
            "x" * 17,
        ]:
            want = len(value) >= lo and (hi < 0 or len(value) <= hi) and closing_tag not in value
            xml = _param_xml(param_tag, "query", value, is_string=True)
            actual = _is_grammar_accept_string(grammar, xml)
            assert actual == want, (style, lo, hi, repr(value), want, actual)


@pytest.mark.parametrize("style,param_tag", DEEPSEEK_XML_STYLES)
def test_refs_and_composed_schemas(style, param_tag):
    base = {"type": "string", "minLength": 2, "maxLength": 4}
    variants = {
        "direct": base,
        "ref": {"$ref": "#/$defs/value"},
        "allOf": {"allOf": [base]},
        "anyOf": {"anyOf": [base, {"type": "integer"}]},
        "oneOf": {"oneOf": [base, {"type": "boolean"}]},
        "type_array": {"type": ["string", "null"], "minLength": 2, "maxLength": 4},
    }
    for name, prop in variants.items():
        schema = {
            "type": "object",
            "properties": {"query": prop},
            "required": ["query"],
            "additionalProperties": False,
            "$defs": {"value": base},
        }
        grammar = _json_schema_to_ebnf(schema, json_format=style)
        for value in ["a", "ab", "abcd", "abcde", " a ", "     ", "é😀", "a < b"]:
            want = 2 <= len(value) <= 4
            xml = _param_xml(param_tag, "query", value, is_string=True)
            actual = _is_grammar_accept_string(grammar, xml)
            assert actual == want, (style, name, "string=true", repr(value), want, actual)
            assert not _is_grammar_accept_string(
                grammar, _param_xml(param_tag, "query", f'"{value}"', is_string=False)
            )

        assert _is_grammar_accept_string(
            grammar, _param_xml(param_tag, "query", "  10 ", is_string=False)
        ) == (name == "anyOf")
        assert _is_grammar_accept_string(
            grammar, _param_xml(param_tag, "query", " true ", is_string=False)
        ) == (name == "oneOf")
        assert _is_grammar_accept_string(
            grammar, _param_xml(param_tag, "query", " null ", is_string=False)
        ) == (name == "type_array")


@pytest.mark.parametrize("style,param_tag", DEEPSEEK_XML_STYLES)
def test_masks_and_speculative_rollback(style, param_tag):
    closing_tag = f"</{param_tag}>"
    param_begin = f'<{param_tag} name="query" string="true">'
    invoke_begin = '<｜DSML｜invoke name="probe">'
    invoke_end = "</｜DSML｜invoke>"
    vocab = [
        "a",
        "b",
        "<",
        ">",
        closing_tag,
        param_begin,
        "é",
        "😀",
        " ",
        invoke_end,
        invoke_begin,
        "\n",
        f"ab{closing_tag}",
        f"{closing_tag}{invoke_end}",
        closing_tag[:-3],
        "<eos>",
    ]
    info = xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[len(vocab) - 1])
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    spec = {
        "type": "structural_tag",
        "format": {
            "type": "triggered_tags",
            "triggers": ["<｜DSML｜invoke"],
            "tags": [
                {
                    "begin": invoke_begin,
                    "content": {
                        "type": "json_schema",
                        "json_schema": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "minLength": 1, "maxLength": 4}
                            },
                            "required": ["query"],
                            "additionalProperties": False,
                        },
                        "style": style,
                    },
                    "end": invoke_end,
                }
            ],
            "at_least_one": False,
            "stop_after_first": False,
        },
    }
    ctx = compiler.compile_structural_tag(json.dumps(spec))
    mask = xgr.allocate_token_bitmask(1, len(vocab))
    history = []
    matcher = xgr.GrammarMatcher(ctx)
    call = [10, 5, 7, 0, 1, 13]
    for step, token in enumerate(call * 4):
        matcher.fill_next_token_bitmask(mask, 0)
        for candidate in range(len(vocab)):
            fresh = xgr.GrammarMatcher(ctx)
            for prev in history:
                assert fresh.accept_token(prev)
            want = fresh.accept_token(candidate)
            allowed = bool((int(mask[0, candidate // 32]) & 0xFFFFFFFF) & (1 << (candidate % 32)))
            assert allowed == want, (style, step, candidate, allowed, want)
        assert matcher.accept_token(token), (style, step, token)
        history.append(token)
        matcher.fill_next_token_bitmask(mask, 0)
        expected = mask.clone()
        n = min(5, len(history))
        matcher.rollback(n)
        for prev in history[-n:]:
            assert matcher.accept_token(prev)
        matcher.fill_next_token_bitmask(mask, 0)
        assert torch.equal(mask, expected), (style, "rollback", step)


@pytest.mark.parametrize("style,param_tag", DEEPSEEK_XML_STYLES)
def test_recursive_schema(style, param_tag):
    schema = {
        "type": "object",
        "properties": {"query": {"$ref": "#/$defs/value"}},
        "required": ["query"],
        "additionalProperties": False,
        "$defs": {
            "value": {
                "anyOf": [
                    {"type": "string", "minLength": 1, "maxLength": 4},
                    {"$ref": "#/$defs/value"},
                ]
            }
        },
    }
    grammar = _json_schema_to_ebnf(schema, json_format=style)
    for value, want in [("a", True), ("abcd", True), ("abcde", False), ("     ", False)]:
        actual = _is_grammar_accept_string(
            grammar, _param_xml(param_tag, "query", value, is_string=True)
        )
        assert actual == want, (style, repr(value), actual, want)


@pytest.mark.parametrize("style,param_tag", DEEPSEEK_XML_STYLES)
@pytest.mark.parametrize("min_length,max_length", [(0, 4000), (1, 4000), (0, 262144)])
def test_repeated_calls_do_not_accumulate_parser_states(style, param_tag, min_length, max_length):
    closing_tag = f"</{param_tag}>"
    param_a_begin = f'<{param_tag} name="a" string="true">'
    param_b_begin = f'<{param_tag} name="b" string="true">'
    invoke_begin = '<｜DSML｜invoke name="probe">'
    invoke_end = "</｜DSML｜invoke>"
    vocab = [chr(i) for i in range(32, 127)] + [
        "\n",
        "｜",
        invoke_begin,
        invoke_end,
        param_a_begin,
        param_b_begin,
        closing_tag,
        "<eos>",
    ]
    info = xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[len(vocab) - 1])
    prop = {"type": "string", "minLength": min_length, "maxLength": max_length}
    schema = {
        "type": "object",
        "properties": {"a": prop, "b": prop},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    tag = {
        "type": "structural_tag",
        "format": {
            "type": "triggered_tags",
            "triggers": ["<｜DSML｜invoke"],
            "tags": [
                {
                    "begin": invoke_begin,
                    "content": {"type": "json_schema", "json_schema": schema, "style": style},
                    "end": invoke_end,
                }
            ],
            "stop_after_first": False,
        },
    }
    ctx = xgr.GrammarCompiler(info, max_threads=1).compile_structural_tag(json.dumps(tag))
    matcher = xgr.GrammarMatcher(ctx)
    call = (
        invoke_begin
        + _param_xml(param_tag, "a", "hello")
        + _param_xml(param_tag, "b", "world")
        + invoke_end
    )
    for _ in range(100):
        assert matcher.accept_string(call)
    states = matcher._debug_print_internal_state().count("ParserState(")
    assert states < 64, (style, min_length, max_length, states)


@pytest.mark.parametrize("style,param_tag", DEEPSEEK_XML_STYLES)
def test_excludes_preserve_length_bounds(style, param_tag):
    closing_tag = f"</{param_tag}>"
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string", "minLength": 2, "maxLength": 5}},
        "required": ["query"],
        "additionalProperties": False,
    }
    for excludes in (["BAD"], ["BAD", closing_tag]):
        tag = {
            "type": "structural_tag",
            "format": {
                "type": "json_schema",
                "json_schema": schema,
                "style": style,
                "excludes": excludes,
            },
        }
        grammar = xgr.Grammar.from_structural_tag(json.dumps(tag))
        for value, want in [
            ("a", False),
            ("ab", True),
            ("abcde", True),
            ("abcdef", False),
            ("BAD", False),
            ("aBAD", False),
            ("aBAd", True),
        ]:
            actual = _is_grammar_accept_string(grammar, _param_xml(param_tag, "query", value))
            assert actual == want, (style, excludes, repr(value), actual, want)
