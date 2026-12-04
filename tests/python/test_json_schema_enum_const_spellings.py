"""JSON Schema enum and const strings accept all equivalent JSON spellings."""

import pytest

import xgrammar as xgr
from xgrammar.structural_tag import JSONSchemaFormat, StructuralTag
from xgrammar.testing import _is_grammar_accept_string, _json_schema_to_ebnf, bitmask_to_bool_mask


def _literal_schema(keyword, value, typed=False):
    schema = {keyword: [value] if keyword == "enum" else value}
    if typed:
        schema["type"] = "string"
    return schema


def _instance(raw_value, location):
    if location == "root":
        return raw_value
    return '{"s":' + raw_value + "}"


def _assert_literal_accepts(keyword, value, raw_value, typed=False, location="root"):
    schema = _literal_schema(keyword, value, typed)
    if location == "object":
        schema = {
            "type": "object",
            "properties": {"s": schema},
            "required": ["s"],
            "additionalProperties": False,
        }
    grammar = xgr.Grammar.from_json_schema(schema)
    assert _is_grammar_accept_string(grammar, _instance(raw_value, location)), (
        keyword,
        value,
        raw_value,
        typed,
        location,
    )


ISSUE_CASES = [
    pytest.param("a/b", '"a/b"', id="slash-raw"),
    pytest.param("a/b", r'"a\/b"', id="slash-escaped"),
    pytest.param("A", r'"\u0041"', id="ascii-unicode-escape"),
    pytest.param("a\nb", r'"a\nb"', id="newline-short-escape"),
    pytest.param("a\nb", r'"a\u000ab"', id="newline-lowercase-unicode-escape"),
    pytest.param("a\nb", r'"a\u000Ab"', id="newline-uppercase-unicode-escape"),
    pytest.param("é", r'"\u00e9"', id="non-ascii-unicode-escape"),
    pytest.param("😀", r'"\ud83d\ude00"', id="surrogate-pair"),
]


@pytest.mark.parametrize("keyword", ["enum", "const"])
@pytest.mark.parametrize("typed", [False, True], ids=["no-type", "string-type"])
@pytest.mark.parametrize("location", ["root", "object"])
@pytest.mark.parametrize("value,raw_value", ISSUE_CASES)
def test_issue_spellings_match_decoded_string(keyword, typed, location, value, raw_value):
    _assert_literal_accepts(keyword, value, raw_value, typed=typed, location=location)


@pytest.mark.parametrize(
    "value,raw_value",
    [
        pytest.param("/", '"/"', id="slash-raw"),
        pytest.param("/", r'"\/"', id="slash-short-escape"),
        pytest.param("/", r'"\u002f"', id="slash-lowercase-unicode-escape"),
        pytest.param("/", r'"\u002F"', id="slash-uppercase-unicode-escape"),
        pytest.param('"', r'"\""', id="quote-short-escape"),
        pytest.param('"', r'"\u0022"', id="quote-unicode-escape"),
        pytest.param("\\", r'"\\"', id="backslash-short-escape"),
        pytest.param("\\", r'"\u005c"', id="backslash-lowercase-unicode-escape"),
        pytest.param("\\", r'"\u005C"', id="backslash-uppercase-unicode-escape"),
        pytest.param("\n", r'"\n"', id="newline-short-escape"),
        pytest.param("\n", r'"\u000a"', id="newline-lowercase-unicode-escape"),
        pytest.param("\n", r'"\u000A"', id="newline-uppercase-unicode-escape"),
        pytest.param("\b", r'"\b"', id="backspace-short-escape"),
        pytest.param("\b", r'"\u0008"', id="backspace-unicode-escape"),
        pytest.param("\f", r'"\f"', id="form-feed-short-escape"),
        pytest.param("\f", r'"\u000c"', id="form-feed-unicode-escape"),
        pytest.param("\r", r'"\r"', id="carriage-return-short-escape"),
        pytest.param("\r", r'"\u000d"', id="carriage-return-unicode-escape"),
        pytest.param("\t", r'"\t"', id="tab-short-escape"),
        pytest.param("\t", r'"\u0009"', id="tab-unicode-escape"),
        pytest.param("\x00", r'"\u0000"', id="nul-unicode-escape"),
        pytest.param("\x7f", '"\x7f"', id="del-raw"),
        pytest.param("\x7f", r'"\u007f"', id="del-unicode-escape"),
        pytest.param("é", '"é"', id="latin-1-raw"),
        pytest.param("é", r'"\u00e9"', id="latin-1-lowercase-escape"),
        pytest.param("é", r'"\u00E9"', id="latin-1-uppercase-escape"),
        pytest.param("中", '"中"', id="cjk-raw"),
        pytest.param("中", r'"\u4e2d"', id="cjk-lowercase-escape"),
        pytest.param("中", r'"\u4E2D"', id="cjk-uppercase-escape"),
        pytest.param("😀", '"😀"', id="emoji-raw"),
        pytest.param("😀", r'"\ud83d\ude00"', id="emoji-lowercase-surrogates"),
        pytest.param("😀", r'"\uD83D\uDE00"', id="emoji-uppercase-surrogates"),
        pytest.param("😀", r'"\uD83d\udE00"', id="emoji-mixed-case-surrogates"),
        pytest.param("", '""', id="empty-string"),
        pytest.param("a/b", r'"a\/b"', id="mixed-raw-and-escaped"),
    ],
)
def test_spelling_matrix(value, raw_value):
    for keyword in ("enum", "const"):
        for typed in (False, True):
            for location in ("root", "object"):
                _assert_literal_accepts(keyword, value, raw_value, typed=typed, location=location)


@pytest.mark.parametrize(
    "keyword,expected,raw_value",
    [
        ("enum", "a/b", r'"a\/c"'),
        ("enum", "A", r'"\u0042"'),
        ("enum", "A", r'"\u0061"'),
        ("enum", "A", r'"\u004"'),
        ("enum", "A", r'"\U0041"'),
        ("enum", "A", r'"\x41"'),
        ("const", "😀", r'"\ud83d"'),
        ("const", "😀", r'"\ude00\ud83d"'),
        ("enum", "a\nb", '"a\nb"'),
    ],
)
def test_rejects_different_values_and_invalid_spellings(keyword, expected, raw_value):
    for location in ("root", "object"):
        schema = _literal_schema(keyword, expected)
        if location == "object":
            schema = {
                "type": "object",
                "properties": {"s": schema},
                "required": ["s"],
                "additionalProperties": False,
            }
        assert not _is_grammar_accept_string(
            xgr.Grammar.from_json_schema(schema), _instance(raw_value, location)
        )


@pytest.mark.parametrize(
    "keyword,expected,raw_value",
    [
        pytest.param("enum", '"', '"a"b"', id="raw-quote"),
        pytest.param("enum", "\\", '"a\\z"', id="raw-backslash-invalid-escape"),
    ],
)
def test_rejects_raw_quote_and_backslash(keyword, expected, raw_value):
    for location in ("root", "object"):
        _assert_literal_rejects(keyword, expected, raw_value, location)


@pytest.mark.parametrize("control", [chr(codepoint) for codepoint in range(0x20)])
def test_rejects_raw_control_characters(control):
    value = f"a{control}b"
    raw_value = f'"a{control}b"'
    for location in ("root", "object"):
        _assert_literal_rejects("enum", value, raw_value, location)


def _assert_literal_rejects(keyword, value, raw_value, location):
    schema = _literal_schema(keyword, value)
    if location == "object":
        schema = {
            "type": "object",
            "properties": {"s": schema},
            "required": ["s"],
            "additionalProperties": False,
        }
    assert not _is_grammar_accept_string(
        xgr.Grammar.from_json_schema(schema), _instance(raw_value, location)
    )


@pytest.mark.parametrize(
    "raw_value",
    ['"A"', r'"\u0041B"', r'"\u0041\u0042"', r'"\u0042"'],
    ids=["A", "escaped-A-plus-B", "escaped-AB", "B"],
)
def test_enum_with_several_members_accepts_any_member_spelling(raw_value):
    for location in ("root", "object"):
        schema = {"enum": ["A", "AB", "B"]}
        if location == "object":
            schema = {
                "type": "object",
                "properties": {"s": schema},
                "required": ["s"],
                "additionalProperties": False,
            }
        assert _is_grammar_accept_string(
            xgr.Grammar.from_json_schema(schema), _instance(raw_value, location)
        )


@pytest.mark.parametrize("raw_value", ['"AC"', '"BA"'], ids=["AC", "BA"])
def test_enum_with_several_members_rejects_other_values(raw_value):
    schema = {"enum": ["A", "AB", "B"]}
    assert not _is_grammar_accept_string(xgr.Grammar.from_json_schema(schema), raw_value)


@pytest.mark.parametrize("raw_value", ["1", "true", "null", '"a"'])
def test_non_string_enum_members_keep_their_literal_behavior(raw_value):
    grammar = xgr.Grammar.from_json_schema({"enum": [1, "a", True, None]})
    assert _is_grammar_accept_string(grammar, raw_value)


def test_many_enum_strings_share_per_codepoint_rules():
    single = xgr.Grammar.from_json_schema({"enum": ["abcdefghij"]})
    translation = str.maketrans("0123456789", "abcdefghij")
    many_values = [f"{index:04d}".translate(translation) for index in range(300)]
    many = xgr.Grammar.from_json_schema({"enum": many_values})
    distinct_codepoints = len(set("".join(many_values)))
    assert str(many).count("::=") <= str(single).count("::=") + distinct_codepoints + 3


@pytest.mark.parametrize("enable_dynamic_compilation", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_mask_and_accept_token_agree(enable_dynamic_compilation, cache_enabled):
    vocabulary = [
        '"',
        "a",
        "/",
        "b",
        "\\",
        "\\/",
        "u",
        "0",
        "2",
        "f",
        "F",
        "\\u002f",
        '"a',
        'b"',
        "é",
        "A",
        "\\u00e9",
        "\\u00E9",
        "\\u0041",
        "</s>",
    ]
    info = xgr.TokenizerInfo(vocabulary, stop_token_ids=[len(vocabulary) - 1])
    cases = [
        (
            {"const": "a/b"},
            [['"', "a", "/", 'b"'], ['"', "a", "\\/", 'b"'], ['"', "a", "\\u002f", 'b"']],
        ),
        (
            {"enum": ["é", "A"]},
            [
                ['"', "é", '"'],
                ['"', "\\u00e9", '"'],
                ['"', "\\u00E9", '"'],
                ['"', "A", '"'],
                ['"', "\\u0041", '"'],
            ],
        ),
    ]
    compiler = xgr.GrammarCompiler(
        info, cache_enabled=cache_enabled, enable_dynamic_compilation=enable_dynamic_compilation
    )
    stop_id = len(vocabulary) - 1
    for schema, paths in cases:
        compiled = compiler.compile_json_schema(schema)
        bitmask = xgr.allocate_token_bitmask(1, len(vocabulary))
        for path in paths:
            matcher = xgr.GrammarMatcher(compiled)
            for token in path:
                assert matcher.fill_next_token_bitmask(bitmask)
                allowed = bitmask_to_bool_mask(bitmask, len(vocabulary))[0]
                for token_id in range(len(vocabulary)):
                    assert bool(allowed[token_id]) == matcher.fork().accept_token(token_id), (
                        schema,
                        path,
                        token,
                        vocabulary[token_id],
                    )
                assert matcher.accept_token(vocabulary.index(token))
            assert matcher.fill_next_token_bitmask(bitmask)
            allowed = bitmask_to_bool_mask(bitmask, len(vocabulary))[0]
            for token_id in range(len(vocabulary)):
                assert bool(allowed[token_id]) == matcher.fork().accept_token(token_id)
            assert bool(allowed[stop_id])
            assert matcher.accept_token(stop_id)


def test_ebnf_roundtrip_preserves_escaped_string_literals():
    schema = {"enum": ["é", "中", "😀", '"', "\\"]}
    direct = xgr.Grammar.from_json_schema(schema)
    restored = xgr.Grammar.from_ebnf(_json_schema_to_ebnf(schema))
    spellings = [r'"\u00e9"', r'"\u4e2d"', r'"\ud83d\ude00"', r'"\u0022"', r'"\u005c"']
    for raw_value in spellings:
        assert _is_grammar_accept_string(direct, raw_value)
        assert _is_grammar_accept_string(restored, raw_value)


def test_enum_with_excludes_keeps_canonical_spelling_only():
    tag = StructuralTag(format=JSONSchemaFormat(json_schema={"enum": ["a/b"]}, excludes=["<|x|>"]))
    grammar = xgr.Grammar.from_structural_tag(tag)
    assert _is_grammar_accept_string(grammar, '"a/b"')
    # Escape spellings are not accepted on this excludes path yet.
    assert not _is_grammar_accept_string(grammar, r'"a\/b"')


def test_free_string_still_accepts_escaped_json_spellings():
    schemas = [
        {"type": "string"},
        {
            "type": "object",
            "properties": {"s": {"type": "string"}},
            "required": ["s"],
            "additionalProperties": False,
        },
    ]
    for schema, location in zip(schemas, ("root", "object")):
        grammar = xgr.Grammar.from_json_schema(schema)
        assert _is_grammar_accept_string(grammar, _instance(r'"a\/b"', location))
