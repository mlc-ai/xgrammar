"""Length-bounded raw strings in the XML tool call formats."""

import json
import random
from typing import List, Optional

import pytest

import xgrammar as xgr
from xgrammar.testing import _get_masked_tokens_from_bitmask

DSML = "｜DSML｜"
# style -> (text before the value, closing tag)
STYLES = {
    "deepseek_xml": (f'<{DSML}parameter name="c" string="true">', f"</{DSML}parameter>"),
    "deepseek_v4_1_xml": (f'<{DSML} parameter name="c" string="true">', f"</{DSML} parameter>"),
    "glm_xml": ("<arg_key>c</arg_key><arg_value>", "</arg_value>"),
    "minimax_xml": ('<parameter name="c">', "</parameter>"),
}


def _structural_tag(style: str, value: dict, **schema) -> str:
    schema = {"type": "object", "properties": {"c": value}, "required": ["c"], **schema}
    schema.setdefault("additionalProperties", False)
    content = {"type": "json_schema", "json_schema": schema, "style": style}
    return json.dumps({"type": "structural_tag", "format": content})


def _vocab() -> List[bytes]:
    texts = [
        "a",
        "b ",
        "ab c",
        "\n",
        " \n ",
        "<",
        "</",
        "</a",
        "x<y",
        "先",
        "先a",
        "。\n",
        "😀",
        "😀ab",
        'ab"',
        '"]',
    ]
    tokens = {bytes([byte]) for byte in range(256)} | {text.encode() for text in texts}
    for _, close in STYLES.values():
        pieces = [close, close[:-1], close[1:], close[3:], close[:4], "a" + close, "先。" + close]
        tokens |= {piece.encode() for piece in pieces + [close + "\n", "abcdef" + close[:5]]}
    tokens |= {"先".encode()[:2], "先".encode()[1:], "😀".encode()[:3], "😀".encode()[3:] + b"b"}
    return sorted(tokens) + [b"</s>"]


VOCAB = _vocab()
TOKENIZER_INFO = xgr.TokenizerInfo(
    VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[len(VOCAB) - 1]
)


@pytest.fixture(
    scope="module",
    params=[{}, {"cache_enabled": False}, {"enable_dynamic_compilation": True}],
    ids=["cache", "no_cache", "dynamic"],
)
def compiler(request) -> xgr.GrammarCompiler:
    return xgr.GrammarCompiler(TOKENIZER_INFO, max_threads=1, **request.param)


def _accepts(compiled: xgr.CompiledGrammar, text: str) -> bool:
    matcher = xgr.GrammarMatcher(compiled)
    return matcher.accept_string(text) and matcher.is_completed()


def _allowed(matcher: xgr.GrammarMatcher) -> set:
    bitmask = xgr.allocate_token_bitmask(1, len(VOCAB))
    matcher.fill_next_token_bitmask(bitmask)
    return set(range(len(VOCAB))) - set(_get_masked_tokens_from_bitmask(bitmask, len(VOCAB)))


def _check_mask(matcher: xgr.GrammarMatcher) -> set:
    """The mask must allow exactly the tokens that the matcher accepts."""
    allowed = _allowed(matcher)
    accepted = {i for i in range(len(VOCAB)) if matcher.fork().accept_token(i)}
    assert {VOCAB[i] for i in allowed ^ accepted} == set()
    return allowed


BOUNDS = [(0, 0), (0, 1), (1, 1), (2, 5), (0, 12), (12, 12), (3, None), (100, 130), (0, 300)]


def _value(min_length: int, max_length: Optional[int]) -> dict:
    value = {"type": "string"}
    if min_length:
        value["minLength"] = min_length
    if max_length is not None:
        value["maxLength"] = max_length
    return value


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("min_length, max_length", BOUNDS)
def test_length_bounds_are_exact(compiler, style, min_length, max_length):
    compiled = compiler.compile_structural_tag(
        _structural_tag(style, _value(min_length, max_length))
    )
    start, close = STYLES[style]
    largest = min_length + 200 if max_length is None else max_length
    for char in ("a", "先", "😀", "<", "\n"):
        for length in {0, min_length - 1, min_length, largest - 1, largest, largest + 1}:
            if length < 0:
                continue
            expected = min_length <= length and (max_length is None or length <= max_length)
            assert _accepts(compiled, start + char * length + close) == expected, (char, length)
    # The closing tag ends the value, as for an unbounded string.
    assert not _accepts(compiled, start + "a" + close + "a" + close)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize(
    "min_length, max_length", [(0, 0), (0, 3), (4, 9), (3, 3), (0, 40), (5, None)]
)
def test_mask_matches_accept_token(compiler, style, min_length, max_length):
    compiled = compiler.compile_structural_tag(
        _structural_tag(style, _value(min_length, max_length))
    )
    rng = random.Random(min_length * 1000 + (max_length or 0))
    for _ in range(3):
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string(STYLES[style][0])
        for _ in range(12):
            allowed = _check_mask(matcher) - {len(VOCAB) - 1}
            if not allowed:
                break
            assert matcher.accept_token(rng.choice(sorted(allowed)))


@pytest.mark.parametrize("style", STYLES)
def test_different_bounds_in_a_union(compiler, style):
    # Both alternatives start at the same position. The end of one must not complete the other.
    value = {"anyOf": [_value(12, 12), _value(20, 100)]}
    compiled = compiler.compile_structural_tag(_structural_tag(style, value))
    start, close = STYLES[style]
    for length in (0, 11, 12, 13, 15, 19, 20, 100, 101):
        expected = length == 12 or 20 <= length <= 100
        assert _accepts(compiled, start + "a" * length + close) == expected, length


NULL_OPEN = {
    style: start.replace('string="true"', 'string="false"') for style, (start, _) in STYLES.items()
}


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize(
    "value, definitions",
    [
        ({"type": ["string", "null"], "minLength": 2, "maxLength": 4}, {}),
        ({"anyOf": [{"type": "null"}, {"anyOf": [_value(2, 4), {"type": "null"}]}]}, {}),
        ({"oneOf": [_value(2, 4), {"type": "null"}]}, {}),
        ({"allOf": [{"type": ["string", "null"], "minLength": 2, "maxLength": 4}]}, {}),
        ({"$ref": "#/$defs/T"}, {"T": {"anyOf": [_value(2, 4), {"type": "null"}]}}),
        (
            {"$ref": "#/$defs/T"},
            {"T": {"anyOf": [_value(2, 4), {"type": "null"}, {"$ref": "#/$defs/T"}]}},
        ),
    ],
    ids=["type_array", "nested_union", "one_of", "all_of", "ref", "recursive_ref"],
)
def test_bounds_inside_unions_and_references(compiler, style, value, definitions):
    compiled = compiler.compile_structural_tag(
        _structural_tag(style, value, **{"$defs": definitions})
    )
    start, close = STYLES[style]
    for text, expected in (("a", False), ("ab", True), ("ab先d", True), ("abcde", False)):
        assert _accepts(compiled, start + text + close) == expected, text
    assert _accepts(compiled, NULL_OPEN[style] + " null\n" + close)
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string(start)
    for token in (b"a", b"b ", b"<"):
        _check_mask(matcher)
        assert matcher.accept_token(VOCAB.index(token))
    _check_mask(matcher)


@pytest.mark.parametrize("style", STYLES)
def test_bounds_of_additional_properties(compiler, style):
    compiled = compiler.compile_structural_tag(
        _structural_tag(style, {"type": "string"}, additionalProperties=_value(2, 4))
    )
    start, close = STYLES[style]
    first = start + "any length at all" + close
    second = start.replace('"c"', '"extra"').replace(">c<", ">extra<")
    assert _accepts(compiled, first)
    for length in range(7):
        assert _accepts(compiled, first + second + "a" * length + close) == (2 <= length <= 4)


@pytest.mark.parametrize("style", STYLES)
def test_rollback_inside_a_character_at_the_bound(compiler, style):
    compiled = compiler.compile_structural_tag(_structural_tag(style, _value(0, 2)))
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string(STYLES[style][0] + "a")
    # The second and last character is split among tokens.
    assert matcher.accept_token(VOCAB.index("先".encode()[:1]))
    before = _check_mask(matcher)
    for token in (b"<", "先".encode()[1:]):
        assert VOCAB.index(token) in before
        assert matcher.accept_token(VOCAB.index(token))
        matcher.rollback(1)
        assert _check_mask(matcher) == before
    assert matcher.accept_token(VOCAB.index("先".encode()[1:]))
    allowed = {VOCAB[i] for i in _check_mask(matcher)}
    assert b"<" in allowed and b"a" not in allowed


def test_parser_states_do_not_grow_with_the_length():
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO, max_threads=1).compile_structural_tag(
        _structural_tag("deepseek_xml", _value(1, 1000))
    )
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string(STYLES["deepseek_xml"][0] + "ab")
    num_states = []
    for _ in range(3):
        # The debug output lists the states of the last step.
        num_states.append(matcher._debug_print_internal_state().count("ParserState("))
        assert matcher.accept_string("ab " * 100)
    assert 0 < num_states[0] == num_states[1] == num_states[2]


def test_grammar_does_not_grow_with_the_bounds():
    num_rules = [
        str(
            xgr.GrammarCompiler(TOKENIZER_INFO, max_threads=1)
            .compile_structural_tag(_structural_tag(style, _value(*bounds)))
            .grammar
        ).count("::=")
        for style in STYLES
        for bounds in ((1, 2), (300, 1000))
    ]
    assert num_rules[::2] == num_rules[1::2]


@pytest.mark.parametrize("style", STYLES)
def test_bounded_json_string_next_to_a_bounded_raw_string(compiler, style):
    # A character budget elsewhere in the grammar must not affect the counted repetition.
    items = {"type": "array", "items": _value(2, 200), "minItems": 1, "maxItems": 1}
    schema = {"d": items, "c": _value(0, 3)}
    compiled = compiler.compile_structural_tag(
        _structural_tag(style, {}, properties=schema, required=["d", "c"])
    )
    assert "{2, 200}" in str(compiled.grammar)
    start, close = STYLES[style]
    prefix = NULL_OPEN[style].replace('"c"', '"d"').replace(">c<", ">d<") + '["'
    for length in (1, 2, 200, 201):
        text = prefix + "a" * length + '"]' + close + start + "abc" + close
        assert _accepts(compiled, text) == (2 <= length <= 200), length
    for length in (0, 1, 150, 197, 199, 200):
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string(prefix + "a" * length)
        _check_mask(matcher)


def _tiny_tokenizer(*tokens: bytes) -> xgr.TokenizerInfo:
    return xgr.TokenizerInfo([b"</s>", b"</think>", *tokens], stop_token_ids=[0])


def _tiny_allowed(matcher: xgr.GrammarMatcher, tokenizer_info: xgr.TokenizerInfo) -> set:
    """The tokens in the mask, after checking that accept_token agrees on each of them and that
    a rollback restores the mask."""
    vocab = tokenizer_info.decoded_vocab

    def fill() -> set:
        bitmask = xgr.allocate_token_bitmask(1, len(vocab))
        matcher.fill_next_token_bitmask(bitmask)
        rejected = _get_masked_tokens_from_bitmask(bitmask, len(vocab))
        return {token for i, token in enumerate(vocab) if i not in rejected and i != 0}

    mask, accepted = fill(), set()
    for i in range(1, len(vocab)):
        if matcher.accept_token(i):
            accepted.add(vocab[i])
            matcher.rollback(1)
    assert mask == accepted
    assert mask == fill()
    return mask


def _tiny_matcher(compiler, tokenizer_info, text, *tokens) -> xgr.GrammarMatcher:
    matcher = xgr.GrammarMatcher(compiler, max_rollback_tokens=10)
    assert matcher.accept_string(text)
    for token in tokens:
        assert matcher.accept_token(tokenizer_info.decoded_vocab.index(token))
    return matcher


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("tokens", [[b"\xc3", b"\xa9"], [b"\xf0\x9f", b"\x98\x80"], [b"\xa9"]])
def test_an_invalid_byte_counts_as_a_character(style, tokens):
    # A stray continuation byte is decoded as one replacement character.
    start, close = STYLES[style]
    info = _tiny_tokenizer(b"A", b"\xa9", b"\xc3", b"\xf0\x9f", b"\x98\x80", close.encode())
    compiled = xgr.GrammarCompiler(info).compile_structural_tag(
        _structural_tag(style, _value(1, 1))
    )
    matcher = _tiny_matcher(compiled, info, start)
    for token in tokens:
        assert token in _tiny_allowed(matcher, info)
        assert matcher.accept_token(info.decoded_vocab.index(token))
    assert _tiny_allowed(matcher, info) == {close.encode()}


@pytest.mark.parametrize("style", STYLES)
def test_a_rejected_candidate_does_not_change_the_next_one(style):
    # Both candidates start with B8. Only the second one completes the character.
    start, close = STYLES[style][0], STYLES[style][1].encode()
    info = _tiny_tokenizer(b"\xe4", b"\xb8" + close, b"\xb8\xad" + close)
    compiled = xgr.GrammarCompiler(info).compile_structural_tag(
        _structural_tag(style, _value(0, 1))
    )
    matcher = _tiny_matcher(compiled, info, start, b"\xe4")
    assert b"\xb8\xad" + close in _tiny_allowed(matcher, info)


@pytest.mark.parametrize("style", STYLES)
def test_free_tokens_before_a_bounded_string_on_a_reused_compiler(style):
    # The token edges of the free part must stay in the mask, also when its cached masks are
    # reused for another grammar.
    info = _tiny_tokenizer(b"a", b"<", "é".encode(), b"\xa9", STYLES[style][1].encode())
    compiler = xgr.GrammarCompiler(info)
    for name in ("c", "d"):
        tool = json.loads(
            _structural_tag(style, {}, properties={name: _value(0, 500)}, required=[])
        )
        free = {"type": "any_tokens", "exclude_tokens": ["</think>"]}
        end = {"type": "token", "token": "</think>"}
        tag = {"type": "sequence", "elements": [free, end, tool["format"]]}
        compiled = compiler.compile_structural_tag(
            json.dumps({"type": "structural_tag", "format": tag})
        )
        matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=10)
        assert _tiny_allowed(matcher, info) == set(info.decoded_vocab) - {b"</s>"}
