"""Regression tests for token masks on recursively nested root rules."""

import pytest

import xgrammar as xgr
from xgrammar.testing import bitmask_to_bool_mask


def _compile_ebnf(vocab, grammar, enable_dynamic_compilation, cache_enabled):
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
    compiler = xgr.GrammarCompiler(
        info, cache_enabled=cache_enabled, enable_dynamic_compilation=enable_dynamic_compilation
    )
    return info, compiler.compile_grammar(grammar)


def _compile_json_schema(vocab, schema, enable_dynamic_compilation, cache_enabled):
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
    compiler = xgr.GrammarCompiler(
        info, cache_enabled=cache_enabled, enable_dynamic_compilation=enable_dynamic_compilation
    )
    return info, compiler.compile_json_schema(schema, any_whitespace=False, separators=(",", ":"))


def _mask(matcher, vocab_size):
    bitmask = xgr.allocate_token_bitmask(1, vocab_size)
    matcher.fill_next_token_bitmask(bitmask)
    return bitmask_to_bool_mask(bitmask, vocab_size)[0].tolist()


def _assert_mask_matches_accept_token(matcher, vocab_size):
    allowed = _mask(matcher, vocab_size)
    for token_id, in_mask in enumerate(allowed):
        assert in_mask == matcher.fork().accept_token(token_id), (token_id, in_mask)


@pytest.mark.parametrize("enable_dynamic_compilation", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_issue_1127_repro(enable_dynamic_compilation, cache_enabled):
    vocab = ["{", '"x":', "}", "}}", "</s>"]
    grammars = [
        r'root ::= "{" ("\"x\":" root)? "}"',
        'root ::= obj\nobj ::= "{" ("\\"x\\":" obj)? "}"',
    ]

    for grammar in grammars:
        info, compiled = _compile_ebnf(vocab, grammar, enable_dynamic_compilation, cache_enabled)
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string('{"x":{')
        assert _mask(matcher, info.vocab_size)[3]
        assert matcher.fork().accept_token(3)


EXHAUSTIVE_CASES = [
    (
        "ebnf",
        r'root ::= "{" ("\"x\":" root)? "}"',
        ["{", '"x":', "}", "}}", "</s>"],
        ["{", '"x":', "{", '"x":', "{", "}}", "}"],
    ),
    (
        "ebnf",
        'root ::= obj\nobj ::= "{" ("\\"x\\":" obj)? "}"',
        ["{", '"x":', "}", "}}", "</s>"],
        ["{", '"x":', "{", '"x":', "{", "}}", "}"],
    ),
    (
        "lark",
        'start: "(" start ")" | "ab"',
        ["(", ")", "))", ")))", "ab", "</s>"],
        ["(", "(", "ab", "))"],
    ),
    (
        "ebnf",
        r'root ::= "[" (root)* "]"',
        ["[", "]", "]]", "]]]", "</s>"],
        ["[", "[", "[", "]", "]]"],
    ),
    (
        "ebnf",
        r'root ::= "[" root{0,200} "]"',
        ["[", "]", "]]", "]]]", "</s>"],
        ["[", "[", "[", "]", "]]"],
    ),
    ("ebnf", r'root ::= "ab" "c"*', ["ab", "c", "cc", "cX", "X", "</s>"], ["ab", "cc"]),
]


@pytest.mark.parametrize("enable_dynamic_compilation", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
@pytest.mark.parametrize(
    "dialect,grammar,vocab,walk_tokens",
    EXHAUSTIVE_CASES,
    ids=[
        "root-recursion",
        "child-recursion",
        "lark-recursion",
        "star-ref",
        "counted-repeat-ref",
        "non-recursive",
    ],
)
def test_mask_agrees_with_accept_token_exhaustive(
    enable_dynamic_compilation, cache_enabled, dialect, grammar, vocab, walk_tokens
):
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
    compiler = xgr.GrammarCompiler(
        info, cache_enabled=cache_enabled, enable_dynamic_compilation=enable_dynamic_compilation
    )
    if dialect == "lark":
        grammar = xgr.Grammar.from_lark(grammar, tokenizer_info=info)
    compiled = compiler.compile_grammar(grammar)
    matcher = xgr.GrammarMatcher(compiled)

    for token in walk_tokens:
        _assert_mask_matches_accept_token(matcher, info.vocab_size)
        token_id = vocab.index(token)
        assert matcher.accept_token(token_id), (token, walk_tokens)
    _assert_mask_matches_accept_token(matcher, info.vocab_size)


@pytest.mark.parametrize("enable_dynamic_compilation", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_no_single_close_token_can_terminate(enable_dynamic_compilation, cache_enabled):
    vocab = ["{", '"x":', "}}", "</s>"]
    info, compiled = _compile_ebnf(
        vocab, r'root ::= "{" ("\"x\":" root)? "}"', enable_dynamic_compilation, cache_enabled
    )

    for depth in range(2, 13):
        matcher = xgr.GrammarMatcher(compiled)
        prefix = "{" + '"x":{' * (depth - 1)
        assert matcher.accept_string(prefix)
        assert _mask(matcher, info.vocab_size)[2]
        assert matcher.fork().accept_token(2)
        if depth % 2 == 0:
            for _ in range(depth // 2):
                assert matcher.accept_token(2)
            assert _mask(matcher, info.vocab_size)[3]


@pytest.mark.parametrize("enable_dynamic_compilation", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_outermost_root_still_rejects_overrun(enable_dynamic_compilation, cache_enabled):
    vocab = ["{", '"x":', "}", "}}", "</s>"]
    info, compiled = _compile_ebnf(
        vocab, r'root ::= "{" ("\"x\":" root)? "}"', enable_dynamic_compilation, cache_enabled
    )
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string("{")
    assert not _mask(matcher, info.vocab_size)[3]
    assert not matcher.fork().accept_token(3)


@pytest.mark.parametrize("enable_dynamic_compilation", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_json_schema_root_ref(enable_dynamic_compilation, cache_enabled):
    vocab = ['{"', "x", '":', "{", "}", "}}", '"', ",", ":", "</s>"]
    schemas = [
        {"type": "object", "properties": {"x": {"$ref": "#"}}},
        {
            "$defs": {"n": {"type": "object", "properties": {"x": {"$ref": "#/$defs/n"}}}},
            "$ref": "#/$defs/n",
        },
    ]

    for schema in schemas:
        info, compiled = _compile_json_schema(
            vocab, schema, enable_dynamic_compilation, cache_enabled
        )
        matcher = xgr.GrammarMatcher(compiled)
        for token in ['{"', "x", '":', "{", "}}"]:
            token_id = vocab.index(token)
            assert _mask(matcher, info.vocab_size)[token_id], token
            assert matcher.accept_token(token_id), token


@pytest.mark.parametrize("enable_dynamic_compilation", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_json_schema_unevaluated_properties_root_ref(enable_dynamic_compilation, cache_enabled):
    # The root-recursive schema from issue #1127 (JSON-Schema-Test-Suite, unevaluatedProperties
    # with a single cyclic $ref), where every real-world mask disagreement was found.
    vocab = ['{"', "x", '":', "{", "}", "}}", "}}}", '"', ",", ":", "</s>"]
    schema = {"type": "object", "properties": {"x": {"$ref": "#"}}, "unevaluatedProperties": False}
    walk_tokens = ['{"', "x", '":', "{", '"', "x", '":', "{", "}}}"]

    info, compiled = _compile_json_schema(vocab, schema, enable_dynamic_compilation, cache_enabled)
    matcher = xgr.GrammarMatcher(compiled)
    for token in walk_tokens:
        _assert_mask_matches_accept_token(matcher, info.vocab_size)
        assert matcher.accept_token(vocab.index(token)), (token, walk_tokens)
    _assert_mask_matches_accept_token(matcher, info.vocab_size)
    assert matcher.is_terminated() or matcher.accept_token(vocab.index("</s>"))
