"""Direct JIT mask builders must reproduce eager masks, including under matcher state changes.

Eager compilation never uses the direct builders, so it is the oracle for every case here.
"""

import itertools
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import xgrammar as xgr
from xgrammar.testing import bitmask_to_bool_mask

VOCAB = [bytes([i]) for i in range(256)] + [
    b"ab",
    b"abc",
    b"abd",
    b"abc!",
    b"abc!x",
    b"abx",
    b'"name"',
    b'"name":',
    b'"name":1',
    b'"na',
    b'"n',
    b'"url"',
    b'"url":"',
    b'"u',
    b'"x',
    b"AB",
    b"AB1",
    b"AB123",
    b'AB123"',
    b'AB123",',
    b"AB1234",
    b"2024",
    b"2024-",
    b"2024-01-02",
    b"-01",
    b"12",
    b"12.3",
    b"12!",
    b"hel",
    b"hello",
    b"hello!",
    b"\xe4\xb8",
    b"\xe4",
    b"\xe0\x80\x80",
    b"\xf0\x90",
    "中".encode(),
    "中文".encode(),
    "中文!".encode(),
    b"<stop>",
]
STOP = len(VOCAB) - 1
# Equal decoded strings with different ids, plus dense accepted and rejected sets so that every
# AdaptiveTokenMask storage form is produced.
VOCAB += [b"abc", b'"name"', b"AB123"]
DENSE = ["".join(chars).encode() for chars in itertools.product("abcdefghijk", repeat=3)]
VOCAB += DENSE + [b"1" + word for word in DENSE]

EBNF_CASES = [
    # A leading delimiter prevents inlining into root. A second caller at the end of
    # root prevents a derived lookahead. Either optimization would bypass the direct builders.
    (
        "literal-trie",
        'root ::= "!" key ":" value | "?" key\nkey ::= "\\"name\\"" | "\\"url\\""\nvalue ::= [0-9]+',
        b'!"name":12',
    ),
    (
        "literal-shared-prefix",
        'root ::= "!" run "!" | "?" run\nrun ::= "ab" ("c" | "d")?',
        b"!abc!",
    ),
    (
        "literal-unicode",
        'root ::= "!" key "!" | "?" key\nkey ::= "中文" | "hello"',
        "!中文!".encode(),
    ),
    ("literal-then-rule", 'root ::= key\nkey ::= "ab" tail\ntail ::= [a-z] tail | "!"', b"abcd!"),
    # A one-byte boundary is not selective and must use the generic builder.
    ("literal-short", 'root ::= run "!"\nrun ::= "a" | "b"', b"a!"),
    # Small deterministic ASCII FSMs: loops, fixed width, optional parts.
    ("ascii-loop", 'root ::= run "!"\nrun ::= [a-z]+', b"abc!"),
    ("ascii-fixed", 'root ::= run "!"\nrun ::= [A-Z]{2} [0-9]{3}', b"AB123!"),
    ("ascii-date", 'root ::= d "!"\nd ::= [0-9]{4} "-" [0-9]{2} "-" [0-9]{2}', b"2024-01-02!"),
    ("ascii-number", 'root ::= n "!"\nn ::= [0-9]+ ("." [0-9]+)?', b"12.3!"),
    ("ascii-optional-end", 'root ::= "!" run "x" | "?" run\nrun ::= "ab" [a-z]*', b"!abcx"),
    # Each of these has a property a direct builder must refuse.
    ("refuse-unicode-class", 'root ::= run "!"\nrun ::= [a-z中-文]+', "a中!".encode()),
    ("refuse-nondeterministic", 'root ::= run "!"\nrun ::= "ab" [a-z] | "a" [b-z] "c"', b"abc!"),
    ("refuse-lookahead", 'root ::= run "!"\nrun ::= [a-z]+ (= "!")', b"abc!"),
    ("refuse-lazy", 'root ::= run "!"\nrun[lazy] ::= [a-z]+', b"a!"),
    ("refuse-max-tokens", 'root ::= run "!"\nrun[max_tokens=2] ::= [a-z]+', b"ab!"),
    ("refuse-max-chars", 'root ::= run "!"\nrun[max_chars=2] ::= [a-z]+', b"ab!"),
    ("refuse-recursion", 'root ::= run "!"\nrun ::= "a" run | "b"', b"aab!"),
    # The same sub-rule reached from different parents must keep its caller's continuation.
    ("shared-callee", 'root ::= "<" run "!" | "[" run "x"\nrun ::= [a-z] run | [a-z]', b"[abcx"),
]

SCHEMA_CASES = [
    (
        "object",
        {
            "type": "object",
            "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
            "required": ["name", "n"],
        },
        {"name": "abc", "n": 123},
    ),
    (
        "optional-properties",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "url": {"type": "string"},
                "n": {"type": "number"},
            },
        },
        {"url": "ab", "n": 12.3},
    ),
    ("enum", {"enum": ["hello", "hel", "abc", 12]}, "hel"),
    ("fixed-pattern", {"type": "string", "pattern": "^[A-Z]{2}[0-9]{3}$"}, "AB123"),
    ("loop-pattern", {"type": "string", "pattern": "^[a-z]+$"}, "abcdef"),
    ("bounded-length", {"type": "string", "minLength": 1, "maxLength": 4}, "abc"),
    ("date", {"type": "string", "format": "date"}, "2024-01-02"),
    ("unicode-string", {"type": "string"}, "中文a"),
    (
        "array-of-strings",
        {"type": "array", "items": {"type": "string", "pattern": "^[a-z]{1,3}$"}},
        ["ab", "abc"],
    ),
]

CASES = [(label, source, text) for label, source, text in EBNF_CASES] + [
    (label, schema, json.dumps(value, ensure_ascii=False).encode())
    for label, schema, value in SCHEMA_CASES
]
IDS = [case[0] for case in CASES]


def compile_pair(source, cache_enabled, info=None):
    info = info or xgr.TokenizerInfo(VOCAB, stop_token_ids=[STOP])

    def build(dynamic):
        compiler = xgr.GrammarCompiler(
            info, max_threads=1, cache_enabled=cache_enabled, enable_dynamic_compilation=dynamic
        )
        if isinstance(source, str):
            return compiler.compile_grammar(source)
        return compiler.compile_json_schema(source, any_whitespace=False)

    return info, build(False), build(True)


def mask(matcher):
    result = xgr.allocate_token_bitmask(1, len(VOCAB))
    matcher.fill_next_token_bitmask(result)
    # Storage strategies may differ in unused padding bits; compare actual vocabulary ids.
    if len(VOCAB) % 32:
        result[0, -1] &= (1 << (len(VOCAB) % 32)) - 1
    return result


def assert_same_mask(actual, expected):
    torch.testing.assert_close(mask(actual), mask(expected), rtol=0, atol=0)


@pytest.mark.parametrize("body", ['"abc"', "[a-z] [a-z] [a-z]"], ids=["byte-path", "ascii"])
@pytest.mark.parametrize(
    "accepted,rejected,store_type",
    # Serialized store types are 0 (accepted), 1 (rejected), and 2 (bitset).
    [(3, 0, 1), (3, 3, 1), (3, 4, 0), (1000, 999, 1), (1000, 1000, 2)],
)
def test_direct_mask_storage(body, accepted, rejected, store_type):
    # Duplicate decoded strings have distinct IDs. Only "abc!" can cross into the caller.
    source = f'root ::= "!" run "!" | "?" run\nrun ::= {body}'
    # Put gaps on both sides of the sorted tokens, with IDs in a different order.
    gaps = ["!"] + ["~"] * (rejected - 1) if rejected else []
    # The final stop ID counts as an accepted prefix during compilation, then gets masked.
    vocab = ["abc"] * (accepted - 1) + ["abc!", "abc?"] + gaps + ["abc"]
    info = xgr.TokenizerInfo(vocab, vocab_size=len(vocab) + 8, stop_token_ids=[len(vocab) - 1])
    _, eager, dynamic = compile_pair(source, False, info)
    serialized = dynamic.serialize_json()
    cache = json.loads(serialized)["adaptive_token_mask_cache"]
    # Only the start of run classifies exactly these two extensions as uncertain.
    ordered = sorted(vocab)
    uncertain = [i for i, token in enumerate(ordered) if token in ("abc!", "abc?")]
    (entry,) = [m for _, m in cache if m["uncertain_indices"] == uncertain]
    assert entry["store_type"] == store_type
    if store_type == 1:  # kRejected
        expected = [i for i, token in enumerate(ordered) if token in ("!", "~")]
        assert entry["rejected_indices"] == expected

    for compiled in (eager, dynamic, xgr.CompiledGrammar.deserialize_json(serialized, info)):
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string("!")
        result = xgr.allocate_token_bitmask(1, info.vocab_size)
        matcher.fill_next_token_bitmask(result)
        allowed = bitmask_to_bool_mask(result, info.vocab_size)[0].tolist()
        assert allowed == [True] * accepted + [False] * (info.vocab_size - accepted)


@pytest.mark.parametrize("body,word", [("[a-z] [0-9]", "a1"), ('"ab" [0-9]', "ab1")])
@pytest.mark.parametrize("copies", [(1, 20), (20, 1), (1000, 1000)])
def test_direct_rule_cache_reuse(body, word, copies):
    # The byte path stops before the digit. Its deferred tokens include a local match,
    # an invalid extension, and tokens that need different parent continuations.
    vocab = (
        [word[:-1]] * copies[0]
        + ["~"] * copies[1]
        + [word, word[:-1] + "x", word + "!", word + "!x", word + "#", word + "#"]
    )
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[])
    # A bounded JIT compiler retains only the rule-level cache.
    compiler = xgr.GrammarCompiler(info, cache_limit_bytes=1 << 20, enable_dynamic_compilation=True)
    eager = xgr.GrammarCompiler(info, cache_enabled=False)
    cases = [
        (f'root ::= "/" run "!" | "?" run\nrun ::= {body}', "/"),
        (f'root ::= "~" run "#" | "?" run\nrun ::= {body}', "~"),
        (f'root ::= "@" run "!x"\nrun ::= {body}', "@"),
        (f'root ::= "&" run "!"\nrun ::= {body} (= "#")', "&"),
        (f"root ::= {body}", ""),
    ]

    def allowed(compiled, prefix):
        matcher = xgr.GrammarMatcher(compiled)
        if prefix:
            assert matcher.accept_string(prefix)
        result = xgr.allocate_token_bitmask(1, info.vocab_size)
        matcher.fill_next_token_bitmask(result)
        return bitmask_to_bool_mask(result, info.vocab_size)

    assert compiler.get_cache_size_bytes() == 0
    for source, prefix in cases:
        actual = compiler.compile_grammar(source)
        expected = allowed(eager.compile_grammar(source), prefix)
        assert torch.equal(allowed(actual, prefix), expected)
        assert compiler.get_cache_size_bytes() > 0
        if prefix in ("~", ""):
            restored = xgr.CompiledGrammar.deserialize_json(actual.serialize_json(), info)
            assert torch.equal(allowed(restored, prefix), expected)


def test_cached_byte_path_mid_token_exclusion():
    # "ab" reaches ExcludeToken in the middle of the token. Rejecting ID 1 must not
    # reject ID 2 (same bytes) or ID 3 (a longer token under the same prefix).
    info = xgr.TokenizerInfo(["ab", "abq", "abq", "abqq", "x"], stop_token_ids=[])
    compiler = xgr.GrammarCompiler(info, cache_limit_bytes=1 << 20, enable_dynamic_compilation=True)
    body = '"ab" ExcludeToken(1)'
    for source, prefix in [
        (f'root ::= "/" run "!" | "?" run\nrun ::= {body}', "/"),
        (f'root ::= ">" run "!"\nrun ::= {body}', ">"),
        (f"root ::= {body}", ""),
    ]:
        matcher = xgr.GrammarMatcher(compiler.compile_grammar(source))
        if prefix:
            assert matcher.accept_string(prefix)
        result = xgr.allocate_token_bitmask(1, info.vocab_size)
        matcher.fill_next_token_bitmask(result)
        assert bitmask_to_bool_mask(result, info.vocab_size)[0].tolist() == [
            True,
            False,
            True,
            True,
            False,
        ]
        assert compiler.get_cache_size_bytes() > 0


def test_ascii_empty_completion_does_not_defer_rejected_tokens():
    # The optional rule can end before scanning 'b'. After 'b' it must read 'c',
    # so 'bx' is rejected locally without consulting the parent.
    info = xgr.TokenizerInfo(["!", "a", "b", "bc", "bx", "c", "d", "x", "z"], stop_token_ids=[])
    source = 'root ::= "!" run "!" | "?" run\nrun ::= "a" ("bc")?'
    _, eager, dynamic = compile_pair(source, False, info)
    for compiled in (eager, dynamic):
        cache = json.loads(compiled.serialize_json())["adaptive_token_mask_cache"]
        (entry,) = [m for _, m in cache if m["accepted_indices"] == [2, 3]]
        assert entry["uncertain_indices"] == []


def test_converging_byte_paths_sparse_vocab():
    # The shared suffix sends this rule to the ASCII builder. "ba" follows "a" in sorted
    # order, but rejecting "a" must not skip the only valid token.
    info = xgr.TokenizerInfo(["!", "a", "ba", "<stop>"], stop_token_ids=[3])
    source = 'root ::= "!" run\nrun ::= [bd] "a"'
    _, eager, dynamic = compile_pair(source, False, info)
    for compiled in (eager, dynamic):
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_token(0)
        result = xgr.allocate_token_bitmask(1, info.vocab_size)
        matcher.fill_next_token_bitmask(result)
        assert bitmask_to_bool_mask(result, info.vocab_size)[0].tolist() == [
            False,
            False,
            True,
            False,
        ]
        assert matcher.accept_token(2)


def test_converging_byte_paths_keep_both_prefixes():
    # Each pair of edges shares a suffix. Skipping a revisited state would lose valid tokens.
    source = 'root ::= "!" run\nrun ::= ' + " ".join(["[ac]"] * 14)
    info = xgr.TokenizerInfo(["!", "aa", "ac", "ca", "cc", "ab", "<stop>"], stop_token_ids=[6])
    _, eager, dynamic = compile_pair(source, False, info)
    for compiled in (eager, dynamic):
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_token(0)
        result = xgr.allocate_token_bitmask(1, info.vocab_size)
        matcher.fill_next_token_bitmask(result)
        allowed = bitmask_to_bool_mask(result, info.vocab_size)[0]
        assert allowed.tolist() == [False, True, True, True, True, False, False]


@pytest.mark.parametrize("cache_enabled", [False, True])
@pytest.mark.parametrize("label,source,text", CASES, ids=IDS)
def test_direct_masks_match_eager(label, source, text, cache_enabled):
    info, eager, dynamic = compile_pair(source, cache_enabled)
    # First use, warmed masks, then masks materialized by serialization.
    for replay in range(3):
        candidate = (
            dynamic
            if replay < 2
            else xgr.CompiledGrammar.deserialize_json(dynamic.serialize_json(), info)
        )
        expected, actual = xgr.GrammarMatcher(eager), xgr.GrammarMatcher(candidate)
        for offset in range(len(text) + 1):
            assert_same_mask(actual, expected)
            if offset < len(text):
                assert expected.accept_token(text[offset])
                assert actual.accept_token(text[offset])
        assert actual.is_terminated() == expected.is_terminated()


@pytest.mark.parametrize("label,source,text", CASES, ids=IDS)
def test_direct_masks_agree_with_token_replay(label, source, text):
    """Every mask bit must equal what accept_token decides for that token."""
    if "max_tokens" in str(source) or "max_chars" in str(source):
        # accept_token deliberately relaxes exhausted budgets, whereas masks enforce them.
        pytest.skip("budgeted rules are covered by eager/dynamic mask equality")
    _, eager, dynamic = compile_pair(source, True)
    actual = xgr.GrammarMatcher(dynamic)
    for offset in range(len(text) + 1):
        result = mask(actual)
        for token_id in range(len(VOCAB)):
            oracle = xgr.GrammarMatcher(eager)
            for byte in text[:offset]:
                assert oracle.accept_token(byte)
            allowed = bool((int(result[0, token_id // 32]) >> (token_id % 32)) & 1)
            assert allowed == oracle.accept_token(token_id), (offset, VOCAB[token_id])
        if offset < len(text):
            assert actual.accept_token(text[offset])


@pytest.mark.parametrize("label,source,text", CASES, ids=IDS)
def test_direct_masks_multibyte_tokens(label, source, text):
    """Advance with the longest vocabulary token at each step instead of single bytes."""
    _, eager, dynamic = compile_pair(source, True)
    expected, actual = xgr.GrammarMatcher(eager), xgr.GrammarMatcher(dynamic)
    longest_first = sorted(range(len(VOCAB)), key=lambda i: -len(VOCAB[i]))
    offset = 0
    while offset < len(text):
        assert_same_mask(actual, expected)
        token_id = next(
            i for i in longest_first if i != STOP and VOCAB[i] and text.startswith(VOCAB[i], offset)
        )
        accepted = expected.accept_token(token_id)
        assert actual.accept_token(token_id) == accepted
        if not accepted:
            # Fall back to one byte so the walk always makes progress on both matchers.
            token_id = text[offset]
            assert expected.accept_token(token_id)
            assert actual.accept_token(token_id)
        offset += len(VOCAB[token_id])
    assert_same_mask(actual, expected)


@pytest.mark.parametrize("label,source,text", CASES, ids=IDS)
def test_direct_masks_rollback_fork_reset(label, source, text):
    _, eager, dynamic = compile_pair(source, True)
    expected = xgr.GrammarMatcher(eager, max_rollback_tokens=len(text) + 1)
    actual = xgr.GrammarMatcher(dynamic, max_rollback_tokens=len(text) + 1)
    forks = []
    for offset, byte in enumerate(text):
        assert_same_mask(actual, expected)
        if offset == len(text) // 2:
            forks.append((actual.fork(), expected.fork(), offset))
        assert expected.accept_token(byte)
        assert actual.accept_token(byte)
    assert_same_mask(actual, expected)

    # Roll back step by step: masks seen after rollback must match the eager matcher's.
    for _ in range(len(text)):
        expected.rollback(1)
        actual.rollback(1)
        assert_same_mask(actual, expected)

    # A fork taken mid-way continues independently of the rolled-back original.
    for forked_actual, forked_expected, offset in forks:
        for byte in text[offset:]:
            assert_same_mask(forked_actual, forked_expected)
            assert forked_expected.accept_token(byte)
            assert forked_actual.accept_token(byte)
        assert_same_mask(forked_actual, forked_expected)

    # Replay after rollback, then after reset.
    for _ in range(2):
        for byte in text:
            assert_same_mask(actual, expected)
            assert expected.accept_token(byte)
            assert actual.accept_token(byte)
        assert_same_mask(actual, expected)
        expected.reset()
        actual.reset()


def test_direct_masks_shared_grammar_across_threads():
    """Concurrent first fills on one JIT grammar must all publish the eager mask."""
    info = xgr.TokenizerInfo(VOCAB, stop_token_ids=[STOP])
    compiler = xgr.GrammarCompiler(info, cache_enabled=True, enable_dynamic_compilation=True)
    eager_compiler = xgr.GrammarCompiler(info, cache_enabled=False)
    pairs = []
    for label, source, text in CASES:
        if isinstance(source, str):
            pairs.append(
                (compiler.compile_grammar(source), eager_compiler.compile_grammar(source), text)
            )
        else:
            pairs.append(
                (
                    compiler.compile_json_schema(source, any_whitespace=False),
                    eager_compiler.compile_json_schema(source, any_whitespace=False),
                    text,
                )
            )

    def replay(index):
        dynamic, eager, text = pairs[index % len(pairs)]
        expected, actual = xgr.GrammarMatcher(eager), xgr.GrammarMatcher(dynamic)
        for byte in text:
            assert_same_mask(actual, expected)
            assert expected.accept_token(byte)
            assert actual.accept_token(byte)
        assert_same_mask(actual, expected)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(replay, range(len(pairs) * 8)))


def test_direct_masks_outlive_compiler_and_tokenizer_roundtrip():
    """Tokenizer-derived tables are rebuilt on deserialization; grammars keep their summaries."""
    info = xgr.TokenizerInfo.deserialize_json(
        xgr.TokenizerInfo(VOCAB, stop_token_ids=[STOP]).serialize_json()
    )
    for label, source, text in CASES:
        _, eager, dynamic = compile_pair(source, False, info)
        expected, actual = xgr.GrammarMatcher(eager), xgr.GrammarMatcher(dynamic)
        for byte in text:
            assert_same_mask(actual, expected)
            assert expected.accept_token(byte)
            assert actual.accept_token(byte)
        assert_same_mask(actual, expected)


@pytest.mark.parametrize("width", [254, 255, 256])
def test_ascii_chain_state_limit(width):
    # The accepting state adds one node. Above the limit, smaller suffixes still qualify.
    source = 'root ::= "!" run\nrun ::= ' + " ".join(["[a-z]"] * width)
    info = xgr.TokenizerInfo(["!", "a", "az", "A", "<stop>"], stop_token_ids=[4])
    _, eager, dynamic = compile_pair(source, False, info)
    for compiled in (dynamic, eager):
        matcher = xgr.GrammarMatcher(compiled)
        result = xgr.allocate_token_bitmask(1, info.vocab_size)
        assert matcher.accept_token(0)
        for remaining in range(width, -1, -1):
            matcher.fill_next_token_bitmask(result)
            allowed = bitmask_to_bool_mask(result, info.vocab_size)[0]
            assert allowed.tolist() == [
                False,
                remaining >= 1,
                remaining >= 2,
                False,
                remaining == 0,
            ]
            if remaining:
                assert matcher.accept_token(1)


def test_ascii_suffix_concurrent_first_use():
    # Start different matchers inside the same rule without warming any masks.
    # The Unicode prefix is ineligible, but the loop and fixed-width tail are ASCII.
    source = 'root ::= "!" run\nrun ::= [中英] [a-z]+ [0-9] [0-9]'
    _, eager, dynamic = compile_pair(source, False)
    prefixes = ["!", "!中", "!英abc", "!中a1", "!英abc12"]

    def compare(prefix):
        actual, expected = xgr.GrammarMatcher(dynamic), xgr.GrammarMatcher(eager)
        assert actual.accept_string(prefix)
        assert expected.accept_string(prefix)
        assert_same_mask(actual, expected)

    with ThreadPoolExecutor(max_workers=len(prefixes)) as pool:
        list(pool.map(compare, prefixes))
