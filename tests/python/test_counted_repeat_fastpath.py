"""Adversarial parity, correctness, and serialization tests for counted-repeat fast path."""

import json

import numpy as np

import xgrammar as xgr
from xgrammar.structural_tag import JSONSchemaFormat, StructuralTag, TagFormat, TriggeredTagsFormat


def _assert_mask_matches_accept(compiled, tokenizer_info, prefixes):
    vocab_size = tokenizer_info.vocab_size
    decoded = [t.decode("utf-8", errors="replace") for t in tokenizer_info.decoded_vocab]
    for prefix in prefixes:
        m = xgr.GrammarMatcher(compiled)
        if prefix:
            assert m.accept_string(prefix), f"prefix rejected: {prefix!r}"
        bitmask = xgr.allocate_token_bitmask(1, vocab_size)
        m.fill_next_token_bitmask(bitmask)
        words = bitmask.numpy()[0]
        for tid in range(vocab_size):
            in_mask = bool((int(words[tid >> 5]) >> (tid & 31)) & 1)
            m2 = xgr.GrammarMatcher(compiled)
            if prefix:
                assert m2.accept_string(prefix)
            accepted = m2.accept_token(tid)
            assert in_mask == accepted, (
                f"mismatch at prefix={prefix!r} tid={tid} tok={decoded[tid]!r}: "
                f"mask={in_mask} accept={accepted}"
            )


def _qwen_xml_tag(schema, any_order=False):
    return StructuralTag(
        format=TriggeredTagsFormat(
            triggers=["<tool_call>"],
            tags=[
                TagFormat(
                    begin="<tool_call>\n<function=f>\n",
                    content=JSONSchemaFormat(
                        json_schema=schema, style="qwen_xml", any_order=any_order
                    ),
                    end="\n</function>\n</tool_call>",
                )
            ],
            excludes=[],
        )
    )


ADVERSARIAL_VOCAB = [
    "<tool_call>",
    "\n<function=f>\n",
    "<parameter=x>",
    "<parameter=y>",
    "</parameter>",
    "\n</function>\n</tool_call>",
    "a",
    "b",
    "ab",
    "abc",
    "abcd",
    "abcde",
    "a ",
    "ab ",
    "a b",
    "a bc",
    " ",
    "  ",
    "\n",
    "\n ",
    " \n",
    "a\n",
    "ab\n",
    "<",
    "</",
    "a<",
    "ab<",
    "abc<",
    "a</",
    "a</p",
    "a b<",
    "a !",
    "!",
    '"',
    'a"',
    'ab"',
    'abc"',
    'a "',
    '{"x":"',
    '"}',
    "à",
    "Hà",
    "Nội",
    "中",
    "中文",
    b"\x80",
    b"a\xc3",
    b"\xa0",
    b"\xc3",
]


def _make_ti():
    return xgr.TokenizerInfo(ADVERSARIAL_VOCAB)


def test_qwen_xml_overlap_bounds_parity_and_leading_newline():
    """Verify exact parity for overlapping follow bytes ([ \\n\\r\\t]* </parameter>) and ml=1,2,20."""
    ti = _make_ti()
    compiler = xgr.GrammarCompiler(ti, cache_enabled=False)

    schema_20 = {
        "type": "object",
        "properties": {"x": {"type": "string", "minLength": 2, "maxLength": 20}},
        "required": ["x"],
        "additionalProperties": False,
    }
    compiled = compiler.compile_structural_tag(_qwen_xml_tag(schema_20))
    p = "<tool_call>\n<function=f>\n<parameter=x>\n"
    _assert_mask_matches_accept(
        compiled,
        ti,
        [
            p,
            p + "a",
            p + "ab",
            p + "a" * 18,
            p + "a" * 19,
            p + "a" * 20,
            p + "a" * 19 + " ",
            p + "a" * 20 + "\n",
            p + "Hà Nội" + "a" * 13,
        ],
    )
    m = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    assert m.accept_string(p + "a" * 20 + "\n</parameter>\n</function>\n</tool_call>")
    assert m.is_terminated()
    m2 = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    assert not m2.accept_string(p + "a" * 21 + "\n</parameter>\n</function>\n</tool_call>")

    for ml, val in [(1, "a"), (2, "ab")]:
        s = {
            "type": "object",
            "properties": {"x": {"type": "string", "minLength": ml, "maxLength": ml}},
            "required": ["x"],
            "additionalProperties": False,
        }
        c = compiler.compile_structural_tag(_qwen_xml_tag(s))
        mm = xgr.GrammarMatcher(c, terminate_without_stop_token=True)
        assert mm.accept_string(p + val + "\n</parameter>\n</function>\n</tool_call>")
        assert mm.is_terminated()


def test_qwen_xml_patterns_parity():
    """Verify exact parity on raw-XML patterns (>16): ^[^<], ^[\\w\\W], space, slug, unbounded."""
    ti = _make_ti()
    compiler = xgr.GrammarCompiler(ti, cache_enabled=False)
    p = "<tool_call>\n<function=f>\n<parameter=x>\n"

    for pat, prefixes in [
        ("^[^<]{2,20}$", [p, p + "a", p + "ab", p + "a" * 18, p + "a" * 19, p + "a" * 20]),
        (r"^[\w\W]{2,20}$", [p, p + "a", p + "a<", p + "a" * 18, p + "a" * 19, p + "a" * 20]),
        (
            "^[a-zA-Z0-9 _-]{2,20}$",
            [p, p + "a", p + "a ", p + "a" * 18, p + "a" * 19, p + "a" * 20],
        ),
        ("^[a-z0-9._-]{2,20}$", [p, p + "a", p + "ab", p + "a" * 18, p + "a" * 19, p + "a" * 20]),
        ("^[a-z]{20,}$", [p, p + "a", p + "a" * 19, p + "a" * 20, p + "a" * 25]),
    ]:
        schema = {
            "type": "object",
            "properties": {"x": {"type": "string", "pattern": pat}},
            "required": ["x"],
            "additionalProperties": False,
        }
        compiled = compiler.compile_structural_tag(_qwen_xml_tag(schema))
        _assert_mask_matches_accept(compiled, ti, prefixes)


def test_json_pattern_parity_and_fastpath():
    """Verify JSON string large character-class pattern keeps exact parity."""
    ti = _make_ti()
    compiler = xgr.GrammarCompiler(ti, cache_enabled=False)
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"x": {"type": "string", "pattern": "^[a-zA-Z0-9 _-]{2,20}$"}},
            "required": ["x"],
            "additionalProperties": False,
        }
    )
    compiled = compiler.compile_json_schema(schema)
    _assert_mask_matches_accept(
        compiled,
        ti,
        [
            '{"x":"',
            '{"x":"a',
            '{"x":"ab',
            '{"x":"' + "a" * 18,
            '{"x":"' + "a" * 19,
            '{"x":"' + "a" * 20,
        ],
    )
    m = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    assert m.accept_string('{"x":"' + "a" * 20 + '"}')
    assert m.is_terminated()
    m2 = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    assert not m2.accept_string('{"x":"' + "a" * 21 + '"}')


def test_shared_body_different_bounds_and_multi_choice_isolation():
    """Shared body rule with different bounds, plus multi-choice/prefix sequence isolation."""
    ti = _make_ti()
    compiler = xgr.GrammarCompiler(ti, cache_enabled=False)

    schema = {
        "type": "object",
        "properties": {
            "x": {"type": "string", "minLength": 2, "maxLength": 20},
            "y": {"type": "string", "minLength": 1, "maxLength": 25},
        },
        "required": ["x", "y"],
        "additionalProperties": False,
    }
    compiled = compiler.compile_structural_tag(_qwen_xml_tag(schema, any_order=False))
    p = "<tool_call>\n<function=f>\n<parameter=x>\n"
    _assert_mask_matches_accept(
        compiled,
        ti,
        [p + "a" * 19, p + "a" * 20, p + "ab\n</parameter>\n<parameter=y>\n" + "b" * 24],
    )

    ebnf = 'root ::= "!" | "a" [a-z]{2,20} "</parameter>"'
    compiled_mc = compiler.compile_grammar(xgr.Grammar.from_ebnf(ebnf))
    _assert_mask_matches_accept(compiled_mc, ti, ["", "a", "aa", "a" + "b" * 19, "a" + "b" * 20])


def test_v20_serialization_roundtrip_and_rollback():
    """Verify v20 serialization roundtrip and speculative rollback on overlapping counted repeats."""
    assert xgr.get_serialization_version() == "v20"
    ti = _make_ti()
    compiler = xgr.GrammarCompiler(ti, cache_enabled=True)
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string", "pattern": r"^[\w\W]{2,20}$"}},
        "required": ["x"],
        "additionalProperties": False,
    }
    compiled = compiler.compile_structural_tag(_qwen_xml_tag(schema))
    ser = compiled.serialize_json()
    restored = xgr.CompiledGrammar.deserialize_json(ser, ti)
    p = "<tool_call>\n<function=f>\n<parameter=x>\n"
    _assert_mask_matches_accept(restored, ti, [p, p + "a" * 19, p + "a" * 20])

    m = xgr.GrammarMatcher(restored)
    assert m.accept_string(p + "a" * 18)
    bitmask1 = xgr.allocate_token_bitmask(1, ti.vocab_size)
    m.fill_next_token_bitmask(bitmask1)
    assert m.accept_string("ab")
    bitmask2 = xgr.allocate_token_bitmask(1, ti.vocab_size)
    m.fill_next_token_bitmask(bitmask2)
    m.rollback(1)
    bitmask3 = xgr.allocate_token_bitmask(1, ti.vocab_size)
    m.fill_next_token_bitmask(bitmask3)
    assert np.array_equal(bitmask1.numpy(), bitmask3.numpy())


def test_recursive_root_follow_propagation():
    """Verify FOLLOW propagation when root itself is referenced recursively."""
    ti = _make_ti()
    compiler = xgr.GrammarCompiler(ti, cache_enabled=False)
    ebnf = 'root ::= [a-z]{2, 20} | root "!"'
    compiled = compiler.compile_grammar(xgr.Grammar.from_ebnf(ebnf))
    _assert_mask_matches_accept(compiled, ti, ["", "a", "ab", "a" * 19, "a" * 20])


def test_epsilon_nullable_suffix_and_unsatisfiable_suffix_parity():
    """Verify FIRST/FOLLOW handles surviving kEpsilon edges and disqualifies dead suffixes."""
    ti = _make_ti()
    compiler = xgr.GrammarCompiler(ti, cache_enabled=False)

    ebnf_eps = 'root ::= [a-z]{1, 20} r_eps "!"\nr_eps ::= Regex("(a+)?")'
    compiled_eps = compiler.compile_grammar(xgr.Grammar.from_ebnf(ebnf_eps))
    _assert_mask_matches_accept(compiled_eps, ti, ["", "a", "a" * 18, "a" * 19, "a" * 20])

    ebnf_dead = r"root ::= [a-z]{1, 20} dead" + "\n" + r"dead ::= [^\x00-\U0010ffff]"
    compiled_dead = compiler.compile_grammar(xgr.Grammar.from_ebnf(ebnf_dead))
    _assert_mask_matches_accept(compiled_dead, ti, ["", "a", "a" * 18, "a" * 19])


def test_lookahead_nested_sequence_and_dynamic_compilation_parity():
    """Verify lookahead assertions, nested repeats, sequences, and dynamic compilation parity."""
    from xgrammar.testing import GrammarFunctor

    ti = _make_ti()
    compiler = xgr.GrammarCompiler(ti, cache_enabled=False)

    for ebnf_la, prefixes in [
        (
            'root ::= "x" r [b-z]{1, 20}\nr ::= "a" (=[b-z]{1, 20})',
            ["", "x", "xa", "xab", "xa" + "b" * 19, "xa" + "b" * 20],
        ),
        (
            'root ::= "x" r [b-z]{1, 20} | "x" s\nr ::= "a" (=[b-z]{1, 20})\ns ::= [b-z]{1, 20}',
            ["", "x", "xa", "xab", "xa" + "b" * 19, "x" + "b" * 19],
        ),
    ]:
        g_la = xgr.Grammar.from_ebnf(ebnf_la)
        opt_str = str(GrammarFunctor.grammar_optimizer(g_la))
        la_lines = [line for line in opt_str.splitlines() if "(=" in line]
        assert la_lines and all("{" not in line.split("(=", 1)[1] for line in la_lines), opt_str
        assert "{1, 20}" in opt_str, opt_str
        compiled_la = compiler.compile_grammar(g_la)
        _assert_mask_matches_accept(compiled_la, ti, prefixes)

    ebnf_nested = "root ::= b{1, 5}\nb ::= [a-z]{2, 20}"
    compiled_nested = compiler.compile_grammar(xgr.Grammar.from_ebnf(ebnf_nested))
    m_short = xgr.GrammarMatcher(compiled_nested, terminate_without_stop_token=True)
    assert m_short.accept_string("a")
    assert not m_short.is_terminated(), "length 1 must not terminate ([a-z]{2,20}){1,5}"
    for ok_s in ["aa", "a" * 20, "a" * 100]:
        m_ok = xgr.GrammarMatcher(compiled_nested, terminate_without_stop_token=True)
        assert m_ok.accept_string(ok_s) and m_ok.is_terminated()
    m_over = xgr.GrammarMatcher(compiled_nested, terminate_without_stop_token=True)
    assert not m_over.accept_string("a" * 101)
    _assert_mask_matches_accept(
        compiled_nested, ti, ["", "a", "aa", "a" * 19, "a" * 20, "a" * 99, "a" * 100]
    )

    ebnf_seq = 'root ::= [a-z]* ([b-z]{2, 20}) "!"'
    compiled_seq = compiler.compile_grammar(xgr.Grammar.from_ebnf(ebnf_seq))
    _assert_mask_matches_accept(compiled_seq, ti, ["", "a", "ab", "ab" + "b" * 18, "ab" + "b" * 19])

    dyn_compiler = xgr.GrammarCompiler(ti, cache_enabled=False, enable_dynamic_compilation=True)
    schema_20 = {
        "type": "object",
        "properties": {"x": {"type": "string", "minLength": 2, "maxLength": 20}},
        "required": ["x"],
        "additionalProperties": False,
    }
    compiled_dyn = dyn_compiler.compile_structural_tag(_qwen_xml_tag(schema_20))
    p = "<tool_call>\n<function=f>\n<parameter=x>\n"
    _assert_mask_matches_accept(compiled_dyn, ti, [p, p + "a", p + "a" * 19, p + "a" * 20])
    restored = xgr.CompiledGrammar.deserialize_json(compiled_dyn.serialize_json(), ti)
    _assert_mask_matches_accept(restored, ti, [p, p + "a" * 19, p + "a" * 20])
