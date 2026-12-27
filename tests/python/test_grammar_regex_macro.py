"""Tests the Regex(...) macro of the grammar parser, printer and matcher."""

import json
import sys
from typing import List, Optional

import pytest

import xgrammar as xgr
from xgrammar.testing import (
    _ebnf_to_grammar_no_normalization,
    _is_grammar_accept_string,
    _regex_to_ebnf,
)


def test_regex_macro_parse_and_print():
    before = 'root ::= Regex("[0-9]{5}")'
    expected = 'root ::= ((Regex("[0-9]{5}")))\n'
    grammar = _ebnf_to_grammar_no_normalization(before)
    assert str(grammar) == expected
    # The printed form can be parsed again.
    assert str(xgr.Grammar.from_ebnf(str(grammar))) == 'root ::= Regex("[0-9]{5}")\n'


def test_regex_macro_parse_and_print_json_string():
    before = r'root ::= Regex("\\S+", json_string=true)'
    expected = 'root ::= ((Regex("\\\\S+", json_string=true)))\n'
    grammar = _ebnf_to_grammar_no_normalization(before)
    assert str(grammar) == expected
    assert (
        str(xgr.Grammar.from_ebnf(str(grammar))) == 'root ::= Regex("\\\\S+", json_string=true)\n'
    )

    # json_string=false is the default and is not printed.
    before = r'root ::= Regex("\\S+", json_string=false)'
    expected = 'root ::= ((Regex("\\\\S+")))\n'
    grammar = _ebnf_to_grammar_no_normalization(before)
    assert str(grammar) == expected


def test_regex_macro_normalization():
    # A regex is kept as the direct body of a rule.
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("[0-9]{5}")')
    assert str(grammar) == 'root ::= Regex("[0-9]{5}")\n'

    # A regex inside a sequence is extracted into a new rule.
    grammar = xgr.Grammar.from_ebnf('root ::= "x" Regex("[0-9]+") "y"')
    assert str(grammar) == 'root ::= (("x" root_1 "y"))\nroot_1 ::= Regex("[0-9]+")\n'


ebnf_str__input_str__accepted__test_regex_macro_accept_string = [
    # Literals and classes
    ('root ::= Regex("abc")', "abc", True),
    ('root ::= Regex("abc")', "ab", False),
    ('root ::= Regex("abc")', "abcd", False),
    ('root ::= Regex("[0-9]{5}")', "12345", True),
    ('root ::= Regex("[0-9]{5}")', "1234", False),
    ('root ::= Regex("[0-9]{5}")', "123456", False),
    ('root ::= Regex("[a-f]{2,3}")', "ab", True),
    ('root ::= Regex("[a-f]{2,3}")', "abc", True),
    ('root ::= Regex("[a-f]{2,3}")', "a", False),
    ('root ::= Regex("[a-f]{2,3}")', "abcd", False),
    ('root ::= Regex("[0-9]{2,}")', "123456", True),
    ('root ::= Regex("[0-9]{2,}")', "1", False),
    ('root ::= Regex("[^a-z]")', "A", True),
    ('root ::= Regex("[^a-z]")', "a", False),
    # Anchors are allowed and ignored
    ('root ::= Regex("^[0-9]+$")', "123", True),
    ('root ::= Regex("^[0-9]+$")', "a", False),
    # Union and grouping
    ('root ::= Regex("a|bc|def")', "a", True),
    ('root ::= Regex("a|bc|def")', "bc", True),
    ('root ::= Regex("a|bc|def")', "def", True),
    ('root ::= Regex("a|bc|def")', "b", False),
    ('root ::= Regex("(a|b)(c|d)")', "ac", True),
    ('root ::= Regex("(a|b)(c|d)")', "bd", True),
    ('root ::= Regex("(a|b)(c|d)")', "ab", False),
    # Repetition operators
    ('root ::= Regex("a+b*c?")', "a", True),
    ('root ::= Regex("a+b*c?")', "aabbc", True),
    ('root ::= Regex("a+b*c?")', "bc", False),
    ('root ::= Regex("a*")', "", True),
    ('root ::= Regex("a*")', "aaa", True),
    ('root ::= Regex("a*")', "b", False),
    # The accepting state of (ab)+ has a single epsilon edge back to the start state; the
    # simplification passes must not make the start state accepting.
    ('root ::= Regex("(ab)+")', "", False),
    ('root ::= Regex("(ab)+")', "a", False),
    ('root ::= Regex("(ab)+")', "ab", True),
    ('root ::= Regex("(ab)+")', "abab", True),
    # Escapes
    ('root ::= Regex("\\\\d+\\\\.\\\\d+")', "3.14", True),
    ('root ::= Regex("\\\\d+\\\\.\\\\d+")', "3.", False),
    ('root ::= Regex("\\\\w+")', "a_1", True),
    ('root ::= Regex("\\\\w+")', "a b", False),
    # . matches any byte, including multi-byte UTF-8 characters
    ('root ::= Regex("a.c")', "abc", True),
    ('root ::= Regex("a.c")', "a?c", True),
    ('root ::= Regex(".+")', "你好", True),
    # Regex used in a sequence and in choices
    ('root ::= "x" Regex("[0-9]+") "y"', "x123y", True),
    ('root ::= "x" Regex("[0-9]+") "y"', "xy", False),
    ('root ::= Regex("[0-9]+") | "abc"', "123", True),
    ('root ::= Regex("[0-9]+") | "abc"', "abc", True),
    ('root ::= Regex("[0-9]+") | "abc"', "abd", False),
]


@pytest.mark.parametrize(
    "ebnf_str, input_str, accepted", ebnf_str__input_str__accepted__test_regex_macro_accept_string
)
def test_regex_macro_accept_string(ebnf_str: str, input_str: str, accepted: bool):
    grammar = xgr.Grammar.from_ebnf(ebnf_str)
    assert _is_grammar_accept_string(grammar, input_str) == accepted


ebnf_str__input_str__accepted__test_regex_macro_json_string = [
    # json_string=true excludes '"', '\' and the control characters from every character
    # match, so the regex cannot produce an unescaped quote inside a JSON string literal.
    (r'root ::= Regex("\\S+", json_string=true)', "abc", True),
    (r'root ::= Regex("\\S+", json_string=true)', "a.b!c", True),
    (r'root ::= Regex("\\S+", json_string=true)', 'a"b', False),
    (r'root ::= Regex("\\S+", json_string=true)', "a\\b", False),
    (r'root ::= Regex("\\S+", json_string=true)', "a b", False),
    (r'root ::= Regex(".+", json_string=true)', "ab", True),
    (r'root ::= Regex(".+", json_string=true)', "a\tb", False),
    (r'root ::= Regex(".+", json_string=true)', "a\nb", False),
    (r'root ::= Regex(".+", json_string=true)', "你好", True),
    # Without the flag, the quote, backslash and control characters are accepted.
    (r'root ::= Regex("\\S+")', 'a"b', True),
    (r'root ::= Regex("\\S+")', "a\\b", True),
    (r'root ::= Regex(".+")', "a\tb", True),
]


@pytest.mark.parametrize(
    "ebnf_str, input_str, accepted", ebnf_str__input_str__accepted__test_regex_macro_json_string
)
def test_regex_macro_json_string(ebnf_str: str, input_str: str, accepted: bool):
    grammar = xgr.Grammar.from_ebnf(ebnf_str)
    assert _is_grammar_accept_string(grammar, input_str) == accepted


ebnf_str__input_str__accepted__test_regex_macro_engine_features = [
    # A leading (?i) makes the match ASCII case-insensitive.
    ('root ::= Regex("(?i)abc")', "aBc", True),
    ('root ::= Regex("(?i)abc")', "ABC", True),
    ('root ::= Regex("(?i)abc")', "abd", False),
    ('root ::= Regex("(?i)[a-d]+")', "AbCd", True),
    ('root ::= Regex("(?i)[a-d]+")', "e", False),
    ('root ::= Regex("(?i)[a-d]+")', "E", False),
    ('root ::= Regex("(?i)[^k]")', "a", True),
    ('root ::= Regex("(?i)[^k]")', "k", False),
    ('root ::= Regex("(?i)[^k]")', "K", False),
    # Only ASCII letters are folded; non-ASCII characters match literally.
    ('root ::= Regex("(?i)Σ")', "Σ", True),
    ('root ::= Regex("(?i)Σ")', "σ", False),
    # \xHH, \uHHHH and \u{...} escapes, standalone and inside classes.
    (r'root ::= Regex("\\x41\\u0042\\u{43}")', "ABC", True),
    (r'root ::= Regex("\\x41\\u0042\\u{43}")', "ABD", False),
    (r'root ::= Regex("\\u{1F600}")', "😀", True),
    (r'root ::= Regex("\\u{1F600}")', "😁", False),
    (r'root ::= Regex("[\\u0041-\\u0043]+")', "ABC", True),
    (r'root ::= Regex("[\\u0041-\\u0043]+")', "D", False),
    # Escapes are folded under (?i) as well.
    (r'root ::= Regex("(?i)\\x41")', "a", True),
    (r'root ::= Regex("(?i)\\x41")', "A", True),
    (r'root ::= Regex("(?i)\\x41")', "b", False),
    # \cA is the control character U+0001.
    (r'root ::= Regex("x\\cAy")', "x\x01y", True),
    (r'root ::= Regex("x\\cAy")', "xy", False),
    # \s is the ECMAScript whitespace class: ASCII whitespace plus every other WhiteSpace and
    # LineTerminator code point (U+00A0, U+1680, U+2000-U+200A, U+2028, U+2029, U+202F, U+205F,
    # U+3000, U+FEFF).
    (r'root ::= Regex("a\\sb")', "a b", True),
    (r'root ::= Regex("a\\sb")', "a\tb", True),
    (r'root ::= Regex("a\\sb")', "a\u00a0b", True),
    (r'root ::= Regex("a\\sb")', "a\u1680b", True),
    (r'root ::= Regex("a\\sb")', "a\u2003b", True),
    (r'root ::= Regex("a\\sb")', "a\u2028b", True),
    (r'root ::= Regex("a\\sb")', "a\u202fb", True),
    (r'root ::= Regex("a\\sb")', "a\u3000b", True),
    (r'root ::= Regex("a\\sb")', "a\ufeffb", True),
    (r'root ::= Regex("a\\sb")', "a\x00b", False),
    (r'root ::= Regex("a\\sb")', "a\x01b", False),
    (r'root ::= Regex("a\\sb")', "a\x85b", False),  # NEL is not WhiteSpace
    (r'root ::= Regex("a\\sb")', "a\u200bb", False),  # ZWSP is not WhiteSpace
    # \S is the codepoint-domain complement.
    (r'root ::= Regex("\\S")', "好", True),
    (r'root ::= Regex("\\S")', "\x00", True),
    (r'root ::= Regex("\\S")', "\u200b", True),
    (r'root ::= Regex("\\S")', " ", False),
    (r'root ::= Regex("\\S")', "\u00a0", False),
    (r'root ::= Regex("\\S")', "\u3000", False),
    # A quantifier after a multi-byte character applies to the whole codepoint.
    ('root ::= Regex("好*")', "", True),
    ('root ::= Regex("好*")', "好好", True),
    ('root ::= Regex("好*")', "\xbd", False),
    # Lookahead assertions are ignored (treated as the empty string).
    ('root ::= Regex("a(?=b)c")', "ac", True),
    ('root ::= Regex("a(?=b)c")', "abc", False),
    ('root ::= Regex("a(?!b)c")', "ac", True),
    # Named groups compile like plain groups; the name is ignored.
    ('root ::= Regex("(?<name>ab)+")', "abab", True),
    ('root ::= Regex("(?<name>ab)+")', "a", False),
    ('root ::= Regex("(?P<name>ab)c")', "abc", True),
    # Non-greedy quantifiers accept the same language as their greedy counterparts.
    ('root ::= Regex("a+?b")', "aab", True),
    ('root ::= Regex("a+?b")', "b", False),
    # Empty alternatives match the empty string.
    ('root ::= Regex("(a|)b")', "b", True),
    ('root ::= Regex("(a|)b")', "ab", True),
    ('root ::= Regex("a|")', "", True),
    ('root ::= Regex("a|")', "a", True),
]


@pytest.mark.parametrize(
    "ebnf_str, input_str, accepted", ebnf_str__input_str__accepted__test_regex_macro_engine_features
)
def test_regex_macro_engine_features(ebnf_str: str, input_str: str, accepted: bool):
    grammar = xgr.Grammar.from_ebnf(ebnf_str)
    assert _is_grammar_accept_string(grammar, input_str) == accepted


ebnf_str__input_str__accepted__test_regex_macro_flags = [
    # The i flag folds ASCII letters, like the Lark /.../i literal.
    ('root ::= Regex("abc", flags="i")', "aBc", True),
    ('root ::= Regex("abc", flags="i")', "ABC", True),
    ('root ::= Regex("abc", flags="i")', "abd", False),
    ('root ::= Regex("[a-d]+", flags="i")', "AbCd", True),
    ('root ::= Regex("[a-d]+", flags="i")', "E", False),
    # Only ASCII letters are folded.
    ('root ::= Regex("Σ", flags="i")', "Σ", True),
    ('root ::= Regex("Σ", flags="i")', "σ", False),
    # With the flags argument, '.' follows the standard semantics: no newline unless 's'.
    ('root ::= Regex("a.b", flags="")', "acb", True),
    ('root ::= Regex("a.b", flags="")', "a\nb", False),
    ('root ::= Regex("a.b", flags="s")', "a\nb", True),
    ('root ::= Regex("a.b", flags="is")', "A\nB", True),
    ('root ::= Regex("a.b", flags="i")', "A\nB", False),
    # 'u' is accepted as a no-op: patterns always use Unicode codepoint semantics.
    ('root ::= Regex("a.b", flags="u")', "a😀b", True),
    ('root ::= Regex("a.b", flags="u")', "a\nb", False),
    # Without the flags argument the pattern is used verbatim: '.' matches every codepoint.
    ('root ::= Regex("a.b")', "a\nb", True),
    # An escaped dot or a dot inside a character class is not rewritten.
    (r'root ::= Regex("a\\.b", flags="")', "a.b", True),
    (r'root ::= Regex("a\\.b", flags="")', "acb", False),
    ('root ::= Regex("a[.]b", flags="")', "a.b", True),
    ('root ::= Regex("a[.]b", flags="")', "acb", False),
    # An inline (?i) prefix combined with flags="i" is not applied twice.
    ('root ::= Regex("(?i)abc", flags="i")', "ABC", True),
    ('root ::= Regex("(?i)abc", flags="i")', "abd", False),
]


@pytest.mark.parametrize(
    "ebnf_str, input_str, accepted", ebnf_str__input_str__accepted__test_regex_macro_flags
)
def test_regex_macro_flags(ebnf_str: str, input_str: str, accepted: bool):
    grammar = xgr.Grammar.from_ebnf(ebnf_str)
    assert _is_grammar_accept_string(grammar, input_str) == accepted


def test_regex_macro_flags_json_string():
    # flags combines with json_string: the folded letters match, but the JSON-forbidden
    # characters stay excluded.
    grammar = xgr.Grammar.from_ebnf(r'root ::= Regex("a[b-d]+", flags="i", json_string=true)')
    assert _is_grammar_accept_string(grammar, "ABC")
    assert not _is_grammar_accept_string(grammar, "AE")

    grammar = xgr.Grammar.from_ebnf(r'root ::= Regex(".+", flags="i", json_string=true)')
    assert _is_grammar_accept_string(grammar, "AbC")
    assert not _is_grammar_accept_string(grammar, 'a"b')


def test_regex_macro_flags_print_round_trip():
    # The flags are folded into the stored pattern, which survives printing and re-parsing.
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("a.b", flags="is")')
    restored = xgr.Grammar.from_ebnf(str(grammar))
    assert _is_grammar_accept_string(restored, "A\nB")
    assert not _is_grammar_accept_string(restored, "ab")

    grammar = xgr.Grammar.from_ebnf('root ::= Regex("a.b", flags="")')
    restored = xgr.Grammar.from_ebnf(str(grammar))
    assert _is_grammar_accept_string(restored, "acb")
    assert not _is_grammar_accept_string(restored, "a\nb")


def test_regex_macro_case_insensitive_print_round_trip():
    # The (?i) prefix survives printing (the '?' is escaped) and re-parsing.
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("(?i)abc")')
    restored = xgr.Grammar.from_ebnf(str(grammar))
    assert _is_grammar_accept_string(restored, "ABC")
    assert not _is_grammar_accept_string(restored, "abd")


def test_regex_macro_case_insensitive_json_string():
    # (?i) combines with json_string: the folded letters match, but the JSON-forbidden
    # characters stay excluded.
    grammar = xgr.Grammar.from_ebnf(r'root ::= Regex("(?i).+", json_string=true)')
    assert _is_grammar_accept_string(grammar, "AbC")
    assert not _is_grammar_accept_string(grammar, 'a"b')
    assert not _is_grammar_accept_string(grammar, "a\\b")

    grammar = xgr.Grammar.from_ebnf(r'root ::= Regex("(?i)a[b-d]+", json_string=true)')
    assert _is_grammar_accept_string(grammar, "ABC")
    assert not _is_grammar_accept_string(grammar, "AE")


def test_regex_macro_large_repetition_subrule():
    # Physically unrolling this repetition would exceed the FSM state limit, so this only
    # compiles if the repetition becomes a grammar-level repeat subrule.
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("(ab){2,50000}c")')
    assert _is_grammar_accept_string(grammar, "ab" * 2 + "c")
    assert _is_grammar_accept_string(grammar, "ab" * 1000 + "c")
    assert not _is_grammar_accept_string(grammar, "abc")
    assert not _is_grammar_accept_string(grammar, "c")
    assert not _is_grammar_accept_string(grammar, "ab" * 2)

    # {n,} compiles the mandatory part as a repeat edge followed by a starred rule reference.
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("(ab){200,}c")')
    assert _is_grammar_accept_string(grammar, "ab" * 200 + "c")
    assert _is_grammar_accept_string(grammar, "ab" * 321 + "c")
    assert not _is_grammar_accept_string(grammar, "ab" * 199 + "c")

    # A nullable repeated atom relaxes the lower bound to zero.
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("(a?){2,300}b")')
    assert _is_grammar_accept_string(grammar, "b")
    assert _is_grammar_accept_string(grammar, "a" * 300 + "b")
    assert not _is_grammar_accept_string(grammar, "a" * 301 + "b")

    # Case-insensitive large repetition through the (?i) prefix.
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("(?i)(ab){2,50000}c")')
    assert _is_grammar_accept_string(grammar, "aBAb" * 100 + "C")
    assert not _is_grammar_accept_string(grammar, "aBc")


def test_regex_macro_large_repetition_nullable_rule():
    # The allow-empty analysis must handle large repetitions without building their FSM.
    grammar = xgr.Grammar.from_ebnf('root ::= r "z"\nr ::= Regex("(ab){0,50000}")')
    assert _is_grammar_accept_string(grammar, "z")
    assert _is_grammar_accept_string(grammar, "ababz")
    assert not _is_grammar_accept_string(grammar, "ab")

    grammar = xgr.Grammar.from_ebnf('root ::= r "z"\nr ::= Regex("(ab){2,50000}")')
    assert not _is_grammar_accept_string(grammar, "z")
    assert _is_grammar_accept_string(grammar, "ababz")


def test_regex_macro_large_repetition_serialization_roundtrip():
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("(?i)(ab){2,50000}c")')
    roundtrip = xgr.Grammar.deserialize_json(grammar.serialize_json())
    assert str(roundtrip) == str(grammar)
    assert _is_grammar_accept_string(roundtrip, "abABc")
    assert not _is_grammar_accept_string(roundtrip, "abc")


ebnf_str__expected_error__test_regex_macro_unsupported_features = [
    (r'root ::= Regex("a\\b")', "Word boundary assertion"),
    (r'root ::= Regex("a\\B")', "Word boundary assertion"),
    (r'root ::= Regex("\\p{L}")', "Unicode property escape"),
    (r'root ::= Regex("(a)\\1")', "Backreference"),
    (r'root ::= Regex("(?<name>a)\\k<name>")', "Backreference"),
    ('root ::= Regex("(?<=a)b")', "Lookbehind assertion"),
    ('root ::= Regex("[]")', "Empty character class"),
    ('root ::= Regex("[^]")', "Empty character class"),
    (r'root ::= Regex("\\uZZ")', "must be followed by four hexadecimal digits"),
    (r'root ::= Regex("\\x4")', "must be followed by two hexadecimal digits"),
    (r'root ::= Regex("\\u{110000}")', "beyond the Unicode range"),
]


@pytest.mark.parametrize(
    "ebnf_str, expected_error", ebnf_str__expected_error__test_regex_macro_unsupported_features
)
def test_regex_macro_unsupported_features(ebnf_str: str, expected_error: str):
    # The pattern is only compiled when the grammar automaton is built, so the error is
    # raised on first use.
    grammar = xgr.Grammar.from_ebnf(ebnf_str)
    with pytest.raises(RuntimeError, match=expected_error):
        _is_grammar_accept_string(grammar, "a")


def test_regex_macro_nullable_rule():
    # The allow-empty analysis must detect that the regex rule accepts the empty string.
    grammar = xgr.Grammar.from_ebnf('root ::= r "z"\nr ::= Regex("a*")')
    assert _is_grammar_accept_string(grammar, "z")
    assert _is_grammar_accept_string(grammar, "aaz")
    assert not _is_grammar_accept_string(grammar, "a")

    grammar = xgr.Grammar.from_ebnf('root ::= r "z"\nr ::= Regex("a+")')
    assert not _is_grammar_accept_string(grammar, "z")
    assert _is_grammar_accept_string(grammar, "az")


def test_regex_macro_serialization_roundtrip():
    for ebnf_str in ['root ::= Regex("[0-9]{5}")', r'root ::= Regex("\\S+", json_string=true)']:
        grammar = xgr.Grammar.from_ebnf(ebnf_str)
        roundtrip = xgr.Grammar.deserialize_json(grammar.serialize_json())
        assert str(roundtrip) == str(grammar)

    # The json_string flag keeps its effect after the round trip.
    grammar = xgr.Grammar.from_ebnf(r'root ::= Regex("\\S+", json_string=true)')
    roundtrip = xgr.Grammar.deserialize_json(grammar.serialize_json())
    assert _is_grammar_accept_string(roundtrip, "abc")
    assert not _is_grammar_accept_string(roundtrip, 'a"b')


ebnf_str__expected_error_regex__test_regex_macro_parser_errors = [
    ("root ::= Regex()", "Regex expects exactly one string argument"),
    ('root ::= Regex("a", "b")', "Regex expects exactly one string argument"),
    ("root ::= Regex(abc)", "Regex pattern must be a string literal"),
    ('root ::= Regex("a", foo=true)', "Regex does not support the named argument foo"),
    ('root ::= Regex("a", json_string="yes")', "json_string must be a boolean"),
    ('root ::= Regex("a", json_string=1)', "json_string must be a boolean"),
    ('root ::= Regex("a", flags=true)', "flags must be a string"),
    ('root ::= Regex("a", flags="m")', "regular-expression flag 'm' is not supported"),
    ('root ::= Regex("a", flags="l")', "regular-expression flag 'l' is not supported"),
]


@pytest.mark.parametrize(
    "ebnf_str, expected_error_regex", ebnf_str__expected_error_regex__test_regex_macro_parser_errors
)
def test_regex_macro_parser_errors(ebnf_str: str, expected_error_regex: Optional[str]):
    with pytest.raises(RuntimeError, match=expected_error_regex):
        _ebnf_to_grammar_no_normalization(ebnf_str)


def test_regex_macro_invalid_pattern():
    # The pattern is only compiled when the grammar automaton is built.
    grammar = xgr.Grammar.from_ebnf('root ::= Regex("+a")')
    with pytest.raises(RuntimeError, match="Failed to build the automaton for rule root"):
        _is_grammar_accept_string(grammar, "a")


def test_json_schema_pattern_uses_regex_macro():
    schema = json.dumps({"type": "string", "pattern": "^\\S+$"})
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)
    assert 'Regex("^\\\\S+$", json_string=true)' in str(grammar)
    assert _is_grammar_accept_string(grammar, '"abc"')
    assert _is_grammar_accept_string(grammar, '"a.b!c"')
    # An unescaped quote or backslash inside the string would be invalid JSON.
    assert not _is_grammar_accept_string(grammar, '"""')
    assert not _is_grammar_accept_string(grammar, '"a"b"')
    assert not _is_grammar_accept_string(grammar, '"a\\b"')
    assert not _is_grammar_accept_string(grammar, '"a b"')
    assert not _is_grammar_accept_string(grammar, '""')


def test_json_schema_pattern_repetition():
    # End-to-end check of the simplification passes on the compiled pattern automaton.
    schema = json.dumps({"type": "string", "pattern": "^(ab)+$"})
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)
    assert 'Regex("^(ab)+$", json_string=true)' in str(grammar)
    assert _is_grammar_accept_string(grammar, '"abab"')
    assert not _is_grammar_accept_string(grammar, '""')
    assert not _is_grammar_accept_string(grammar, '"a"')


def test_json_schema_pattern_fallback_to_cfg():
    # A pattern that requires a literal quote cannot be matched inside a JSON string body,
    # so the conversion falls back to the CFG expansion of the regex.
    schema = json.dumps({"type": "string", "pattern": '^a"b$'})
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)
    assert "Regex(" not in str(grammar)

    # A pattern with non-printable-ASCII characters also falls back to the CFG expansion.
    schema = json.dumps({"type": "string", "pattern": "^[一-龥]+$"})
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)
    assert "Regex(" not in str(grammar)
    assert _is_grammar_accept_string(grammar, '"你好"')
    assert not _is_grammar_accept_string(grammar, '"ab"')


@pytest.mark.parametrize(
    "pattern, accepted, rejected",
    [
        (
            "^[a-z]{100000}$",
            ['"' + "a" * 100000 + '"'],
            ['"' + "a" * 99999 + '"', '"' + "a" * 100001 + '"', '"1"'],
        ),
        ("^(ab){100000}$", ['"' + "ab" * 100000 + '"'], ['"' + "ab" * 99999 + '"', '"a"']),
        (
            "^[a-z]{100000,}$",
            ['"' + "a" * 100000 + '"', '"' + "a" * 100003 + '"'],
            ['"' + "a" * 99999 + '"'],
        ),
        ("^([a-z]{200}){200}$", ['"' + "a" * 40000 + '"'], ['"' + "a" * 39999 + '"']),
        (
            "^.{100000}$",
            ['"' + "a" * 100000 + '"'],
            ['"' + "a" * 99999 + '""', '"' + "a" * 99999 + '\\"'],
        ),
    ],
)
def test_json_schema_pattern_large_repeat_uses_regex_macro(
    pattern: str, accepted: List[str], rejected: List[str]
) -> None:
    schema = json.dumps({"type": "string", "pattern": pattern})

    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)

    assert f'Regex("{pattern}", json_string=true)' in str(grammar)
    for instance in accepted:
        assert _is_grammar_accept_string(grammar, instance), f"should accept {instance[:20]}"
    for instance in rejected:
        assert not _is_grammar_accept_string(grammar, instance), f"should reject {instance[:20]}"


@pytest.mark.parametrize(
    "pattern, prefixes",
    [
        (
            "^[a-z]{100000}$",
            [
                "",
                '"',
                '"a',
                '"aaa',
                '"' + "a" * 99999,
                '"' + "a" * 100000,
                '"' + "a" * 100000 + '"',
                '"1',
                '""',
            ],
        ),
        (
            "^(ab){2,100000}c$",
            [
                "",
                '"',
                '"a',
                '"ab',
                '"aba',
                '"abab',
                '"ababc',
                '"ababc"',
                '"' + "ab" * 1000 + "c",
                '"' + "ab" * 1000 + 'c"',
                '"ac',
            ],
        ),
    ],
)
def test_json_schema_pattern_large_repeat_matches_cfg_token_masks(
    pattern: str, prefixes: List[str]
) -> None:
    vocab = [bytes([b]) for b in range(256)] + [
        b"aa",
        b"aaa",
        b"ab",
        b"abab",
        b'a"',
        b'"a',
        b'c"',
        b"123",
    ]
    tokenizer_info = xgr.TokenizerInfo(vocab)
    compiler = xgr.GrammarCompiler(tokenizer_info, cache_enabled=False)
    schema = json.dumps({"type": "string", "pattern": pattern})
    cfg_body = _regex_to_ebnf(pattern, with_rule_name=False)
    cfg_grammar = xgr.Grammar.from_ebnf(f'root ::= "\\"" ({cfg_body}) "\\""')

    fsm_grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)
    fsm_compiled = compiler.compile_grammar(fsm_grammar)
    cfg_compiled = compiler.compile_grammar(cfg_grammar)

    assert f'Regex("{pattern}", json_string=true)' in str(fsm_grammar)
    for prefix in prefixes:
        fsm_matcher = xgr.GrammarMatcher(fsm_compiled)
        cfg_matcher = xgr.GrammarMatcher(cfg_compiled)
        fsm_ok = fsm_matcher.accept_string(prefix) if prefix else True
        cfg_ok = cfg_matcher.accept_string(prefix) if prefix else True
        assert fsm_ok == cfg_ok, f"accept mismatch on prefix len={len(prefix)}"
        if fsm_ok:
            assert fsm_matcher.is_terminated() == cfg_matcher.is_terminated()
            fsm_mask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)
            cfg_mask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)
            fsm_matcher.fill_next_token_bitmask(fsm_mask)
            cfg_matcher.fill_next_token_bitmask(cfg_mask)
            assert fsm_mask.tolist() == cfg_mask.tolist(), f"mask mismatch on len={len(prefix)}"
        else:
            assert not cfg_ok


@pytest.mark.parametrize(
    "pattern, expect_regex, accepted, rejected",
    [
        ('^"{100000}$', False, [], []),
        ("^\\\\{100000}$", False, [], []),
        ('^(a"){100000}$', False, [], []),
        ('^"{200,}$', False, [], []),
        ('^("{200}){200}$', False, [], []),
        ('^a{100000}"$', False, [], []),
        ('^"{0,100000}$', True, ['""'], ['"""', '"a"']),
        ('^("{100000}|a)$', True, ['"a"'], ['""', '"b"']),
        ('^("{100000})?$', True, ['""'], ['"""', '"a"']),
        ('^((a|"){100000})$', True, ['"' + "a" * 100000 + '"'], ['"' + "a" * 99999 + '""']),
    ],
)
def test_json_schema_pattern_large_repeat_checks_referenced_rule_productivity(
    pattern: str, expect_regex: bool, accepted: List[str], rejected: List[str]
) -> None:
    schema = json.dumps({"type": "string", "pattern": pattern})

    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)

    uses_regex = "Regex(" in str(grammar)
    assert uses_regex is expect_regex, f"unexpected uses_regex={uses_regex} for {pattern}"
    for instance in accepted:
        assert _is_grammar_accept_string(grammar, instance)
    for instance in rejected:
        assert not _is_grammar_accept_string(grammar, instance)


def test_json_schema_pattern_medium_large_repeat_preflight_avoids_unrolling() -> None:
    repeat_count = 8000
    pattern = f"^[a-z]{{{repeat_count}}}$"
    schema = json.dumps({"type": "string", "pattern": pattern})

    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)

    assert f'Regex("{pattern}", json_string=true)' in str(grammar)
    assert _is_grammar_accept_string(grammar, '"' + "a" * repeat_count + '"')
    assert not _is_grammar_accept_string(grammar, '"' + "a" * (repeat_count - 1) + '"')


def test_json_schema_pattern_properties():
    schema = json.dumps({"type": "object", "patternProperties": {"^[a-z]+$": {"type": "integer"}}})
    grammar = xgr.Grammar.from_json_schema(schema, any_whitespace=False)
    assert "json_string=true" in str(grammar)
    assert _is_grammar_accept_string(grammar, '{"ab": 1}')
    assert not _is_grammar_accept_string(grammar, '{"AB": 1}')


if __name__ == "__main__":
    pytest.main(sys.argv)
