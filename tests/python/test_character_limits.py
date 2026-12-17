"""The max_chars rule option."""

from typing import List

import xgrammar as xgr
from xgrammar.testing import _get_masked_tokens_from_bitmask


def _vocab() -> List[bytes]:
    texts = [
        "ab",
        "abc",
        "ab<",
        "<a",
        "<<",
        "a>b",
        "</s>x",
        "先",
        "先a",
        "a先<",
        "😀",
        "😀<b",
        "yy",
        "x.",
        "y.",
    ]
    tokens = {bytes([byte]) for byte in range(256)} | {text.encode() for text in texts}
    tokens |= {"先".encode()[:2], "先".encode()[1:], "a先".encode()[:3], "😀".encode()[2:] + b"<"}
    return sorted(tokens) + [b"</s>"]


VOCAB = _vocab()
TOKENIZER_INFO = xgr.TokenizerInfo(
    VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[len(VOCAB) - 1]
)


def _compile_ebnf(ebnf: str) -> xgr.CompiledGrammar:
    grammar = xgr.Grammar.from_ebnf(ebnf)
    assert str(xgr.Grammar.from_ebnf(str(grammar))) == str(grammar)
    return xgr.GrammarCompiler(TOKENIZER_INFO, max_threads=1).compile_grammar(grammar)


def _accepts(compiled: xgr.CompiledGrammar, text: str) -> bool:
    matcher = xgr.GrammarMatcher(compiled)
    return matcher.accept_string(text) and matcher.is_completed()


def _check_mask(matcher: xgr.GrammarMatcher) -> set:
    """The mask must allow exactly the tokens that the matcher accepts. Returns the token ids."""
    bitmask = xgr.allocate_token_bitmask(1, len(VOCAB))
    matcher.fill_next_token_bitmask(bitmask)
    masked = set(_get_masked_tokens_from_bitmask(bitmask, len(VOCAB)))
    allowed = set(range(len(VOCAB))) - masked
    accepted = {i for i in range(len(VOCAB)) if matcher.fork().accept_token(i)}
    assert {VOCAB[i] for i in allowed ^ accepted} == set()
    return allowed


def test_budgets_that_share_a_body():
    # Both occurrences of t start at the same position, under different budgets.
    compiled = _compile_ebnf(
        'root ::= a "<" | b ">"\na[max_chars=2] ::= t\nb[max_chars=4] ::= t\nt ::= "" | [^<>] t\n'
    )
    for length in range(6):
        assert _accepts(compiled, "a" * length + "<") == (length <= 2), length
        assert _accepts(compiled, "a" * length + ">") == (length <= 4), length


def test_budget_ends_inside_a_split_character():
    body = 'TagDispatch(loop_after_dispatch=false, excludes=("<"))'
    compiled = _compile_ebnf(f'root ::= a "<"\na[max_chars=2] ::= {body}\n')
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string("a")
    # The second and last character is split among tokens.
    assert matcher.accept_token(VOCAB.index("先".encode()[:1]))
    before = _check_mask(matcher)
    for token in (b"<", "先".encode()[1:]):
        assert VOCAB.index(token) in before
        assert matcher.accept_token(VOCAB.index(token))
        matcher.rollback(1)
        assert _check_mask(matcher) == before
    assert matcher.accept_token(VOCAB.index("先".encode()[1:]))
    assert {VOCAB[i] for i in _check_mask(matcher)} == {b"<"}  # The budget is used up.
