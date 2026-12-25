"""CPU-only scalar matcher contract using a literal and an in-memory vocabulary."""

import pytest
import torch

import xgrammar as xgr
from xgrammar.matcher import MatcherWorkExhausted


@pytest.fixture(scope="module")
def compiled():
    vocab = xgr.TokenizerInfo(["o", "k", "ok", "z", "<eos>"], stop_token_ids=[4])
    return xgr.GrammarCompiler(vocab, max_threads=1).compile_grammar('root ::= "ok"')


@pytest.mark.parametrize("operation", ["fill", "accept"])
@pytest.mark.parametrize("limit", [0, 1, 2])
def test_exhaustion_invalidates_only_this_matcher(compiled, operation, limit):
    m = xgr.GrammarMatcher(compiled)
    other = m.fork()
    mask = torch.zeros((2, 1), dtype=torch.int32)
    with pytest.raises(MatcherWorkExhausted):
        if operation == "fill":
            m.fill_next_token_bitmask_limited(mask, 1, work_limit=limit)
        else:
            m.accept_token_limited(2, work_limit=limit)
    assert mask[0].item() == 0
    with pytest.raises(RuntimeError):
        m.is_terminated()
    with pytest.raises(RuntimeError):
        m.accept_token(2)
    assert other.accept_token(2)
    assert other.is_completed()
    assert xgr.GrammarMatcher(compiled).accept_token_limited(2, work_limit=1000)


def test_valid_mask_rejection_and_rollback(compiled):
    limited, original = xgr.GrammarMatcher(compiled), xgr.GrammarMatcher(compiled)
    for token in [3, 0, 1, 4]:
        mask = torch.zeros((2, 1), dtype=torch.int32)
        expected = original.fill_next_token_bitmask(mask, 0)
        assert limited.fill_next_token_bitmask_limited(mask, 1, work_limit=1000) == expected
        assert torch.equal(mask[0], mask[1])
        assert limited.accept_token_limited(token, work_limit=1000) == original.accept_token(token)
        assert limited.is_completed() == original.is_completed()
    assert limited.is_terminated()
    limited.rollback(1)
    assert limited.accept_token_limited(4, work_limit=1000)


def test_negative_limit_preserves_state(compiled):
    m = xgr.GrammarMatcher(compiled)
    with pytest.raises(ValueError):
        m.accept_token_limited(2, work_limit=-1)
    assert m.accept_token(2)


def test_parser_work_spends_budget_inside_a_multibyte_token(compiled):
    # More than the call entry and both byte visits. State/edge work must count.
    matcher = xgr.GrammarMatcher(compiled)
    with pytest.raises(MatcherWorkExhausted):
        matcher.accept_token_limited(2, work_limit=6)
    with pytest.raises(RuntimeError, match="discarded"):
        matcher.reset()
    with pytest.raises(RuntimeError, match="discarded"):
        xgr.BatchGrammarMatcher.batch_accept_token([matcher], [0])


def test_fresh_allowance_per_call(compiled):
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_token(2)
    # A plain stop token uses only the entry checkpoint.
    for _ in range(2):
        assert matcher.accept_token_limited(4, work_limit=1)
        matcher.rollback(1)
