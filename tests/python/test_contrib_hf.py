import builtins
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


class _TokenSequenceMatcher:
    def __init__(self, grammar):
        self.tokens = grammar.tokens
        self.position = 0

    def accept_token(self, token_id):
        if token_id != self.tokens[self.position]:
            return False
        self.position += 1
        return True

    def is_terminated(self):
        return self.position == len(self.tokens)

    def fill_next_token_bitmask(self, bitmask, index):
        bitmask[index] = 1 << self.tokens[self.position]


def _make_processor(token_sequences, *, vocab_size=4, optimize=0):
    def apply_mask(scores, bitmask, *, indices=None):
        token_bits = 1 << torch.arange(scores.shape[-1])
        rows = slice(None) if indices is None else indices
        scores[rows] = scores[rows].masked_fill((bitmask[rows] & token_bits) == 0, -torch.inf)

    xgr = SimpleNamespace(
        CompiledGrammar=object,
        GrammarMatcher=_TokenSequenceMatcher,
        allocate_token_bitmask=lambda batch, vocab: torch.full((batch, 1), -1, dtype=torch.int32),
        apply_token_bitmask_inplace=apply_mask,
    )

    def import_with_matcher_stub(name, *args):
        return xgr if name == "xgrammar" else builtins.__import__(name, *args)

    # Run the real processor with its native dependencies stubbed.
    path = Path(__file__).resolve().parents[2] / "python" / "xgrammar" / "contrib" / "hf.py"
    namespace = {"__builtins__": {**vars(builtins), "__import__": import_with_matcher_stub}}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec", optimize=optimize), namespace)

    tokenizer_info = SimpleNamespace(vocab_size=vocab_size)
    grammars = [
        SimpleNamespace(tokenizer_info=tokenizer_info, tokens=tokens) for tokens in token_sequences
    ]
    return namespace["LogitsProcessor"](grammars), xgr


def test_optimized_logits_processor_advances_matcher():
    processor, _ = _make_processor([(0, 1)], vocab_size=2, optimize=1)
    first = processor(torch.tensor([[1]]), torch.zeros((1, 2)))
    second = processor(torch.tensor([[1, 0]]), torch.zeros((1, 2)))

    assert first.tolist() == [[0.0, -torch.inf]]
    assert second.tolist() == [[-torch.inf, 0.0]]


def test_logits_processor_leaves_terminated_rows_unmasked():
    processor, _ = _make_processor([(0, 3), (0, 1, 2, 3)])
    assert processor.token_bitmask is None

    # Row 0 samples its stop token (3) at step 2. Row 1 continues through step 4.
    input_ids = torch.tensor([[2, 0, 3, 1], [2, 0, 1, 2]])
    scores = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    masked = -torch.inf
    expected = [
        [[0.0, masked, masked, masked], [4.0, masked, masked, masked]],
        [[masked, masked, masked, 3.0], [masked, 5.0, masked, masked]],
        [[0.0, 1.0, 2.0, 3.0], [masked, masked, 6.0, masked]],
        [[0.0, 1.0, 2.0, 3.0], [masked, masked, masked, 7.0]],
    ]
    for step, expected_scores in enumerate(expected, start=1):
        actual = processor(input_ids[:, :step], scores.clone())
        assert actual.tolist() == expected_scores, f"decode step {step}"


@pytest.mark.parametrize("batch_size", [1, 2])
def test_logits_processor_skips_masking_when_all_rows_terminate(batch_size, monkeypatch):
    processor, xgr = _make_processor([(0, 3)])
    input_ids = torch.tensor([[2, 0, 3, 1]] * batch_size)
    scores = torch.arange(batch_size * 4, dtype=torch.float32).reshape(batch_size, 4)
    processor(input_ids[:, :1], scores.clone())
    processor(input_ids[:, :2], scores.clone())

    apply_mask = Mock(wraps=xgr.apply_token_bitmask_inplace)
    transfer = Mock(side_effect=AssertionError("attempted a device transfer"))
    monkeypatch.setattr(xgr, "apply_token_bitmask_inplace", apply_mask)
    monkeypatch.setattr(torch.Tensor, "to", transfer)

    original_scores = scores.tolist()
    for length in (3, 4):
        assert processor(input_ids[:, :length], scores) is scores
        assert scores.tolist() == original_scores
    apply_mask.assert_not_called()
    transfer.assert_not_called()


def test_logits_processor_preserves_device_index_on_cpu_fallback(monkeypatch):
    processor, xgr = _make_processor([(0, 3)])
    device = torch.device("xpu:2")
    scores = Mock(spec=torch.Tensor, device=device)
    cpu_scores = scores.to.return_value
    cpu_scores.device = torch.device("cpu")
    cpu_scores.to.return_value = scores
    apply_mask = Mock()
    monkeypatch.setattr(xgr, "apply_token_bitmask_inplace", apply_mask)

    assert processor(torch.tensor([[2]]), scores) is scores
    scores.to.assert_called_once_with("cpu")
    cpu_scores.to.assert_called_once_with(device)
    apply_mask.assert_called_once_with(cpu_scores, processor.token_bitmask, indices=None)
