import builtins
from pathlib import Path
from types import SimpleNamespace

import torch


class _TwoTokenMatcher:
    def __init__(self, grammar):
        self.next_token = 0

    def accept_token(self, token_id):
        if token_id != self.next_token:
            return False
        self.next_token += 1
        return True

    def is_terminated(self):
        return self.next_token == 2

    def fill_next_token_bitmask(self, bitmask, index):
        bitmask[index] = 1 << self.next_token


def test_optimized_logits_processor_advances_matcher():
    def apply_mask(scores, bitmask):
        token_ids = torch.arange(scores.shape[-1])
        scores.masked_fill_((bitmask & (1 << token_ids)) == 0, -torch.inf)

    xgr = SimpleNamespace(
        CompiledGrammar=object,
        GrammarMatcher=_TwoTokenMatcher,
        allocate_token_bitmask=lambda batch, vocab: torch.zeros((batch, 1), dtype=torch.int32),
        apply_token_bitmask_inplace=apply_mask,
    )

    def import_with_matcher_stub(name, *args):
        return xgr if name == "xgrammar" else builtins.__import__(name, *args)

    # Run the real processor as under python -O, with its native dependencies stubbed.
    path = Path(__file__).resolve().parents[2] / "python" / "xgrammar" / "contrib" / "hf.py"
    namespace = {"__builtins__": {**vars(builtins), "__import__": import_with_matcher_stub}}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec", optimize=1), namespace)

    grammar = SimpleNamespace(tokenizer_info=SimpleNamespace(vocab_size=2))
    processor = namespace["LogitsProcessor"](grammar)
    first = processor(torch.tensor([[1]]), torch.zeros((1, 2)))
    second = processor(torch.tensor([[1, 0]]), torch.zeros((1, 2)))

    assert first.tolist() == [[0.0, -torch.inf]]
    assert second.tolist() == [[-torch.inf, 0.0]]
