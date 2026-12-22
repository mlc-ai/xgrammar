"""Checkpoint-owned, lossless byte vocabularies for the HF model entry points."""


def tokenizer_info(tokenizer, *, vocab_size, stop_token_ids):
    """Preserve partial UTF-8 byte pieces and padded model vocabulary slots."""
    from xgrammar import TokenizerInfo, VocabType

    byte_decoder = getattr(tokenizer, "byte_decoder", None)
    if byte_decoder is None or stop_token_ids is None:
        return TokenizerInfo.from_huggingface(
            tokenizer,
            vocab_size=vocab_size,
            stop_token_ids=None if stop_token_ids is None else list(stop_token_ids),
        )
    vocab = tokenizer.get_vocab()
    added = tokenizer.get_added_vocab()
    if set(vocab.values()) != set(range(len(tokenizer))):
        raise ValueError("Tokenizer IDs must be contiguous and unique")
    if type(vocab_size) is not int or vocab_size < len(tokenizer):
        raise ValueError("Model vocabulary must cover the tokenizer vocabulary")
    raw = [b""] * len(tokenizer)
    for spelling, token_id in vocab.items():
        raw[token_id] = (
            spelling.encode("utf-8")
            if spelling in added
            else bytes(byte_decoder[char] for char in spelling)
        )
    return TokenizerInfo(
        raw, VocabType.RAW, vocab_size=vocab_size, stop_token_ids=list(stop_token_ids)
    )


__all__ = ["tokenizer_info"]
