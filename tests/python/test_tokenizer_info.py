import json
import logging
import sys
from typing import Dict, List, Optional, Tuple

import pytest
from tokenizer_utils import load_tokenizer
from transformers import PreTrainedTokenizerBase

import xgrammar as xgr
from xgrammar.testing import _get_masked_tokens_from_bitmask
from xgrammar.tokenizer_info import _BYTE_LEVEL_CHARSET


@pytest.fixture(scope="module")
def tokenizer_info_storage() -> Dict[str, Tuple[PreTrainedTokenizerBase, xgr.TokenizerInfo]]:
    """Mapping from the tokenizer path to the huggingface tokenizer and XGrammar tokenizer info."""
    return {}


tokenizer_path__vocab_type__prepend_space = [
    ("luodian/llama-7b-hf", xgr.VocabType.BYTE_FALLBACK, True),
    ("meta-llama/Llama-2-7b-chat-hf", xgr.VocabType.BYTE_FALLBACK, True),
    ("meta-llama/Meta-Llama-3-8B-Instruct", xgr.VocabType.BYTE_LEVEL, False),
    ("meta-llama/Meta-Llama-3.1-8B-Instruct", xgr.VocabType.BYTE_LEVEL, False),
    ("lmsys/vicuna-7b-v1.5", xgr.VocabType.BYTE_FALLBACK, True),
    ("NousResearch/Hermes-2-Theta-Llama-3-70B", xgr.VocabType.BYTE_LEVEL, False),
    ("NousResearch/Hermes-3-Llama-3.1-8B", xgr.VocabType.BYTE_LEVEL, False),
    ("google/gemma-2b-it", xgr.VocabType.BYTE_FALLBACK, False),
    ("CohereForAI/aya-23-8B", xgr.VocabType.BYTE_LEVEL, False),
    ("deepseek-ai/DeepSeek-Coder-V2-Instruct", xgr.VocabType.BYTE_LEVEL, False),
    ("deepseek-ai/DeepSeek-V2-Chat-0628", xgr.VocabType.BYTE_LEVEL, False),
    ("deepseek-ai/deepseek-coder-7b-instruct-v1.5", xgr.VocabType.BYTE_LEVEL, False),
    ("microsoft/phi-2", xgr.VocabType.BYTE_LEVEL, False),
    ("microsoft/Phi-3-mini-4k-instruct", xgr.VocabType.BYTE_FALLBACK, True),
    ("microsoft/Phi-3.5-mini-instruct", xgr.VocabType.BYTE_FALLBACK, True),
    ("Qwen/Qwen1.5-4B-Chat", xgr.VocabType.BYTE_LEVEL, False),
    ("Qwen/Qwen2-7B-Instruct", xgr.VocabType.BYTE_LEVEL, False),
    ("microsoft/Phi-3-small-8k-instruct", xgr.VocabType.RAW, False),
    ("Qwen/Qwen-7B-Chat", xgr.VocabType.RAW, False),
    ("meta-llama/Llama-3.2-1B", xgr.VocabType.BYTE_LEVEL, False),
    ("google/gemma-2-2b-it", xgr.VocabType.BYTE_FALLBACK, False),
    ("deepseek-ai/DeepSeek-V2.5", xgr.VocabType.BYTE_LEVEL, False),
    ("Qwen/Qwen2.5-1.5B", xgr.VocabType.BYTE_LEVEL, False),
    ("internlm/internlm2_5-7b-chat", xgr.VocabType.BYTE_FALLBACK, False),
    ("mistralai/Mixtral-8x22B-Instruct-v0.1", xgr.VocabType.BYTE_FALLBACK, True),
    ("THUDM/glm-4-9b-chat", xgr.VocabType.RAW, False),
    ("THUDM/chatglm3-6b", xgr.VocabType.BYTE_FALLBACK, True),
    ("deepseek-ai/DeepSeek-R1", xgr.VocabType.BYTE_LEVEL, False),
    ("deepseek-ai/DeepSeek-V4.1-Flash", xgr.VocabType.BYTE_LEVEL, False),
    ("XiaomiMiMo/MiMo-V2.6-Pro-RL", xgr.VocabType.BYTE_LEVEL, False),
    ("XiaomiMiMo/MiMo-V2.6-Flash-RL", xgr.VocabType.BYTE_LEVEL, False),
    ("meta-models/Muse-Spark-Open-816B-A42B", xgr.VocabType.BYTE_LEVEL, False),
    ("thinkingmachines/Inkling-2-Mini", xgr.VocabType.BYTE_LEVEL, False),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", xgr.VocabType.BYTE_LEVEL, False),
    ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", xgr.VocabType.BYTE_LEVEL, False),
    ("openGPT-X/Teuken-7B-instruct-v0.6", xgr.VocabType.BYTE_FALLBACK, True),
    ("moonshotai/Kimi-K2-Instruct", xgr.VocabType.BYTE_LEVEL, False),
]

if sys.version_info < (3, 9):
    # Kimi-K2's huggingface remote tokenizer code uses PEP 585 builtin generics (list[dict]),
    # which cannot be evaluated on Python 3.8.
    tokenizer_path__vocab_type__prepend_space = [
        entry
        for entry in tokenizer_path__vocab_type__prepend_space
        if not entry[0].startswith("moonshotai/Kimi-K2")
    ]

tokenizer_paths = [path for path, *_ in tokenizer_path__vocab_type__prepend_space]


@pytest.mark.hf_token_required
@pytest.mark.parametrize("tokenizer_path", tokenizer_paths)
def test_build_tokenizer_info(
    tokenizer_path: str,
    tokenizer_info_storage: Dict[str, Tuple[PreTrainedTokenizerBase, xgr.TokenizerInfo]],
):
    tokenizer = load_tokenizer(tokenizer_path, use_fast=True, trust_remote_code=True)
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    tokenizer_info_storage[tokenizer_path] = (tokenizer, tokenizer_info)


@pytest.mark.hf_token_required
@pytest.mark.parametrize(
    "tokenizer_path, vocab_type, add_prefix_space", tokenizer_path__vocab_type__prepend_space
)
def test_properties(
    tokenizer_path: str,
    vocab_type: xgr.VocabType,
    add_prefix_space: bool,
    tokenizer_info_storage: Dict[str, Tuple[PreTrainedTokenizerBase, xgr.TokenizerInfo]],
):
    tokenizer, tokenizer_info = tokenizer_info_storage[tokenizer_path]
    vocab_dict = tokenizer.get_vocab()
    max_id = max(vocab_dict.values()) if vocab_dict else -1
    assert tokenizer_info.vocab_size == max(len(vocab_dict), max_id + 1)
    assert tokenizer_info.vocab_type == vocab_type
    assert tokenizer_info.add_prefix_space == add_prefix_space


@pytest.mark.hf_token_required
@pytest.mark.parametrize("tokenizer_path", tokenizer_paths)
def test_decoded_vocab(
    tokenizer_path: str,
    tokenizer_info_storage: Dict[str, Tuple[PreTrainedTokenizerBase, xgr.TokenizerInfo]],
):
    tokenizer, tokenizer_info = tokenizer_info_storage[tokenizer_path]
    decoded_vocab = tokenizer_info.decoded_vocab
    vocab_dict = tokenizer.get_vocab()
    max_id = max(vocab_dict.values()) if vocab_dict else -1
    assert isinstance(decoded_vocab, list)
    assert all(isinstance(token, bytes) for token in decoded_vocab)
    assert len(decoded_vocab) == max(len(vocab_dict), max_id + 1)
    assert len(decoded_vocab) == tokenizer_info.vocab_size


@pytest.mark.hf_token_required
@pytest.mark.parametrize("tokenizer_path", tokenizer_paths)
def test_stop_token_ids(
    tokenizer_path: str,
    tokenizer_info_storage: Dict[str, Tuple[PreTrainedTokenizerBase, xgr.TokenizerInfo]],
):
    tokenizer, tokenizer_info = tokenizer_info_storage[tokenizer_path]
    if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
        assert tokenizer_info.stop_token_ids == [tokenizer.eos_token_id]
    else:
        logging.warning(f"EOS token id is not defined for tokenizer {tokenizer_path}")


@pytest.mark.hf_token_required
@pytest.mark.parametrize("tokenizer_path", tokenizer_paths)
def test_decode_text(
    tokenizer_path: str,
    tokenizer_info_storage: Dict[str, Tuple[PreTrainedTokenizerBase, xgr.TokenizerInfo]],
):
    text = (
        "Hello 你好 こんにちは 안녕하세요! 🌎🌍🌏 \u0300\u0301\u0302 \U0001f600\U0001f601\U0001f602 "
        + "αβγδ АБВГД عربي עברית"
        + "\n\t\r Special chars: &*()_+-=[]{}|;:'\",.<>?/\\~`!@#$%^<think>haha</think>"
    )
    tokenizer, tokenizer_info = tokenizer_info_storage[tokenizer_path]
    decoded_vocab = tokenizer_info.decoded_vocab
    # Special tokens are excluded: some transformers versions append end-of-turn markers to
    # encode() output, and the vocabulary round-trip below only concerns real text tokens.
    tokenized_text = tokenizer.encode(text, add_special_tokens=False)

    # Some transformers versions reconstruct a tokenizer that is itself lossy (e.g. it drops
    # spaces at encode time). The vocabulary round-trip cannot be verified through such a
    # tokenizer, no matter how the vocabulary is decoded. Cleanup is disabled so that decode
    # reflects the raw token stream instead of normalizing whitespace.
    if tokenizer.decode(tokenized_text, clean_up_tokenization_spaces=False) != text:
        pytest.skip(f"Transformers tokenizer does not round-trip text: {tokenizer_path}")

    recovered_text = b"".join(decoded_vocab[token_id] for token_id in tokenized_text).decode(
        "utf-8"
    )

    trial_text = "a"
    trial_text_roundtrip = b"".join(
        decoded_vocab[token_id]
        for token_id in tokenizer.encode(trial_text, add_special_tokens=False)
    ).decode("utf-8")
    assert trial_text_roundtrip[-1] == "a"
    detected_prefix = trial_text_roundtrip[:-1]

    assert tokenizer_info.add_prefix_space == (
        len(detected_prefix) > 0 and detected_prefix[-1] == " "
    )
    assert detected_prefix + text == recovered_text


byte_fallback_vocab = {f"<0x{byte:02X}>": byte for byte in range(256)}
byte_fallback_vocab.update({"▁hello": 256, "▁world": 257, "你好": 258})
byte_level_vocab = {char: i for i, char in enumerate(sorted(_BYTE_LEVEL_CHARSET))}
byte_level_vocab.update({"Ġhello": 256, "ä½ł": 257, "<|endoftext|>": 258})
# A large multilingual byte-fallback vocabulary may contain the whole byte-level alphabet as
# ordinary pieces (e.g. gemma); the byte pieces must take precedence.
mixed_vocab = {**byte_level_vocab, **{k: v + 300 for k, v in byte_fallback_vocab.items()}}
# A plain-text vocabulary (e.g. WordPiece) matches neither encoding.
raw_vocab = {"hello": 0, "##ing": 1, "你": 2, "好": 3, "a": 4, "!": 5}


@pytest.mark.parametrize(
    "vocab, expected",
    [
        (byte_fallback_vocab, xgr.VocabType.BYTE_FALLBACK),
        (byte_level_vocab, xgr.VocabType.BYTE_LEVEL),
        (mixed_vocab, xgr.VocabType.BYTE_FALLBACK),
        (raw_vocab, None),
    ],
)
def test_detect_vocab_type_from_vocab(vocab: Dict[str, int], expected: Optional[xgr.VocabType]):
    assert xgr.TokenizerInfo._detect_vocab_type_from_vocab(vocab) == expected


tokenizer_path__token_ids__raw_tokens = [
    # raw
    ("microsoft/Phi-3-small-8k-instruct", [10, 94, 37046], [b"+", b"\xa1", b"\xe6\x88\x91"]),
    # byte_fallback
    (
        "meta-llama/Llama-2-7b-chat-hf",
        [4, 259, 261, 20565],
        [b"\x01", b"  ", b"er", " исследова".encode("utf-8")],
    ),
    # byte_level
    (
        "meta-llama/Meta-Llama-3-8B-Instruct",
        [1, 37046, 40508],
        [b'"', "我".encode("utf-8"), b" automotive"],
    ),
]


@pytest.mark.hf_token_required
@pytest.mark.parametrize(
    "tokenizer_path, token_ids, raw_tokens", tokenizer_path__token_ids__raw_tokens
)
def test_vocab_conversion(tokenizer_path: str, token_ids: List[int], raw_tokens: List[bytes]):
    tokenizer = load_tokenizer(tokenizer_path, use_fast=True, trust_remote_code=True)
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    vocab = tokenizer_info.decoded_vocab
    for token_id, raw_token in zip(token_ids, raw_tokens):
        assert vocab[token_id] == raw_token


tokenizer_path__metadata_str = [
    (
        "microsoft/Phi-3-small-8k-instruct",
        '{"vocab_type":0,"vocab_size":100352,"add_prefix_space":false,"stop_token_ids":[100257]}',
    ),
    (
        "meta-llama/Llama-2-7b-chat-hf",
        '{"vocab_type":1,"vocab_size":32000,"add_prefix_space":true,"stop_token_ids":[2]}',
    ),
    (
        "meta-llama/Meta-Llama-3-8B-Instruct",
        '{"vocab_type":2,"vocab_size":128256,"add_prefix_space":false,"stop_token_ids":[128009]}',
    ),
]


@pytest.mark.hf_token_required
@pytest.mark.parametrize("tokenizer_path, metadata_str", tokenizer_path__metadata_str)
def test_dump_metadata_load(tokenizer_path: str, metadata_str: str):
    tokenizer = load_tokenizer(tokenizer_path, use_fast=True, trust_remote_code=True)
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    assert tokenizer_info.dump_metadata() == metadata_str

    encoded_vocab = tokenizer.get_vocab()
    encoded_vocab = [token for token, _ in sorted(encoded_vocab.items(), key=lambda x: x[1])]

    loaded = xgr.TokenizerInfo.from_vocab_and_metadata(encoded_vocab, metadata_str)
    assert loaded.decoded_vocab == tokenizer_info.decoded_vocab

    loaded_new = xgr.TokenizerInfo(tokenizer_info.decoded_vocab)
    assert loaded_new.decoded_vocab == tokenizer_info.decoded_vocab


def test_special_token_detection():
    # Now only empty string "" is treated as a special token.
    vocab_dict = ["", "<s>", "</s>", "[@BOS@]", "regular", "<>", "<think>", "</think>"]
    tokenizer_info = xgr.TokenizerInfo.from_vocab_and_metadata(
        vocab_dict, '{"vocab_type":1,"vocab_size":8,"add_prefix_space":true,"stop_token_ids":[2]}'
    )
    expected_special_tokens = {0}
    assert set(tokenizer_info.special_token_ids) == expected_special_tokens


# A control token whose decoded text is an ordinary string: it lives in the base vocabulary, so
# IsSpecialToken (which only matches "") cannot detect it, and the grammar would otherwise accept
# its text as JSON string content.
CONTROL_TOKEN_VOCAB = ["", "a", "b", "</s>", "<|start|>", '"', "{", "}", ":", ","]
CONTROL_TOKEN_ID = 4


def test_customize_special_token_ids():
    tokenizer_info = xgr.TokenizerInfo(
        CONTROL_TOKEN_VOCAB, stop_token_ids=[3], special_token_ids=[CONTROL_TOKEN_ID]
    )
    assert set(tokenizer_info.special_token_ids) == {0, CONTROL_TOKEN_ID}

    # A single id is accepted as well, as for stop_token_ids.
    tokenizer_info = xgr.TokenizerInfo(
        CONTROL_TOKEN_VOCAB, stop_token_ids=[3], special_token_ids=CONTROL_TOKEN_ID
    )
    assert set(tokenizer_info.special_token_ids) == {0, CONTROL_TOKEN_ID}


def test_customize_special_token_ids_default_unchanged():
    # Without special_token_ids, only the empty-string token is special.
    tokenizer_info = xgr.TokenizerInfo(CONTROL_TOKEN_VOCAB, stop_token_ids=[3])
    assert set(tokenizer_info.special_token_ids) == {0}


def test_customize_special_token_ids_extends_detection():
    # Declared ids are added to the detected ones: the empty-string token and the padding ids in
    # [len(vocab), vocab_size) stay special.
    tokenizer_info = xgr.TokenizerInfo(
        CONTROL_TOKEN_VOCAB, vocab_size=12, stop_token_ids=[3], special_token_ids=[CONTROL_TOKEN_ID]
    )
    assert set(tokenizer_info.special_token_ids) == {0, CONTROL_TOKEN_ID, 10, 11}


def test_customize_special_token_ids_stop_tokens_take_precedence():
    # Stop tokens are matched first, so an id in both lists stays a stop token.
    tokenizer_info = xgr.TokenizerInfo(
        CONTROL_TOKEN_VOCAB, stop_token_ids=[3], special_token_ids=[3, CONTROL_TOKEN_ID]
    )
    assert tokenizer_info.stop_token_ids == [3]
    assert set(tokenizer_info.special_token_ids) == {0, CONTROL_TOKEN_ID}


def test_customize_special_token_ids_out_of_range():
    # Ids outside the vocabulary are ignored, as for stop_token_ids: only ids that name a token
    # in the vocab are bucketed. Deserialization still rejects out-of-range ids.
    tokenizer_info = xgr.TokenizerInfo(CONTROL_TOKEN_VOCAB, stop_token_ids=[3])
    out_of_range = xgr.TokenizerInfo(
        CONTROL_TOKEN_VOCAB, stop_token_ids=[3], special_token_ids=[100]
    )
    assert out_of_range.special_token_ids == tokenizer_info.special_token_ids


def test_customize_special_token_ids_round_trip():
    tokenizer_info = xgr.TokenizerInfo(
        CONTROL_TOKEN_VOCAB, stop_token_ids=[3], special_token_ids=[CONTROL_TOKEN_ID]
    )
    recovered = xgr.TokenizerInfo.deserialize_json(tokenizer_info.serialize_json())
    assert recovered.special_token_ids == tokenizer_info.special_token_ids


def test_customize_special_token_ids_masks_control_token():
    # The grammar must not accept a declared special token as JSON string content.
    def control_token_allowed_in_string(special_token_ids: Optional[List[int]]) -> bool:
        tokenizer_info = xgr.TokenizerInfo(
            CONTROL_TOKEN_VOCAB, stop_token_ids=[3], special_token_ids=special_token_ids
        )
        compiled = xgr.GrammarCompiler(tokenizer_info, cache_enabled=False).compile_json_schema(
            '{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}'
        )
        matcher = xgr.GrammarMatcher(compiled)
        for char in '{"a": "':
            assert matcher.accept_string(char)
        bitmask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)
        matcher.fill_next_token_bitmask(bitmask)
        rejected = _get_masked_tokens_from_bitmask(bitmask, tokenizer_info.vocab_size, 0)
        return CONTROL_TOKEN_ID not in rejected

    assert control_token_allowed_in_string(None) is True
    assert control_token_allowed_in_string([CONTROL_TOKEN_ID]) is False


def test_customize_special_token_ids_matcher_rejects_control_token():
    # A declared special token is refused by accept_token, as the detected ones are, instead of
    # being consumed as string content.
    tokenizer_info = xgr.TokenizerInfo(
        CONTROL_TOKEN_VOCAB, stop_token_ids=[3], special_token_ids=[CONTROL_TOKEN_ID]
    )
    compiled = xgr.GrammarCompiler(tokenizer_info, cache_enabled=False).compile_json_schema(
        '{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}'
    )
    matcher = xgr.GrammarMatcher(compiled)
    for char in '{"a": "':
        assert matcher.accept_string(char)
    assert matcher.accept_token(CONTROL_TOKEN_ID) is False

    # Without the declaration the same token is accepted as string content.
    tokenizer_info = xgr.TokenizerInfo(CONTROL_TOKEN_VOCAB, stop_token_ids=[3])
    compiled = xgr.GrammarCompiler(tokenizer_info, cache_enabled=False).compile_json_schema(
        '{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}'
    )
    matcher = xgr.GrammarMatcher(compiled)
    for char in '{"a": "':
        assert matcher.accept_string(char)
    assert matcher.accept_token(CONTROL_TOKEN_ID) is True


@pytest.mark.hf_token_required
@pytest.mark.parametrize(
    "tokenizer_path", ["meta-llama/Llama-2-7b-chat-hf", "meta-llama/Meta-Llama-3-8B-Instruct"]
)
def test_customize_stop_token_ids(tokenizer_path: str):
    tokenizer = load_tokenizer(tokenizer_path)
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer, stop_token_ids=[1, 2, 3])
    assert tokenizer_info.stop_token_ids == [1, 2, 3]


@pytest.mark.hf_token_required
@pytest.mark.parametrize(
    "tokenizer_path", ["meta-llama/Llama-2-7b-chat-hf", "meta-llama/Meta-Llama-3-8B-Instruct"]
)
def test_customize_special_token_ids_from_huggingface(tokenizer_path: str):
    tokenizer = load_tokenizer(tokenizer_path)
    detected = xgr.TokenizerInfo.from_huggingface(tokenizer)
    declared = xgr.TokenizerInfo.from_huggingface(tokenizer, special_token_ids=[4, 5])
    assert set(declared.special_token_ids) == set(detected.special_token_ids) | {4, 5}


@pytest.mark.hf_token_required
@pytest.mark.parametrize(
    "tokenizer_path", ["meta-llama/Llama-2-7b-chat-hf", "meta-llama/Meta-Llama-3-8B-Instruct"]
)
def test_padding_vocab_size(tokenizer_path: str):
    tokenizer = load_tokenizer(tokenizer_path)
    original_vocab_size = len(tokenizer.get_vocab())
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=original_vocab_size + 5
    )
    assert tokenizer_info.vocab_size == original_vocab_size + 5
    assert tokenizer_info.special_token_ids[-5:] == [original_vocab_size + i for i in range(5)]


tokenizer_path__model_vocab_size = [
    ("meta-llama/Llama-3.2-11B-Vision-Instruct", 128256),
    ("meta-llama/Llama-Guard-3-11B-Vision", 128256),
    ("allenai/Molmo-72B-0924", 152064),
]


@pytest.mark.hf_token_required
@pytest.mark.parametrize("tokenizer_path, model_vocab_size", tokenizer_path__model_vocab_size)
def test_model_vocab_size_smaller_than_tokenizer(tokenizer_path: str, model_vocab_size: int):
    tokenizer = load_tokenizer(tokenizer_path)
    original_vocab_size = len(tokenizer.get_vocab())
    assert original_vocab_size > model_vocab_size
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=model_vocab_size)
    assert tokenizer_info.vocab_size == model_vocab_size
    assert len(tokenizer_info.decoded_vocab) == model_vocab_size
    print(tokenizer_info.special_token_ids)
    print(len(tokenizer_info.decoded_vocab))


def test_tokenizer_info_vocab_size_smaller_than_vocab_raises():
    # vocab_size only ever pads the vocab; a value below the number of real tokens leaves token ids
    # without a slot and used to corrupt an internal table. It must be rejected.
    vocab = [str(i) for i in range(100)]
    with pytest.raises(RuntimeError):
        xgr.TokenizerInfo(vocab, vocab_size=1)


def test_matcher_accept_padding_token_id():
    # With a padded vocab, ids in [len(vocab), vocab_size) are padding/special ids with no decoded
    # token. Accepting one must be rejected gracefully instead of reading out of bounds.
    tokenizer_info = xgr.TokenizerInfo(["a", "b"], vocab_size=1000, stop_token_ids=[])
    compiled = xgr.GrammarCompiler(tokenizer_info).compile_builtin_json_grammar()
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_token(500) is False


@pytest.mark.parametrize(
    "vocab, grammar, expected_allowed",
    [
        # "cab" contains "ab" but does not start with it
        (["ab", "cab"], 'root ::= "ac" | "cab"', ["cab"]),
        (["ab", "bab"], 'root ::= "ax" | "bab"', ["bab"]),
        # "axb" starts with "ax", so it is skipped together with the rejected "ax"
        (["ax", "axb", "c"], 'root ::= "c"', ["c"]),
    ],
)
def test_trie_subtree_only_contains_prefixed_tokens(
    vocab: List[str], grammar: str, expected_allowed: List[str]
):
    # A token is in the subtree of an earlier token only if it starts with it. A rejected token
    # must not cause a later token that merely contains it to be rejected too.
    tokenizer_info = xgr.TokenizerInfo(vocab + ["</s>"], stop_token_ids=[len(vocab)])
    compiled = xgr.GrammarCompiler(tokenizer_info, cache_enabled=False).compile_grammar(grammar)
    matcher = xgr.GrammarMatcher(compiled)
    token_bitmask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)
    matcher.fill_next_token_bitmask(token_bitmask)
    rejected = set(_get_masked_tokens_from_bitmask(token_bitmask, tokenizer_info.vocab_size))
    allowed = [vocab[i] for i in range(len(vocab)) if i not in rejected]
    assert allowed == expected_allowed


def test_trie_subtree_nodes_range():
    vocab = ["a", "ab", "abc", "ba", "bab", "c", "ca", "cab"]
    tokenizer_info = xgr.TokenizerInfo(vocab)
    serialized = json.loads(tokenizer_info.serialize_json())
    sorted_tokens = [token for _, token in serialized["sorted_decoded_vocab"]]
    subtree_end = serialized["trie_subtree_nodes_range"]
    for i, token in enumerate(sorted_tokens):
        # The subtree of a token is exactly the following tokens that start with it.
        expected_end = i + 1
        while expected_end < len(sorted_tokens) and sorted_tokens[expected_end].startswith(token):
            expected_end += 1
        assert subtree_end[i] == expected_end, token


if __name__ == "__main__":
    pytest.main(sys.argv)
