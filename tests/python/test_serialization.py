# -*- coding: utf-8 -*-
import json
import subprocess
import sys
import textwrap
from typing import Any, List, Tuple

import pytest
from pydantic import BaseModel, RootModel
from tokenizer_utils import load_tokenizer

import xgrammar as xgr
from xgrammar.testing import _get_masked_tokens_from_bitmask, _is_grammar_accept_string


def construct_grammar():
    """Construct a Grammar object for testing."""
    return xgr.Grammar.from_ebnf(
        """rule1 ::= ([^0-9] rule1) | ""
root_rule ::= rule1 "a"
""",
        root_rule_name="root_rule",
    )


def construct_tokenizer_info():
    """Construct a TokenizerInfo object for testing."""
    return xgr.TokenizerInfo(
        ["1", "212", "a", "A", "b", "一", "-", "aBc", "abc"],
        vocab_type=xgr.VocabType.BYTE_FALLBACK,
        vocab_size=10,
        stop_token_ids=[0, 1],
        add_prefix_space=True,
    )


def construct_compiled_grammar():
    """Construct a CompiledGrammar object for testing."""
    tokenizer_info = construct_tokenizer_info()
    grammar = construct_grammar()
    grammar_compiler = xgr.GrammarCompiler(tokenizer_info)
    return grammar_compiler.compile_grammar(grammar), tokenizer_info


def _set_path(obj, path, value):
    """Set obj[path[0]][path[1]]... = value on a parsed JSON object."""
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


def test_get_serialization_version():
    """Test the version of the serialized JSON string."""
    assert xgr.get_serialization_version() == "v19"


def test_serialize_grammar():
    """Test Grammar serialization produces expected JSON string."""
    grammar = construct_grammar()
    serialized = grammar.serialize_json()
    expected_json = {
        "rules": [
            ["rule1", 4, -1, False, -1, -1, "", False, None],
            ["root", 8, -1, False, -1, -1, "", False, None],
        ],
        "suffix_stop_infos": [],
        "grammar_expr_data": [
            # fmt: off
            1,3,1,48,57,4,1,0,5,2,0,1,3,0,6,2,3,2,4,1,0,0,1,97,5,2,5,6,6,1,7
            # fmt: on
        ],
        "grammar_expr_indptr": [0, 5, 8, 12, 14, 18, 21, 24, 28],
        "root_rule_id": 1,
        "complete_fsm": None,
        "per_rule_fsms": [],
        "has_token_edges": False,
        "allow_empty_rule_ids": [],
        "optimized": False,
        "__VERSION__": "v19",
    }
    # The fsms are the same one, but the start state and end states are different.
    assert json.loads(serialized) == expected_json


def test_serialize_grammar_exception():
    """Test Grammar serialization produces expected JSON string."""
    expected_json = {
        "rules": [
            ["rule1", 4, 9, True, -1, -1, "", False, None],
            ["root", 8, -1, False, -1, -1, "", False, None],
        ],
        "suffix_stop_infos": [],
        "grammar_expr_data": [
            # fmt: off
            3,0,1,3,1,48,57,4,1,0,5,2,1,2,6,2,0,3,4,1,0,0,1,97,5,2,5,6,6,1,7,5,1,6
            # fmt: on
        ],
        "grammar_expr_indptr": [0, 2, 7, 10, 14, 18, 21, 24, 28, 31],
        "root_rule_id": 1,
        "allow_empty_rule_ids": [],
        "complete_fsm": None,
        "per_rule_fsms": [],
        "has_token_edges": False,
        "__VERSION__": "v19",
    }

    expected_json["__VERSION__"] = "v1"  # Change version to trigger error
    with pytest.raises(xgr.DeserializeVersionError):
        xgr.Grammar.deserialize_json(json.dumps(expected_json))

    expected_json["__VERSION__"] = "v19"
    expected_json.pop("rules")  # Remove required field to trigger error
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.Grammar.deserialize_json(json.dumps(expected_json))

    with pytest.raises(xgr.InvalidJSONError):
        xgr.Grammar.deserialize_json("not a valid json string")


_DESERIALIZERS = {
    "grammar": xgr.Grammar.deserialize_json,
    "tokenizer_info": xgr.TokenizerInfo.deserialize_json,
    "compiled_grammar": lambda s: xgr.CompiledGrammar.deserialize_json(
        s, construct_tokenizer_info()
    ),
}


@pytest.mark.parametrize("kind", list(_DESERIALIZERS))
@pytest.mark.parametrize("json_string", ["[]", "null", "1", '"v19"'])
def test_deserialize_rejects_non_object_json(kind, json_string):
    # Valid JSON that is not an object must be reported as a format error.
    with pytest.raises(xgr.DeserializeFormatError):
        _DESERIALIZERS[kind](json_string)


@pytest.mark.parametrize("kind", list(_DESERIALIZERS))
@pytest.mark.parametrize("version", [None, 19, ["v19"]])
def test_deserialize_rejects_non_string_version(kind, version):
    serialized = {
        "grammar": lambda: construct_grammar().serialize_json(),
        "tokenizer_info": lambda: construct_tokenizer_info().serialize_json(),
        "compiled_grammar": lambda: construct_compiled_grammar()[0].serialize_json(),
    }[kind]()
    obj = json.loads(serialized)
    obj["__VERSION__"] = version
    with pytest.raises(xgr.DeserializeVersionError):
        _DESERIALIZERS[kind](json.dumps(obj))


def test_serialize_grammar_roundtrip():
    """Test Grammar serialization and deserialization roundtrip."""
    original_grammar = construct_grammar()
    serialized = original_grammar.serialize_json()
    recovered_grammar = xgr.Grammar.deserialize_json(serialized)
    serialized_new = recovered_grammar.serialize_json()
    assert serialized == serialized_new


def test_serialize_grammar_functional():
    """Test that deserialized Grammar object functions correctly."""
    original_grammar = construct_grammar()
    serialized = original_grammar.serialize_json()
    recovered_grammar = xgr.Grammar.deserialize_json(serialized)

    # Test functional equivalence by checking string representation
    assert str(original_grammar) == str(recovered_grammar)

    # Test with GrammarMatcher functionality
    tokenizer_info = construct_tokenizer_info()
    compiler = xgr.GrammarCompiler(tokenizer_info)

    compiled_original = compiler.compile_grammar(original_grammar)
    compiled_recovered = compiler.compile_grammar(recovered_grammar)

    matcher_original = xgr.GrammarMatcher(compiled_original)
    matcher_recovered = xgr.GrammarMatcher(compiled_recovered)

    # Test that both matchers accept the same input
    test_input = "aaa"
    assert matcher_original.accept_string(test_input) == matcher_recovered.accept_string(test_input)


def test_serialize_tokenizer_info():
    """Test TokenizerInfo serialization produces expected JSON string."""
    tokenizer_info = construct_tokenizer_info()
    serialized = tokenizer_info.serialize_json()
    expected_json = (
        '{"vocab_type":1,"vocab_size":10,"add_prefix_space":true,'
        '"stop_token_ids":[0,1],"special_token_ids":[9],'
        '"decoded_vocab":["1","212","a","A","b","\\u00e4\\u00b8\\u0080","-","aBc","abc"],'
        '"sorted_decoded_vocab":[[6,"-"],[3,"A"],[2,"a"],[7,"aBc"],[8,"abc"],[4,"b"],[5,"\\u00e4\\u00b8\\u0080"]],'
        '"trie_subtree_nodes_range":[1,2,5,4,5,6,7],'
        '"__VERSION__":"v19"}'
    )
    assert json.loads(serialized) == json.loads(expected_json)


def test_serialize_tokenizer_info_roundtrip():
    """Test TokenizerInfo serialization and deserialization roundtrip."""
    original_tokenizer_info = construct_tokenizer_info()
    serialized = original_tokenizer_info.serialize_json()
    recovered_tokenizer_info = xgr.TokenizerInfo.deserialize_json(serialized)
    serialized_new = recovered_tokenizer_info.serialize_json()
    assert serialized == serialized_new


def test_serialize_tokenizer_info_functional():
    """Test that deserialized TokenizerInfo object functions correctly."""
    original_tokenizer_info = construct_tokenizer_info()
    serialized = original_tokenizer_info.serialize_json()
    recovered_tokenizer_info = xgr.TokenizerInfo.deserialize_json(serialized)

    # Test property equivalence
    assert original_tokenizer_info.vocab_type == recovered_tokenizer_info.vocab_type
    assert original_tokenizer_info.vocab_size == recovered_tokenizer_info.vocab_size
    assert original_tokenizer_info.add_prefix_space == recovered_tokenizer_info.add_prefix_space
    assert original_tokenizer_info.stop_token_ids == recovered_tokenizer_info.stop_token_ids
    assert original_tokenizer_info.special_token_ids == recovered_tokenizer_info.special_token_ids
    assert original_tokenizer_info.decoded_vocab == recovered_tokenizer_info.decoded_vocab

    # Test functional equivalence with GrammarCompiler
    grammar = construct_grammar()

    compiler_original = xgr.GrammarCompiler(original_tokenizer_info)
    compiler_recovered = xgr.GrammarCompiler(recovered_tokenizer_info)

    compiled_original = compiler_original.compile_grammar(grammar)
    compiled_recovered = compiler_recovered.compile_grammar(grammar)

    # Both should produce functional matchers
    matcher_original = xgr.GrammarMatcher(compiled_original)
    matcher_recovered = xgr.GrammarMatcher(compiled_recovered)

    test_input = "aaa"
    assert matcher_original.accept_string(test_input) == matcher_recovered.accept_string(test_input)


def test_serialize_tokenizer_info_token_grammar_functional():
    """Test binary vocab preservation and token masks after deserialization."""
    original_tokenizer_info = xgr.TokenizerInfo(
        [b"\x00", b"a", b"</s>"], vocab_type=xgr.VocabType.RAW, vocab_size=4, stop_token_ids=[2]
    )
    recovered_tokenizer_info = xgr.TokenizerInfo.deserialize_json(
        original_tokenizer_info.serialize_json()
    )

    assert recovered_tokenizer_info.decoded_vocab == original_tokenizer_info.decoded_vocab

    grammar = xgr.Grammar.from_ebnf("root ::= Token(1)\n")
    compiled_grammar = xgr.GrammarCompiler(
        recovered_tokenizer_info, cache_enabled=False
    ).compile_grammar(grammar)
    matcher = xgr.GrammarMatcher(compiled_grammar)
    token_bitmask = xgr.allocate_token_bitmask(1, recovered_tokenizer_info.vocab_size)
    matcher.fill_next_token_bitmask(token_bitmask)
    rejected_token_ids = _get_masked_tokens_from_bitmask(
        token_bitmask, recovered_tokenizer_info.vocab_size
    )
    assert rejected_token_ids == [0, 2, 3]


def test_serialize_compiled_grammar():
    """Test CompiledGrammar serialization produces expected JSON string. We verify the adaptive
    token mask part separately.
    """
    compiled_grammar, tokenizer_info = construct_compiled_grammar()
    serialized = compiled_grammar.serialize_json()

    expected_json = {
        "grammar": {
            "rules": [
                ["rule1", 4, 9, True, -1, -1, "", False, None],
                ["root", 8, -1, False, -1, -1, "", False, None],
            ],
            "suffix_stop_infos": [],
            "grammar_expr_data": [
                # fmt: off
                3,0,1,3,1,48,57,4,1,0,5,2,1,2,6,2,0,3,4,1,0,0,1,97,5,2,5,6,6,1,7,5,1,6
                # fmt: on
            ],
            "grammar_expr_indptr": [0, 2, 7, 10, 14, 18, 21, 24, 28, 31],
            "root_rule_id": 1,
            "allow_empty_rule_ids": [0],
            # fmt: off
            "complete_fsm": {
                "edges": {
                    "data_": [[128, 191, 1], [128, 191, 3], [0, 47, 3], [58, 127, 3],
                        [194, 223, 1],[224, 224, 4],[225, 239, 0],[240, 240, 5],
                        [241, 243, 7],[244, 244, 6],[-2, 0, 8],[160, 191, 1],
                        [144, 191, 0],[128, 143, 0],[128, 191, 0],[97, 97, 11],[-2, 0, 9]],
                    "indptr_":[0, 1, 2, 10, 11, 12, 13, 14, 15, 15, 16, 17, 17]
                },
                "edge_aux_data": [],
                "edge_num": 17,
            },
            "per_rule_fsms": [
                [
                    [
                    {
                            "edges": {
                                "data_": [[128, 191, 1], [128, 191, 3], [0, 47, 3], [58, 127, 3],
                                    [194, 223, 1],[224, 224, 4],[225, 239, 0],[240, 240, 5],
                                    [241, 243, 7],[244, 244, 6],[-2, 0, 8],[160, 191, 1],
                                    [144, 191, 0],[128, 143, 0],[128, 191, 0],[97, 97, 11],[-2, 0, 9]],
                                "indptr_":[0, 1, 2, 10, 11, 12, 13, 14, 15, 15, 16, 17, 17]
                            },
                            "edge_aux_data": [],
                            "edge_num": 17,
                        },
                        2, [2, 8], False, 17
                    ], 15, 9
                ],
                [
                    [
                        {
                            "edges": {
                                "data_": [[128, 191, 1], [128, 191, 3], [0, 47, 3], [58, 127, 3],
                                    [194, 223, 1],[224, 224, 4],[225, 239, 0],[240, 240, 5],
                                    [241, 243, 7],[244, 244, 6],[-2, 0, 8],[160, 191, 1],
                                    [144, 191, 0],[128, 143, 0],[128, 191, 0],[97, 97, 11],[-2, 0, 9]],
                                "indptr_":[0, 1, 2, 10, 11, 12, 13, 14, 15, 15, 16, 17, 17]
                            },
                            "edge_aux_data": [],
                            "edge_num": 17,
                        },
                        10, [11], False, 17,
                    ], 2, 3
                ]
            ],
            # fmt: on
            "has_token_edges": False,
            "optimized": True,
        },
        "tokenizer_metadata": {
            "vocab_type": 1,
            "vocab_size": 10,
            "add_prefix_space": True,
            "stop_token_ids": [0, 1],
        },
        "__VERSION__": "v19",
    }

    class AdaptiveTokenMask(BaseModel):
        store_type: int
        accepted_indices: List[int]
        rejected_indices: List[int]
        accepted_bitset: Any
        uncertain_indices: List[int]

    class AdaptiveTokenMaskCache(RootModel):
        root: List[Tuple[List[int], AdaptiveTokenMask]]

    recovered_obj = json.loads(serialized)
    adaptive_token_mask_cache = recovered_obj.pop("adaptive_token_mask_cache", None)
    print(serialized)
    assert recovered_obj == expected_json
    AdaptiveTokenMaskCache.model_validate(adaptive_token_mask_cache)


def test_serialize_compiled_grammar_roundtrip():
    """Test CompiledGrammar serialization and deserialization roundtrip."""
    original_compiled_grammar, tokenizer_info = construct_compiled_grammar()
    serialized = original_compiled_grammar.serialize_json()
    recovered_compiled_grammar = xgr.CompiledGrammar.deserialize_json(serialized, tokenizer_info)
    serialized_new = recovered_compiled_grammar.serialize_json()
    assert serialized == serialized_new


def test_serialize_compiled_grammar_functional():
    """Test that deserialized CompiledGrammar object functions correctly."""
    original_compiled_grammar, tokenizer_info = construct_compiled_grammar()
    serialized = original_compiled_grammar.serialize_json()
    recovered_compiled_grammar = xgr.CompiledGrammar.deserialize_json(serialized, tokenizer_info)

    # Test that both create functional matchers
    matcher_original = xgr.GrammarMatcher(original_compiled_grammar)
    matcher_recovered = xgr.GrammarMatcher(recovered_compiled_grammar)

    # Test token mask generation
    token_bitmask_original = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)
    token_bitmask_recovered = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)

    # Both should generate the same masks
    assert matcher_original.fill_next_token_bitmask(
        token_bitmask_original
    ) == matcher_recovered.fill_next_token_bitmask(token_bitmask_recovered)

    # Import torch for tensor comparison
    import torch

    torch.testing.assert_close(token_bitmask_original, token_bitmask_recovered)

    # Test input acceptance
    test_input = "aaa"
    assert matcher_original.accept_string(test_input) == matcher_recovered.accept_string(test_input)
    assert matcher_original.is_terminated() == matcher_recovered.is_terminated()


@pytest.mark.hf_token_required
def test_serialize_compiled_grammar_with_hf_tokenizer():
    """Test CompiledGrammar serialization with a real HuggingFace tokenizer."""
    tokenizer = load_tokenizer(
        "meta-llama/Llama-3.1-8B-Instruct", use_fast=True, trust_remote_code=True
    )
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    grammar_compiler = xgr.GrammarCompiler(tokenizer_info)

    # Test with JSON schema
    class TestModel(BaseModel):
        name: str
        age: int

    # Compile grammar
    compiled_grammar = grammar_compiler.compile_json_schema(TestModel)

    # Serialize and deserialize
    tokenizer_info_json = tokenizer_info.serialize_json()
    tokenizer_info_recovered = xgr.TokenizerInfo.deserialize_json(tokenizer_info_json)
    serialized = compiled_grammar.serialize_json()
    recovered_compiled_grammar = xgr.CompiledGrammar.deserialize_json(
        serialized, tokenizer_info_recovered
    )

    # Test functional equivalence
    test_json = '{"name": "John", "age": 30}'
    token_ids = tokenizer.encode(test_json)[1:]  # skip the initial BOS token
    matcher = xgr.GrammarMatcher(recovered_compiled_grammar)
    bitmask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)

    for token_id in token_ids:
        matcher.fill_next_token_bitmask(bitmask)
        masked_token_ids = xgr.testing._get_masked_tokens_from_bitmask(
            bitmask, tokenizer_info.vocab_size
        )
        assert token_id not in masked_token_ids
        assert matcher.accept_token(token_id)

    assert matcher.accept_token(tokenizer.eos_token_id)
    assert matcher.is_terminated()


def test_serialize_grammar_utf8():
    """Test Grammar serialization with UTF-8 characters."""
    grammar = xgr.Grammar.from_ebnf('root ::= "こんにちは" | "😊" | "你好" | "hello" | "\\n"')
    serialized = grammar.serialize_json()
    recovered_grammar = xgr.Grammar.deserialize_json(serialized)
    assert _is_grammar_accept_string(recovered_grammar, "こんにちは")
    assert _is_grammar_accept_string(recovered_grammar, "😊")
    assert _is_grammar_accept_string(recovered_grammar, "你好")
    assert _is_grammar_accept_string(recovered_grammar, "hello")
    assert _is_grammar_accept_string(recovered_grammar, "\n")


def test_serialized_output_survives_pickle():
    """Pickling serialized output must not crash (regression for the diskcache segfault).

    Run in a subprocess so a regression shows up as a non-zero return code instead of
    segfaulting the whole pytest session.
    """
    script = textwrap.dedent(
        """
        import pickle
        import xgrammar as xgr

        grammar = xgr.Grammar.from_ebnf('root ::= "a"')
        tokenizer_info = xgr.TokenizerInfo(
            ["a", "b"], vocab_type=xgr.VocabType.BYTE_FALLBACK, vocab_size=2
        )
        compiled_grammar = xgr.GrammarCompiler(tokenizer_info).compile_grammar(grammar)

        values = [
            xgr.get_serialization_version(),
            grammar.serialize_json(),
            tokenizer_info.serialize_json(),
            compiled_grammar.serialize_json(),
        ]
        for value in values:
            assert pickle.loads(pickle.dumps(value)) == value
        print("PICKLE_OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, f"returncode={result.returncode}\n{result.stderr[-2000:]}"
    assert "PICKLE_OK" in result.stdout


# The reflection-based deserializer restores fields verbatim, so corrupted ids and offsets used to
# be dereferenced later and crash the process. They must be rejected at deserialization time.
@pytest.mark.parametrize(
    "path, value",
    [
        (["root_rule_id"], 2**31 - 1),
        (["grammar_expr_indptr"], [10**9]),
        (["grammar_expr_data"], []),
        (["rules", 0, 1], 10**6),  # body_expr_id
        (["allow_empty_rule_ids"], [10**6]),
    ],
)
def test_deserialize_grammar_rejects_out_of_range(path, value):
    obj = json.loads(construct_grammar().serialize_json())
    _set_path(obj, path, value)
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.Grammar.deserialize_json(json.dumps(obj))


def test_deserialize_grammar_rejects_rule_ref_out_of_range():
    obj = json.loads(construct_grammar().serialize_json())
    data, indptr = obj["grammar_expr_data"], obj["grammar_expr_indptr"]
    # Every expr is stored as [type, length, data...]; type 4 is a rule reference.
    rule_ref_starts = [start for start in indptr if data[start] == 4]
    assert rule_ref_starts
    data[rule_ref_starts[0] + 2] = 10**6
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.Grammar.deserialize_json(json.dumps(obj))


@pytest.mark.parametrize(
    "path, value",
    [
        (["grammar", "per_rule_fsms"], []),  # optimized grammar without per-rule FSMs
        (["grammar", "complete_fsm"], None),
        (["grammar", "complete_fsm", "edges", "data_", 0, 2], 10**6),  # edge target
        (["grammar", "complete_fsm", "edges", "indptr_"], [0]),  # CSR does not cover the data
        (["grammar", "complete_fsm", "edge_num"], 0),
        (["grammar", "per_rule_fsms", 0, 0, 1], 10**6),  # start state
        (["grammar", "per_rule_fsms", 0, 0, 2], [10**6]),  # end states
    ],
)
def test_deserialize_compiled_grammar_rejects_corrupted_fsm(path, value):
    compiled_grammar, tokenizer_info = construct_compiled_grammar()
    obj = json.loads(compiled_grammar.serialize_json())
    _set_path(obj, path, value)
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.CompiledGrammar.deserialize_json(json.dumps(obj), tokenizer_info)


@pytest.mark.parametrize(
    "fields",
    [
        {"accepted_indices": [10**6]},
        {"rejected_indices": [-1]},
        {"uncertain_indices": [10**6]},
        {"store_type": 7},
        {"accepted_bitset": [64, 2]},  # declares 2 words but provides none
        {"store_type": 2, "accepted_bitset": [1, 1, 0]},  # bitset smaller than vocab_size
    ],
)
def test_deserialize_compiled_grammar_rejects_corrupted_mask(fields):
    compiled_grammar, tokenizer_info = construct_compiled_grammar()
    obj = json.loads(compiled_grammar.serialize_json())
    obj["adaptive_token_mask_cache"][0][1].update(fields)
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.CompiledGrammar.deserialize_json(json.dumps(obj), tokenizer_info)


@pytest.mark.parametrize(
    "path, value",
    [
        (["vocab_size"], 3),  # smaller than the number of real tokens
        (["sorted_decoded_vocab", 0, 0], 10**6),
        (["trie_subtree_nodes_range"], []),
        (["stop_token_ids"], [10**6]),
        (["special_token_ids"], [-1]),
    ],
)
def test_deserialize_tokenizer_info_rejects_out_of_range(path, value):
    obj = json.loads(construct_tokenizer_info().serialize_json())
    _set_path(obj, path, value)
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.TokenizerInfo.deserialize_json(json.dumps(obj))


def test_deserialized_tokenizer_info_compiles_token_edges():
    # token_id_to_sorted_vocab_index is derived data that is not serialized; compiling a grammar
    # with Token() edges against a deserialized TokenizerInfo used to read the missing array.
    tokenizer_info = construct_tokenizer_info()
    recovered = xgr.TokenizerInfo.deserialize_json(tokenizer_info.serialize_json())
    grammar = xgr.Grammar.from_ebnf('root ::= Token(2, 3) "a"\n')
    masks = []
    for info in (tokenizer_info, recovered):
        matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_grammar(grammar))
        mask = xgr.allocate_token_bitmask(1, info.vocab_size)
        matcher.fill_next_token_bitmask(mask)
        masks.append(mask.tolist())
        assert matcher.accept_token(2)
    assert masks[0] == masks[1]


@pytest.mark.thread_unsafe
def test_deserialize_deeply_nested_json_rejected():
    # The JSON parser recurses once per nesting level; the depth is bounded by the maximum
    # recursion depth and reported as an invalid JSON error.
    with xgr.max_recursion_depth(50):
        with pytest.raises(xgr.InvalidJSONError, match="Maximum recursion depth exceeded"):
            xgr.Grammar.deserialize_json("[" * 60 + "]" * 60)


if __name__ == "__main__":
    pytest.main(sys.argv)
