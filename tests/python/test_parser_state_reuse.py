import json

import pytest

import xgrammar as xgr
from xgrammar.base import _core


def _schema_and_output(tool_count=40):
    tools = []
    for index in range(tool_count):
        properties = {
            f"field_{field}": {
                "type": "string",
                "enum": [f"value_{index}_{field}_a", f"value_{index}_{field}_b"],
            }
            for field in range(2)
        }
        tools.append(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": [f"tool_{index}"]},
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                },
                "required": ["name", "parameters"],
            }
        )
    schema = {
        "type": "array",
        "minItems": 1,
        "maxItems": 1,
        "items": {"type": "object", "anyOf": tools},
    }
    output = json.dumps(
        [
            {
                "name": f"tool_{tool_count - 1}",
                "parameters": {
                    "field_0": f"value_{tool_count - 1}_0_a",
                    "field_1": f"value_{tool_count - 1}_1_a",
                },
            }
        ],
        separators=(",", ":"),
    )
    return schema, output


def test_reused_parser_states_preserve_mask_and_acceptance():
    schema, output = _schema_and_output()
    vocab = sorted(set(output)) + ["<eos>"]
    eos_id = len(vocab) - 1
    tokenizer_info = xgr.TokenizerInfo(vocab, stop_token_ids=[eos_id])
    compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=2, cache_enabled=False)
    context = compiler.compile_json_schema(schema, any_whitespace=False, separators=(",", ":"))

    matcher = xgr.GrammarMatcher(context)
    for char in output:
        assert matcher.accept_token(vocab.index(char))
    assert matcher.accept_token(eos_id)
    assert matcher.is_terminated()

    rejected = xgr.GrammarMatcher(context)
    assert rejected.accept_token(vocab.index("["))
    assert not rejected.accept_token(vocab.index("]"))

    second_context = compiler.compile_json_schema(
        schema, any_whitespace=False, separators=(",", ":")
    )
    assert context.serialize_json() == second_context.serialize_json()


def _compile_with_batch(kind, grammar, vocab, batch_size, max_threads, cache_enabled):
    tokenizer_info = xgr.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
    compiler = xgr.GrammarCompiler(
        tokenizer_info, max_threads=max_threads, cache_enabled=cache_enabled
    )
    compiler.set_mask_batch_size(batch_size)
    if kind == "json":
        context = compiler.compile_json_schema(grammar, any_whitespace=False, separators=(",", ":"))
    else:
        context = compiler.compile_grammar(xgr.Grammar.from_ebnf(grammar))
    return context.serialize_json()


def _differential_cases():
    schema, output = _schema_and_output()
    ebnf_grammars = [
        'root ::= a "!" | b "?"\n'
        'a[max_tokens=2, max_chars=3, capture="cap"] ::= [ab]*\n'
        'b ::= c | "z"\n'
        "c ::= [x-y]*",
        'root ::= TagDispatch(("<tool>", body), excludes=("bad"))\nbody ::= "abc"',
        'root ::= "a" (="b")',
        'root ::= "é" | "è" | [α-ω]*',
        'root ::= a\na ::= "x" a | "y"',
    ]
    cases = [("json", schema, sorted(set(output)) + ["<eos>"])]
    cases.extend(("ebnf", grammar, sorted(set(grammar)) + ["<eos>"]) for grammar in ebnf_grammars)
    return cases


@pytest.mark.parametrize("kind,grammar,vocab", _differential_cases())
# Small grammars need batches of 2 and 3 to exercise Reset as well as the 32-state boundary.
@pytest.mark.parametrize("batch_size", [2, 3, 31, 32, 33])
@pytest.mark.parametrize("max_threads", [1, 4])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_batch_reuse_matches_fresh_parser(
    kind, grammar, vocab, batch_size, max_threads, cache_enabled
):
    fresh = _compile_with_batch(kind, grammar, vocab, 1, max_threads, cache_enabled)
    reused = _compile_with_batch(kind, grammar, vocab, batch_size, max_threads, cache_enabled)
    assert reused == fresh


def test_mask_batch_size_rejects_non_positive_values():
    tokenizer_info = xgr.TokenizerInfo(["a", "<eos>"], stop_token_ids=[1])
    compiler = xgr.GrammarCompiler(tokenizer_info)
    for value in [0, -1]:
        with pytest.raises(ValueError, match="positive"):
            compiler.set_mask_batch_size(value)

    handle = _core.GrammarCompiler(tokenizer_info._handle, 1, False, -1, False)
    with pytest.raises(Exception, match="positive"):
        handle.set_mask_batch_size(-1)
