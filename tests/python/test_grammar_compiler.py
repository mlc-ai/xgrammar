"""This test uses the optimized JSON grammar provided by the grammar library."""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple, Union

import pytest
import torch
from pydantic import BaseModel
from tokenizer_utils import load_tokenizer

import xgrammar as xgr
from xgrammar.base import _core
from xgrammar.testing import _get_allow_empty_rule_ids


@pytest.mark.hf_token_required
def test_compiled_grammar():
    grammar = xgr.Grammar.builtin_json_grammar()
    tokenizer = load_tokenizer("meta-llama/Llama-2-7b-chat-hf")
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    compiler = xgr.GrammarCompiler(tokenizer_info)
    time_start = time.monotonic_ns()
    context = compiler.compile_grammar(grammar)
    time_end = time.monotonic_ns()
    print(f"Time to get compiled grammar: {(time_end - time_start) / 1e3} us")

    def check_matcher(matcher: xgr.GrammarMatcher):
        assert not matcher.is_terminated()
        assert not matcher.accept_string('{ name: "John" }')
        assert matcher.accept_string('{"name": "John"}')
        assert matcher.is_terminated()

    time_start = time.monotonic_ns()
    matcher_1 = xgr.GrammarMatcher(context, terminate_without_stop_token=True)
    time_end = time.monotonic_ns()
    print(f"Time to init matcher 1: {(time_end - time_start) / 1e3} us")
    check_matcher(matcher_1)
    time_start = time.monotonic_ns()
    matcher_2 = xgr.GrammarMatcher(context, terminate_without_stop_token=True)
    time_end = time.monotonic_ns()
    print(f"Time to init matcher 2: {(time_end - time_start) / 1e3} us")
    check_matcher(matcher_2)


_THREAD_COUNT_CASES = [
    (
        xgr.Grammar.from_json_schema(
            json.dumps(
                {
                    "type": "object",
                    "properties": {"a": {"type": "boolean"}, "b": {"type": "string"}},
                    "required": ["a", "b"],
                }
            )
        ),
        '{"a": true, "b": "x"}',
    ),
    # A grammar with fewer mask states than worker threads.
    (xgr.Grammar.from_ebnf('root ::= "ab"'), "ab"),
]


@pytest.mark.parametrize("grammar, text", _THREAD_COUNT_CASES)
@pytest.mark.parametrize("max_threads", (2, 8, 64))
def test_grammar_compiler_thread_count_does_not_change_masks(grammar, text, max_threads):
    """The worker threads share the mask states of a grammar among themselves. Any number of
    threads, including more threads than states, gives the masks of a single-threaded compile."""
    single_bytes = [bytes([i]) for i in range(32, 127)]
    vocab = single_bytes + [b'{"', b'": ', b'", "', b"true", b"false", b"<eos>"]
    tokenizer_info = xgr.TokenizerInfo(
        vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[len(vocab) - 1]
    )

    def masks(num_threads: int) -> List[torch.Tensor]:
        compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=num_threads, cache_enabled=False)
        matcher = xgr.GrammarMatcher(compiler.compile_grammar(grammar))
        bitmask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)
        result = []
        for byte in text.encode("utf-8"):
            matcher.fill_next_token_bitmask(bitmask)
            result.append(bitmask.clone())
            assert matcher.accept_token(byte - 32)
        matcher.fill_next_token_bitmask(bitmask)
        result.append(bitmask.clone())
        return result

    expected = masks(1)
    actual = masks(max_threads)
    assert len(actual) == len(expected)
    for step, (lhs, rhs) in enumerate(zip(actual, expected)):
        assert torch.equal(lhs, rhs), f"mask differs at step {step}"


# Test max_threads=1 since we have a special logic to avoid using ThreadPool and mutex
@pytest.mark.hf_token_required
@pytest.mark.parametrize("max_threads", (8, 1))
def test_grammar_compiler_json(max_threads):
    tokenizer = load_tokenizer("meta-llama/Llama-2-7b-chat-hf")
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    time_start = time.monotonic_ns()
    grammar_compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=max_threads)
    time_end = time.monotonic_ns()
    print(f"Time to init cached grammar compiler: {(time_end - time_start) / 1e3} us")

    def check_matcher(matcher: xgr.GrammarMatcher):
        assert not matcher.is_terminated()
        assert not matcher.accept_string('{ name: "John" }')
        assert matcher.accept_string('{"name": "John"}')
        assert matcher.is_terminated()

    time_start = time.monotonic_ns()
    compiled_grammar = grammar_compiler.compile_builtin_json_grammar()
    time_end = time.monotonic_ns()
    print(f"Time to get compiled grammar: {(time_end - time_start) / 1e3} us")
    matcher = xgr.GrammarMatcher(compiled_grammar, terminate_without_stop_token=True)
    check_matcher(matcher)

    time_start = time.monotonic_ns()
    compiled_grammar = grammar_compiler.compile_builtin_json_grammar()
    time_end = time.monotonic_ns()
    print(f"Time to get compiled grammar again: {(time_end - time_start) / 1e3} us")
    matcher = xgr.GrammarMatcher(compiled_grammar, terminate_without_stop_token=True)
    check_matcher(matcher)

    grammar_compiler.clear_cache()

    time_start = time.monotonic_ns()
    compiled_grammar = grammar_compiler.compile_builtin_json_grammar()
    time_end = time.monotonic_ns()
    print(f"Time to get compiled grammar after clear: {(time_end - time_start) / 1e3} us")
    matcher = xgr.GrammarMatcher(compiled_grammar, terminate_without_stop_token=True)
    check_matcher(matcher)


@pytest.mark.hf_token_required
def test_grammar_compiler_json_schema():
    tokenizer = load_tokenizer("meta-llama/Llama-2-7b-chat-hf")
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    grammar_compiler = xgr.GrammarCompiler(tokenizer_info)

    class MainModel(BaseModel):
        integer_field: int
        number_field: float
        boolean_field: bool
        any_array_field: List
        array_field: List[str]
        tuple_field: Tuple[str, int, List[str]]
        object_field: Dict[str, int]
        nested_object_field: Dict[str, Dict[str, int]]

    instance = MainModel(
        integer_field=42,
        number_field=3.14e5,
        boolean_field=True,
        any_array_field=[3.14, "foo", None, True],
        array_field=["foo", "bar"],
        tuple_field=("foo", 42, ["bar", "baz"]),
        object_field={"foo": 42, "bar": 43},
        nested_object_field={"foo": {"bar": 42}},
    )

    def check_with_fmt(any_whitespace, indent, separators, test_id):
        instance_str = instance.model_dump_json(indent=indent, round_trip=True)

        time_start = time.monotonic_ns()
        compiled_grammar = grammar_compiler.compile_json_schema(
            MainModel, any_whitespace=any_whitespace, indent=indent, separators=separators
        )
        time_end = time.monotonic_ns()
        print(f"Time to get compiled grammar {test_id}: {(time_end - time_start) / 1e3} us")
        matcher = xgr.GrammarMatcher(compiled_grammar, terminate_without_stop_token=True)

        assert not matcher.is_terminated()
        assert matcher.accept_string(instance_str)
        assert matcher.is_terminated()

    check_with_fmt(False, None, (",", ":"), "1")
    check_with_fmt(False, None, (",", ":"), "2")
    check_with_fmt(False, 2, None, "3")
    check_with_fmt(False, 2, (",", ": "), "4")

    check_with_fmt(True, None, (",", ":"), "5")
    check_with_fmt(True, None, (",", ":"), "6")
    check_with_fmt(True, 2, None, "7")
    check_with_fmt(True, 2, (",", ": "), "8")

    grammar_compiler.clear_cache()

    check_with_fmt(False, None, (",", ":"), "9")


grammar_expected_test_get_allow_empty_rule_ids = [
    (
        r"""root ::= rule1 rule2 | "abc"
    rule1 ::= "abc" | ""
    rule2 ::= "def" rule3 | ""
    rule3 ::= "ghi"
    """,
        [0, 1, 2],
    ),
    (
        r"""root ::= rule1 rule2 [a-z]*
    rule1 ::= "abc" | ""
    rule2 ::= "def" | ""
    """,
        [0, 1, 2],
    ),
    (
        r"""root ::= rule1 rule3
    rule1 ::= "abc" | ""
    rule2 ::= "def" | ""
    rule3 ::= rule1 rule2
    """,
        [0, 1, 2, 3],
    ),
    (
        r"""root ::= [a]* [b]* rule1
rule1 ::= [abc]* [def]*
""",
        [0, 1],
    ),
]


@pytest.mark.parametrize("grammar, expected", grammar_expected_test_get_allow_empty_rule_ids)
def test_get_allow_empty_rule_ids(grammar: str, expected: List[int]):
    grammar_compiler = xgr.GrammarCompiler(xgr.TokenizerInfo([]))
    compiled_grammar = grammar_compiler.compile_grammar(grammar)
    allow_empty_rule_ids = _get_allow_empty_rule_ids(compiled_grammar)
    assert allow_empty_rule_ids == expected


schema_instances = [
    (
        '{"type": "object","properties":{"username":{"type": "string"}},"required":["username"]}',
        '{"username":"Alice"}',
    ),
    (
        '{"type": "object","properties":{"age":{"type": "integer"}},"required":["age"]}',
        '{"age":30}',
    ),
    (
        '{"type": "object","properties":{"city":{"type": "string"}},"required":["city"]}',
        '{"city":"Paris"}',
    ),
    (
        '{"type": "object","properties":{"isActive":{"type": "boolean"}},"required":["isActive"]}',
        '{"isActive":true}',
    ),
    (
        '{"type": "object","properties":{"rating":{"type": "number"}},"required":["rating"]}',
        '{"rating":4.5}',
    ),
    (
        '{"type": "object","properties":{"name":{"type": "string"}},"required":["name"]}',
        '{"name":"Bob"}',
    ),
    (
        '{"type": "object","properties":{"quantity":{"type": "integer"}},"required":["quantity"]}',
        '{"quantity":10}',
    ),
    (
        '{"type": "object","properties":{"color":{"type": "string"}},"required":["color"]}',
        '{"color":"blue"}',
    ),
    (
        '{"type": "object","properties":{"temperature":{"type": "number"}},"required":["temperature"]}',
        '{"temperature":22.5}',
    ),
    (
        '{"type": "object","properties":{"isCompleted":{"type": "boolean"}},"required":["isCompleted"]}',
        '{"isCompleted":false}',
    ),
]


@pytest.mark.hf_token_required
def test_grammar_compiler_json_schema_concurrent():
    tokenizer = load_tokenizer("meta-llama/Llama-2-7b-chat-hf")
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    grammar_compiler = xgr.GrammarCompiler(tokenizer_info)

    def check_matcher(matcher: xgr.GrammarMatcher, instance_str: str):
        assert not matcher.is_terminated()
        assert matcher.accept_string(instance_str)
        assert matcher.is_terminated()

    num_schemas = len(schema_instances)
    thread_cnt = 100
    threads = []

    def compile_grammar(id: int, schema: str, instance_str: str):
        schema_id = id % num_schemas
        time_mid = time.monotonic_ns()
        print(f"Thread {id} start compile grammar {schema_id}: {(time_mid - time_start) / 1e3} us")
        compiled_grammar = grammar_compiler.compile_json_schema(
            schema, indent=None, separators=(",", ":"), strict_mode=True
        )
        time_end = time.monotonic_ns()
        print(f"Thread {id} end compile grammar {schema_id}: {(time_end - time_start) / 1e3} us")
        matcher = xgr.GrammarMatcher(compiled_grammar, terminate_without_stop_token=True)
        check_matcher(matcher, instance_str)

    time_start = time.monotonic_ns()
    for i in range(thread_cnt):
        t = threading.Thread(target=compile_grammar, args=(i, *schema_instances[i % num_schemas]))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()


@pytest.mark.hf_token_required
def test_grammar_compiler_cache_unlimited():
    tokenizer = load_tokenizer("meta-llama/Llama-3.1-8B-Instruct")
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)

    def make_schema(name_str: str):
        return {
            "properties": {name_str: {"type": "string"}},
            "required": [name_str],
            "type": "object",
        }

    MB = 1024 * 1024

    # Default no limit
    grammar_compiler = xgr.GrammarCompiler(tokenizer_info)
    assert grammar_compiler.cache_limit_bytes == -1  # No limit (default, -1)
    assert grammar_compiler.get_cache_size_bytes() == 0  # No memory usage
    sum_single = 0
    for i in range(10):
        schema = make_schema(f"name_{i}")
        compiled_grammar = grammar_compiler.compile_json_schema(schema, strict_mode=True)
        sum_single += compiled_grammar.memory_size_bytes
        memory_usage = grammar_compiler.get_cache_size_bytes()
        print(f"Cache memory usage after {i + 1} schemas: {memory_usage / MB:.3f} MB / unlimited")

    old_size = grammar_compiler.get_cache_size_bytes()
    grammar_compiler.compile_json_schema(make_schema("name_0"), strict_mode=True)
    assert grammar_compiler.get_cache_size_bytes() == old_size


@pytest.mark.hf_token_required
def test_grammar_compiler_cache_limited():
    tokenizer = load_tokenizer("meta-llama/Llama-3.1-8B-Instruct")
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)

    def make_schema(name_str: str):
        return {
            "properties": {name_str: {"type": "string"}},
            "required": [name_str],
            "type": "object",
        }

    MB = 1024 * 1024

    # with a 2MB limit
    limit = int(2 * MB)
    grammar_compiler = xgr.GrammarCompiler(tokenizer_info, cache_limit_bytes=limit)
    assert grammar_compiler.cache_limit_bytes == limit
    assert grammar_compiler.get_cache_size_bytes() == 0
    sum_single = 0
    for i in range(10):
        schema = make_schema(f"name_{i}")
        compiled_grammar = grammar_compiler.compile_json_schema(schema, strict_mode=True)
        sum_single += compiled_grammar.memory_size_bytes
        memory_usage = grammar_compiler.get_cache_size_bytes()
        print(
            f"Cache memory usage after {i + 1} schemas: {memory_usage / MB:.3f} MB / {limit / MB:.3f} MB"
        )

    # Test clear_cache
    grammar_compiler.clear_cache()
    assert grammar_compiler.get_cache_size_bytes() == 0


@pytest.mark.hf_token_required
def test_grammar_compiler_crossing_cache_same_grammar():
    grammar = xgr.Grammar.builtin_json_grammar()
    tokenizer = load_tokenizer("meta-llama/Llama-2-7b-chat-hf")
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    compiler = xgr.GrammarCompiler(tokenizer_info)
    time_start = time.monotonic_ns()
    contexta = compiler.compile_grammar(grammar)
    time_end = time.monotonic_ns()
    print(f"Compile time: {(time_end - time_start) / 1e6} ms")
    compiler = xgr.GrammarCompiler(tokenizer_info)
    time_start = time.monotonic_ns()
    contextb = compiler.compile_grammar(grammar)
    time_end = time.monotonic_ns()
    print(f"Compile time: {(time_end - time_start) / 1e6} ms")
    assert contexta.serialize_json() == contextb.serialize_json()


@pytest.mark.hf_token_required
def test_grammar_compiler_crossing_cache_different_grammar_with_same_fsm():
    grammar_a = """
    root ::= "{" string "}"
    string ::= "\\"" [^"]* "\\"" | "'" [^']* "'"
    """
    grammar_b = """
    root ::= "[" string "]"
    string ::= "\\"" [^"]* "\\"" | "'" [^']* "'"
    """

    tokenizer = load_tokenizer("meta-llama/Llama-2-7b-chat-hf")
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    compiler = xgr.GrammarCompiler(tokenizer_info)

    time_start = time.monotonic_ns()
    _ = compiler.compile_grammar(grammar_a)
    time_end = time.monotonic_ns()
    print(f"Grammar A compiled in {(time_end - time_start) / 1e6} ms")

    time_start = time.monotonic_ns()
    contextb = compiler.compile_grammar(grammar_b)
    time_end = time.monotonic_ns()
    print(f"Grammar B compiled in {(time_end - time_start) / 1e6} ms")

    compiler.clear_cache()

    time_start = time.monotonic_ns()
    contextb_without_cache = compiler.compile_grammar(grammar_b)
    time_end = time.monotonic_ns()
    print(f"Grammar B recompiled in {(time_end - time_start) / 1e6} ms")
    assert (
        contextb.serialize_json() == contextb_without_cache.serialize_json()
    ), "Cached and non-cached compilations should yield the same result."


HASHER_GRAPH_CASES = [
    (
        """
root ::= first
first ::= "a" second
second ::= "b" third
third ::= "c"
""",
        ["abc"],
        ["", "ab", "abd"],
    ),
    (
        """
root ::= left | right
left ::= "a" leaf
right ::= "b" leaf
leaf ::= "c"
""",
        ["ac", "bc"],
        ["a", "b", "cc"],
    ),
    (
        """
root ::= node
node ::= "a" node | "z"
""",
        ["z", "az", "aaaz"],
        ["", "a", "za"],
    ),
    (
        """
root ::= "s" outer
outer ::= "a" middle | "z"
middle ::= "b" inner
inner ::= "c" outer | "d"
""",
        ["sz", "sabd", "sabcz", "sabcabd"],
        ["", "s", "sab", "sabc"],
    ),
    (
        """
root ::= pair
pair ::= leaf leaf | leaf
leaf ::= "x" | "y"
""",
        ["x", "y", "xx", "xy", "yx", "yy"],
        ["", "xxx", "z"],
    ),
    (
        """
root ::= item {2, 3}
item ::= "a" | "bc"
""",
        ["aa", "abc", "bca", "bcbc", "aaa", "abca"],
        ["", "a", "bc", "aaaa"],
    ),
]


def _compiled_accepts(compiled_grammar: xgr.CompiledGrammar, input_str: str) -> bool:
    matcher = xgr.GrammarMatcher(compiled_grammar, terminate_without_stop_token=True)
    return matcher.accept_string(input_str) and matcher.is_terminated()


def _mask_trace(
    compiled_grammar: xgr.CompiledGrammar, input_str: Union[str, List[Union[str, int]]]
):
    matcher = xgr.GrammarMatcher(compiled_grammar, terminate_without_stop_token=True)
    bitmask = xgr.allocate_token_bitmask(1, compiled_grammar.tokenizer_info.vocab_size)
    trace = []
    for char in input_str:
        xgr.reset_token_bitmask(bitmask)
        need_apply = matcher.fill_next_token_bitmask(bitmask)
        trace.append((need_apply, bitmask.clone()))
        if isinstance(char, int):
            assert matcher.accept_token(char)
        else:
            assert matcher.accept_string(char)
    assert matcher.is_terminated()
    return trace


@pytest.mark.parametrize("dynamic", [False, True])
def test_grammar_compiler_binding_constructor(dynamic):
    """The single native constructor receives the Python wrapper's explicit flag."""
    tokenizer_info = xgr.TokenizerInfo(["a", "b", "ab"], stop_token_ids=[])
    compiler_handle = _core.GrammarCompiler(tokenizer_info._handle, 1, True, -1, dynamic)
    compiled = xgr.CompiledGrammar._create_from_handle(compiler_handle.compile_regex("ab"))
    matcher = xgr.GrammarMatcher(compiled)
    initial_size = compiled.memory_size_bytes
    matcher.fill_next_token_bitmask(xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size))
    assert (compiled.memory_size_bytes > initial_size) == dynamic


@pytest.mark.parametrize(
    "grammar_str,accepted_inputs,rejected_inputs",
    HASHER_GRAPH_CASES,
    ids=["chain", "diamond", "self-cycle", "cycle-with-tail", "duplicate-referee", "repeat"],
)
def test_grammar_fsm_hasher_worklist_graphs(
    grammar_str: str, accepted_inputs: List[str], rejected_inputs: List[str]
):
    """Compare cache and threading paths across the hasher's graph corner cases."""
    tokenizer_info = xgr.TokenizerInfo(["a", "b", "c", "d", "s", "x", "y", "z", "ab", "bc", "abc"])
    compiled_variants = [
        xgr.GrammarCompiler(tokenizer_info, max_threads=1, cache_enabled=False).compile_grammar(
            grammar_str
        ),
        xgr.GrammarCompiler(tokenizer_info, max_threads=1, cache_enabled=True).compile_grammar(
            grammar_str
        ),
        xgr.GrammarCompiler(tokenizer_info, max_threads=8, cache_enabled=True).compile_grammar(
            grammar_str
        ),
        xgr.GrammarCompiler(
            tokenizer_info, max_threads=1, cache_enabled=False, enable_dynamic_compilation=True
        ).compile_grammar(grammar_str),
        xgr.GrammarCompiler(
            tokenizer_info, max_threads=8, cache_enabled=True, enable_dynamic_compilation=True
        ).compile_grammar(grammar_str),
    ]

    for compiled in compiled_variants:
        for input_str in accepted_inputs:
            assert _compiled_accepts(compiled, input_str)
        for input_str in rejected_inputs:
            assert not _compiled_accepts(compiled, input_str)

    expected_trace = _mask_trace(compiled_variants[0], accepted_inputs[0])
    for compiled in compiled_variants[1:]:
        actual_trace = _mask_trace(compiled, accepted_inputs[0])
        assert len(actual_trace) == len(expected_trace)
        for (expected_apply, expected_mask), (actual_apply, actual_mask) in zip(
            expected_trace, actual_trace
        ):
            assert actual_apply == expected_apply
            torch.testing.assert_close(actual_mask, expected_mask, rtol=0, atol=0)


CROSSING_CACHE_DIFFERENT_FSM_CASES = [
    (
        'root ::= "(" r ")"\nr ::= [0-3] "x" | "y"',
        'root ::= "(" r ")"\nr ::= [1-t] "x" | "y"',
        "(ax)",
    ),
    (
        'root ::= "(" s ")"\ns ::= "\\"" [^"\\\\\\r\\n]{0,64} "\\""',
        'root ::= "(" s ")"\ns ::= "\\"" [^"\\\\\\r\\n]{1,129} "\\""',
        '("a")',
    ),
    (
        'root ::= "(" r [0-9a-z] ")" | "(" r "y" ")"\nr ::= ("x" | "yy") (=[0-3])',
        'root ::= "(" r [0-9a-z] ")" | "(" r "y" ")"\nr ::= ("x" | "yy") (=[1-t])',
        "(xa)",
    ),
    (
        'root ::= "(" r ")"\nr ::= s | "x" s | "x0y"\ns ::= "a" | "yy" | "a" s',
        'root ::= "(" r ")"\nr ::= s | "x0" s | "x0y"\ns ::= "a" | "yy" | "a" s',
        "(x0a)",
    ),
    (
        'root ::= "(" r ")"\nr ::= "a" Token(4) | "0"',
        'root ::= "(" r ")"\nr ::= "a" Token(5) | "0"',
        ["(", "a", 5, ")"],
    ),
    (
        'root ::= "(" r "x" [c-d] ")"\nr ::= "q" (="x" [c-d])',
        'root ::= "(" r "x\\x01\\x00\\x63\\x64" ")"\nr ::= "q" (="x\\x01\\x00\\x63\\x64")',
        ["(", 11, "\x00", "c", "d", ")"],
    ),
    (
        'root ::= "(" r z ")"\nr ::= "q" (=z)\n'
        'v ::= "[" w "]" | "a"\nw ::= v | "{" z "}"\nz ::= w | "b"',
        'root ::= "(" r z ")"\nr ::= "q" (=z)\n'
        'v ::= "[" w "]" | "0"\nw ::= v | "{" z "}"\nz ::= w | "b"',
        "(q0)",
    ),
    ('root ::= "(" r ")"\nr ::= [a-x]* "x"', 'root ::= "(" r ")"\nr[lazy] ::= [a-x]* "x"', "(ax)"),
    (
        'root ::= "(" r ")"\nr ::= z | "qx"\n'
        'v ::= "q" w "]" | "a"\nw ::= v | "{" z "}"\nz ::= w | "b"',
        'root ::= "(" r ")"\nr ::= z | "qx"\n'
        'v ::= "q" w "]" | "0"\nw ::= v | "{" z "}"\nz ::= w | "b"',
        "(q0])",
    ),
    (
        'root ::= "(" r ")"\nr ::= x "b" | "aq" r | "az"\nx ::= r "c" | y\ny ::= x "d" | "a"',
        'root ::= "(" r ")"\nr ::= x "b" | "aq" r | "az"\nx ::= r "c" | y\ny ::= x "d" | "0"',
        "(aq0b)",
    ),
]


@pytest.mark.parametrize(
    "grammar_a,grammar_b,input_str",
    CROSSING_CACHE_DIFFERENT_FSM_CASES,
    ids=[
        "character-range",
        "repeat-bounds",
        "lookahead",
        "rule-edge-source",
        "token-edge",
        "lookahead-expr-boundary",
        "lookahead-rule-ref",
        "lazy",
        "partial-hash-start-state",
        "partial-hash-self-reference",
    ],
)
def test_grammar_compiler_crossing_cache_different_fsm(
    grammar_a: str, grammar_b: str, input_str: Union[str, List[Union[str, int]]]
):
    """A grammar must not reuse the token masks of another grammar whose rule differs only in
    small integers (character ranges, repetition bounds), in the state a rule reference leaves,
    in the tokens of a token edge, or in where one lookahead element ends: their FSM hashes used to
    collide. Nor may it reuse them for a lookahead that references a rule with a partial hash, which
    leaves out a rule referenced at its start state, or for a rule that differs only in being lazy.
    The start state of a rule with a partial hash must not reuse them either: its mask includes the
    tokens of that left-out rule, and so do the masks of every state of such a rule that references
    itself."""
    tokenizer_info = xgr.TokenizerInfo(
        ["(", ")", "a", "0", "x", "y", '"', '""', "xa", "x0", "q", "qx\x01", "qa", "q0"]
    )
    compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=1, cache_enabled=True)
    compiler.compile_grammar(grammar_a)
    cached = compiler.compile_grammar(grammar_b)
    fresh = xgr.GrammarCompiler(tokenizer_info, max_threads=1, cache_enabled=False).compile_grammar(
        grammar_b
    )

    expected_trace = _mask_trace(fresh, input_str)
    actual_trace = _mask_trace(cached, input_str)
    for (expected_apply, expected_mask), (actual_apply, actual_mask) in zip(
        expected_trace, actual_trace
    ):
        assert actual_apply == expected_apply
        torch.testing.assert_close(actual_mask, expected_mask, rtol=0, atol=0)


def test_grammar_compiler_cache_regex_large_repeat():
    """A regex with a large bounded repetition references the rule built for the repeated element
    only through an fsm edge. The hasher must still hash that rule first and fold its hash into
    the referrer's, so regexes that differ only in the repeated element get their own masks.
    Issue #957."""
    vocab = ['"', "x", "xa", "x1", "a", "1"]
    tokenizer_info = xgr.TokenizerInfo(vocab, xgr.VocabType.RAW)
    schema_a = json.dumps({"type": "string", "pattern": r"^x[a-z]{129}$"})
    schema_b = json.dumps({"type": "string", "pattern": r"^x[0-9]{129}$"})
    compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=1, cache_enabled=True)
    compiler.compile_json_schema(schema_a)
    cached = compiler.compile_json_schema(schema_b)
    fresh = xgr.GrammarCompiler(
        tokenizer_info, max_threads=1, cache_enabled=False
    ).compile_json_schema(schema_b)

    input_tokens = [vocab.index(token) for token in ['"', "x1"] + ["1"] * 128 + ['"']]
    expected_trace = _mask_trace(fresh, input_tokens)
    actual_trace = _mask_trace(cached, input_tokens)
    for (expected_apply, expected_mask), (actual_apply, actual_mask) in zip(
        expected_trace, actual_trace
    ):
        assert actual_apply == expected_apply
        torch.testing.assert_close(actual_mask, expected_mask, rtol=0, atol=0)


def test_sharded_rule_cache_concurrent_compilation():
    """Propagate worker failures while exercising concurrent cache lookup and insertion."""
    tokenizer_info = xgr.TokenizerInfo(["a", "b", "c", "d", "x", "y", "z", "ab", "bc"])
    cache_limit = 4 * 1024 * 1024
    compiler = xgr.GrammarCompiler(
        tokenizer_info, max_threads=4, cache_enabled=True, cache_limit_bytes=cache_limit
    )
    cases = HASHER_GRAPH_CASES[:5]

    def compile_and_check(index: int) -> None:
        grammar_str, accepted_inputs, rejected_inputs = cases[index % len(cases)]
        compiled = compiler.compile_grammar(grammar_str)
        assert _compiled_accepts(compiled, accepted_inputs[0])
        assert not _compiled_accepts(compiled, rejected_inputs[0])

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(compile_and_check, i) for i in range(32)]
        for future in futures:
            future.result()

    assert 0 < compiler.get_cache_size_bytes() <= cache_limit
    size_before_reuse = compiler.get_cache_size_bytes()
    for index in range(len(cases)):
        compile_and_check(index)
    assert compiler.get_cache_size_bytes() == size_before_reuse

    compiler.clear_cache()
    assert compiler.get_cache_size_bytes() == 0


if __name__ == "__main__":
    pytest.main(sys.argv)
