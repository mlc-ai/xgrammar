"""Tests for get_structural_tag_for_model and generated structural tags."""

import copy
import json
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple

import pytest
from tokenizer_utils import load_tokenizer

import xgrammar as xgr
from xgrammar.builtin_structural_tag import (
    _bind_marker_tokens,
    _inkling_2_arguments_schema,
    _resolve_json_pointer,
    _structural_tag_marker_tokens,
    _structural_tag_registry,
    get_cohere_structural_tag,
    get_deepseek_r1_structural_tag,
    get_deepseek_v3_1_structural_tag,
    get_deepseek_v3_2_structural_tag,
    get_deepseek_v4_1_structural_tag,
    get_deepseek_v4_structural_tag,
    get_gemma_4_structural_tag,
    get_glm_4_7_structural_tag,
    get_harmony_structural_tag,
    get_kimi_k3_structural_tag,
    get_kimi_structural_tag,
    get_llama_structural_tag,
    get_minimax_m3_structural_tag,
    get_minimax_structural_tag,
    get_model_structural_tag,
    get_qwen_3_5_structural_tag,
    get_qwen_3_coder_structural_tag,
    get_qwen_3_structural_tag,
    normalize_tool_choice,
)
from xgrammar.openai_tool_call_schema import BuiltinToolParam, FunctionToolParam
from xgrammar.structural_tag import (
    AnyTextFormat,
    AnyTokensFormat,
    ConstStringFormat,
    DispatchFormat,
    JSONSchemaFormat,
    OptionalFormat,
    RepeatFormat,
    SequenceFormat,
    StructuralTag,
    TagFormat,
    TokenFormat,
    TokenTriggeredTagsFormat,
    TriggeredTagsFormat,
)
from xgrammar.testing import _is_grammar_accept_string


def _input_dict_to_get_stag_kwargs(format_type: str, input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Convert input_dict (used by old template function API) to kwargs for get_structural_tag_for_model."""
    tools = input_dict.get("tools", [])
    if isinstance(tools, list):
        tools = list(tools)
    builtin_tools = input_dict.get("builtin_tools", [])
    if not isinstance(builtin_tools, list):
        tools = builtin_tools
        builtin_tools = []
    for builtin_tool in builtin_tools:
        function = builtin_tool.get("function", {})
        tools.append(
            {
                "type": function.get("name"),
                "name": function.get("name"),
                "parameters": function.get("parameters"),
            }
        )
    tool_choice = input_dict.get("tool_choice", "auto")
    if tool_choice == "forced":
        tool_choice = {
            "type": "function",
            "function": {"name": input_dict.get("forced_function_name")},
        }
    return {
        "model": format_type,
        "tools": tools,
        "reasoning": input_dict.get("reasoning", True),
        "tool_choice": tool_choice,
    }


# ---------- Fixtures / Helpers ----------


class Profiler:
    def __init__(self, tokenizer_id: str):
        tokenizer = load_tokenizer(tokenizer_id, use_fast=True, trust_remote_code=True)
        self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
        self.compiler = xgr.GrammarCompiler(
            self.tokenizer_info, max_threads=16, cache_enabled=False
        )

    def profile_stag(self, structural_tag: StructuralTag, instance: str):
        time_begin = time.monotonic_ns()
        compiled_grammar = self.compiler.compile_structural_tag(structural_tag)
        time_end = time.monotonic_ns()
        compiler_duration = time_end - time_begin
        print(f"Compiling structural tag {structural_tag.format}")
        print(f"Compile time: {compiler_duration / 1000 / 1000} ms")
        matcher = xgr.GrammarMatcher(compiled_grammar)
        token_bitmask = xgr.allocate_token_bitmask(1, self.tokenizer_info.vocab_size)
        print(f"Matching instance: {instance}")
        for char in instance:
            matcher.accept_string(char)
            time_begin = time.monotonic_ns()
            matcher.fill_next_token_bitmask(token_bitmask)
            time_end = time.monotonic_ns()
            duration = time_end - time_begin
            print(f"Time to generate mask: {duration / 1000} us, Character: '{char}'")


profiler: Optional[Profiler] = None
PROFILER_ON = True
tokenizer_id = "meta-llama/Llama-3.1-8B-Instruct"


@pytest.fixture(autouse=True, scope="module")
def disable_profiler(request):
    global PROFILER_ON
    global profiler
    # Import shared token check from conftest (handles env vars + cached login)
    from conftest import _hf_token_available, _hf_token_explicitly_disabled

    if not _hf_token_available() or _hf_token_explicitly_disabled(request.config):
        PROFILER_ON = False
    else:
        profiler = Profiler(tokenizer_id)


def check_stag_with_instance(
    structural_tag: StructuralTag,
    instance: str,
    is_accepted: bool = True,
    debug_print: bool = False,
):
    stag_grammar = xgr.Grammar.from_structural_tag(structural_tag)
    accepted = _is_grammar_accept_string(stag_grammar, instance, debug_print=debug_print)
    assert accepted == is_accepted
    if PROFILER_ON:
        profiler.profile_stag(structural_tag, instance)


def _walk_structural_format(format_obj):
    """Yield every nested structural format object."""

    yield format_obj
    for attr_name in ("content", "format"):
        child = getattr(format_obj, attr_name, None)
        if child is not None:
            yield from _walk_structural_format(child)
    for attr_name in ("elements", "tags"):
        for child in getattr(format_obj, attr_name, []) or []:
            yield from _walk_structural_format(child)


def _collect_tag_begins(structural_tag: StructuralTag) -> List[str]:
    """Collect TagFormat begin strings from a structural tag."""

    return [
        format_obj.begin
        for format_obj in _walk_structural_format(structural_tag.format)
        if isinstance(format_obj, TagFormat) and isinstance(format_obj.begin, str)
    ]


def _collect_json_schema_values(structural_tag: StructuralTag) -> List[Any]:
    """Collect JSON schema values from nested JSONSchemaFormat nodes."""

    return [
        format_obj.json_schema
        for format_obj in _walk_structural_format(structural_tag.format)
        if isinstance(format_obj, JSONSchemaFormat)
    ]


def _collect_excludes(structural_tag: StructuralTag) -> List[List[str]]:
    """Collect every ``excludes`` list from nested formats."""

    return [
        list(format_obj.excludes)
        for format_obj in _walk_structural_format(structural_tag.format)
        if getattr(format_obj, "excludes", None) is not None
    ]


def _collect_json_schema_nodes(structural_tag: StructuralTag) -> List[JSONSchemaFormat]:
    """Collect nested JSONSchemaFormat nodes."""

    return [
        format_obj
        for format_obj in _walk_structural_format(structural_tag.format)
        if isinstance(format_obj, JSONSchemaFormat)
    ]


# ---------- Shared tool definitions ----------

SIMPLE_SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}


def make_tools(names: List[str], schema: Dict[str, Any] = SIMPLE_SCHEMA) -> List[Dict[str, Any]]:
    return [{"function": {"name": n, "parameters": schema}} for n in names]


# Tool lists used by instance tests (all in one place)
_tools_llama = make_tools(["t1"])
_tools_kimi = make_tools(["get_weather"])
_tools_kimi_k3 = make_tools(["get_weather"])
_tools_deepseek = make_tools(["search"])
_tools_qwen_3_coder = make_tools(["run_sql"])
_tools_qwen_3 = make_tools(["t1"])
_tools_qwen_3_5 = make_tools(["run_sql"])
_tools_harmony = make_tools(["comment_tool"])
_builtin_harmony = make_tools(["analysis_tool"])
_tools_deepseek_v3_2 = make_tools(["search"])
_tools_deepseek_v4 = make_tools(["search"])
_tools_minimax = make_tools(["search"])
_tools_minimax_m3 = make_tools(["search"])
_tools_glm_4_7 = make_tools(["search"])
_tools_cohere = make_tools(["search"])

# Two distinct tools for tool_choice=required / forced instance tests.
_tools_llama_pair = make_tools(["t1", "t2"])
_tools_kimi_pair = make_tools(["t1", "t2"])
_tools_kimi_k3_pair = make_tools(["t1", "t2"])
_tools_deepseek_pair = make_tools(["search", "alt"])
_tools_deepseek_v3_2_pair = make_tools(["search", "alt"])
_tools_deepseek_v4_pair = make_tools(["search", "alt"])
_tools_minimax_pair = make_tools(["search", "alt"])
_tools_minimax_m3_pair = make_tools(["search", "alt"])
_tools_qwen_3_coder_pair = make_tools(["run_sql", "run_py"])
_tools_qwen_3_pair = make_tools(["t1", "t2"])
_tools_qwen_3_5_pair = make_tools(["run_sql", "run_py"])
_tools_harmony_pair = make_tools(["comment_tool", "other_tool"])
_tools_glm_4_7_pair = make_tools(["search", "alt"])
_tools_cohere_pair = make_tools(["search", "alt"])
_tools_exaone_pair = make_tools(["t1", "t2"])


# ---------- Test: unknown format type ----------


def test_unknown_format():
    """get_structural_tag_for_model raises ValueError for unknown format type."""
    with pytest.raises(ValueError) as exc_info:
        get_model_structural_tag("unknown_format")
    assert "Unknown format type" in str(exc_info.value)
    assert "unknown_format" in str(exc_info.value)


def test_unknown_format_is_checked_before_tool_inputs():
    """Unknown model names are rejected before validating tool inputs."""

    with pytest.raises(ValueError) as exc_info:
        get_model_structural_tag("unknown_format", tools="not_a_list")

    assert "Unknown format type" in str(exc_info.value)
    assert "unknown_format" in str(exc_info.value)


# ---------- Test: input validation errors ----------


@pytest.mark.parametrize(("boolean_value", "mode"), [(True, "enabled"), (False, "disabled")])
def test_reasoning_boolean_aliases(boolean_value: bool, mode: Literal["enabled", "disabled"]):
    by_boolean = get_model_structural_tag("qwen_3", tools=[], reasoning=boolean_value)
    by_mode = get_model_structural_tag("qwen_3", tools=[], reasoning=mode)
    assert by_boolean == by_mode


@pytest.mark.parametrize(
    "model",
    [
        "llama",
        "kimi",
        "kimi_k3",
        "deepseek_r1",
        "deepseek_v3_1",
        "qwen_3_5",
        "qwen_3_coder",
        "qwen_3",
        "harmony",
        "deepseek_v3_2",
        "minimax",
        "minimax_m3",
        "glm_4_7",
        "deepseek_v4",
        "deepseek_v4_1",
        "cohere",
        "exaone",
        "inkling_2",
    ],
)
def test_reasoning_auto_builds_for_every_model(model: str):
    structural_tag = get_model_structural_tag(model, tools=[], reasoning="auto")
    xgr.Grammar.from_structural_tag(structural_tag)


@pytest.mark.parametrize(
    "model",
    [
        "kimi",
        "kimi_k3",
        "deepseek_r1",
        "deepseek_v3_1",
        "qwen_3_5",
        "qwen_3_coder",
        "qwen_3",
        "deepseek_v3_2",
        "minimax",
        "minimax_m3",
        "glm_4_7",
        "deepseek_v4",
        "deepseek_v4_1",
        "cohere",
        "exaone",
    ],
)
def test_reasoning_auto_uses_an_optional_complete_prefix(model: str):
    structural_tag = get_model_structural_tag(model, tools=[], reasoning="auto")
    assert isinstance(structural_tag.format, SequenceFormat)
    assert isinstance(structural_tag.format.elements[0], OptionalFormat)


@pytest.mark.parametrize(
    "model",
    [
        "kimi",
        "deepseek_r1",
        "deepseek_v3_1",
        "deepseek_v3_2",
        "deepseek_v4",
        "deepseek_v4_1",
        "glm_4_7",
    ],
)
def test_standard_reasoning_auto_accepts_complete_reasoning_or_direct_response(model: str):
    structural_tag = get_model_structural_tag(model, tools=[], reasoning="auto")
    grammar = xgr.Grammar.from_structural_tag(structural_tag)
    assert _is_grammar_accept_string(grammar, "answer")
    assert _is_grammar_accept_string(grammar, "<think>plan</think>answer")
    assert not _is_grammar_accept_string(grammar, "plan</think>answer")


def test_invalid_reasoning_mode_is_rejected():
    with pytest.raises(ValueError, match="enabled.*disabled.*auto"):
        get_model_structural_tag("qwen_3", tools=[], reasoning="invalid")  # type: ignore[arg-type]


# (format_type, input_dict, substring that must appear in the error message)
input_validation_error_cases: List[Tuple[str, Dict[str, Any], str]] = [
    # tools must be a list
    ("llama", {"tools": "not_a_list"}, "must be a list"),
    ("llama", {"tools": 123}, "must be a list"),
    # tool[function] must have "name" and "parameters"
    ("llama", {"tools": [{"function": {}}]}, "function.name"),
    ("llama", {"tools": [{"function": {"parameters": {}}}]}, "function.name"),
    # name must be string
    ("llama", {"tools": [{"function": {"name": 123, "parameters": {}}}]}, "function.name"),
    # parameters must be dict
    (
        "llama",
        {"tools": [{"function": {"name": "t1", "parameters": "not_a_dict"}}]},
        "function.parameters",
    ),
    ("llama", {"tools": [{"function": {"name": "t1", "parameters": []}}]}, "function.parameters"),
    # Legacy builtin_tools test data is converted into public tools before calling the API.
    ("harmony", {"tools": [], "builtin_tools": "not_list"}, "must be a list"),
    (
        "harmony",
        {"tools": [], "builtin_tools": [{"function": {"name": "b1", "parameters": 1}}]},
        "parameters",
    ),
]


@pytest.mark.parametrize("format_type, input_dict, error_substring", input_validation_error_cases)
def test_input_validation_errors(
    format_type: str, input_dict: Dict[str, Any], error_substring: str
):
    """get_model_structural_tag raises ValueError for invalid input."""
    with pytest.raises(ValueError) as exc_info:
        get_model_structural_tag(**_input_dict_to_get_stag_kwargs(format_type, input_dict))
    msg = str(exc_info.value)
    if ".*" in error_substring:
        assert re.search(
            error_substring, msg, re.DOTALL
        ), f"Expected match for {error_substring!r} in {msg!r}"
    else:
        assert error_substring in msg, f"Expected {error_substring!r} in {msg!r}"


@pytest.mark.parametrize(
    "kwargs, error_substring",
    [
        # Required mode needs at least one function or builtin tool after filtering.
        ({"tools": [], "tool_choice": "required"}, "required"),
        # Named function choices must reference an existing function tool.
        (
            {
                "tools": make_tools(["get_weather"]),
                "tool_choice": {"type": "function", "function": {"name": "missing"}},
            },
            "missing",
        ),
        # Builtin choices must reference an existing builtin tool type.
        (
            {
                "tools": [
                    {
                        "type": "web_search_preview",
                        "name": "browser.search",
                        "parameters": SIMPLE_SCHEMA,
                    }
                ],
                "tool_choice": {"type": "code_interpreter"},
            },
            "exactly one",
        ),
        # Builtin choices by type are ambiguous when multiple builtin tools share a type.
        (
            {
                "tools": [
                    {
                        "type": "web_search_preview",
                        "name": "browser.search",
                        "parameters": SIMPLE_SCHEMA,
                    },
                    {
                        "type": "web_search_preview",
                        "name": "browser.open",
                        "parameters": SIMPLE_SCHEMA,
                    },
                ],
                "tool_choice": {"type": "web_search_preview"},
            },
            "exactly one",
        ),
        # Allowed tool refs must reference available builtin tools.
        (
            {
                "tools": make_tools(["get_weather"]),
                "tool_choice": {
                    "type": "allowed_tools",
                    "allowed_tools": {"mode": "auto", "tools": [{"type": "web_search_preview"}]},
                },
            },
            "Allowed builtin",
        ),
    ],
)
def test_public_api_validation_errors(kwargs: Dict[str, Any], error_substring: str):
    """Public API rejects invalid tool and tool_choice combinations."""

    with pytest.raises(ValueError) as exc_info:
        get_model_structural_tag("harmony", **kwargs)
    assert error_substring in str(exc_info.value)


def test_normalize_tool_choice_named_function():
    """normalize_tool_choice returns one forced function for named choices."""

    function_tools, builtin_tools, simplified_tool_choice = normalize_tool_choice(
        tools=make_tools(["get_weather", "get_time"]),
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )

    assert [tool.function.name for tool in function_tools] == ["get_weather"]
    assert builtin_tools == []
    assert simplified_tool_choice == "forced"


def test_normalize_tool_choice_allowed_tools():
    """normalize_tool_choice filters function and builtin tools for allowed_tools."""

    function_tools, builtin_tools, simplified_tool_choice = normalize_tool_choice(
        tools=[
            *make_tools(["get_weather", "get_time"]),
            {"type": "web_search_preview", "name": "browser.search", "parameters": SIMPLE_SCHEMA},
            {"type": "code_interpreter", "name": "browser.open", "parameters": SIMPLE_SCHEMA},
        ],
        tool_choice={
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "required",
                "tools": [
                    {"type": "function", "function": {"name": "get_weather"}},
                    {"type": "web_search_preview"},
                ],
            },
        },
    )

    assert [tool.function.name for tool in function_tools] == ["get_weather"]
    assert [tool.name for tool in builtin_tools] == ["browser.search"]
    assert simplified_tool_choice == "required"


def test_normalize_tool_choice_none_clears_tools():
    """normalize_tool_choice maps public none to text-only auto."""

    function_tools, builtin_tools, simplified_tool_choice = normalize_tool_choice(
        tools=[
            *make_tools(["get_weather"]),
            {"type": "web_search_preview", "name": "browser.search", "parameters": SIMPLE_SCHEMA},
        ],
        tool_choice="none",
    )

    assert function_tools == []
    assert builtin_tools == []
    assert simplified_tool_choice == "auto"


def test_public_tool_shapes():
    """Public tools accepts dict, FunctionToolParam, and BuiltinToolParam values."""

    structural_tag = get_model_structural_tag(
        "harmony",
        tools=[
            {"type": "function", "function": {"name": "get_weather", "parameters": SIMPLE_SCHEMA}},
            FunctionToolParam(
                function={"name": "get_time", "parameters": {"type": "object", "properties": {}}}
            ),
            BuiltinToolParam(
                type="web_search_preview",
                name="browser.search",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            ),
        ],
        reasoning=False,
    )

    begins = _collect_tag_begins(structural_tag)
    assert any("get_weather" in begin for begin in begins)
    assert any("get_time" in begin for begin in begins)
    assert any("browser.search" in begin for begin in begins)
    assert xgr.Grammar.from_structural_tag(structural_tag) is not None


def test_named_choice_forces_function():
    """Named function tool_choice is normalized to one forced function tool."""

    structural_tag = get_model_structural_tag(
        "llama",
        tools=make_tools(["get_weather", "get_time"]),
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        reasoning=False,
    )

    begins = _collect_tag_begins(structural_tag)
    assert any("get_weather" in begin for begin in begins)
    assert not any("get_time" in begin for begin in begins)


def test_builtin_choice_forces_builtin():
    """Builtin tool_choice is normalized to one forced builtin tool."""

    structural_tag = get_model_structural_tag(
        "harmony",
        tools=[
            *make_tools(["get_weather"]),
            {
                "type": "web_search_preview",
                "name": "browser.search",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
            {
                "type": "code_interpreter",
                "name": "browser.open",
                "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
            },
        ],
        tool_choice={"type": "web_search_preview"},
        reasoning=False,
    )

    begins = _collect_tag_begins(structural_tag)
    assert any("browser.search" in begin for begin in begins)
    assert not any("browser.open" in begin for begin in begins)
    assert not any("get_weather" in begin for begin in begins)


def test_allowed_choice_filters_tools():
    """Allowed tools filters both function tools and builtin tools."""

    structural_tag = get_model_structural_tag(
        "harmony",
        tools=[
            *make_tools(["get_weather", "get_time"]),
            {
                "type": "web_search_preview",
                "name": "browser.search",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
            {
                "type": "code_interpreter",
                "name": "browser.open",
                "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
            },
        ],
        tool_choice={
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "auto",
                "tools": [
                    {"type": "function", "function": {"name": "get_weather"}},
                    {"type": "web_search_preview"},
                ],
            },
        },
        reasoning=False,
    )

    begins = _collect_tag_begins(structural_tag)
    assert any("get_weather" in begin for begin in begins)
    assert any("browser.search" in begin for begin in begins)
    assert not any("get_time" in begin for begin in begins)
    assert not any("browser.open" in begin for begin in begins)


def test_none_parameters_unconstrained():
    """None parameters are converted to the True JSON schema."""

    structural_tag = get_model_structural_tag(
        "llama",
        tools=[{"type": "function", "function": {"name": "ping", "parameters": None}}],
        reasoning=False,
    )

    json_schema_values = _collect_json_schema_values(structural_tag)
    assert True in json_schema_values
    assert None not in json_schema_values


def test_harmony_builtin_tool_instance():
    """Harmony builtin tools follow the browser sample shape from harmony examples."""

    structural_tag = get_model_structural_tag(
        "harmony",
        tools=[
            {
                "type": "web_search_preview",
                "name": "browser.search",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        ],
        reasoning=False,
    )

    check_stag_with_instance(
        structural_tag,
        '<|channel|>commentary to=browser.search code<|message|>{"query": "weather"}<|call|>',
        True,
    )
    check_stag_with_instance(
        structural_tag,
        '<|channel|>analysis to=browser.search<|message|>{"query": "weather"}<|call|>',
        False,
    )


def test_kimi_auto_requires_tool_calls_section():
    """Kimi auto tool calls must use the official section wrapper."""

    # Excluding special tokens in free text is what forbids a bare
    # <|tool_call_begin|> outside the <|tool_calls_section_begin|> wrapper. It is
    # on by default; passed explicitly here to make the dependency clear.
    structural_tag = get_model_structural_tag(
        "kimi", tools=_tools_kimi, reasoning=False, exclude_special_tokens=True
    )

    assert "<|tool_calls_section_begin|>" in structural_tag.model_dump_json()
    check_stag_with_instance(
        structural_tag,
        '<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"q": "v"}<|tool_call_end|><|tool_calls_section_end|>',
        True,
    )
    check_stag_with_instance(
        structural_tag,
        '<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"q": "v"}<|tool_call_end|>',
        False,
    )


# ---------- Test: kimi_k3 ----------
#
# The chat template's generation prompt already ends with the opening marker of the first
# block, so the constrained output starts *inside* that block's body:
#   reasoning=True  -> prompt ends with <|open|>think<|sep|>
#   reasoning=False -> prompt ends with <|open|>response<|sep|>
# A full reasoning-mode output is therefore (one line, split here per block):
#   ...reasoning...<|close|>think<|sep|>
#   <|open|>response<|sep|>...<|close|>response<|sep|>
#   <|open|>tools<|sep|>
#     <|open|>call tool="NAME" index="1"<|sep|>
#       <|open|>argument key="KEY" type="TYPE"<|sep|>VALUE<|close|>argument<|sep|>
#     <|close|>call<|sep|>
#   <|close|>tools<|sep|>
#   <|close|>message<|sep|>

_kimi_k3_auto_instances = [
    # Reasoning then response, no tool calls.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|>Hello!<|close|>response<|sep|>"
        "<|close|>message<|sep|>",
        True,
        id="no-tool-call",
    ),
    # An empty reasoning body is legal: the prompt already opened the block.
    pytest.param(
        "<|close|>think<|sep|>"
        "<|open|>response<|sep|>Hello!<|close|>response<|sep|>"
        "<|close|>message<|sep|>",
        True,
        id="empty-reasoning",
    ),
    # Single tool call with a single argument.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="get_weather" index="1"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|>weather in SF<|close|>argument<|sep|>'
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>",
        True,
        id="single-call",
    ),
    # Multiple parallel tool calls are joined back to back with no separator.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="get_weather" index="1"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|>SF<|close|>argument<|sep|>'
        "<|close|>call<|sep|>"
        '<|open|>call tool="get_weather" index="2"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|>LA<|close|>argument<|sep|>'
        "<|close|>call<|sep|>"
        '<|open|>call tool="get_weather" index="3"<|sep|>'
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>",
        True,
        id="parallel-calls",
    ),
    # SIMPLE_SCHEMA has no required properties, so a call without arguments is legal.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="get_weather" index="1"<|sep|>'
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>",
        True,
        id="no-arg-call",
    ),
    # A single argument with an empty raw string value.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="get_weather" index="1"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|><|close|>argument<|sep|>'
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>",
        True,
        id="empty-string-arg",
    ),
    # A complete close control must finish the argument terminator.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="get_weather" index="1"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|>'
        "a<|close|>argument text"
        "<|close|>argument<|sep|>"
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>",
        False,
        id="malformed-argument-end-in-string",
    ),
    # The model must not re-emit the think block's opening marker: the prompt sent it
    # already, so emitting it again would nest a second marker inside the reasoning text.
    pytest.param(
        "<|open|>think<|sep|>Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|>Hello!<|close|>response<|sep|>"
        "<|close|>message<|sep|>",
        False,
        id="duplicate-think-open-marker",
    ),
    # The think block must be closed before the response block starts.
    pytest.param(
        "<|open|>response<|sep|>Hello!<|close|>response<|sep|><|close|>message<|sep|>",
        False,
        id="missing-think-close",
    ),
    # A tool call outside the <|open|>tools<|sep|> section is rejected.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        '<|open|>call tool="get_weather" index="1"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|>v<|close|>argument<|sep|>'
        "<|close|>call<|sep|>"
        "<|close|>message<|sep|>",
        False,
        id="call-outside-section",
    ),
    # Unknown tool names are rejected.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="other_tool" index="1"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|>v<|close|>argument<|sep|>'
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>",
        False,
        id="unknown-tool",
    ),
    # An empty tools section is rejected (at least one call).
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>",
        False,
        id="empty-tools-section",
    ),
    # The response block is mandatory even when empty.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|><|close|>message<|sep|>", False, id="missing-response"
    ),
    # The message close marker is mandatory.
    pytest.param(
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|>Hello!<|close|>response<|sep|>",
        False,
        id="missing-message-end",
    ),
]


@pytest.mark.parametrize("instance, is_accepted", _kimi_k3_auto_instances)
def test_kimi_k3_auto_instances(instance: str, is_accepted: bool):
    """Kimi-K3 auto mode: think + response blocks plus an optional tools section."""

    structural_tag = get_model_structural_tag("kimi_k3", tools=_tools_kimi_k3, reasoning=True)
    check_stag_with_instance(structural_tag, instance, is_accepted)


def test_kimi_k3_reasoning_false_starts_inside_the_response_block():
    """reasoning=False: the prompt opens the response block, so no think block appears."""

    structural_tag = get_model_structural_tag("kimi_k3", tools=_tools_kimi_k3, reasoning=False)
    check_stag_with_instance(
        structural_tag, "Hello!<|close|>response<|sep|><|close|>message<|sep|>", True
    )
    # The response block's opening marker came from the prompt; re-emitting it is invalid.
    check_stag_with_instance(
        structural_tag,
        "<|open|>response<|sep|>Hello!<|close|>response<|sep|><|close|>message<|sep|>",
        False,
    )
    # There is no think block in this mode.
    check_stag_with_instance(
        structural_tag,
        "Some reasoning.<|close|>think<|sep|>"
        "Hello!<|close|>response<|sep|>"
        "<|close|>message<|sep|>",
        False,
    )


def test_kimi_k3_reasoning_auto_starts_before_think_or_response_block():
    """Adaptive prompts have not opened either block, so both complete paths are legal."""

    structural_tag = get_model_structural_tag("kimi_k3", tools=[], reasoning="auto")
    response = "<|open|>response<|sep|>answer<|close|>response<|sep|><|close|>message<|sep|>"
    check_stag_with_instance(structural_tag, response, True)
    check_stag_with_instance(
        structural_tag, "<|open|>think<|sep|>plan<|close|>think<|sep|>" + response, True
    )
    check_stag_with_instance(
        structural_tag, "answer<|close|>response<|sep|><|close|>message<|sep|>", False
    )


def test_kimi_k3_no_tools_rejects_tools_section():
    """Without tools the grammar must not admit a tools section at all."""

    structural_tag = get_model_structural_tag("kimi_k3", tools=[], reasoning=True)
    check_stag_with_instance(
        structural_tag,
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|>Hello!<|close|>response<|sep|>"
        "<|close|>message<|sep|>",
        True,
    )
    check_stag_with_instance(
        structural_tag,
        "Some reasoning.<|close|>think<|sep|>"
        "<|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="get_weather" index="1"<|sep|>'
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>",
        False,
    )


def test_kimi_k3_argument_type_attribute_is_pinned_to_the_schema_type():
    """Each argument's type attribute is fixed to the type its value is rendered with.

    The Kimi-K3 tool-call parser uses the attribute as a decoding switch
    (``type="string"`` keeps the raw text, anything else JSON-decodes the body), so a
    mismatched attribute would silently change the decoded argument's type. Only
    ``"number"`` is legal for an integer property: the model's renderer maps every int
    and float to ``"number"`` and never emits ``"integer"``.
    """

    tools = [
        {
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city", "days"],
                },
            }
        }
    ]
    structural_tag = get_model_structural_tag("kimi_k3", tools=tools, reasoning=False)

    def instance(city_type: str, city_value: str, days_type: str) -> str:
        return (
            "<|close|>response<|sep|>"
            "<|open|>tools<|sep|>"
            '<|open|>call tool="get_weather" index="1"<|sep|>'
            f'<|open|>argument key="city" type="{city_type}"<|sep|>'
            f"{city_value}<|close|>argument<|sep|>"
            f'<|open|>argument key="days" type="{days_type}"<|sep|>3<|close|>argument<|sep|>'
            "<|close|>call<|sep|>"
            "<|close|>tools<|sep|>"
            "<|close|>message<|sep|>"
        )

    # string -> type="string", integer -> type="number".
    check_stag_with_instance(structural_tag, instance("string", "SF", "number"), True)
    # The integer property cannot claim any other type.
    check_stag_with_instance(structural_tag, instance("string", "SF", "integer"), False)
    check_stag_with_instance(structural_tag, instance("string", "SF", "string"), False)
    check_stag_with_instance(structural_tag, instance("string", "SF", "bogus"), False)
    # Nor can the string property: tagging a JSON-looking body as a non-string type would
    # make the parser decode it into that type instead of a string.
    check_stag_with_instance(structural_tag, instance("number", "123", "number"), False)
    check_stag_with_instance(structural_tag, instance("object", '{"a":1}', "number"), False)
    check_stag_with_instance(structural_tag, instance("null", "null", "number"), False)


def test_kimi_k3_full_tool_call_with_nested_arguments_and_any_order():
    """The full call keeps only outer arguments in XTML and nested values in JSON."""

    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "options": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer"},
                    "filters": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["limit", "filters"],
                "additionalProperties": False,
            },
            "records": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "active": {"type": "boolean"}},
                    "required": ["id", "active"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["query", "options", "records"],
        "additionalProperties": False,
    }
    tools = make_tools(["process"], schema)

    def argument(key: str, type_attr: str, value: str) -> str:
        return (
            f'<|open|>argument key="{key}" type="{type_attr}"<|sep|>'
            f"{value}<|close|>argument<|sep|>"
        )

    # Reverse both the outer arguments and the properties inside JSON objects. This mirrors an
    # application supplying dictionaries in an order other than the schema declaration order.
    arguments = (
        argument("records", "array", '[{"active": true, "id": 1}]')
        + argument("options", "object", '{"filters": ["a", "b"], "limit": 2}')
        + argument("query", "string", "北京")
    )

    def full_call(args: str) -> str:
        return (
            "<|close|>response<|sep|>"
            "<|open|>tools<|sep|>"
            '<|open|>call tool="process" index="1"<|sep|>'
            f"{args}<|close|>call<|sep|>"
            "<|close|>tools<|sep|>"
            "<|close|>message<|sep|>"
        )

    any_order_tag = get_model_structural_tag(
        "kimi_k3", tools=tools, reasoning=False, any_order=True
    )
    ordered_tag = get_model_structural_tag("kimi_k3", tools=tools, reasoning=False)
    assert _collect_json_schema_nodes(any_order_tag)[0].style == "kimi_k3_xml"
    check_stag_with_instance(any_order_tag, full_call(arguments), True)
    check_stag_with_instance(ordered_tag, full_call(arguments), False)

    check_stag_with_instance(
        any_order_tag,
        full_call(arguments.replace('{"active": true, "id": 1}', '{"active": true}')),
        False,
    )
    check_stag_with_instance(
        any_order_tag,
        full_call(arguments.replace('key="options" type="object"', 'key="options" type="array"')),
        False,
    )
    # Even in the complete tools/call wrapper, nested fields must not become argument tags.
    nested_xtml = argument("limit", "number", "2") + argument("filters", "array", '["a"]')
    check_stag_with_instance(
        any_order_tag,
        full_call(arguments.replace('{"filters": ["a", "b"], "limit": 2}', nested_xtml)),
        False,
    )


def test_kimi_k3_free_form_arguments_keep_every_type_attribute():
    """Unconstrained arguments have no schema type, so every type attribute stays legal."""

    tools = [{"function": {"name": "anything", "parameters": None}}]
    structural_tag = get_model_structural_tag("kimi_k3", tools=tools, reasoning=False)

    def instance(type_attr: str, value: str) -> str:
        return (
            "<|close|>response<|sep|>"
            "<|open|>tools<|sep|>"
            '<|open|>call tool="anything" index="1"<|sep|>'
            f'<|open|>argument key="k" type="{type_attr}"<|sep|>{value}<|close|>argument<|sep|>'
            "<|close|>call<|sep|>"
            "<|close|>tools<|sep|>"
            "<|close|>message<|sep|>"
        )

    check_stag_with_instance(structural_tag, instance("string", "text"), True)
    check_stag_with_instance(structural_tag, instance("number", "42"), True)
    check_stag_with_instance(structural_tag, instance("integer", "42"), True)
    check_stag_with_instance(structural_tag, instance("boolean", "true"), True)
    check_stag_with_instance(structural_tag, instance("object", '{"a":1}'), True)
    check_stag_with_instance(structural_tag, instance("array", "[1]"), True)
    check_stag_with_instance(structural_tag, instance("null", "null"), True)
    check_stag_with_instance(structural_tag, instance("bogus", "x"), False)


@pytest.mark.parametrize(
    "tool_choice", ["auto", "required", {"type": "function", "function": {"name": "get_weather"}}]
)
def test_kimi_k3_exclude_special_tokens(tool_choice):
    """Free-text and argument strings exclude the K3 controls unless opted out."""

    on = get_model_structural_tag(
        "kimi_k3", tools=_tools_kimi_k3, reasoning=True, tool_choice=tool_choice
    )
    flat = [token for excludes in _collect_excludes(on) for token in excludes]
    assert "<|open|>" in flat
    assert "<|close|>" in flat
    nodes = _collect_json_schema_nodes(on)
    assert nodes
    assert all(node.excludes == ["<|open|>", "<|close|>", "<|sep|>"] for node in nodes)

    off = get_model_structural_tag(
        "kimi_k3",
        tools=_tools_kimi_k3,
        reasoning=True,
        tool_choice=tool_choice,
        exclude_special_tokens=False,
    )
    assert all(excludes == [] for excludes in _collect_excludes(off))
    xgr.Grammar.from_structural_tag(off)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("exclude_special_tokens", [False, True])
def test_kimi_k3_tool_argument_exclusions(nested, exclude_special_tokens):
    value_schema = {"type": "string"}
    if nested:
        value_schema = {
            "type": "object",
            "properties": {"text": value_schema},
            "required": ["text"],
            "additionalProperties": False,
        }
    schema = {"type": "object", "properties": {"q": value_schema}, "required": ["q"]}
    tag = get_model_structural_tag(
        "kimi_k3",
        tools=make_tools(["get_weather"], schema),
        reasoning="disabled",
        exclude_special_tokens=exclude_special_tokens,
    )
    grammar = xgr.Grammar.from_structural_tag(tag)

    def instance(text):
        value = json.dumps({"text": text}, ensure_ascii=False) if nested else text
        return (
            "<|close|>response<|sep|><|open|>tools<|sep|>"
            '<|open|>call tool="get_weather" index="1"<|sep|>'
            f'<|open|>argument key="q" type="{value_schema["type"]}"<|sep|>{value}'
            "<|close|>argument<|sep|><|close|>call<|sep|>"
            "<|close|>tools<|sep|><|close|>message<|sep|>"
        )

    assert _is_grammar_accept_string(grammar, instance("北京 <|close]"))
    for control in ["<|open|>", "<|close|>", "<|sep|>"]:
        assert _is_grammar_accept_string(grammar, instance(f"before{control}response")) == (
            not exclude_special_tokens
        )


def test_cohere_required_accepts_multicall_shape():
    """Cohere required tool calls accept the expected XML block with multiple calls."""

    tools = [
        {
            "function": {
                "name": "online_search",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        },
        {
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            }
        },
    ]
    structural_tag = get_model_structural_tag(
        "cohere", tools=tools, tool_choice="required", reasoning=False
    )

    valid_output = (
        "<cofl:tool_calls>"
        '<cofl:tool_call id="0" name="online_search">'
        '<cofl:value name="query" type="raw">'
        "Why did the 1940s see an influx of new names in the music of Sudan?"
        "</cofl:value>"
        "</cofl:tool_call>"
        '<cofl:tool_call id="1" name="get_weather">'
        '<cofl:value name="location" type="raw">London, UK</cofl:value>'
        "</cofl:tool_call>"
        "</cofl:tool_calls>"
    )
    wrong_tool_output = valid_output.replace('name="get_weather"', 'name="get_time"', 1)

    check_stag_with_instance(structural_tag, valid_output, True)
    check_stag_with_instance(structural_tag, wrong_tool_output, False)


def test_cohere_required_accepts_nested_params():
    """Cohere built-in tool calls accept nested dict and list parameter values."""

    tools = [
        {
            "function": {
                "name": "configure",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "config": {
                            "type": "object",
                            "properties": {
                                "mode": {"type": "string"},
                                "enabled": {"type": "boolean"},
                            },
                            "required": ["mode", "enabled"],
                        },
                        "items": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "required": ["config", "items"],
                },
            }
        }
    ]
    structural_tag = get_model_structural_tag(
        "cohere", tools=tools, tool_choice="required", reasoning=False
    )

    valid_output = (
        "<cofl:tool_calls>"
        '<cofl:tool_call id="0" name="configure">'
        '<cofl:value name="config" type="dict">'
        '<cofl:value name="mode" type="raw">fast</cofl:value>'
        '<cofl:value name="enabled" type="json">true</cofl:value>'
        "</cofl:value>"
        '<cofl:value name="items" type="list">'
        '<cofl:value type="raw">first</cofl:value>'
        '<cofl:value type="raw">second</cofl:value>'
        "</cofl:value>"
        "</cofl:tool_call>"
        "</cofl:tool_calls>"
    )
    named_list_item_output = valid_output.replace(
        '<cofl:value type="raw">first</cofl:value>',
        '<cofl:value name="0" type="raw">first</cofl:value>',
    )

    check_stag_with_instance(structural_tag, valid_output, True)
    check_stag_with_instance(structural_tag, named_list_item_output, False)


@pytest.mark.parametrize(
    "function",
    (
        pytest.param({"name": "anything"}, id="omitted-parameters"),
        pytest.param({"name": "anything", "parameters": None}, id="none-parameters"),
        pytest.param(
            {
                "name": "anything",
                "strict": False,
                "parameters": {
                    "type": "object",
                    "properties": {"only": {"type": "integer"}},
                    "required": ["only"],
                    "additionalProperties": False,
                },
            },
            id="strict-false-additional-properties-false",
        ),
        pytest.param(
            {
                "name": "anything",
                "strict": False,
                "parameters": {
                    "type": "object",
                    "properties": {"only": {"type": "integer"}},
                    "required": ["only"],
                    "additionalProperties": True,
                },
            },
            id="strict-false-additional-properties-true",
        ),
    ),
)
@pytest.mark.parametrize(
    "body, accepted",
    (
        pytest.param('<cofl:value name="text" type="raw">hello</cofl:value>', True, id="raw"),
        pytest.param(
            '<cofl:value name="count" type="json">2</cofl:value>'
            '<cofl:value name="enabled" type="json">true</cofl:value>'
            '<cofl:value name="nothing" type="json">null</cofl:value>',
            True,
            id="scalars",
        ),
        pytest.param(
            '<cofl:value name="config" type="dict">'
            '<cofl:value name="mode" type="raw">fast</cofl:value>'
            '<cofl:value name="items" type="list">'
            '<cofl:value type="json">1</cofl:value>'
            '<cofl:value type="dict">'
            '<cofl:value name="ok" type="json">true</cofl:value>'
            "</cofl:value>"
            "</cofl:value>"
            "</cofl:value>",
            True,
            id="recursive-dict",
        ),
        pytest.param(
            '<cofl:value name="items" type="list">'
            '<cofl:value type="raw">first</cofl:value>'
            '<cofl:value type="list"></cofl:value>'
            "</cofl:value>",
            True,
            id="recursive-list",
        ),
        pytest.param(
            '<cofl:value name="text" type="json">"hello"</cofl:value>',
            False,
            id="quoted-string-under-json",
        ),
        pytest.param(
            '<cofl:value name="config" type="json">{"mode":"fast"}</cofl:value>',
            False,
            id="serialized-dict",
        ),
        pytest.param(
            '<cofl:value name="items" type="list">'
            '<cofl:value name="0" type="raw">first</cofl:value>'
            "</cofl:value>",
            False,
            id="named-list-item",
        ),
        pytest.param(
            '<cofl:value type="dict">'
            '<cofl:value name="text" type="raw">hello</cofl:value>'
            "</cofl:value>",
            False,
            id="outer-dict-wrapper",
        ),
    ),
)
def test_cohere_unrestricted_tool_parameters_use_canonical_recursive_values(
    function, body: str, accepted: bool
):
    """Schemas normalized to true retain canonical recursive Cohere Any values."""

    structural_tag = get_model_structural_tag(
        "cohere",
        tools=[{"type": "function", "function": function}],
        tool_choice="required",
        reasoning=False,
    )

    output = (
        "<cofl:tool_calls>"
        '<cofl:tool_call id="0" name="anything">'
        f"{body}"
        "</cofl:tool_call>"
        "</cofl:tool_calls>"
    )
    check_stag_with_instance(structural_tag, output, accepted)


def test_cohere_reasoning_prefix_uses_end_thinking_token():
    """Cohere reasoning mode accepts reasoning text before the end-thinking token."""

    structural_tag = get_model_structural_tag(
        "cohere", tools=_tools_cohere, tool_choice="required", reasoning=True
    )
    output = (
        "I should search first.<|END_THINKING|>"
        "<cofl:tool_calls>"
        '<cofl:tool_call id="0" name="search">'
        '<cofl:value name="q" type="raw">v</cofl:value>'
        "</cofl:tool_call>"
        "</cofl:tool_calls>"
    )

    check_stag_with_instance(structural_tag, output, True)


@pytest.mark.parametrize(
    ("model", "reasoning_output", "direct_output"),
    [
        ("minimax", "<think>plan</think>\n\nanswer", "answer"),
        ("cohere", "<|START_THINKING|>plan<|END_THINKING|>answer", "answer"),
        ("exaone", "<think>plan</think>\n\nanswer", "answer"),
    ],
)
def test_custom_reasoning_auto_accepts_complete_reasoning_or_direct_response(
    model: str, reasoning_output: str, direct_output: str
):
    structural_tag = get_model_structural_tag(model, tools=[], reasoning="auto")
    check_stag_with_instance(structural_tag, reasoning_output, True)
    check_stag_with_instance(structural_tag, direct_output, True)


@pytest.mark.parametrize("model", ["qwen_3", "qwen_3_5"])
def test_qwen_reasoning_suffix_stays_inside_the_optional_prefix(model: str):
    structural_tag = get_model_structural_tag(model, tools=[], reasoning="auto")
    assert isinstance(structural_tag.format, SequenceFormat)

    optional_prefix = structural_tag.format.elements[0]
    assert isinstance(optional_prefix, OptionalFormat)
    assert isinstance(optional_prefix.content, SequenceFormat)
    assert isinstance(optional_prefix.content.elements[0], TagFormat)
    assert optional_prefix.content.elements[0].end == "</think>"
    assert optional_prefix.content.elements[1] == ConstStringFormat(value="\n\n")

    grammar = xgr.Grammar.from_structural_tag(structural_tag)
    assert _is_grammar_accept_string(grammar, "answer")
    assert _is_grammar_accept_string(grammar, "<think>reasoning</think>\n\nanswer")
    assert not _is_grammar_accept_string(grammar, "<think>reasoning</think>answer")


@pytest.mark.parametrize(
    "structural_tag_fn",
    [
        get_llama_structural_tag,
        get_kimi_structural_tag,
        get_kimi_k3_structural_tag,
        get_deepseek_r1_structural_tag,
        get_deepseek_v3_1_structural_tag,
        get_qwen_3_5_structural_tag,
        get_qwen_3_coder_structural_tag,
        get_qwen_3_structural_tag,
        get_harmony_structural_tag,
        get_deepseek_v3_2_structural_tag,
        get_deepseek_v4_structural_tag,
        get_deepseek_v4_1_structural_tag,
        get_minimax_structural_tag,
        get_glm_4_7_structural_tag,
        get_cohere_structural_tag,
        get_gemma_4_structural_tag,
    ],
)
@pytest.mark.parametrize(
    "case",
    [
        # Normal case: one function tool and one builtin tool are both available.
        {
            "tools": [
                FunctionToolParam(
                    function={
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    }
                )
            ],
            "builtin_tools": [
                BuiltinToolParam(
                    type="web_search_preview",
                    name="browser.search",
                    parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                )
            ],
            "tool_choice": "auto",
        },
        # Empty auto case: public "none" is normalized to no tools plus "auto".
        {"tools": [], "builtin_tools": [], "tool_choice": "auto"},
        # None parameters case: missing schema must become unconstrained JSON.
        {
            "tools": [FunctionToolParam(function={"name": "ping", "parameters": None})],
            "builtin_tools": [],
            "tool_choice": "auto",
        },
        # Non-strict case: strict=False ignores the provided schema.
        {
            "tools": [
                FunctionToolParam(
                    function={
                        "name": "ping",
                        "parameters": {
                            "type": "object",
                            "properties": {"message": {"type": "string"}},
                        },
                        "strict": False,
                    }
                )
            ],
            "builtin_tools": [],
            "tool_choice": "auto",
        },
        # Forced case: the top-level API has already filtered to one tool.
        {
            "tools": [FunctionToolParam(function={"name": "ping", "parameters": None})],
            "builtin_tools": [],
            "tool_choice": "forced",
        },
    ],
)
def test_specific_functions_cases(structural_tag_fn, case: Dict[str, Any]):
    """Specific functions accept normalized internal inputs from the public API."""

    structural_tag = structural_tag_fn(
        tools=case["tools"],
        builtin_tools=case["builtin_tools"],
        tool_choice=case["tool_choice"],
        reasoning="enabled",
    )
    assert isinstance(structural_tag, StructuralTag)
    xgr.Grammar.from_structural_tag(structural_tag)
    assert None not in _collect_json_schema_values(structural_tag)


# ---------- Test: exclude_special_tokens ----------

# Model keys whose built-in structural tags forbid special tokens (e.g. <think>)
# from appearing in free-text spans when the exclusion is enabled. Harmony has no
# such excludes and is covered separately.
_EXCLUDE_TOKEN_MODELS = [
    "llama",
    "kimi",
    "deepseek_r1",
    "deepseek_v3_1",
    "deepseek_v3_2",
    "deepseek_v4",
    "deepseek_v4_1",
    "qwen_3",
    "qwen_3_5",
    "minimax",
    "glm_4_7",
    "cohere",
    "exaone",
    "inkling_2",
]
_EXPECTED_EXCLUDE_TOKENS = {
    "cohere": ["<|START_THINKING|>", "<|END_THINKING|>"],
    "inkling_2": ["<|message_model|>", "<|content_text|>", "<|end_message|>"],
}


@pytest.mark.parametrize("model", _EXCLUDE_TOKEN_MODELS)
# Tools present -> TriggeredTagsFormat excludes; no tools -> AnyTextFormat excludes.
@pytest.mark.parametrize("tools", [make_tools(["search"]), []])
def test_exclude_special_tokens_default_excludes_think_tokens(model, tools):
    """By default the built-in structural tag excludes the special tokens from free text."""

    structural_tag = get_model_structural_tag(model, tools=tools, reasoning=True)
    flat = [token for excludes in _collect_excludes(structural_tag) for token in excludes]
    expected_tokens = _EXPECTED_EXCLUDE_TOKENS.get(model, ["<think>", "</think>"])
    for token in expected_tokens:
        assert token in flat
    xgr.Grammar.from_structural_tag(structural_tag)


@pytest.mark.parametrize("model", _EXCLUDE_TOKEN_MODELS)
@pytest.mark.parametrize("tools", [make_tools(["search"]), []])
def test_exclude_special_tokens_false_keeps_format_constraints(model, tools):
    """Opting out allows special tokens while retaining tool availability constraints."""

    structural_tag = get_model_structural_tag(
        model, tools=tools, reasoning=True, exclude_special_tokens=False
    )
    allowed_excludes = (
        [[], ["<｜DSML｜ calls>"]] if model == "deepseek_v4_1" and not tools else [[]]
    )
    assert all(excludes in allowed_excludes for excludes in _collect_excludes(structural_tag))
    # The less-restrictive grammar must still build.
    xgr.Grammar.from_structural_tag(structural_tag)


@pytest.mark.parametrize("flag", [False, True])
def test_exclude_special_tokens_harmony_is_no_op(flag):
    """Harmony has no special tokens to exclude, so the flag never adds excludes."""

    structural_tag = get_model_structural_tag(
        "harmony", tools=make_tools(["search"]), exclude_special_tokens=flag
    )
    assert all(excludes == [] for excludes in _collect_excludes(structural_tag))


def test_exclude_special_tokens_passed_to_specific_function():
    """The flag also reaches the model-specific builders directly via kwargs."""

    tools = [FunctionToolParam(function={"name": "search", "parameters": SIMPLE_SCHEMA})]

    off = get_qwen_3_structural_tag(tools=tools, exclude_special_tokens=False)
    assert all(excludes == [] for excludes in _collect_excludes(off))

    on = get_qwen_3_structural_tag(tools=tools, exclude_special_tokens=True)
    flat = [token for excludes in _collect_excludes(on) for token in excludes]
    assert "<think>" in flat
    assert "</think>" in flat
    assert "<tool_call>" in flat
    assert "</tool_call>" in flat


def _qwen_tool_call(model: str, arg_value: str = "NY") -> str:
    if model == "qwen_3":
        return f'<tool_call>\n{{"name": "get_weather", "arguments": {{"city": {json.dumps(arg_value)}}}}}\n</tool_call>'
    return (
        "<tool_call>\n<function=get_weather>\n"
        f"<parameter=city>{arg_value}</parameter>\n</function>\n</tool_call>"
    )


@pytest.mark.parametrize("model", ["qwen_3", "qwen_3_5", "qwen_3_coder"])
@pytest.mark.parametrize("exclude_special_tokens", [True, False])
def test_qwen_excludes_tool_call_markers(model: str, exclude_special_tokens: bool):
    """Qwen builders exclude <tool_call> and </tool_call> from reasoning, free text, and no-tool responses."""
    tools = make_tools(
        ["get_weather"],
        {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )
    call = _qwen_tool_call(model)
    allowed = not exclude_special_tokens

    # tool_choice="none" and empty tools block <tool_call> and </tool_call>.
    for choice, tool_list in [("none", tools), ("auto", [])]:
        tag = get_model_structural_tag(
            model,
            tools=tool_list,
            tool_choice=choice,
            reasoning="disabled",
            exclude_special_tokens=exclude_special_tokens,
        )
        check_stag_with_instance(tag, "plain answer", True)
        check_stag_with_instance(tag, call, allowed)
        check_stag_with_instance(tag, "stray </tool_call>", allowed)

    # Reasoning blocks exclude both <tool_call> and </tool_call>, including under forced calls.
    forced_tag = get_model_structural_tag(
        model,
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        reasoning="enabled",
        parallel_tool_calls=False,
        exclude_special_tokens=exclude_special_tokens,
    )
    check_stag_with_instance(forced_tag, f"plan</think>\n\n{call}", True)
    check_stag_with_instance(forced_tag, f"{call}</think>\n\n{call}", allowed)
    check_stag_with_instance(forced_tag, f"plan </tool_call></think>\n\n{call}", allowed)

    auto_think_tag = get_model_structural_tag(
        model,
        tools=tools,
        tool_choice="auto",
        reasoning="auto",
        exclude_special_tokens=exclude_special_tokens,
    )
    check_stag_with_instance(auto_think_tag, f"<think>{call}</think>\n\nanswer", allowed)
    check_stag_with_instance(auto_think_tag, f"<think>plan</think>\n\n{call}", True)

    # Free text around tool calls excludes stray </tool_call> while allowing valid calls and prose.
    for choice in ("auto", "required"):
        tag = get_model_structural_tag(
            model,
            tools=tools,
            tool_choice=choice,
            reasoning="disabled",
            exclude_special_tokens=exclude_special_tokens,
        )
        check_stag_with_instance(tag, call, True)
        check_stag_with_instance(tag, f"{call}\n{call}", True)
        check_stag_with_instance(tag, f"{call}\n</tool_call>", allowed)
        check_stag_with_instance(tag, f"{call}\n</tool_call>\n{call}", allowed)
        if choice == "auto":
            check_stag_with_instance(tag, "text </tool_call> more", allowed)
        if model == "qwen_3":
            check_stag_with_instance(tag, f"{call} <tool_call> not a call", False)

        # Literal marker text inside tool argument values remains unaffected.
        quoted_call = _qwen_tool_call(model, "mentions <tool_call> and </tool_call>")
        check_stag_with_instance(tag, quoted_call, True)


@pytest.mark.parametrize("model", ["qwen_3", "qwen_3_5", "qwen_3_coder"])
def test_token_markers_qwen_excludes_tool_call_tokens(model: str):
    """With token_markers=True, Qwen rejects stray dedicated tool-call tokens in reasoning and free text."""
    vocab = [bytes([i]) for i in range(256)]
    vocab.extend([b"<think>", b"</think>", b"<tool_call>", b"</tool_call>", b"<eos>"])
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, stop_token_ids=[vocab.index(b"<eos>")]))
    tok = {
        t: vocab.index(t.encode()) for t in ("<think>", "</think>", "<tool_call>", "</tool_call>")
    }

    def enc_bytes(text: str) -> List[int]:
        return list(text.encode("utf-8"))

    body = (
        '\n{"name": "get_weather", "arguments": {"city": "Leon"}}\n'
        if model == "qwen_3"
        else "\n<function=get_weather>\n<parameter=city>Leon</parameter>\n</function>\n"
    )
    atomic_call = [tok["<tool_call>"], *enc_bytes(body), tok["</tool_call>"]]

    # Auto / required free text excludes dedicated </tool_call> token while allowing spelled text.
    for choice in ("auto", "required"):
        tag = get_model_structural_tag(
            model,
            tools=_TOKEN_MARKER_TOOLS,
            tool_choice=choice,
            reasoning="disabled",
            token_markers=True,
        )
        assert isinstance(tag.format, TokenTriggeredTagsFormat)
        assert set(tag.format.exclude_tokens) == {"<think>", "</think>", "</tool_call>"}
        assert _completes(compiler, tag, atomic_call)
        assert not _accepts_tokens(compiler, tag, [*atomic_call, tok["</tool_call>"]])
        assert _completes(compiler, tag, [*atomic_call, *enc_bytes(" </tool_call>")])
        if choice == "auto":
            assert not _accepts_tokens(compiler, tag, [*enc_bytes("hi "), tok["</tool_call>"]])

    # Reasoning excludes dedicated <tool_call> and </tool_call> tokens while allowing spelled text.
    think_tag = get_model_structural_tag(
        model,
        tools=_TOKEN_MARKER_TOOLS,
        tool_choice="required",
        reasoning="enabled",
        token_markers=True,
    )
    assert isinstance(think_tag.format, SequenceFormat)
    reasoning_seq = think_tag.format.elements[0]
    assert isinstance(reasoning_seq, SequenceFormat)
    reasoning_block = reasoning_seq.elements[0]
    assert isinstance(reasoning_block, TagFormat)
    assert isinstance(reasoning_block.content, AnyTokensFormat)
    assert set(reasoning_block.content.exclude_tokens) == {
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    }
    assert _completes(
        compiler,
        think_tag,
        [
            *enc_bytes("plan <tool_call> </tool_call>"),
            tok["</think>"],
            *enc_bytes("\n\n"),
            *atomic_call,
        ],
    )
    assert not _accepts_tokens(compiler, think_tag, [*enc_bytes("plan "), tok["<tool_call>"]])
    assert not _accepts_tokens(compiler, think_tag, [*enc_bytes("plan "), tok["</tool_call>"]])

    # tool_choice="none" keeps string-level AnyTextFormat excluding all four markers.
    none_tag = get_model_structural_tag(
        model,
        tools=_TOKEN_MARKER_TOOLS,
        tool_choice="none",
        reasoning="disabled",
        token_markers=True,
    )
    assert isinstance(none_tag.format, AnyTextFormat)
    assert set(none_tag.format.excludes) == {"<think>", "</think>", "<tool_call>", "</tool_call>"}
    assert _completes(compiler, none_tag, enc_bytes("plain answer"))
    assert not _accepts_tokens(compiler, none_tag, atomic_call)
    assert not _accepts_tokens(compiler, none_tag, [*enc_bytes("hi "), tok["</tool_call>"]])


@pytest.mark.parametrize(
    "format_type, instance, is_accepted",
    [
        ("llama", '{"name": "t1", "parameters": {"q": "v"}}', True),
        (
            "kimi",
            '123<|tool_calls_section_begin|><|tool_call_begin|>functions.t1:0<|tool_call_argument_begin|>{"q": "v"}<|tool_call_end|><|tool_calls_section_end|>',
            True,
        ),
        (
            "kimi",
            '<|tool_call_begin|>functions.t1:0<|tool_call_argument_begin|>{"q": "v"}<|tool_call_end|>',
            False,
        ),
        (
            "kimi",
            '123<|tool_calls_section_begin|><|tool_call_begin|>functions.t2:0<|tool_call_argument_begin|>{"q": "v"}<|tool_call_end|><|tool_calls_section_end|>',
            False,
        ),
        (
            "deepseek_r1",
            'text<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>t1\n```json\n{"q": "v"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
            True,
        ),
        (
            "deepseek_r1",
            'text<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>t2\n```json\n{"q": "v"}\n```<｜tool▁call▁end｜>',
            False,
        ),
        (
            "deepseek_v3_2",
            '<｜DSML｜function_calls>\n<｜DSML｜invoke name="t1">\n<｜DSML｜parameter name="q" string="false">{"type": "string"}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n',
            True,
        ),
        (
            "deepseek_v3_2",
            '<｜DSML｜function_calls>\n<｜DSML｜invoke name="t2">\n<｜DSML｜parameter name="q" string="false">{"type": "string"}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n',
            False,
        ),
        (
            "deepseek_v4",
            '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="t1">\n<｜DSML｜parameter name="q" string="false">{"type": "string"}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>',
            True,
        ),
        (
            "deepseek_v4",
            '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="t2">\n<｜DSML｜parameter name="q" string="false">{"type": "string"}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>',
            False,
        ),
        (
            "minimax",
            '\n</think>\n\n\n\n<minimax:tool_call>\n<invoke name="t1">\n<parameter name="q">{"type": "string"}</parameter>\n</invoke>\n</minimax:tool_call>\n',
            True,
        ),
        (
            "minimax",
            '<minimax:tool_call>\n<invoke name="t2">\n<parameter name="q">{"type": "string"}</parameter>\n</invoke>\n</minimax:tool_call>\n',
            False,
        ),
        (
            "qwen_3_coder",
            '<tool_call>\n<function=t1>\n<parameter=q>{"type": "string"}</parameter>\n</function>\n</tool_call>',
            True,
        ),
        (
            "qwen_3_5",
            '<tool_call>\n<function=t1>\n<parameter=q>{"type": "string"}</parameter>\n</function>\n</tool_call>',
            True,
        ),
        ("qwen_3", 'text<tool_call>\n{"name": "t1", "arguments": {"q": "v"}}\n</tool_call>', True),
        ("qwen_3", 'text<tool_call>\n{"name": "t2", "arguments": {"q": "v"}}\n</tool_call>', False),
        ("qwen_3", 'text<tool_call>\n{"name": "t1", "arguments": {"q": "v"}}\n</tool_call>', True),
        ("qwen_3", 'text<tool_call>\n{"name": "t2", "arguments": {"q": "v"}}\n</tool_call>', False),
        ("exaone", 'text<tool_call>{"name": "t1", "arguments": {"q": "v"}}</tool_call>', True),
        ("exaone", 'text<tool_call>{"name": "t2", "arguments": {"q": "v"}}</tool_call>', False),
        (
            "harmony",
            '<|channel|>commentary to=functions.t1<|constrain|>json<|message|>{"q": "v"}<|call|>',
            True,
        ),
        (
            "harmony",
            '<|channel|>commentary to=functions.t2<|constrain|>json<|message|>{"q": "v"}<|call|>',
            False,
        ),
        (
            "cohere",
            "<cofl:tool_calls>"
            '<cofl:tool_call id="0" name="t1">'
            '<cofl:value name="q" type="json">123</cofl:value>'
            "</cofl:tool_call>"
            "</cofl:tool_calls>",
            True,
        ),
        (
            "cohere",
            "<cofl:tool_calls>"
            '<cofl:tool_call id="0" name="t2">'
            '<cofl:value name="q" type="json">123</cofl:value>'
            "</cofl:tool_call>"
            "</cofl:tool_calls>",
            False,
        ),
    ],
)
@pytest.mark.parametrize(
    "tool",
    [
        {
            "function": {
                "name": "t1",
                "strict": False,
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            }
        },
        # strict=False without parameters
        {"function": {"name": "t1", "strict": False}},
        # no strict, no parameters
        {"function": {"name": "t1"}},
    ],
)
def test_strict_or_missing_parameters(
    format_type: str, instance: str, is_accepted: bool, tool: Dict[str, Any]
):
    """strict=False or missing 'parameters' should still accept/reject instances correctly."""
    tools = [tool]
    # Special-token exclusion (on by default) is what makes markers appearing
    # outside their required wrapper (e.g. a bare Kimi <|tool_call_begin|>
    # without the tool-calls section) get rejected; passed explicitly here to
    # make the dependency clear.
    stag = get_model_structural_tag(
        format_type, tools=tools, reasoning=False, exclude_special_tokens=True
    )

    check_stag_with_instance(stag, instance, is_accepted)


# ---------- Test: instance positive / negative ----------

# Case: (input_dict, instances, reasoning, expected_grammar_ebnf, expected_accept_per_instance)
# input_dict may include tool_choice ("auto" | "forced" | "required") and forced_function_name (str | None).
# When expected_grammar_ebnf is empty or whitespace-only, grammar equality is skipped (fill in EBNF when ready).
InstanceCase = Tuple[Dict[str, Any], List[str], bool, List[bool]]


def run_instance_case(format_type: str, case: InstanceCase):
    """Run one instance test case (accept/reject per instance string)."""
    input_dict, instances, reasoning, expected_accept_per_instance = case
    kwargs = _input_dict_to_get_stag_kwargs(format_type, input_dict)
    kwargs["reasoning"] = reasoning
    stag = get_model_structural_tag(**kwargs)
    for j, instance in enumerate(instances):
        check_stag_with_instance(stag, instance, expected_accept_per_instance[j])


# tool_choice=required / forced: expected_grammar_ebnf left "" for manual completion.
_tool_choice_instance_cases = [
    pytest.param(
        "llama",
        (
            {"tools": _tools_llama_pair, "tool_choice": "required"},
            ["", '{"name": "t1", "parameters": {"q": "v"}}'],
            False,
            [False, True],
        ),
        id="llama-required",
    ),
    pytest.param(
        "llama",
        (
            {"tools": _tools_llama_pair, "tool_choice": "forced", "forced_function_name": "t1"},
            [
                '{"name": "t1", "parameters": {"q": "v"}}',
                '{"name": "t2", "parameters": {"q": "v"}}',
            ],
            False,
            [True, False],
        ),
        id="llama-forced",
    ),
    pytest.param(
        "kimi",
        (
            {"tools": _tools_kimi_pair, "tool_choice": "required"},
            [
                "",
                '<|tool_calls_section_begin|><|tool_call_begin|>functions.t1:0<|tool_call_argument_begin|>{"q": "v"}<|tool_call_end|><|tool_calls_section_end|>',
            ],
            False,
            [False, True],
        ),
        id="kimi-required",
    ),
    pytest.param(
        "kimi",
        (
            {"tools": _tools_kimi_pair, "tool_choice": "forced", "forced_function_name": "t1"},
            [
                '<|tool_calls_section_begin|><|tool_call_begin|>functions.t1:0<|tool_call_argument_begin|>{"q": "v"}<|tool_call_end|><|tool_calls_section_end|>',
                '<|tool_calls_section_begin|><|tool_call_begin|>functions.t2:0<|tool_call_argument_begin|>{"q": "v"}<|tool_call_end|><|tool_calls_section_end|>',
            ],
            False,
            [True, False],
        ),
        id="kimi-forced",
    ),
    pytest.param(
        "kimi_k3",
        (
            {"tools": _tools_kimi_k3_pair, "tool_choice": "required"},
            [
                # No tools section: rejected, since at least one call is required.
                "Hello!<|close|>response<|sep|><|close|>message<|sep|>",
                # One call to t1: accepted.
                "<|close|>response<|sep|>"
                "<|open|>tools<|sep|>"
                '<|open|>call tool="t1" index="1"<|sep|>'
                '<|open|>argument key="q" type="string"<|sep|>v<|close|>argument<|sep|>'
                "<|close|>call<|sep|>"
                "<|close|>tools<|sep|>"
                "<|close|>message<|sep|>",
            ],
            False,
            [False, True],
        ),
        id="kimi_k3-required",
    ),
    pytest.param(
        "kimi_k3",
        (
            {"tools": _tools_kimi_k3_pair, "tool_choice": "forced", "forced_function_name": "t1"},
            [
                # The forced tool t1: accepted.
                "<|close|>response<|sep|>"
                "<|open|>tools<|sep|>"
                '<|open|>call tool="t1" index="1"<|sep|>'
                '<|open|>argument key="q" type="string"<|sep|>v<|close|>argument<|sep|>'
                "<|close|>call<|sep|>"
                "<|close|>tools<|sep|>"
                "<|close|>message<|sep|>",
                # Any other tool: rejected.
                "<|close|>response<|sep|>"
                "<|open|>tools<|sep|>"
                '<|open|>call tool="t2" index="1"<|sep|>'
                '<|open|>argument key="q" type="string"<|sep|>v<|close|>argument<|sep|>'
                "<|close|>call<|sep|>"
                "<|close|>tools<|sep|>"
                "<|close|>message<|sep|>",
            ],
            False,
            [True, False],
        ),
        id="kimi_k3-forced",
    ),
    pytest.param(
        "deepseek_r1",
        (
            {"tools": _tools_deepseek_pair, "tool_choice": "required"},
            [
                "",
                '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n```json\n{"q": "v"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
            ],
            False,
            [False, True],
        ),
        id="deepseek_r1-required",
    ),
    pytest.param(
        "deepseek_r1",
        (
            {
                "tools": _tools_deepseek_pair,
                "tool_choice": "forced",
                "forced_function_name": "search",
            },
            [
                '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n```json\n{"q": "v"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
                '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>alt\n```json\n{"q": "v"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
            ],
            False,
            [True, False],
        ),
        id="deepseek_r1-forced",
    ),
    pytest.param(
        "deepseek_v3_2",
        (
            {"tools": _tools_deepseek_v3_2_pair, "tool_choice": "required"},
            [
                "",
                '\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name="search">\n<｜DSML｜parameter name="q" string="true">v</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜function_calls>',
            ],
            False,
            [False, True],
        ),
        id="deepseek_v3_2-required",
    ),
    pytest.param(
        "deepseek_v4",
        (
            {"tools": _tools_deepseek_v4_pair, "tool_choice": "required"},
            [
                "",
                '\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="search">\n<｜DSML｜parameter name="q" string="true">v</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜tool_calls>',
            ],
            False,
            [False, True],
        ),
        id="deepseek_v4-required",
    ),
    pytest.param(
        "deepseek_v3_2",
        (
            {
                "tools": _tools_deepseek_v3_2_pair,
                "tool_choice": "forced",
                "forced_function_name": "search",
            },
            [
                '\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name="search">\n<｜DSML｜parameter name="q" string="true">v</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜function_calls>',
                '\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name="alt">\n<｜DSML｜parameter name="q" string="true">v</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜function_calls>',
            ],
            False,
            [True, False],
        ),
        id="deepseek_v3_2-forced",
    ),
    pytest.param(
        "deepseek_v4",
        (
            {
                "tools": _tools_deepseek_v4_pair,
                "tool_choice": "forced",
                "forced_function_name": "search",
            },
            [
                '\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="search">\n<｜DSML｜parameter name="q" string="true">v</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜tool_calls>',
                '\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="alt">\n<｜DSML｜parameter name="q" string="true">v</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜tool_calls>',
            ],
            False,
            [True, False],
        ),
        id="deepseek_v4-forced",
    ),
    pytest.param(
        "minimax",
        (
            {"tools": _tools_minimax_pair, "tool_choice": "required"},
            [
                "",
                '<minimax:tool_call>\n<invoke name="search">\n<parameter name="q">v</parameter></invoke>\n</minimax:tool_call>\n',
            ],
            False,
            [False, False],
        ),
        id="minimax-required",
    ),
    pytest.param(
        "minimax",
        (
            {
                "tools": _tools_minimax_pair,
                "tool_choice": "forced",
                "forced_function_name": "search",
            },
            [
                '<minimax:tool_call>\n<invoke name="search">\n<parameter name="q">v</parameter></invoke>\n</minimax:tool_call>\n',
                '<minimax:tool_call>\n<invoke name="alt">\n<parameter name="q">v</parameter></invoke>\n</minimax:tool_call>\n',
            ],
            False,
            [False, False],
        ),
        id="minimax-forced",
    ),
    pytest.param(
        "qwen_3_coder",
        (
            {"tools": _tools_qwen_3_coder_pair, "tool_choice": "required"},
            [
                "",
                "<tool_call>\n<function=run_sql>\n<parameter=q>v</parameter>\n</function>\n</tool_call>",
            ],
            False,
            [False, True],
        ),
        id="qwen_coder-required",
    ),
    pytest.param(
        "qwen_3_coder",
        (
            {
                "tools": _tools_qwen_3_coder_pair,
                "tool_choice": "forced",
                "forced_function_name": "run_sql",
            },
            [
                "<tool_call>\n<function=run_sql>\n<parameter=q>v</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=run_py>\n<parameter=q>v</parameter>\n</function>\n</tool_call>",
            ],
            False,
            [True, False],
        ),
        id="qwen_coder-forced",
    ),
    pytest.param(
        "qwen_3",
        (
            {"tools": _tools_qwen_3_pair, "tool_choice": "required"},
            ["", '<tool_call>\n{"name": "t1", "arguments": {"q": "v"}}\n</tool_call>'],
            False,
            [False, True],
        ),
        id="qwen_3-required",
    ),
    pytest.param(
        "qwen_3",
        (
            {"tools": _tools_qwen_3_pair, "tool_choice": "forced", "forced_function_name": "t1"},
            [
                '<tool_call>\n{"name": "t1", "arguments": {"q": "v"}}\n</tool_call>',
                '<tool_call>\n{"name": "t2", "arguments": {"q": "v"}}\n</tool_call>',
            ],
            False,
            [True, False],
        ),
        id="qwen_3-forced",
    ),
    pytest.param(
        "harmony",
        (
            {"tools": _tools_harmony_pair, "tool_choice": "required"},
            [
                "",
                "plain text without channels",
                '<|channel|>commentary to=functions.comment_tool<|constrain|>json<|message|>{"q": "v"}<|call|>',
            ],
            False,
            [False, False, True],
        ),
        id="harmony-required",
    ),
    pytest.param(
        "harmony",
        (
            {
                "tools": _tools_harmony_pair,
                "tool_choice": "forced",
                "forced_function_name": "comment_tool",
            },
            [
                "",
                '<|channel|>commentary to=functions.comment_tool<|constrain|>json<|message|>{"q": "v"}<|call|>',
                '<|channel|>commentary to=functions.other_tool<|constrain|>json<|message|>{"q": "v"}<|call|>',
            ],
            False,
            [False, True, False],
        ),
        id="harmony-forced",
    ),
    pytest.param(
        "glm_4_7",
        (
            {"tools": _tools_glm_4_7_pair, "tool_choice": "required"},
            ["", "<tool_call>search<arg_key>q</arg_key><arg_value>v</arg_value></tool_call>"],
            False,
            [False, True],
        ),
        id="glm_4_7-required",
    ),
    pytest.param(
        "glm_4_7",
        (
            {
                "tools": _tools_glm_4_7_pair,
                "tool_choice": "forced",
                "forced_function_name": "search",
            },
            [
                "<tool_call>search<arg_key>q</arg_key><arg_value>v</arg_value></tool_call>",
                "<tool_call>alt<arg_key>q</arg_key><arg_value>v</arg_value></tool_call>",
            ],
            False,
            [True, False],
        ),
        id="glm_4_7-forced",
    ),
    pytest.param(
        "cohere",
        (
            {"tools": _tools_cohere_pair, "tool_choice": "required"},
            [
                "",
                "<cofl:tool_calls>"
                '<cofl:tool_call id="0" name="search">'
                '<cofl:value name="q" type="raw">v</cofl:value>'
                "</cofl:tool_call>"
                "</cofl:tool_calls>",
            ],
            False,
            [False, True],
        ),
        id="cohere-required",
    ),
    pytest.param(
        "cohere",
        (
            {
                "tools": _tools_cohere_pair,
                "tool_choice": "forced",
                "forced_function_name": "search",
            },
            [
                "<cofl:tool_calls>"
                '<cofl:tool_call id="0" name="search">'
                '<cofl:value name="q" type="raw">v</cofl:value>'
                "</cofl:tool_call>"
                "</cofl:tool_calls>",
                "<cofl:tool_calls>"
                '<cofl:tool_call id="0" name="alt">'
                '<cofl:value name="q" type="raw">v</cofl:value>'
                "</cofl:tool_call>"
                "</cofl:tool_calls>",
            ],
            False,
            [True, False],
        ),
        id="cohere-forced",
    ),
    pytest.param(
        "exaone",
        (
            {"tools": _tools_exaone_pair, "tool_choice": "required"},
            ["", '<tool_call>{"name": "t1", "arguments": {"q": "v"}}</tool_call>'],
            False,
            [False, True],
        ),
        id="exaone-required",
    ),
    pytest.param(
        "exaone",
        (
            {"tools": _tools_exaone_pair, "tool_choice": "forced", "forced_function_name": "t1"},
            [
                '<tool_call>{"name": "t1", "arguments": {"q": "v"}}</tool_call>',
                '<tool_call>{"name": "t2", "arguments": {"q": "v"}}</tool_call>',
            ],
            False,
            [True, False],
        ),
        id="exaone-forced",
    ),
]


@pytest.mark.parametrize("format_type, case", _tool_choice_instance_cases)
def test_tool_choice_instances(format_type: str, case: InstanceCase):
    """tool_choice required/forced: instance checks; fill expected EBNF in cases when ready."""
    run_instance_case(format_type, case)


_TOOLS: List[Dict[str, Any]] = [
    {"function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
]


@pytest.mark.parametrize(
    "format_type, kwargs",
    [
        ("llama", {"tools": _TOOLS}),
        ("kimi", {"tools": _TOOLS}),
        ("kimi_k3", {"tools": _TOOLS}),
        ("deepseek_r1", {"tools": _TOOLS}),
        ("qwen_3_coder", {"tools": _TOOLS}),
        ("qwen_3", {"tools": _TOOLS}),
        ("deepseek_v3_2", {"tools": _TOOLS}),
        ("deepseek_v4", {"tools": _TOOLS}),
        ("minimax", {"tools": _TOOLS}),
        (
            "harmony",
            {
                "tools": [
                    *_TOOLS,
                    {
                        "type": "builtin_get_time",
                        "name": "builtin_get_time",
                        "parameters": {"type": "object", "properties": {}},
                    },
                ]
            },
        ),
    ],
)
def test_no_parameter_tools_build_grammar(format_type: str, kwargs: Dict[str, Any]):
    """Smoke test: each built-in format can generate StructuralTag and build Grammar."""
    structural_tag = get_model_structural_tag(format_type, **kwargs)
    grammar = xgr.Grammar.from_structural_tag(structural_tag)
    assert grammar is not None


# ---------- Regression: deepseek_v3_2 / deepseek_v4 parallel invoke separator ----------
#
# The DeepSeek-V3.2 and DeepSeek-V4 chat templates render multiple tool calls
# inside a single <｜DSML｜function_calls>...</｜DSML｜function_calls> (or
# <｜DSML｜tool_calls>...) wrapper, joined by a single "\n" between
# </｜DSML｜invoke> and the next <｜DSML｜invoke>. Prior to this regression
# guard, the built-in structural tag forced a double "\n" between consecutive
# invokes (INVOKE_END's trailing "\n" plus a "\n" separator on
# TagsWithSeparatorFormat), preventing the model from emitting the
# in-distribution single-newline join under constrained decoding.

_DSML_TOOLS_PAIR = [
    {
        "function": {
            "name": "search",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        }
    },
    {
        "function": {
            "name": "alt",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        }
    },
]


def _dsml_two_call_output(block_name: str) -> str:
    """Render exactly what the official chat template emits for 2 parallel calls."""
    invoke_a = (
        '<｜DSML｜invoke name="search">\n'
        '<｜DSML｜parameter name="q" string="true">v</｜DSML｜parameter>'
        "</｜DSML｜invoke>"
    )
    invoke_b = (
        '<｜DSML｜invoke name="alt">\n'
        '<｜DSML｜parameter name="q" string="true">v</｜DSML｜parameter>'
        "</｜DSML｜invoke>"
    )
    tool_calls = "\n".join([invoke_a, invoke_b])
    return f"<｜DSML｜{block_name}>\n{tool_calls}\n</｜DSML｜{block_name}>"


@pytest.mark.parametrize(
    "model,block_name,tool_choice,prefix",
    [
        ("deepseek_v3_2", "function_calls", "auto", ""),
        ("deepseek_v3_2", "function_calls", "required", "\n\n"),
        ("deepseek_v4", "tool_calls", "auto", ""),
        ("deepseek_v4", "tool_calls", "required", "\n\n"),
    ],
    ids=[
        "deepseek_v3_2-auto-parallel",
        "deepseek_v3_2-required-parallel",
        "deepseek_v4-auto-parallel",
        "deepseek_v4-required-parallel",
    ],
)
def test_deepseek_dsml_parallel_invokes_single_newline_accepted(
    model: str, block_name: str, tool_choice: str, prefix: str
):
    """Regression: grammar must accept the chat-template's single-\\n invoke join."""
    structural_tag = get_model_structural_tag(
        model, tools=_DSML_TOOLS_PAIR, tool_choice=tool_choice, reasoning=False
    )
    grammar = xgr.Grammar.from_structural_tag(structural_tag)
    chat_template_output = prefix + _dsml_two_call_output(block_name)
    assert _is_grammar_accept_string(grammar, chat_template_output), (
        f"Grammar rejected chat-template output for {model}/{tool_choice}:\n"
        f"{chat_template_output!r}"
    )


@pytest.mark.parametrize(
    "model,block_name,tool_choice,prefix",
    [
        ("deepseek_v3_2", "function_calls", "auto", ""),
        ("deepseek_v3_2", "function_calls", "required", "\n\n"),
        ("deepseek_v4", "tool_calls", "auto", ""),
        ("deepseek_v4", "tool_calls", "required", "\n\n"),
    ],
    ids=[
        "deepseek_v3_2-auto-parallel",
        "deepseek_v3_2-required-parallel",
        "deepseek_v4-auto-parallel",
        "deepseek_v4-required-parallel",
    ],
)
def test_deepseek_dsml_parallel_invokes_double_newline_rejected(
    model: str, block_name: str, tool_choice: str, prefix: str
):
    """Regression: grammar must NOT accept the out-of-distribution double-\\n join."""
    structural_tag = get_model_structural_tag(
        model, tools=_DSML_TOOLS_PAIR, tool_choice=tool_choice, reasoning=False
    )
    grammar = xgr.Grammar.from_structural_tag(structural_tag)
    chat_template_output = prefix + _dsml_two_call_output(block_name)
    double_newline_output = chat_template_output.replace(
        "</｜DSML｜invoke>\n<｜DSML｜invoke", "</｜DSML｜invoke>\n\n<｜DSML｜invoke", 1
    )
    assert not _is_grammar_accept_string(grammar, double_newline_output), (
        f"Grammar wrongly accepted double-newline join for {model}/{tool_choice}:\n"
        f"{double_newline_output!r}"
    )


# ---------- Regression: GLM-4.7 required tool choice must allow natural termination ----------
#
# tool_choice="required" used to build the suffix with TagsWithSeparatorFormat
# (separator="", at_least_one=True), which forbids any text between or after
# tool calls. Under greedy decoding the model could not emit its end-of-turn
# token after </tool_call>, so it re-opened <tool_call> repeatedly until
# max_tokens (a runaway tool-call loop, finish_reason="length"). Using the same
# TriggeredTagsFormat as "auto" with at_least_one=True keeps the >=1-call floor
# and parallel/chained calls, while letting the model terminate with trailing
# free text (and thus its natural EOS).

_GLM_REQUIRED_TOOLS = [
    {
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    },
    {
        "function": {
            "name": "get_time",
            "parameters": {
                "type": "object",
                "properties": {"tz": {"type": "string"}},
                "required": ["tz"],
            },
        }
    },
]


def _glm_tool_call(name: str, arg: str, value: str) -> str:
    """Render a single GLM-4.7 XML tool call."""
    return f"<tool_call>{name}<arg_key>{arg}</arg_key><arg_value>{value}</arg_value></tool_call>"


@pytest.mark.parametrize("reasoning", [False, True])
def test_glm_required_allows_termination_with_trailing_text(reasoning: bool):
    """Regression: required tool calls must accept trailing free text.

    Before the fix the grammar rejected "tool_call + text", so a greedy LM could
    not stop and emitted identical tool calls until max_tokens. With the
    triggered-tags suffix the natural-termination output is accepted.
    """
    structural_tag = get_model_structural_tag(
        "glm_4_7", tools=_GLM_REQUIRED_TOOLS, tool_choice="required", reasoning=reasoning
    )
    grammar = xgr.Grammar.from_structural_tag(structural_tag)

    weather = _glm_tool_call("get_weather", "city", "Leon")
    get_time = _glm_tool_call("get_time", "tz", "EET")
    prefix = "planning the call</think>" if reasoning else ""

    # required floor: zero tool calls is never accepted.
    assert not _is_grammar_accept_string(
        grammar, prefix + ""
    ), "glm_4_7 required must reject zero tool calls"
    # single and parallel tool calls are accepted (floor + multi-call preserved).
    assert _is_grammar_accept_string(grammar, prefix + weather)
    assert _is_grammar_accept_string(grammar, prefix + weather + get_time)
    # THE FIX: a tool call followed by trailing free text must be accepted so the
    # model can terminate naturally instead of looping until max_tokens.
    assert _is_grammar_accept_string(grammar, prefix + weather + " done"), (
        "glm_4_7 required rejected a tool call + trailing text; greedy decoding "
        "cannot terminate and loops until max_tokens"
    )


# ---------- Regression: required suffixes must allow termination (same bug as GLM-4.7 above) ----------

_REQUIRED_TERMINATION_TOOLS = [
    {
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        }
    },
    {
        "function": {
            "name": "get_time",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": ["timezone"],
            },
        }
    },
]

# (stag_key, one call, parallel calls or None); strings are exact chat-template renderings.
_REQUIRED_TERMINATION_CASES = [
    ("llama", '{"name": "get_weather", "parameters": {"location": "Beijing"}}', None),
    (
        "qwen_3",
        '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Beijing"}}\n</tool_call>',
        '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Beijing"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "get_time", "arguments": {"timezone": "UTC"}}\n</tool_call>',
    ),
    (
        "qwen_3_5",
        "<tool_call>\n<function=get_weather>\n<parameter=location>\nBeijing\n</parameter>\n"
        "</function>\n</tool_call>",
        "<tool_call>\n<function=get_weather>\n<parameter=location>\nBeijing\n</parameter>\n"
        "</function>\n</tool_call>\n<tool_call>\n<function=get_time>\n<parameter=timezone>\nUTC\n"
        "</parameter>\n</function>\n</tool_call>",
    ),
    (
        "exaone",
        '<tool_call>{"name": "get_weather", "arguments": {"location": "Beijing"}}</tool_call>',
        '<tool_call>{"name": "get_weather", "arguments": {"location": "Beijing"}}</tool_call>'
        '<tool_call>{"name": "get_time", "arguments": {"timezone": "UTC"}}</tool_call>',
    ),
]


@pytest.mark.parametrize("stag_key, one_call, two_calls", _REQUIRED_TERMINATION_CASES)
def test_required_allows_termination_with_trailing_text(stag_key, one_call, two_calls):
    """Required tool calls must accept trailing free text so a greedy LM can stop."""
    structural_tag = get_model_structural_tag(
        stag_key, tools=_REQUIRED_TERMINATION_TOOLS, tool_choice="required", reasoning=False
    )
    grammar = xgr.Grammar.from_structural_tag(structural_tag)

    assert not _is_grammar_accept_string(grammar, ""), f"{stag_key}: zero calls must be rejected"
    assert _is_grammar_accept_string(grammar, one_call), f"{stag_key}: single call rejected"
    if two_calls is not None:
        assert _is_grammar_accept_string(grammar, two_calls), f"{stag_key}: parallel calls rejected"
    # the fix: a call followed by trailing text must be accepted (else greedy loops to max_tokens).
    assert _is_grammar_accept_string(
        grammar, one_call + " done"
    ), f"{stag_key}: tool call + trailing text rejected"


# ---------- Test: MiniMax M3 ----------

_M3_NS = "]<]minimax[>["


def _m3_element(name: str, value: str) -> str:
    return f"{_M3_NS}<{name}>{value}{_M3_NS}</{name}>"


def _m3_invoke(name: str, body: str) -> str:
    return f'{_M3_NS}<invoke name="{name}">{body}{_M3_NS}</invoke>\n'


def _m3_tool_call(*invokes: str) -> str:
    return f"{_M3_NS}<tool_call>\n{''.join(invokes)}{_M3_NS}</tool_call>"


_M3_SEARCH_CALL = _m3_tool_call(_m3_invoke("search", _m3_element("q", "weather")))


def test_minimax_m3_reasoning_modes():
    enabled = get_model_structural_tag("minimax_m3", tools=_tools_minimax_m3, reasoning="enabled")
    check_stag_with_instance(enabled, "plan</mm:think>answer", True)
    check_stag_with_instance(enabled, "plan</mm:think>" + _M3_SEARCH_CALL, True)
    check_stag_with_instance(enabled, "answer", False)
    check_stag_with_instance(enabled, "<mm:think>plan</mm:think>answer", False)

    disabled = get_model_structural_tag("minimax_m3", tools=_tools_minimax_m3, reasoning="disabled")
    check_stag_with_instance(disabled, "answer", True)
    check_stag_with_instance(disabled, _M3_SEARCH_CALL, True)
    check_stag_with_instance(disabled, "plan</mm:think>answer", False)

    adaptive = get_model_structural_tag("minimax_m3", tools=_tools_minimax_m3, reasoning="auto")
    check_stag_with_instance(adaptive, "answer", True)
    check_stag_with_instance(adaptive, _M3_SEARCH_CALL, True)
    check_stag_with_instance(adaptive, "</mm:think>answer", True)
    check_stag_with_instance(adaptive, "</mm:think>" + _M3_SEARCH_CALL, True)
    check_stag_with_instance(adaptive, "<mm:think>plan</mm:think>answer", True)
    check_stag_with_instance(adaptive, "<mm:think>plan</mm:think>" + _M3_SEARCH_CALL, True)
    check_stag_with_instance(adaptive, "plan</mm:think>answer", False)
    check_stag_with_instance(adaptive, "</mm:think></mm:think>answer", False)
    check_stag_with_instance(adaptive, "</mm:think><mm:think>plan</mm:think>answer", False)


def test_minimax_m3_reasoning_defaults_and_validation():
    default_enabled = get_model_structural_tag("minimax_m3", tools=[])
    assert default_enabled == get_model_structural_tag("minimax_m3", tools=[], reasoning="enabled")
    assert default_enabled == get_model_structural_tag("minimax_m3", tools=[], reasoning=True)

    direct_auto = get_minimax_m3_structural_tag(tools=[])
    assert direct_auto == get_minimax_m3_structural_tag(tools=[], reasoning="auto")
    assert isinstance(direct_auto.format, SequenceFormat)
    assert isinstance(direct_auto.format.elements[0], OptionalFormat)

    direct_disabled = get_minimax_m3_structural_tag(tools=[], reasoning="disabled")
    assert not isinstance(direct_disabled.format, SequenceFormat)

    with pytest.raises(ValueError, match="reasoning"):
        get_minimax_m3_structural_tag(tools=[], reasoning="invalid")  # type: ignore[arg-type]


def test_minimax_m3_required_and_forced_tool_choice():
    required = get_model_structural_tag(
        "minimax_m3", tools=_tools_minimax_m3_pair, tool_choice="required", reasoning=False
    )
    search = _m3_invoke("search", _m3_element("q", "weather"))
    alt = _m3_invoke("alt", _m3_element("q", "time"))
    check_stag_with_instance(required, "plain text", False)
    check_stag_with_instance(required, _m3_tool_call(search), True)
    check_stag_with_instance(required, _m3_tool_call(search, alt), True)
    check_stag_with_instance(required, _m3_tool_call(search + "\n", alt), False)
    check_stag_with_instance(required, _m3_tool_call(search) + " done", True)

    forced = get_model_structural_tag(
        "minimax_m3",
        tools=_tools_minimax_m3_pair,
        tool_choice={"type": "function", "function": {"name": "alt"}},
        reasoning=False,
    )
    check_stag_with_instance(forced, _m3_tool_call(alt), True)
    check_stag_with_instance(forced, _m3_tool_call(search), False)
    check_stag_with_instance(forced, _m3_tool_call(alt, alt), False)


def test_minimax_m3_auto_without_tools_forbids_tool_calls_but_not_namespace_text():
    no_tools = get_model_structural_tag("minimax_m3", tools=[], reasoning=False)
    choice_none = get_model_structural_tag(
        "minimax_m3", tools=_tools_minimax_m3, tool_choice="none", reasoning=False
    )
    for structural_tag in (no_tools, choice_none):
        check_stag_with_instance(structural_tag, "plain " + _M3_NS + " text", True)
        check_stag_with_instance(structural_tag, _M3_SEARCH_CALL, False)


# ---------- Test: any_order propagation ----------


def _collect_any_order_flags(structural_tag: StructuralTag) -> List[bool]:
    """Collect the ``any_order`` flag of every nested JSONSchemaFormat node."""

    return [
        format_obj.any_order
        for format_obj in _walk_structural_format(structural_tag.format)
        if isinstance(format_obj, JSONSchemaFormat)
    ]


_ANY_ORDER_MODELS = [
    "llama",
    "kimi",
    "kimi_k3",
    "qwen_3",
    "qwen_3_5",
    "deepseek_r1",
    "deepseek_v3_1",
    "deepseek_v3_2",
    "deepseek_v4",
    "deepseek_v4_1",
    "minimax",
    "minimax_m3",
    "glm_4_7",
    "harmony",
    "exaone",
    "inkling_2",
]


@pytest.mark.parametrize("model", _ANY_ORDER_MODELS)
@pytest.mark.parametrize("tool_choice", ["auto", "required", "forced"])
@pytest.mark.parametrize("any_order", [True, False])
def test_any_order_applies_to_every_json_schema(model: str, tool_choice: str, any_order: bool):
    """``any_order`` is applied to every (possibly nested) JSONSchemaFormat, for all models."""
    tools = make_tools(["fn"])
    choice = (
        {"type": "function", "function": {"name": "fn"}} if tool_choice == "forced" else tool_choice
    )
    structural_tag = get_model_structural_tag(
        model, tools=tools, tool_choice=choice, any_order=any_order
    )
    flags = _collect_any_order_flags(structural_tag)
    assert flags, f"no JSONSchemaFormat found for {model}/{tool_choice}"
    assert all(flag is any_order for flag in flags)


def test_any_order_default_is_false():
    """Omitting ``any_order`` keeps the JSONSchemaFormat default (ordered)."""
    structural_tag = get_model_structural_tag("qwen_3", tools=make_tools(["fn"]))
    assert _collect_any_order_flags(structural_tag) == [False]


def test_any_order_reordered_arguments_accepted_only_when_enabled():
    """End-to-end: reordered tool-call arguments are accepted only when any_order=True."""
    tools = [
        {
            "function": {
                "name": "fn",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            }
        }
    ]
    forced = {"type": "function", "function": {"name": "fn"}}
    ordered = '<tool_call>\n{"name": "fn", "arguments": {"a": 1, "b": "x"}}\n</tool_call>'
    reordered = '<tool_call>\n{"name": "fn", "arguments": {"b": "x", "a": 1}}\n</tool_call>'

    st_ordered = get_model_structural_tag(
        "qwen_3", tools=tools, tool_choice=forced, reasoning=False
    )
    check_stag_with_instance(st_ordered, ordered, True)
    check_stag_with_instance(st_ordered, reordered, False)

    st_any_order = get_model_structural_tag(
        "qwen_3", tools=tools, tool_choice=forced, reasoning=False, any_order=True
    )
    check_stag_with_instance(st_any_order, ordered, True)
    check_stag_with_instance(st_any_order, reordered, True)


# ---------- Test: gemma_4 ----------

GEMMA4_ARGUMENT_EXCLUDES = ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"]


def _bitmask_allows(bitmask: Any, token_id: int) -> bool:
    """Return whether the token is allowed by a bitmask from fill_next_token_bitmask."""
    word = int(bitmask[0][token_id // 32].item())
    return (word >> (token_id % 32)) & 1 == 1


def test_gemma_4_uses_gemma_style_arguments():
    stag = get_model_structural_tag("gemma_4", tools=make_tools(["get_weather"]))
    nodes = _collect_json_schema_nodes(stag)
    assert nodes and all(node.style == "gemma" for node in nodes)


def test_gemma_4_arguments_in_template_key_order():
    """The chat template renders arguments with dictsort, so keys follow it, not the schema."""
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query", "limit"],
    }
    stag = get_model_structural_tag(
        "gemma_4", tools=make_tools(["search"], schema), tool_choice="required", reasoning=False
    )
    grammar = xgr.Grammar.from_structural_tag(stag)
    template_output = '<|tool_call>call:search{limit:5,query:<|"|>x<|"|>}<tool_call|>'
    schema_order = '<|tool_call>call:search{query:<|"|>x<|"|>,limit:5}<tool_call|>'
    assert _is_grammar_accept_string(grammar, template_output)
    assert not _is_grammar_accept_string(grammar, schema_order)


def test_gemma_4_single_token_delimiter_walk():
    """Gemma-4's <|"|> / <|tool_call> markers are single tokens in the real tokenizer.

    Compile the gemma_4 tag against a TokenizerInfo where each marker is one vocab
    entry (as in google/gemma-4 tokenizers) and walk a full tool call token by token,
    so literal-vs-token matching is covered beyond byte-level string tests.
    """
    vocab = [
        "<|tool_call>",
        "<tool_call|>",
        '<|"|>',
        "<|channel>",
        "<channel|>",
        "call",
        ":",
        "get_weather",
        "{",
        "}",
        "city",
        "Seoul",
        "<eos>",
    ]
    tokenizer_info = xgr.TokenizerInfo(
        vocab, xgr.VocabType.RAW, stop_token_ids=[vocab.index("<eos>")]
    )
    tools = [
        FunctionToolParam(
            function={
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        )
    ]
    structural_tag = get_gemma_4_structural_tag(
        tools=tools, builtin_tools=[], tool_choice="required", reasoning="disabled"
    )
    compiler = xgr.GrammarCompiler(tokenizer_info)
    matcher = xgr.GrammarMatcher(compiler.compile_structural_tag(structural_tag))

    token_walk = [
        "<|tool_call>",
        "call",
        ":",
        "get_weather",
        "{",
        "city",
        ":",
        '<|"|>',
        "Seoul",
        '<|"|>',
        "}",
        "<tool_call|>",
    ]
    bitmask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)
    for piece in token_walk:
        matcher.fill_next_token_bitmask(bitmask)
        token_id = vocab.index(piece)
        assert _bitmask_allows(bitmask, token_id), f"bitmask disallows {piece!r}"
        if piece == "Seoul":
            # Inside a <|"|> string the control markers are excluded by default.
            for marker in GEMMA4_ARGUMENT_EXCLUDES:
                assert not _bitmask_allows(bitmask, vocab.index(marker)), marker
        assert matcher.accept_token(token_id), f"matcher rejected {piece!r}"
    # After a complete call the grammar reaches an accept state: EOS must be allowed.
    matcher.fill_next_token_bitmask(bitmask)
    assert _bitmask_allows(bitmask, vocab.index("<eos>"))


def test_gemma_4_auto_tool_call_trigger_dispatches():
    """gemma_4 "auto" dispatches on <|tool_call> while the thought channel blocks it.

    Regression test: the thought-channel exclude list (which blocks <|tool_call>)
    must not be applied to the triggered free text, where <|tool_call> is the trigger.
    Excluding the trigger removes the dispatch path, so every auto tool call is rejected.
    """
    structural_tag = get_model_structural_tag(
        "gemma_4", tools=make_tools(["get_weather"]), reasoning="enabled"
    )

    check_stag_with_instance(
        structural_tag,
        "<|channel>thought\nLet me check the weather.\n<channel|>"
        '<|tool_call>call:get_weather{q:<|"|>Seoul<|"|>}<tool_call|>',
        True,
    )
    # JSON-quoted arguments are not Gemma arguments.
    check_stag_with_instance(
        structural_tag,
        "<|channel>thought\nok\n<channel|>" '<|tool_call>call:get_weather{"q":"Seoul"}<tool_call|>',
        False,
    )
    # <|tool_call> must stay blocked inside the thought channel.
    check_stag_with_instance(
        structural_tag, "<|channel>thought\nmaybe <|tool_call> here\n<channel|>done", False
    )
    # In free text, <|tool_call> is only valid as the start of a well-formed call.
    check_stag_with_instance(
        structural_tag, "<|channel>thought\nok\n<channel|>text <|tool_call> not a call", False
    )


@pytest.mark.parametrize(
    "tool_choice", ["auto", "required", {"type": "function", "function": {"name": "get_weather"}}]
)
def test_gemma_4_exclude_special_tokens(tool_choice):
    """Argument strings exclude the Gemma control markers unless opted out."""
    tools = make_tools(["get_weather"])
    on = get_model_structural_tag("gemma_4", tools=tools, tool_choice=tool_choice)
    nodes = _collect_json_schema_nodes(on)
    assert nodes
    assert all(node.excludes == GEMMA4_ARGUMENT_EXCLUDES for node in nodes)

    off = get_model_structural_tag(
        "gemma_4", tools=tools, tool_choice=tool_choice, exclude_special_tokens=False
    )
    assert all(excludes == [] for excludes in _collect_excludes(off))
    xgr.Grammar.from_structural_tag(off)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("exclude_special_tokens", [False, True])
def test_gemma_4_tool_argument_exclusions(nested, exclude_special_tokens):
    """A control marker inside a <|"|> string is rejected unless exclusions are opted out."""
    value_schema = {"type": "string"}
    if nested:
        value_schema = {
            "type": "object",
            "properties": {"text": value_schema},
            "required": ["text"],
            "additionalProperties": False,
        }
    schema = {"type": "object", "properties": {"q": value_schema}, "required": ["q"]}
    tag = get_model_structural_tag(
        "gemma_4",
        tools=make_tools(["get_weather"], schema),
        reasoning="disabled",
        exclude_special_tokens=exclude_special_tokens,
    )
    grammar = xgr.Grammar.from_structural_tag(tag)

    def instance(text):
        value = f'<|"|>{text}<|"|>'
        if nested:
            value = "{text:" + value + "}"
        return f"<|tool_call>call:get_weather{{q:{value}}}<tool_call|>"

    assert _is_grammar_accept_string(grammar, instance("Seoul <tool_call]"))
    for control in GEMMA4_ARGUMENT_EXCLUDES:
        assert _is_grammar_accept_string(grammar, instance(f"before{control}after")) == (
            not exclude_special_tokens
        )


# ---------- Test: max_whitespace_cnt propagation ----------


def test_get_model_structural_tag_max_whitespace_cnt_propagates():
    """get_model_structural_tag applies max_whitespace_cnt to every JSONSchemaFormat node."""
    tools = make_tools(["f", "g"])

    nodes_default = _collect_json_schema_nodes(
        get_model_structural_tag("qwen_3", tools=tools, reasoning=False)
    )
    assert nodes_default  # the generated tag actually contains JSON-schema nodes
    assert all(n.max_whitespace_cnt is None for n in nodes_default)

    nodes_bounded = _collect_json_schema_nodes(
        get_model_structural_tag("qwen_3", tools=tools, reasoning=False, max_whitespace_cnt=2)
    )
    assert nodes_bounded
    assert all(n.max_whitespace_cnt == 2 for n in nodes_bounded)


_DEEPSEEK_V41_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
    "required": ["query", "limit"],
    "additionalProperties": False,
}


_DEEPSEEK_V41_TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": _DEEPSEEK_V41_SCHEMA}}
    for name in ("search", "other")
]


_DEEPSEEK_V41_CALL = (
    '<｜DSML｜ invoke name="search">\n'
    '<｜DSML｜ parameter name="query" string="true">北京\n<code>"hi"</code></｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
)


_DEEPSEEK_V41_CALLS = "\n\n<｜DSML｜ calls>\n" + _DEEPSEEK_V41_CALL + "</｜DSML｜ calls>"


def _make_deepseek_v4_1_grammar(reasoning=False, choice="required", **kwargs):
    return xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            "deepseek_v4_1",
            tools=_DEEPSEEK_V41_TOOLS,
            reasoning=reasoning,
            tool_choice=choice,
            **kwargs,
        )
    )


@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("policy", ["auto", "required", "forced", "none", "allowed"])
def test_deepseek_v4_1_tool_choice(reasoning, policy):
    choice = policy
    if policy == "forced":
        choice = {"type": "function", "function": {"name": "search"}}
    elif policy == "allowed":
        choice = {
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "required",
                "tools": [{"type": "function", "function": {"name": "search"}}],
            },
        }
    grammar = _make_deepseek_v4_1_grammar(reasoning, choice)
    prefix = "Plan the search.</think>" if reasoning else ""
    assert _is_grammar_accept_string(grammar, prefix + _DEEPSEEK_V41_CALLS) == (policy != "none")
    assert _is_grammar_accept_string(grammar, prefix + "Hello") == (policy in ["auto", "none"])
    parallel = _DEEPSEEK_V41_CALLS.replace(
        "</｜DSML｜ calls>", _DEEPSEEK_V41_CALL + "</｜DSML｜ calls>"
    )
    assert _is_grammar_accept_string(grammar, prefix + parallel) == (
        policy in ["auto", "required", "allowed"]
    )
    other = _DEEPSEEK_V41_CALLS.replace('name="search"', 'name="other"')
    assert _is_grammar_accept_string(grammar, prefix + other) == (policy in ["auto", "required"])


def test_deepseek_v4_1_auto_keeps_literal_xml():
    grammar = _make_deepseek_v4_1_grammar(choice="auto")
    literal = '<invoke name="search">'
    assert _is_grammar_accept_string(grammar, literal)
    assert _is_grammar_accept_string(grammar, literal + _DEEPSEEK_V41_CALLS)
    assert _is_grammar_accept_string(grammar, _DEEPSEEK_V41_CALLS.replace("北京", literal))


@pytest.mark.parametrize("model", ["deepseek_v4", "deepseek_v4_1"])
def test_deepseek_v4_auto_stops_after_outer_calls_block(model):
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            model, tools=_DEEPSEEK_V41_TOOLS, reasoning=False, tool_choice="auto"
        )
    )
    calls = _DEEPSEEK_V41_CALLS
    if model == "deepseek_v4":
        calls = calls.replace("｜DSML｜ calls", "｜DSML｜tool_calls").replace(
            "｜DSML｜ ", "｜DSML｜"
        )
    assert _is_grammar_accept_string(grammar, calls)
    for continuation in (" trailing text", "\n", calls):
        assert not _is_grammar_accept_string(grammar, calls + continuation)


@pytest.mark.parametrize("policy", ["auto", "required"])
@pytest.mark.parametrize(
    "output",
    [
        _DEEPSEEK_V41_CALLS.replace('name="search"', 'name="unknown"'),
        _DEEPSEEK_V41_CALLS.replace('name="query"', 'name="unknown"'),
        _DEEPSEEK_V41_CALLS.replace('string="false">2', 'string="false">0'),
        _DEEPSEEK_V41_CALLS.replace('string="false">2', 'string="false">"two"'),
        _DEEPSEEK_V41_CALLS.replace('name="query" string="true"', 'name="query" string="false"'),
        _DEEPSEEK_V41_CALLS.replace('name="limit" string="false"', 'name="limit" string="true"'),
        _DEEPSEEK_V41_CALLS.replace(
            '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n', ""
        ),
        _DEEPSEEK_V41_CALLS.replace("</｜DSML｜ invoke>\n", "</｜DSML｜ invoke>\n\n"),
        _DEEPSEEK_V41_CALLS.replace("｜DSML｜ parameter", "｜DSML｜parameter"),
        _DEEPSEEK_V41_CALLS.replace("｜DSML｜ invoke", "｜DSML｜invoke"),
        "\n\n<｜DSML｜ calls>\n</｜DSML｜ calls>",
        _DEEPSEEK_V41_CALLS[: -len("</｜DSML｜ calls>")],
    ],
)
def test_deepseek_v4_1_invalid_calls(policy, output):
    assert not _is_grammar_accept_string(_make_deepseek_v4_1_grammar(choice=policy), output)


def test_deepseek_v4_1_reasoning_and_prompt_boundary():
    grammar = _make_deepseek_v4_1_grammar(reasoning=True)
    assert _is_grammar_accept_string(grammar, "</think>" + _DEEPSEEK_V41_CALLS)
    assert not _is_grammar_accept_string(grammar, _DEEPSEEK_V41_CALLS)
    assert not _is_grammar_accept_string(grammar, "thinking</think>")
    assert not _is_grammar_accept_string(
        _make_deepseek_v4_1_grammar(), "</think>" + _DEEPSEEK_V41_CALLS
    )


def test_deepseek_v4_1_v4_is_a_different_wire_format():
    legacy = xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            "deepseek_v4", tools=_DEEPSEEK_V41_TOOLS, reasoning=False, tool_choice="required"
        )
    )
    legacy_output = _DEEPSEEK_V41_CALLS.replace("｜DSML｜ calls", "｜DSML｜tool_calls").replace(
        "｜DSML｜ ", "｜DSML｜"
    )
    assert _is_grammar_accept_string(legacy, legacy_output)
    assert not _is_grammar_accept_string(legacy, _DEEPSEEK_V41_CALLS)
    assert not _is_grammar_accept_string(_make_deepseek_v4_1_grammar(), legacy_output)


@pytest.mark.parametrize("exclude_special_tokens", [False, True])
def test_deepseek_v4_1_no_tools(exclude_special_tokens):
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            "deepseek_v4_1", reasoning=False, exclude_special_tokens=exclude_special_tokens
        )
    )
    assert _is_grammar_accept_string(grammar, "Hello")
    assert not _is_grammar_accept_string(grammar, _DEEPSEEK_V41_CALLS)


def test_deepseek_v4_1_namespaced_tool():
    tool = copy.deepcopy(_DEEPSEEK_V41_TOOLS[0])
    tool["function"]["name"] = "web::search"
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            "deepseek_v4_1",
            tools=[tool],
            reasoning=False,
            tool_choice={"type": "function", "function": {"name": "web::search"}},
        )
    )
    assert _is_grammar_accept_string(
        grammar, _DEEPSEEK_V41_CALLS.replace('name="search"', 'name="web::search"')
    )
    assert not _is_grammar_accept_string(grammar, _DEEPSEEK_V41_CALLS)


@pytest.mark.parametrize("any_order", [False, True])
def test_deepseek_v4_1_parameter_order(any_order):
    lines = _DEEPSEEK_V41_CALLS.splitlines(keepends=True)
    # query's raw string spans two lines; reverse the two complete parameters.
    output = "".join(lines[:4] + lines[6:7] + lines[4:6] + lines[7:])
    assert output != _DEEPSEEK_V41_CALLS
    assert (
        _is_grammar_accept_string(_make_deepseek_v4_1_grammar(any_order=any_order), output)
        == any_order
    )


@pytest.mark.parametrize("parameters", [{}, {"type": "object", "properties": {}}, None])
def test_deepseek_v4_1_empty_arguments(parameters):
    tool = {"type": "function", "function": {"name": "ping", "parameters": parameters}}
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            "deepseek_v4_1", tools=[tool], reasoning=False, tool_choice="required"
        )
    )
    output = '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="ping">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    assert _is_grammar_accept_string(grammar, output)


@pytest.mark.parametrize(
    "function",
    [
        {"name": "search"},
        {"name": "search", "parameters": None},
        {"name": "search", "parameters": {}},
        {"name": "search", "parameters": _DEEPSEEK_V41_SCHEMA, "strict": False},
    ],
)
def test_deepseek_v4_1_unconstrained_tool_parameters(function):
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            "deepseek_v4_1",
            tools=[{"type": "function", "function": function}],
            reasoning=False,
            tool_choice="required",
        )
    )
    assert _is_grammar_accept_string(grammar, _DEEPSEEK_V41_CALLS)
    assert not _is_grammar_accept_string(
        grammar, _DEEPSEEK_V41_CALLS.replace('string="false">2', 'string="false">not-json')
    )


def test_deepseek_v4_1_whitespace_limit_and_serialization():
    stag = get_model_structural_tag(
        "deepseek_v4_1",
        tools=_DEEPSEEK_V41_TOOLS,
        tool_choice="required",
        reasoning=False,
        max_whitespace_cnt=2,
    )
    grammar = xgr.Grammar.from_structural_tag(json.loads(stag.model_dump_json()))
    assert _is_grammar_accept_string(grammar, _DEEPSEEK_V41_CALLS)
    assert not _is_grammar_accept_string(
        grammar, _DEEPSEEK_V41_CALLS.replace('string="false">2', 'string="false">   2')
    )


# ---------- Test: MiMo ----------

_MIMO_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
    "required": ["query", "limit"],
    "additionalProperties": False,
}
_MIMO_TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": _MIMO_SCHEMA}}
    for name in ("search", "other")
]
_MIMO_CALL = (
    "<tool_call><function=search><parameter=query>北京 &amp;\n</parameter>"
    "<parameter=limit>2</parameter></function></tool_call>"
)


@pytest.mark.parametrize("reasoning", ["enabled", "disabled", "auto"])
@pytest.mark.parametrize("policy", ["auto", "required", "forced", "none"])
def test_mimo_reasoning_and_tool_choice(reasoning, policy):
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag("mimo", tools=_MIMO_TOOLS, reasoning=reasoning, tool_choice=choice)
    )
    prefix = "<think>Plan.</think>" if reasoning != "disabled" else ""
    assert _is_grammar_accept_string(grammar, prefix + _MIMO_CALL) == (policy != "none")
    assert _is_grammar_accept_string(grammar, prefix + "Answer.") == (policy in ("auto", "none"))
    assert _is_grammar_accept_string(grammar, prefix + _MIMO_CALL * 2) == (
        policy in ("auto", "required")
    )
    assert _is_grammar_accept_string(
        grammar, prefix + _MIMO_CALL.replace("function=search", "function=other")
    ) == (policy in ("auto", "required"))
    if reasoning == "auto":
        assert _is_grammar_accept_string(grammar, _MIMO_CALL) == (policy != "none")
    if reasoning == "enabled":
        assert not _is_grammar_accept_string(grammar, "Plan.</think>" + _MIMO_CALL)
        assert not _is_grammar_accept_string(grammar, _MIMO_CALL)


@pytest.mark.parametrize("policy", ["auto", "required", "forced"])
@pytest.mark.parametrize(
    "output",
    [
        _MIMO_CALL.replace("function=search", "function=unknown"),
        _MIMO_CALL[len("<tool_call>") :],
        _MIMO_CALL.replace("<parameter=limit>2</parameter>", ""),
        _MIMO_CALL.replace("<parameter=limit>2", "<parameter=limit>wrong"),
        _MIMO_CALL.replace("<parameter=limit>2", "<parameter=limit>0"),
        _MIMO_CALL.replace("<parameter=limit>2", "<parameter=unknown>2"),
        _MIMO_CALL.replace("</function>", "<parameter=limit>3</parameter></function>"),
        _MIMO_CALL.replace("</tool_call>", ""),
        "</tool_call>",
    ],
)
def test_mimo_rejects_invalid_calls(policy, output):
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    tag = get_model_structural_tag("mimo", tools=_MIMO_TOOLS, reasoning=False, tool_choice=choice)
    check_stag_with_instance(tag, output, False)


@pytest.mark.parametrize(
    "parameters", [None, {}, {"type": "object", "properties": {}, "additionalProperties": False}]
)
def test_mimo_empty_arguments(parameters):
    tag = get_model_structural_tag(
        "mimo",
        tools=[{"type": "function", "function": {"name": "run", "parameters": parameters}}],
        reasoning=False,
        tool_choice="required",
    )
    check_stag_with_instance(tag, "<tool_call><function=run></function></tool_call>", True)


@pytest.mark.parametrize(
    "function",
    [
        {"name": "search"},
        {"name": "search", "parameters": {}},
        {"name": "search", "parameters": _MIMO_SCHEMA, "strict": False},
    ],
)
def test_mimo_unconstrained_parameters(function):
    tag = get_model_structural_tag(
        "mimo",
        tools=[{"type": "function", "function": function}],
        reasoning=False,
        tool_choice="required",
    )
    check_stag_with_instance(
        tag,
        "<tool_call><function=search><parameter=extra>free text</parameter></function></tool_call>",
        True,
    )


@pytest.mark.parametrize("any_order", [False, True])
def test_mimo_parameter_order_and_serialization(any_order):
    tag = get_model_structural_tag(
        "mimo",
        tools=_MIMO_TOOLS,
        reasoning=False,
        tool_choice="required",
        any_order=any_order,
        max_whitespace_cnt=2,
    )
    grammar = xgr.Grammar.from_structural_tag(tag.model_dump_json())
    reversed_call = "<tool_call><function=search><parameter=limit>2</parameter><parameter=query>北京</parameter></function></tool_call>"
    assert _is_grammar_accept_string(grammar, reversed_call) == any_order
    assert _is_grammar_accept_string(grammar, _MIMO_CALL)
    assert not _is_grammar_accept_string(
        grammar, _MIMO_CALL.replace("<parameter=limit>", "   <parameter=limit>")
    )


# ---------- Test: Muse ----------

_MUSE_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
    "required": ["query", "limit"],
    "additionalProperties": False,
}
_MUSE_TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": _MUSE_SCHEMA}}
    for name in ("search", "web.find")
]
_MUSE_NEXT = "<|eom|><|start|>assistant"
_MUSE_REASONING = " to=self<|message|>Plan.\n" + _MUSE_NEXT
_MUSE_ANSWER = " to=user<|message|>Answer."


def _muse_call(name: str = "search", parameters: Optional[str] = None) -> str:
    if parameters is None:
        parameters = (
            '<atem:parameter name="query">北京 &amp; "quoted"\n</atem:parameter>\n'
            '<atem:parameter name="limit">2</atem:parameter>\n'
        )
    return (
        f' to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
        f"{parameters}</atem:invoke>\n</atem:function_calls>"
    )


@pytest.mark.parametrize("reasoning", ["enabled", "disabled", "auto"])
@pytest.mark.parametrize("policy", ["auto", "required", "forced", "none"])
def test_muse_reasoning_and_tool_choice(reasoning, policy):
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag("muse", tools=_MUSE_TOOLS, reasoning=reasoning, tool_choice=choice)
    )
    prefix = _MUSE_REASONING if reasoning != "disabled" else ""
    call = _muse_call()
    assert _is_grammar_accept_string(grammar, prefix + call) == (policy != "none")
    assert _is_grammar_accept_string(grammar, prefix + _MUSE_ANSWER) == (policy in ("auto", "none"))
    assert _is_grammar_accept_string(grammar, prefix + call + _MUSE_NEXT + call) == (
        policy in ("auto", "required")
    )
    assert _is_grammar_accept_string(grammar, prefix + _muse_call("web.find")) == (
        policy in ("auto", "required")
    )
    # A user-visible update may come before the call or the answer.
    commentary = " to=commentary<|message|>Searching." + _MUSE_NEXT
    assert _is_grammar_accept_string(grammar, prefix + commentary + call) == (policy != "none")
    # Reasoning and commentary may also come between two calls.
    between = commentary if reasoning == "disabled" else commentary + _MUSE_REASONING
    assert _is_grammar_accept_string(grammar, prefix + call + _MUSE_NEXT + between + call) == (
        policy in ("auto", "required")
    )
    # The final answer ends the turn; nothing may follow it.
    assert not _is_grammar_accept_string(grammar, prefix + _MUSE_ANSWER + _MUSE_NEXT + call)
    # Reasoning is required when enabled, optional when auto and forbidden when disabled.
    assert _is_grammar_accept_string(grammar, call) == (policy != "none" and reasoning != "enabled")
    assert _is_grammar_accept_string(grammar, _MUSE_REASONING + call) == (
        policy != "none" and reasoning != "disabled"
    )
    assert _is_grammar_accept_string(grammar, _MUSE_REASONING * 2 + call) == (
        policy != "none" and reasoning != "disabled"
    )


_MUSE_LIMIT = '<atem:parameter name="limit">2</atem:parameter>\n'


@pytest.mark.parametrize("policy", ["auto", "required", "forced"])
@pytest.mark.parametrize(
    "output",
    [
        _muse_call("unknown"),
        # The recipient and the invoked name must be the same tool.
        _muse_call().replace(" to=search", " to=web.find"),
        _muse_call().replace(" to=search", ""),
        _muse_call().replace("<atem:function_calls>\n", ""),
        _muse_call().replace(_MUSE_LIMIT, ""),
        _muse_call().replace('name="limit">2', 'name="limit">wrong'),
        _muse_call().replace('name="limit">2', 'name="limit">0'),
        _muse_call().replace('name="limit">2', 'name="unknown">2'),
        _muse_call().replace(_MUSE_LIMIT, _MUSE_LIMIT * 2),
        _muse_call().replace("<atem:parameter", "<parameter"),
        _muse_call().replace("</atem:function_calls>", ""),
        # A message must be closed before the next one starts.
        _muse_call() + "<|start|>assistant" + _muse_call(),
        _muse_call() + "<|eom|>",
        _muse_call() + "<|eot|>",
        " to=self<|message|>Plan." + _muse_call(),
    ],
)
def test_muse_rejects_invalid_calls(policy, output):
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    tag = get_model_structural_tag("muse", tools=_MUSE_TOOLS, reasoning=False, tool_choice=choice)
    check_stag_with_instance(tag, output, False)


@pytest.mark.parametrize("marker", ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"])
def test_muse_free_text_excludes_markers(marker):
    def accepts(output: str, **kwargs: Any) -> bool:
        tag = get_model_structural_tag("muse", tools=_MUSE_TOOLS, **kwargs)
        return _is_grammar_accept_string(xgr.Grammar.from_structural_tag(tag), output)

    answer = f" to=user<|message|>before {marker} after"
    reasoning = f" to=self<|message|>before {marker} after{_MUSE_NEXT}{_MUSE_ANSWER}"
    assert not accepts(answer, reasoning="disabled")
    assert not accepts(reasoning, reasoning="enabled")
    assert accepts(answer, reasoning="disabled", exclude_special_tokens=False)
    # <|eom|> still closes the reasoning message when markers are otherwise allowed.
    assert accepts(reasoning, reasoning="enabled", exclude_special_tokens=False) == (
        marker != "<|eom|>"
    )


@pytest.mark.parametrize(
    "parameters", [None, {}, {"type": "object", "properties": {}, "additionalProperties": False}]
)
def test_muse_empty_arguments(parameters):
    tag = get_model_structural_tag(
        "muse",
        tools=[{"type": "function", "function": {"name": "run", "parameters": parameters}}],
        reasoning=False,
        tool_choice="required",
    )
    check_stag_with_instance(tag, _muse_call("run", ""), True)


@pytest.mark.parametrize(
    "function",
    [
        {"name": "search"},
        {"name": "search", "parameters": {}},
        {"name": "search", "parameters": _MUSE_SCHEMA, "strict": False},
    ],
)
def test_muse_unconstrained_parameters(function):
    tag = get_model_structural_tag(
        "muse",
        tools=[{"type": "function", "function": function}],
        reasoning=False,
        tool_choice="required",
    )
    check_stag_with_instance(
        tag,
        _muse_call(parameters='<atem:parameter name="extra">free text</atem:parameter>\n'),
        True,
    )


def test_muse_argument_values():
    """Strings are raw text, other values are JSON."""
    schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "flag": {"type": "boolean"},
            "nothing": {"type": "null"},
            "ratio": {"type": "number"},
            "items": {"type": "array", "items": {"type": "string"}},
            "nested": {"type": "object", "properties": {"unit": {"enum": ["C", "F"]}}},
        },
        "required": ["text", "flag", "nothing", "ratio", "items", "nested"],
        "additionalProperties": False,
    }
    tag = get_model_structural_tag(
        "muse",
        tools=[{"type": "function", "function": {"name": "search", "parameters": schema}}],
        reasoning=False,
        tool_choice="required",
    )
    values = {
        "text": 'line one\n "two" <b>&amp;</b>',
        "flag": "true",
        "nothing": "null",
        "ratio": "1.5",
        "items": '["a", "b"]',
        "nested": '{"unit": "C"}',
    }

    def call(**overrides: str) -> str:
        return _muse_call(
            parameters="".join(
                f'<atem:parameter name="{key}">{value}</atem:parameter>\n'
                for key, value in {**values, **overrides}.items()
            )
        )

    check_stag_with_instance(tag, call(), True)
    for overrides in (
        {"flag": "True"},
        {"flag": '"true"'},
        {"nothing": "None"},
        {"ratio": "fast"},
        {"items": "a, b"},
        {"items": "[1]"},
        {"nested": '{"unit": "K"}'},
        {"text": "closes </atem:parameter> early"},
    ):
        check_stag_with_instance(tag, call(**overrides), False)


@pytest.mark.parametrize("any_order", [False, True])
def test_muse_parameter_order_and_serialization(any_order):
    tag = get_model_structural_tag(
        "muse",
        tools=_MUSE_TOOLS,
        reasoning=False,
        tool_choice="required",
        any_order=any_order,
        max_whitespace_cnt=2,
    )
    grammar = xgr.Grammar.from_structural_tag(tag.model_dump_json())
    query = '<atem:parameter name="query">北京</atem:parameter>\n'
    assert _is_grammar_accept_string(grammar, _muse_call(parameters=query + _MUSE_LIMIT))
    assert (
        _is_grammar_accept_string(grammar, _muse_call(parameters=_MUSE_LIMIT + query)) == any_order
    )
    assert not _is_grammar_accept_string(
        grammar, _muse_call(parameters=query + "   " + _MUSE_LIMIT)
    )


def test_muse_rejects_builtin_tools():
    with pytest.raises(ValueError, match="does not support builtin tools"):
        get_model_structural_tag("muse", tools=[{"type": "web_search"}])


# ---------- Test: Muse end-to-end responses ----------

_MUSE_E2E_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "unit": {"enum": ["C", "F"]},
                },
                "required": ["city", "days"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "filters": {
                        "type": "object",
                        "properties": {
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "recent": {"type": "boolean"},
                        },
                    },
                },
                "required": ["query"],
            },
        },
    },
]

# Complete assistant turns as the official chat template renders them after the
# "<|start|>assistant" generation prompt, with _MUSE_E2E_TOOLS. The trailing <|eot|> is the stop
# token, so it is stripped before matching.
_MUSE_E2E_RESPONSES = {
    "answer": " to=user<|message|>Hello! How can I help?<|eot|>",
    "reasoning_answer": (
        " to=self<|message|>The user greets me.<|eom|>"
        "<|start|>assistant to=user<|message|>Hello! How can I help?<|eot|>"
    ),
    "one_call": (
        " to=self<|message|>Need weather.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n'
        '<atem:parameter name="unit">C</atem:parameter>\n'
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>"
    ),
    "two_calls": (
        " to=self<|message|>Need both.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Let me check.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">New York</atem:parameter>\n'
        '<atem:parameter name="days">1</atem:parameter>\n'
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
        "<|start|>assistant to=search<|message|><atem:function_calls>\n"
        '<atem:invoke name="search">\n'
        '<atem:parameter name="query">events in New York</atem:parameter>\n'
        '<atem:parameter name="filters">{"tags": ["music", "art"], "recent": true}'
        "</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>"
    ),
}


def _muse_e2e_grammar(**kwargs: Any) -> xgr.Grammar:
    return xgr.Grammar.from_structural_tag(
        get_model_structural_tag("muse", tools=_MUSE_E2E_TOOLS, **kwargs)
    )


def _muse_e2e_accepts(grammar: xgr.Grammar, response: str) -> bool:
    assert response.endswith("<|eot|>")
    return _is_grammar_accept_string(grammar, response[: -len("<|eot|>")])


@pytest.mark.parametrize(
    "kwargs, accepted",
    [
        pytest.param(
            {"tool_choice": "auto", "reasoning": "enabled"},
            {"reasoning_answer", "one_call", "two_calls"},
            id="auto-reasoning",
        ),
        pytest.param(
            {"tool_choice": "auto", "reasoning": "disabled"}, {"answer"}, id="auto-no-reasoning"
        ),
        pytest.param(
            {"tool_choice": "auto", "reasoning": "auto"},
            {"answer", "reasoning_answer", "one_call", "two_calls"},
            id="auto-adaptive-reasoning",
        ),
        pytest.param(
            {"tool_choice": "none", "reasoning": "enabled"}, {"reasoning_answer"}, id="none"
        ),
        pytest.param(
            {"tool_choice": "required", "reasoning": "enabled"},
            {"one_call", "two_calls"},
            id="required",
        ),
        pytest.param(
            {
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                "reasoning": "enabled",
            },
            {"one_call"},
            id="forced",
        ),
        pytest.param(
            {"tool_choice": "auto", "reasoning": "enabled", "parallel_tool_calls": False},
            {"reasoning_answer", "one_call"},
            id="auto-single-call",
        ),
    ],
)
def test_muse_e2e_complete_responses(kwargs: Dict[str, Any], accepted: Set[str]):
    grammar = _muse_e2e_grammar(**kwargs)
    for name, response in _MUSE_E2E_RESPONSES.items():
        assert _muse_e2e_accepts(grammar, response) == (name in accepted), name


@pytest.mark.parametrize(
    "old, new",
    [
        # Argument values must match the tool schema.
        ('name="days">3<', 'name="days">three<'),
        ('name="unit">C<', 'name="unit">K<'),
        ('<atem:parameter name="city">Paris</atem:parameter>\n', ""),
        ('name="unit">C</atem:parameter>\n', 'name="unit">C</atem:parameter>\n' * 2),
        # The recipient and the invoked function must be the same declared tool.
        ("to=get_weather", "to=get_time"),
        ('<atem:invoke name="get_weather">', '<atem:invoke name="search">'),
        # Messages are separated by <|eom|><|start|>assistant.
        ("<|eom|><|start|>assistant to=get_weather", "<|start|>assistant to=get_weather"),
        ("<|eom|><|start|>assistant to=get_weather", "<|eom|> to=get_weather"),
        # Nothing may follow the final tool call.
        ("</atem:function_calls><|eot|>", "</atem:function_calls>Done.<|eot|>"),
    ],
)
def test_muse_e2e_rejects_malformed_responses(old: str, new: str):
    grammar = _muse_e2e_grammar(tool_choice="auto", reasoning="enabled")
    response = _MUSE_E2E_RESPONSES["one_call"]
    assert old in response
    assert not _muse_e2e_accepts(grammar, response.replace(old, new))


_MUSE_ESCAPE_KEY = '<tag>\'s "id"'
_MUSE_ESCAPE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "q&a.lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "q&a": {"type": "string"},
                    _MUSE_ESCAPE_KEY: {"type": "integer"},
                    "items": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["q&a", _MUSE_ESCAPE_KEY, "items"],
                "additionalProperties": False,
            },
        },
    }
]

# The official chat template's rendering of a call to _MUSE_ESCAPE_TOOLS with the arguments
# {"q&a": "x <|eom|> y", _MUSE_ESCAPE_KEY: 7, "items": ["<|eot|>"]}. The recipient after to= is
# not entity-escaped, the invoked name and the parameter names are (esc_attr), and "<|" in
# argument values is broken up as "< |" (esc).
_MUSE_ESCAPE_RESPONSE = (
    " to=self<|message|>Look it up.<|eom|>"
    "<|start|>assistant to=q&a.lookup<|message|><atem:function_calls>\n"
    '<atem:invoke name="q&amp;a.lookup">\n'
    '<atem:parameter name="q&amp;a">x < |eom|> y</atem:parameter>\n'
    '<atem:parameter name="&lt;tag&gt;&#39;s &quot;id&quot;">7</atem:parameter>\n'
    '<atem:parameter name="items">["< |eot|>"]</atem:parameter>\n'
    "</atem:invoke>\n"
    "</atem:function_calls><|eot|>"
)


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param(None, None, id="template-rendering"),
        # Names must be escaped exactly as the template does.
        pytest.param('name="q&amp;a.lookup"', 'name="q&a.lookup"', id="raw-invoke-name"),
        pytest.param("to=q&a.lookup", "to=q&amp;a.lookup", id="escaped-recipient"),
        pytest.param('name="q&amp;a">', 'name="q&a">', id="raw-parameter-name"),
        pytest.param(
            '"&lt;tag&gt;&#39;s &quot;id&quot;"', '"&lt;tag&gt;\'s &quot;id&quot;"', id="raw-quote"
        ),
        # Control markers cannot appear in argument values, raw or nested in JSON.
        pytest.param("x < |eom|> y", "x <|eom|> y", id="marker-in-string-value"),
        pytest.param('["< |eot|>"]', '["<|eot|>"]', id="marker-in-nested-json-string"),
    ],
)
def test_muse_e2e_escaped_names_and_values(old: Optional[str], new: Optional[str]):
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag("muse", tools=_MUSE_ESCAPE_TOOLS, reasoning="enabled")
    )
    if old is None:
        assert _muse_e2e_accepts(grammar, _MUSE_ESCAPE_RESPONSE)
    else:
        assert old in _MUSE_ESCAPE_RESPONSE
        assert not _muse_e2e_accepts(grammar, _MUSE_ESCAPE_RESPONSE.replace(old, new))


def test_muse_argument_markers_follow_exclude_special_tokens():
    response = _MUSE_ESCAPE_RESPONSE.replace("x < |eom|> y", "x <|eom|> y")
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            "muse", tools=_MUSE_ESCAPE_TOOLS, reasoning="enabled", exclude_special_tokens=False
        )
    )
    assert _muse_e2e_accepts(grammar, response)


# ---------- Test: Inkling 2 ----------

_INKLING_2_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
    "required": ["query", "limit"],
    "additionalProperties": False,
}
_INKLING_2_TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": _INKLING_2_SCHEMA}}
    for name in ("search", "web.find")
]
_INKLING_2_THINKING = "<|message_model|><|content_thinking|>Plan.\n<|end_message|>"
_INKLING_2_ANSWER = "<|message_model|><|content_text|>Answer.<|end_message|>"
# The chat template renders the top-level argument keys sorted by name.
_INKLING_2_ARGS = '{"limit":2,"query":"北京 \\"quoted\\"\\n"}'


def _inkling_2_call(name: str = "search", args: str = _INKLING_2_ARGS) -> str:
    return (
        f"<|message_model|>{name}<|content_invoke_tool_json|>"
        f'{{"name":"{name}","args":{args}}}<|end_message|>'
    )


def _inkling_2_accepts(output: str, tools: Any = _INKLING_2_TOOLS, **kwargs: Any) -> bool:
    tag = get_model_structural_tag("inkling_2", tools=tools, **kwargs)
    return _is_grammar_accept_string(xgr.Grammar.from_structural_tag(tag), output)


def _inkling_2_argument_acceptor(tools: Any, **kwargs: Any) -> Callable[[str], bool]:
    tag = get_model_structural_tag(
        "inkling_2", tools=tools, reasoning="disabled", tool_choice="required", **kwargs
    )
    grammar = xgr.Grammar.from_structural_tag(tag)
    return lambda args: _is_grammar_accept_string(grammar, _inkling_2_call(args=args))


@pytest.mark.parametrize("reasoning", ["enabled", "disabled", "auto"])
@pytest.mark.parametrize("policy", ["auto", "required", "forced", "none"])
def test_inkling_2_reasoning_and_tool_choice(reasoning, policy):
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    grammar = xgr.Grammar.from_structural_tag(
        get_model_structural_tag(
            "inkling_2", tools=_INKLING_2_TOOLS, reasoning=reasoning, tool_choice=choice
        )
    )

    def accepts(output: str) -> bool:
        return _is_grammar_accept_string(grammar, output)

    prefix = _INKLING_2_THINKING if reasoning != "disabled" else ""
    call = _inkling_2_call()
    assert accepts(prefix + _INKLING_2_ANSWER) == (policy in ("auto", "none"))
    assert accepts(prefix + call) == (policy != "none")
    # The template renders the text block before the tool calls.
    assert accepts(prefix + _INKLING_2_ANSWER + call) == (policy != "none")
    assert accepts(prefix + call + call) == (policy in ("auto", "required"))
    assert accepts(prefix + _inkling_2_call("web.find")) == (policy in ("auto", "required"))
    # Multiple text parts precede calls; nothing follows the calls.
    assert accepts(prefix + _INKLING_2_ANSWER * 2) == (policy in ("auto", "none"))
    assert accepts(prefix + _INKLING_2_ANSWER * 2 + call) == (policy != "none")
    assert not accepts(_INKLING_2_ANSWER + _INKLING_2_THINKING)
    assert not accepts(prefix + call + _INKLING_2_ANSWER)
    assert accepts(prefix) == (bool(prefix) and policy in ("auto", "none"))
    assert not accepts("")
    # The model opens the thinking block itself: required when enabled, optional when auto
    # and forbidden when disabled.
    body = _INKLING_2_ANSWER if policy in ("auto", "none") else call
    assert accepts(body) == (reasoning != "enabled")
    assert accepts(_INKLING_2_THINKING + body) == (reasoning != "disabled")
    assert not accepts(_INKLING_2_THINKING * 2 + body)
    assert not accepts("Plan.\n<|end_message|>" + body)


@pytest.mark.parametrize(
    "output",
    [
        _inkling_2_call("unknown"),
        # The header and the body must name the same tool.
        _inkling_2_call().replace("<|message_model|>search", "<|message_model|>web.find"),
        _inkling_2_call().replace("<|message_model|>search", "<|message_model|>"),
        _inkling_2_call().replace("<|message_model|>", ""),
        _inkling_2_call().replace("<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>"),
        _inkling_2_call().replace('"args"', '"arguments"'),
        _inkling_2_call(args='{"limit":0,"query":"x"}'),
        _inkling_2_call(args='{"limit":"2","query":"x"}'),
        _inkling_2_call(args='{"limit":2}'),
        _inkling_2_call(args='{"limit":2,"query":"x","extra":1}'),
        _inkling_2_call().replace("<|end_message|>", ""),
        # <|content_model_end_sampling|> is the stop token, not part of the structural tag.
        _inkling_2_call() + "<|content_model_end_sampling|>",
        _inkling_2_call() + "trailing text",
    ],
)
def test_inkling_2_rejects_invalid_calls(output):
    assert not _inkling_2_accepts(output, reasoning="disabled", tool_choice="required")


@pytest.mark.parametrize("policy", ["auto", "forced"])
@pytest.mark.parametrize(
    "output", [_inkling_2_call("unknown"), _inkling_2_call(args='{"limit":"2","query":"x"}')]
)
def test_inkling_2_tool_choice_rejects_invalid_calls(policy, output):
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    assert not _inkling_2_accepts(output, reasoning="disabled", tool_choice=choice)


@pytest.mark.parametrize("any_order", [False, True])
def test_inkling_2_argument_key_order(any_order):
    """Top-level keys follow the template's sorted order; nested keys keep the declared order."""
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "filter": {
                "type": "object",
                "properties": {"unit": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["unit", "days"],
                "additionalProperties": False,
            },
        },
        "required": ["query", "filter"],
        "additionalProperties": False,
    }
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]
    original = copy.deepcopy(tools)

    accepts = _inkling_2_argument_acceptor(tools, any_order=any_order)

    assert accepts('{"filter":{"unit":"C","days":2},"query":"x"}')
    assert accepts('{"query":"x","filter":{"unit":"C","days":2}}') == any_order
    assert accepts('{"filter":{"days":2,"unit":"C"},"query":"x"}') == any_order
    # The caller's schema is not reordered in place.
    assert tools == original
    assert list(tools[0]["function"]["parameters"]["properties"]) == ["query", "filter"]


@pytest.mark.parametrize(
    "marker",
    [
        "<|message_model|>",
        "<|message_user|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ],
)
def test_inkling_2_free_text_excludes_markers(marker):
    answer = f"<|message_model|><|content_text|>before {marker} after<|end_message|>"
    thinking = (
        f"<|message_model|><|content_thinking|>before {marker} after<|end_message|>"
        + _INKLING_2_ANSWER
    )
    assert not _inkling_2_accepts(answer, reasoning="disabled")
    assert not _inkling_2_accepts(thinking, reasoning="enabled")
    # <|end_message|> still closes a block when markers are otherwise allowed.
    allowed = marker != "<|end_message|>"
    assert _inkling_2_accepts(answer, reasoning="disabled", exclude_special_tokens=False) == allowed
    assert (
        _inkling_2_accepts(thinking, reasoning="enabled", exclude_special_tokens=False) == allowed
    )


def test_inkling_2_argument_strings_follow_exclude_special_tokens():
    output = _inkling_2_call(args='{"limit":2,"query":"a <|end_message|> b"}')
    kwargs: Dict[str, Any] = {"reasoning": "disabled", "tool_choice": "required"}
    assert not _inkling_2_accepts(output, **kwargs)
    assert _inkling_2_accepts(output, exclude_special_tokens=False, **kwargs)


def test_inkling_2_empty_arguments():
    parameters = {"type": "object", "properties": {}, "additionalProperties": False}
    tools = [{"type": "function", "function": {"name": "search", "parameters": parameters}}]
    accepts = _inkling_2_argument_acceptor(tools)
    assert accepts("{}")
    assert not accepts('{"extra":1}')


@pytest.mark.parametrize(
    "function",
    [
        {"name": "search"},
        {"name": "search", "parameters": None},
        {"name": "search", "parameters": {}},
        {"name": "search", "parameters": {"description": "Tool arguments"}},
        {
            "name": "search",
            "parameters": {
                "title": "Arguments",
                "description": "Tool arguments",
                "$comment": "Metadata only",
                "$defs": {"Unused": {"type": "string"}},
                "default": {},
                "examples": [{"nested": {"$ref": "literal data"}}],
                "deprecated": False,
                "readOnly": False,
                "writeOnly": True,
            },
        },
        {"name": "search", "parameters": _INKLING_2_SCHEMA, "strict": False},
    ],
)
def test_inkling_2_unconstrained_parameters(function):
    original = copy.deepcopy(function)
    tools = [{"type": "function", "function": function}]

    accepts = _inkling_2_argument_acceptor(tools)

    assert accepts("{}")
    assert accepts('{"extra":["free",1]}')
    # The template renders arguments only as an object.
    for args in ("null", '"text"', "[1]", "2"):
        assert not accepts(args)

    assert function == original
    if (function.get("parameters") or {}).get("description"):
        normalized = _inkling_2_arguments_schema(function["parameters"])
        for key, value in function["parameters"].items():
            assert normalized[key] == value


_INKLING_2_ZA = {
    "type": "object",
    "properties": {"z": {"type": "string"}, "a": {"type": "string"}},
    "required": ["z", "a"],
    "additionalProperties": False,
}
_INKLING_2_Q = {
    "type": "object",
    "properties": {"q": {"type": "integer"}},
    "required": ["q"],
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({"$ref": "#/$defs/ZA", "$defs": {"ZA": _INKLING_2_ZA}}, id="ref"),
        pytest.param({"anyOf": [_INKLING_2_ZA, _INKLING_2_Q]}, id="anyOf"),
        pytest.param(
            {
                "oneOf": [{"$ref": "#/$defs/ZA"}, {"$ref": "#/$defs/Q"}],
                "$defs": {"ZA": _INKLING_2_ZA, "Q": _INKLING_2_Q},
            },
            id="oneOf-refs",
        ),
        pytest.param({"allOf": [_INKLING_2_ZA]}, id="allOf"),
        *[
            pytest.param(
                {"$ref": "#/$defs/Args", "$defs": {"Args": {keyword: [_INKLING_2_ZA]}}},
                id=f"ref-{keyword}",
            )
            for keyword in ("anyOf", "oneOf", "allOf")
        ],
        pytest.param(
            {
                "$ref": "#/$defs/Args",
                "$defs": {
                    "Args": {"anyOf": [{"oneOf": [{"$ref": "#/$defs/ZA"}]}]},
                    "ZA": {"allOf": [_INKLING_2_ZA]},
                },
            },
            id="ref-nested-combinators",
        ),
        pytest.param(
            {
                "anyOf": [{"$ref": "#/$defs/Args"}, {"$ref": "#/$defs/Args"}],
                "$defs": {"Args": {"anyOf": [_INKLING_2_ZA]}},
            },
            id="ref-shared-branches",
        ),
        pytest.param(
            {
                "$ref": "#/$defs/0",
                "$defs": {
                    **{str(i): {"$ref": f"#/$defs/{i + 1}"} for i in range(12)},
                    "12": {"anyOf": [_INKLING_2_ZA]},
                },
            },
            id="ref-long-chain",
        ),
        pytest.param({"$ref": "#/$defs/Z%20A", "$defs": {"Z A": _INKLING_2_ZA}}, id="ref-percent"),
        pytest.param(
            {"$ref": "#/$defs/U/anyOf/0", "$defs": {"U": {"anyOf": [_INKLING_2_ZA]}}},
            id="ref-array-index",
        ),
        pytest.param(
            {
                "$ref": "#/$defs/Root",
                "$defs": {
                    # The target's own $defs must not hide the root's.
                    "Root": {
                        **_INKLING_2_ZA,
                        "$defs": {},
                        "properties": {"z": {"$ref": "#/$defs/Shared"}, "a": {"type": "string"}},
                    },
                    "Shared": {"type": "string"},
                },
            },
            id="ref-target-with-defs",
        ),
    ],
)
def test_inkling_2_top_level_key_order_through_root_ref_and_combinators(schema):
    _check_inkling_2_top_level_key_order(schema)


def _check_inkling_2_top_level_key_order(schema):
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]
    original = copy.deepcopy(tools)

    accepts = _inkling_2_argument_acceptor(tools)

    assert accepts('{"a":"1","z":"2"}')
    assert not accepts('{"z":"2","a":"1"}')
    assert tools == original


@pytest.mark.parametrize(
    "annotation,value",
    [
        ("default", {"z": "Z", "a": "A"}),
        ("examples", [{"z": "Z", "a": "A"}]),
        ("deprecated", False),
        ("readOnly", False),
        ("writeOnly", True),
    ],
)
def test_inkling_2_root_ref_annotations_preserve_sorting(annotation, value):
    schema = {"$ref": "#/$defs/ZA", "$defs": {"ZA": _INKLING_2_ZA}, annotation: value}
    original = copy.deepcopy(schema)
    _check_inkling_2_top_level_key_order(schema)
    normalized = _inkling_2_arguments_schema(schema)
    assert normalized[annotation] == value
    assert schema == original


@pytest.mark.parametrize("through_combinator", [False, True])
def test_inkling_2_root_ref_keeps_nested_key_order(through_combinator):
    schema = {
        "$ref": "#/$defs/Root",
        "$defs": {
            "Root": {
                "type": "object",
                "properties": {"z": {"type": "string"}, "n": {"$ref": "#/$defs/Nested"}},
                "required": ["z", "n"],
                "additionalProperties": False,
            },
            "Nested": {
                "type": "object",
                "properties": {"y": {"type": "string"}, "b": {"type": "string"}},
                "required": ["y", "b"],
                "additionalProperties": False,
            },
        },
    }
    if through_combinator:
        schema["$defs"]["Root"] = {"anyOf": [schema["$defs"]["Root"]]}
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]

    accepts = _inkling_2_argument_acceptor(tools)

    assert accepts('{"n":{"y":"1","b":"2"},"z":"3"}')
    assert not accepts('{"n":{"b":"2","y":"1"},"z":"3"}')


def test_inkling_2_root_ref_with_sibling_keywords_preserves_constraints():
    schema = {
        "$ref": "#/$defs/A",
        "properties": {"b": {"type": "string"}},
        "required": ["b"],
        "$defs": {
            "A": {
                "type": "object",
                "properties": {"z": {"type": "string"}, "c": {"type": "string"}},
            }
        },
    }
    original = copy.deepcopy(schema)
    normalized = _inkling_2_arguments_schema(schema)
    # Preserve siblings during normalization; enforcing $ref siblings is the
    # converter's responsibility, not a side effect of argument key ordering.
    assert normalized["properties"] == schema["properties"]
    assert normalized["required"] == schema["required"]
    target = _resolve_json_pointer(normalized, normalized["$ref"])
    assert list(target["properties"]) == ["c", "z"]
    assert schema == original


def test_inkling_2_root_ref_with_type_sorts_only_outer_keys():
    target = {
        "type": "object",
        "properties": {
            "z": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/Args"}]},
            "a": {"type": "integer"},
        },
        "required": ["z", "a"],
        "additionalProperties": False,
    }
    schema = {"$ref": "#/$defs/Args", "type": "object", "$defs": {"Args": target}}
    original = copy.deepcopy(schema)
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]
    accepts = _inkling_2_argument_acceptor(tools)
    assert accepts('{"a":1,"z":null}')
    assert accepts('{"a":1,"z":{"z":null,"a":2}}')
    assert not accepts('{"z":null,"a":1}')
    assert not accepts('{"a":1,"z":{"a":2,"z":null}}')
    normalized = _inkling_2_arguments_schema(schema)
    assert normalized["type"] == "object"
    assert normalized["$defs"]["Args"] == target
    assert schema == original


@pytest.mark.parametrize(
    "wrapper,branch_ref",
    [(None, False)]
    + [
        (wrapper, branch_ref)
        for wrapper in ("anyOf", "oneOf", "allOf")
        for branch_ref in (False, True)
    ],
)
def test_inkling_2_recursive_root_preserves_nested_order(wrapper, branch_ref):
    schema = {
        "type": "object",
        "properties": {"z": {"anyOf": [{"type": "null"}, {"$ref": "#"}]}, "a": {"type": "integer"}},
        "required": ["z", "a"],
        "additionalProperties": False,
    }
    if wrapper:
        if branch_ref:
            schema["properties"]["z"]["anyOf"][1]["$ref"] = f"#/{wrapper}/0"
        schema = {wrapper: [schema]}
    original = copy.deepcopy(schema)
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]

    accepts = _inkling_2_argument_acceptor(tools)

    assert accepts('{"a":1,"z":{"z":null,"a":2}}')
    assert accepts('{"a":1,"z":{"z":{"z":null,"a":3},"a":2}}')
    assert not accepts('{"a":1,"z":{"a":2,"z":null}}')
    assert not accepts('{"z":null,"a":1}')
    assert not accepts('{"a":1,"z":{"z":null,"a":"wrong"}}')
    assert schema == original


def test_inkling_2_relocated_refs_preserve_metadata_and_pointer_encoding():
    schema = {
        "type": "object",
        "properties": {
            "z": {"anyOf": [{"type": "null"}, {"$ref": "#"}]},
            "a": {"$ref": "#/$defs/A%20~1~0"},
        },
        "required": ["z", "a"],
        "additionalProperties": False,
        "$defs": {"__inkling_original": {"type": "boolean"}, "A /~": {"type": "integer"}},
        "default": {"$ref": "#", "z": None, "a": 1},
        "examples": [{"$ref": "#/$defs/A%20~1~0"}],
    }
    original = copy.deepcopy(schema)
    normalized = _inkling_2_arguments_schema(schema)
    assert normalized["default"] == schema["default"]
    assert normalized["examples"] == schema["examples"]
    assert normalized["$defs"]["__inkling_original"] == {"type": "boolean"}
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]
    assert _inkling_2_accepts(
        _inkling_2_call(args='{"a":1,"z":{"z":null,"a":2}}'),
        tools=tools,
        reasoning="disabled",
        tool_choice="required",
    )
    assert schema == original


def test_inkling_2_shared_refs_do_not_expand_the_schema():
    branches = [{"$ref": "#/$defs/A"}] * 8
    schema = {"anyOf": branches, "$defs": {"A": {"anyOf": branches}}}
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]
    tag = get_model_structural_tag("inkling_2", tools=tools, tool_choice="required")
    [node] = _collect_json_schema_nodes(tag)
    assert len(json.dumps(node.json_schema)) < 4 * len(json.dumps(schema))


@pytest.mark.parametrize(
    "definitions",
    [
        {"A": {"$ref": "#/$defs/A"}},
        {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}},
        {"A": {"anyOf": [{"$ref": "#/$defs/A"}, _INKLING_2_ZA]}},
    ],
)
def test_inkling_2_schema_normalization_cycles(definitions):
    schema = {"$ref": "#/$defs/A", "$defs": definitions}
    original = copy.deepcopy(schema)
    normalized = _inkling_2_arguments_schema(schema)
    if "anyOf" in definitions["A"]:
        normalized = _resolve_json_pointer(normalized, normalized["$ref"])
        assert normalized["anyOf"][0] == {"$ref": "#/$defs/A"}
        assert list(normalized["anyOf"][1]["properties"]) == ["a", "z"]
    else:
        assert normalized == schema
    assert schema == original


def test_inkling_2_schema_normalization_preserves_shared_nested_definition():
    schema = {
        "$ref": "#/$defs/Args",
        "$defs": {
            "Args": {"anyOf": [{"$ref": "#/$defs/Shared"}]},
            "Shared": {
                "type": "object",
                "properties": {"z": {"$ref": "#/$defs/Shared"}, "a": {"type": "string"}},
            },
        },
    }
    original = copy.deepcopy(schema)
    normalized = _inkling_2_arguments_schema(schema)
    root = _resolve_json_pointer(normalized, normalized["$ref"])
    shared = _resolve_json_pointer(normalized, root["anyOf"][0]["$ref"])
    assert list(shared["properties"]) == ["a", "z"]
    assert shared["properties"]["z"] == {"$ref": "#/$defs/Shared"}
    assert list(normalized["$defs"]["Shared"]["properties"]) == ["z", "a"]
    assert schema == original


@pytest.mark.parametrize("depth", [4, 14, 28])
def test_inkling_2_shared_acyclic_refs_stay_linear(depth):
    definitions = {"Leaf": copy.deepcopy(_INKLING_2_ZA)}
    target = "Leaf"
    for index in range(depth):
        name = f"Branch{index}"
        definitions[name] = {"anyOf": [{"$ref": f"#/$defs/{target}"}] * 2}
        target = name
    schema = {"$ref": f"#/$defs/{target}", "$defs": definitions}
    original = json.dumps(schema)
    normalized = _inkling_2_arguments_schema(schema)

    # Measure serialized size: sharing Python dictionaries alone does not prevent
    # exponential expansion when the schema is passed to the compiler as JSON.
    assert len(json.dumps(normalized)) < 5 * len(original)
    assert json.dumps(schema) == original
    node = _resolve_json_pointer(normalized, normalized["$ref"])
    for _ in range(depth):
        left, right = node["anyOf"]
        assert left == right
        node = _resolve_json_pointer(normalized, left["$ref"])
    assert list(node["properties"]) == ["a", "z"]
    if depth == 4:
        _check_inkling_2_top_level_key_order(schema)


def test_inkling_2_shared_ref_normalization_keeps_original_root_and_names():
    schema = {
        "anyOf": [{"$ref": "#/$defs/Args"}] * 2,
        "$defs": {
            "__inkling_sorted": {"type": "integer"},
            "Args": {
                "type": "object",
                "properties": {
                    "z": {"anyOf": [{"type": "null"}, {"$ref": "#"}]},
                    "a": {"$ref": "#/$defs/__inkling_sorted"},
                },
                "required": ["z", "a"],
                "additionalProperties": False,
            },
        },
    }
    original = json.dumps(schema)
    normalized = _inkling_2_arguments_schema(schema)
    assert normalized["$defs"]["__inkling_sorted"] == {"type": "integer"}
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]
    accepts = _inkling_2_argument_acceptor(tools)
    assert accepts('{"a":1,"z":{"z":null,"a":2}}')
    assert not accepts('{"a":1,"z":{"a":2,"z":null}}')
    assert json.dumps(schema) == original


@pytest.mark.parametrize("keyword", ["const", "enum"])
@pytest.mark.parametrize("wrapper", [None, "anyOf", "oneOf", "allOf", "$ref", "shared"])
def test_inkling_2_object_literals_sort_only_outer_keys(keyword, wrapper):
    value = {"z": {"y": 1, "b": 2}, "a": 3}
    literal = {keyword: value if keyword == "const" else [value, {"z": 4, "a": 5}]}
    schema = literal
    if wrapper == "$ref":
        schema = {"$ref": "#/$defs/Args", "$defs": {"Args": literal}}
    elif wrapper == "shared":
        schema = {"anyOf": [{"$ref": "#/$defs/Args"}] * 2, "$defs": {"Args": literal}}
    elif wrapper:
        schema = {wrapper: [literal]}
    original = json.dumps(schema)
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]
    accepts = _inkling_2_argument_acceptor(tools)
    assert accepts('{"a":3,"z":{"y":1,"b":2}}')
    assert not accepts('{"z":{"y":1,"b":2},"a":3}')
    assert not accepts('{"a":3,"z":{"b":2,"y":1}}')
    if keyword == "enum":
        assert accepts('{"a":5,"z":4}')
    if wrapper == "shared":
        normalized = _inkling_2_arguments_schema(schema)
        left, right = normalized["anyOf"]
        assert left == right
        assert "$ref" in left
    assert json.dumps(schema) == original


def test_inkling_2_literal_normalization_preserves_nonobjects_and_instance_data():
    # Keys inside literal values are data, even when they spell schema keywords.
    value = {"z": {"$ref": "#", "a": 1}, "$ref": "literal"}
    schema = {"enum": [value, None, 7, "text", [value]]}
    original = json.dumps(schema)
    normalized = _inkling_2_arguments_schema(schema)
    assert list(normalized["enum"][0]) == ["$ref", "z"]
    assert json.dumps(normalized["enum"][0]["z"]) == json.dumps(value["z"])
    assert json.dumps(normalized["enum"][1:]) == json.dumps(schema["enum"][1:])
    assert json.dumps(schema) == original
    for value in (None, 7, "text", [value]):
        schema = {"const": value}
        assert _inkling_2_arguments_schema(schema) is schema


def test_inkling_2_top_level_keys_sort_by_code_point():
    """The template's dictsort is case-sensitive, so uppercase keys come first."""
    schema = {
        "type": "object",
        "properties": {"b": {"type": "string"}, "B": {"type": "string"}},
        "required": ["b", "B"],
        "additionalProperties": False,
    }
    tools = [{"type": "function", "function": {"name": "search", "parameters": schema}}]
    accepts = _inkling_2_argument_acceptor(tools)
    assert accepts('{"B":"1","b":"2"}')
    assert not accepts('{"b":"2","B":"1"}')


def test_inkling_2_tool_name_is_json_encoded_in_the_call_body():
    name = 'say"天气'
    tools = [{"type": "function", "function": {"name": name, "parameters": None}}]
    output = (
        f"<|message_model|>{name}<|content_invoke_tool_json|>"
        '{"name":"say\\"天气","args":{}}<|end_message|>'
    )
    assert _inkling_2_accepts(output, tools=tools, reasoning="disabled", tool_choice="required")


def test_inkling_2_rejects_builtin_tools():
    with pytest.raises(ValueError, match="does not support builtin tools"):
        get_model_structural_tag("inkling_2", tools=[{"type": "web_search"}])


# ---------- Test: parallel_tool_calls ----------

_PARALLEL_TOOLS = make_tools(["t1", "t2"])

_KIMI_CALL = (
    '<|tool_call_begin|>functions.{n}:0<|tool_call_argument_begin|>{{"q": "v"}}<|tool_call_end|>'
)
_DEEPSEEK_R1_CALL = (
    '<｜tool▁call▁begin｜>function<｜tool▁sep｜>{n}\n```json\n{{"q": "v"}}\n```<｜tool▁call▁end｜>'
)
_COHERE_CALL = (
    '<cofl:tool_call id="0" name="{n}"><cofl:value name="q" type="raw">v</cofl:value>'
    "</cofl:tool_call>"
)
_KIMI_K3_CALL = (
    '<|open|>call tool="{n}" index="1"<|sep|>'
    '<|open|>argument key="q" type="string"<|sep|>v<|close|>argument<|sep|>'
    "<|close|>call<|sep|>"
)

# (model, output with one tool call, the same output with two tool calls)
_MUSE_T_CALL = (
    ' to={n}<|message|><atem:function_calls>\n<atem:invoke name="{n}">\n'
    '<atem:parameter name="q">v</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
)

_parallel_tool_calls_cases = [
    pytest.param(
        "muse",
        _MUSE_T_CALL.format(n="t1"),
        _MUSE_T_CALL.format(n="t1") + "<|eom|><|start|>assistant" + _MUSE_T_CALL.format(n="t2"),
        id="muse",
    ),
    pytest.param(
        "inkling_2",
        _inkling_2_call("t1", '{"q":"v"}'),
        _inkling_2_call("t1", '{"q":"v"}') + _inkling_2_call("t2", '{"q":"v"}'),
        id="inkling_2",
    ),
    pytest.param(
        "mimo",
        "<tool_call><function=t1><parameter=q>v</parameter></function></tool_call>",
        "<tool_call><function=t1><parameter=q>v</parameter></function></tool_call>"
        "<tool_call><function=t2><parameter=q>v</parameter></function></tool_call>",
        id="mimo",
    ),
    pytest.param(
        "llama",
        '{"name": "t1", "parameters": {"q": "v"}}',
        '{"name": "t1", "parameters": {"q": "v"}}{"name": "t2", "parameters": {"q": "v"}}',
        id="llama",
    ),
    pytest.param(
        "qwen_3",
        '<tool_call>\n{"name": "t1", "arguments": {"q": "v"}}\n</tool_call>',
        '<tool_call>\n{"name": "t1", "arguments": {"q": "v"}}\n</tool_call>'
        '<tool_call>\n{"name": "t2", "arguments": {"q": "v"}}\n</tool_call>',
        id="qwen_3",
    ),
    pytest.param(
        "qwen_3_5",
        "<tool_call>\n<function=t1>\n<parameter=q>v</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=t1>\n<parameter=q>v</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=t2>\n<parameter=q>v</parameter>\n</function>\n</tool_call>",
        id="qwen_3_5",
    ),
    pytest.param(
        "glm_4_7",
        "<tool_call>t1<arg_key>q</arg_key><arg_value>v</arg_value></tool_call>",
        "<tool_call>t1<arg_key>q</arg_key><arg_value>v</arg_value></tool_call>"
        "<tool_call>t2<arg_key>q</arg_key><arg_value>v</arg_value></tool_call>",
        id="glm_4_7",
    ),
    pytest.param(
        "exaone",
        '<tool_call>{"name": "t1", "arguments": {"q": "v"}}</tool_call>',
        '<tool_call>{"name": "t1", "arguments": {"q": "v"}}</tool_call>'
        '<tool_call>{"name": "t2", "arguments": {"q": "v"}}</tool_call>',
        id="exaone",
    ),
    pytest.param(
        "kimi",
        "<|tool_calls_section_begin|>" + _KIMI_CALL.format(n="t1") + "<|tool_calls_section_end|>",
        "<|tool_calls_section_begin|>"
        + _KIMI_CALL.format(n="t1")
        + _KIMI_CALL.format(n="t2")
        + "<|tool_calls_section_end|>",
        id="kimi",
    ),
    pytest.param(
        "kimi_k3",
        "<|close|>response<|sep|><|open|>tools<|sep|>"
        + _KIMI_K3_CALL.format(n="t1")
        + "<|close|>tools<|sep|><|close|>message<|sep|>",
        "<|close|>response<|sep|><|open|>tools<|sep|>"
        + _KIMI_K3_CALL.format(n="t1")
        + _KIMI_K3_CALL.format(n="t2")
        + "<|close|>tools<|sep|><|close|>message<|sep|>",
        id="kimi_k3",
    ),
    pytest.param(
        "deepseek_r1",
        "<｜tool▁calls▁begin｜>" + _DEEPSEEK_R1_CALL.format(n="t1") + "<｜tool▁calls▁end｜>",
        "<｜tool▁calls▁begin｜>"
        + _DEEPSEEK_R1_CALL.format(n="t1")
        + "\n"
        + _DEEPSEEK_R1_CALL.format(n="t2")
        + "<｜tool▁calls▁end｜>",
        id="deepseek_r1",
    ),
    pytest.param(
        "cohere",
        "<cofl:tool_calls>" + _COHERE_CALL.format(n="t1") + "</cofl:tool_calls>",
        "<cofl:tool_calls>"
        + _COHERE_CALL.format(n="t1")
        + _COHERE_CALL.format(n="t2")
        + "</cofl:tool_calls>",
        id="cohere",
    ),
]


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
@pytest.mark.parametrize("model, one_call, two_calls", _parallel_tool_calls_cases)
def test_parallel_tool_calls_limits_the_response_to_one_call(
    model: str, one_call: str, two_calls: str, tool_choice: str
):
    """parallel_tool_calls=False keeps a single call and rejects a second one."""
    kwargs: Dict[str, Any] = {
        "tools": _PARALLEL_TOOLS,
        "tool_choice": tool_choice,
        "reasoning": False,
    }
    parallel = get_model_structural_tag(model, **kwargs)
    check_stag_with_instance(parallel, one_call, True)
    check_stag_with_instance(parallel, two_calls, True)

    single = get_model_structural_tag(model, parallel_tool_calls=False, **kwargs)
    check_stag_with_instance(single, one_call, True)
    check_stag_with_instance(single, two_calls, False)


_HARMONY_SEPARATOR = "<|start|>assistant"
_HARMONY_ANALYSIS = "<|channel|>analysis<|message|>plan<|end|>"
_HARMONY_FINAL = "<|channel|>final<|message|>answer<|return|>"


def _harmony_call(name: str) -> str:
    return (
        f'<|channel|>commentary to=functions.{name}<|constrain|>json<|message|>{{"q": "v"}}<|call|>'
    )


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
def test_parallel_tool_calls_harmony_keeps_non_tool_messages(tool_choice: str):
    """Harmony caps the tool-call messages only, not the whole message stream."""
    single = get_model_structural_tag(
        "harmony",
        tools=_PARALLEL_TOOLS,
        tool_choice=tool_choice,
        reasoning=True,
        parallel_tool_calls=False,
    )
    one_call = _HARMONY_ANALYSIS + _HARMONY_SEPARATOR + _harmony_call("t1")
    two_calls = one_call + _HARMONY_SEPARATOR + _harmony_call("t2")

    # An analysis message keeps its place before the single tool call. On its own it is an
    # answer without a tool call, which "required" does not allow.
    check_stag_with_instance(single, _HARMONY_ANALYSIS, tool_choice == "auto")
    check_stag_with_instance(single, _harmony_call("t1"), True)
    check_stag_with_instance(single, one_call, True)
    check_stag_with_instance(single, two_calls, False)


def test_parallel_tool_calls_harmony_auto_keeps_the_final_message():
    """Only tool calls are capped: analysis plus a final answer stays valid."""
    single = get_model_structural_tag(
        "harmony", tools=_PARALLEL_TOOLS, reasoning=True, parallel_tool_calls=False
    )
    check_stag_with_instance(single, _HARMONY_ANALYSIS + _HARMONY_SEPARATOR + _HARMONY_FINAL, True)


_HARMONY_FORCE_T1 = {"type": "function", "function": {"name": "t1"}}


@pytest.mark.parametrize("parallel_tool_calls", [True, False])
@pytest.mark.parametrize("reasoning", ["enabled", "disabled", "auto"])
@pytest.mark.parametrize("tool_choice", ["required", _HARMONY_FORCE_T1], ids=["required", "forced"])
def test_harmony_required_and_forced_need_a_tool_call(
    tool_choice: Any, reasoning: str, parallel_tool_calls: bool
):
    """Under "required" or a forced tool, a harmony response must contain a tool call."""
    stag = get_model_structural_tag(
        "harmony",
        tools=_PARALLEL_TOOLS,
        tool_choice=tool_choice,
        reasoning=reasoning,
        parallel_tool_calls=parallel_tool_calls,
    )
    analysis_on = reasoning != "disabled"
    check_stag_with_instance(stag, "", False)
    check_stag_with_instance(stag, _HARMONY_ANALYSIS, False)
    check_stag_with_instance(
        stag, _HARMONY_ANALYSIS + _HARMONY_SEPARATOR + _HARMONY_ANALYSIS, False
    )
    check_stag_with_instance(stag, _HARMONY_FINAL, False)
    check_stag_with_instance(stag, _harmony_call("t1"), True)
    check_stag_with_instance(
        stag, _HARMONY_ANALYSIS + _HARMONY_SEPARATOR + _harmony_call("t1"), analysis_on
    )


@pytest.mark.parametrize("reasoning", ["enabled", "disabled"])
@pytest.mark.parametrize(
    "tool_choice", ["required", {"type": "web_search_preview"}], ids=["required", "forced"]
)
def test_harmony_required_and_forced_builtin_tool_needs_a_call(tool_choice: Any, reasoning: str):
    """Builtin tools follow the same rules as function tools under "required" and forced."""
    stag = get_model_structural_tag(
        "harmony",
        tools=[
            {"type": "web_search_preview", "name": "browser.search", "parameters": SIMPLE_SCHEMA}
        ],
        tool_choice=tool_choice,
        reasoning=reasoning,
    )
    call = '<|channel|>commentary to=browser.search code<|message|>{"q": "v"}<|call|>'
    forced = tool_choice != "required"
    check_stag_with_instance(stag, "", False)
    check_stag_with_instance(stag, _HARMONY_ANALYSIS, False)
    check_stag_with_instance(stag, call, True)
    # parallel_tool_calls defaults to True: "required" allows more calls, forced exactly one.
    check_stag_with_instance(stag, call + _HARMONY_SEPARATOR + call, not forced)


def test_harmony_forced_allows_exactly_one_call():
    """A forced tool is called exactly once, also when parallel tool calls are allowed."""
    stag = get_model_structural_tag(
        "harmony", tools=_PARALLEL_TOOLS, tool_choice=_HARMONY_FORCE_T1, parallel_tool_calls=True
    )
    one_call = _harmony_call("t1")
    check_stag_with_instance(stag, one_call, True)
    check_stag_with_instance(stag, one_call + _HARMONY_SEPARATOR + one_call, False)


def test_harmony_required_ends_with_the_tool_call():
    """Under "required", no message may follow the last tool call."""
    stag = get_model_structural_tag(
        "harmony", tools=_PARALLEL_TOOLS, tool_choice="required", parallel_tool_calls=True
    )
    two_calls = _harmony_call("t1") + _HARMONY_SEPARATOR + _harmony_call("t2")
    check_stag_with_instance(stag, two_calls, True)
    check_stag_with_instance(
        stag, _harmony_call("t1") + _HARMONY_SEPARATOR + _HARMONY_ANALYSIS, False
    )


@pytest.mark.parametrize("parallel_tool_calls", [True, False])
@pytest.mark.parametrize("reasoning", ["enabled", "disabled"])
def test_harmony_auto_still_allows_answers_without_a_call(
    reasoning: str, parallel_tool_calls: bool
):
    """Under "auto", an answer without a tool call stays valid."""
    stag = get_model_structural_tag(
        "harmony",
        tools=_PARALLEL_TOOLS,
        tool_choice="auto",
        reasoning=reasoning,
        parallel_tool_calls=parallel_tool_calls,
    )
    check_stag_with_instance(stag, "", True)
    check_stag_with_instance(stag, _HARMONY_FINAL, True)
    check_stag_with_instance(stag, _HARMONY_ANALYSIS, reasoning != "disabled")


def test_parallel_tool_calls_rejects_non_bool():
    with pytest.raises(ValueError, match="parallel_tool_calls"):
        get_model_structural_tag(
            "qwen_3", tools=_PARALLEL_TOOLS, parallel_tool_calls="no"  # type: ignore[arg-type]
        )


# ---------- token_markers: match control markers by token instead of by string ----------

_TOKEN_MARKER_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
_TOKEN_MARKER_TOOLS = make_tools(["get_weather", "get_time"], _TOKEN_MARKER_SCHEMA)


def _token_marker_tag_format(model: str, tool_choice: Any, reasoning: bool = False):
    return get_model_structural_tag(
        model,
        tools=_TOKEN_MARKER_TOOLS,
        tool_choice=tool_choice,
        reasoning=reasoning,
        token_markers=True,
    ).format


def test_token_markers_default_off_keeps_string_markers():
    default = get_model_structural_tag(
        "glm_4_7", tools=_TOKEN_MARKER_TOOLS, tool_choice="required", reasoning=False
    )
    explicit = get_model_structural_tag(
        "glm_4_7",
        tools=_TOKEN_MARKER_TOOLS,
        tool_choice="required",
        reasoning=False,
        token_markers=False,
    )
    assert explicit == default
    assert isinstance(default.format, TriggeredTagsFormat)


@pytest.mark.parametrize("model", ["glm_4_7", "qwen_3_5", "qwen_3_coder", "qwen_3"])
def test_token_markers_required_dispatches_on_tool_call_token(model: str):
    fmt = _token_marker_tag_format(model, "required")

    assert isinstance(fmt, TokenTriggeredTagsFormat)
    assert fmt.trigger_tokens == ["<tool_call>"]
    assert fmt.at_least_one is True
    assert "</think>" in fmt.exclude_tokens
    assert len(fmt.tags) == 2
    for tag in fmt.tags:
        assert tag.begin == TokenFormat(token="<tool_call>")
        assert tag.end == TokenFormat(token="</tool_call>")
        # The tool name and any template text stay literal inside the tag.
        assert isinstance(tag.content, SequenceFormat)
        assert isinstance(tag.content.elements[0], ConstStringFormat)
        assert any(isinstance(element, JSONSchemaFormat) for element in tag.content.elements)


def test_token_markers_glm_forced_and_reasoning_prefix():
    fmt = _token_marker_tag_format(
        "glm_4_7", {"type": "function", "function": {"name": "get_weather"}}, reasoning=True
    )

    assert isinstance(fmt, SequenceFormat)
    prefix, call = fmt.elements
    # The reasoning block is closed by the dedicated </think> token.
    assert isinstance(prefix, TagFormat)
    assert prefix.begin == ""
    assert prefix.end == TokenFormat(token="</think>")
    assert isinstance(call, TagFormat)
    assert call.begin == TokenFormat(token="<tool_call>")
    assert call.content == SequenceFormat(
        elements=[
            ConstStringFormat(value="get_weather"),
            JSONSchemaFormat(json_schema=_TOKEN_MARKER_SCHEMA, style="glm_xml"),
        ]
    )
    assert call.end == TokenFormat(token="</tool_call>")


def test_token_markers_qwen_3_coder_keeps_function_wrapper_literal():
    fmt = _token_marker_tag_format("qwen_3_coder", "auto")

    assert isinstance(fmt, TokenTriggeredTagsFormat)
    assert fmt.at_least_one is False
    tag = fmt.tags[0]
    assert tag.content == SequenceFormat(
        elements=[
            ConstStringFormat(value="\n<function=get_weather>\n"),
            JSONSchemaFormat(json_schema=_TOKEN_MARKER_SCHEMA, style="qwen_xml"),
            ConstStringFormat(value="\n</function>\n"),
        ]
    )


def test_token_markers_rejects_models_without_declared_markers():
    with pytest.raises(ValueError, match="token_markers is not supported"):
        get_model_structural_tag("llama", tools=_TOKEN_MARKER_TOOLS, token_markers=True)


def test_token_markers_rejects_non_bool():
    with pytest.raises(ValueError, match="token_markers"):
        get_model_structural_tag(
            "qwen_3", tools=_TOKEN_MARKER_TOOLS, token_markers="yes"  # type: ignore[arg-type]
        )


def test_bind_marker_tokens_is_noop_without_occurrences():
    structural_tag = get_model_structural_tag("llama", tools=_TOKEN_MARKER_TOOLS)
    assert _bind_marker_tokens(structural_tag, ["<tool_call>"]) is structural_tag
    assert _bind_marker_tokens(structural_tag, []) is structural_tag


@pytest.mark.parametrize("end", ["</think>", "\n</think>"])
def test_bind_marker_tokens_makes_free_text_under_token_end_token_level(end: str):
    structural_tag = StructuralTag(
        format=TagFormat(begin="", content=AnyTextFormat(excludes=["<think>"]), end=end)
    )
    tag = _bind_marker_tokens(structural_tag, ["<think>", "</think>"]).format

    assert isinstance(tag, TagFormat)
    assert tag.end == TokenFormat(token="</think>")
    content = tag.content.elements[0] if isinstance(tag.content, SequenceFormat) else tag.content
    assert content == AnyTokensFormat(exclude_tokens=["<think>"])


def test_bind_marker_tokens_converts_nested_free_text_but_not_nested_tags():
    inner = TagFormat(begin="<a>", content=AnyTextFormat(), end="</a>")
    content = SequenceFormat(
        elements=[OptionalFormat(content=AnyTextFormat()), inner, AnyTextFormat()]
    )
    structural_tag = StructuralTag(format=TagFormat(begin="", content=content, end="</think>"))
    tag = _bind_marker_tokens(structural_tag, ["</think>"]).format

    first, nested, last = tag.content.elements
    assert first.content == AnyTokensFormat()
    assert nested is inner
    assert last == AnyTokensFormat()


def test_bind_marker_tokens_rejects_string_excludes_under_token_end():
    structural_tag = StructuralTag(
        format=TagFormat(begin="", content=AnyTextFormat(excludes=["<|im_end|>"]), end="</think>")
    )
    with pytest.raises(ValueError, match="must be markers"):
        _bind_marker_tokens(structural_tag, ["</think>"])


@pytest.mark.thread_unsafe
def test_reregistering_without_marker_tokens_disables_token_markers():
    name = "_test_reregistered_model"
    try:
        xgr.register_model_structural_tag(name, marker_tokens=["<tool_call>", "</tool_call>"])(
            get_qwen_3_structural_tag
        )
        get_model_structural_tag(name, tools=_TOKEN_MARKER_TOOLS, token_markers=True)

        xgr.register_model_structural_tag(name)(get_qwen_3_structural_tag)
        with pytest.raises(ValueError, match="token_markers is not supported"):
            get_model_structural_tag(name, tools=_TOKEN_MARKER_TOOLS, token_markers=True)
    finally:
        _structural_tag_registry.pop(name, None)
        _structural_tag_marker_tokens.pop(name, None)


def test_bind_marker_tokens_keeps_only_marker_excludes():
    structural_tag = StructuralTag(
        format=TriggeredTagsFormat(
            triggers=["<tool_call>"],
            tags=[
                TagFormat(
                    begin="<tool_call>", content=ConstStringFormat(value="x"), end="</tool_call>"
                )
            ],
            excludes=["<think>", "</tool_call>"],
        )
    )
    fmt = _bind_marker_tokens(structural_tag, ["<tool_call>", "</tool_call>"]).format

    assert isinstance(fmt, TokenTriggeredTagsFormat)
    assert fmt.exclude_tokens == ["</tool_call>"]


def test_bind_marker_tokens_leaves_repeat_content_as_strings():
    """The token resolver does not recurse through RepeatFormat, so nothing is bound beneath it."""
    structural_tag = StructuralTag(
        format=RepeatFormat(min=1, max=2, content=ConstStringFormat(value="<tool_call>x"))
    )
    assert _bind_marker_tokens(structural_tag, ["<tool_call>"]) is structural_tag


@pytest.mark.parametrize(
    "content",
    [
        RepeatFormat(min=1, max=2, content=AnyTextFormat()),
        DispatchFormat(rules=[("<a>", ConstStringFormat(value="x"))]),
    ],
    ids=["repeat", "dispatch"],
)
def test_bind_marker_tokens_rejects_repeat_and_dispatch_under_token_end(content):
    structural_tag = StructuralTag(format=TagFormat(begin="", content=content, end="</think>"))
    with pytest.raises(ValueError, match="Repeat or Dispatch"):
        _bind_marker_tokens(structural_tag, ["</think>"])


def test_bind_marker_tokens_rejects_marker_in_alternative_ends():
    structural_tag = StructuralTag(
        format=TagFormat(
            begin="<tool_call>",
            content=ConstStringFormat(value="x"),
            end=["</tool_call>", "</tool_call>\n"],
        )
    )
    with pytest.raises(ValueError, match="list of alternatives"):
        _bind_marker_tokens(structural_tag, ["<tool_call>", "</tool_call>"])

    plain = StructuralTag(
        format=TagFormat(begin="<tool_call>", content=ConstStringFormat(value="x"), end=["a", "b"])
    )
    bound = _bind_marker_tokens(plain, ["<tool_call>"]).format
    assert isinstance(bound, TagFormat)
    assert bound.begin == TokenFormat(token="<tool_call>")
    assert bound.end == ["a", "b"]


def _marker_encodings(tokenizer, body: str) -> Tuple[List[int], List[int]]:
    """One tool call with the dedicated marker tokens, and with the markers spelled out."""

    def enc(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    start = tokenizer.convert_tokens_to_ids("<tool_call>")
    end = tokenizer.convert_tokens_to_ids("</tool_call>")
    atomic = [start, *enc(body), end]
    split = [*enc("<"), *enc("tool_call"), *enc(">"), *enc(body)]
    split += [*enc("</"), *enc("tool_call"), *enc(">")]
    assert tokenizer.decode(atomic) == tokenizer.decode(split)
    assert start not in split and end not in split
    return atomic, split


def _accepts_tokens(compiler, structural_tag: StructuralTag, token_ids: List[int]) -> bool:
    matcher = xgr.GrammarMatcher(compiler.compile_structural_tag(structural_tag))
    return all(matcher.accept_token(token_id) for token_id in token_ids)


def _completes(compiler, structural_tag: StructuralTag, token_ids: List[int]) -> bool:
    matcher = xgr.GrammarMatcher(compiler.compile_structural_tag(structural_tag))
    return all(matcher.accept_token(token_id) for token_id in token_ids) and matcher.is_completed()


@pytest.mark.hf_token_required
@pytest.mark.parametrize(
    ("model", "tokenizer_id", "body"),
    [
        (
            "glm_4_7",
            "zai-org/GLM-4.7-Flash",
            "get_weather<arg_key>city</arg_key><arg_value>Leon</arg_value>",
        ),
        ("qwen_3", "Qwen/Qwen3-0.6B", '\n{"name": "get_weather", "arguments": {"city": "Leon"}}\n'),
        (
            "qwen_3_5",
            "Qwen/Qwen3.5-35B-A3B",
            "\n<function=get_weather>\n<parameter=city>\nLeon\n</parameter>\n</function>\n",
        ),
        (
            "qwen_3_coder",
            "Qwen/Qwen3-Coder-30B-A3B-Instruct",
            "\n<function=get_weather>\n<parameter=city>\nLeon\n</parameter>\n</function>\n",
        ),
    ],
)
@pytest.mark.parametrize("tool_choice", ["required", "forced"])
def test_token_markers_required_only_admits_dedicated_marker_tokens(
    model: str, tokenizer_id: str, body: str, tool_choice: str
):
    """Regression for the grammar/parser mismatch behind vllm-project/vllm#58315.

    With string markers the grammar accepts ``<tool_call>`` assembled from
    ordinary sub-tokens; a parser keyed on the dedicated token ID then finds no
    tool call although ``required`` was satisfied. With ``token_markers=True``
    only the dedicated tokens are admitted.
    """
    tokenizer = load_tokenizer(tokenizer_id, use_fast=True, trust_remote_code=True)
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tokenizer))
    atomic, split = _marker_encodings(tokenizer, body)
    if tool_choice == "forced":
        tool_choice = {"type": "function", "function": {"name": "get_weather"}}
    kwargs: Dict[str, Any] = {
        "tools": _TOKEN_MARKER_TOOLS,
        "tool_choice": tool_choice,
        "reasoning": False,
    }

    string_markers = get_model_structural_tag(model, **kwargs)
    assert _accepts_tokens(compiler, string_markers, atomic)
    assert _accepts_tokens(compiler, string_markers, split)

    token_markers = get_model_structural_tag(model, token_markers=True, **kwargs)
    assert _accepts_tokens(compiler, token_markers, atomic)
    assert not _accepts_tokens(compiler, token_markers, split)


@pytest.mark.hf_token_required
def test_token_markers_auto_keeps_free_text_and_parallel_calls():
    tokenizer = load_tokenizer("zai-org/GLM-4.7-Flash", use_fast=True, trust_remote_code=True)
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tokenizer))
    atomic, _ = _marker_encodings(
        tokenizer, "get_weather<arg_key>city</arg_key><arg_value>Leon</arg_value>"
    )
    prose = tokenizer.encode("Let me check.", add_special_tokens=False)
    structural_tag = get_model_structural_tag(
        "glm_4_7",
        tools=_TOKEN_MARKER_TOOLS,
        tool_choice="auto",
        reasoning=False,
        token_markers=True,
    )

    assert _accepts_tokens(compiler, structural_tag, prose)
    assert _accepts_tokens(compiler, structural_tag, [*prose, *atomic, *prose, *atomic])
    # A stray control token in free text is still excluded.
    stray = tokenizer.convert_tokens_to_ids("</tool_call>")
    assert not _accepts_tokens(compiler, structural_tag, [*prose, stray])


@pytest.mark.hf_token_required
def test_token_markers_reasoning_block_closes_on_dedicated_think_token():
    tokenizer = load_tokenizer(
        "Qwen/Qwen3-Coder-30B-A3B-Instruct", use_fast=True, trust_remote_code=True
    )
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tokenizer))
    atomic, split = _marker_encodings(
        tokenizer, "\n<function=get_weather>\n<parameter=city>\nLeon\n</parameter>\n</function>\n"
    )

    def enc(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    think_end = tokenizer.convert_tokens_to_ids("</think>")
    structural_tag = get_model_structural_tag(
        "qwen_3_coder",
        tools=_TOKEN_MARKER_TOOLS,
        tool_choice="required",
        reasoning=True,
        token_markers=True,
    )

    dedicated = [*enc("plan"), think_end, *enc("\n\n"), *atomic]
    spelled = [*enc("plan"), *enc("</"), *enc("think"), *enc(">"), *enc("\n\n"), *split]
    spelled_with_dedicated_call = [
        *enc("plan"),
        *enc("</"),
        *enc("think"),
        *enc(">"),
        *enc("\n\n"),
        *atomic,
    ]
    assert tokenizer.decode(dedicated) == tokenizer.decode(spelled)
    assert _completes(compiler, structural_tag, dedicated)
    # The spelled form is reasoning text: accepted, but the block never closes.
    assert _accepts_tokens(compiler, structural_tag, spelled)
    assert not _completes(compiler, structural_tag, spelled)
    # Dedicated tool-call tokens are excluded inside reasoning.
    assert not _accepts_tokens(compiler, structural_tag, spelled_with_dedicated_call)


@pytest.mark.hf_token_required
@pytest.mark.parametrize("tool_choice", ["required", "auto"])
def test_token_markers_without_special_token_excludes_terminates(tool_choice: str):
    """With exclude_special_tokens=False the reasoning content has no excludes of its own;
    it must still stop at the dedicated </think> token so a valid response can complete."""
    tokenizer = load_tokenizer("zai-org/GLM-4.7-Flash", use_fast=True, trust_remote_code=True)
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tokenizer))
    atomic, _ = _marker_encodings(
        tokenizer, "get_weather<arg_key>city</arg_key><arg_value>Leon</arg_value>"
    )
    think_end = tokenizer.convert_tokens_to_ids("</think>")
    structural_tag = get_model_structural_tag(
        "glm_4_7",
        tools=_TOKEN_MARKER_TOOLS,
        tool_choice=tool_choice,
        reasoning=True,
        exclude_special_tokens=False,
        token_markers=True,
    )

    matcher = xgr.GrammarMatcher(compiler.compile_structural_tag(structural_tag))
    tokens = [*tokenizer.encode("plan", add_special_tokens=False), think_end, *atomic]
    assert all(matcher.accept_token(token_id) for token_id in tokens)
    assert matcher.is_completed()
