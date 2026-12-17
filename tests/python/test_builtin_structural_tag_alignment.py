"""Validate builtin structural tags against official model renderers.

Uses tokenizer.apply_chat_template (or encoding scripts for DeepSeek V3.2/V4/V4.1)
and Cohere Melody for CMD5 to render model outputs, then checks that xgrammar
structural tag grammars accept them. Requires encoding_dsv32.py and
encoding_dsv4.py in the same directory. V4.1 uses a revision-pinned official encoder.
"""

import importlib.util
import json
import os
import sys
from functools import lru_cache

import pytest
from tokenizer_utils import load_tokenizer

sys.path.insert(0, os.path.dirname(__file__))

import xgrammar as xgr
from xgrammar import Grammar
from xgrammar.builtin_structural_tag import get_model_structural_tag
from xgrammar.testing import _is_grammar_accept_string

if sys.version_info < (3, 9):
    # Python 3.8 cannot run most of these tests: it caps transformers at 4.46, which cannot
    # load the separate chat_template.jinja files newer models ship; several chat templates
    # call str.removesuffix (Python >= 3.9); and Kimi-K2's huggingface remote tokenizer code
    # uses PEP 585 builtin generics (list[dict]), which cannot be evaluated on Python 3.8.
    pytest.skip("chat-template alignment tests require Python >= 3.9", allow_module_level=True)

TOOL_A = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a location.",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    },
}
TOOL_B = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current time in a timezone.",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string"}},
            "required": ["timezone"],
        },
    },
}

USER_MSG = {"role": "user", "content": "What is the weather in Beijing?"}
REASONING_CONTENT = "Let me think about this step by step."

TOOL_SCENARIOS = [
    (0, "auto"),
    (1, "auto"),
    (1, "forced"),
    (1, "required"),
    (2, "auto"),
    (2, "required"),
]

# Scenarios where we render multiple parallel tool calls in the assistant
# message. Used in addition to TOOL_SCENARIOS to exercise the join/separator
# between consecutive invoke blocks (regression for the DeepSeek-V3.2
# double-newline grammar mismatch).
PARALLEL_TOOL_SCENARIOS = [(2, "auto", 2), (2, "required", 2)]

# (stag_key, model_id, reasoning, template_kwargs)
# Excluded:
#   - Llama-4: pythonic tool call format, needs separate structural tag
#   - deepseek_r1 thinking=True: template drops <think> in history rendering,
#     prompt diff extraction doesn't work
#   - Kimi-K2-Thinking thinking=False: model always outputs <think></think>,
#     but grammar excludes these tokens in non-reasoning mode
MODEL_CONFIGS = [
    ("llama", "meta-llama/Llama-3.1-8B-Instruct", False, {}),
    ("kimi", "moonshotai/Kimi-K2-Thinking", True, {"thinking": True}),
    ("kimi", "moonshotai/Kimi-K2-Instruct", False, {}),
    ("kimi_k3", "moonshotai/Kimi-K3", True, {"thinking": True}),
    ("kimi_k3", "moonshotai/Kimi-K3", False, {"thinking": False}),
    ("deepseek_r1", "deepseek-ai/DeepSeek-R1", True, {}),
    ("deepseek_v3_1", "deepseek-ai/DeepSeek-V3.1", True, {"thinking": True}),
    ("deepseek_v3_1", "deepseek-ai/DeepSeek-V3.1", False, {"thinking": False}),
    ("qwen_3_coder", "Qwen/Qwen3-Coder-30B-A3B-Instruct", False, {}),
    ("qwen_3_coder", "Qwen/Qwen3-Coder-Next", False, {}),
    ("qwen_3_5", "Qwen/Qwen3.5-35B-A3B", True, {"enable_thinking": True}),
    ("qwen_3_5", "Qwen/Qwen3.5-35B-A3B", False, {"enable_thinking": False}),
    ("qwen_3_5", "Qwen/Qwen3.6-35B-A3B", True, {"enable_thinking": True}),
    ("qwen_3_5", "Qwen/Qwen3.6-35B-A3B", False, {"enable_thinking": False}),
    ("qwen_3", "Qwen/Qwen3-4B-Thinking-2507", True, {}),
    ("qwen_3", "Qwen/Qwen3-4B-Instruct-2507", False, {}),
    ("qwen_3", "Qwen/Qwen3-Next-80B-A3B-Thinking", True, {}),
    ("qwen_3", "Qwen/Qwen3-Next-80B-A3B-Instruct", False, {}),
    ("harmony", "openai/gpt-oss-20b", True, {}),
    ("harmony", "openai/gpt-oss-20b", False, {}),
    ("deepseek_v3_2", "ENCODER:dsv32", True, {"thinking_mode": "thinking"}),
    ("deepseek_v3_2", "ENCODER:dsv32", False, {"thinking_mode": "chat"}),
    ("minimax", "MiniMaxAI/MiniMax-M2.5", True, {}),
    ("minimax_m3", "MiniMaxAI/MiniMax-M3", "enabled", {"thinking_mode": "enabled"}),
    ("minimax_m3", "MiniMaxAI/MiniMax-M3", "disabled", {"thinking_mode": "disabled"}),
    ("minimax_m3", "MiniMaxAI/MiniMax-M3", "auto", {"thinking_mode": "adaptive"}),
    ("glm_4_7", "zai-org/GLM-4.7-Flash", True, {"enable_thinking": True}),
    ("glm_4_7", "zai-org/GLM-4.7-Flash", False, {"enable_thinking": False}),
    ("hydra_1_flash", "perplexity-ai/hydra-1-flash", "enabled", {}),
    ("hydra_1_flash", "perplexity-ai/hydra-1-flash", "disabled", {}),
    ("deepseek_v4", "ENCODER:dsv4", True, {"thinking_mode": "thinking"}),
    ("deepseek_v4", "ENCODER:dsv4", False, {"thinking_mode": "chat"}),
    ("deepseek_v4_1", "ENCODER:dsv41", True, {"thinking_mode": "thinking"}),
    ("deepseek_v4_1", "ENCODER:dsv41", False, {"thinking_mode": "chat"}),
    # Command A+'s Hugging Face template still emits CMD4 JSON action blocks. Use
    # Cohere's official Melody renderer, which is the source of truth for CMD5.
    ("cohere", "MELODY:cmd5", True, {"reasoning": True}),
    ("cohere", "MELODY:cmd5", False, {"reasoning": False}),
    ("exaone", "LGAI-EXAONE/EXAONE-4.0-1.2B", True, {"skip_think": False, "enable_thinking": True}),
    (
        "exaone",
        "LGAI-EXAONE/EXAONE-4.0-1.2B",
        False,
        {"skip_think": True, "enable_thinking": False},
    ),
    ("gemma_4", "google/gemma-4-E2B-it", True, {"enable_thinking": True}),
    ("gemma_4", "google/gemma-4-E2B-it", False, {"enable_thinking": False}),
    ("gemma_4", "google/gemma-4-31B-it", True, {"enable_thinking": True}),
    ("gemma_4", "google/gemma-4-31B-it", False, {"enable_thinking": False}),
    ("muse", "meta-models/Muse-Spark-Open-816B-A42B", True, {}),
    ("muse", "meta-models/Muse-Spark-Open-816B-A42B", False, {}),
    ("muse", "meta-models/Muse-Spark-Open-816B-A42B", "auto", {}),
    ("inkling_2", "thinkingmachines/Inkling-2-Mini", True, {}),
    ("inkling_2", "thinkingmachines/Inkling-2-Mini", False, {"reasoning_effort": "none"}),
    ("inkling_2", "thinkingmachines/Inkling-2-Mini", "auto", {}),
]

# Models whose renderer cannot produce a turn with an empty reasoning block: the DeepSeek
# V3.2 encoder rejects it, the other templates (including Gemma-4's) drop the block entirely.
SKIP_EMPTY_REASONING = {
    "ENCODER:dsv32",
    "MiniMaxAI/MiniMax-M2.5",
    "moonshotai/Kimi-K3",
    "google/gemma-4-E2B-it",
    "google/gemma-4-31B-it",
    # The template renders no to=self message for empty reasoning.
    "meta-models/Muse-Spark-Open-816B-A42B",
    # The template renders no thinking block for empty reasoning.
    "thinkingmachines/Inkling-2-Mini",
}

# Templates that pre-render an empty thought block in the generation prompt when thinking
# is disabled; history rendering omits it, so it is stripped before diffing.
PRERENDERED_EMPTY_THOUGHT_MODELS = {"google/gemma-4-31B-it"}
PRERENDERED_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"

# Models where tool call format in template doesn't match structural tag.
SKIP_TOOLS = set()

# Models whose chat template rejects rendering more than one tool call at once
# (e.g. Llama-3.1 raises "This model only supports single tool-calls at once!").
# Parallel tool-call scenarios are skipped for these.
SKIP_PARALLEL_TOOLS = {"meta-llama/Llama-3.1-8B-Instruct"}

# Models whose template strips or skips <think> for empty reasoning_content,
# requiring "strip base + prepend reasoning_content" to reconstruct model output.
# Includes: R1/V3.1 (content.split('</think>')), GLM/MiniMax/Qwen3.5 (falsy branch).
STRIP_THINK_MODELS = {
    "deepseek-ai/DeepSeek-V3.1",
    "deepseek-ai/DeepSeek-R1",
    "zai-org/GLM-4.7-Flash",
    "MiniMaxAI/MiniMax-M2.5",
    "MiniMaxAI/MiniMax-M3",
    "Qwen/Qwen3.5-35B-A3B",
}

EOS_SUFFIXES = {
    "llama": ["<|eot_id|>"],
    "kimi": ["<|im_end|>"],
    "kimi_k3": ["<|end_of_msg|>"],
    "deepseek_r1": ["<｜end▁of▁sentence｜>"],
    "deepseek_v3_1": ["<｜end▁of▁sentence｜>"],
    "qwen_3": ["<|im_end|>"],
    "qwen_3_5": ["<|im_end|>"],
    "qwen_3_coder": ["<|im_end|>"],
    "harmony": None,
    "minimax": ["[e~["],
    "minimax_m3": ["[e~["],
    "glm_4_7": [],
    "hydra_1_flash": [],
    "deepseek_v3_2": ["<｜end▁of▁sentence｜>"],
    "deepseek_v4": ["<｜end▁of▁sentence｜>"],
    "deepseek_v4_1": ["<｜end▁of▁sentence｜>"],
    "cohere": ["<|END_OF_TURN_TOKEN|>"],
    "exaone": ["[|endofturn|]"],
    # <|tool_response> is the halt signal the template appends after a tool call.
    "gemma_4": ["<turn|>", "<|tool_response>"],
    # <|eot|> is a stop token; the structural tag ends before it.
    "muse": ["<|eot|>"],
    # <|content_model_end_sampling|> is the stop token; the structural tag ends before it.
    "inkling_2": ["<|content_model_end_sampling|>"],
}


def make_tools(num_tools):
    if num_tools == 0:
        return None
    if num_tools == 1:
        return [TOOL_A]
    return [TOOL_A, TOOL_B]


def make_tool_choice(choice_str, tools):
    if choice_str == "forced":
        return {"type": "function", "function": {"name": tools[0]["function"]["name"]}}
    return choice_str


def make_assistant_msg(stag_key, reasoning_content, num_tool_calls):
    msg = {"role": "assistant"}
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    if num_tool_calls == 0:
        msg["content"] = "The answer is 42."
        return msg

    msg["content"] = ""
    tool_specs = [("get_weather", {"location": "Beijing"}), ("get_time", {"timezone": "UTC"})]
    calls = []
    for i in range(num_tool_calls):
        name, args = tool_specs[i]
        tc = {"type": "function", "function": {"name": name}}
        if stag_key in ("deepseek_r1", "deepseek_v3_1"):
            tc["function"]["arguments"] = json.dumps(args)
        else:
            tc["function"]["arguments"] = args
        if stag_key == "kimi":
            tc["id"] = f"functions.{name}:{i}"
        else:
            tc["id"] = f"call_{i}"
        calls.append(tc)
    msg["tool_calls"] = calls
    return msg


def strip_eos(output, stag_key, tokenizer=None):
    eos_list = EOS_SUFFIXES.get(stag_key)
    if eos_list is None:
        return output
    if not eos_list and tokenizer:
        eos_list = [tokenizer.eos_token] if tokenizer.eos_token else []
    for eos in eos_list:
        if output.endswith("\n" + eos + "\n"):
            output = output[: -(len(eos) + 2)]
            break
        if output.endswith(eos + "\n"):
            output = output[: -(len(eos) + 1)]
            break
        if output.endswith("\n" + eos):
            output = output[: -(len(eos) + 1)]
            break
        if output.endswith(eos):
            output = output[: -len(eos)]
            break
    return output


def extract_output_tokenizer(model_id, stag_key, assistant_msg, tools, template_kwargs):
    tokenizer = load_tokenizer(model_id, trust_remote_code=True)
    kwargs = dict(tokenize=False, **template_kwargs)
    if tools:
        kwargs["tools"] = tools
    prompt = tokenizer.apply_chat_template([USER_MSG], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(
        [USER_MSG, assistant_msg], add_generation_prompt=False, **kwargs
    )

    if model_id in PRERENDERED_EMPTY_THOUGHT_MODELS and not full.startswith(prompt):
        prompt = prompt.removesuffix(PRERENDERED_EMPTY_THOUGHT)

    if model_id in STRIP_THINK_MODELS and assistant_msg.get("reasoning_content") is not None:
        if not full.startswith(prompt):
            think_begin, think_end = (
                ("<mm:think>", "</mm:think>")
                if stag_key == "minimax_m3"
                else ("<think>", "</think>")
            )
            base = prompt.removesuffix(think_begin + "\n").removesuffix(think_begin)
            assert full.startswith(base), (
                f"Base mismatch.\nbase[-200:]={repr(base[-200:])}\n"
                f"full[:len(base)+200]={repr(full[: len(base) + 200])}"
            )
            raw = full[len(base) :]
            raw = strip_eos(raw, stag_key, tokenizer)
            reasoning = assistant_msg["reasoning_content"]
            if not raw.startswith(think_end):
                raw = think_end + raw
            return reasoning + raw

    assert full.startswith(prompt), (
        f"Full does not start with prompt.\nprompt[-200:]={repr(prompt[-200:])}\n"
        f"full[:len(prompt)+200]={repr(full[: len(prompt) + 200])}"
    )
    output = full[len(prompt) :]
    return strip_eos(output, stag_key, tokenizer)


@lru_cache(maxsize=1)
def load_deepseek_v41_encoder():
    """Load the official, revision-pinned renderer (the release has no Jinja template)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "encoding/encoding.py",
        revision="dba1be0a40aa45a94ad051997016db3960a90277",
    )
    spec = importlib.util.spec_from_file_location("encoding_dsv41", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_output_encoder(encoder_name, stag_key, assistant_msg, tools, template_kwargs):
    if encoder_name == "dsv32":
        from encoding_dsv32 import encode_messages, eos_token
    elif encoder_name == "dsv41":
        encoder = load_deepseek_v41_encoder()
        encode_messages, eos_token = encoder.encode_messages, encoder.eos_token
    else:
        from encoding_dsv4 import encode_messages, eos_token

    thinking_mode = template_kwargs["thinking_mode"]
    system_msg = {"role": "system", "content": "You are a helpful assistant."}
    if tools:
        system_msg["tools"] = [{"type": "function", "function": t["function"]} for t in tools]

    ds_assistant = dict(assistant_msg)
    if "tool_calls" in ds_assistant:
        ds_calls = []
        for tc in ds_assistant["tool_calls"]:
            ds_tc = dict(tc)
            func = dict(tc["function"])
            if not isinstance(func["arguments"], str):
                func["arguments"] = json.dumps(func["arguments"])
            ds_tc["function"] = func
            ds_calls.append(ds_tc)
        ds_assistant["tool_calls"] = ds_calls

    prompt = encode_messages([system_msg, USER_MSG], thinking_mode=thinking_mode)
    full = encode_messages([system_msg, USER_MSG, ds_assistant], thinking_mode=thinking_mode)
    assert full.startswith(prompt)
    output = full[len(prompt) :]
    if output.endswith(eos_token):
        output = output[: -len(eos_token)]
    return output


def extract_output_melody_cmd5(assistant_msg, tools, template_kwargs):
    from cohere_melody import render_cmd5

    def content_block(content_type, text):
        key = "thinking" if content_type == "thinking" else "text"
        return {"type": content_type, key: text}

    melody_tools = []
    for tool in tools or []:
        function = tool["function"]
        melody_tools.append(
            {
                "name": function["name"],
                "description": function.get("description", ""),
                "parameters": function["parameters"],
            }
        )

    melody_content = []
    if "reasoning_content" in assistant_msg:
        melody_content.append(content_block("thinking", assistant_msg["reasoning_content"]))
    if assistant_msg.get("content"):
        melody_content.append(content_block("text", assistant_msg["content"]))

    melody_tool_calls = []
    for tool_call in assistant_msg.get("tool_calls", []):
        function = tool_call["function"]
        arguments = function["arguments"]
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        melody_tool_calls.append(
            {"id": tool_call["id"], "name": function["name"], "parameters": arguments}
        )

    reasoning = template_kwargs["reasoning"]
    rendered = render_cmd5(
        {
            "messages": [
                {"role": "user", "content": [content_block("text", USER_MSG["content"])]},
                {"role": "chatbot", "content": melody_content, "tool_calls": melody_tool_calls},
            ],
            "available_tools": melody_tools,
            "grounding": "disabled",
            "reasoning_type": "enabled" if reasoning else "disabled",
            # CMD5 consults skip_thinking when rendering historical assistant turns.
            "additional_template_fields": {"skip_thinking": not reasoning},
        }
    )

    # Melody appends a fresh generation prompt after rendering message history. Extract
    # the preceding, completed chatbot turn and remove its end-of-turn marker.
    chatbot_prefix = "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
    parts = rendered.rsplit(chatbot_prefix, 2)
    assert len(parts) == 3, f"Expected one rendered and one pending chatbot turn:\n{rendered}"
    output = parts[-2]
    eos = "<|END_OF_TURN_TOKEN|>"
    assert output.endswith(eos), f"Rendered chatbot turn has no end marker:\n{output}"
    return output[: -len(eos)]


def extract_model_output(stag_key, model_id, assistant_msg, tools, template_kwargs):
    if model_id.startswith("ENCODER:"):
        encoder_name = model_id.split(":")[1]
        return extract_output_encoder(encoder_name, stag_key, assistant_msg, tools, template_kwargs)
    if model_id == "MELODY:cmd5":
        return extract_output_melody_cmd5(assistant_msg, tools, template_kwargs)
    return extract_output_tokenizer(model_id, stag_key, assistant_msg, tools, template_kwargs)


def validate_output(stag_key, tools, tool_choice, reasoning, model_output):
    structural_tag = get_model_structural_tag(
        stag_key, tools=tools or [], tool_choice=tool_choice, reasoning=reasoning
    )
    grammar = Grammar.from_structural_tag(structural_tag)
    accepted = _is_grammar_accept_string(grammar, model_output)
    assert accepted, f"Grammar rejected output:\n{repr(model_output[:500])}"


def generate_test_cases():
    cases = []
    for stag_key, model_id, reasoning, template_kwargs in MODEL_CONFIGS:
        scenarios = [(n, c, 1 if n > 0 else 0) for n, c in TOOL_SCENARIOS]
        scenarios.extend(PARALLEL_TOOL_SCENARIOS)
        for num_tools, tool_choice_str, num_tool_calls in scenarios:
            if num_tools > 0 and model_id in SKIP_TOOLS:
                continue
            if num_tool_calls > 1 and model_id in SKIP_PARALLEL_TOOLS:
                continue
            if reasoning not in (False, "disabled"):
                cases.append(
                    (
                        stag_key,
                        model_id,
                        reasoning,
                        REASONING_CONTENT,
                        num_tools,
                        tool_choice_str,
                        template_kwargs,
                        num_tool_calls,
                    )
                )
                if model_id not in SKIP_EMPTY_REASONING:
                    cases.append(
                        (
                            stag_key,
                            model_id,
                            reasoning,
                            "",
                            num_tools,
                            tool_choice_str,
                            template_kwargs,
                            num_tool_calls,
                        )
                    )
            if reasoning in (False, "disabled", "auto"):
                cases.append(
                    (
                        stag_key,
                        model_id,
                        reasoning,
                        None,
                        num_tools,
                        tool_choice_str,
                        template_kwargs,
                        num_tool_calls,
                    )
                )
    return cases


def case_id(case):
    (
        stag_key,
        model_id,
        reasoning,
        reasoning_content,
        num_tools,
        tool_choice_str,
        _,
        num_tool_calls,
    ) = case
    model_short = model_id.split("/")[-1] if "/" in model_id else model_id.replace("ENCODER:", "")
    if reasoning in (False, "disabled"):
        r_tag = "off"
    elif reasoning_content:
        r_tag = "on"
    else:
        r_tag = "empty"
    if reasoning == "auto":
        r_tag = "auto-" + r_tag if reasoning_content is not None else "auto-off"
    return f"{stag_key}-{model_short}-r{r_tag}-{num_tools}t-{tool_choice_str}-{num_tool_calls}calls"


TEST_CASES = generate_test_cases()


def make_test_param(case):
    model_id = case[1]
    marks = []
    if model_id.startswith("MELODY:"):
        if sys.version_info < (3, 10):
            marks.append(pytest.mark.skip(reason="cohere_melody requires Python >= 3.10"))
    else:
        marks.append(pytest.mark.hf_token_required)
    return pytest.param(case, id=case_id(case), marks=marks)


@pytest.mark.parametrize("case", [make_test_param(case) for case in TEST_CASES])
def test_reasoning_stag(case):
    (
        stag_key,
        model_id,
        reasoning,
        reasoning_content,
        num_tools,
        tool_choice_str,
        template_kwargs,
        num_tool_calls,
    ) = case
    if stag_key == "gemma_4":
        pytest.importorskip("transformers", minversion="5.5")
    tools = make_tools(num_tools)
    tool_choice = make_tool_choice(tool_choice_str, tools or [])
    assistant_msg = make_assistant_msg(stag_key, reasoning_content, num_tool_calls)
    model_output = extract_model_output(stag_key, model_id, assistant_msg, tools, template_kwargs)
    validate_output(stag_key, tools, tool_choice, reasoning, model_output)


@pytest.mark.hf_token_required
@pytest.mark.parametrize(
    "policy,scenario",
    [
        pytest.param("required", "call", id="required-analysis-and-call"),
        pytest.param("required", "analysis_only", id="required-analysis-only"),
        pytest.param("forced", "call", id="forced-selected-tool"),
        pytest.param("forced", "wrong_tool", id="forced-other-tool"),
    ],
)
def test_harmony_tool_choice_tokenizer_roundtrip(policy, scenario):
    """Check tool-choice enforcement on tokens produced by the official template."""
    tokenizer = load_tokenizer("openai/gpt-oss-120b")
    tools = [TOOL_A, TOOL_B]
    choice = (
        {"type": "function", "function": {"name": "get_weather"}}
        if policy == "forced"
        else "required"
    )
    wrong_tool = scenario == "wrong_tool"
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "get_time" if wrong_tool else "get_weather",
                    "arguments": (
                        {"timezone": "Asia/Shanghai"} if wrong_tool else {"location": "Beijing"}
                    ),
                },
            }
        ],
    }
    if policy == "required":
        message["thinking"] = REASONING_CONTENT
    kwargs = {"tools": tools, "tokenize": False}
    prompt = tokenizer.apply_chat_template([USER_MSG], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template([USER_MSG, message], add_generation_prompt=False, **kwargs)
    assert full.startswith(prompt)
    output = full[len(prompt) :]
    if scenario == "analysis_only":
        # The template cannot render a standalone analysis turn: retain its rendered
        # analysis prefix, stopping before the next assistant (tool-call) message.
        output, separator, _ = output.partition("<|start|>assistant")
        assert separator and output.endswith("<|end|>")

    token_ids = tokenizer.encode(output, add_special_tokens=False)
    assert token_ids
    assert (
        tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        == output
    )
    info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    tag = get_model_structural_tag(
        "harmony", tools=tools, tool_choice=choice, reasoning=True, parallel_tool_calls=True
    )
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_structural_tag(tag))
    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)

    def allowed(token_id):
        return bool((int(bitmask[0, token_id // 32]) >> (token_id % 32)) & 1)

    for index, token_id in enumerate(token_ids):
        matcher.fill_next_token_bitmask(bitmask)
        if wrong_tool and not allowed(token_id):
            assert not matcher.accept_token(token_id)
            assert not matcher.is_completed()
            return
        assert allowed(token_id), (index, tokenizer.decode([token_id]))
        assert matcher.accept_token(token_id), (index, token_id)

    assert not wrong_tool, "The forced-tool grammar accepted a different available tool"
    matcher.fill_next_token_bitmask(bitmask)
    assert matcher.stop_token_ids
    if scenario == "analysis_only":
        assert not matcher.is_completed()
        assert not matcher.is_terminated()
        for stop_token in matcher.stop_token_ids:
            assert not allowed(stop_token)
            assert not matcher.accept_token(stop_token)
    else:
        assert matcher.is_completed()
        stop_token = matcher.stop_token_ids[0]
        assert allowed(stop_token)
        assert matcher.accept_token(stop_token)
        assert matcher.is_terminated()


@pytest.mark.hf_token_required
def test_minimax_m3_recursive_tool_arguments_alignment():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "create_order",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "shipping": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "qty": {"type": "integer"},
                                    "gift": {"type": "boolean"},
                                },
                                "required": ["qty", "gift"],
                            },
                        },
                    },
                    "required": ["shipping", "items"],
                },
            },
        }
    ]
    assistant_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "create_order",
                    "arguments": {
                        "shipping": {"city": "北京"},
                        "items": [{"qty": 2, "gift": True}, {"qty": 1, "gift": False}],
                    },
                },
            }
        ],
    }
    model_output = extract_model_output(
        "minimax_m3", "MiniMaxAI/MiniMax-M3", assistant_msg, tools, {"thinking_mode": "disabled"}
    )
    validate_output("minimax_m3", tools, "required", "disabled", model_output)


@pytest.mark.hf_token_required
def test_minimax_m3_null_tool_arguments_alignment():
    # Strict-mode schemas mark optional properties as required and nullable. The template omits
    # a None property, nested ones included, and renders a None array item as an empty element.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "filters": {
                            "type": "object",
                            "properties": {
                                "tag": {"type": "string"},
                                "since": {"type": ["integer", "null"]},
                            },
                            "required": ["tag", "since"],
                        },
                        "ids": {
                            "type": "array",
                            "items": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        },
                    },
                    "required": ["query", "limit", "filters", "ids"],
                },
            },
        }
    ]
    assistant_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "arguments": {
                        "query": "weather",
                        "limit": None,
                        "filters": {"tag": "news", "since": None},
                        "ids": [1, None],
                    },
                },
            }
        ],
    }
    model_output = extract_model_output(
        "minimax_m3", "MiniMaxAI/MiniMax-M3", assistant_msg, tools, {"thinking_mode": "disabled"}
    )
    assert "limit" not in model_output and "since" not in model_output
    validate_output("minimax_m3", tools, "required", "disabled", model_output)


@pytest.mark.parametrize(
    "parameters, arguments, serialized_name",
    (
        pytest.param(
            {"type": "object"}, {"meta": {"my-key": 1}}, 'name="my-key"', id="nested-dynamic"
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"a&b": {"type": "integer"}},
                "required": ["a&b"],
                "additionalProperties": False,
            },
            {"a&b": 1},
            'name="a&amp;b"',
            id="declared-xml-sensitive",
        ),
    ),
)
@pytest.mark.skipif(sys.version_info < (3, 10), reason="cohere_melody requires Python >= 3.10")
def test_cohere_melody_property_name_alignment(parameters, arguments, serialized_name):
    """Cohere property names rendered by Melody align with the generated grammar."""
    tools = [
        {
            "type": "function",
            "function": {"name": "lookup", "description": "", "parameters": parameters},
        }
    ]
    assistant_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "lookup", "arguments": arguments},
            }
        ],
    }

    model_output = extract_output_melody_cmd5(
        assistant_msg, tools, template_kwargs={"reasoning": False}
    )
    assert serialized_name in model_output
    validate_output(
        "cohere", tools, tool_choice="required", reasoning=False, model_output=model_output
    )


@pytest.mark.hf_token_required
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("policy", ["auto", "required", "forced"])
@pytest.mark.parametrize("schema_kind", ["typed", "union", "unconstrained"])
def test_deepseek_v4_1_official_tokenizer_masks(reasoning, policy, schema_kind):
    tokenizer = load_tokenizer(
        "deepseek-ai/DeepSeek-V4.1-Flash", revision="dba1be0a40aa45a94ad051997016db3960a90277"
    )
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=129280)
    assert info.vocab_type == xgr.VocabType.BYTE_LEVEL
    assert info.stop_token_ids == [1]
    assert tokenizer.encode("｜DSML｜", add_special_tokens=False) == [128825]
    tool_choice = (
        {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    )
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
        "required": ["query", "limit"],
        "additionalProperties": False,
    }
    tools = [
        {"type": "function", "function": {"name": name, "parameters": schema}}
        for name in ("search", "other")
    ]
    for tool in tools:
        if schema_kind == "union":
            tool["function"]["parameters"]["properties"] = {
                "query": {"type": ["string", "null"]},
                "limit": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
            }
        elif schema_kind == "unconstrained":
            tool["function"]["parameters"] = {}
    stag = get_model_structural_tag(
        "deepseek_v4_1", tools=tools, reasoning=reasoning, tool_choice=tool_choice
    )
    compiled = xgr.GrammarCompiler(info).compile_structural_tag(stag)
    matcher = xgr.GrammarMatcher(compiled)
    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
    message = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Plan." if reasoning else "",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": (
                        {"query": None, "limit": "two"}
                        if schema_kind == "union" and name == "other"
                        else {"query": "北京\n<code>", "limit": 2}
                    ),
                },
            }
            for name in (["search"] if policy == "forced" else ["search", "other"])
        ],
    }
    output = extract_output_encoder(
        "dsv41",
        "deepseek_v4_1",
        message,
        tools,
        {"thinking_mode": "thinking" if reasoning else "chat"},
    )
    token_ids = tokenizer.encode(output, add_special_tokens=False)
    assert tokenizer.decode(token_ids) == output
    for index, token_id in enumerate(token_ids + [tokenizer.eos_token_id]):
        matcher.fill_next_token_bitmask(bitmask)
        if policy != "auto" and index < len(token_ids):
            assert not (int(bitmask[0, 0]) >> tokenizer.eos_token_id) & 1
        assert (int(bitmask[0, token_id // 32]) >> (token_id % 32)) & 1, token_id
        assert matcher.accept_token(token_id), token_id
    assert matcher.is_terminated()


_MIMO_CHECKPOINTS = [
    ("XiaomiMiMo/MiMo-V2.6-Pro-RL", "54b10491b1811c76aa9681a9d0ff872396a4064c"),
    ("XiaomiMiMo/MiMo-V2.6-Flash-RL", "3b38d063180c3e4aed9691fdc735f3d10b266ee4"),
]


@pytest.mark.hf_token_required
@pytest.mark.parametrize("model_id,revision", _MIMO_CHECKPOINTS)
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("policy", ["auto", "required", "forced"])
@pytest.mark.parametrize("schema_kind", ["typed", "union", "ref", "unconstrained"])
def test_mimo_official_tokenizer_masks(model_id, revision, reasoning, policy, schema_kind):
    """Replay actual template completions, including tokens crossing XML boundaries."""
    tokenizer = load_tokenizer(model_id, revision=revision)
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=152576)
    assert info.vocab_type == xgr.VocabType.BYTE_LEVEL
    assert info.stop_token_ids == [151645]
    assert len(tokenizer) == 151675
    for text, token_id in [
        ("<tool_call>", 151657),
        ("</tool_call>", 151658),
        ("<think>", 151667),
        ("</think>", 151668),
    ]:
        assert tokenizer.encode(text, add_special_tokens=False) == [token_id]

    arguments = {
        "query": '\n北京 &amp; "quoted"\n',
        "limit": 2,
        "data": {"items": [True, None, "é"]},
    }
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1},
            "data": {
                "type": "object",
                "properties": {"items": {"type": "array"}},
                "required": ["items"],
                "additionalProperties": False,
            },
        },
        "required": ["query", "limit", "data"],
        "additionalProperties": False,
    }
    if schema_kind == "union":
        schema["properties"]["limit"] = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        arguments["limit"] = None
    elif schema_kind == "ref":
        schema["$defs"] = {"Limit": schema["properties"]["limit"]}
        schema["properties"]["limit"] = {"$ref": "#/$defs/Limit"}
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "parameters": schema,
                "strict": schema_kind != "unconstrained",
            },
        }
        for name in ("search", "other")
    ]
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    tag = get_model_structural_tag("mimo", tools=tools, reasoning=reasoning, tool_choice=choice)
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_structural_tag(tag))
    message = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Plan." if reasoning else "",
        "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": arguments}}
            for name in (["search"] if policy == "forced" else ["search", "other"])
        ],
    }
    kwargs = {"tools": tools, "tokenize": False, "enable_thinking": reasoning}
    prompt = tokenizer.apply_chat_template([USER_MSG], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template([USER_MSG, message], **kwargs)
    assert prompt.endswith("assistant\n" if reasoning else "assistant\n<think></think>")
    assert full.startswith(prompt)
    output = full[len(prompt) :]
    token_ids = tokenizer.encode(output, add_special_tokens=False)
    assert tokenizer.decode(token_ids) == output
    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
    for index, token_id in enumerate(token_ids):
        matcher.fill_next_token_bitmask(bitmask)
        if policy != "auto" and (index == 0 or token_ids[index - 1] != 151658):
            assert not (int(bitmask[0, 151645 // 32]) >> (151645 % 32)) & 1
        assert (int(bitmask[0, token_id // 32]) >> (token_id % 32)) & 1, (index, token_id)
        assert matcher.accept_token(token_id), (index, token_id)
    assert matcher.is_terminated()


@pytest.fixture(scope="module")
def hydra_tokenizer_and_compiler():
    tokenizer = load_tokenizer("perplexity-ai/hydra-1-flash")
    info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    return tokenizer, xgr.GrammarCompiler(info), info.vocab_size


@pytest.mark.hf_token_required
@pytest.mark.parametrize("token_markers", [False, True])
@pytest.mark.parametrize("case", [c for c in TEST_CASES if c[0] == "hydra_1_flash"], ids=case_id)
def test_hydra_official_tokenizer_masks(hydra_tokenizer_and_compiler, case, token_markers):
    """Round-trip the official template's completion and replay it through the token masks."""
    tokenizer, compiler, vocab_size = hydra_tokenizer_and_compiler
    model, _, reasoning, content, num_tools, policy, template_kwargs, num_calls = case
    tools = make_tools(num_tools)
    message = make_assistant_msg(model, content, num_calls)
    kwargs = dict(tools=tools, tokenize=False, **template_kwargs)
    prompt = tokenizer.apply_chat_template([USER_MSG], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template([USER_MSG, message], add_generation_prompt=False, **kwargs)
    assert prompt.endswith("<think>")
    assert full.startswith(prompt)
    output = full[len(prompt) :]
    token_ids = tokenizer.encode(output, add_special_tokens=False)
    assert tokenizer.decode(token_ids, skip_special_tokens=False) == output
    assert tokenizer.encode(full, add_special_tokens=False) == (
        tokenizer.encode(prompt, add_special_tokens=False) + token_ids
    )

    tag = get_model_structural_tag(
        model,
        tools=tools or [],
        tool_choice=make_tool_choice(policy, tools or []),
        reasoning=reasoning,
        token_markers=token_markers,
    )
    matcher = xgr.GrammarMatcher(compiler.compile_structural_tag(tag))
    bitmask = xgr.allocate_token_bitmask(1, vocab_size)
    # Hydra leaves the stop token out of the rendered assistant turn.
    eos = tokenizer.eos_token_id
    required_end = "</think>" if policy == "auto" else "</tool_call>"
    first_end = token_ids.index(tokenizer.convert_tokens_to_ids(required_end))
    for index, token_id in enumerate(token_ids + [eos]):
        matcher.fill_next_token_bitmask(bitmask)
        if index <= first_end:
            assert not (int(bitmask[0, eos // 32]) >> (eos % 32)) & 1
        assert (int(bitmask[0, token_id // 32]) >> (token_id % 32)) & 1, (index, token_id)
        assert matcher.accept_token(token_id), (index, token_id)
    assert matcher.is_terminated()


if __name__ == "__main__":
    pytest.main(["-v", __file__])


_MUSE_SPARK = ("meta-models/Muse-Spark-Open-816B-A42B", "4c0e167c8b7a18e1dd5ca76763ecb5d53c6a9601")
_MUSE_EOM, _MUSE_EOT, _MUSE_START, _MUSE_MESSAGE = 200007, 200008, 200022, 200023


@pytest.mark.hf_token_required
@pytest.mark.parametrize("token_markers", [False, True])
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("policy", ["auto", "required", "forced"])
@pytest.mark.parametrize("schema_kind", ["typed", "union", "ref", "unconstrained"])
def test_muse_official_tokenizer_masks(token_markers, reasoning, policy, schema_kind):
    """Replay actual template completions, including tokens crossing ATEM tag boundaries."""
    model_id, revision = _MUSE_SPARK
    tokenizer = load_tokenizer(model_id, revision=revision)
    # <|eot|> ends the turn; the tokenizer's own EOS is <|end_of_text|>.
    info = xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=len(tokenizer), stop_token_ids=[_MUSE_EOT]
    )
    assert info.vocab_type == xgr.VocabType.BYTE_LEVEL
    assert len(tokenizer) == 201818
    for text, token_id in [
        ("<|eom|>", _MUSE_EOM),
        ("<|eot|>", _MUSE_EOT),
        ("<|start|>", _MUSE_START),
        ("<|message|>", _MUSE_MESSAGE),
    ]:
        assert tokenizer.encode(text, add_special_tokens=False) == [token_id]

    arguments = {
        "query": '\n北京 &amp; "quoted"\n',
        "limit": 2,
        "data": {"items": [True, None, "é"]},
    }
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1},
            "data": {
                "type": "object",
                "properties": {"items": {"type": "array"}},
                "required": ["items"],
                "additionalProperties": False,
            },
        },
        "required": ["query", "limit", "data"],
        "additionalProperties": False,
    }
    if schema_kind == "union":
        schema["properties"]["limit"] = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        arguments["limit"] = None
    elif schema_kind == "ref":
        schema["$defs"] = {"Limit": schema["properties"]["limit"]}
        schema["properties"]["limit"] = {"$ref": "#/$defs/Limit"}
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "",
                "parameters": schema,
                "strict": schema_kind != "unconstrained",
            },
        }
        for name in ("search", "web.find")
    ]
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    tag = get_model_structural_tag(
        "muse", tools=tools, reasoning=reasoning, tool_choice=choice, token_markers=token_markers
    )
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_structural_tag(tag))
    # The template renders content next to tool calls as a to=commentary message.
    message = {
        "role": "assistant",
        "content": "Searching.",
        "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": arguments}}
            for name in (["search"] if policy == "forced" else ["search", "web.find"])
        ],
    }
    if reasoning:
        message["reasoning_content"] = "Plan."
    kwargs = {"tools": tools, "tokenize": False}
    prompt = tokenizer.apply_chat_template([USER_MSG], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template([USER_MSG, message], **kwargs)
    assert prompt.endswith("<|start|>assistant")
    assert full.startswith(prompt)
    output = full[len(prompt) :]
    assert " to=commentary<|message|>Searching.<|eom|>" in output
    token_ids = tokenizer.encode(output, add_special_tokens=False)
    assert tokenizer.decode(token_ids) == output
    assert token_ids[-1] == _MUSE_EOT

    def allowed(bitmask, token_id):
        return bool((int(bitmask[0, token_id // 32]) >> (token_id % 32)) & 1)

    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
    calls_done = 0
    for index, token_id in enumerate(token_ids):
        matcher.fill_next_token_bitmask(bitmask)
        # The turn may stop only right after a complete tool call.
        call_complete = tokenizer.decode(token_ids[:index]).endswith("</atem:function_calls>")
        assert allowed(bitmask, _MUSE_EOT) == call_complete, (index, token_id)
        if call_complete:
            calls_done += 1
            # Another call may follow unless the tool choice forces exactly one.
            assert allowed(bitmask, _MUSE_EOM) == (policy != "forced")
        assert allowed(bitmask, token_id), (index, token_id, tokenizer.decode([token_id]))
        assert matcher.accept_token(token_id), (index, token_id)
    assert calls_done == len(message["tool_calls"])
    assert matcher.is_terminated()


_INKLING_2_MINI = ("thinkingmachines/Inkling-2-Mini", "c9d028302cd0f035fdf8e7e91f089a4ce94d2195")
_INKLING_2_MESSAGE, _INKLING_2_END_SAMPLING = 200001, 200006


@pytest.mark.hf_token_required
@pytest.mark.parametrize("token_markers", [False, True])
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("policy", ["auto", "required", "forced"])
@pytest.mark.parametrize("schema_kind", ["typed", "union", "unconstrained"])
def test_inkling_2_official_tokenizer_masks(token_markers, reasoning, policy, schema_kind):
    """Replay actual template completions, which the model opens without a generation prompt."""
    model_id, revision = _INKLING_2_MINI
    tokenizer = load_tokenizer(model_id, revision=revision)
    # The model's padded vocabulary is larger than the tokenizer's.
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=201024)
    assert info.vocab_type == xgr.VocabType.BYTE_LEVEL
    assert info.stop_token_ids == [_INKLING_2_END_SAMPLING]
    for text, token_id in [
        ("<|message_model|>", _INKLING_2_MESSAGE),
        ("<|content_text|>", 200004),
        ("<|content_model_end_sampling|>", _INKLING_2_END_SAMPLING),
        ("<|content_thinking|>", 200008),
        ("<|end_message|>", 200010),
        ("<|content_invoke_tool_json|>", 200049),
    ]:
        assert tokenizer.encode(text, add_special_tokens=False) == [token_id]

    arguments = {"query": '北京 "quoted"\n<b>', "limit": 2}
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
        "required": ["query", "limit"],
        "additionalProperties": False,
    }
    if schema_kind == "union":
        schema["properties"]["limit"] = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        arguments["limit"] = None
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "",
                "parameters": schema,
                "strict": schema_kind != "unconstrained",
            },
        }
        for name in ("search", "web.find")
    ]
    choice = {"type": "function", "function": {"name": "search"}} if policy == "forced" else policy
    tag = get_model_structural_tag(
        "inkling_2",
        tools=tools,
        reasoning=reasoning,
        tool_choice=choice,
        token_markers=token_markers,
    )
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_structural_tag(tag))
    message = {
        "role": "assistant",
        "content": "Searching.",
        "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": arguments}}
            for name in (["search"] if policy == "forced" else ["search", "web.find"])
        ],
    }
    if reasoning:
        message["reasoning_content"] = "Plan."
    kwargs = {"tools": tools, "tokenize": False}
    prompt = tokenizer.apply_chat_template([USER_MSG], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template([USER_MSG, message], **kwargs)
    assert prompt.endswith("<|end_message|>")
    assert full.startswith(prompt)
    output = full[len(prompt) :]
    # The template sorts the top-level argument keys, unlike the schema's declared order.
    assert '"args":{"limit":' in output
    token_ids = tokenizer.encode(output, add_special_tokens=False)
    assert tokenizer.decode(token_ids) == output
    assert token_ids[-1] == _INKLING_2_END_SAMPLING

    def allowed(bitmask, token_id):
        return bool((int(bitmask[0, token_id // 32]) >> (token_id % 32)) & 1)

    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
    calls_done = 0
    for index, token_id in enumerate(token_ids):
        matcher.fill_next_token_bitmask(bitmask)
        text = tokenizer.decode(token_ids[:index])
        answer_complete = text.endswith("Searching.<|end_message|>")
        call_complete = text.endswith("}<|end_message|>")
        # The turn may stop after a complete tool call, or after the answer when calls are optional.
        thinking_complete = text.endswith("Plan.<|end_message|>")
        can_stop = call_complete or ((answer_complete or thinking_complete) and policy == "auto")
        assert allowed(bitmask, _INKLING_2_END_SAMPLING) == can_stop, (index, token_id)
        if call_complete:
            calls_done += 1
            # Another call may follow unless the tool choice forces exactly one.
            assert allowed(bitmask, _INKLING_2_MESSAGE) == (policy != "forced")
        assert allowed(bitmask, token_id), (index, token_id, tokenizer.decode([token_id]))
        assert matcher.accept_token(token_id), (index, token_id)
    assert calls_done == len(message["tool_calls"])
    assert matcher.is_terminated()


@pytest.mark.hf_token_required
@pytest.mark.parametrize("token_markers", [False, True])
@pytest.mark.parametrize("reasoning", ["enabled", "auto"])
@pytest.mark.parametrize("multipart", [False, True])
def test_inkling_2_thinking_only_and_multipart_template(token_markers, reasoning, multipart):
    model_id, revision = _INKLING_2_MINI
    tokenizer = load_tokenizer(model_id, revision=revision)
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=201024)
    tag = get_model_structural_tag("inkling_2", reasoning=reasoning, token_markers=token_markers)
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_structural_tag(tag))
    message = {
        "role": "assistant",
        "reasoning_content": "Plan.",
        "content": (
            [{"type": "text", "text": "First."}, {"type": "text", "text": "Second."}]
            if multipart
            else ""
        ),
    }
    prompt = tokenizer.apply_chat_template([USER_MSG], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template([USER_MSG, message], tokenize=False)
    assert full.startswith(prompt)
    ids = tokenizer.encode(full[len(prompt) :], add_special_tokens=False)
    assert ids[-1] == _INKLING_2_END_SAMPLING
    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
    for index, token_id in enumerate(ids):
        matcher.fill_next_token_bitmask(bitmask)
        text = tokenizer.decode(ids[:index])
        can_stop = text.endswith("<|end_message|>")
        allowed_stop = bool(
            (int(bitmask[0, _INKLING_2_END_SAMPLING // 32]) >> (_INKLING_2_END_SAMPLING % 32)) & 1
        )
        assert allowed_stop == can_stop
        assert (int(bitmask[0, token_id // 32]) >> (token_id % 32)) & 1
        assert matcher.accept_token(token_id)
    assert matcher.is_terminated()


@pytest.mark.hf_token_required
def test_inkling_2_recursive_arguments_match_template():
    model_id, revision = _INKLING_2_MINI
    tokenizer = load_tokenizer(model_id, revision=revision)
    schema = {
        "type": "object",
        "properties": {"z": {"anyOf": [{"type": "null"}, {"$ref": "#"}]}, "a": {"type": "integer"}},
        "required": ["z", "a"],
        "additionalProperties": False,
    }
    tools = [{"type": "function", "function": {"name": "run", "parameters": schema}}]
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "run", "arguments": {"z": {"z": None, "a": 2}, "a": 1}},
            }
        ],
    }
    prompt = tokenizer.apply_chat_template([USER_MSG], tools=tools, tokenize=False)
    full = tokenizer.apply_chat_template([USER_MSG, message], tools=tools, tokenize=False)
    assert full.startswith(prompt)
    output = full[len(prompt) :].removesuffix("<|content_model_end_sampling|>")
    assert '"args":{"a":1,"z":{"z":null,"a":2}}' in output
    tag = get_model_structural_tag(
        "inkling_2", tools=tools, reasoning="disabled", tool_choice="required"
    )
    assert _is_grammar_accept_string(xgr.Grammar.from_structural_tag(tag), output)
