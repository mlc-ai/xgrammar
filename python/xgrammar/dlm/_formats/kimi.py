"""Kimi encodes a global decimal call index across tools and windows."""

import re

from .._impl.rtn import ChoiceOp, ChoiceSpec, _RTNBuilder, _Rule, encode_ordinary
from .schema import branch_names, native_schema_rules, tool_branches

ROLE_END = "<|role_end|>"
SECTION_BEGIN = "<|tool_calls_section_begin|>"
SECTION_END = "<|tool_calls_section_end|>"
CALL_BEGIN = "<|tool_call_begin|>"
ARGUMENT_BEGIN = "<|tool_call_argument_begin|>"
CALL_END = "<|tool_call_end|>"

KIMI_MARKERS = (SECTION_BEGIN, SECTION_END, CALL_BEGIN, ARGUMENT_BEGIN, CALL_END)
CONTROL_BYTES = {
    marker: bytes((1, code)) for code, marker in enumerate((*KIMI_MARKERS, ROLE_END), 1)
}


def encode(pieces, markers, stops):
    encoded = {t: encode_ordinary(p) for t, p in pieces.items() if b"\0" not in p}
    encoded.update((t, CONTROL_BYTES[name]) for name, t in markers.items())
    encoded[stops[0]] = None
    return encoded


def _counter_rule(graph, start_index, capacity):
    # A zero-field env frame identifies the current global call index. All
    # function names use this same decimal trie and guarded transition.
    rule = graph.rule()
    prefixes = {b"": rule.start}
    payloads = {}
    for offset in range(capacity):
        digits = str(start_index + offset).encode("ascii")
        for length in range(1, len(digits) + 1):
            prefix = digits[:length]
            if prefix in prefixes:
                continue
            parent = prefixes[prefix[:-1]]
            if parent not in payloads:
                payloads[parent] = graph.state()
                graph.byte(parent, 0, payloads[parent])
            target = prefixes[prefix] = graph.state()
            graph.byte(payloads[parent], prefix[-1], target)
        checked = graph.state()
        graph.choice(prefixes[digits], checked, ChoiceOp("close", offset))
        graph.choice(checked, rule.accept, ChoiceOp("push", offset + 1))
    return rule


def build(schema, profile, markers, start, budget, thinking):
    if type(start) is not int or start < 0:
        raise ValueError("start_index must be nonnegative")
    if type(budget) is not int or not 7 <= budget <= 16384:
        raise ValueError("counter output budget must be in [7,16384]")
    tools = [
        (name, branch["properties"]["parameters"])
        for branch in tool_branches(schema)
        for name in branch_names(branch)
    ]
    if not tools or len({name for name, _ in tools}) != len(tools):
        raise ValueError("tools must be nonempty and unique")
    if any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name, _ in tools
    ):
        raise ValueError("invalid function name")
    maximum_calls = (budget - 2) // 5
    graph = _RTNBuilder.for_protocol()
    graph.choice_specs.extend(ChoiceSpec(0, 0) for _ in range(maximum_calls + 1))
    root, pushed, call_start, function, after_call, section_end, done = [
        graph.state() for _ in range(7)
    ]
    graph.rule_accepts.add(done)
    graph.literal(root, CONTROL_BYTES[SECTION_BEGIN], pushed)
    graph.choice(pushed, call_start, ChoiceOp("push", 0))
    graph.literal(call_start, CONTROL_BYTES[CALL_BEGIN], function)
    graph.eps(after_call, call_start)
    for spec in range(1, maximum_calls + 1):
        graph.choice(after_call, section_end, ChoiceOp("close", spec))
    graph.literal(section_end, CONTROL_BYTES[SECTION_END], done)
    if ROLE_END in markers:
        role_done = graph.state()
        graph.rule_accepts.add(role_done)
        graph.literal(done, CONTROL_BYTES[ROLE_END], role_done)

    number = _counter_rule(graph, start, maximum_calls)
    parameters = _RTNBuilder.for_parameters()
    rules = native_schema_rules(tools, profile, builder=parameters)
    offset = graph.append_prefixed(parameters, 0)
    for name in rules:
        index, index_done, args, after_args = (graph.state() for _ in range(4))
        graph.literal(function, encode_ordinary(("functions." + name + ":").encode()), index)
        graph.call(index, number, index_done)
        graph.literal(index_done, CONTROL_BYTES[ARGUMENT_BEGIN], args)
        for pc in (args, after_args):
            payload = graph.state()
            graph.byte(pc, 0, payload)
            for byte in b" \t\r\n":
                graph.byte(payload, byte, pc)
        graph.call_edges[args].append((offset + rules[name].start, after_args))
        graph.literal(after_args, CONTROL_BYTES[CALL_END], after_call)
    return graph, _Rule(root, done)
