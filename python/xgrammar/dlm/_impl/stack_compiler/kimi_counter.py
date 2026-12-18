"""Atomic LLaDA/Kimi counter RTN using the existing zero-field env-tag program.

Matches the 11/02 counter contract: global decimal indices, no reset on tool
change or canvas boundaries, max calls bounded by 5*calls+2 <= output budget.
Ordinary bytes use (0,byte), physical controls (1,code), so ordinary token text
cannot impersonate a control. This is separate from the legacy marker guard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from ..dconstrain._core.grammars.json.actions import ChoiceOp, ChoiceSpec
from ..dconstrain._core.grammars.json.rtn_builder import _RTNBuilder, _Rule
from ..dconstrain._core.protocols.kimi.descriptor import (
    ADAPTIVE_KIMI_SCHEMA_PROFILE,
    ARGUMENT_BEGIN,
    CALL_BEGIN,
    CALL_END,
    CONTROL_BYTES,
    KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
    KIMI_MARKERS,
    ROLE_END,
    SECTION_BEGIN,
    SECTION_END,
)
from .assets import TokenMapping
from .kimi import KimiStackSchema, encode_ordinary
from .native_v3.native_api import Program, Vocabulary, marshal_rtn


@dataclass(frozen=True)
class PreparedCounterVocabulary:
    vocabulary: object
    token_ids: tuple
    pad_token_id: int
    control_token_ids: tuple
    role_end_token_id: int | None = None


def prepare_counter_vocabulary(
    pieces, *, pad_token_id, control_token_ids=None, role_end_token_id=None, thinking=None
):
    mapping = (
        {name: KIMI_CONTROL_TOKEN_ID_BY_LITERAL[name] for name in KIMI_MARKERS}
        if control_token_ids is None
        else dict(control_token_ids)
    )
    if set(mapping) != set(KIMI_MARKERS):
        raise ValueError("counter protocol needs exactly five physical controls")
    if role_end_token_id is not None:
        mapping[ROLE_END] = role_end_token_id
    controls = tuple(mapping[name] for name in (*KIMI_MARKERS, ROLE_END) if name in mapping)
    extra = thinking.controls if thinking else {}
    reserved = (*controls, *extra, pad_token_id)
    if any(type(t) is not int or t < 0 for t in reserved) or len(set(reserved)) != len(reserved):
        raise ValueError("counter controls and padding must be distinct nonnegative IDs")
    if any(
        type(t) is not int or t < 0 or not isinstance(p, bytes) or not p for t, p in pieces.items()
    ):
        raise ValueError("ordinary tokens require nonempty byte pieces")
    if pieces.keys() & set(reserved):
        raise ValueError("ordinary, control and padding vocabularies must be disjoint")
    encoded = {t: encode_ordinary(p) for t, p in pieces.items() if b"\0" not in p}
    encoded.update((t, CONTROL_BYTES[name]) for name, t in mapping.items())
    encoded.update(extra)
    encoded[pad_token_id] = None
    ids = tuple(sorted(encoded))
    vocabulary = Vocabulary([encoded[t] for t in ids])
    vocabulary.model_mapping = TokenMapping(ids)
    return PreparedCounterVocabulary(vocabulary, ids, pad_token_id, controls, role_end_token_id)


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


def _counter_raw(tools, profile, start_index, maximum_calls, *, role_end=False, thinking=None):
    from ..._schema_program import native_schema_rules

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
    if role_end:
        role_done = graph.state()
        graph.rule_accepts.add(role_done)
        graph.literal(done, CONTROL_BYTES[ROLE_END], role_done)

    number = _counter_rule(graph, start_index, maximum_calls)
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
    return marshal_rtn(graph, _Rule(root, done), thinking=thinking)


def compile_kimi_counter(
    tools,
    pieces=None,
    *,
    pad_token_id=None,
    control_token_ids=None,
    profile=None,
    prepared_vocabulary=None,
    start_index=0,
    max_new_tokens=2048,
    lazy_windows=True,
    template_graph=True,
    cache_first_canvas=True,
    first_canvas_horizon=32,
    first_canvas_final=False,
    first_canvas_limits=None,
    thinking=None,
):
    if type(start_index) is not int or start_index < 0:
        raise ValueError("start_index must be nonnegative")
    if type(max_new_tokens) is not int or not 7 <= max_new_tokens <= 16384:
        raise ValueError("counter output budget must be in [7,16384]")
    if any(type(x) is not bool for x in (lazy_windows, template_graph, cache_first_canvas)):
        raise TypeError("counter compile switches must be bool")
    if cache_first_canvas and not lazy_windows:
        raise ValueError("cached counter head requires lazy_windows")
    tools = tuple(tools)
    if not tools or len({name for name, _ in tools}) != len(tools):
        raise ValueError("tools must be nonempty and unique")
    if any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name, _ in tools
    ):
        raise ValueError("invalid function name")
    if prepared_vocabulary is None:
        if pieces is None or pad_token_id is None:
            raise ValueError("counter vocabulary/padding required")
        prepared_vocabulary = prepare_counter_vocabulary(
            pieces, pad_token_id=pad_token_id, control_token_ids=control_token_ids
        )
    elif (
        not isinstance(prepared_vocabulary, PreparedCounterVocabulary)
        or pieces is not None
        or control_token_ids is not None
        or pad_token_id not in (None, prepared_vocabulary.pad_token_id)
    ):
        raise ValueError("prepared counter vocabulary must not be mixed with another mapping")
    profile = profile or replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order="schema")
    profile.validate()
    maximum = (max_new_tokens - 2) // 5
    raw = _counter_raw(
        tools,
        profile,
        start_index,
        maximum,
        role_end=prepared_vocabulary.role_end_token_id is not None,
        thinking=thinking,
    )
    program = Program(raw, raw=True)
    vocabulary = prepared_vocabulary.vocabulary
    tokens = program.prepare_tokens(vocabulary)
    metrics = {}
    shared = KimiStackSchema(
        program,
        vocabulary,
        tokens,
        prepared_vocabulary.token_ids,
        profile,
        metrics,
        control_token_ids=prepared_vocabulary.control_token_ids,
    )
    shared.prepare_windows(
        first_canvas_horizon,
        final=first_canvas_final,
        lazy=lazy_windows,
        template=template_graph,
        cached=cache_first_canvas,
        limits=first_canvas_limits,
    )
    return shared
