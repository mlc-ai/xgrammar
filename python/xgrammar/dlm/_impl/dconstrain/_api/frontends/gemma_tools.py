"""Gemma tool transport with physical quote tokens and schema-local argument rules.

The leaf transducer maps raw native string bytes to canonical JSON encoding;
it does not reinterpret a native backslash escape as a JSON escape.
"""

import json
import re

from xgrammar.dlm._impl.dconstrain._core.grammars.json.rtn_builder import _RTNBuilder

from .call_envelope import branch_names, tool_branches
from .gemma_controls import CHANNEL_MARKERS, MARKERS, SYMBOLS, native_literal


class NativeBuilder(_RTNBuilder):
    def wire_literal(self, kind, text, source, target):
        value = json.loads(text)
        raw, deltas = native_literal(value)
        if kind == "property_name" and re.fullmatch(r"[^\s:,{}\[\]<>]+", value):
            self.literal(source, value.encode("utf-8"), target)
        self.literal(source, raw, target, container_deltas=deltas)


def build_tools_rtn(
    schema, profile, *, semantic_loss=False, native_marker_ids=None, implicit_end=False
):
    """Native Gemma transport; each arguments schema retains its own $ref root."""
    if semantic_loss:
        raise ValueError("Current physical Gemma frontend is MAP-only")
    if not isinstance(native_marker_ids, dict) or set(native_marker_ids) not in (
        set(MARKERS),
        set(MARKERS + CHANNEL_MARKERS),
    ):
        raise ValueError(
            "Gemma native transport requires physical tool controls and optional paired channel controls"
        )
    empty_channel = set(CHANNEL_MARKERS).issubset(native_marker_ids)
    from xgrammar.dlm._schema_program import native_schema_rules

    if schema.get("minItems", 0) not in (0, 1) or "maxItems" in schema:
        raise ValueError(
            "Native tool transport supports only an unbounded call list with minItems 0 or 1"
        )
    builder = NativeBuilder.for_protocol()
    root = builder.rule()
    after_call = builder.state()
    branches = tool_branches(schema)
    names_by_branch = [branch_names(branch) for branch in branches]
    parameters = [branch["properties"]["parameters"] for branch in branches]
    call_start = builder.state() if empty_channel else root.start
    if empty_channel:
        builder.eps(root.start, call_start)
        builder.literal(
            root.start,
            SYMBOLS[CHANNEL_MARKERS[0]] + b"thought\n" + SYMBOLS[CHANNEL_MARKERS[1]],
            call_start,
        )
    builder.eps(after_call, root.accept)
    builder.eps(after_call, call_start)
    if schema.get("minItems", 0) == 0:
        builder.eps(root.start, root.accept)
    for byte in b" \t\r\n":
        builder.byte(call_start, byte, call_start)
        builder.byte(after_call, byte, after_call)
    rules = native_schema_rules(enumerate(parameters), profile, builder=builder, wire="gemma")
    for index, names in enumerate(names_by_branch):
        rule = rules[index]
        for name in names:
            if not isinstance(name, str) or not re.fullmatch(r"[^\s{}<>]+", name):
                raise ValueError("Function name cannot be represented by native tool transport")
            start, args, end = builder.state(), builder.state(), builder.state()
            builder.literal(call_start, SYMBOLS[MARKERS[0]] + b"call:", start)
            for byte in b" \t\r\n":
                builder.byte(start, byte, start)
            builder.literal(start, name.encode(), args)
            for byte in b" \t\r\n":
                builder.byte(args, byte, args)
            builder.call(args, rule, end)
            for byte in b" \t\r\n":
                builder.byte(end, byte, end)
            builder.literal(end, SYMBOLS[MARKERS[1]], after_call)
    if implicit_end:
        # vLLM also ends an open reasoning channel at the first physical tool opener.
        # This entry can neither accept an empty tool list nor consume whitespace.
        builder.thought_tool_entry = builder.state()
        (byte,) = SYMBOLS[MARKERS[0]]
        builder.byte_edges[builder.thought_tool_entry][byte] = builder.byte_edges[call_start][
            byte
        ].copy()
    return builder, root, tuple(n for names in names_by_branch for n in names), []
