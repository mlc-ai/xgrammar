"""Gemma tool transport with physical quote tokens and schema-local argument rules.

The leaf transducer maps raw native string bytes to canonical JSON encoding;
it does not reinterpret a native backslash escape as a JSON escape.
"""

import json
import re

from .._impl.rtn import _RTNBuilder, encode_ordinary
from ..thinking import GEMMA
from .schema import branch_names, native_schema_rules, tool_branches

MARKERS = ("<|tool_call>", "<tool_call|>", '<|"|>')
CHANNEL_MARKERS = ("<|channel>", "<channel|>")
SYMBOLS = {text: bytes([0xF5 + i]) for i, text in enumerate(MARKERS + CHANNEL_MARKERS)}


def native_literal(value):
    quote = SYMBOLS[MARKERS[2]]
    if isinstance(value, str):
        data = quote + value.encode("utf8") + quote
        return data, (0,) * len(data)
    if isinstance(value, (list, dict)):
        opening, closing = (b"[", b"]") if isinstance(value, list) else (b"{", b"}")
        parts = [(opening, (1,))]
        for index, item in enumerate(value.items() if isinstance(value, dict) else value):
            if index:
                parts.append((b",", (0,)))
            if isinstance(value, dict):
                key, item = item
                parts.extend((native_literal(key), (b":", (0,))))
            parts.append(native_literal(item))
        parts.append((closing, (-1,)))
        return b"".join(data for data, _ in parts), tuple(d for _, deltas in parts for d in deltas)
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return data, (0,) * len(data)


def encode(pieces, markers, stops):
    # Only physical tokens may produce the reserved byte symbols.
    encoded = {t: encode_ordinary(p) for t, p in pieces.items() if max(p) < 0xF5}
    encoded.update({t: encode_ordinary(SYMBOLS[s]) for s, t in markers.items()})
    return encoded


class NativeBuilder(_RTNBuilder):
    def wire_literal(self, kind, text, source, target):
        value = json.loads(text)
        raw, deltas = native_literal(value)
        if kind == "property_name" and re.fullmatch(r"[^\s:,{}\[\]<>]+", value):
            self.literal(source, value.encode("utf-8"), target)
        self.literal(source, raw, target, container_deltas=deltas)


def build(schema, profile, markers, start, budget, thinking):
    """Each argument schema retains its own $ref root."""
    empty_channel = CHANNEL_MARKERS[0] in markers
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
    if thinking == GEMMA:
        # vLLM also ends an open reasoning channel at the first physical tool opener.
        # This entry can neither accept an empty tool list nor consume whitespace.
        builder.thought_tool_entry = builder.state()
        (byte,) = SYMBOLS[MARKERS[0]]
        builder.byte_edges[builder.thought_tool_entry][byte] = builder.byte_edges[call_start][
            byte
        ].copy()
    return builder, root
