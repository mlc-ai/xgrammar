"""Tool transports define wire syntax independently of the engine and sampler."""

import json
from dataclasses import dataclass
from typing import Callable, Optional

from .._impl.rtn import marshal_rtn
from ..thinking import FORMATS
from . import gemma, kimi
from .schema import SyntaxProfile, build_calls_rtn


@dataclass(frozen=True)
class ToolFormat:
    protocol: str
    build: Callable
    encode: Optional[Callable] = None
    required: tuple = ()
    optional: tuple = ()
    byte_envelope: bool = True
    numbered: bool = False

    def markers(self, ids, thinking):
        if set(ids) not in (set(self.required), set(self.required + self.optional)):
            raise ValueError(
                f"expected physical markers {self.required} with optional group {self.optional}"
            )
        if len(set(ids.values())) != len(ids) or any(t < 0 for t in ids.values()):
            raise ValueError("marker IDs must be distinct nonnegative integers")
        # The thinking decoder owns any channel markers in the optional group.
        if thinking and self.optional == (thinking.format.opening, thinking.format.closing):
            return {key: ids[key] for key in self.required}
        return ids


TOOL_FORMATS = {
    "json_calls": ToolFormat("json", build_calls_rtn),
    "tool_call": ToolFormat(
        "gemma", gemma.build, gemma.encode, gemma.MARKERS, gemma.CHANNEL_MARKERS
    ),
    "kimi_tool_call": ToolFormat(
        "kimi",
        kimi.build,
        kimi.encode,
        kimi.KIMI_MARKERS,
        (kimi.ROLE_END,),
        byte_envelope=False,
        numbered=True,
    ),
}
TOOL_WIRES = {fmt.protocol: wire for wire, fmt in TOOL_FORMATS.items()}


def build_tool_program(wire, text, order, depth, markers, start, budget, thinking, alternate_stop):
    """Only immutable schema settings cross the optional CPU process boundary."""
    fmt = TOOL_FORMATS[wire]
    channel = FORMATS[thinking] if thinking else None
    builder, root = fmt.build(
        json.loads(text), SyntaxProfile(order, depth), markers, start, budget, channel
    )
    entry = getattr(builder, "thought_tool_entry", None)
    raw = marshal_rtn(
        builder,
        root,
        byte_envelope=fmt.byte_envelope,
        alternate_stop=fmt.byte_envelope and alternate_stop,
        thinking=channel,
        implicit_tool=entry,
    )
    return raw, entry is not None
