"""Physical Kimi control tokens and the shared JSON argument profile."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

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


KIMI_CONTROL_TOKEN_MAP_VERSION = "llada2.2-kimi-control-token-map-v1"
KIMI_CONTROL_TOKEN_ID_BY_LITERAL: Mapping[str, int] = MappingProxyType(
    {
        ROLE_END: 156900,
        SECTION_BEGIN: 156901,
        SECTION_END: 156902,
        CALL_BEGIN: 156903,
        ARGUMENT_BEGIN: 156904,
        CALL_END: 156905,
    }
)


@dataclass(frozen=True)
class SyntaxProfile:
    property_order: str = "any"
    max_nesting_depth: int = 4
    max_generic_nesting_depth: int = 4
    whitespace: str = "json"
    max_any_order_properties: int = 30

    def validate(self):
        if any(
            type(n) is not int or n < 0
            for n in (self.max_nesting_depth, self.max_generic_nesting_depth)
        ):
            raise ValueError("depth must be a non-negative integer")
        if self.property_order not in ("schema", "any"):
            raise ValueError("property_order must be schema or any")
        if self.whitespace not in ("json", "compact"):
            raise ValueError("whitespace must be json or compact")


ADAPTIVE_KIMI_SCHEMA_PROFILE = SyntaxProfile()
