"""Typed operands for the native any-order frame."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ChoiceSpec:
    field_count: int
    required_mask: int


@dataclass(frozen=True, order=True)
class ChoiceOp:
    kind: Literal["push", "select_first", "select_next", "close"]
    spec_id: int
    field_index: int = -1
