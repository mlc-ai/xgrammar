"""Mutable recursive-transition-network builder primitives."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .actions import ChoiceOp, ChoiceSpec


@dataclass(frozen=True)
class _Rule:
    start: int
    accept: int


class _RTNBuilder:
    """Mutable recursive transition network for byte rules and host protocols.

    Byte edges consume one decoder byte and may update JSON depth; epsilon
    edges change local control state; call edges push a return PC and enter a
    rule.  Rule returns are interpreted later by :class:`SchemaPDA`, keeping
    the finite RTN topology independent of runtime recursion depth.
    """

    def __init__(self, *, max_states: int, max_literal_bytes: int) -> None:
        self.max_states = max_states
        self.max_literal_bytes = max_literal_bytes
        self.byte_edges: list[dict[int, set[tuple[int, int]]]] = []
        self.epsilon_edges: list[set[int]] = []
        self.call_edges: list[list[tuple[int, int]]] = []
        self.choice_edges: list[list[tuple[int, ChoiceOp]]] = []
        self.choice_specs: list[ChoiceSpec] = []
        self.rule_accepts: set[int] = set()

    @classmethod
    def for_parameters(cls):
        return cls(max_states=100_000, max_literal_bytes=1_000_000)

    @classmethod
    def for_protocol(cls):
        return cls(max_states=2**31 - 1, max_literal_bytes=2**31 - 1)

    def state(self) -> int:
        if len(self.byte_edges) >= self.max_states:
            raise ValueError(
                "schema PDA RTN exceeded max_rtn_states=" f"{self.max_states} during construction"
            )
        state = len(self.byte_edges)
        self.byte_edges.append({})
        self.epsilon_edges.append(set())
        self.call_edges.append([])
        self.choice_edges.append([])
        return state

    def rule(self) -> _Rule:
        rule = _Rule(self.state(), self.state())
        self.rule_accepts.add(rule.accept)
        return rule

    def eps(self, source: int, target: int) -> None:
        self.epsilon_edges[source].add(target)

    def byte(self, source: int, value: int, target: int, *, container_delta: int = 0) -> None:
        if container_delta not in (-1, 0, 1):
            raise ValueError("container_delta must be -1, 0, or 1")
        self.byte_edges[source].setdefault(value, set()).add((target, container_delta))

    def call(self, source: int, rule: _Rule, return_pc: int) -> None:
        edge = (rule.start, return_pc)
        if edge not in self.call_edges[source]:
            self.call_edges[source].append(edge)

    def choice_spec(self, spec: ChoiceSpec) -> int:
        spec_id = len(self.choice_specs)
        self.choice_specs.append(spec)
        return spec_id

    def choice(self, source: int, target: int, op: ChoiceOp) -> None:
        edge = (target, op)
        if edge not in self.choice_edges[source]:
            self.choice_edges[source].append(edge)

    def append_prefixed(self, child, prefix):
        """Link an independent byte program under a one-byte alphabet tag.

        Local rule and choice references are relocated together. Allocate all
        child PCs before the new prefix states to keep the native program ABI
        and the ordering of existing deterministic transitions stable.
        """
        offset = len(self.byte_edges)
        spec_offset = len(self.choice_specs)
        self.choice_specs.extend(child.choice_specs)
        states = [self.state() for _ in child.byte_edges]
        self.rule_accepts.update(states[pc] for pc in child.rule_accepts)
        for pc, dest in enumerate(states):
            self.epsilon_edges[dest].update(states[t] for t in child.epsilon_edges[pc])
            self.call_edges[dest].extend((states[t], states[r]) for t, r in child.call_edges[pc])
            self.choice_edges[dest].extend(
                (states[t], ChoiceOp(op.kind, spec_offset + op.spec_id, op.field_index))
                for t, op in child.choice_edges[pc]
            )
            if child.byte_edges[pc]:
                payload = self.state()
                self.byte(dest, prefix, payload)
                self.byte_edges[payload] = {
                    byte: {(states[t], delta) for t, delta in targets}
                    for byte, targets in child.byte_edges[pc].items()
                }
        return offset

    def literal(
        self,
        source: int,
        data: bytes,
        target: int,
        *,
        container_deltas: Sequence[int] | None = None,
    ) -> None:
        if len(data) > self.max_literal_bytes:
            raise ValueError(
                "schema PDA literal requires "
                f"{len(data)} bytes, exceeding max_literal_bytes="
                f"{self.max_literal_bytes}"
            )
        if not data:
            self.eps(source, target)
            return
        if container_deltas is None:
            deltas = (0,) * len(data)
        else:
            deltas = tuple(container_deltas)
            if len(deltas) != len(data):
                raise ValueError("container_deltas must align with literal bytes")
        current = source
        for index, (value, delta) in enumerate(zip(data, deltas)):
            following = target if index == len(data) - 1 else self.state()
            self.byte(current, value, following, container_delta=delta)
            current = following


__all__ = ["_RTNBuilder", "_Rule"]
