"""A physical reasoning channel before the ordinary structured answer."""

from dataclasses import dataclass, field
from functools import lru_cache

from ._impl.rtn import _RTNBuilder, encode_ordinary

# Disjoint from ordinary (0, byte), JSON EOS and the Kimi call controls.
OPEN = bytes((1, 240))
CLOSE = bytes((1, 241))


@dataclass(frozen=True)
class ThinkingFormat:
    opening: str
    closing: str
    header: bytes


LLADA = ThinkingFormat("<think>", "</think>", b"")
GEMMA = ThinkingFormat("<|channel>", "<channel|>", b"thought\n")
FORMATS = {"llada": LLADA, "gemma": GEMMA}


def validate_thinking_limit(thinking, limit):
    if limit is not None and (not thinking or type(limit) is not int or limit < 0):
        raise ValueError("a nonnegative thinking limit requires a thinking channel")


@dataclass(frozen=True)
class BoundThinking:
    format: ThinkingFormat
    open_id: int
    close_id: int
    pieces: dict = field(compare=False, repr=False)

    @property
    def controls(self):
        return {self.open_id: OPEN, self.close_id: CLOSE}

    def prompt_prefix(self, ids):
        """Recognize an assistant opener or partial header prefilled by the template."""
        suffix = b""
        # Headers are short. Ordinary occurrences of a marker spelling have different IDs.
        for i in range(len(ids) - 1, max(-1, len(ids) - 18), -1):
            token = ids[i]
            if token == self.open_id:
                header = self.format.header
                if header.startswith(suffix) or (
                    suffix.startswith(header) and not suffix[len(header) :].strip()
                ):
                    return ids[i:]
                break
            piece = self.pieces.get(token)
            if not piece or len(piece) + len(suffix) > 16:
                break
            suffix = piece + suffix
        return ()


@lru_cache(maxsize=2)
def prefix_graph(fmt):
    """The same finite control states serve every schema, token and reasoning length."""
    graph = _RTNBuilder.for_protocol()
    opening, body, byte, after = (graph.state() for _ in range(4))
    graph.literal(opening, OPEN + encode_ordinary(fmt.header), body)
    graph.byte(body, 0, byte)
    # All non-NUL bytes used by UTF-8 prose. Gemma's synthetic tool bytes start at 0xF5.
    for value in range(1, 0xF5):
        graph.byte(byte, value, body)
    graph.literal(body, CLOSE, after)
    # Allow the common newline / double-newline separator. An unbounded
    # whitespace loop here can spend the entire answer budget before its root.
    exits = [after]
    for _ in range(2):
        space, next_state = graph.state(), graph.state()
        graph.byte(exits[-1], 0, space)
        for value in b" \t\r\n":
            graph.byte(space, value, next_state)
        exits.append(next_state)
    return graph.byte_edges, opening, body, tuple(exits)
