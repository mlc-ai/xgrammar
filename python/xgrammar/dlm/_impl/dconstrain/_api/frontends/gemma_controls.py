"""Physical Gemma controls; ordinary marker text remains string data.
Migrated from the tested semantic RTN adapter; no process-global patching.
"""

import json

MARKERS = ("<|tool_call>", "<tool_call|>", '<|"|>')
CHANNEL_MARKERS = ("<|channel>", "<channel|>")
SYMBOLS = {text: bytes([0xF5 + i]) for i, text in enumerate(MARKERS + CHANNEL_MARKERS)}


def validate_marker_ids(ids, token_bytes=None):
    """Own one canonical physical-control map, independent of caller key order."""
    if (
        not isinstance(ids, dict)
        or set(ids) not in (set(MARKERS), set(MARKERS + CHANNEL_MARKERS))
        or any(type(token) is not int or token < 0 for token in ids.values())
        or len(set(ids.values())) != len(ids)
    ):
        raise ValueError(
            "Gemma marker IDs must be distinct nonnegative integers for tool markers and optional channel pair"
        )
    if token_bytes is not None and any(
        token_bytes.get(ids[text]) != text.encode() for text in MARKERS
    ):
        raise ValueError("Gemma marker IDs must match the three physical token byte pieces")
    return {text: ids[text] for text in MARKERS + CHANNEL_MARKERS if text in ids}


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
