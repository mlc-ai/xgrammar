"""Bind one immutable native schema, one private cursor per request, and owned column views."""

import ctypes as C
import os
import struct
from types import MappingProxyType
from weakref import finalize

import numpy as np

from .assets import PreparedCanvas, SchemaCpuAssets


class NativeError(RuntimeError):
    pass


class _LazyLibrary:
    def __getattr__(self, name):
        # Python's module import lock serializes CDLL loading and signature setup.
        global LIB
        from .native_v3._bindings import library

        LIB = library
        return getattr(library, name)


LIB = _LazyLibrary()
P, U = C.c_void_p, C.c_uint32


def check(value):
    if not value:
        raise NativeError(LIB.ns_error().decode())
    return value


def _columns(fn, dtype, release, *args):
    """The NumPy base owns the native array independently of the cursor."""
    count = C.c_size_t()
    ptr = check(fn(*args, C.byref(count)))
    try:
        storage = (dtype * count.value).from_address(ptr)
        finalize(storage, release, ptr).atexit = False
    except BaseException:
        release(ptr)
        raise
    return np.frombuffer(memoryview(storage).toreadonly(), dtype=dtype)


class Vocabulary:
    def __init__(self, pieces):
        ordered = sorted(pieces)
        if not ordered or any(type(t) is not int or t < 0 for t in ordered):
            raise ValueError("model token IDs must be distinct nonnegative integers")
        self.model_ids = np.asarray(ordered, dtype=np.int64)
        self.model_ids.flags.writeable = False
        self.local_ids = MappingProxyType({t: i for i, t in enumerate(ordered)})
        data = bytearray(b"NSVOC001" + struct.pack("<I", len(ordered)))
        for token in ordered:
            piece = pieces[token]
            data.extend(struct.pack("<i", -1 if piece is None else len(piece)))
            if piece is not None:
                data.extend(piece)
        self.handle = check(LIB.ns_vocab(bytes(data), len(data)))
        finalize(self, LIB.ns_vocab_delete, self.handle)


class Window:
    def __init__(self, handle):
        self.handle = check(handle)
        finalize(self, LIB.ns_window_delete, handle)

    def graph(self, preferred):
        ids, n = (None, 0) if preferred is None else (preferred.ctypes.data, len(preferred))
        return _columns(LIB.ns_graph_columns, U, LIB.ns_graph_delete, self.handle, ids, n)

    def members(self, groups, tokens):
        return _columns(
            LIB.ns_member_columns,
            C.c_int64,
            LIB.ns_members_delete,
            self.handle,
            groups.ctypes.data,
            len(groups),
            tokens.ctypes.data,
            len(tokens),
        )

    def admits_proposal(self, token_ids, reserved):
        tape = (U * len(token_ids))(*token_ids)
        exclude = (U * len(reserved))(*reserved)
        result = LIB.ns_window_admits_proposal(self.handle, tape, len(tape), exclude, len(exclude))
        if result < 0:
            raise NativeError(LIB.ns_error().decode())
        return bool(result)


class StackSchema:
    def __init__(self, raw, vocabulary, profile, horizon):
        self.vocabulary = vocabulary
        self.any_order = profile.property_order == "any"
        self.horizon = horizon
        first = P()
        self.handle = check(
            LIB.ns_compile_stack(
                raw, len(raw), vocabulary.handle, horizon, self.any_order, C.byref(first)
            )
        )
        finalize(self, LIB.ns_schema_delete, self.handle)
        self.cpu_assets = SchemaCpuAssets(vocabulary.model_ids)
        self.cached_head = Window(first.value) if first.value else None
        self.published = None
        if self.cached_head is not None:
            self.cached_head_graph, self.cached_head_members = self.cpu_assets.prepare(
                self.cached_head
            )
            if self.cached_head_members.nbytes > self.cpu_assets.byte_limit:
                self.published = self.cached_head_graph.group_ids, self.cached_head_members


class StackRequest:
    def __init__(self, schema):
        self.schema = schema
        self.local_ids = schema.vocabulary.local_ids
        start = U()
        self.handle = check(LIB.ns_request(schema.handle, C.byref(start)))
        self._release = finalize(self, LIB.ns_session_delete, self.handle)
        self.start = self.state = start.value
        self.revision = 0

    def _check(self):
        if not self._release.alive:
            raise RuntimeError("stack request is closed")

    def productive(self, state):
        self._check()
        result = LIB.ns_state_productive(self.handle, state)
        if result < 0:
            raise NativeError(LIB.ns_error().decode())
        return bool(result)

    def replay(self, state, tokens):
        self._check()
        tape = (U * len(tokens))(*tokens)
        target = LIB.ns_replay(self.handle, state, tape, len(tape))
        if target == 0xFFFFFFFF:
            raise NativeError(LIB.ns_error().decode())
        return target

    def preview(self, token_ids):
        """Read the whole tape under one GIL release without advancing the cursor."""
        try:
            local = [self.local_ids[t] for t in token_ids]
        except KeyError as exc:
            raise ValueError("unknown token in authoritative replay") from exc
        target = self.replay(self.state, local)
        if not target:
            raise ValueError("token sequence rejected by native stack replay")
        return target

    def advance(self, token_ids):
        if token_ids:
            self.state = self.preview(token_ids)
            self.revision += 1

    def _check_window(self, horizon, final):
        self._check()
        if type(horizon) is not int or not 1 <= horizon <= 1024:
            raise ValueError("H must be in [1, 1024]")
        if type(final) is not bool:
            raise TypeError("final must be bool")

    def prepare_cpu(self, horizon, *, final=True, future=None):
        self._check_window(horizon, final)
        s = self.schema
        if (
            s.cached_head is not None
            and self.state == self.start
            and horizon == s.horizon
            and not final
            and future is None
        ):
            return PreparedCanvas(
                self, self.revision, s.cached_head, s.cached_head_graph, s.cached_head_members
            )
        mode = os.environ.get("STACK_FACTORED_ENV_ROWS")
        adaptive = mode == "1" or (mode is None and s.any_order)
        window = Window(
            LIB.ns_prepare_window(
                self.handle,
                s.handle,
                self.state,
                horizon,
                final,
                -1 if future is None else future,
                adaptive,
            )
        )
        graph, members = s.cpu_assets.prepare(window, published=s.published)
        return PreparedCanvas(self, self.revision, window, graph, members)

    def close(self):
        self._release()
        self.revision += 1
        self.state = None
