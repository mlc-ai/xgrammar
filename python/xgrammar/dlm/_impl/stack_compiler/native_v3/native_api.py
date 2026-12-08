"""ctypes marshalling only. RTN frontend is existing core; ALL graph work is C++."""

import ctypes as C
import struct
import weakref
from functools import partialmethod


class NativeError(RuntimeError):
    pass


class _LazyLibrary:
    def __getattr__(self, name):
        # Python's module import lock serializes CDLL loading and signature setup.
        global LIB
        from ._bindings import library

        LIB = library
        return getattr(library, name)


LIB = _LazyLibrary()
P, U = C.c_void_p, C.c_uint32


def check(value):
    if not value:
        raise NativeError(LIB.ns_error().decode())
    return value


def blob(pointer):
    check(pointer)
    try:
        return C.string_at(LIB.ns_blob_data(pointer), LIB.ns_blob_size(pointer))
    finally:
        LIB.ns_blob_delete(pointer)


def _owned_view(pointer):
    """Let immutable NumPy columns keep the native allocation alive after the window closes."""
    check(pointer)
    try:
        size = LIB.ns_blob_size(pointer)
        storage = (C.c_ubyte * size).from_address(LIB.ns_blob_data(pointer))
        owner = weakref.finalize(storage, LIB.ns_blob_delete, pointer)
    except BaseException:
        LIB.ns_blob_delete(pointer)
        raise
    owner.atexit = False
    return memoryview(storage).cast("B").toreadonly()


def marshal_rtn(
    builder, root, *, byte_envelope=False, alternate_stop=False, thinking=None, implicit_tool=None
):
    """Serialize any frontend RTN through the existing native ABI.

    The optional envelope separates ordinary bytes from physical EOS. It
    does not add JSON, chemical, model or dataset rules to the grammar.
    """
    data = bytearray(b"NSRAW001")

    def u(x):
        data.extend(struct.pack("<I", x))

    count = len(builder.byte_edges)
    mids = (
        {
            pc: count + i
            for i, pc in enumerate(pc for pc, row in enumerate(builder.byte_edges) if row)
        }
        if byte_envelope
        else {}
    )
    start = count + len(mids)
    answer = start if byte_envelope else root.start
    size = start + 4 + int(alternate_stop) if byte_envelope else count
    if thinking is None:
        prefix, entry, body, exits = (), 0, 0, ()
    else:
        from xgrammar.dlm.thinking import prefix_graph

        prefix, entry, body, exits = prefix_graph(thinking)
    u(size + entry if prefix else answer)
    u(size + len(prefix))
    u(len(builder.choice_specs))
    for s in builder.choice_specs:
        u(s.field_count)
        words = (s.field_count + 63) // 64
        u(words)
        for k in range(words):
            data.extend(struct.pack("<Q", (s.required_mask >> (64 * k)) & ((1 << 64) - 1)))
    kinds = {"push": 0, "select_first": 1, "select_next": 2, "close": 3}

    def put_bytes(byte_row):
        u(len(byte_row))
        for byte, edges in sorted(byte_row.items()):
            u(byte)
            u(len(edges))
            for target, delta in sorted(edges):
                u(target)
                data.extend(struct.pack("<i", delta))

    for pc, byte_row in enumerate(builder.byte_edges):
        u(int(pc in builder.rule_accepts))
        eps = sorted(builder.epsilon_edges[pc])
        u(len(eps))
        for target in eps:
            u(target)
        calls = sorted(builder.call_edges[pc])
        u(len(calls))
        for target, ret in calls:
            u(target)
            u(ret)
        choices = sorted(builder.choice_edges[pc])
        u(len(choices))
        for target, op in choices:
            u(target)
            u(kinds[op.kind])
            u(op.spec_id)
            data.extend(struct.pack("<i", op.field_index))
        if byte_envelope and byte_row:
            put_bytes({0: ((mids[pc], 0),)})
        else:
            put_bytes(byte_row)
    if byte_envelope:
        # Same node/edge order as the legacy export -> read -> wrap -> write
        # route, emitted once from the authoritative frontend builder.
        for pc in mids:
            for value in (0, 0, 0, 0):
                u(value)  # accept, epsilon, calls, choices
            put_bytes(builder.byte_edges[pc])
        for value in (0, 0, 1, root.start, start + 1, 0):
            u(value)
        put_bytes({})
        stop_bytes = {0: ((start + 3, 0),)}
        if alternate_stop:
            stop_bytes[1] = ((start + 3, 0),)
        tail = [
            ({1: ((start + 2, 0),)}, 0),
            (stop_bytes, 0),
            ({1: ((start + (4 if alternate_stop else 2), 0),)}, 1),
        ]
        if alternate_stop:
            # Alternate model stops are accepted once; subsequent padding is
            # canonical EOS only, matching the default compiler's envelope.
            tail.append(({0: ((start + 3, 0),)}, 0))
        for byte_row, accept in tail:
            for value in (accept, 0, 0, 0):
                u(value)
            put_bytes(byte_row)
    # These states already use the physical two-byte alphabet. The only
    # epsilon exit enters the original answer root after the closing control.
    for pc, row in enumerate(prefix):
        u(0)
        u(int(pc in exits))
        if pc in exits:
            u(answer)
        enter_tool = pc == body and implicit_tool is not None
        u(int(enter_tool))
        if enter_tool:
            u(implicit_tool)
            u(start + 1)  # return to the original answer's stop/padding envelope
        u(0)
        put_bytes(
            {
                byte: [(size + target, delta) for target, delta in edges]
                for byte, edges in row.items()
            }
        )
    return bytes(data)


class _NativeHandle:
    # Every paired ns_*_delete uses C++ delete, which also accepts a null handle
    # when construction failed before ownership was acquired.
    handle = None

    def __new__(cls, *args, **kwargs):
        owner = super().__new__(cls)
        # Keep the actual C function alive even if Python clears module globals
        # before the last request or cached grammar is destroyed.
        owner._release = getattr(LIB, cls._deleter)
        return owner

    def __del__(self):
        handle, self.handle = self.handle, None
        if handle is not None:
            self._release(handle)


class Program(_NativeHandle):
    _deleter = "ns_program_delete"

    def __init__(self, data, *, raw=False):
        self.handle = check(LIB.ns_program(data, len(data), int(raw)))

    def dump(self):
        return blob(LIB.ns_program_dump(self.handle))

    def prepare_tokens(self, vocabulary):
        """Explicit cold phase. Never called implicitly from window()."""
        return TokenProgram(check(LIB.ns_token_program(self.handle, vocabulary.handle)))

    def session(self, cap=100_000, *, tokens=None):
        session = Session(check(LIB.ns_session(self.handle, cap)))
        if tokens is not None:
            session.bind_tokens(tokens)
        return session


class TokenProgram(_NativeHandle):
    _deleter = "ns_token_delete"

    def productivity_error(self):
        reason = LIB.ns_productivity_error(self.handle)
        return None if reason is None else reason.decode()

    def __init__(self, handle):
        self.handle = handle

    @classmethod
    def hydrate(cls, program, vocabulary, data):
        return cls(check(LIB.ns_token_load(program.handle, vocabulary.handle, data, len(data))))

    def dump(self):
        return blob(LIB.ns_token_dump(self.handle))


class TemplateGraph(_NativeHandle):
    _deleter = "ns_template_delete"

    def __init__(self, tokens, *, node_cap=8192):
        if type(node_cap) is not int or not 1 <= node_cap <= 100000:
            raise ValueError("template node_cap must be in [1, 100000]")
        self.handle = check(LIB.ns_template_graph(tokens.handle, node_cap))


class Vocabulary(_NativeHandle):
    _deleter = "ns_vocab_delete"
    model_mapping = None

    def __init__(self, tokens):
        data = bytearray(b"NSVOC001" + struct.pack("<I", len(tokens)))
        for token in tokens:
            data.extend(struct.pack("<i", -1 if token is None else len(token)))
            if token is not None:
                data.extend(token)
        self.handle = check(LIB.ns_vocab(bytes(data), len(data)))
        self.count = len(tokens)

    @classmethod
    def from_bytes(cls, data):
        obj = cls.__new__(cls)
        obj.handle = check(LIB.ns_vocab(data, len(data)))
        obj.count = struct.unpack_from("<I", data, 8)[0]
        return obj


class Session(_NativeHandle):
    _deleter = "ns_session_delete"
    cached_head_owner = None

    def bind_templates(self, graph):
        check(LIB.ns_bind_templates(self.handle, graph.handle))

    def __init__(self, handle):
        self.handle = handle
        self.start = LIB.ns_start(handle)

    def bind_tokens(self, tokens):
        check(LIB.ns_bind_tokens(self.handle, tokens.handle))

    def productive(self, state):
        result = LIB.ns_state_productive(self.handle, state)
        if result < 0:
            raise NativeError(LIB.ns_error().decode())
        return bool(result)

    def token_target(self, vocabulary, state, token_id):
        """Diagnostic lookup in the native, cold-prepared grouped row."""
        out = LIB.ns_token_target(self.handle, vocabulary.handle, state, token_id)
        if out == 0xFFFFFFFF:
            raise NativeError(LIB.ns_error().decode())
        return out

    def advance(self, state, token):
        if state is None:
            return None
        if token is None:
            raise ValueError("PAD is handled by native vocabulary/graph, not prefix replay")
        out = LIB.ns_advance(self.handle, state, token, len(token))
        if out == 0xFFFFFFFF:
            raise NativeError(LIB.ns_error().decode())
        return out  # state 0 is the native empty/rejected state.

    def _window_limits(self, cell_cap, edge_cap):
        head = self.cached_head_owner
        return (
            cell_cap if cell_cap is not None else getattr(head, "state_cap", 100_000),
            edge_cap if edge_cap is not None else getattr(head, "edge_cap", 5_000_000),
        )

    def budget_window(self, vocabulary, horizon, start, future):
        cells, edges = self._window_limits(None, None)
        handle = LIB.ns_budget_window(
            self.handle, vocabulary.handle, start, horizon, future, cells, edges
        )
        return Window(check(handle), vocabulary.count)

    def _build_window(
        self, build, vocabulary, h=32, *, start=None, final=True, cell_cap=None, edge_cap=None
    ):
        cell_cap, edge_cap = self._window_limits(cell_cap, edge_cap)
        state = self.start if start is None else start
        handle = check(
            getattr(LIB, build)(
                self.handle, vocabulary.handle, state, h, int(final), cell_cap, edge_cap
            )
        )
        return Window(handle, vocabulary.count)

    window = partialmethod(_build_window, "ns_window")
    lazy_window = partialmethod(_build_window, "ns_lazy_window")
    adaptive_window = partialmethod(_build_window, "ns_adaptive_window")


class CachedHead(_NativeHandle):
    """One immutable bounded window plus registries for private extensions."""

    _deleter = "ns_head_delete"

    def __init__(
        self,
        program,
        tokens,
        vocabulary,
        *,
        templates=None,
        horizon=32,
        final=False,
        state_cap=100_000,
        edge_cap=5_000_000,
    ):
        if type(horizon) is not int or not 1 <= horizon <= 1024 or type(final) is not bool:
            raise ValueError("invalid cached-head horizon/final")
        if type(state_cap) is not int or not 2 <= state_cap <= 8_000_000:
            raise ValueError("invalid cached-head state cap")
        if type(edge_cap) is not int or not 1 <= edge_cap <= 80_000_000:
            raise ValueError("invalid cached-head edge cap")
        self.handle = check(
            LIB.ns_prepare_head(
                program.handle,
                tokens.handle,
                vocabulary.handle,
                templates.handle if templates else None,
                horizon,
                int(final),
                state_cap,
                edge_cap,
            )
        )
        self.horizon, self.final = horizon, final
        self.state_cap, self.edge_cap = state_cap, edge_cap
        self.window = Window(check(LIB.ns_head_window(self.handle)), vocabulary.count)
        self.start = LIB.ns_head_start(self.handle)

    def session(self):
        result = Session(check(LIB.ns_head_request(self.handle)))
        result.cached_head_owner = self
        return result


class Window(_NativeHandle):
    _deleter = "ns_window_delete"

    def __init__(self, handle, vocab_size):
        self.handle, self.vocab_size = handle, vocab_size

    def admits_proposal(self, token_ids, reserved):
        tape = (U * len(token_ids))(*token_ids)
        exclude = (U * len(reserved))(*reserved)
        result = LIB.ns_window_admits_proposal(self.handle, tape, len(tape), exclude, len(exclude))
        if result < 0:
            raise NativeError(LIB.ns_error().decode())
        return bool(result)

    def packed_graph_compact(self, token_program, preferred=None):
        return bytes(self.packed_graph_view(token_program, preferred))

    def packed_graph_view(self, token_program, preferred=None):
        pointer = None if preferred is None else preferred.ctypes.data_as(C.POINTER(U))
        return _owned_view(
            LIB.ns_packed_graph_compact(
                self.handle,
                token_program.handle,
                pointer,
                0 if preferred is None else len(preferred),
            )
        )

    def packed_members_view(self, token_program, model_ids):
        return _owned_view(self._member_blob(token_program, model_ids))

    def _member_blob(self, token_program, model_ids):
        return LIB.ns_packed_members(
            self.handle,
            token_program.handle,
            model_ids.ctypes.data_as(C.POINTER(C.c_int64)),
            len(model_ids),
        )
