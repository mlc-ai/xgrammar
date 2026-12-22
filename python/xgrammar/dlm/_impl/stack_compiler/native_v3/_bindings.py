"""Load and bind the DLM stack library on its first native operation."""

import ctypes as C

from ...._native_library import open_stack_library, require_stack_library

_library_path = require_stack_library()
try:
    library = open_stack_library(_library_path)
except OSError as exc:
    raise RuntimeError(
        f"Failed to load XGrammar DLM native stack library at {_library_path}: {exc}"
    ) from exc
P, U, Z = C.c_void_p, C.c_uint32, C.c_size_t
# Separate entry point for the schema-owned C ABI. A stale override must
# fail here rather than accepting an old pointer layout.
if not hasattr(library, "ns_compile_stack"):
    raise RuntimeError(
        f"Incompatible DLM stack at {_library_path}. Rebuild with XGRAMMAR_BUILD_DLM=ON."
    )
COLUMNS = C.POINTER(Z)
SIGNATURES = {
    "ns_error": (C.c_char_p, []),
    "ns_vocab": (P, [P, Z]),
    "ns_vocab_delete": (None, [P]),
    "ns_compile_stack": (P, [P, Z, P, U, C.c_int, C.POINTER(P)]),
    "ns_schema_delete": (None, [P]),
    "ns_request": (P, [P, C.POINTER(U)]),
    "ns_session_delete": (None, [P]),
    "ns_state_productive": (C.c_int, [P, U]),
    "ns_replay": (U, [P, U, C.POINTER(U), Z]),
    "ns_prepare_window": (P, [P, P, U, U, C.c_int, C.c_int64, C.c_int]),
    "ns_window_admits_proposal": (C.c_int, [P, C.POINTER(U), Z, C.POINTER(U), Z]),
    "ns_window_delete": (None, [P]),
    "ns_graph_columns": (P, [P, P, Z, COLUMNS]),
    "ns_graph_delete": (None, [P]),
    "ns_member_columns": (P, [P, P, Z, P, Z, COLUMNS]),
    "ns_members_delete": (None, [P]),
}
for name, (result, args) in SIGNATURES.items():
    f = getattr(library, name)
    f.restype, f.argtypes = result, args
