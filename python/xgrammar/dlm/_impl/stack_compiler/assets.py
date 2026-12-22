"""Immutable CPU token assets and request-owned packed graph columns."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from threading import RLock

import numpy as np


@dataclass(frozen=True)
class PackedGraph:
    horizon: int
    cells: int
    edge_count: int
    rows: np.ndarray
    terminal: np.ndarray
    group_ids: np.ndarray

    @staticmethod
    def read(data):
        h, cells, edges, n, cols, nt, ng = map(int, data[:7])
        end = 7 + n * cols
        if cols not in (3, 5) or end + nt + ng != len(data):
            raise ValueError("packed graph column shape mismatch")
        graph = RangedGraph if cols == 5 else PackedGraph
        return graph(
            h, cells, edges, data[7:end].reshape(n, cols), data[end : end + nt], data[end + nt :]
        )

    @property
    def edges(self):
        return self.rows

    def remap(self, group_ids, slots):
        rows = self.rows.copy()
        index = 1 if rows.shape[1] == 3 else 4
        rows[:, index] = slots[rows[:, index]]
        rows.flags.writeable = False
        return replace(self, rows=rows, group_ids=group_ids)


class RangedGraph(PackedGraph):
    @property
    def ranges(self):
        return self.rows

    @property
    def edges(self):
        # Only CPU solvers expand ranges. CUDA consumes the compact rows.
        edges = np.empty((self.edge_count, 3), dtype=np.uint32)
        for first, count, source, target, group in self.ranges:
            a, b = int(first), int(first + count)
            indices = np.arange(int(count), dtype=np.uint32)
            edges[a:b, 0] = source + indices
            edges[a:b, 1] = group
            edges[a:b, 2] = target + indices
        return edges


@dataclass(frozen=True)
class MembershipPack:
    groups: int
    tokens: np.ndarray
    owners: np.ndarray

    @property
    def nbytes(self):
        return self.tokens.nbytes + self.owners.nbytes


def _reuse_selection(graph, group_ids, oversized=None):
    requested = graph.group_ids
    if not len(requested) or len(requested) > len(group_ids):
        return None
    # Oversized published heads live outside the LRU. Do not score a large
    # unused vocabulary on the device just to save a CPU pack.
    if oversized is not None and len(group_ids) - len(requested) > 16:
        return None
    slots = np.searchsorted(group_ids, requested)
    if slots[-1] == len(group_ids) or not np.array_equal(group_ids[slots], requested):
        return None
    if len(requested) == len(group_ids):
        return graph
    if oversized is not None:
        missing = np.ones(len(group_ids), dtype=bool)
        missing[slots] = False
        missing = np.flatnonzero(missing)
        owners = oversized.owners
        unused = np.sum(
            np.searchsorted(owners, missing, side="right") - np.searchsorted(owners, missing)
        )
        if unused > min(64, len(owners) // 1024):
            return None
    return graph.remap(group_ids, slots)


@dataclass(frozen=True)
class _MembershipEntry:
    group_ids: np.ndarray
    pack: MembershipPack
    size: int


class SchemaCpuAssets:
    """Bounded cache of immutable group selections, never concrete parser states."""

    def __init__(self, model_ids):
        self.model_ids = model_ids
        self.byte_limit, self.resident_bytes = 16 * 1024 * 1024, 0
        self._memberships = OrderedDict()
        self._lock = RLock()

    def prepare(self, window, *, published=None):
        with self._lock:
            preferred = max(
                self._memberships.values(), key=lambda e: len(e.group_ids), default=None
            )
        ids = None if preferred is None else preferred.group_ids
        graph = PackedGraph.read(window.graph(ids))
        key = graph.group_ids.tobytes()
        with self._lock:
            entry = self._memberships.get(key)
            if entry is not None:
                self._memberships.move_to_end(key)
                return graph, entry.pack
            if preferred is not None and np.array_equal(graph.group_ids, preferred.group_ids):
                # A concurrent eviction cannot invalidate the retained immutable
                # membership entry. No graph or prefix is retained here.
                return graph, preferred.pack
            if len(graph.group_ids):
                # Reuse a covering selection. Extra groups have no graph edges;
                # only the small edge group-ID column needs renumbering.
                for old_key in reversed(self._memberships):
                    old = self._memberships[old_key]
                    if len(old.group_ids) < len(graph.group_ids):
                        continue
                    remapped = _reuse_selection(graph, old.group_ids)
                    if remapped is None:
                        continue
                    graph = remapped
                    self._memberships.move_to_end(old_key)
                    return graph, old.pack
            if published is not None:
                group_ids, members = published
                remapped = _reuse_selection(graph, group_ids, oversized=members)
                if remapped is not None:
                    return remapped, members
            tokens, owners = window.members(graph.group_ids, self.model_ids).reshape(2, -1)
            pack = MembershipPack(len(graph.group_ids), tokens, owners)
            # The key owns just group IDs, never a dynamic graph's backing blob.
            # Include Python/container overhead conservatively in the LRU budget.
            size = pack.nbytes + len(key) + 768
            if size <= self.byte_limit:
                while self._memberships and self.resident_bytes + size > self.byte_limit:
                    _, old = self._memberships.popitem(last=False)
                    self.resident_bytes -= old.size
                self._memberships[key] = _MembershipEntry(np.frombuffer(key, np.uint32), pack, size)
                self.resident_bytes += size
        return graph, pack


@dataclass
class PreparedCanvas:
    request: object
    revision: int
    window: object
    graph: PackedGraph
    memberships: MembershipPack
    _cuda_layout: object = None

    def check(self):
        if self.window is None:
            raise RuntimeError("closed stack CPU canvas")
        self.request._check()
        if self.revision != self.request.revision:
            raise RuntimeError("stale stack CPU canvas")

    def close(self):
        self._cuda_layout = None
        self.window = None
