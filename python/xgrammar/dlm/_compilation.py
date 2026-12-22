"""Request-independent CPU compilation. No torch, CUDA or engine imports."""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Condition
from time import perf_counter


def prefill_overlap():
    """Only affects engine admissions, never the explicit submit/compile API."""
    return os.environ.get("XGRAMMAR_DLM_PREFILL_OVERLAP", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


class Compilation:
    """A read-only handle. Discarding one request never cancels another request's build."""

    def __init__(self, future, cache_hit=False):
        self._future = future
        self.cache_hit = cache_hit

    def result(self, timeout=None):
        return self._future.result(timeout=timeout)[0]

    def done(self):
        return self._future.done()

    @property
    def compile_seconds(self):
        return self._future.result()[1]


class CompilationPool:
    """One bounded executor per host, shared across tokenizer configurations."""

    def __init__(self, max_threads=None):
        if max_threads is None:
            max_threads = int(os.environ.get("XGRAMMAR_DLM_COMPILE_THREADS", "8"))
        if type(max_threads) is not int or max_threads < 1:
            raise ValueError("max_threads must be a positive integer")
        self.executor = ThreadPoolExecutor(
            max_workers=max_threads, thread_name_prefix="xgr-compile"
        )

        self.tool_worker = None
        if prefill_overlap() and os.getenv("XGRAMMAR_DLM_TOOL_FRONTEND") == "process":
            from ._tool_worker import ToolWorker

            try:
                if os.name != "posix":
                    raise OSError("the optional tool compiler requires POSIX file descriptors")
                self.tool_worker = ToolWorker()
            except OSError as exc:
                logging.getLogger(__name__).warning("Using local tool compilation: %s", exc)

    def close(self):
        self.executor.shutdown(wait=True)
        if self.tool_worker is not None:
            self.tool_worker.stop()


class CompilationCache:
    """Coalesce a key while it builds, even with completed-result caching disabled."""

    def __init__(self, capacity, pool):
        self.pool = pool
        self.capacity = None if capacity is None else max(0, capacity)
        self._ready = OrderedDict()
        self._pending = {}
        self._lock = Condition()
        self._closed = False
        self._running = 0

    def request(self, key, build, *, background):
        with self._lock:
            if self._closed:
                raise RuntimeError("This diffusion runtime has been closed")
            if key in self._ready:
                self._ready.move_to_end(key)
                return Compilation(self._ready[key], cache_hit=True)
            if key in self._pending:
                return Compilation(self._pending[key])
            result = self._pending[key] = Future()
            self._running += 1
            if background:
                try:
                    self.pool.executor.submit(self._run, key, build, result)
                except BaseException:
                    del self._pending[key]
                    self._running -= 1
                    raise
        # Blocking callers do their own work outside the lock. Never queue work on a
        # pool and wait on that same pool from a worker thread.
        if not background:
            self._run(key, build, result)
        return Compilation(result)

    def _run(self, key, build, result):
        start = perf_counter()
        try:
            value = build(*key)
        except BaseException as error:
            with self._lock:
                result.set_exception(error)
                self._finish(key, result, success=False)
        else:
            duration = perf_counter() - start
            with self._lock:
                result.set_result((value, duration))
                self._finish(key, result, success=True)

    def _finish(self, key, result, *, success):
        # A reset may have admitted a different build under this key.
        if self._pending.get(key) is result:
            del self._pending[key]
            if success and self.capacity != 0:
                self._ready[key] = result
                if self.capacity is not None and len(self._ready) > self.capacity:
                    self._ready.popitem(last=False)
        self._running -= 1
        self._lock.notify_all()

    def clear(self):
        with self._lock:
            self._pending.clear()
            self._ready.clear()

    def close(self):
        with self._lock:
            self._closed = True
            self.clear()
            self._lock.wait_for(lambda: not self._running)
