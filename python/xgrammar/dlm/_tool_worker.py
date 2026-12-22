"""Optional isolated interpreter for Python tool-format lowering on POSIX."""

import json
import logging
import os
import subprocess
import sys
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from threading import Lock
from weakref import finalize

from ._formats import build_tool_program


def _stop(pipe, process):
    pipe.close()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class ToolWorker:
    """Share one CPU child across profiles. No model objects or pickles cross the pipe."""

    def __init__(self):
        self.lock = Lock()
        self.ready = False
        parent, child = Pipe()
        try:
            process = subprocess.Popen(
                [sys.executable, "-m", "xgrammar.dlm._tool_worker", str(child.fileno())],
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                # This interpreter only exchanges bytes. Older TVM-FFI versions
                # otherwise JIT a PyTorch DLPack extension before the handshake.
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    TVM_FFI_DISABLE_TORCH_C_DLPACK="1",
                    XGRAMMAR_DLM_TOOL_FRONTEND="thread",
                ),
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.pipe = parent
        self.stop = finalize(self, _stop, parent, process)

    def _receive(self):
        if not self.pipe.poll(30):
            raise TimeoutError("Tool compiler timed out")
        return self.pipe.recv_bytes()

    def build(self, *args):
        with self.lock:
            if self.stop.alive:
                try:
                    if not self.ready:
                        if self._receive() != b"ready":
                            raise OSError("Unexpected tool compiler handshake")
                        self.ready = True
                    self.pipe.send_bytes(json.dumps(args, separators=(",", ":")).encode())
                    result = self._receive()
                    if result:
                        if result[0] not in (0, 1) or result[1:9] != b"NSRAW001":
                            raise OSError("Invalid tool compiler result")
                        return result[1:], bool(result[0])
                except (OSError, EOFError) as exc:
                    self.stop()
                    logging.getLogger(__name__).warning("Using local tool compilation: %s", exc)
        # Malformed schemas are retried locally to preserve the original exception.
        return build_tool_program(*args)


def _serve(pipe):
    try:
        pipe.send_bytes(b"ready")
    except OSError:
        return  # The host closed the pool before the worker finished importing.
    while True:
        try:
            message = pipe.recv_bytes()
            try:
                raw, implicit = build_tool_program(*json.loads(message))
            except Exception:
                pipe.send_bytes(b"")
            else:
                pipe.send_bytes(bytes([implicit]) + raw)
        except (EOFError, OSError):
            return


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        _serve(pipe)
