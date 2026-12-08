"""CUDA workspace ownership for one explicitly constructed diffusion runtime."""

from threading import Lock


class DeviceResources:
    def __init__(self):
        self._lock = Lock()
        self._pools = {}

    def check_open(self):
        if self._pools is None:
            raise RuntimeError("This diffusion runtime has been closed")

    def for_device(self, device):
        with self._lock:
            self.check_open()
            if device not in self._pools:
                from ._cuda import _extensions

                bridge, numeric = _extensions()
                self._pools[device] = bridge.PublicationPool(device.index), numeric.WorkspacePool(
                    300, 16 << 30
                )
            return self._pools[device]

    def close(self):
        # Live maps hold their own leases. CUDA may wait for a retired publication.
        with self._lock:
            pools, self._pools = self._pools, None
        if pools is not None:
            pools.clear()
