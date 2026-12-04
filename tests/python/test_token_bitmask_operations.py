"""This test uses the optimized JSON grammar provided by the grammar library."""

import sys
import time
import warnings
from typing import Callable, List, Optional, Tuple

import pytest
import torch

try:
    import mlx_lm  # noqa: F401

    MLX_AVAILABLE = True
except ModuleNotFoundError:
    MLX_AVAILABLE = False

import xgrammar as xgr
from xgrammar.matcher import _can_use_triton
from xgrammar.testing import (
    _get_masked_tokens_from_bitmask,
    _is_single_token_bitmask,
    bitmask_to_bool_mask,
    bool_mask_to_bitmask,
)

_is_cuda_available = torch.cuda.is_available()
_is_xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
# The device used to test the device-agnostic GPU kernels (triton, torch_compile).
_gpu_device: Optional[str] = "cuda" if _is_cuda_available else "xpu" if _is_xpu_available else None
_GPU_IMPLS = ("cuda", "triton", "torch_compile")
# torch.compile was added in PyTorch 2.0; pyproject.toml allows older versions.
_is_torch_compile_available = hasattr(torch, "compile")


def _is_device_available(device: str) -> bool:
    if device == "cuda":
        return _is_cuda_available
    if device == "xpu":
        return _is_xpu_available
    return True


def _skip_if_gpu_impl_unavailable(impl: str) -> None:
    if impl == "torch_compile" and not _is_torch_compile_available:
        pytest.skip(reason="torch.compile is not available")
    if impl == "cuda" and not _is_cuda_available:
        pytest.skip(reason="CUDA is not installed")
    if impl in ("triton", "torch_compile") and _gpu_device is None:
        pytest.skip(reason="No CUDA or XPU device is available")
    # torch.compile also generates GPU kernels with Triton.
    if impl in ("triton", "torch_compile") and not _can_use_triton(_gpu_device):
        pytest.skip(reason=f"Triton cannot target {_gpu_device.upper()}")


def _impl_device(impl: str) -> str:
    """The device a GPU kernel implementation should be tested on."""
    if impl == "cuda":
        return "cuda"
    assert _gpu_device is not None
    return _gpu_device


def _synchronize(device: str) -> None:
    """Wait for the given device, e.g. "xpu" (the current XPU) or "xpu:1". No-op on CPU."""
    device_type = torch.device(device).type
    if device_type == "cuda":
        torch.cuda.synchronize(device)
    elif device_type == "xpu":
        torch.xpu.synchronize(device)


_is_mlx_metal_available = torch.backends.mps.is_available() and MLX_AVAILABLE


def test_allocate_reset_token_bitmask():
    batch_size = 10
    vocab_size = 128005
    bitmask = xgr.allocate_token_bitmask(batch_size, vocab_size)
    assert bitmask.shape == (batch_size, (vocab_size + 31) // 32)
    assert bitmask.device.type == "cpu"
    assert (bitmask == 0xFFFFFFFF).all()
    bitmask.fill_(0)
    xgr.reset_token_bitmask(bitmask)
    assert (bitmask == 0xFFFFFFFF).all()


token_mask_sizes = (1024, 32000, 32001, 32011)


@pytest.mark.parametrize("token_mask_size", token_mask_sizes)
@pytest.mark.parametrize("index", (0, 1))
def test_get_masked_tokens_from_bitmask(token_mask_size: int, index: int):
    bool_mask = torch.randint(0, 2, (2, token_mask_size), dtype=torch.bool)
    bitmask = bool_mask_to_bitmask(bool_mask)
    expected = torch.where(~bool_mask[index])[0].tolist()
    assert _get_masked_tokens_from_bitmask(bitmask, token_mask_size, index) == expected


def test_is_single_token_bitmask():
    batch = 2
    batch_index = 1
    vocab_size = 1024
    token_id = 100

    bool_mask = torch.zeros(batch, vocab_size, dtype=torch.bool)
    bitmask = bool_mask_to_bitmask(bool_mask)
    assert _is_single_token_bitmask(bitmask, vocab_size, batch_index) == (False, -1)
    bool_mask[batch_index, token_id] = True
    bitmask = bool_mask_to_bitmask(bool_mask)
    assert _is_single_token_bitmask(bitmask, vocab_size, batch_index) == (True, token_id)
    bool_mask[batch_index, token_id + 1] = True
    bitmask = bool_mask_to_bitmask(bool_mask)
    assert _is_single_token_bitmask(bitmask, vocab_size, batch_index) == (False, -1)


@pytest.mark.parametrize("device", ("cpu", "cuda", "xpu"))
def test_apply_token_bitmask_inplace(device: str):
    if not _is_device_available(device):
        pytest.skip(reason=f"{device.upper()} device is not available")

    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool, device=device)
    bitmask = torch.tensor([0b1010101010], dtype=torch.int32, device=device)
    logits = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32, device=device
    )
    expected = torch.where(bool_mask, logits, neginf)

    xgr.apply_token_bitmask_inplace(logits, bitmask)
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize("device", ("cpu", "cuda", "xpu"))
def test_apply_token_bitmask_inplace_shape_stride_mismatch(device: str):
    if not _is_device_available(device):
        pytest.skip(reason=f"{device.upper()} device is not available")

    col = 100
    compacted_col = (col + 31) // 32
    neginf = float("-inf")
    # Mask even positions (0-indexed) in the first row, and
    # mask odd positions in the second row.
    bool_mask = torch.tensor(
        [[i % 2 == 0 for i in range(col)], [i % 2 == 1 for i in range(col)]],
        dtype=torch.bool,
        device=device,
    )
    # In int32 binary representation,
    # 0x55555555 = 1431655765
    # 0xAAAAAAAA = -1431655766
    bitmask = torch.tensor(
        [[1431655765] * compacted_col, [-1431655766] * compacted_col],
        dtype=torch.int32,
        device=device,
    )
    master_logits = torch.tensor(
        [[i + 0.1 for i in range(col + 1)], [i + 0.2 for i in range(col + 1)]],
        dtype=torch.float32,
        device=device,
    )
    logits = master_logits[:, :col]

    # Ensure the test environment setup is accurate (i.e. shape[-1] != stride[0])
    assert logits.size() == (2, col)
    assert logits.stride() == (col + 1, 1)

    expected = torch.where(bool_mask, logits, neginf)

    xgr.apply_token_bitmask_inplace(logits, bitmask)
    torch.testing.assert_close(logits, expected)


def get_apply_token_bitmask_kernel(impl: str) -> Callable:
    if impl == "cpu":
        from xgrammar.kernels.apply_token_bitmask_inplace_cpu import apply_token_bitmask_inplace_cpu

        return apply_token_bitmask_inplace_cpu
    elif impl == "cuda":
        from xgrammar.kernels.apply_token_bitmask_inplace_cuda import (
            apply_token_bitmask_inplace_cuda,
        )

        return apply_token_bitmask_inplace_cuda
    elif impl == "triton":
        from xgrammar.kernels.apply_token_bitmask_inplace_triton import (
            apply_token_bitmask_inplace_triton,
        )

        return apply_token_bitmask_inplace_triton
    elif impl == "metal":
        from xgrammar.kernels.apply_token_bitmask_mlx import apply_token_bitmask_mlx

        return apply_token_bitmask_mlx
    elif impl == "torch_compile":
        from xgrammar.kernels.apply_token_bitmask_inplace_torch_compile import (
            apply_token_bitmask_inplace_torch_compile,
        )

        return apply_token_bitmask_inplace_torch_compile
    else:
        raise ValueError(f"Invalid implementation: {impl}")


@pytest.mark.parametrize("impl", ("cpu", "cuda", "triton", "metal", "torch_compile"))
def test_apply_token_bitmask_inplace_kernel(impl: str, num_parallel_threads: int):
    _skip_if_gpu_impl_unavailable(impl)
    if impl == "metal" and not _is_mlx_metal_available:
        pytest.skip(reason="MLX is not installed")
    elif impl == "metal" and num_parallel_threads > 1:
        pytest.skip(reason="MLX crashes under multithreading")

    kernel = get_apply_token_bitmask_kernel(impl)

    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool)
    logits = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32)
    expected = torch.where(bool_mask, logits, neginf)

    if impl in _GPU_IMPLS:
        device = _impl_device(impl)
        logits_gpu = logits.to(device)
        bitmask = torch.tensor([0b1010101010], dtype=torch.int32).to(device)
        kernel(logits_gpu, bitmask)
        _synchronize(device)
        torch.testing.assert_close(logits_gpu, expected.to(device))
    elif impl == "metal":
        # Import MLX only when needed for the Metal test
        import mlx.core as mx

        bitmask = mx.array([0b1010101010], dtype=mx.int32)
        logits = mx.array(logits.numpy())
        result = kernel(bitmask, logits, vocab_size=10)
        expected = mx.array(expected.numpy())
        assert mx.allclose(result, expected)
    else:
        assert impl == "cpu"
        bitmask = torch.tensor([0b1010101010], dtype=torch.int32)
        kernel(logits, bitmask)
        torch.testing.assert_close(logits, expected)


batch_size__vocab_size__masked_cnt__stride__logits_dtype = [
    (1, 128000, 1024, 1, "float32"),
    (1, 128000, 120000, 1, "float32"),
    (1, 128001, 120000, 1, "float32"),
    (1, 128010, 120000, 1, "float32"),
    (64, 128000, 1024, 1, "float32"),
    (64, 128000, 120000, 1, "float32"),
    (64, 128000, 1024, 4, "float32"),
    (64, 128000, 120000, 4, "float32"),
    (64, 128001, 120000, 1, "float32"),
    (64, 128010, 120000, 1, "float32"),
    (64, 128000, 1024, 1, "float16"),
    (64, 128000, 1024, 1, "bfloat16"),
]


@pytest.mark.parametrize(
    "batch_size, vocab_size, masked_cnt, stride, logits_dtype",
    batch_size__vocab_size__masked_cnt__stride__logits_dtype,
)
@pytest.mark.parametrize("impl", ("cpu", "cuda", "triton", "torch_compile"))
def test_apply_token_bitmask_inplace_kernel_large(
    batch_size: int, vocab_size: int, masked_cnt: int, stride: int, logits_dtype: str, impl: str
):
    _skip_if_gpu_impl_unavailable(impl)

    kernel = get_apply_token_bitmask_kernel(impl)

    logits_dtype = getattr(torch, logits_dtype)
    logits = torch.randn(batch_size, vocab_size, dtype=logits_dtype)

    if masked_cnt >= vocab_size:
        bool_mask = torch.zeros(batch_size, vocab_size, dtype=torch.bool)
    else:
        bool_mask = torch.ones(batch_size, vocab_size, dtype=torch.bool)
        if masked_cnt > 0:
            masked_positions = torch.stack(
                [torch.randperm(vocab_size)[:masked_cnt] for _ in range(batch_size)]
            )
            bool_mask.scatter_(1, masked_positions, False)
            assert (bool_mask.sum(dim=-1) + masked_cnt == vocab_size).all().item()

    bitmask = bool_mask_to_bitmask(bool_mask)

    batch_indices = torch.arange(0, batch_size, stride, dtype=torch.int32)

    logits_expected = logits.clone()
    logits_expected[batch_indices] = torch.masked_fill(
        logits_expected[batch_indices], ~bool_mask[batch_indices], float("-inf")
    )

    bitmask = bool_mask_to_bitmask(bool_mask)
    if impl in _GPU_IMPLS:
        device = _impl_device(impl)
        logits_gpu = logits.to(device)
        bitmask_gpu = bitmask.to(device)
        indices = batch_indices.to(device) if stride != 1 else None
        f = lambda: kernel(logits_gpu, bitmask_gpu, indices=indices)

        _synchronize(device)
        f()
        _synchronize(device)
        torch.testing.assert_close(logits_gpu, logits_expected.to(device))

        try:
            from triton.testing import do_bench

            exec_time = do_bench(f, warmup=100, rep=1000)
            exec_time *= 1e3
        except ImportError:
            pytest.skip(reason="Triton is not installed")
    else:
        assert impl == "cpu"
        indices = batch_indices.tolist() if stride != 1 else None
        time_start = time.monotonic_ns()
        kernel(logits, bitmask, indices=indices)
        time_end = time.monotonic_ns()
        exec_time = (time_end - time_start) / 1e3
        torch.testing.assert_close(logits, logits_expected)

    print(
        f"Batch: {batch_size:2} | Vocab: {vocab_size:6} | Masked: {masked_cnt:6} | "
        f"Stride: {stride:1} | DType: {str(logits_dtype):15} | Impl: {impl:6} | "
        f"Execution time (μs): {exec_time:.4f}"
    )


logits_shape__bitmask_shape__vocab_size = [
    # logits is larger
    ((2, 130), (2, 4), None),
    # bitmask is larger
    ((2, 120), (2, 4), None),
    # vocab size is specified
    ((2, 130), (2, 4), 120),
]


@pytest.mark.parametrize(
    "logits_shape, bitmask_shape, vocab_size", logits_shape__bitmask_shape__vocab_size
)
@pytest.mark.parametrize("impl", ("cpu", "triton", "torch_compile"))
def test_apply_token_bitmask_inplace_vocab_size(
    logits_shape: Tuple[int, int],
    bitmask_shape: Tuple[int, int],
    vocab_size: Optional[int],
    impl: str,
):
    _skip_if_gpu_impl_unavailable(impl)

    kernel = get_apply_token_bitmask_kernel(impl)

    logits_dtype = torch.float32
    logits = torch.ones(logits_shape, dtype=logits_dtype)

    bitmask = torch.zeros(bitmask_shape, dtype=torch.int32)

    vocab_size = min(logits_shape[1], bitmask_shape[1] * 32) if vocab_size is None else vocab_size
    logits_expected = logits.clone()
    logits_expected[..., :vocab_size] = float("-inf")

    if impl in _GPU_IMPLS:
        device = _impl_device(impl)
        logits_gpu = logits.to(device)
        bitmask_gpu = bitmask.to(device)
        kernel(logits_gpu, bitmask_gpu, vocab_size=vocab_size)
        torch.testing.assert_close(logits_gpu, logits_expected.to(device))
    else:
        assert impl == "cpu"
        kernel(logits, bitmask, vocab_size=vocab_size)
        torch.testing.assert_close(logits, logits_expected)


logits_batch_size__bitmask_batch_size__vocab_size__indices = [
    (3, 3, 128, [0, 1]),
    (2, 3, 128, [0]),
    (3, 2, 130, [0]),
]


@pytest.mark.parametrize(
    "logits_batch_size, bitmask_batch_size, vocab_size, indices",
    logits_batch_size__bitmask_batch_size__vocab_size__indices,
)
@pytest.mark.parametrize("impl", ("cpu", "cuda", "triton", "torch_compile"))
def test_apply_token_bitmask_inplace_indices(
    logits_batch_size: int, bitmask_batch_size: int, vocab_size: int, indices: List[int], impl: str
):
    _skip_if_gpu_impl_unavailable(impl)

    kernel = get_apply_token_bitmask_kernel(impl)

    logits = torch.ones(logits_batch_size, vocab_size, dtype=torch.float32)
    bool_mask = torch.zeros(bitmask_batch_size, vocab_size, dtype=torch.bool)
    bitmask = bool_mask_to_bitmask(bool_mask)

    logits_expected = logits.clone()
    logits_expected[indices] = torch.masked_fill(
        logits_expected[indices], ~bool_mask[indices], float("-inf")
    )

    if impl in _GPU_IMPLS:
        device = _impl_device(impl)
        logits_gpu = logits.to(device)
        bitmask_gpu = bitmask.to(device)
        kernel(logits_gpu, bitmask_gpu, indices=indices)
        torch.testing.assert_close(logits_gpu, logits_expected.to(device))
    else:
        assert impl == "cpu"
        kernel(logits, bitmask, indices=indices)
        torch.testing.assert_close(logits, logits_expected)


@pytest.mark.parametrize("bitmask_ndim", (1, 2))
@pytest.mark.parametrize("device", ("cpu", "cuda", "xpu"))
@pytest.mark.parametrize("impl", ("torch_native", "torch_compile"))
def test_apply_token_bitmask_inplace_torch_kernels_1d_logits(
    impl: str, device: str, bitmask_ndim: int
):
    """The PyTorch kernels treat 1-D logits as a single row, like the CPU and Triton kernels."""
    if not _is_device_available(device):
        pytest.skip(reason=f"{device.upper()} device is not available")
    if impl == "torch_compile" and not _is_torch_compile_available:
        pytest.skip(reason="torch.compile is not available")
    if impl == "torch_compile" and device != "cpu" and not _can_use_triton(device):
        pytest.skip(reason=f"Triton cannot target {device.upper()}")

    if impl == "torch_native":
        from xgrammar.kernels.apply_token_bitmask_inplace_torch import (
            apply_token_bitmask_inplace_torch as kernel,
        )
    else:
        kernel = get_apply_token_bitmask_kernel("torch_compile")

    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool, device=device)
    logits = torch.arange(1.0, 11.0, dtype=torch.float32, device=device)
    expected = torch.where(bool_mask, logits, neginf)
    # A 2-D single-row bitmask is what xgr.allocate_token_bitmask(1, vocab_size) returns.
    bitmask = torch.tensor([0b1010101010], dtype=torch.int32, device=device)
    if bitmask_ndim == 2:
        bitmask = bitmask.unsqueeze(0)

    kernel(logits, bitmask)
    torch.testing.assert_close(logits, expected)


# (device_type, device properties, torch.version.hip, expected grid size, expected num_warps for
#  fp32 logits: 4096 // warp_size // 4)
triton_launch_cases = [
    # Intel XPU: one program per Xe-core, 32-lane sub-groups.
    ("xpu", dict(gpu_subslice_count=20), None, 20, 32),
    # NVIDIA: one program per SM, 32-thread warps.
    ("cuda", dict(multi_processor_count=132, gcnArchName=""), None, 132, 32),
    # AMD non-Navi: 64-wide wavefronts.
    ("cuda", dict(multi_processor_count=304, gcnArchName="gfx942"), "6.2", 304, 16),
]


@pytest.mark.thread_unsafe
@pytest.mark.parametrize(
    "device_type, props, hip_version, expected_grid_size, expected_num_warps", triton_launch_cases
)
def test_triton_launch_uses_logits_device(
    monkeypatch,
    device_type: str,
    props: dict,
    hip_version: Optional[str],
    expected_grid_size: int,
    expected_num_warps: int,
):
    """The Triton kernel must be sized from, and launched on, the logits' device. Triton
    launches on the current device, so logits on e.g. xpu:1 would otherwise be silently left
    unmasked. Device properties, the device switch, and the kernel launch are faked, so no GPU
    is needed. test_apply_token_bitmask_inplace_non_current_device covers real devices."""
    pytest.importorskip("triton")
    if device_type == "xpu" and not hasattr(torch, "xpu"):
        pytest.skip(reason="This PyTorch version has no torch.xpu")
    import contextlib
    from types import SimpleNamespace

    from xgrammar.kernels import apply_token_bitmask_inplace_triton as triton_kernel_module

    target_device = torch.device(device_type, 1)
    current_device = [torch.device(device_type, 0)]
    queried_devices = []
    launches = []

    def fake_get_device_properties(device=None):
        queried_devices.append(device)
        return SimpleNamespace(**props)

    @contextlib.contextmanager
    def fake_device_guard(device: torch.device):
        previous = current_device[0]
        current_device[0] = device
        try:
            yield
        finally:
            current_device[0] = previous

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((current_device[0], grid, kwargs["num_warps"]))

            return launch

    device_module = torch.xpu if device_type == "xpu" else torch.cuda
    monkeypatch.setattr(device_module, "get_device_properties", fake_get_device_properties)
    monkeypatch.setattr(torch.version, "hip", hip_version)
    monkeypatch.setattr(device_module, "device", fake_device_guard)
    monkeypatch.setattr(triton_kernel_module, "apply_token_bitmask_inplace_kernel", FakeKernel())

    # Report target_device as the device of the (CPU) logits; the kernel itself is faked.
    class LogitsOnTargetDevice(torch.Tensor):
        @property
        def device(self):
            return target_device

    logits = torch.zeros(2, 64, dtype=torch.float32).as_subclass(LogitsOnTargetDevice)
    bitmask = torch.zeros(2, 2, dtype=torch.int32)
    triton_kernel_module.apply_token_bitmask_inplace_triton(logits, bitmask)

    # Sized from the logits' device and launched while it is current.
    assert queried_devices == [target_device]
    assert launches == [(target_device, (expected_grid_size,), expected_num_warps)]
    # The previous current device is restored after the launch.
    assert current_device[0] == torch.device(device_type, 0)


def _gpu_device_count() -> int:
    if _gpu_device == "cuda":
        return torch.cuda.device_count()
    if _gpu_device == "xpu":
        return torch.xpu.device_count()
    return 0


def _gpu_current_device_index() -> int:
    assert _gpu_device is not None
    if _gpu_device == "cuda":
        return torch.cuda.current_device()
    return torch.xpu.current_device()


@pytest.mark.parametrize("impl", ("auto", "triton", "torch_native"))
def test_apply_token_bitmask_inplace_non_current_device(impl: str):
    """Masking logits on a device other than the current one, e.g. xpu:1 while xpu:0 is
    current, must update the logits on that device. Needs at least two CUDA or XPU devices."""
    device_count = _gpu_device_count()
    if device_count < 2:
        pytest.skip(reason="At least two CUDA or XPU devices are required")
    if impl == "triton":
        _skip_if_gpu_impl_unavailable(impl)

    # Use a device that is not the current one, whichever device is current.
    current_index = _gpu_current_device_index()
    target_index = (current_index + 1) % device_count
    assert target_index != current_index
    device = f"{_gpu_device}:{target_index}"
    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool, device=device)
    logits = torch.arange(1.0, 11.0, dtype=torch.float32, device=device)
    expected = torch.where(bool_mask, logits, neginf)
    bitmask = torch.tensor([[0b1010101010]], dtype=torch.int32, device=device)

    if impl == "auto":
        xgr.apply_token_bitmask_inplace(logits, bitmask)
    elif impl == "triton":
        get_apply_token_bitmask_kernel("triton")(logits, bitmask)
    else:
        from xgrammar.kernels.apply_token_bitmask_inplace_torch import (
            apply_token_bitmask_inplace_torch,
        )

        apply_token_bitmask_inplace_torch(logits, bitmask)
    _synchronize(device)
    torch.testing.assert_close(logits, expected)
    # The current device is unchanged.
    assert _gpu_current_device_index() == current_index


# (triton installed, triton.backends registry or None if absent, expected for cuda, for xpu)
can_use_triton_cases = [
    # No Triton at all.
    (False, None, False, False),
    # Triton 2.x (PyTorch 2.0-2.3 CUDA wheels): importable, but no backend registry.
    (True, None, True, False),
    # CUDA-only Triton from PyPI: imports fine but cannot target XPU.
    (True, {"nvidia": object(), "amd": object()}, True, False),
    # triton-xpu from the PyTorch XPU index.
    (True, {"intel": object()}, True, True),
]


@pytest.mark.thread_unsafe
@pytest.mark.parametrize(
    "triton_installed, backends, expected_cuda, expected_xpu", can_use_triton_cases
)
def test_can_use_triton(
    monkeypatch,
    triton_installed: bool,
    backends: Optional[dict],
    expected_cuda: bool,
    expected_xpu: bool,
):
    """_can_use_triton decides whether auto dispatch uses Triton on CUDA/XPU. The Triton import
    and its backend registry are faked, so no GPU or particular Triton build is needed."""
    import types

    from xgrammar import matcher as matcher_module

    # None in sys.modules makes the import raise ImportError.
    fake_triton = types.ModuleType("triton") if triton_installed else None
    fake_backends_module = None
    if backends is not None:
        fake_backends_module = types.ModuleType("triton.backends")
        fake_backends_module.backends = backends
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.backends", fake_backends_module)

    # The result is cached per device type; recompute it for each case, and again afterwards
    # so other tests see the real Triton installation.
    matcher_module._can_use_triton.cache_clear()
    try:
        assert matcher_module._can_use_triton("cuda") is expected_cuda
        assert matcher_module._can_use_triton("xpu") is expected_xpu
    finally:
        matcher_module._can_use_triton.cache_clear()


@pytest.mark.thread_unsafe
def test_apply_token_bitmask_inplace_auto_falls_back_to_torch_native(monkeypatch):
    """Without usable Triton, auto dispatch on CUDA/XPU uses the native kernel, which must
    handle 1-D logits with a single-row bitmask."""
    if _gpu_device is None:
        pytest.skip(reason="No CUDA or XPU device is available")

    import xgrammar.kernels.apply_token_bitmask_inplace_torch as torch_kernel_module
    import xgrammar.matcher as matcher_module

    monkeypatch.setattr(matcher_module, "_can_use_triton", lambda device_type: False)
    native_kernel = torch_kernel_module.apply_token_bitmask_inplace_torch
    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        return native_kernel(*args, **kwargs)

    monkeypatch.setattr(torch_kernel_module, "apply_token_bitmask_inplace_torch", spy)

    vocab_size = 10
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool)
    logits = torch.arange(1.0, 11.0, dtype=torch.float32, device=_gpu_device)
    expected = torch.where(bool_mask.to(_gpu_device), logits, float("-inf"))
    bitmask = xgr.allocate_token_bitmask(1, vocab_size)
    bitmask.copy_(bool_mask_to_bitmask(bool_mask.unsqueeze(0)))

    xgr.apply_token_bitmask_inplace(logits, bitmask.to(_gpu_device))
    _synchronize(_gpu_device)

    assert len(calls) == 1
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize("bad_index", [5, -1])
def test_apply_token_bitmask_inplace_indices_out_of_bounds(bad_index: int):
    # An index that is out of range for the logits/bitmask batch would cause an out-of-bounds
    # write; it must be rejected instead of crashing.
    logits = torch.ones(2, 128, dtype=torch.float32)
    bitmask = torch.zeros(2, 4, dtype=torch.int32)
    with pytest.raises(Exception):
        xgr.apply_token_bitmask_inplace(logits, bitmask, indices=[bad_index])


def test_bitmask_to_boolmask():
    # 0xFFFF0000, 0x0000FFFF
    bitmask = torch.tensor([[-65536, 65535]], dtype=torch.int32)
    expected = torch.tensor(
        [[False] * 16, [True] * 16, [True] * 16, [False] * 16], dtype=torch.bool
    ).reshape(1, -1)
    bool_mask = bitmask_to_bool_mask(bitmask)
    assert torch.equal(bool_mask, expected)

    bool_mask_50 = bitmask_to_bool_mask(bitmask, vocab_size=50)
    expected_50 = expected[:, :50]
    assert torch.equal(bool_mask_50, expected_50)


batch__size__vocab__size = [
    (4, 1000),
    (1, 1024),
    (16, 1024),
    # not a multiple of 16.
    (3, 817),
]


@pytest.mark.parametrize("batch_size, vocab_size", batch__size__vocab__size)
def test_bool_mask_bitmask_roundtrip(batch_size: int, vocab_size: int):
    bool_mask = torch.randint(0, 2, (batch_size, vocab_size), dtype=torch.bool)
    bitmask = bool_mask_to_bitmask(bool_mask)
    bool_mask_converted = bitmask_to_bool_mask(bitmask, vocab_size=vocab_size)
    assert torch.equal(bool_mask, bool_mask_converted)


def test_apply_token_bitmask_inplace_cpu_bf16():

    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool, device="cpu")
    bitmask = torch.tensor([0b1010101010], dtype=torch.int32, device="cpu")
    logits = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.bfloat16, device="cpu"
    )
    expected = torch.where(bool_mask, logits, neginf)

    xgr.apply_token_bitmask_inplace(logits, bitmask)
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize(
    "logits_batch_size, bitmask_batch_size, vocab_size, indices",
    logits_batch_size__bitmask_batch_size__vocab_size__indices,
)
def test_apply_token_bitmask_inplace_indices_bf16(
    logits_batch_size: int, bitmask_batch_size: int, vocab_size: int, indices: List[int]
):

    logits = torch.ones(logits_batch_size, vocab_size, dtype=torch.bfloat16)
    bool_mask = torch.zeros(bitmask_batch_size, vocab_size, dtype=torch.bool)
    bitmask = bool_mask_to_bitmask(bool_mask)
    kernel = get_apply_token_bitmask_kernel("cpu")

    logits_expected = logits.clone()
    logits_expected[indices] = torch.masked_fill(
        logits_expected[indices], ~bool_mask[indices], float("-inf")
    )

    kernel(logits, bitmask, indices=indices)
    torch.testing.assert_close(logits, logits_expected)


def _assert_no_undersized_warning(logits, bitmask, **kwargs):
    """apply_token_bitmask_inplace must not emit the undersized-bitmask warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        xgr.apply_token_bitmask_inplace(logits, bitmask, **kwargs)
    footgun = [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "left unmasked" in str(w.message)
    ]
    assert not footgun, [str(w.message) for w in footgun]


def test_apply_token_bitmask_inplace_warns_on_undersized_bitmask():
    # Regression for the crash class in mlc-ai/xgrammar#611: when the bitmask covers fewer
    # tokens than the logits width and vocab_size is not given, the auto-detected vocab size is
    # min(logits.shape[-1], bitmask.shape[-1] * 32), so the trailing logits are left unmasked and
    # out-of-grammar tokens there (e.g. padded/reserved vocabulary ids) can still be sampled. Warn.
    logits = torch.ones(1, 70, dtype=torch.float32)
    bitmask = xgr.allocate_token_bitmask(1, 40)  # ceil(40 / 32) = 2 blocks -> 64 bits < 70
    assert bitmask.shape[-1] * 32 == 64
    bitmask.fill_(0)  # reject every token the bitmask covers

    with pytest.warns(UserWarning, match="left unmasked"):
        xgr.apply_token_bitmask_inplace(logits, bitmask)

    # Masking behavior is unchanged: only logits[..., :64] is masked; the tail stays finite.
    assert torch.isinf(logits[0, :64]).all()
    assert torch.isfinite(logits[0, 64:]).all()


def test_apply_token_bitmask_inplace_warns_on_undersized_bitmask_batched():
    # The check keys on the vocab dimension (shape[-1]), so batch size is irrelevant.
    logits = torch.ones(4, 70, dtype=torch.float32)
    bitmask = xgr.allocate_token_bitmask(4, 40)  # 64 bits < 70
    bitmask.fill_(0)

    with pytest.warns(UserWarning, match="left unmasked"):
        xgr.apply_token_bitmask_inplace(logits, bitmask)

    assert torch.isinf(logits[:, :64]).all()
    assert torch.isfinite(logits[:, 64:]).all()


@pytest.mark.parametrize("bitmask_vocab", (96, 64))  # wider than, and exactly covering, 64 logits
def test_apply_token_bitmask_inplace_no_warn_when_bitmask_covers_logits(bitmask_vocab: int):
    logits = torch.ones(1, 64, dtype=torch.float32)
    bitmask = xgr.allocate_token_bitmask(1, bitmask_vocab)
    assert bitmask.shape[-1] * 32 >= logits.shape[-1]  # boundary: no warning at exact equality
    bitmask.fill_(0)
    _assert_no_undersized_warning(logits, bitmask)
    assert torch.isinf(logits).all()


def test_apply_token_bitmask_inplace_no_warn_when_vocab_size_given():
    # Passing vocab_size explicitly opts into masking only that prefix; do not warn.
    logits = torch.ones(1, 70, dtype=torch.float32)
    bitmask = xgr.allocate_token_bitmask(1, 40)  # 64 bits < 70
    bitmask.fill_(0)
    _assert_no_undersized_warning(logits, bitmask, vocab_size=40)
    assert torch.isinf(logits[0, :40]).all()
    assert torch.isfinite(logits[0, 40:]).all()


if __name__ == "__main__":
    pytest.main(sys.argv)
