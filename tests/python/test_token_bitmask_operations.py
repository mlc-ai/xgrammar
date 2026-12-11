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
from xgrammar.testing import (
    _get_masked_tokens_from_bitmask,
    _is_single_token_bitmask,
    bitmask_to_bool_mask,
    bool_mask_to_bitmask,
)

_is_cuda_available = torch.cuda.is_available()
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


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_apply_token_bitmask_inplace(device: str):
    if device == "cuda" and not _is_cuda_available:
        pytest.skip(reason="CUDA is not installed")

    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool, device=device)
    bitmask = torch.tensor([0b1010101010], dtype=torch.int32, device=device)
    logits = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32, device=device
    )
    expected = torch.where(bool_mask, logits, neginf)

    xgr.apply_token_bitmask_inplace(logits, bitmask)
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_apply_token_bitmask_inplace_shape_stride_mismatch(device: str):
    if device == "cuda" and not _is_cuda_available:
        pytest.skip(reason="CUDA is not installed")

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


def _bitmask_buffer_size(vocab_size: int) -> int:
    return xgr.get_bitmask_shape(1, vocab_size)[-1]


def _single_token_grammar() -> Tuple[xgr.TokenizerInfo, xgr.CompiledGrammar]:
    """A grammar accepting exactly one token, so the expected mask is unambiguous."""
    tokenizer_info = xgr.TokenizerInfo(
        [f"t{i}" for i in range(40)] + ["<eos>"], stop_token_ids=[40]
    )
    compiled_grammar = xgr.GrammarCompiler(tokenizer_info).compile_grammar(
        xgr.Grammar.from_ebnf('root ::= "t0"')
    )
    return tokenizer_info, compiled_grammar


def _bitmask_allocated(batch_size: int, vocab_size: int) -> torch.Tensor:
    return xgr.allocate_token_bitmask(batch_size, vocab_size)


def _bitmask_row_sliced(batch_size: int, vocab_size: int) -> torch.Tensor:
    buffer_size = _bitmask_buffer_size(vocab_size)
    return torch.zeros(batch_size * 2, buffer_size, dtype=torch.int32)[:batch_size]


def _bitmask_strided(batch_size: int, vocab_size: int) -> torch.Tensor:
    buffer_size = _bitmask_buffer_size(vocab_size)
    return torch.zeros(batch_size * 2, buffer_size, dtype=torch.int32)[::2]


def _bitmask_col_cropped(batch_size: int, vocab_size: int) -> torch.Tensor:
    """A buffer preallocated on a padded vocab, then cropped to the real buffer size."""
    buffer_size = _bitmask_buffer_size(vocab_size)
    return torch.zeros(batch_size, buffer_size + 3, dtype=torch.int32)[:, :buffer_size]


# `allocate` and `row_slice` are contiguous and act as negative controls: they must pass
# both before and after any stride fix. `strided` and `col_cropped` have
# stride(0) != buffer_size, which is what these tests are about.
bitmask_layouts = {
    "allocate": _bitmask_allocated,
    "row_slice": _bitmask_row_sliced,
    "strided": _bitmask_strided,
    "col_cropped": _bitmask_col_cropped,
}


@pytest.mark.parametrize("layout", list(bitmask_layouts))
def test_fill_next_token_bitmask_row_addressing(layout: str):
    """fill_next_token_bitmask must write into the row the caller asked for, regardless of
    the bitmask's memory layout.

    It addresses rows as `data + index * buffer_size`, ignoring stride(0), so for a
    non-contiguous bitmask it writes outside the requested row.
    """
    tokenizer_info, compiled_grammar = _single_token_grammar()
    batch_size, index = 2, 1

    expected = xgr.allocate_token_bitmask(batch_size, tokenizer_info.vocab_size)
    xgr.GrammarMatcher(compiled_grammar).fill_next_token_bitmask(expected, index)

    bitmask = bitmask_layouts[layout](batch_size, tokenizer_info.vocab_size)
    xgr.GrammarMatcher(compiled_grammar).fill_next_token_bitmask(bitmask, index)

    torch.testing.assert_close(bitmask[index], expected[index])


@pytest.mark.parametrize("layout", list(bitmask_layouts))
def test_fill_apply_round_trip_row_addressing(layout: str):
    """fill_next_token_bitmask -> apply_token_bitmask_inplace must mask the logits row
    corresponding to the bitmask row that was filled.

    fill addresses rows by buffer_size and apply by stride(0). They agree only when the
    bitmask is contiguous; otherwise the mask is written to one row and read from another,
    leaving the victim row all -inf. Silent: nothing raises.
    """
    tokenizer_info, compiled_grammar = _single_token_grammar()
    batch_size, index = 2, 1
    vocab_size = tokenizer_info.vocab_size

    bitmask = bitmask_layouts[layout](batch_size, vocab_size)
    xgr.GrammarMatcher(compiled_grammar).fill_next_token_bitmask(bitmask, index)

    logits = torch.zeros(batch_size, vocab_size)
    xgr.apply_token_bitmask_inplace(logits, bitmask)

    # `root ::= "t0"` accepts only token 0, so exactly that logit must stay finite.
    surviving = torch.isfinite(logits[index]).nonzero().flatten().tolist()
    assert surviving == [0]


def test_fill_next_token_bitmask_rejects_strided_vocab_dim():
    """A row of the bitmask is read as one packed bitset, so a bitmask whose vocabulary
    dimension is not unit-stride must be rejected rather than silently misread."""
    tokenizer_info, compiled_grammar = _single_token_grammar()
    buffer_size = _bitmask_buffer_size(tokenizer_info.vocab_size)
    bitmask = torch.zeros(2, buffer_size * 2, dtype=torch.int32)[:, ::2]

    with pytest.raises(RuntimeError, match="contiguous along the vocabulary dimension"):
        xgr.GrammarMatcher(compiled_grammar).fill_next_token_bitmask(bitmask, 1)


def test_fill_next_token_bitmask_rejects_overlapping_rows():
    """A row spans buffer_size int32s, so a row stride smaller than that overlaps adjacent rows
    and a write would run past the buffer. Such a layout must be rejected, not silently corrupt
    memory."""
    tokenizer_info, compiled_grammar = _single_token_grammar()
    buffer_size = _bitmask_buffer_size(tokenizer_info.vocab_size)
    assert buffer_size >= 2  # otherwise there is no room for an overlapping row stride
    # Two rows with row stride 1 < buffer_size, vocab dim still unit-stride: rows overlap.
    bitmask = torch.zeros(buffer_size + 1, dtype=torch.int32).as_strided((2, buffer_size), (1, 1))

    with pytest.raises(RuntimeError, match="rows do not overlap"):
        xgr.GrammarMatcher(compiled_grammar).fill_next_token_bitmask(bitmask, 1)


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
    if impl in ["cuda", "triton", "torch_compile"] and not _is_cuda_available:
        pytest.skip(reason="CUDA is not installed")
    elif impl == "metal" and not _is_mlx_metal_available:
        pytest.skip(reason="MLX is not installed")
    elif impl == "metal" and num_parallel_threads > 1:
        pytest.skip(reason="MLX crashes under multithreading")

    kernel = get_apply_token_bitmask_kernel(impl)

    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool)
    logits = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32)
    expected = torch.where(bool_mask, logits, neginf)

    if impl in ["cuda", "triton", "torch_compile"]:
        logits_gpu = logits.to("cuda")
        bitmask = torch.tensor([0b1010101010], dtype=torch.int32).to("cuda")
        kernel(logits_gpu, bitmask)
        torch.cuda.synchronize()
        torch.testing.assert_close(logits_gpu, expected.to("cuda"))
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
    if impl in ["cuda", "triton", "torch_compile"] and not _is_cuda_available:
        pytest.skip(reason="CUDA is not installed")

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
    if impl in ["cuda", "triton", "torch_compile"]:
        logits_gpu = logits.to("cuda")
        bitmask_gpu = bitmask.to("cuda")
        indices = batch_indices.to("cuda") if stride != 1 else None
        f = lambda: kernel(logits_gpu, bitmask_gpu, indices=indices)

        torch.cuda.synchronize()
        f()
        torch.cuda.synchronize()
        torch.testing.assert_close(logits_gpu, logits_expected.to("cuda"))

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
    if impl in ["triton", "torch_compile"] and not _is_cuda_available:
        pytest.skip(reason="CUDA is not installed")

    kernel = get_apply_token_bitmask_kernel(impl)

    logits_dtype = torch.float32
    logits = torch.ones(logits_shape, dtype=logits_dtype)

    bitmask = torch.zeros(bitmask_shape, dtype=torch.int32)

    vocab_size = min(logits_shape[1], bitmask_shape[1] * 32) if vocab_size is None else vocab_size
    logits_expected = logits.clone()
    logits_expected[..., :vocab_size] = float("-inf")

    if impl in ["triton", "torch_compile"]:
        logits_gpu = logits.to("cuda")
        bitmask_gpu = bitmask.to("cuda")
        kernel(logits_gpu, bitmask_gpu, vocab_size=vocab_size)
        torch.testing.assert_close(logits_gpu, logits_expected.to("cuda"))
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
    if impl in ["cuda", "triton", "torch_compile"] and not _is_cuda_available:
        pytest.skip(reason="CUDA is not installed")

    kernel = get_apply_token_bitmask_kernel(impl)

    logits = torch.ones(logits_batch_size, vocab_size, dtype=torch.float32)
    bool_mask = torch.zeros(bitmask_batch_size, vocab_size, dtype=torch.bool)
    bitmask = bool_mask_to_bitmask(bool_mask)

    logits_expected = logits.clone()
    logits_expected[indices] = torch.masked_fill(
        logits_expected[indices], ~bool_mask[indices], float("-inf")
    )

    if impl in ["cuda", "triton", "torch_compile"]:
        logits_gpu = logits.to("cuda")
        bitmask_gpu = bitmask.to("cuda")
        kernel(logits_gpu, bitmask_gpu, indices=indices)
        torch.testing.assert_close(logits_gpu, logits_expected.to("cuda"))
    else:
        assert impl == "cpu"
        kernel(logits, bitmask, indices=indices)
        torch.testing.assert_close(logits, logits_expected)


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vocab_size", [1, 31, 33])
def test_apply_token_bitmask_inplace_cpu_ignores_padding_bits(dtype: torch.dtype, vocab_size: int):
    """The bits of the last bitmask word beyond vocab_size are padding. They reject nothing, also
    when they are zero and every token is allowed."""
    logits = torch.ones((1, 64), dtype=dtype)
    bitmask = bool_mask_to_bitmask(torch.ones((1, vocab_size), dtype=torch.bool))
    bitmask[0, -1] &= (1 << (vocab_size % 32)) - 1
    xgr.apply_token_bitmask_inplace(logits, bitmask, vocab_size=vocab_size)
    assert torch.all(logits == 1)


@pytest.mark.parametrize("vocab_size", [1, 31, 33])
def test_get_masked_tokens_from_bitmask_ignores_padding_bits(vocab_size: int):
    bitmask = bool_mask_to_bitmask(torch.ones((1, vocab_size), dtype=torch.bool))
    bitmask[0, -1] &= (1 << (vocab_size % 32)) - 1
    assert _get_masked_tokens_from_bitmask(bitmask, vocab_size) == []


if __name__ == "__main__":
    pytest.main(sys.argv)
