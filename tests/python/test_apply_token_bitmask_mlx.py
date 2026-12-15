"""Compare the MLX mask against independently unpacked bits."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from xgrammar.kernels.apply_token_bitmask_mlx import apply_token_bitmask_mlx  # noqa: E402


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("batch,vocab", [(1, 257), (4, 128256), (8, 131072), (16, 65537)])
def test_apply_token_bitmask_mlx(dtype, batch, vocab):
    rng = np.random.default_rng(42)
    words = rng.integers(-(2**31), 2**31, (batch, (vocab + 31) // 32), dtype=np.int32)
    words[:, 0] = -(2**31)  # Only token 31 is allowed in the first word.
    scores = rng.standard_normal((batch, vocab), dtype=np.float32)
    scores[:, :3] = [np.inf, -np.inf, np.nan]
    logits = mx.array(scores, dtype=dtype)
    allowed = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")[:, :vocab]
    with np.errstate(invalid="ignore"):
        expected = np.asarray(logits.astype(mx.float32)) + np.where(allowed, 0.0, -np.inf)
    actual = apply_token_bitmask_mlx(mx.array(words), logits, vocab)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)), expected)
