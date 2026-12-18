"""MLX kernel for applying token bitmasks."""

import itertools
from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _packed_bitmask_kernel():
    return mx.fast.metal_kernel(
        name="xgrammar_packed_bitmask",
        input_names=["mask", "scores"],
        output_names=["out"],
        source="""
            const uint token = thread_position_in_grid.x;
            const size_t row = thread_position_in_grid.y;
            const uint word = uint(mask[row * mask_shape[1] + token / 32]);
            const size_t i = row * scores_shape[1] + token;
            // Match the lookup path's addition even for non-finite scores.
            out[i] = scores[i] + ((word & (1u << (token % 32))) ? T(0) : T(-INFINITY));
        """,
    )


@mx.compile
def apply_token_bitmask_mlx(bitmask: mx.array, logits: mx.array, vocab_size: int):
    """Apply a token bitmask to logits using MLX for Metal GPUs.

    Args:
        bitmask: A tensor of shape (batch_size, (vocab_size + 31) // 32) containing
            the bitmask. Each bit in the bitmask determines whether the corresponding
            token is allowed (1) or not (0).
        logits: A tensor of shape (batch_size, vocab_size) containing the logits.

    Returns:
        The logits with -inf for tokens that are not allowed.
    """
    # Decide at trace time. For small batches the compiled lookup is competitive.
    if (
        logits.ndim == 2
        and logits.shape[0] >= 8
        and logits.size >= 1 << 20
        and logits.shape[1] == vocab_size
        and bitmask.shape == (logits.shape[0], (vocab_size + 31) // 32)
        and bitmask.dtype == mx.int32
        and logits.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        return _packed_bitmask_kernel()(
            inputs=[bitmask, logits],
            template=[("T", logits.dtype)],
            grid=(vocab_size, logits.shape[0], 1),
            threadgroup=(256, 1, 1),
            output_shapes=[logits.shape],
            output_dtypes=[logits.dtype],
        )[0]

    bitmap = mx.array(
        [l[::-1] for l in itertools.product(*[[float("-inf"), 0]] * 8)], dtype=logits.dtype
    )
    bitmask = bitmask.view(mx.uint8)
    return logits[..., :vocab_size] + bitmap[bitmask].flatten(-2)[..., :vocab_size]
