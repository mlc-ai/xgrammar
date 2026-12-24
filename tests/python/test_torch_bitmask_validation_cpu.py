import sys

import pytest
import torch

from xgrammar.kernels.apply_token_bitmask_inplace_torch import apply_token_bitmask_inplace_torch
from xgrammar.kernels.apply_token_bitmask_inplace_torch_compile import (
    apply_token_bitmask_inplace_torch_compile,
)

KERNELS = [apply_token_bitmask_inplace_torch, apply_token_bitmask_inplace_torch_compile]


@pytest.mark.parametrize("kernel", KERNELS)
def test_bitmask_kernel_1d_with_indices_zero(kernel):
    if (
        kernel is apply_token_bitmask_inplace_torch_compile
        and not torch.cuda.is_available()
        and sys.platform != "linux"
    ):
        pytest.skip("torch.compile CPU inductor requires a Linux C++ toolchain")
    logits = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    bitmask = torch.tensor([0b0101], dtype=torch.int32)
    kernel(logits, bitmask, vocab_size=4, indices=[0])
    expected = torch.tensor([1.0, float("-inf"), 3.0, float("-inf")], dtype=torch.float32)
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize("kernel", KERNELS)
def test_bitmask_kernel_rejects_invalid_inputs(kernel):
    logits_2d = torch.zeros((2, 8), dtype=torch.float32)
    bitmask_2d = torch.zeros((2, 1), dtype=torch.int32)

    with pytest.raises((ValueError, AssertionError)):
        kernel(logits_2d.clone(), bitmask_2d.to(torch.int64))

    with pytest.raises((ValueError, AssertionError)):
        kernel(logits_2d.clone(), torch.zeros((3, 1), dtype=torch.int32))

    with pytest.raises((ValueError, AssertionError)):
        kernel(logits_2d.clone(), bitmask_2d, vocab_size=64)

    with pytest.raises((ValueError, AssertionError, IndexError)):
        kernel(logits_2d.clone(), bitmask_2d, indices=[-1])

    with pytest.raises((ValueError, AssertionError, IndexError)):
        kernel(logits_2d.clone(), bitmask_2d, indices=[2])

    with pytest.raises((ValueError, AssertionError)):
        kernel(torch.zeros((1, 2, 8)), torch.zeros((1, 2, 1), dtype=torch.int32))
