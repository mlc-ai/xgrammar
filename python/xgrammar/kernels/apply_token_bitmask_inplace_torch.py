from typing import List, Optional

import torch


def _masked_tokens(bitmask: torch.Tensor, vocab_size: int) -> torch.Tensor:
    # Broadcast 32 selectors over packed words instead of repeating each word 32 times.
    selectors = 1 << torch.arange(32, device=bitmask.device, dtype=torch.int32)
    bits = bitmask[..., : (vocab_size + 31) // 32].unsqueeze(-1) & selectors
    return bits.flatten(-2)[..., :vocab_size] == 0


def apply_token_bitmask_inplace_kernel_no_indices_torch(
    logits: torch.Tensor, bitmask: torch.Tensor, vocab_size: int
) -> None:
    logits[..., :vocab_size].masked_fill_(_masked_tokens(bitmask, vocab_size), float("-inf"))


def apply_token_bitmask_inplace_kernel_indices_torch(
    logits: torch.Tensor, bitmask: torch.Tensor, vocab_size: int, indices: List[int]
) -> None:
    masked = _masked_tokens(bitmask[indices], vocab_size)
    logits[indices, :vocab_size] = logits[indices, :vocab_size].masked_fill_(masked, float("-inf"))


def apply_token_bitmask_inplace_torch(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    vocab_size: Optional[int] = None,
    indices: Optional[List[int]] = None,
) -> None:
    vocab_size = min(logits.shape[-1], bitmask.shape[-1] * 32) if vocab_size is None else vocab_size
    if indices is None:
        apply_token_bitmask_inplace_kernel_no_indices_torch(logits, bitmask, vocab_size)
    else:
        apply_token_bitmask_inplace_kernel_indices_torch(logits, bitmask, vocab_size, indices)
