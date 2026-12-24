from typing import List, Optional

import torch


def _validate_and_normalize_inputs(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    vocab_size: Optional[int],
    indices: Optional[List[int]],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if bitmask.dtype != torch.int32:
        raise ValueError(f"bitmask must have dtype torch.int32, got {bitmask.dtype}")
    if logits.ndim not in (1, 2):
        raise ValueError(f"logits must be 1D or 2D, got {logits.ndim}D")
    if bitmask.ndim not in (1, 2):
        raise ValueError(f"bitmask must be 1D or 2D, got {bitmask.ndim}D")
    if logits.ndim != bitmask.ndim:
        raise ValueError(
            f"logits and bitmask must have the same number of dimensions, got {logits.ndim} and {bitmask.ndim}"
        )

    detected_vocab_size = min(logits.shape[-1], bitmask.shape[-1] * 32)
    if vocab_size is None:
        resolved_vocab_size = detected_vocab_size
    else:
        if vocab_size < 0 or vocab_size > detected_vocab_size:
            raise ValueError(
                f"vocab_size {vocab_size} out of valid range [0, {detected_vocab_size}]"
            )
        resolved_vocab_size = vocab_size

    logits_2d = logits.unsqueeze(0) if logits.ndim == 1 else logits
    bitmask_2d = bitmask.unsqueeze(0) if bitmask.ndim == 1 else bitmask

    if indices is None:
        if logits_2d.shape[0] != bitmask_2d.shape[0]:
            raise ValueError(
                f"logits batch size ({logits_2d.shape[0]}) must match bitmask batch size ({bitmask_2d.shape[0]})"
            )
    else:
        for idx in indices:
            if idx < 0 or idx >= logits_2d.shape[0] or idx >= bitmask_2d.shape[0]:
                raise ValueError(
                    f"index {idx} out of bounds for logits batch {logits_2d.shape[0]} and bitmask batch {bitmask_2d.shape[0]}"
                )

    return logits_2d, bitmask_2d, resolved_vocab_size


def apply_token_bitmask_inplace_kernel_no_indices_torch(
    logits: torch.Tensor, bitmask: torch.Tensor, vocab_size: int
) -> None:
    # logits: (batch_size, vocab_size)
    # bitmask: (batch_size, bitmask_size)
    # mask_expanded: (batch_size, 32 * bitmask_size)
    mask_expanded = torch.repeat_interleave(bitmask, 32, dim=-1)
    # bit_indices: (32 * bitmask_size,)
    bit_indices = torch.arange(32, device=logits.device, dtype=torch.int32).repeat(
        bitmask.shape[-1]
    )
    # bit_masks: (batch_size, 32 * bitmask_size)
    bit_masks = (mask_expanded >> bit_indices) & 1
    bit_masks = bit_masks[..., :vocab_size]
    logits[..., :vocab_size] = logits[..., :vocab_size].masked_fill_(
        bit_masks == 0, float("-inf")
    )


def apply_token_bitmask_inplace_kernel_indices_torch(
    logits: torch.Tensor, bitmask: torch.Tensor, vocab_size: int, indices: List[int]
) -> None:
    # logits: (batch_size, vocab_size)
    # bitmask: (batch_size, bitmask_size)
    # mask_expanded: (batch_size, 32 * bitmask_size)
    mask_expanded = torch.repeat_interleave(bitmask[indices], 32, dim=-1)
    # bit_indices: (32 * bitmask_size,)
    bit_indices = torch.arange(32, device=logits.device, dtype=torch.int32).repeat(
        bitmask.shape[-1]
    )
    bit_masks = (mask_expanded >> bit_indices) & 1
    bit_masks = bit_masks[..., :vocab_size]
    logits[indices, :vocab_size] = logits[indices, :vocab_size].masked_fill_(
        bit_masks == 0, float("-inf")
    )


def apply_token_bitmask_inplace_torch(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    vocab_size: Optional[int] = None,
    indices: Optional[List[int]] = None,
) -> None:
    logits_2d, bitmask_2d, resolved_vocab_size = _validate_and_normalize_inputs(
        logits, bitmask, vocab_size, indices
    )
    if resolved_vocab_size == 0:
        return
    if indices is None:
        apply_token_bitmask_inplace_kernel_no_indices_torch(
            logits_2d, bitmask_2d, resolved_vocab_size
        )
    else:
        if len(indices) == 0:
            return
        apply_token_bitmask_inplace_kernel_indices_torch(
            logits_2d, bitmask_2d, resolved_vocab_size, indices
        )
