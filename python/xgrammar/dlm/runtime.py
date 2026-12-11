"""One sampling round shared by model hosts and the standalone decoders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from .algorithm import Sampler, StepSampler, bind_step
from .contracts import ModelOutput, NativeStepResult, NoAcceptingPathError

if TYPE_CHECKING:
    from .decoder import BlockDecoder


class SamplingRound:
    """Submit model proposals from one forward and finish them in submission order.

    Keys belong to the host. Each decoder has its own grammar, horizon and parser
    state. CPU samplers return a NativeStepResult immediately. A CUDA sampler can
    return an operation with a device receipt and finish(receipt) instead.
    on_no_path(key, error) can retire an individual request. Other errors propagate.
    """

    def __init__(
        self,
        algorithm: str | Sampler | StepSampler = "fast_map",
        *,
        reserved_token_ids=(),
        generator=None,
        on_no_path=None,
    ):
        self._step = bind_step(algorithm)
        self._reserved = tuple(reserved_token_ids)
        self._generator = generator
        self._on_no_path = on_no_path
        self._rows = []
        self._pending = {}
        self._device = None

    def submit(
        self,
        key,
        decoder: "BlockDecoder",
        output: ModelOutput,
        canvas: torch.Tensor,
        frozen_mask: torch.Tensor,
    ):
        """Add a host row, including a short tail or a selected physical slot."""
        output.check_tapes(canvas, frozen_mask)
        self._submit(key, decoder, output, canvas, frozen_mask)

    def submit_batch(
        self,
        decoders: Sequence["BlockDecoder"],
        output: ModelOutput,
        canvas: torch.Tensor,
        frozen_mask: torch.Tensor,
    ):
        """Add a dense [B,H,V] forward. Keys are positions in the model batch."""
        scores = output.log_scores
        if not decoders or scores.ndim != 3 or scores.shape[0] != len(decoders):
            raise ValueError("one score row per prepared request is required")
        output.check_tapes(canvas, frozen_mask)
        for index, decoder in enumerate(decoders):
            self._submit(index, decoder, output.row(index), canvas[index], frozen_mask[index])

    def _submit(self, key, decoder, output, canvas, frozen_mask):
        # A decoder reuses its CUDA result buffers. Resolve the old borrow before
        # issuing another operation on that decoder or collecting a different device.
        device = output.log_scores.device
        if self._pending and (device != self._device or decoder in self._pending):
            self._collect()
        try:
            result = self._step(
                decoder, output, canvas, frozen_mask, self._reserved, self._generator
            )
        except NoAcceptingPathError as error:
            self._reject(key, error)
            return
        if isinstance(result, NativeStepResult):
            self._rows.append((key, result))
        else:
            self._device = device
            self._pending[decoder] = len(self._rows), key, result
            self._rows.append(None)

    def _reject(self, key, error):
        if self._on_no_path is None:
            raise error
        self._on_no_path(key, error)

    def _collect(self):
        if not self._pending:
            return
        pending = self._pending.values()
        self._pending = {}
        packets = [op.receipt for _, _, op in pending]
        if len(packets) == 1:
            receipts = [packets[0].tolist()]
        elif all(packet.shape == packets[0].shape for packet in packets[1:]):
            receipts = torch.stack(packets).tolist()
        else:
            # One device readback also handles mixed samplers or structural policies.
            values = iter(torch.cat(packets).tolist())
            receipts = [[next(values) for _ in range(packet.numel())] for packet in packets]
        for (index, key, op), receipt in zip(pending, receipts):
            try:
                self._rows[index] = key, op.finish(receipt)
            except NoAcceptingPathError as error:
                self._reject(key, error)

    def finish(self):
        """Return owned (key, result) pairs, with one readback per group of independent CUDA rows."""
        try:
            self._collect()
            return [row for row in self._rows if row is not None]
        finally:
            self._rows.clear()
