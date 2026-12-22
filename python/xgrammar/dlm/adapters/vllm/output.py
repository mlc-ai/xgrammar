"""Validate a final, single-window Gemma response at the host's existing output barrier."""

from dataclasses import dataclass
from functools import lru_cache

import torch

from ..._cuda import _check_status
from ...decoder import BlockDecoder


@dataclass
class TileBuffers:
    """Borrowed vLLM storage for one sampler call, independent of the projection strategy."""

    decode_slots: torch.Tensor
    decode_idx: torch.Tensor
    valid_canvas_len: torch.Tensor
    canvas: torch.Tensor
    argmax_canvas: torch.Tensor
    step_tensor: torch.Tensor
    encoder_phase: torch.Tensor
    sampled: torch.Tensor
    num_sampled: torch.Tensor
    publish_draft: object
    cpu_lengths: object
    cpu_indices: object

    def suppress(self, row):
        index = int(self.cpu_indices[row]) if self.cpu_indices is not None else self.decode_idx[row]
        self.sampled[index].zero_()
        self.num_sampled[index].zero_()

    def write(self, request, slot, result, noise):
        width = len(result.tokens)
        if noise is None:
            tokens = result.tokens
            request.commit(tokens.tolist())
            self.argmax_canvas[slot, :width].copy_(tokens)
        else:
            tokens = result.apply_to(noise)
        self.canvas[slot, :width].copy_(tokens)
        self.publish_draft(slot, width)


class DeviceFinalWindow:
    @staticmethod
    def eligible(request, width):
        # ThinkingDecoder subclasses BlockDecoder but requires its own seal/transition protocol.
        return (
            request is not None
            and request.schema_order
            and type(request.decoder) is BlockDecoder
            and request.remaining == width
            and not request.decoder.complete
        )

    def __init__(self, request, width, device):
        self.frozen = torch.zeros(width, dtype=torch.bool, device=device)
        self.sealed = torch.zeros((), dtype=torch.bool, device=device)
        self.emitted = torch.zeros_like(self.sealed)
        self.status = torch.ones((), dtype=torch.long, device=device)
        self.window = request.decoder.prepared.window
        self.local = request.decoder.cursor.local_ids
        self.stops = request.decoder.grammar.stop_token_ids

    def verify(self, ids, reserved):
        if (
            len(ids) != self.frozen.numel()
            or not any(t in self.stops for t in ids)
            or any(t not in self.local for t in ids)
        ):
            raise ValueError("incomplete final Gemma tool window")
        excluded = [self.local[t] for t in reserved if t in self.local]
        if not self.window.admits_proposal([self.local[t] for t in ids], excluded):
            raise ValueError("final Gemma tool window failed grammar replay")

    def submit(self, request, output, buffers, slot, row, width, reserved):
        _, scores, proposed, random_ids, candidates, denoise, final = output
        scores, proposed = scores[row, :width], proposed[row, :width]
        random_ids, candidates = random_ids[row, :width], candidates[row, :width]
        denoise, final = denoise[row], final[row].reshape(())
        argmax, canvas = buffers.argmax_canvas[slot, :width], buffers.canvas[slot, :width]
        sampled, count = buffers.sampled, buffers.num_sampled
        index = int(buffers.cpu_indices[row])
        active = denoise & ~self.sealed
        proposal = torch.where(final, argmax, proposed).long()
        mask = (candidates | final) & active
        backend = request.decoder._backend(scores, reserved)
        op = backend.submit(scores, proposal, self.frozen, proposal, mask)
        ok_to_emit = self.sealed & ~self.emitted & (self.status == 1)
        # A commit always follows a certified convergence decided on the previous iteration.
        code = torch.where(~denoise & ~self.sealed, -5, op.receipt[0])
        self.status.copy_(torch.where(self.status == 1, code, self.status))
        ok = self.status == 1
        updated = torch.where(op.accepted, op.output, random_ids)
        argmax.copy_(torch.where(ok & active & final, op.output, argmax))
        canvas.copy_(torch.where(ok & active, updated, canvas))
        buffers.publish_draft(slot, width)
        sampled[index] = torch.where(ok_to_emit, sampled[index], 0)
        count[index] = torch.where(ok_to_emit, count[index], 0)
        self.emitted.logical_or_(ok_to_emit & ~denoise)
        self.sealed.logical_or_(ok & active & final)
        # Store an independent status snapshot for THIS output. Later launches may
        # reuse the lease and request slot before the asynchronous result is consumed.
        host = torch.empty((), dtype=torch.long, pin_memory=True)
        host.copy_(self.status, non_blocking=True)
        return request.rid, host, self, reserved


def check_output(output, checks):
    indices = getattr(output, "req_id_to_index", None)
    if indices is None:
        indices = {rid: index for index, rid in enumerate(output.req_ids)}
    for rid, code, window, reserved in checks:
        _check_status(code.item())
        ids = output.sampled_token_ids[indices[rid]]
        if ids:
            window.verify(ids, reserved)
    return output


def attach_checks(result, checks):
    # The pinned vLLM runner records its copy event after the sampler returns.
    # Its existing get_output completes both the output and preceding status copies.
    from vllm.v1.outputs import AsyncModelRunnerOutput

    if not isinstance(result, AsyncModelRunnerOutput):
        # A synchronous host has no deferred result. Fence just the stream
        # that produced the status copies before inspecting the native output.
        torch.cuda.current_stream().synchronize()
        return check_output(result, checks)
    return _checked_class()(result, checks)


@lru_cache(maxsize=1)
def _checked_class():
    from vllm.v1.outputs import AsyncModelRunnerOutput

    class CheckedOutput(AsyncModelRunnerOutput):
        def __init__(self, result, checks):
            self.result = result
            self.checks = checks

        def get_output(self):
            return check_output(self.result.get_output(), self.checks)

        def get_kv_connector_output(self):
            return self.result.get_kv_connector_output()

    return CheckedOutput


def check_sampled_output(result, req_ids, checks):
    """Read only checked rows before returning them to the unmodified GPU runner."""
    slots = {rid: i for i, rid in enumerate(req_ids)}
    rows = [slots[rid] for rid, _, _, _ in checks]
    ids, lengths = result.sampled_token_ids, result.num_sampled
    # Both the status copies and the sampled IDs were produced on the current
    # stream. A single host read fences them, without waiting for other streams.
    if len(rows) == 1:
        r = rows[0]
        packet = torch.cat((lengths[r : r + 1, None], ids[r : r + 1]), dim=1)
    else:
        ix = torch.tensor(rows, dtype=torch.long, device=ids.device)
        packet = torch.cat((lengths.index_select(0, ix)[:, None], ids.index_select(0, ix)), dim=1)
    packet_rows = packet.cpu().tolist()
    if len(packet_rows) != len(checks):
        raise ValueError("packet rows and checks must have the same length")
    for tokens, (_, status, window, reserved) in zip(packet_rows, checks):
        _check_status(status.item())
        length = tokens[0]
        if length:
            window.verify(tokens[1 : length + 1], reserved)
