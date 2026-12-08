"""Publish the grouped stack window and reuse the native conditional CUDA graph."""

import torch

from ._cuda_build import load_extensions as _extensions
from .contracts import NativeStepResult, NoAcceptingPathError


def _check_status(code):
    if code in (0, -1):
        raise NoAcceptingPathError("no accepting path with finite mass")
    if code != 1:
        raise ValueError(f"invalid native score or token (status {code})")


class _FastRound:
    def __init__(
        self, lease, anchor, reserved, native, vocab_size, offsets, *, weighted_delete=False
    ):
        self.lease = lease
        self.reserved = reserved
        self.vocab_size = vocab_size
        self.source = torch.empty_like(anchor)
        horizon = anchor.shape[0]

        def vector(dtype, length=horizon):
            return torch.empty(length, device=anchor.device, dtype=dtype)

        self.invalid = vector(torch.int32)
        self.known, self.holes = vector(torch.long), vector(torch.bool)
        self.weighted = (
            native.WeightedEditContext(lease, reserved[1], True) if weighted_delete else None
        )
        if self.weighted is None:
            self.current, self.current_probability = vector(torch.long), vector(torch.float32)
            self.posterior = native.PosteriorContext(lease, True)
        else:
            self.weighted.bind(lease)
            self.current = self.weighted.current
            self.current_probability = self.weighted.current_probability
            self.posterior = self.weighted.posterior
        self.output, self.accepted = vector(torch.long), vector(torch.bool)
        self.receipt = vector(torch.long, 5 if weighted_delete else 4)
        self._publication_latch = vector(torch.long, 0)
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream(device=anchor.device)
        stream.wait_stream(torch.cuda.current_stream(anchor.device))
        # The native prepared kernel can write only its own score buffer.
        self.scratch = vector(torch.float32, 0)
        with torch.cuda.stream(stream):
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                # This source belongs to the round. Hits never enter the numeric child.
                lease.stabilize_scores(self.source, offsets, True)
                lease.capture_fixed_prepare(
                    self.source, self.scratch, self.invalid, list(reserved), strict_native=True
                )
                if self.weighted is None:
                    self.witness = lease.capture_numeric()
                    self.posterior.launch_paired(
                        lease, self.source, self.current, self.current_probability, self.invalid
                    )
                else:
                    self.witness = self.weighted.capture(lease, self.source)
            finally:
                self.graph.capture_end()
        self.proof = native.CertificateGraph(lease, self.graph.raw_cuda_graph(), self.posterior)

    def submit(self, scores, canvas, frozen, proposals, candidates, *, permit_delete=True):
        if self.weighted is not None:
            if permit_delete:
                torch.logical_not(frozen, out=self.weighted.allowed)
            else:
                self.weighted.allowed.zero_()
        self.source.copy_(scores)
        self.current.copy_(canvas)
        packet = self.proof.native_packet
        self.lease.stage_native(
            canvas,
            frozen,
            proposals,
            candidates,
            self.known,
            self.holes,
            packet,
            model_vocab_size=self.vocab_size,
        )
        self.proof.run_native(
            self.lease,
            self.source,
            self.known,
            self.holes,
            packet,
            canvas,
            frozen,
            proposals,
            candidates,
            self.invalid,
            self.output,
            self.accepted,
            self.receipt,
            self._publication_latch,
            self.posterior.values,
            self.posterior.status,
        )
        return self

    def finish(self, receipt):
        code, used_map = receipt[:2]
        _check_status(code)
        return NativeStepResult(
            self.output.clone(),
            self.accepted.clone(),
            self.witness.clone() if used_map else None,
            self.posterior.values.clone() if used_map else None,
            self.current_probability.clone() if used_map else None,
            selected_delete=len(receipt) == 5 and bool(receipt[4]),
        )

    def joint(self, scores, tokens, mask):
        if self.weighted is not None:
            # A direct MAP query returns a physical grammar tape; edit actions
            # are meaningful only inside an explicit host transaction.
            self.weighted.allowed.zero_()
        self.source.copy_(scores)
        if tokens is None:
            self.current.zero_()
            self.holes.zero_()
            mask = self.holes
        else:
            if (((tokens < 0) | (tokens >= self.vocab_size)) & mask).any():
                raise ValueError("fixed token is outside the vocabulary")
            self.current.copy_(tokens)
            # A direct conditioned solve discards the observed rows' raw logits.
            self.source.masked_fill_(mask[:, None], 0)
        if self.reserved:
            self.source[:, self.reserved] = -torch.inf
        self.lease.stage_fixed(self.current, mask.contiguous())
        self.graph.replay()
        _check_status(int(self.posterior.status.item()))
        return self.witness.clone(), self.posterior.values.clone()


def pack_canvas(prepared, width):
    """Pack the current request window on the host, independently of model logits."""
    bridge, _ = _extensions()
    graph, members = prepared.graph, prepared.memberships
    if hasattr(graph, "ranges"):
        return bridge.pack_ranges(
            graph.ranges,
            graph.terminal,
            members.tokens,
            members.owners,
            members.groups,
            graph.cells,
            graph.horizon,
            width,
            graph.edge_count,
        )
    return bridge.pack(
        graph.edges,
        graph.terminal,
        members.tokens,
        members.owners,
        members.groups,
        graph.cells,
        graph.horizon,
        width,
    )


class CudaMap:
    def __init__(self, prepared, scores, vocab_size, reserved, mask_id, resources):
        self.device, self.stream = scores.device, torch.cuda.current_stream(scores.device)
        self.reserved = reserved
        self.padding = mask_id == vocab_size
        width = vocab_size + int(self.padding)
        self.vocabulary_size = vocab_size
        self.offsets = torch.empty(scores.shape[0], dtype=torch.float32, device=self.device)
        _, self.native = _extensions()
        layout = getattr(prepared, "_cuda_layout", None)
        if layout is None:
            layout = pack_canvas(prepared, width)
        publication, workspaces = resources.for_device(self.device)
        self.workspaces = workspaces
        self.published = publication.publish(layout)
        self.lease = workspaces.acquire_native(
            self.published.capsule, self._scores(scores), mask_id, list(reserved)
        )
        self.round = None
        self.weighted_delete = False
        self.permit_delete = True
        self.edits = None

    def enable_structural(self, weighted_delete):
        if self.round is not None and self.weighted_delete != weighted_delete:
            raise RuntimeError("structural policy changed inside a prepared window")
        self.weighted_delete = weighted_delete

    def structural_ops(self, scores):
        if self.edits is None:
            from .algorithm.llada_edits import EditOperators

            self.edits = EditOperators(self, self._round(self._scores(scores)))
        return self.edits

    def ordinary_retry(self, scores, canvas, frozen, proposals, candidates):
        scores = self._scores(scores)
        op = self._round(scores).submit(
            scores, canvas, frozen, proposals, candidates, permit_delete=False
        )
        return op.finish(op.receipt.tolist())

    def _scores(self, scores):
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("reuse a CUDA block on its owning stream")
        scores = scores.float().contiguous()
        return torch.nn.functional.pad(scores, (0, 1), value=-torch.inf) if self.padding else scores

    def solve(self, scores):
        centered = self.lease.stabilize_scores(self._scores(scores), self.offsets, False)
        tokens, status = self.lease.checked_run(centered)
        _check_status(status)
        return tokens.clone()

    def _round(self, scores):
        if self.round is None:
            with torch.inference_mode(False):
                self.round = _FastRound(
                    self.lease,
                    scores,
                    self.reserved,
                    self.native,
                    self.vocabulary_size,
                    self.offsets,
                    weighted_delete=self.weighted_delete,
                )
        return self.round

    def joint(self, scores, tokens, mask):
        scores = self._scores(scores)
        return self._round(scores).joint(scores, tokens, mask)

    def submit(self, scores, canvas, frozen, proposals, candidates):
        scores = self._scores(scores)
        return self._round(scores).submit(
            scores,
            canvas.contiguous(),
            frozen.contiguous(),
            proposals.contiguous(),
            candidates.contiguous(),
            permit_delete=self.permit_delete,
        )

    def step(self, *args):
        pending = self.submit(*args)
        return pending.finish(pending.receipt.tolist())

    def close(self):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.edits = self.round = None
            self.lease.release()
            self.published = None


class _EmptyCudaMap:
    """A real stack window with no token-supported transition cannot enter the native packer."""

    def __init__(self, device, vocab_size):
        self.device = device
        self.vocab_size = vocab_size

    def solve(self, scores):
        raise NoAcceptingPathError("no token-supported transition in this window")

    def joint(self, scores, tokens, mask):
        if tokens is not None and (((tokens < 0) | (tokens >= self.vocab_size)) & mask).any():
            raise ValueError("fixed token is outside the vocabulary")
        return self.solve(scores)

    def submit(self, scores, canvas, frozen, proposals, candidates):
        self.output = torch.where(frozen, canvas, proposals)
        self.accepted = candidates & ~frozen
        quota = self.accepted.sum()
        bad_tokens = (
            (canvas < 0)
            | (canvas >= self.vocab_size)
            | (proposals < 0)
            | (proposals >= self.vocab_size)
        ).any()
        scores = scores.float()
        bad_scores = (scores.isnan() | scores.isposinf()).any()
        # Keep every receipt on device until the normal batch-wide readback.
        code = torch.where(quota == 0, 1, torch.where(bad_scores, -3, -1))
        code = torch.where(bad_tokens, -4, code)
        zero = torch.zeros_like(quota)
        self.receipt = torch.stack((code, zero, quota, zero))
        return self

    def finish(self, receipt):
        _check_status(receipt[0])
        return NativeStepResult(self.output, self.accepted)

    def step(self, *args):
        pending = self.submit(*args)
        return self.finish(pending.receipt.tolist())

    def close(self):
        pass


def cuda_map(prepared, scores, vocab_size, reserved, mask_id, resources):
    if not prepared.graph.edge_count or not len(prepared.memberships.tokens):
        return _EmptyCudaMap(scores.device, vocab_size)
    return CudaMap(prepared, scores, vocab_size, reserved, mask_id, resources)
