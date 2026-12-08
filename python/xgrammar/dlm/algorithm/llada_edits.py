"""Speculative structural actions within one mutable LLaDA span. Commit follows the joint proof."""

import torch


class EditOperators:
    def __init__(self, numeric, round_):
        self.native, self.lease, self.reserved = numeric.native, numeric.lease, numeric.reserved
        self.scores = numeric._scores
        self.workspaces = numeric.workspaces
        self.proof = self.native.CertificateGraph(self.lease, 0, round_.posterior)
        self.delete_guard = None
        self.mask, self.delete, self.split = self.reserved
        self.candidate = torch.empty_like(round_.current)
        self.source_kinds = torch.empty_like(self.candidate)
        self.kinds = torch.empty_like(self.candidate)
        self.holes = torch.empty_like(round_.holes)
        self.origin = torch.empty_like(self.holes)
        self.summary = torch.empty_like(self.proof.native_packet)

    def allowed_deletions(self, canvas, requested):
        if self.delete_guard is None:
            self.delete_guard = self.workspaces.delete_guard(self.lease)
        self.source_kinds.copy_(canvas == self.mask).add_(1)
        return self.delete_guard.run(self.lease, canvas.contiguous(), self.source_kinds, requested)

    def certified_edit(self, scores, canvas, origin, actions):
        """Return a borrowed candidate and origin only when the whole edited tape can finish."""
        self.source_kinds.copy_(canvas == self.mask).add_(1)
        self.candidate.copy_(actions)
        self.kinds.copy_(actions == self.mask).add_(1)
        packet = self.proof.native_packet
        packet.fill_(1)
        packet[0].zero_()
        self.native.compact_edit(
            canvas.contiguous(),
            self.source_kinds,
            origin.contiguous(),
            self.candidate,
            self.kinds,
            self.holes,
            self.origin,
            packet,
            self.summary,
            self.mask,
            self.delete,
            self.split,
        )
        self.proof.check_tape(self.lease, self.scores(scores), self.candidate, self.holes, packet)
        if self.proof.verdict.item():
            return self.candidate, self.origin
        return None
