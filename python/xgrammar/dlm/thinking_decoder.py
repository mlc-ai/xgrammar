"""Request-local reasoning state. Native denoising is provisional until the tape is checked."""

from dataclasses import dataclass

import torch

from .contracts import NoAcceptingPathError
from .decoder import BlockCommit, BlockDecoder


@dataclass(frozen=True)
class _ThinkingCommit:
    block: BlockCommit
    before_close: int
    closed_channel: bool

    @property
    def complete(self):
        return self.block.complete

    def apply(self):
        ended = self.block.apply()
        decoder = self.block._decoder
        decoder._native_width = 0
        decoder.thinking_used += self.before_close
        decoder.opened = True
        decoder.in_thought = not self.closed_channel
        return ended


class ThinkingDecoder(BlockDecoder):
    def __init__(self, grammar, cursor, prompt, limit, *, stop_at_eos=False):
        super().__init__(grammar, cursor, stop_at_eos=stop_at_eos)
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("max_thinking_tokens must be a nonnegative integer")
        self.end_markers = {grammar.thinking.close_id}
        if grammar.implicit_tool_end is not None:
            self.end_markers.add(grammar.implicit_tool_end)
        self.thinking_limit = limit
        self.thinking_used = 0
        self._native_width = 0
        self._answer_started = False
        self.in_thought = True
        self.opened = False
        self.prime(prompt)

    def prime(self, prompt):
        prefix = self.grammar.thinking.prompt_prefix(prompt)
        if prefix:
            self.cursor.advance(prefix)
            self.opened = True

    def begin_native(self, width, final):
        if self.prepared is not None or self._native_width or self.complete:
            raise RuntimeError("a native thinking block is already active or complete")
        self.cursor._check_window(width, final)
        self._native_width, self.final = width, final

    def prepare_block(self, horizon, *, require_complete=False, remaining_tokens=None):
        if self._native_width:
            raise RuntimeError("the native thinking canvas is already open")
        return super().prepare_block(
            horizon, require_complete=require_complete, remaining_tokens=remaining_tokens
        )

    def prepare_answer(self, width, remaining):
        # The common case finishes in the transition canvas or the very next one.
        # A longer answer needs its completion cost when the output budget gets tight.
        future = remaining - width
        if future < 0:
            raise ValueError("answer canvas exceeds the remaining token budget")
        window = self._prepare(
            width,
            future == 0,
            future if future and (self._answer_started or future <= width) else None,
        )
        self._answer_started = True
        return window

    def _end(self, tape):
        return next((i for i, token in enumerate(tape) if token in self.end_markers), len(tape))

    def preview_commit(self, token_ids):
        if not self.in_thought:
            return super().preview_commit(token_ids)
        tape = tuple(token_ids)
        index = self._end(tape)
        if self.thinking_limit is not None and self.thinking_used + index > self.thinking_limit:
            raise ValueError("thinking token budget exhausted before the physical closing marker")
        if self._native_width:
            state, complete = self._replay_tokens(tape, self._native_width, self.final)
            checked = BlockCommit(self, None, state, complete, self.cursor.revision)
        else:
            checked = super().preview_commit(tape)
        return _ThinkingCommit(checked, index, index < len(tape))

    def commit(self, token_ids):
        return self.preview_commit(token_ids).apply()

    def replay(self, token_ids):
        if not self.in_thought:
            result = super().replay(token_ids)
            self._answer_started = True
            return result
        self.begin_native(len(token_ids), False)
        try:
            return self.commit(token_ids)
        finally:
            self._native_width = 0

    def seal(self, scores, proposal, reserved=(), *, mask_token_id=None, log_softmax_on_miss=False):
        """Accept a legal native canvas unchanged. Repair only at the publication boundary."""
        if not self.in_thought:
            return super().seal(
                scores,
                proposal,
                reserved,
                mask_token_id=mask_token_id,
                log_softmax_on_miss=log_softmax_on_miss,
            )
        proposal = self._proposal(scores, proposal)
        tape = proposal.tolist()
        try:
            ticket = self.preview_commit(tape)
            if not any(t in reserved for t in tape):
                if ticket.complete or (
                    self.grammar._stack.cached_head is not None
                    and self.cursor.productive(ticket.block._state)
                ):
                    return proposal, tape, ticket
        except ValueError:
            pass  # The native draft may contain MASK, an early stop, or an invalid answer.

        if log_softmax_on_miss:
            scores = scores.log_softmax(dim=-1)
        if self._native_width:
            super().prepare_block(self._native_width, require_complete=self.final)
            self._native_width = 0
        # If the native prefix closed a legal channel, keep its text on repair.
        # A token deadline is request state, so increasing the limit costs no grammar states.
        close = self.grammar.thinking.close_id
        limit = None if self.thinking_limit is None else self.thinking_limit - self.thinking_used
        index = self._end(tape)
        fixed = torch.zeros_like(proposal, dtype=torch.bool)
        # An early native EOS or physical Kimi tool section is a model
        # signal to leave reasoning. Preserve the required explicit close.
        boundary = set(self.grammar.stop_token_ids)
        if self.grammar.answer_start is not None:
            boundary.add(self.grammar.answer_start)
        if index == len(tape) and self.opened:
            signal = next((i for i, t in enumerate(tape) if t in boundary), None)
            if signal is not None:
                limit = signal if limit is None else min(signal, limit)
        force = limit is not None and limit < len(tape)
        preserve = index < len(tape) and (not force or index <= limit)
        if preserve:
            try:
                self.cursor.preview(tape[: index + 1])
            except ValueError:
                preserve = False
        if preserve:
            fixed[: index + 1] = True
        elif force:
            proposal = proposal.clone()
            proposal[limit] = close
            fixed[limit] = True
        if preserve or force:
            try:
                repaired = self.maximize(scores, reserved, fixed_tokens=proposal, fixed_mask=fixed)
            except NoAcceptingPathError:
                repaired = None
        else:
            repaired = None
        if repaired is None:
            # Explicit close cannot recur inside the answer. The implicit tool
            # opener can recur, so it remains available to the answer grammar.
            if force:
                scores = scores.clone()
                scores[limit + 1 :, close] = -torch.inf
            repaired = self.maximize(scores, reserved)
            tape = repaired.tolist()
            if force and self._end(tape) > limit:
                # On a continuing window MAP can remain in free text. Find a
                # feasible forced close; this exceptional path is bounded by H.
                repaired = None
                for pos in range(limit, -1, -1):
                    fixed.zero_()
                    fixed[pos] = True
                    proposal = proposal.clone() if pos == limit else proposal
                    proposal[pos] = close
                    try:
                        repaired = self.maximize(
                            scores, reserved, fixed_tokens=proposal, fixed_mask=fixed
                        )
                        break
                    except NoAcceptingPathError:
                        continue
                if repaired is None:
                    raise NoAcceptingPathError(
                        "no accepting channel close within the thinking budget"
                    )
        tape = repaired.tolist()
        return repaired, tape, self.preview_commit(tape)
