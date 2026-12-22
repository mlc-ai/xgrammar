"""An independent stack cursor per request and a model-batch interface."""

from __future__ import annotations

import operator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from ._impl.stack_compiler.assets import PreparedCanvas
from .algorithm import resolve_sampler, select_tokens
from .contracts import BatchStepResult
from .contracts import NoAcceptingPathError as NoAcceptingPathError
from .contracts import check_tape
from .runtime import SamplingRound


@dataclass(frozen=True)
class BlockCommit:
    """A validated tape that a host can publish after its KV update succeeds."""

    _decoder: "BlockDecoder"
    _block: PreparedCanvas | None
    _state: int
    complete: bool
    _revision: int | None = None

    def apply(self):
        if self._block is not None:
            self._block.check()
        elif (
            self._decoder.closed
            or self._decoder.prepared is not None
            or self._decoder.cursor.revision != self._revision
        ):
            raise RuntimeError("stale native canvas commit")
        return self._decoder._commit_state(self._state, self.complete)


class BlockDecoder:
    """One model-independent, transactional grammar cursor."""

    in_thought = False

    def __init__(self, grammar, cursor, *, stop_at_eos=False):
        self.grammar, self.cursor = grammar, cursor
        self.stop_at_eos = stop_at_eos
        self.prepared = self.numeric = None
        self.final = self.complete = self.closed = False

    def prepare_block(self, horizon, *, require_complete=False, remaining_tokens=None):
        """Prepare this window, reserving space to finish in a short final window."""
        if remaining_tokens is None:
            return self._prepare(horizon, require_complete)
        future = remaining_tokens - horizon
        if future < 0:
            raise ValueError("canvas exceeds remaining token budget")
        final = require_complete or future == 0
        if final or future > horizon:
            return self._prepare(horizon, final)
        # An already-accepting tool section still needs space for the host's physical stop.
        suffix = future - int(self.grammar.answer_start is not None)
        return self._prepare(horizon, False, suffix)

    def _prepare(self, horizon, require_complete, future=None):
        if self.closed or self.complete or self.prepared is not None:
            raise RuntimeError("decoder is closed, complete, or already has an open block")
        self.prepared = self.cursor.prepare_cpu(horizon, final=require_complete, future=future)
        self.final = require_complete
        return self

    def _check_scores(self, scores):
        if self.prepared is None:
            raise RuntimeError("prepare a block before solving")
        self.prepared.check()
        if scores.layout != torch.strided:
            raise TypeError("log_scores must be a dense tensor")
        if tuple(scores.shape) != (self.prepared.graph.horizon, self.grammar.vocab_size):
            raise ValueError("log_scores must have shape [horizon, vocab_size]")
        if not torch.is_floating_point(scores):
            raise TypeError("log_scores must be floating point")
        if scores.is_cuda and self.prepared.graph.horizon > 256:
            raise ValueError("the native CUDA block horizon cannot exceed 256")

    def _backend(self, scores, reserved_token_ids, fixed_tokens=None, fixed_mask=None):
        self._check_scores(scores)
        if fixed_tokens is not None or fixed_mask is not None:
            check_tape(scores, fixed_tokens, fixed_mask)
        reserved = tuple(reserved_token_ids)
        if self.numeric is not None and self.numeric.device != scores.device:
            raise ValueError("a block must be solved on the same device for its lifetime")
        if self.numeric is not None and self._reserved == reserved:
            return self.numeric
        if (
            len(reserved) > 3
            or len(set(reserved)) != len(reserved)
            or any(type(t) is not int or not 0 <= t < self.grammar.vocab_size for t in reserved)
        ):
            raise ValueError("reserved IDs must be up to three distinct vocabulary IDs")
        if scores.is_cuda:
            from ._cuda import cuda_map

            if self.numeric is not None:
                self.numeric.close()
                self.numeric = None
            self.numeric = cuda_map(
                self.prepared,
                scores,
                self.grammar.vocab_size,
                reserved,
                self.grammar._cuda_mask_id,
                self.grammar._device_resources,
            )
        elif scores.device.type == "cpu":
            from ._cpu import CpuMap

            self.numeric = CpuMap(self.prepared, self.grammar.vocab_size, reserved)
        else:
            raise ValueError("DLM score tensors must use CPU or CUDA")
        self._reserved = reserved
        return self.numeric

    def solve(self, log_scores, *, fixed_tokens=None, fixed_mask=None):
        return self.maximize(log_scores, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask)

    def maximize(self, log_scores, reserved_token_ids=(), *, fixed_tokens=None, fixed_mask=None):
        from ._cpu import CpuMap

        numeric = self._backend(log_scores, reserved_token_ids, fixed_tokens, fixed_mask)
        scores = CpuMap.condition(log_scores, fixed_tokens, fixed_mask)
        return numeric.solve(scores)

    def maximize_with_posterior(
        self, log_scores, reserved_token_ids=(), *, fixed_tokens=None, fixed_mask=None
    ):
        numeric = self._backend(log_scores, reserved_token_ids, fixed_tokens, fixed_mask)
        return numeric.joint(log_scores, fixed_tokens, fixed_mask)

    def select(self, log_scores, reserved_token_ids=(), *, algorithm="fast_map", **kwargs):
        return select_tokens(
            resolve_sampler(algorithm), self, log_scores, reserved_token_ids, **kwargs
        )

    def step(
        self,
        output,
        canvas,
        frozen_mask,
        *,
        algorithm="fast_map",
        reserved_token_ids=(),
        generator=None,
    ):
        """Apply one native denoising round. Commit a full block when the model finishes it."""
        sampling = SamplingRound(
            algorithm, reserved_token_ids=reserved_token_ids, generator=generator
        )
        sampling.submit(0, self, output, canvas, frozen_mask)
        return sampling.finish()[0][1]

    def admits_native_claims(self, proposals, reserved):
        """Check the host's retained positions against the current window; -1 consumes any legal token."""
        prepared = self.prepared
        prepared.check()
        local = self.cursor.local_ids
        tokens = [local.get(t, -2) if t >= 0 else -1 for t in proposals]
        if -2 in tokens:
            return False
        if all(t == -1 for t in tokens):
            return True
        return prepared.window.admits_proposal(tokens, [local[t] for t in reserved if t in local])

    @staticmethod
    def _proposal(scores, proposal):
        if proposal.shape != scores.shape[:1] or proposal.device != scores.device:
            raise ValueError("proposal must match the score horizon and device")
        if proposal.dtype not in (torch.int32, torch.int64):
            raise TypeError("proposal must contain int32 or int64 token IDs")
        return proposal.long()

    def seal(self, scores, proposal, reserved=(), *, mask_token_id=None, log_softmax_on_miss=False):
        """Return (resolved tensor, physical tape, commit ticket) without advancing state.

        With a mask ID, unmasked positions are fixed. Without a mask ID, a
        complete invalid draft can be replaced by the highest scoring legal tape.
        Indexed tool calls need one physical stop in the final window.
        """
        if self.prepared is None:
            raise RuntimeError("prepare a block before sealing")
        self._check_scores(scores)
        proposal = self._proposal(scores, proposal)
        tape = proposal.tolist()
        fixed = None
        if (
            self.final
            and self.grammar.answer_start is not None
            and self.grammar.stop_token_ids[0] not in tape
        ):
            proposal = proposal.clone()
            proposal[-1] = self.grammar.stop_token_ids[0]
            fixed = torch.zeros_like(proposal, dtype=torch.bool)
            fixed[-1] = True
        elif mask_token_id is not None and mask_token_id in tape:
            fixed = proposal != mask_token_id
        else:
            try:
                if any(t in reserved for t in tape):
                    raise ValueError("a reserved token cannot be committed")
                return proposal, tape, self.preview_commit(tape)
            except ValueError:
                if mask_token_id is not None:
                    raise
        if log_softmax_on_miss:
            scores = scores.log_softmax(dim=-1)
        tokens = self.maximize(
            scores, reserved, fixed_tokens=proposal if fixed is not None else None, fixed_mask=fixed
        )
        tape = tokens.tolist()
        return tokens, tape, self.preview_commit(tape)

    def replay(self, token_ids):
        """Restore one already-emitted block after preemption, without planning it again."""
        if self.closed or self.complete or self.prepared is not None:
            raise RuntimeError("cannot replay into a closed, complete or active decoder")
        self.cursor._check_window(len(token_ids), False)
        return self._commit_state(*self._replay_tokens(token_ids, len(token_ids), False))

    def _replay(self, tape):
        if self.prepared is None:
            raise RuntimeError("prepare a block before committing")
        self.prepared.check()
        return self._replay_tokens(tape, self.prepared.graph.horizon, self.final)

    def _replay_tokens(self, tape, horizon, final):
        tokens = tuple(map(operator.index, tape))
        if len(tokens) != horizon:
            raise ValueError("commit must cover the whole prepared block")
        stops = self.grammar.stop_token_ids
        if self.stop_at_eos:
            # The host owns a physical diffusion window. Only its logical prefix advances the grammar.
            end = next((i for i, token in enumerate(tokens, 1) if token in stops), None)
            state = self.cursor.preview(tokens[:end])
            ended = end is not None
        else:
            state = self.cursor.preview(tokens)
            ended = any(t in stops for t in tokens)
        if final and not ended and self.grammar.answer_start is not None:
            pad = self.cursor.local_ids[self.grammar.stop_token_ids[0]]
            ended = bool(self.cursor.replay(state, (pad,)))
        if final and not ended:
            raise ValueError("a final block requires an admitted stop token")
        return state, ended

    def _clear_block(self):
        if self.numeric is not None and self.numeric.device.type == "cuda":
            self.numeric.close()
        self.numeric = None
        if self.prepared is not None:
            self.prepared.close()
            self.prepared = None

    def _commit_state(self, state, ended):
        self._clear_block()
        self.cursor.state = state
        self.cursor.revision += 1
        self.complete = ended
        return ended

    def commit(self, token_ids):
        return self._commit_state(*self._replay(token_ids))

    def preview_commit(self, token_ids):
        """Validate without advancing the cursor. The ticket belongs to this exact open block."""
        state, complete = self._replay(token_ids)
        return BlockCommit(self, self.prepared, state, complete)

    def close(self):
        if self.closed:
            return
        self._clear_block()
        self.cursor.close()
        self.closed = True


class BatchDecoder:
    """Accept a single model forward [B,H,V], with a private stack for each row."""

    def __init__(self, grammars, *, workers=8):
        if type(workers) is not int or workers < 1:
            raise ValueError("a batch requires grammars and at least one preparation worker")
        self.rows = []
        try:
            for grammar in grammars:
                self.rows.append(grammar.new_decoder())
        except BaseException:
            for row in self.rows:
                row.close()
            raise
        if not self.rows:
            raise ValueError("a batch requires at least one grammar")
        self._workers = workers
        self._pool = None
        self._round = ()

    @property
    def active_indices(self):
        return tuple(i for i, row in enumerate(self.rows) if not row.complete and not row.closed)

    def prepare_block(self, horizon, *, require_complete=False):
        active = tuple(self.rows[i] for i in self.active_indices)
        flags = (
            [require_complete] * len(active)
            if isinstance(require_complete, bool)
            else list(require_complete)
        )
        if not active or len(flags) != len(active):
            raise ValueError("one final flag per live row is required")
        if self._round or any(d.prepared is not None for d in active):
            raise RuntimeError("a batch block is already open")
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=min(self._workers, len(active)))
        futures = []
        try:
            for decoder, final in zip(active, flags):
                futures.append(
                    self._pool.submit(decoder.prepare_block, horizon, require_complete=final)
                )
            for future in futures:
                future.result()
        except BaseException:
            from concurrent.futures import wait

            wait(futures)
            for d in active:
                d._clear_block()
            raise
        self._round = active
        return self

    def solve(self, log_scores, *, fixed_tokens=None, fixed_mask=None):
        if log_scores.ndim != 3 or not self._round or log_scores.shape[0] != len(self._round):
            raise ValueError("log_scores must have shape [batch, horizon, vocab_size]")
        for value in (fixed_tokens, fixed_mask):
            if value is not None and value.shape != log_scores.shape[:2]:
                raise ValueError("fixed token and mask tensors must have shape [batch, horizon]")
        return torch.stack(
            [
                row.solve(
                    log_scores[i],
                    fixed_tokens=None if fixed_tokens is None else fixed_tokens[i],
                    fixed_mask=None if fixed_mask is None else fixed_mask[i],
                )
                for i, row in enumerate(self._round)
            ]
        )

    def step(
        self,
        output,
        canvas,
        frozen_mask,
        *,
        algorithm="fast_map",
        reserved_token_ids=(),
        generator=None,
    ):
        """Accept model scores [B,H,V] and native proposal/acceptance tensors [B,H]."""
        sampling = SamplingRound(
            algorithm, reserved_token_ids=reserved_token_ids, generator=generator
        )
        sampling.submit_batch(self._round, output, canvas, frozen_mask)
        rows = [result for _, result in sampling.finish()]
        return BatchStepResult(
            torch.stack([row.tokens for row in rows]),
            torch.stack([row.accepted_mask for row in rows]),
            tuple(row.witness for row in rows),
            tuple(rows),
        )

    def commit(self, token_ids):
        if not self._round or len(token_ids) != len(self._round):
            raise ValueError("one full tape per batch row is required")
        tapes = token_ids.tolist() if torch.is_tensor(token_ids) else token_ids
        commits = [row.preview_commit(tape) for row, tape in zip(self._round, tapes)]
        result = [commit.apply() for commit in commits]
        self._round = ()
        return result

    def close(self):
        self._round = ()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        for row in self.rows:
            row.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
