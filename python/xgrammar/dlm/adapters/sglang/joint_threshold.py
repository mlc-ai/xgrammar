"""Request-local JSON windows for LLaDA's native JointThresholdInDel step."""

from http import HTTPStatus
from weakref import finalize, proxy

import torch
from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    GrammarStats,
    InvalidGrammarObject,
)
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_MATCHED_TOKEN

from ...compiler import GrammarCompiler
from .requests import open_decoder


def enable_json_backend(scheduler):
    manager = scheduler.grammar_manager
    if isinstance(manager.grammar_backend, JsonBackend):
        return None
    manager.grammar_backend = make_json_backend(scheduler, manager.grammar_backend)


def make_json_backend(scheduler, native_reasoner=None):
    config = scheduler.dllm_config
    model = scheduler.model_config
    stops = model.hf_eos_token_id or {scheduler.tokenizer.eos_token_id}
    compiler = GrammarCompiler.from_huggingface(
        scheduler.tokenizer,
        vocab_size=model.vocab_size,
        stop_token_ids=sorted(stops),
        mask_token_id=config.mask_id,
        control_token_ids=(config.delete_token_id, config.split_token_id),
        horizon=config.block_size,
    )
    return JsonBackend(native_reasoner, compiler, model.context_len)


class JsonBackend(BaseGrammarBackend):
    json_only = "JointThresholdInDel supports JSON Schema constraints only."

    def __init__(self, other, compiler, context_len):
        super().__init__()
        self.other = other
        self._enable_strict_thinking = bool(other and other.enable_strict_thinking)
        self.compiler = compiler
        self.context_len = context_len

    def dispatch_json(self, key_string):
        job = self.compiler.prepare_schema(key_string)
        return JsonWindow(job, self.context_len, self.compiler.stops)

    def get_cached_or_future_value(self, key, require_reasoning):
        if key[0] != "json":
            return InvalidGrammarObject(self.json_only), True
        # GrammarManager parks a host Future before prefill. Return a usable
        # request object instead, retaining the host's JSON admission checks.
        try:
            grammar = self._init_value_dispatch(key, require_reasoning)
        except (TypeError, ValueError, OverflowError, RuntimeError) as error:
            return InvalidGrammarObject(str(error)), True
        if not isinstance(grammar, InvalidGrammarObject):
            grammar.maybe_init_reasoning(require_reasoning)
        return grammar, True

    def resume_dllm_requests(self, scheduler):
        for req in scheduler.grammar_manager.get_ready_grammar_requests():
            # The original backend can have an in-flight grammar from before the first JSON request.
            if req.grammar_key and req.grammar_key[0] != "json" and not req.finished():
                req.set_finish_with_abort(self.json_only)
            scheduler._add_request_to_queue(req)

    def set_cache(self, key, value):
        backend = super() if key[0] == "json" else self.other
        if backend is not None:
            backend.set_cache(key, value)

    def init_strict_reasoning_grammar(self, reasoning):
        if self.other is not None:
            return self.other.init_strict_reasoning_grammar(reasoning)
        return super().init_strict_reasoning_grammar(reasoning)

    def reset(self):
        super().reset()
        self.compiler.clear_cache()
        if self.other is not None:
            self.other.reset()

    def close(self):
        self.executor.shutdown(wait=True)
        self.compiler.close()


class JsonWindow(BaseGrammarObject):
    def __init__(self, job, context_len, stops):
        super().__init__()
        self.job = job
        self.stops = stops
        self.context_len = context_len
        self.grammar_stats = GrammarStats(dispatch_type="json", is_cache_hit=job.cache_hit)
        self.decoder = self.owner = self.block = None

    def copy(self):
        return type(self)(self.job, self.context_len, self.stops)

    def bind_dllm_request(self, req):
        self.owner = proxy(req)

    def _open(self, algorithm, state):
        if self.block is state:
            return self.span
        start = state["prompt_len"]
        if start == algorithm.block_size:
            return slice(start, start)
        if self.decoder is None:
            self.decoder = open_decoder(self.job, self.grammar_stats)
            finalize(self, self.decoder.close)
        elif self.decoder.prepared is not None:
            # Retraction can discard an uncommitted FDFO block.
            self.decoder._clear_block()
        req = self.owner
        available = self.context_len - req.seqlen
        budget = max(0, min(req.sampling_params.max_new_tokens - len(req.output_ids), available))
        width = min(algorithm.block_size - start, budget)
        self.span = slice(start, start + width)
        self.block = state
        if width:
            self.decoder.prepare_block(
                width,
                remaining_tokens=budget,
                require_complete=available - (algorithm.block_size - start) < algorithm.block_size,
            )
        return self.span

    def project_dllm_step(self, algorithm, state, ids, logits, proposed, selected):
        from xgrammar.dlm import ModelOutput

        reserved = (algorithm.mask_id, algorithm.delete_token_id, algorithm.split_token_id)
        try:
            span = self._open(algorithm, state)
            canvas, candidates = ids[span], selected[span]
            if not canvas.numel():
                state["finished"] = True
                return proposed, selected.new_empty(0, dtype=torch.long)
            positions = candidates.nonzero(as_tuple=True)[0] + span.start
            actions = torch.where(candidates, proposed[span], canvas)
            if ((actions == reserved[1]) | (actions == reserved[2])).any():
                # Certify the native compaction, including DELETE/SPLIT's shift of the suffix.
                trial = ids.clone()
                trial[span] = actions
                compacted, _ = algorithm._apply_edit_operations(
                    trial.tolist(), ids.tolist(), state["is_orig_mask"].tolist(), span.start
                )
                claims = [-1 if t == reserved[0] else t for t in compacted[span]]
                if self.decoder.admits_native_claims(claims, reserved):
                    return proposed, positions
            elif logits.is_cuda and positions.numel():
                # The CUDA certificate treats only unselected masks as holes.
                # A selected MASK is a proposed token and must be rejected.
                holes = (canvas == reserved[0]) & ~candidates
                claims = actions.masked_fill(holes, -1).tolist()
                if self.decoder.admits_native_claims(claims, reserved):
                    # Preserve the numeric path's NaN/+inf handling. A maximum
                    # propagates either one, including on a frozen position.
                    if torch.isfinite(logits[span].amax().float()):
                        return proposed, positions
            result = self.decoder.step(
                ModelOutput(logits[span], proposed[span], candidates),
                canvas,
                (canvas != reserved[0]) & ~candidates,
                reserved_token_ids=reserved,
            )
            positions = result.accepted_mask.nonzero(as_tuple=True)[0]
            proposed[positions + span.start] = result.tokens[positions]
            return proposed, positions + span.start
        except ValueError as exc:
            state["json_error"] = str(exc)
            state["finished"] = True
            return proposed, selected.new_empty(0, dtype=torch.long)

    def seal_dllm_block(self, algorithm, state, batch, logits, row, ready):
        # A prompt-only window advances the engine KV cursor, not the JSON cursor.
        if state["prompt_len"] == algorithm.block_size or state.get("json_published"):
            return ready
        block = slice(row * algorithm.block_size, (row + 1) * algorithm.block_size)
        ids, logits = batch.input_ids[block], logits[block]
        stop = self.stops[0]
        if "json_ticket" not in state:
            try:
                if state.get("json_error"):
                    raise ValueError(state["json_error"])
                span = self._open(algorithm, state)
                final = ids.clone()
                tokens = final[span]
                if tokens.numel():
                    resolved, _, ticket = self.decoder.seal(
                        logits[span],
                        tokens,
                        (algorithm.mask_id, algorithm.delete_token_id, algorithm.split_token_id),
                    )
                    if resolved is not tokens:
                        tokens.copy_(resolved)
                else:
                    ticket = None
                    if not self.decoder.complete:
                        raise ValueError(
                            "No complete JSON value fits in the remaining token budget"
                        )
                final[span.stop :].fill_(stop)
            except ValueError as exc:
                state["json_error"] = str(exc)
                final = ids.clone()
                final[state["prompt_len"] :].fill_(stop)
                ticket = None
            state["json_ticket"] = ticket
            if not torch.equal(ids, final):
                ids.copy_(final)
                return False  # The engine must forward the corrected physical tokens before publishing.
        if not ready:
            return False
        ticket = state.pop("json_ticket")
        if state.get("json_error"):
            req = self.owner
            req.finished_len = len(req.output_ids)
            req.request_finish(
                FINISH_ABORT(state["json_error"], HTTPStatus.BAD_REQUEST, "BadRequestError")
            )
            if self.decoder is not None:
                self.decoder.close()
        elif ticket is not None:
            ticket.apply()
            if ticket.complete:
                req = self.owner
                if req.sampling_params.ignore_eos:
                    tape = ids[self.span].tolist()
                    end = next(i for i, t in enumerate(tape) if t in self.stops)
                    req.finished_len = len(req.output_ids) + end + 1
                    req.request_finish(FINISH_MATCHED_TOKEN(matched=tape[end]))
                self.decoder.close()
        self.block = None
        state["json_published"] = True
        return True
