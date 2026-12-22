"""Request-owned constraints for vLLM's native DiffusionGemma sampler."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache, partial
from weakref import proxy

import torch

from ..._compilation import CompilationPool
from ..._device_resources import DeviceResources
from ..._formats.gemma import CHANNEL_MARKERS, MARKERS
from ...algorithm.retention import RetentionWindow
from ...compiler import GrammarCompiler
from ...contracts import ModelOutput, NativeStepResult
from ...decoder import BlockDecoder
from ...runtime import SamplingRound
from ...thinking import validate_thinking_limit
from .native_sampling import observed_step, sampler_call
from .output import TileBuffers
from .requests import (
    REQUEST_KEY,
    request_options,
    require_retention_tool,
    thinking_enabled,
    thinking_header,
)


@dataclass
class _Request:
    decoder: object
    remaining: int
    rid: str
    schema_order: bool = True
    device_final: object = None
    retention: object = None
    block_width: int = 0
    step_limit: int | None = None
    thought_rounds: int | None = 0
    committed_windows: int = 0
    emitted_windows: int = 0
    pending: object = None

    def resolve(self):
        """Publish only after successfully replaying a preempted request."""
        job, prompt, limit, emitted, width = self.pending
        decoder = job.result().new_decoder(prompt_token_ids=prompt, max_thinking_tokens=limit)
        try:
            active = replace(self, decoder=decoder, pending=None)
            active.resume(emitted, width)
            return active
        except BaseException:
            decoder.close()
            raise

    def close(self):
        self.pending = None
        if self.decoder is not None:
            self.decoder.close()

    def prepare(self, real_width, *, native=False):
        width = min(self.remaining, real_width)
        if width < 1 or self.decoder.complete:
            raise RuntimeError("a completed Gemma request was scheduled for another denoise step")
        if self.block_width == 0:
            if native:
                self.decoder.begin_native(width, width == self.remaining)
            elif self.decoder.grammar.thinking is not None and not self.decoder.in_thought:
                self.decoder.prepare_answer(width, self.remaining)
            else:
                self.decoder.prepare_block(width, require_complete=width == self.remaining)
            self.block_width = width
        elif self.block_width != width:
            raise ValueError("vLLM changed the real canvas length within a Gemma denoising block")
        return width

    def commit(self, ids, ticket=None):
        if ticket is None:
            self.decoder.commit(ids)
        else:
            ticket.apply()
        self.retention = None
        self.thought_rounds = 0
        self.remaining -= len(ids)
        self.committed_windows += 1
        self.block_width = 0

    def resume(self, emitted, width):
        """Reconstruct the cursor from tokens vLLM already emitted before preemption."""
        for start in range(0, len(emitted), width):
            part = emitted[start : start + width]
            self.decoder.replay(part)
            self.remaining -= len(part)
            self.committed_windows += 1
            self.emitted_windows += 1
        if emitted:
            self.thought_rounds = None

    def provisional_thought(self, first_possible):
        return (
            self.decoder.in_thought
            and not self.decoder.complete
            and self.remaining > 0
            and self.thought_rounds is not None
            and self.thought_rounds + 1 < min(first_possible, self.step_limit or first_possible)
        )


class _Sampler:
    def __init__(self, native, host):
        self.native = native
        self.host = host

    @cached_property
    def constrained_call(self):
        return self.host.bind_dispatch(self.native, self.host.sample_tile)

    def __call__(self, *args, **kwargs):
        if self.host.by_slot:
            return self.constrained_call(*args, **kwargs)
        return self.native(*args, **kwargs)

    @property
    def window(self):
        return self.host

    def apply_staged_writes(self):
        self.native.apply_staged_writes()
        self.host.before_prepare_inputs()

    def __getattr__(self, name):
        return getattr(self.native, name)


def _copy_draft(canvas, draft, slot, width):
    """Publication callback for the standalone custom worker."""
    draft[slot, :width].copy_(canvas[slot, :width])


class DiffusionGemmaWindowPolicy:
    """Model-side adapter. The native sampler owns the forward, RNG and its physical buffers."""

    per_request_canvas = False

    def __init__(self, tokenizer, *, width, vocab_size, discard_logprobs, sampler="fast_map"):
        self.tokenizer = tokenizer
        self.width = width
        self.vocab_size = vocab_size
        self.discard_logprobs = discard_logprobs
        self.constraint_sampler = sampler
        self.output_checks = None
        self.pending_thought = None
        self.thought_flag = None
        self.supports_retention = False
        self.allow_deferred = False
        self._in_flight = None
        self.reserved = tuple(
            dict.fromkeys(
                t
                for t in (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.unk_token_id)
                if t is not None
            )
        )
        self.by_slot = {}
        self.slots = {}
        self._device_resources = DeviceResources()
        self._pool = CompilationPool()
        self.compiler = lru_cache(maxsize=8)(partial(type(self)._make_compiler, proxy(self)))

    @cached_property
    def markers(self):
        # Plain JSON requests do not require a tokenizer with this tool protocol.
        result = {}
        for name in MARKERS + CHANNEL_MARKERS:
            ids = self.tokenizer.encode(name, add_special_tokens=False)
            if len(ids) != 1 or self.tokenizer.convert_ids_to_tokens(ids[0]) != name:
                raise ValueError(f"DiffusionGemma requires physical marker {name!r}")
            result[name] = ids[0]
        return result

    @cached_property
    def thinking_prompt(self):
        return thinking_header(self.tokenizer)

    @property
    def active(self):
        return bool(self.by_slot)

    @contextmanager
    def output_scope(self, *, allow_deferred=False):
        # Each async result keeps its own list even when a physical slot is reused.
        checks = [] if self.by_slot and self.constraint_sampler == "fast_map" else None
        previous_tile, self._in_flight = self._in_flight, None
        previous_checks, self.output_checks = self.output_checks, checks
        previous_defer, self.allow_deferred = self.allow_deferred, allow_deferred
        try:
            yield checks
        except BaseException:
            if self._in_flight is not None:
                self._in_flight.abort()
            raise
        finally:
            self._in_flight = previous_tile
            self.output_checks = previous_checks
            self.allow_deferred = previous_defer

    def before_prepare_inputs(self):
        if self.pending_thought is not None:
            self._resolve_thought()

    @staticmethod
    def validate_output(output, checks):
        from .output import attach_checks

        return attach_checks(output, checks)

    @staticmethod
    def check_sampled_output(result, req_ids, checks):
        from .output import check_sampled_output

        check_sampled_output(result, req_ids, checks)

    def _resolve_thought(self):
        request, length, scores, argmax, canvas, publish = self.pending_thought
        self.pending_thought = None
        self.thought_event.synchronize()
        if self.thought_flag.item():
            try:
                self._seal_thought(request, length, scores, argmax, canvas, publish, True)
            except BaseException:
                self.release(request.rid)
                raise
        else:
            request.thought_rounds += 1

    def _seal_thought(self, request, length, scores, argmax, canvas, publish_draft, native_scores):
        width = request.prepare(length, native=True)
        proposal = argmax[:width].long()
        tokens, tape, ticket = request.decoder.seal(
            scores[:width], proposal, self.reserved, log_softmax_on_miss=native_scores
        )
        request.commit(tape, ticket)
        if tokens is not proposal or not native_scores:
            argmax[:width].copy_(tokens)
            canvas[:width].copy_(tokens)
            publish_draft(width)

    def _make_compiler(self, order, stops):
        return GrammarCompiler.from_huggingface(
            self.tokenizer,
            vocab_size=self.vocab_size,
            stop_token_ids=stops,
            property_order=order,
            horizon=self.width,
            _device_resources=self._device_resources,
            _compilation_pool=self._pool,
        )

    def _new_request(
        self,
        data,
        *,
        max_model_len,
        schema,
        protocol="gemma",
        property_order="schema",
        allow_empty_thought_header=False,
        request_tag=None,
        enable_thinking=None,
        max_thinking_tokens=None,
    ):
        p = data.sampling_params
        if type(allow_empty_thought_header) is not bool:
            raise ValueError("allow_empty_thought_header must be a boolean")
        if p.stop or p.min_tokens:
            raise ValueError("Gemma grammar generation supports token stops and min_tokens=0")
        # Use exactly the stops vLLM will honor for this request. Other special IDs remain excluded.
        stops = set(p.stop_token_ids or ())
        if not p.ignore_eos and p.eos_token_id is not None:
            stops.add(p.eos_token_id)
        if not stops or any(type(t) is not int or not 0 <= t < self.vocab_size for t in stops):
            raise ValueError("the Gemma request requires at least one valid token stop")
        prompt = data.prompt_token_ids
        enable_thinking = thinking_enabled(
            prompt,
            enable_thinking,
            self.tokenizer.bos_token_id,
            self.thinking_prompt if enable_thinking is None else (),
        )
        thinking = "gemma" if enable_thinking else None
        validate_thinking_limit(thinking, max_thinking_tokens)
        if self.constraint_sampler == "fast_max_legal_commit":
            require_retention_tool(protocol, property_order, thinking)
            if not self.supports_retention:
                raise ValueError("This Gemma sampler cannot expose native retention proposals")
        markers = None
        if protocol == "gemma":
            keys = MARKERS + CHANNEL_MARKERS if allow_empty_thought_header else MARKERS
            markers = {s: self.markers[s] for s in keys}
            protocol = "tool_call"
        elif protocol not in ("json", "json_calls"):
            raise ValueError(f"unknown Gemma constraint protocol {protocol!r}")
        budget = max_model_len - len(prompt)
        if p.max_tokens is not None:
            budget = min(budget, p.max_tokens)
        if budget < 1:
            raise ValueError("Gemma prompt leaves no output budget")
        emitted = tuple((data.prefill_token_ids or ())[len(prompt) :])
        if len(emitted) >= budget:
            raise ValueError("Gemma resumed a request after exhausting its output budget")
        args = p.extra_args or {}
        width = self.width
        if self.per_request_canvas:
            width = args.get("diffusion_canvas_length") or width
        compiler = self.compiler(property_order, tuple(sorted(stops)))
        job = compiler.prepare_schema(
            schema, output_format=protocol, native_marker_ids=markers, thinking=thinking
        )
        request = _Request(
            None,
            budget,
            data.req_id,
            schema_order=property_order == "schema",
            pending=(job, tuple(prompt) if thinking else (), max_thinking_tokens, emitted, width),
        )
        if self.per_request_canvas:
            request.step_limit = args.get("diffusion_max_steps")
        return request if compiler.prefill_overlap else request.resolve()

    def admit(self, slot, data, max_model_len, add_native):
        params = getattr(data, "sampling_params", None)
        args = getattr(params, "extra_args", None) or {}
        if REQUEST_KEY not in args:
            return add_native(slot, data)
        if slot in self.by_slot or data.req_id in self.slots:
            raise RuntimeError("Gemma slot or request was re-admitted before removal")
        spec = request_options(args[REQUEST_KEY])
        request = self._new_request(data, max_model_len=max_model_len, **spec)
        with ExitStack() as rollback:
            rollback.callback(request.close)
            result = add_native(slot, data)
            self.by_slot[slot] = request
            self.slots[data.req_id] = slot
            rollback.pop_all()
        return result

    def release(self, rid):
        slot = self.slots.pop(rid, None)
        if slot is not None:
            request = self.by_slot.pop(slot)
            if self.pending_thought is not None and self.pending_thought[0] is request:
                self.pending_thought = None
                self.thought_event.synchronize()
            self.discard_logprobs(slot)
            request.close()

    def plan_tile(self, cpu_slots, *, first_possible=None, can_defer_thought=False, indexed=True):
        if not self.by_slot:
            return None
        slots = cpu_slots.tolist()
        active = []
        for slot in slots:
            request = self.by_slot.get(slot)
            if request is None:
                continue
            if request.pending is not None:
                # Failure leaves the slot pending until the host removes it. Retrying
                # a failed row must never silently switch it to unconstrained decoding.
                request = self.by_slot[slot] = request.resolve()
            active.append(request)
        if not active:
            return None
        retention = self.constraint_sampler == "fast_max_legal_commit"
        retiring = (
            self.output_checks is not None
            and indexed
            and len(slots) == 1
            and active[0].decoder.grammar.thinking is not None
        )
        if (retiring or retention) and all(
            req.committed_windows > req.emitted_windows or req.decoder.complete for req in active
        ):
            mode = "retire"
        elif all(req.decoder.in_thought for req in active):
            if first_possible is not None and all(
                req.committed_windows > req.emitted_windows
                or req.provisional_thought(first_possible)
                for req in active
            ):
                mode = "early_thought"
            elif (
                retiring
                and can_defer_thought
                and self.allow_deferred
                and active[0].thought_rounds is not None
            ):
                mode = "deferred_thought"
            else:
                mode = "thought"
        else:
            mode = "proposal"
        self._in_flight = _GemmaTile(self, slots, mode)
        return self._in_flight

    def _finish_tile(self, slots, mode, output, buffers):
        retention = self.constraint_sampler == "fast_max_legal_commit"
        if mode in ("retire", "early_thought"):
            for row, slot in enumerate(slots):
                request = self.by_slot.get(slot)
                if request is None:
                    continue
                if request.committed_windows > request.emitted_windows:
                    request.emitted_windows += 1
                elif mode == "retire":
                    buffers.suppress(row)
                else:
                    request.thought_rounds += 1
            return output
        if mode == "deferred_thought":
            slot = slots[0]
            if self.thought_flag is None:
                self.thought_flag = torch.empty((), dtype=torch.bool, pin_memory=True)
                self.thought_event = torch.cuda.Event()
            self.thought_flag.copy_(buffers.encoder_phase[slot], non_blocking=True)
            self.thought_event.record(torch.cuda.current_stream(buffers.encoder_phase.device))
            self.pending_thought = (
                self.by_slot[slot],
                int(buffers.cpu_lengths[0]),
                output[0],
                buffers.argmax_canvas[slot],
                buffers.canvas[slot],
                partial(buffers.publish_draft, slot),
            )
            return output
        native_thought = mode == "thought"
        if native_thought:
            scaled = scores = output
            denoise = buffers.step_tensor[buffers.decode_slots] != 0
            converged = buffers.encoder_phase[buffers.decode_slots]
            proposed = random_ids = candidates = None
        else:
            scaled, scores, proposed, random_ids, candidates, denoise, converged = output
        handled = set()
        if (
            self.output_checks is not None
            and buffers.cpu_lengths is not None
            and buffers.cpu_indices is not None
        ):
            from .output import DeviceFinalWindow

            for row, slot in enumerate(slots):
                request = self.by_slot.get(slot)
                width = int(buffers.cpu_lengths[row])
                if not DeviceFinalWindow.eligible(request, width):
                    continue
                if request.device_final is None:
                    request.prepare(width)
                    request.device_final = DeviceFinalWindow(request, width, scores.device)
                check = request.device_final.submit(
                    request, output, buffers, slot, row, width, self.reserved
                )
                self.output_checks.append(check)
                handled.add(slot)
            if all(slot in handled or slot not in self.by_slot for slot in slots):
                return scaled
        flags = torch.stack(
            (buffers.valid_canvas_len, denoise.long(), converged.flatten().long()), dim=1
        )
        if retention:
            # Native log_softmax propagates a NaN or +inf input to every entry in that row.
            # Preserve the checked solver path for invalid rows within the physical window.
            columns = torch.arange(scores.shape[1], device=scores.device)
            invalid = (
                (scores[:, :, 0].isnan() | scores[:, :, 0].isposinf())
                & (columns < buffers.valid_canvas_len[:, None])
            ).any(dim=1)
            tape = torch.where(
                converged.reshape(-1, 1),
                buffers.argmax_canvas[buffers.decode_slots],
                torch.where(candidates, proposed, -1),
            )
            flags = torch.cat((flags, invalid[:, None].long(), tape.long()), dim=1)
        self._apply(
            slots,
            flags.tolist(),
            scores,
            proposed,
            random_ids,
            candidates,
            buffers,
            native_thought,
            handled,
        )
        return scaled

    def _apply(
        self,
        slots,
        flags,
        scores,
        proposed,
        random_ids,
        candidates,
        buffers,
        native_scores,
        handled,
    ):
        sampling = SamplingRound(
            (
                "fast_map"
                if self.constraint_sampler == "fast_max_legal_commit"
                else self.constraint_sampler
            ),
            reserved_token_ids=self.reserved,
        )
        for row, (slot, status) in enumerate(zip(slots, flags)):
            length, is_denoise, is_final = status[:3]
            if slot in handled:
                continue
            request = self.by_slot.get(slot)
            if request is None:
                continue
            # The asynchronous scheduler can already have dispatched another step
            # while it is consuming the final output. Only the first emission owns it.
            if (
                request.emitted_windows
                and request.emitted_windows == request.committed_windows
                and (request.remaining == 0 or request.decoder.complete)
            ):
                if not is_denoise:
                    buffers.suppress(row)
                continue
            if not is_denoise:
                request.emitted_windows += 1
                continue
            if request.decoder.in_thought:
                # The native sampler already updated this provisional tile. Only a
                # converged physical canvas can advance the shared grammar cursor.
                if not is_final:
                    if request.thought_rounds is not None:
                        request.thought_rounds += 1
                    continue
                self._seal_thought(
                    request,
                    length,
                    scores[row],
                    buffers.argmax_canvas[slot],
                    buffers.canvas[slot],
                    partial(buffers.publish_draft, slot),
                    native_scores,
                )
                continue
            width = request.prepare(length)
            if len(status) > 3 and not status[3] and isinstance(request.decoder, BlockDecoder):
                claims = status[4 : 4 + width]
                if request.decoder.admits_native_claims(claims, self.reserved):
                    if is_final:
                        request.commit(claims)
                    continue
            if is_final:
                proposal = buffers.argmax_canvas[slot, :width].long()
                mask = torch.ones_like(proposal, dtype=torch.bool)
            else:
                proposal = proposed[row, :width]
                mask = candidates[row, :width]
            if self.constraint_sampler == "fast_max_legal_commit":
                if request.retention is None:
                    request.retention = RetentionWindow(
                        request.decoder.prepared, self.reserved, scores.device
                    )
                claims = status[4 : 4 + width]
                witness = request.retention.solve(scores[row, :width], claims)
                buffers.write(
                    request,
                    slot,
                    NativeStepResult(witness, mask),
                    None if is_final else random_ids[row, :width],
                )
                continue
            output = ModelOutput(scores[row, :width], proposal, mask, temperature_applied=True)
            sampling.submit(
                (row, slot, width, is_final),
                request.decoder,
                output,
                proposal,
                torch.zeros_like(mask),
            )

        for (row, slot, width, is_final), selected in sampling.finish():
            buffers.write(
                self.by_slot[slot], slot, selected, None if is_final else random_ids[row, :width]
            )

    def close(self):
        for rid in tuple(self.slots):
            self.release(rid)
        self._pool.close()
        self.compiler.cache_clear()
        self.thought_flag = self.pending_thought = None
        self.thought_event = None
        self._device_resources.close()


class DiffusionGemmaWindow(DiffusionGemmaWindowPolicy):

    @classmethod
    def from_sampler(cls, tokenizer, sampler, algorithm):
        # The newer host exposes both a logprobs cleanup hook and native sampling observations.
        discard = getattr(sampler, "discard_window_logprobs", None)
        if discard is not None:
            return _ObservedDiffusionGemmaWindow(tokenizer, sampler, algorithm, discard)
        return cls(tokenizer, sampler, algorithm)

    def __init__(self, tokenizer, sampler, algorithm, discard_logprobs=None):
        states = sampler.diffusion_states
        if discard_logprobs is None:
            pending = sampler._pending_logprobs

            def discard_logprobs(slot):
                pending.pop(slot, None)

        super().__init__(
            tokenizer,
            width=sampler.canvas_length,
            vocab_size=sampler.vocab_size,
            sampler=algorithm,
            discard_logprobs=discard_logprobs,
        )
        self.supports_retention = True
        self.states = states
        self.first_possible = min(states.stability_threshold, states.max_denoising_steps)
        self.copy_draft = partial(_copy_draft, states.canvas, sampler.req_states.draft_tokens)

    def plan(self, slots, batch, max_logprobs):
        return self._plan(slots, batch, wants_logprobs=max_logprobs >= 0)

    def _plan(self, slots, batch, wants_logprobs):
        return self.plan_tile(
            slots,
            first_possible=self.first_possible,
            can_defer_thought=(
                batch.num_reqs == 1 and not wants_logprobs and not batch.has_structured_output_reqs
            ),
        )

    def publish(
        self,
        plan,
        scores,
        slots,
        rows,
        lengths,
        sampled,
        counts,
        cpu_lengths,
        cpu_rows,
        *,
        width=None,
    ):
        s = self.states
        return plan.finish(
            scores,
            slots,
            rows,
            lengths,
            s.canvas if width is None else s.canvas[:, :width],
            s.argmax_canvas if width is None else s.argmax_canvas[:, :width],
            s.step,
            s.is_encoder_phase,
            sampled,
            counts,
            self.copy_draft,
            cpu_lengths,
            cpu_rows,
        )


class _ObservedDiffusionGemmaWindow(DiffusionGemmaWindow):
    per_request_canvas = True

    def plan(self, slots, batch, wants_logprobs):
        return self._plan(slots, batch, wants_logprobs)

    def publish(
        self,
        plan,
        logits,
        temperature,
        proposed,
        observation,
        slots,
        rows,
        lengths,
        sampled,
        counts,
        cpu_lengths,
        cpu_rows,
    ):
        """Use the host's sampled tokens, noise and acceptance mask for this tile."""
        states = self.states
        width = proposed.shape[1]
        output = None
        if plan.mode not in ("early_thought", "retire"):
            scaled = logits.reshape(len(plan.slots), width, -1).float()
            scaled = scaled / temperature[:, None, None].clamp_min(1e-10)
            output = scaled
            if plan.needs_proposal:
                noise, accepted = observation
                output = (
                    scaled,
                    scaled.log_softmax(-1),
                    proposed,
                    noise,
                    accepted,
                    states.step[slots] != 0,
                    states.is_encoder_phase[slots],
                )
        return super().publish(
            plan, output, slots, rows, lengths, sampled, counts, cpu_lengths, cpu_rows, width=width
        )


@dataclass
class _GemmaTile:
    policy: DiffusionGemmaWindowPolicy
    slots: list
    mode: str

    @property
    def needs_proposal(self):
        return self.mode == "proposal"

    def finish(self, output, *args, **kwargs):
        try:
            return self.policy._finish_tile(
                self.slots, self.mode, output, TileBuffers(*args, **kwargs)
            )
        except BaseException:
            self.abort()
            raise
        finally:
            self.policy._in_flight = None

    def abort(self):
        for slot in self.slots:
            req = self.policy.by_slot.get(slot)
            if req is not None:
                self.policy.release(req.rid)
        self.policy._in_flight = None


class DiffusionGemmaHost(DiffusionGemmaWindowPolicy):
    """Compatibility layer for the explicitly selected standalone custom worker."""

    def __init__(
        self,
        runner,
        tokenizer,
        step,
        *,
        compile_fn=None,
        sampler="fast_map",
        proposal_step=None,
        bind_dispatch=sampler_call,
        engine_owned=False,
    ):
        self.runner = runner
        self.state = runner.model_state
        self.native_sampler = runner.sampler
        self.engine_owned = engine_owned
        super().__init__(
            tokenizer,
            width=self.state.diffusion_states.canvas_length,
            vocab_size=self.state.diffusion_states.vocab_size,
            sampler=sampler,
            discard_logprobs=lambda slot: self.native_sampler._pending_logprobs.pop(slot, None),
        )
        self.supports_retention = proposal_step is None
        self.allow_deferred = True  # The legacy dispatch checks its own runner capabilities.
        self.native_step = step
        self.proposal_step = proposal_step
        self.bind_dispatch = bind_dispatch
        self._compile_fn = compile_fn
        self.add_native = self.state.add_request
        self.remove_native = self.state.remove_request
        if not engine_owned:
            self.wrapper = _Sampler(self.native_sampler, self)
            self.state.add_request = self.add_request
            self.state.remove_request = self.remove_request
            runner.sampler = self.wrapper

    @cached_property
    def observed(self):
        if self.proposal_step is not None:
            return self.proposal_step
        return observed_step(self.native_step, self._compile_fn)

    def add_request(self, slot, data):
        return self.admit(slot, data, self.runner.max_model_len, self.add_native)

    def remove_request(self, req_id):
        try:
            return self.remove_native(req_id)
        finally:
            self.release(req_id)

    def sample_tile(
        self,
        logits,
        decode_slots,
        decode_idx,
        all_slots,
        valid_canvas_len,
        canvas,
        argmax_canvas,
        step_tensor,
        encoder_phase,
        confident_tensor,
        sc_embeds,
        embed_weight,
        normalizer,
        history,
        history_len,
        sampled,
        num_sampled,
        draft_tokens,
        *,
        cpu_slots=None,
        cpu_lengths=None,
        cpu_indices=None,
        can_defer_thought=False,
        **kwargs,
    ):
        args = (
            logits,
            decode_slots,
            decode_idx,
            all_slots,
            valid_canvas_len,
            canvas,
            argmax_canvas,
            step_tensor,
            encoder_phase,
            confident_tensor,
            sc_embeds,
            embed_weight,
            normalizer,
            history,
            history_len,
            sampled,
            num_sampled,
            draft_tokens,
        )
        first_possible = None
        if (
            cpu_slots is not None
            and "ST" in kwargs
            and (self.engine_owned or self.proposal_step is None)
        ):
            first_possible = min(int(kwargs["ST"]), int(kwargs["max_denoising_steps"]))
        defer = (
            can_defer_thought
            and self.runner.speculator is None
            and self.runner.vllm_config.parallel_config.world_size == 1
        )
        plan = self.plan_tile(
            decode_slots if cpu_slots is None else cpu_slots,
            first_possible=first_possible,
            can_defer_thought=defer,
            indexed=cpu_indices is not None,
        )
        if plan is None:
            return self.native_step(*args, **kwargs)
        try:
            output = (self.observed if plan.needs_proposal else self.native_step)(*args, **kwargs)
        except BaseException:
            plan.abort()
            raise
        return plan.finish(
            output,
            decode_slots,
            decode_idx,
            valid_canvas_len,
            canvas,
            argmax_canvas,
            step_tensor,
            encoder_phase,
            sampled,
            num_sampled,
            partial(_copy_draft, canvas, draft_tokens),
            cpu_lengths,
            cpu_indices,
        )

    def close(self):
        if not self.engine_owned:
            self.runner.sampler = self.native_sampler
            self.state.add_request = self.add_native
            self.state.remove_request = self.remove_native
            self.wrapper = None
        super().close()
