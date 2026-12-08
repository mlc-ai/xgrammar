"""Model-specific window operations loaded by an explicitly enabled SGLang DLM engine."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager

import torch

from ...contracts import ModelOutput, NoAcceptingPathError
from ...runtime import SamplingRound
from .active_rows import ActiveRows
from .publication import CanvasPublication


class _WindowGrammar:
    """A grammar handle owned by the diffusion window adapter."""


def _canvas_positions(batch, block_size):
    """The fork puts the current canvas at the end of each request's extend."""
    lengths = getattr(batch, "extend_seq_lens_cpu", None)
    if lengths is None:
        lengths = [block_size] * batch.batch_size
    if len(lengths) != batch.batch_size or sum(lengths) != batch.input_ids.numel():
        raise ValueError("decode token lengths do not describe the physical batch")
    if all(n == block_size for n in lengths):
        return None
    if any(n < block_size for n in lengths):
        raise ValueError("constrained decode needs one complete physical canvas per request")
    ends = torch.tensor(lengths, device=batch.input_ids.device).cumsum(0)
    return ends[:, None] + torch.arange(-block_size, 0, device=ends.device)


def _prompt_tails(batch, ids, mask_id):
    tails = getattr(batch, "dllm_block_prompt_tail_lens", None)
    if tails is None:
        return (ids != mask_id).sum(dim=1).tolist()
    extends = getattr(batch, "extend_seq_lens_cpu", None)
    return [
        0 if extends is not None and extends[i] > ids.shape[1] else int(t)
        for i, t in enumerate(tails)
    ]


class _Row:
    def prepare(self, final, budget, pack_cuda):
        self.handle.prepare(self.width, final, budget)
        self.native_thought = bool(
            getattr(self.decoder, "in_thought", False) and self.decoder.opened
        )
        if pack_cuda is not None and not self.native_thought:
            grammar = self.decoder.grammar
            window = self.decoder.prepared
            if window.graph.edge_count and len(window.memberships.tokens):
                width = grammar.vocab_size + int(grammar._cuda_mask_id == grammar.vocab_size)
                window._cuda_layout = pack_cuda(window, width)

    def __init__(self, handle, tail, width, greedy=False):
        self.handle, self.tail, self.width = handle, tail, width
        self.future = None
        self.edit_backend = self.pending_edit = self.fallback_inputs = None
        self.native_thought = False
        self.greedy = greedy
        self.cpu_ids = None

    @property
    def decoder(self):
        return self.handle.decoder if self.handle is not None else None

    @property
    def span(self):
        return slice(self.tail, self.tail + self.width)


def _window_packet(batch_size, width, device, leader, broadcast, share_rng):
    shape = (batch_size, width + 2)
    if not share_rng:
        return torch.empty(shape, device=device, dtype=torch.long), broadcast

    # Only the TP leader samples constrained rows. Publish the advanced native RNG
    # state in the same collective as its token decisions before peers sample again.
    rng = (
        torch.cuda.default_generators[device.index]
        if device.type == "cuda"
        else torch.default_generator
    )
    state_bytes = rng.get_state().numel()
    wire_bytes = batch_size * (width + 2) * 8  # int64 tokens and status
    packet = torch.empty(wire_bytes + state_bytes, device=device, dtype=torch.uint8)
    wire = packet[:wire_bytes].view(torch.int64).view(shape)
    state = packet[wire_bytes:]

    def publish(_wire):
        if leader:
            state.copy_(rng.get_state())
        broadcast(packet)
        if not leader:
            rng.set_state(state.cpu())

    return wire, publish


class LLaDAWindow(CanvasPublication):
    """One open grammar window. The engine supplies proposals and publishes the selected tape."""

    def __init__(self, algorithm, leader, broadcast, active, batch, ids, rows, requests, positions):
        self.algorithm = algorithm
        self.batch, self.ids, self.rows = batch, ids, rows
        self.requests, self.positions = requests, positions
        self.leader = leader
        b, h = ids.shape
        self.active = active
        self.finished = [row.width == 0 for row in rows]
        self.failed = [False] * b
        self.seen = [set() for _ in rows]
        self.history = [{} for _ in rows]
        self.post_edits = [0] * b
        self.original = ids == algorithm.mask_id
        self.prompt = torch.zeros_like(self.original)
        for i, row in enumerate(rows):
            self.prompt[i, : row.tail].fill_(True)
            self.prompt[i, row.tail + row.width :].fill_(True)
        self.maps = torch.full_like(ids.reshape(-1), -1) if batch.return_step_maps else None
        self.previous = ids.reshape(-1).clone() if self.maps is not None else None
        self.native_rows = tuple(i for i, row in enumerate(rows) if row.handle is None)
        self.native_step = None
        if self.native_rows:
            self.native_step = algorithm._native_row_step(
                batch,
                ids.device,
                ~self.original,
                list(self.original.unbind()),
                self.maps,
                self.previous,
            )
        share_rng = broadcast is not None and (
            algorithm.constraint_sampler != "fast_map"
            or not requests
            or any(
                row.handle is not None and req.sampling_params.temperature != 0
                for row, req in zip(rows, requests)
            )
        )
        self.wire, self.broadcast = _window_packet(b, h, ids.device, leader, broadcast, share_rng)
        self.reuse_logits = (
            b == 1
            and self.active.enabled
            and not batch.return_step_maps
            and algorithm.constraint_sampler == "fast_map"
        )
        self.host_tape = [] if self.leader and b == 1 and rows[0].greedy else None
        if self.host_tape is not None:
            rows[0].cpu_ids = ids[0].tolist()
        self.commits = []
        self.changed = False

    def decide(self, iteration, logits, native_proposal):
        """Certify the host proposal. A restricted DELETE can request a fresh greedy trial."""
        ids, rows, requests = self.ids, self.rows, self.requests
        finished, wire, original = self.finished, self.wire, self.original
        post_edits, seen = self.post_edits, self.seen
        h = ids.shape[1]
        algorithm = self.algorithm
        wire[:, :h].copy_(ids)
        wire[:, -2:].zero_()

        def reject(index, error):
            wire[index, -2].fill_(-1)

        sampling = SamplingRound(
            algorithm.constraint_sampler,
            reserved_token_ids=algorithm._reserved,
            on_no_path=reject if requests else None,
        )
        for i, row in enumerate(rows):
            if row.handle is None:
                continue
            if finished[i]:
                wire[i, -2].fill_(1)
                continue
            if iteration == 0 and row.future is not None:
                try:
                    row.future.result()
                except ValueError:
                    if not requests:
                        raise
                    wire[i, -2].fill_(-1)
                    continue
            raw = logits[i]
            span = row.span
            canvas = ids[i, span]
            constrained = row.decoder is not None and not row.native_thought
            row.pending_edit = row.fallback_inputs = None
            filtered = raw.clone()
            for control in algorithm.blocked_controls:
                filtered[:, control].fill_(-torch.inf)
            guarded = algorithm.structural and constrained and row.width > 0
            if guarded and row.edit_backend is None:
                row.edit_backend = row.decoder._backend(raw[span], algorithm._reserved)
                if not raw.is_cuda:
                    raise ValueError("the LLaDA structured edit adapter requires CUDA")
                if not hasattr(row.edit_backend, "enable_structural"):
                    reject(i, NoAcceptingPathError("empty structural window"))
                    continue
                row.edit_backend.enable_structural(algorithm.allow_delete)
            params = requests[i].sampling_params if guarded and requests else None
            stochastic = (
                guarded
                and algorithm.allow_delete
                and params is not None
                and (getattr(params, "temperature", 0) != 0 and getattr(params, "top_k", 1) != 1)
            )
            if stochastic:
                # A stochastic draw can choose a non-argmax DELETE. Mask before
                # consuming the native RNG, once for all eligible positions.
                ops = row.edit_backend.structural_ops(raw[span])
                allowed = ops.allowed_deletions(canvas, None)
                filtered[span, algorithm.delete_token_id].masked_fill_(~allowed, -torch.inf)
            previous_post = post_edits[i]
            previous_states = len(seen[i])
            result, native, transfer, x, greedy, old = native_proposal(i, filtered, self)
            has_edit = algorithm.structural and not result.no_transfer and result.has_indel
            if guarded and algorithm.allow_delete and has_edit and not stochastic:
                actions = native[span]
                if bool((actions == algorithm.delete_token_id).any()):
                    requested = torch.where(ids[i] == algorithm.mask_id, x, greedy)[span]
                    requested = torch.where(
                        actions == algorithm.delete_token_id, actions, requested
                    )
                    ops = row.edit_backend.structural_ops(raw[span])
                    allowed = ops.allowed_deletions(canvas, requested.contiguous())
                    if bool(((actions == algorithm.delete_token_id) & ~allowed).any()):
                        # Retry from the identical native anti-loop state. Do not
                        # consume a second stochastic draw or duplicate a history entry.
                        filtered[span, algorithm.delete_token_id].masked_fill_(
                            ~allowed | (requested != algorithm.delete_token_id), -torch.inf
                        )
                        post_edits[i] = previous_post
                        if len(seen[i]) > previous_states:
                            seen[i].remove(tuple(old))
                        result, native, transfer, x, greedy, old = native_proposal(
                            i, filtered, self
                        )
                        has_edit = not result.no_transfer and result.has_indel
            wire[i, -2].fill_(int(result.no_transfer or result.force_finish))
            if result.no_transfer:
                continue
            if not constrained:
                if has_edit:
                    actions = native[span]
                    values, origins = algorithm._apply_edit_operations(
                        actions.tolist(), canvas.tolist(), original[i, span].tolist()
                    )
                    wire[i, span].copy_(ids.new_tensor(values[: row.width]))
                    row.pending_edit = actions, original.new_tensor(origins[: row.width])
                else:
                    wire[i, span].copy_(native[span])
                continue
            if has_edit:
                accepted_tape = algorithm._certify_edit(
                    row, raw[span], canvas, original[i, span], native[span]
                )
                if accepted_tape is not None:
                    wire[i, span].copy_(accepted_tape)
                    continue
            native_tokens = torch.where(ids[i] == algorithm.mask_id, x, greedy)
            native_tokens = torch.where(transfer, native, native_tokens)[span]
            candidates = transfer[span]
            canvas = ids[i, span]
            frozen = (canvas != algorithm.mask_id) & ~candidates
            model = ModelOutput(raw[span], native_tokens, candidates)
            if guarded and algorithm.allow_delete:
                row.edit_backend.permit_delete = (
                    not result.force_finish and len(seen[i]) > previous_states
                )
                row.fallback_inputs = model, frozen
            sampling.submit(i, row.decoder, model, canvas, frozen)
        for i, step in sampling.finish():
            span = rows[i].span
            row = rows[i]
            tape = torch.where(step.accepted_mask, step.tokens, ids[i, span])
            if step.selected_delete:
                model, frozen = row.fallback_inputs
                compacted = algorithm._certify_edit(
                    row, model.log_scores, ids[i, span], original[i, span], tape, weighted=True
                )
                if compacted is None:
                    # A subset of marginally selected edits can be jointly
                    # impossible. Keep the original tape until a retry succeeds.
                    try:
                        retry = row.edit_backend.ordinary_retry(
                            model.log_scores,
                            ids[i, span],
                            frozen,
                            model.proposed_tokens,
                            model.candidate_mask,
                        )
                    except NoAcceptingPathError as error:
                        reject(i, error)
                        continue
                    tape = torch.where(retry.accepted_mask, retry.tokens, ids[i, span])
                else:
                    tape = compacted
            wire[i, :h][span].copy_(tape)
        wire[:, -1].copy_((wire[:, :h] != ids).any(dim=1))
        for i, row in enumerate(rows):
            if row.pending_edit is not None:
                wire[i, -1] |= (row.pending_edit[1] != original[i, row.span]).any().long() << 1

    def preview(self, logits):
        """Return commit tickets; publishing a preview does not advance the request cursor."""
        wire, ids, rows, failed = self.wire, self.ids, self.rows, self.failed
        requests, commits = self.requests, self.commits
        algorithm = self.algorithm
        h = ids.shape[1]
        wire[:, :h].copy_(ids)
        wire[:, -2].zero_()
        for i, row in enumerate(rows):
            tokens = wire[i, :h][row.span]
            if failed[i]:
                wire[i, -2].fill_(-1)
                continue
            if row.decoder is not None and row.width:
                try:
                    if getattr(row.decoder, "in_thought", False):
                        resolved, tape, commit = row.decoder.seal(
                            logits[i, row.span], tokens, algorithm._reserved
                        )
                        tokens.copy_(resolved)
                    else:
                        physical = row.decoder.grammar
                        if (
                            row.decoder.final
                            and physical.output_format == "kimi_tool_call"
                            and not getattr(row.decoder, "in_thought", False)
                            and not (tokens == physical.stop_token_ids[0]).any()
                        ):
                            # The prefix is committed. This last canvas is still mutable.
                            # Choose a complete path with a real, in-budget stop.
                            pinned = tokens.clone()
                            pinned[-1] = physical.stop_token_ids[0]
                            fixed = torch.zeros_like(tokens, dtype=torch.bool)
                            fixed[-1] = True
                            tokens.copy_(
                                row.decoder.maximize(
                                    logits[i, row.span],
                                    algorithm._reserved,
                                    fixed_tokens=pinned,
                                    fixed_mask=fixed,
                                )
                            )
                        elif (tokens == algorithm.mask_id).any():
                            tokens.copy_(
                                row.decoder.maximize(
                                    logits[i, row.span],
                                    algorithm._reserved,
                                    fixed_tokens=tokens,
                                    fixed_mask=tokens != algorithm.mask_id,
                                )
                            )
                        tape = tokens.tolist()
                        commit = row.decoder.preview_commit(tape)
                except NoAcceptingPathError:
                    if not requests:
                        raise
                    failed[i] = True
                    wire[i, -2].fill_(-1)
                    continue
                commits.append(commit)
                if commit.complete:
                    stops = row.decoder.grammar.stop_token_ids
                    emitted = next((pos + 1 for pos, t in enumerate(tape) if t in stops), len(tape))
                    wire[i, -2].fill_(emitted + 1)
        # A fresh request appends MASKs before looking up its prefix. Never publish
        # those same placeholders in the unused part of a finalized physical window.
        for i, row in enumerate(rows):
            start = row.tail if failed[i] else row.tail + row.width
            if row.handle is not None and start < h:
                padding = wire[i, start:h]
                padding.masked_fill_(
                    padding == algorithm.mask_id, row.decoder.grammar.stop_token_ids[0]
                )
        wire[:, -1].copy_((wire[:, :h] != ids).any(dim=1))


def build_llada_algorithm(base, sample_logits=None, *, sampler="fast_map"):
    """Extend the installed model's own proposal, threshold, T2T and anti-loop rules."""
    if not hasattr(base, "_run_denoise_window"):
        raise RuntimeError("SGLang window integration requires the engine-owned denoising hook")
    if sample_logits is None:
        from sglang.srt.dllm.algorithm.sampling import sample_logits

    class StackAlgorithm(base):
        @staticmethod
        def has_window_grammar(grammars):
            return any(isinstance(g, _WindowGrammar) for g in grammars)

        def __init__(self, config):
            super().__init__(config)
            self._reserved = self.mask_id, self.delete_token_id, self.split_token_id
            options = getattr(config, "algorithm_config", {})
            self.constraint_sampler = options.get("xgrammar_dlm_sampler", sampler)
            self.allow_delete = options.get("allow_delete", False)
            self.allow_split = options.get("allow_insert", False)
            self.structural = self.allow_delete or self.allow_split
            self.blocked_controls = tuple(
                t
                for t, enabled in zip(self._reserved, (False, self.allow_delete, self.allow_split))
                if not enabled
            )
            if self.structural and self.constraint_sampler != "fast_map":
                raise ValueError("certified structural edits require the fast_map policy")
            self._workers = None
            self._logit_buffers = None

        def close(self):
            """Release this scheduler's structured-window worker pool."""
            if self._workers is not None:
                self._workers.shutdown(wait=True)
                self._workers = None
            self._logit_buffers = None

        def _window_proposal(self, i, logits, window):
            """Run the model's own threshold/edit policy on a private tape."""
            row, batch = window.rows[i], window.batch
            if row.greedy:
                x, p = sample_logits(logits=logits, temperature=0.0, top_k=None, top_p=None)
                edit, ep = x.clone(), p.clone()
            else:
                sp = batch.sampling_info
                x, p = sample_logits(
                    logits=logits,
                    temperature=sp.temperatures[i],
                    top_k=sp.top_ks[i],
                    top_p=sp.top_ps[i],
                )
                edit, ep = sample_logits(logits=logits, temperature=0.0, top_k=None, top_p=None)
            tape = window.ids[i].clone()
            end = row.tail + row.width
            known = row.cpu_ids
            if end < tape.numel():
                pad = int(self.mask_id == 0)
                tape[end:].fill_(pad)
                if known is not None:
                    known = known[:end] + [pad] * (len(known) - end)
            result, old, transfer = self._step_explicit(
                i,
                tape,
                logits,
                window.prompt[i],
                window.original[i] & ~window.prompt[i],
                x,
                p,
                edit,
                ep,
                window.post_edits,
                window.seen,
                window.history,
                tape == self.mask_id,
                batch,
                tape.device,
                False,
                0,
                None,
                None,
                proposal_only=True,
                known_input=known,
            )
            return result, tape, transfer, x, edit, old

        def _certify_edit(self, row, scores, canvas, origins, actions, *, weighted=False):
            candidate = row.edit_backend.structural_ops(scores).certified_edit(
                scores, canvas, origins, actions
            )
            if candidate is None:
                return None
            tape, next_origin = candidate
            row.pending_edit = actions, next_origin
            return tape

        @contextmanager
        def open_denoise_window(self, batch, leader, broadcast, graph_runner, pp_size):
            grammars = batch.sampling_info.grammars
            positions = _canvas_positions(batch, self.block_size)
            ids = (
                batch.input_ids.view(batch.batch_size, self.block_size)
                if positions is None
                else batch.input_ids[positions]
            )
            tails = _prompt_tails(batch, ids, self.mask_id)
            orch = getattr(batch.sampling_info, "penalizer_orchestrator", None)
            requests = list(orch.reqs()) if orch is not None and orch.batch is not None else []
            if requests and len(requests) != len(grammars):
                raise ValueError("request owners and diffusion grammar rows have different lengths")
            rows = []
            pack_cuda = None
            if leader and ids.is_cuda:
                from ..._cuda import _extensions, pack_canvas

                _extensions()  # Initialize the shared bridge before dispatching to worker threads.
                pack_cuda = pack_canvas
            before = ids.clone()
            old_steps = list(batch.dllm_steps) if batch.return_step_maps else None
            try:
                if len(grammars) != len(tails):
                    raise ValueError("grammars and tails must have the same length")
                for i, (grammar, tail) in enumerate(zip(grammars, tails)):
                    if not isinstance(grammar, _WindowGrammar):
                        # Native owns its whole generated suffix, including the terminal window.
                        tail = int((ids[i] != self.mask_id).sum().item())
                        rows.append(_Row(None, tail, self.block_size - tail))
                        continue
                    if not 0 <= tail <= self.block_size:
                        raise ValueError("prompt tail is outside the physical canvas")
                    remaining = self.block_size - tail
                    left = None
                    final = False
                    if requests:
                        req = requests[i]
                        budget = req.sampling_params.max_new_tokens
                        if budget is not None:
                            left = max(0, budget - len(req.output_ids))
                            final = left <= remaining
                            remaining = min(remaining, left)
                    greedy = (
                        batch.batch_size == 1
                        and getattr(grammar, "thinking_enabled", False)
                        and bool(requests)
                        and getattr(requests[i].sampling_params, "temperature", None) == 0.0
                    )
                    row = _Row(grammar, tail, remaining, greedy)
                    rows.append(row)
                    if remaining == 0 and tail < self.block_size:
                        # The empty-window path forwards immediately, without a preview.
                        pad = min(requests[i].eos_token_ids, default=int(self.mask_id == 0))
                        ids[i, tail:].fill_(pad)
                        if positions is not None:
                            batch.input_ids[positions[i, tail:]] = ids[i, tail:]
                    if leader and grammar is not None and row.width:
                        budget = requests[i].sampling_params.max_new_tokens if requests else None
                        if requests:
                            grammar.remaining = left
                            if getattr(grammar, "needs_thinking_prompt", False):
                                grammar.prompt = requests[i].origin_input_ids
                        # Send job failures through the first round's leader receipt.
                        if self._workers is None:
                            self._workers = ThreadPoolExecutor(
                                max_workers=32, thread_name_prefix="xgr-window"
                            )
                        row.future = self._workers.submit(row.prepare, final, budget, pack_cuda)
                if self._logit_buffers is None:
                    self._logit_buffers = {}
                active = ActiveRows.for_graph(
                    graph_runner, pp_size, self._logit_buffers, batch, self.block_size
                )
                yield LLaDAWindow(
                    self, leader, broadcast, active, batch, ids, rows, requests, positions
                )
            except Exception:
                ids.copy_(before)
                if positions is not None:
                    batch.input_ids[positions] = before
                if old_steps is not None:
                    batch.dllm_steps[:] = old_steps
                raise
            finally:
                for row in rows:
                    if row.future is not None:
                        # A forward or admission can fail while another CPU window is being built.
                        wait((row.future,))
                        if row.decoder is not None:
                            row.decoder._clear_block()

    return StackAlgorithm
