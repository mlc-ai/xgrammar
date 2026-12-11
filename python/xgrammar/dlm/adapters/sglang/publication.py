"""SGLang-specific publication state. The engine applies the returned tensor writes."""

from functools import partial


def _leader_exchange(leader, broadcast, wire, compute, tape=None):
    """Deliver a leader error to peers before unwinding the host collective."""
    try:
        if leader:
            compute()
    except Exception:
        wire[:, -1].fill_(-1)
        if broadcast is not None:
            broadcast(wire)
        raise
    if broadcast is not None:
        broadcast(wire)
    if tape is None:
        flags = wire[:, -2:].tolist()
    else:
        tape[:] = wire[0].tolist()
        flags = [tape[-2:]]
    if any(flag < 0 for _, flag in flags):
        raise RuntimeError("stack decoding failed on the TP leader")
    return flags


def _round_writes(window, algorithm, flags, changed=False):
    writes = []
    ids, rows, wire = window.ids, window.rows, window.wire
    active, leader = window.active, window.leader
    original, history, host_tape = window.original, window.history, window.host_tape
    finished, failed = window.finished, window.failed
    maps, previous, batch = window.maps, window.previous, window.batch
    positions = window.positions
    h = ids.shape[1]
    for i, (stop, dirty) in enumerate(flags):
        if rows[i].handle is None:
            continue
        if dirty:
            if leader:
                row = rows[i]
                if host_tape is not None:
                    if row.pending_edit is None:
                        actions = host_tape[row.span]
                    else:
                        actions, next_origin = row.pending_edit
                        actions = actions.tolist()
                        original[i, row.span].copy_(next_origin)
                    for pos, (old, new) in enumerate(zip(row.cpu_ids[row.span], actions), row.tail):
                        if old != new:
                            history[i].setdefault(pos, set()).add(new)
                    row.cpu_ids = host_tape[:h]
                elif row.pending_edit is None:
                    delta = wire[i, :h] != ids[i]
                    changed_positions = delta.nonzero().flatten()
                    for pos, val in zip(
                        changed_positions.tolist(), wire[i, changed_positions].tolist()
                    ):
                        history[i].setdefault(pos, set()).add(val)
                else:
                    actions, next_origin = row.pending_edit
                    # History is indexed in the pre-edit physical canvas. A shifted
                    # old token is not a fresh T2T proposal at its destination.
                    positions_changed = (actions != ids[i, row.span]).nonzero().flatten()
                    for pos, val in zip(
                        positions_changed.tolist(), actions[positions_changed].tolist()
                    ):
                        history[i].setdefault(row.tail + pos, set()).add(val)
                    original[i, row.span].copy_(next_origin)
            if dirty & 1:
                if maps is not None:
                    delta = wire[i, :h] != ids[i]
                    algorithm._update_step_maps(i, i * h, delta, ids[i], maps, previous, batch)
                writes.append((ids, i, wire[i, :h]))
                active.changed(i)
                changed = True
        finished[i] = bool(stop)
        failed[i] |= stop < 0
    if changed and positions is not None:
        writes.append((batch.input_ids, positions, ids))
    window.changed = changed
    return writes


def _finish_window(req, emitted, last_token=None, *, rejected=False):
    """Pin the logical endpoint before SGLang appends the physical canvas for KV release."""
    from http import HTTPStatus

    from sglang.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH, FINISH_MATCHED_TOKEN

    visible = len(req.output_ids) + emitted
    if not req.finished():
        if req.to_finish is None:
            params = req.sampling_params
            if rejected:
                # This is an in-flight failure. The native pre-admission abort helper rewrites the prompt.
                req.to_finish = FINISH_ABORT(
                    "No accepting sequence within the request's token budget and model scores.",
                    HTTPStatus.BAD_REQUEST,
                    "BadRequestError",
                )
            elif visible == params.max_new_tokens and (
                params.ignore_eos
                or last_token not in (req.eos_token_ids or ())
                and last_token not in (params.stop_token_ids or ())
            ):
                req.to_finish = FINISH_LENGTH(visible)
            else:
                req.to_finish = FINISH_MATCHED_TOKEN(matched=last_token)
        req.check_finished(new_accepted_len=0)
    req.finished_len = visible


class CanvasPublication:
    @property
    def done(self):
        return all(self.finished)

    @property
    def needs_forward(self):
        return self.changed or not self.reuse_logits

    def forward_plan(self, *, final=False):
        # Native LLaDA keeps the physical batch shape while a chat row is sampling
        # or needs its final KV write. Changing it can change bf16 model scores.
        keep_native_shape = any(
            not self.finished[i] or self.active.dirty[i] for i in self.native_rows
        )
        view, plan = self.active.forward_view(self.finished, final=final or keep_native_shape)
        return view, partial(self.active.gather, plan=plan)

    def empty_result(self, out):
        for row, req in zip(self.rows, self.requests):
            if row.handle is not None and row.tail < self.ids.shape[1]:
                _finish_window(req, 0)
                row.handle.retire()
        if self.maps is not None:
            out.logits_output.dllm_steps = self.batch.dllm_steps
            out.logits_output.step_maps = [[] for _ in self.rows]
        return (
            out.logits_output,
            [self.ids[i, row.tail :] for i, row in enumerate(self.rows)],
            out.can_run_graph,
        )

    def _logits(self, raw):
        return (
            raw.view(len(self.rows), self.ids.shape[1], -1)
            if self.positions is None
            else raw[self.positions]
        )

    def step(self, iteration, raw):
        logits = self._logits(raw)
        changed = False
        for i in self.native_rows:
            if not self.finished[i]:
                result = self.native_step(i, self.ids[i], logits[i])
                self.finished[i] = result.no_transfer or result.force_finish
                if not result.no_transfer:
                    self.active.changed(i)
                    changed = True
        decide = partial(self.decide, iteration, logits, self.algorithm._window_proposal)
        flags = _leader_exchange(self.leader, self.broadcast, self.wire, decide, self.host_tape)
        return _round_writes(self, self.algorithm, flags, changed)

    def preview_commit(self, raw):
        flags = _leader_exchange(
            self.leader, self.broadcast, self.wire, partial(self.preview, self._logits(raw))
        )
        self.final_flags = flags
        writes = []
        for i, (_, dirty) in enumerate(flags):
            if dirty:
                writes.append((self.ids, i, self.wire[i, : self.ids.shape[1]]))
                self.active.changed(i)
                self.changed = True
        refresh = self.changed or any(self.active.dirty)
        if refresh and self.positions is not None:
            writes.append((self.batch.input_ids, self.positions, self.ids))
        return writes, refresh

    def commit(self, out):
        ids, rows, flags = self.ids, self.rows, self.final_flags
        h = ids.shape[1]
        for ticket in self.commits:
            ticket.apply()
        maps, previous = self.maps, self.previous
        requests, batch = self.requests, self.batch
        b = len(rows)
        spans = []
        for i, (row, (length, _)) in enumerate(zip(rows, flags)):
            visible = row.width if length == 0 else max(0, length - 1)
            if row.handle is not None:
                budget_clipped = row.tail + row.width < h
                if length or budget_clipped:
                    if requests:
                        last = int(ids[i, row.tail + visible - 1]) if visible else None
                        _finish_window(requests[i], visible, last, rejected=length < 0)
                    row.handle.retire()
            spans.append(slice(row.tail, row.tail + visible))
        # The scheduler right-aligns this suffix in fill_ids; it must match the final forward's KV.
        tapes = [ids[i, row.tail :] for i, row in enumerate(rows)]
        if maps is not None:
            out.logits_output.dllm_steps = batch.dllm_steps
            out.logits_output.step_maps = [
                list(zip(previous.view(b, h)[i, span].tolist(), maps.view(b, h)[i, span].tolist()))
                for i, span in enumerate(spans)
            ]
        return out.logits_output, tapes, out.can_run_graph
