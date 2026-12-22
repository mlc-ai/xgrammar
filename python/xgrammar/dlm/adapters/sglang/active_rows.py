"""Physical DLLM forward compaction; logical requests and KV slots never move.

Supported contract is text-only TP, CUDA-graph DLLM_DECODE, no DP/PP/speculation.
Unsupported batches use the original full forward. Finished rows whose tokens
changed still receive their required KV refresh. Controller and token selection
always operate on the original logical batch and stable full-sized logits.
"""

from copy import copy

import torch


class ActiveRows:
    def __init__(self, runner, batch, block_size):
        self._configure(
            getattr(runner, "graph_runner", None),
            getattr(runner, "pp_size", 1),
            None,
            batch,
            block_size,
        )
        self._storage_owner = runner

    @classmethod
    def for_graph(cls, graph, pp_size, buffers, batch, block_size):
        instance = cls.__new__(cls)
        instance._configure(graph, pp_size, buffers, batch, block_size)
        return instance

    def _configure(self, graph, pp_size, buffers, batch, block_size):
        self.batch, self.block_size = batch, block_size
        self.pp_size, self.buffers = pp_size, buffers
        self._storage_owner = None
        self.size = batch.batch_size
        self.dirty = [False] * self.size
        self.graph = graph
        self.reason = "disabled_or_unconstrained"
        self.enabled = self.supported(batch)
        self.buffer = None
        self.views = {}

    def unsupported(self, reason):
        self.reason = reason
        return False

    def supported(self, batch):
        graph = self.graph
        if graph is None or batch.forward_mode.name != "DLLM_DECODE":
            return self.unsupported("graph_or_mode:" + batch.forward_mode.name)
        if batch.input_ids.numel() != self.size * self.block_size:
            return self.unsupported("input_shape")
        if getattr(graph, "num_tokens_per_bs", 0) != self.block_size:
            return self.unsupported("graph_block_size")
        if batch.seq_lens_cpu is None:
            return self.unsupported("seq_lens_cpu")
        if self.pp_size != 1:
            return self.unsupported("pipeline_parallel")
        for name in (
            "require_mlp_tp_gather",
            "require_attn_tp_gather",
            "require_mlp_sync",
            "is_encoder_decoder",
            "enable_two_batch_overlap",
            "enable_pdmux",
        ):
            if getattr(graph, name, False):
                return self.unsupported(name)
        for name in ("return_logprob", "return_hidden_states_before_norm"):
            if getattr(batch, name, False):
                return self.unsupported(name)
        hidden = getattr(batch, "capture_hidden_mode", None)
        if hidden is not None and getattr(hidden, "name", None) != "NULL":
            return self.unsupported("hidden:" + str(hidden))
        for name in (
            "spec_info",
            "input_embeds",
            "token_type_ids",
            "mrope_positions",
            "encoder_lens",
            "out_cache_loc_swa",
            "mamba_track_indices",
            "mamba_track_mask",
            "global_num_tokens_cpu",
            "tbo_children",
        ):
            if getattr(batch, name, None) is not None:
                return self.unsupported(name)
        for name in ("mm_inputs", "lora_ids"):
            value = getattr(batch, name, None)
            if value is not None and any(x is not None for x in value):
                return self.unsupported(name)
        self.reason = "supported" if graph.can_run(batch) else "capture_shape"
        return self.reason == "supported"

    def changed(self, index):
        self.dirty[index] = True

    def selected(self, finished, final=False):
        if not self.enabled or final:
            return tuple(range(self.size))
        return tuple(i for i in range(self.size) if not finished[i] or self.dirty[i])

    def view(self, selected):
        # The per-canvas topology does not move between iterations. Only the
        # token values change, so reuse the small gather metadata for each mask.
        cached = self.views.get(selected)
        if cached is None:
            batch = self.batch
            ids = torch.tensor(selected, dtype=torch.int64, device=batch.input_ids.device)
            cpu_ids = torch.tensor(selected, dtype=torch.int64)
            tokens = (
                ids[:, None] * self.block_size + torch.arange(self.block_size, device=ids.device)
            ).reshape(-1)
            view = copy(batch)
            view.batch_size = len(selected)
            for name in (
                "req_pool_indices",
                "seq_lens",
                "orig_seq_lens",
                "extend_seq_lens",
                "extend_prefix_lens",
            ):
                value = getattr(batch, name, None)
                if value is not None:
                    setattr(view, name, value.index_select(0, ids))
            for name in ("positions", "out_cache_loc"):
                setattr(view, name, getattr(batch, name).index_select(0, tokens))
            view.seq_lens_cpu = batch.seq_lens_cpu.index_select(0, cpu_ids)
            view.seq_lens_sum = int(view.seq_lens_cpu.sum())
            view.extend_num_tokens = len(selected) * self.block_size
            if getattr(batch, "extend_start_loc", None) is not None:
                view.extend_start_loc = (
                    torch.arange(
                        len(selected), device=ids.device, dtype=batch.extend_start_loc.dtype
                    )
                    * self.block_size
                )
            for name in (
                "extend_seq_lens_cpu",
                "extend_prefix_lens_cpu",
                "extend_logprob_start_lens_cpu",
                "dllm_block_prompt_tail_lens",
                "dllm_steps",
            ):
                value = getattr(batch, name, None)
                if value is not None:
                    setattr(view, name, [value[i] for i in selected])
            view.num_token_non_padded_cpu = len(selected) * self.block_size
            if getattr(batch, "num_token_non_padded", None) is not None:
                view.num_token_non_padded = torch.full_like(
                    batch.num_token_non_padded, len(selected) * self.block_size
                )
            self.views[selected] = cached = (view, tokens)
        view, tokens = cached
        view.input_ids = self.batch.input_ids.index_select(0, tokens)
        return view, tokens

    def _storage(self, logits):
        if self.buffer is None:
            # CUDA graph outputs can alias between captured batch sizes. Keep a
            # separate stream-owned destination, with stable row addresses for
            # MAP graph replay. It is reused across sequential logical batches.
            stream = (
                torch.cuda.current_stream(logits.device).cuda_stream if logits.is_cuda else None
            )
            key = (str(logits.device), stream, logits.dtype, logits.shape[-1], self.block_size)
            if self.buffers is None:
                owner = self._storage_owner
                while True:
                    parent = getattr(owner, "_runner", None)
                    if parent is None:
                        parent = getattr(owner, "runner", None)
                    if parent is None:
                        break
                    owner = parent
                self.buffers = getattr(owner, "_dconstrain_active_row_buffers", None)
                if self.buffers is None:
                    self.buffers = {}
                    owner._dconstrain_active_row_buffers = self.buffers
            buffers = self.buffers
            storage = buffers.get(key)
            capacity = max(self.size, self.graph.max_bs) * self.block_size
            if storage is None or storage.shape[0] < capacity:
                storage = torch.empty(
                    (capacity, logits.shape[-1]), device=logits.device, dtype=logits.dtype
                )
                buffers[key] = storage
            self.buffer = storage[: self.size * self.block_size]
        return self.buffer

    def forward_view(self, finished, final=False):
        selected = self.selected(finished, final)
        assert selected, "empty physical forward"
        full = len(selected) == self.size
        view, tokens = (self.batch, None) if full else self.view(selected)
        # Fail closed to original behavior when an unusual capture setting does
        # not support a smaller batch. Never feed compact metadata into eager.
        if not full and not self.graph.can_run(view):
            selected = tuple(range(self.size))
            view = self.batch
            tokens = None
            full = True
        return view, (selected, tokens, full)

    def gather(self, out, plan):
        selected, tokens, full = plan
        if self.enabled:
            assert out.can_run_graph, "compaction contract requires model CUDA replay"
            storage = self._storage(out.logits_output.full_logits)
            if full:
                storage.copy_(out.logits_output.full_logits)
            else:
                storage.index_copy_(0, tokens, out.logits_output.full_logits)
            out = copy(out)
            out.logits_output = copy(out.logits_output)
            out.logits_output.full_logits = storage
        for i in selected:
            self.dirty[i] = False
        return out
