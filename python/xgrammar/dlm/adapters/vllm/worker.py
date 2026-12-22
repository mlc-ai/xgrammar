"""vLLM workers for DiffusionGemma windowed grammar decoding."""

from vllm.v1.worker.gpu_worker import Worker


class DiffusionGemmaWorker(Worker):
    constraint_sampler = "fast_map"

    def _close_window(self):
        host = getattr(self, "_xgrammar_gemma", None)
        if host is not None:
            self._xgrammar_gemma = None
            state = getattr(self.model_runner, "model_state", None)
            if getattr(state, "window_backend", None) is host:
                state.window_backend = None
            host.close()

    def load_model(self, *, load_dummy_weights=False):
        self._close_window()
        config = self.vllm_config
        if getattr(config.model_config.hf_config, "model_type", None) != "diffusion_gemma":
            return super().load_model(load_dummy_weights=load_dummy_weights)
        from vllm.platforms import current_platform

        if not current_platform.is_cuda() or not getattr(config, "use_v2_model_runner", True):
            raise ValueError("DiffusionGemmaWorker requires CUDA and Model Runner V2")
        if config.structured_outputs_config.backend not in ("auto", "xgrammar"):
            raise ValueError(
                "DiffusionGemmaWorker requires the auto or xgrammar structured output backend"
            )
        options = config.additional_config
        if isinstance(options, dict) and options.get("xgrammar_dlm", True) is not True:
            raise ValueError(
                "Explicit DiffusionGemmaWorker selection conflicts with xgrammar_dlm disabled"
            )
        super().load_model(load_dummy_weights=load_dummy_weights)
        from vllm.model_executor.models import diffusion_gemma as native

        runner = self.model_runner
        if not isinstance(getattr(runner, "model_state", None), native.DiffusionGemmaModelState):
            raise RuntimeError("the XGrammar Gemma worker requires DiffusionGemma with vLLM MRv2")
        if hasattr(runner.model_state, "window_backend"):
            from .backend import DiffusionGemmaWindowBackend

            sampler = runner.sampler if runner.is_last_pp_rank else None
            self._xgrammar_gemma = DiffusionGemmaWindowBackend(
                sampler, runner.model_config, self.constraint_sampler
            )
            runner.model_state.window_backend = self._xgrammar_gemma
            return
        if not runner.is_last_pp_rank:
            return
        from vllm.tokenizers import cached_tokenizer_from_config

        from .diffusion_gemma import DiffusionGemmaHost

        tokenizer = cached_tokenizer_from_config(runner.model_config)
        if tokenizer is None:
            raise ValueError("the Gemma constraint worker requires tokenizer initialization")
        self._xgrammar_gemma = DiffusionGemmaHost(
            runner, tokenizer, native._compiled_sample_step, sampler=self.constraint_sampler
        )

    def sample_tokens(self, grammar_output):
        if getattr(self, "_xgrammar_gemma", None) is None:
            return super().sample_tokens(grammar_output)
        runner = self.model_runner
        window = getattr(runner.sampler, "window", None)
        if window is None or not window.active:
            return super().sample_tokens(grammar_output)
        defer = runner.speculator is None and runner.parallel_config.world_size == 1
        with window.output_scope(allow_deferred=defer) as receipts:
            result = super().sample_tokens(grammar_output)
        return window.validate_output(result, receipts) if receipts else result

    def shutdown(self):
        try:
            self._close_window()
        finally:
            super().shutdown()


class DiffusionGemmaMaxLegalCommitWorker(DiffusionGemmaWorker):
    """Preserve the native position mask; on a miss maximize retained native token IDs."""

    constraint_sampler = "fast_max_legal_commit"
