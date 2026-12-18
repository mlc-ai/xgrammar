"""Public window adapter for the two LLaDA scheduler interfaces in SGLang."""


def attach_grammar_manager(scheduler):
    """Official SGLang owns the grammar manager and its compilation queue."""
    from .joint_threshold import enable_json_backend

    enable_json_backend(scheduler)


def create_request_backend(server_args, tokenizer, vocab_size, eos_token_ids, config):
    """The LLaDA release scheduler owns its request-backend cache."""
    from .backend import make_llada_request_backend

    return make_llada_request_backend(server_args, tokenizer, vocab_size, eos_token_ids, config)


def _prepare_cuda_runtime(scheduler):
    """Load the same two libraries used by the window solver before serving CUDA requests."""
    if scheduler.tp_worker.device == "cuda":
        import torch

        if torch.version.cuda is not None:
            from ..._cuda import _extensions

            _extensions()


def create_grammar_manager_backend(scheduler, native_factory):
    """Select the official host's window backend while the grammar manager is built."""
    from sglang.srt.runtime_context import get_serving

    from .joint_threshold import make_json_backend

    cfg = get_serving()
    strict = (
        cfg.enable_strict_thinking and cfg.reasoning_parser and scheduler.model_config.think_end_ids
    )
    backend = make_json_backend(scheduler, native_factory() if strict else None)
    _prepare_cuda_runtime(scheduler)
    return backend


def create_release_backend(scheduler, native_factory):
    """Construct the release host's window policy and rank-zero compiler at startup."""
    from .backend import make_llada_request_backend

    model = scheduler.model_config
    backend = make_llada_request_backend(
        scheduler.server_args,
        scheduler.tokenizer,
        model.vocab_size,
        model.hf_eos_token_id,
        scheduler.dllm_config,
        native_factory,
    )
    if backend.compiler is not None:
        _prepare_cuda_runtime(scheduler)
    return backend
