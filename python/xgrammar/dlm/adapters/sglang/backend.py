"""Per-request LLaDA grammar support, loaded when its native scheduler receives a JSON schema."""

import json
import logging
from functools import cached_property
from weakref import finalize

from sglang.srt.constrained.base_grammar_backend import (
    INVALID_GRAMMAR_OBJ,
    BaseGrammarBackend,
    BaseGrammarObject,
    GrammarStats,
)
from sglang.srt.distributed.parallel_state import get_tp_group
from sglang.srt.dllm.utils import get_block_size, load_algorithm_config

from xgrammar import TokenizerInfo

from ...compiler import DEFAULT_SCHEMA_CACHE_SIZE, GrammarCompiler
from .llada_window import _WindowGrammar, build_llada_algorithm

_LOG = logging.getLogger(__name__)


class _RequestGrammar(BaseGrammarObject, _WindowGrammar):
    def __init__(
        self,
        grammar,
        build=None,
        budget=256,
        *,
        window_policy,
        cache_hit=False,
        schema_sha256=None,
        thinking_limit=None,
    ):
        super().__init__()
        self.dlm_window_policy = window_policy
        self.grammar = grammar
        self._build = build
        self._budget = budget
        self.thinking_enabled = self.needs_thinking_prompt = bool(
            grammar is not None and grammar.thinking
        )
        self.remaining = None
        self.prompt = ()
        self.thinking_limit = thinking_limit
        self.decoder = (
            grammar.new_decoder(max_thinking_tokens=thinking_limit, stop_at_eos=True)
            if grammar is not None
            else None
        )
        self._cleanup = finalize(self, self.decoder.close) if self.decoder is not None else None
        self.terminated = False
        self.grammar_stats = GrammarStats(is_cache_hit=cache_hit)
        self.schema_sha256 = schema_sha256

    def copy(self):
        return _RequestGrammar(
            self.grammar,
            self._build,
            self._budget,
            cache_hit=True,
            schema_sha256=self.schema_sha256,
            thinking_limit=self.thinking_limit,
            window_policy=self.dlm_window_policy,
        )

    def prepare(self, width, final, budget):
        if self._build is not None and budget is not None and budget != self._budget:
            if self.decoder.cursor.revision:
                raise RuntimeError("the request token budget changed after a committed block")
            grammar = self._build(budget)
            decoder = grammar.new_decoder(max_thinking_tokens=self.thinking_limit, stop_at_eos=True)
            self._cleanup()
            self.grammar, self.decoder, self._budget = grammar, decoder, budget
            self._cleanup = finalize(self, decoder.close)
        if self.needs_thinking_prompt:
            self.decoder.prime(self.prompt)
            self.needs_thinking_prompt, self.prompt = False, ()
        if getattr(self.decoder, "in_thought", False) and self.decoder.opened:
            self.decoder.begin_native(width, final)
        elif self.thinking_enabled and not self.decoder.in_thought and self.remaining is not None:
            self.decoder.prepare_answer(width, self.remaining)
        else:
            self.decoder.prepare_block(
                width,
                require_complete=final,
                remaining_tokens=None if self.thinking_enabled else self.remaining,
            )

    def retire(self):
        self.terminated = True
        if self._cleanup is not None:
            self._cleanup()
        self.decoder = self.grammar = self._build = None

    def is_terminated(self):
        return self.terminated


class _LLaDAGrammarBackend(BaseGrammarBackend):
    def __init__(
        self, server_args, tokenizer, vocab_size, eos_token_ids, window_policy, native_factory=None
    ):
        super().__init__()
        self.window_policy = window_policy
        self.group = get_tp_group()
        self._compiler_inputs = server_args, tokenizer, vocab_size, eos_token_ids
        self._native_factory = native_factory
        if native_factory is not None:
            # The release implementation owns compilation on TP rank zero.
            _ = self.compiler

    @cached_property
    def native_fallback(self):
        return self._native_factory()

    @cached_property
    def compiler(self):
        if self._compiler_inputs is None:
            raise RuntimeError("This diffusion backend has been closed")
        if self.group.rank_in_group != 0:
            return None
        server_args, tokenizer, vocab_size, eos_token_ids = self._compiler_inputs
        stops = sorted(eos_token_ids) if eos_token_ids else None
        info = TokenizerInfo.from_huggingface(
            tokenizer, vocab_size=vocab_size, stop_token_ids=stops
        )
        controls = {t for t in (*tokenizer.all_special_ids, 156930, 156931) if 0 <= t < vocab_size}
        config = load_algorithm_config(server_args.dllm_algorithm_config)
        capacity = max(DEFAULT_SCHEMA_CACHE_SIZE, server_args.max_running_requests or 0)
        return GrammarCompiler(
            info,
            horizon=get_block_size(server_args),
            control_token_ids=controls,
            property_order=config.get("property_order", "schema"),
            cache_size=config.get("grammar_cache_size", capacity),
            max_any_order_fields=config.get("max_any_order_fields"),
        )

    def get_cached_or_future_value(self, key, require_reasoning):
        if key[0] != "json" and self._native_factory is not None:
            return self.native_fallback.get_cached_or_future_value(key, require_reasoning)
        # SGLang consumes the bool as "ready synchronously". Real cache hits
        # are tracked separately on GrammarStats. Every TP peer must return
        # the same disposition, including for invalid client schemas.
        grammar = None
        status = None
        if self.compiler is not None:
            try:
                if require_reasoning and key[0] == "json":
                    grammar = self.dispatch_json(key[1], thinking="llada")
                else:
                    grammar = self._init_value_dispatch(key, require_reasoning)
                if grammar is None:
                    raise ValueError(f"unsupported stack grammar request {key[0]}")
                status = (True, grammar.grammar_stats.is_cache_hit)
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                _LOG.warning("Invalid diffusion grammar: %s", error)
                status = (False, False)
            except Exception:
                if self.group.world_size > 1:
                    self.group.broadcast_object((None, False), src=0)
                raise
        if self.group.world_size > 1:
            status = self.group.broadcast_object(status, src=0)
        valid, hit = status
        if valid is None:
            raise RuntimeError("diffusion grammar compilation failed on the TP leader")
        if not valid:
            return INVALID_GRAMMAR_OBJ, True
        if grammar is None:
            grammar = _RequestGrammar(None, cache_hit=hit, window_policy=self.window_policy)
        grammar.maybe_init_reasoning(require_reasoning)
        return grammar, True

    def set_cache(self, key, value):
        if key[0] != "json" and self._native_factory is not None:
            self.native_fallback.set_cache(key, value)

    def reset(self):
        if "native_fallback" in self.__dict__:
            self.native_fallback.reset()
        compiler = self.__dict__.get("compiler")
        if compiler is not None:
            compiler.clear_cache()

    def close(self):
        self.window_policy.close()
        self._compiler_inputs = None
        compiler = self.__dict__.pop("compiler", None)
        if compiler is not None:
            compiler.close()
        self.executor.shutdown(wait=True)

    def dispatch_json(self, key_string, *, thinking=None):
        schema = json.loads(key_string)
        wire, limit = "json", None
        if isinstance(schema, dict):
            # The fork splits HTTP batches before scheduling and drops the scalar
            # require_reasoning flag. A per-schema option also works for mixed batches.
            wire = schema.pop("x-xgrammar-dlm-format", "json")
            limit = schema.pop("x-xgrammar-dlm-max-thinking-tokens", None)
            requested = schema.pop("x-xgrammar-dlm-thinking", False)
            if type(requested) is not bool:
                raise ValueError("x-xgrammar-dlm-thinking must be a boolean")
            if requested:
                thinking = "llada"

        def build(budget):
            try:
                return self.compiler.compile_schema(
                    schema, output_format=wire, native_max_new_tokens=budget, thinking=thinking
                )
            except RuntimeError as error:
                # XGrammar's FFI reports unsupported schema forms as RuntimeError.
                # Only compilation failures take the request-local rejection path.
                raise ValueError(str(error)) from error

        cache = self.compiler._build_cached
        before = cache.cache_info().hits
        initial_budget = 2048 if thinking and wire == "kimi_tool_call" else 256
        grammar = build(initial_budget)
        return _RequestGrammar(
            grammar,
            build if wire == "kimi_tool_call" else None,
            budget=initial_budget,
            cache_hit=cache.cache_info().hits > before,
            thinking_limit=limit,
            window_policy=self.window_policy,
        )


def make_llada_request_backend(
    server_args, tokenizer, vocab_size, eos_token_ids, config, native_factory=None
):
    """Attach one policy to this scheduler's grammar handles, using the native model sampler."""
    from sglang.srt.dllm.algorithm.joint_threshold_indel import JointThresholdInDel

    policy = build_llada_algorithm(JointThresholdInDel)(config)
    return _LLaDAGrammarBackend(
        server_args, tokenizer, vocab_size, eos_token_ids, policy, native_factory
    )
