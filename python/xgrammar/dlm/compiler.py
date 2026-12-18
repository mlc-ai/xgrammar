"""Compile plain JSON and model-specific tool-call transports on the DLM stack."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache, partial
from threading import RLock
from weakref import proxy

from ..grammar import Grammar
from ._device_resources import DeviceResources
from ._impl.dconstrain._api.frontends.call_envelope import branch_names, call_schema, tool_branches
from ._impl.dconstrain._api.frontends.gemma_controls import (
    CHANNEL_MARKERS,
    MARKERS,
    SYMBOLS,
    validate_marker_ids,
)
from ._impl.dconstrain._core.grammars.json.rtn_builder import _RTNBuilder
from ._impl.dconstrain._core.protocols.kimi.descriptor import (
    ADAPTIVE_KIMI_SCHEMA_PROFILE,
    KIMI_MARKERS,
    ROLE_END,
)
from ._impl.stack_compiler.assets import TokenMapping
from ._impl.stack_compiler.kimi import encode_ordinary
from ._impl.stack_compiler.kimi_counter import compile_kimi_counter, prepare_counter_vocabulary
from ._impl.stack_compiler.native_v3.native_api import Program, Vocabulary, marshal_rtn
from ._impl.stack_compiler.option import StackSchema
from ._impl.stack_compiler.runtime import StackRequest
from .limits import check_any_order_fields, validate_any_order_limit
from .thinking import FORMATS, GEMMA, BoundThinking

DEFAULT_SCHEMA_CACHE_SIZE = 300


@dataclass(frozen=True)
class _GrammarInput:
    identity: int
    grammar: Grammar = field(compare=False)


@dataclass(frozen=True)
class CompiledGrammar:
    """A shared stack program. Each new decoder owns a separate parser state."""

    _stack: StackSchema
    vocab_size: int
    stop_token_ids: tuple
    output_format: str
    grammar: Grammar | None = None
    thinking: BoundThinking | None = None
    implicit_tool_end: int | None = None
    _device_resources: DeviceResources = field(
        default_factory=DeviceResources, compare=False, repr=False
    )

    @cached_property
    def _cuda_mask_id(self):
        admitted = self._stack.mapping.local_ids
        return next((i for i in range(self.vocab_size) if i not in admitted), self.vocab_size)

    def new_decoder(self, *, prompt_token_ids=(), max_thinking_tokens=None, stop_at_eos=False):
        self._device_resources.check_open()
        from .decoder import BlockDecoder

        if self.thinking is not None:
            from .thinking_decoder import ThinkingDecoder

            return ThinkingDecoder(
                self,
                StackRequest(self._stack),
                prompt_token_ids,
                max_thinking_tokens,
                stop_at_eos=stop_at_eos,
            )
        if max_thinking_tokens is not None:
            raise ValueError("max_thinking_tokens requires a thinking channel")
        return BlockDecoder(self, StackRequest(self._stack), stop_at_eos=stop_at_eos)


class GrammarCompiler:
    @classmethod
    def from_huggingface(
        cls,
        tokenizer,
        *,
        vocab_size,
        stop_token_ids,
        mask_token_id,
        control_token_ids=(),
        **options,
    ):
        """Bind an HF checkpoint's byte vocabulary and keep its mask out of ordinary JSON."""
        from .adapters.huggingface.tokenizer import tokenizer_info

        stops = tuple(stop_token_ids)
        if (
            type(mask_token_id) is not int
            or not 0 <= mask_token_id < vocab_size
            or mask_token_id in stops
        ):
            raise ValueError("the mask must be a physical token ID distinct from the stops")
        info = tokenizer_info(tokenizer, vocab_size=vocab_size, stop_token_ids=stops)
        reserved = set(tokenizer.all_special_ids).union(control_token_ids, (mask_token_id,))
        return cls(info, control_token_ids=reserved, **options)

    def __init__(
        self,
        tokenizer_info,
        *,
        property_order="schema",
        depth=4,
        horizon=32,
        control_token_ids=(),
        cache_size=DEFAULT_SCHEMA_CACHE_SIZE,
        max_any_order_fields=None,
        _device_resources=None,
    ):
        self.tokenizer_info = tokenizer_info
        self.vocab_size = tokenizer_info.vocab_size
        self.stops = tuple(tokenizer_info.stop_token_ids)
        if not self.stops:
            raise ValueError("the tokenizer needs at least one stop token ID")
        if type(horizon) is not int or not 1 <= horizon <= 256:
            raise ValueError("horizon must be between 1 and 256")
        validate_any_order_limit(max_any_order_fields)
        self.max_any_order_fields = max_any_order_fields
        self.horizon = horizon
        self._control_ids = frozenset(control_token_ids)
        self.profile = replace(
            ADAPTIVE_KIMI_SCHEMA_PROFILE,
            property_order=property_order,
            max_nesting_depth=depth,
            max_generic_nesting_depth=depth,
        )
        self.profile.validate()
        self._vocabs = {}
        self._physical_markers = {}
        self._thinking = {}
        self._lock = RLock()
        self._device_resources = (
            _device_resources if _device_resources is not None else DeviceResources()
        )
        # A compiler must release its cache when its engine drops the last reference.
        self._build_cached = lru_cache(maxsize=cache_size)(partial(type(self)._build, proxy(self)))

    @cached_property
    def _decoded(self):
        return {i: piece for i, piece in enumerate(self.tokenizer_info.decoded_vocab) if piece}

    @cached_property
    def _pieces(self):
        excluded = self._control_ids.union(self.stops, self.tokenizer_info.special_token_ids)
        return {i: piece for i, piece in self._decoded.items() if i not in excluded}

    def compile_json_schema(self, schema, *, thinking=None):
        """Compile a JSON Schema object, boolean schema, or serialized schema."""
        return self.compile_schema(schema, thinking=thinking)

    def compile_grammar(self, grammar: Grammar, *, thinking=None):
        """Use the native grammar's byte language and this compiler's token and stop IDs."""
        if not isinstance(grammar, Grammar):
            raise TypeError("expected an xgrammar.Grammar")
        with self._lock:
            return self._cached(_GrammarInput(id(grammar), grammar), "json", (), 0, 256, thinking)

    def compile_tool_calls(
        self, tools, *, protocol, marker_ids=None, start_index=0, max_new_tokens=256, thinking=None
    ):
        """Accept OpenAI function definitions or name/parameters mappings in declaration order."""
        functions = [t["function"] if t.get("type") == "function" else t for t in tools]
        names = [f["name"] for f in functions]
        if (
            not names
            or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("tools must have distinct nonempty names")
        wire = {"kimi": "kimi_tool_call", "gemma": "tool_call", "json": "json_calls"}[protocol]
        return self.compile_schema(
            call_schema(functions),
            output_format=wire,
            native_marker_ids=marker_ids,
            native_start_index=start_index,
            native_max_new_tokens=max_new_tokens,
            thinking=thinking,
        )

    def compile_schema(
        self,
        schema,
        *,
        output_format="json",
        native_marker_ids=None,
        native_start_index=0,
        native_max_new_tokens=256,
        thinking=None,
    ):
        if isinstance(schema, str):
            schema = json.loads(schema)
        if not isinstance(schema, (dict, bool)):
            raise TypeError("expected a JSON Schema object or boolean")
        text = json.dumps(schema, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        markers = tuple(sorted((native_marker_ids or {}).items()))
        with self._lock:
            return self._cached(
                text, output_format, markers, native_start_index, native_max_new_tokens, thinking
            )

    def _cached(self, document, wire, markers, start, budget, thinking):
        self._device_resources.check_open()
        if thinking is None:
            return self._build_cached(document, wire, markers, start, budget)
        if thinking not in FORMATS:
            raise ValueError("thinking must select the llada or gemma channel")
        if thinking not in self._thinking:
            fmt = FORMATS[thinking]
            pair = self._marker_ids((fmt.opening, fmt.closing), ())
            if len(pair) != 2:
                raise ValueError("thinking requires both physical channel markers in the tokenizer")
            self._thinking[thinking] = BoundThinking(
                fmt, pair[fmt.opening], pair[fmt.closing], self._decoded
            )
        return self._build_cached(document, wire, markers, start, budget, self._thinking[thinking])

    def clear_cache(self):
        with self._lock:
            self._build_cached.cache_clear()

    def close(self):
        """Release cached grammars and this runtime's reusable CUDA storage."""
        with self._lock:
            self._device_resources.close()
            self._build_cached.cache_clear()
            self._vocabs.clear()
            self._thinking.clear()
            self._physical_markers.clear()
            self.__dict__.pop("_decoded", None)
            self.__dict__.pop("_pieces", None)

    def _marker_ids(self, required, supplied):
        if supplied:
            return dict(supplied)
        key = tuple(required)
        if key in self._physical_markers:
            return self._physical_markers[key]
        found = {}
        expected = {text.encode(): text for text in required}
        for token, piece in self._decoded.items():
            if piece in expected:
                marker = expected[piece]
                if marker in found:
                    raise ValueError(f"ambiguous {marker} token, provide marker_ids")
                found[marker] = token
        self._physical_markers[key] = found
        return found

    def _vocabulary(self, kind, markers, thinking=None):
        key = kind, tuple(sorted(markers.items())), thinking
        if key in self._vocabs:
            return self._vocabs[key]
        extra = thinking.controls if thinking else {}
        ids = (*markers.values(), *extra)
        if len(set(ids)) != len(ids) or any(
            type(t) is not int or not 0 <= t < self.vocab_size or t in self.stops for t in ids
        ):
            raise ValueError("physical marker IDs must be distinct from one another and the stops")
        if any(self._decoded.get(token) != text.encode() for text, token in markers.items()):
            raise ValueError("physical markers must match their tokenizer spellings")
        ordinary = {i: p for i, p in self._pieces.items() if i not in ids}
        if kind == "kimi_tool_call":
            role = markers.get(ROLE_END)
            vocab = prepare_counter_vocabulary(
                ordinary,
                pad_token_id=self.stops[0],
                control_token_ids={key: markers[key] for key in KIMI_MARKERS},
                role_end_token_id=role,
                thinking=thinking,
            )
        else:
            if kind == "tool_call":
                ordinary = {i: p for i, p in ordinary.items() if not any(b >= 0xF5 for b in p)}
                ordinary.update({t: SYMBOLS[s] for s, t in markers.items()})
            pieces = {i: encode_ordinary(p) for i, p in ordinary.items()}
            pieces.update({t: bytes((1, int(t != self.stops[0]))) for t in self.stops})
            pieces.update(extra)
            ordered = tuple(sorted(pieces))
            vocab = Vocabulary([pieces[i] for i in ordered])
            vocab.model_mapping = TokenMapping(ordered)
        self._vocabs[key] = vocab
        return vocab

    def _build(self, text, wire, markers, start, budget, thinking=None):
        if isinstance(text, _GrammarInput):
            from .xgrammar_ext import from_grammar

            builder = _RTNBuilder.for_parameters()
            rule = from_grammar(text.grammar, builder)
            return self._prepare_graph(builder, rule, "json", (), text.grammar, thinking)
        schema = json.loads(text)
        if self.profile.property_order == "any" and self.max_any_order_fields is not None:
            check_any_order_fields(schema, self.max_any_order_fields)
        if wire == "kimi_tool_call":
            markers = self._marker_ids((*KIMI_MARKERS, ROLE_END), markers)
            if not set(KIMI_MARKERS).issubset(markers) or set(markers) - {*KIMI_MARKERS, ROLE_END}:
                raise ValueError(
                    "Kimi requires five physical tool markers and an optional role-end marker"
                )
            pairs = [
                (name, branch["properties"]["parameters"])
                for branch in tool_branches(schema)
                for name in branch_names(branch)
            ]
            stack = compile_kimi_counter(
                pairs,
                profile=self.profile,
                start_index=start,
                max_new_tokens=budget,
                prepared_vocabulary=self._vocabulary(wire, markers, thinking),
                first_canvas_horizon=self.horizon,
                thinking=thinking.format if thinking else None,
            )
            return CompiledGrammar(
                stack,
                self.vocab_size,
                self.stops[:1],
                wire,
                thinking=thinking,
                _device_resources=self._device_resources,
            )
        grammar = None
        if wire == "tool_call":
            from ._impl.dconstrain._api.frontends.gemma_tools import build_tools_rtn

            markers = validate_marker_ids(self._marker_ids((*MARKERS, *CHANNEL_MARKERS), markers))
            if thinking:
                markers = {name: markers[name] for name in MARKERS}
            builder, root, _, _ = build_tools_rtn(
                schema,
                self.profile,
                native_marker_ids=markers,
                implicit_end=thinking is not None and thinking.format == GEMMA,
            )
        elif wire in ("json", "json_calls"):
            if markers:
                raise ValueError("plain JSON has no physical tool markers")
            if wire == "json_calls":
                from ._impl.dconstrain._api.frontends.json_calls import build_calls_rtn

                builder, root = build_calls_rtn(schema, self.profile)
            else:
                builder = _RTNBuilder.for_parameters()
                if self.profile.property_order == "schema":
                    from .xgrammar_ext.stack_program import fixed_schema

                    grammar, root = fixed_schema(text, self.profile.max_nesting_depth, builder)
                else:
                    from ._schema_program import native_schema_rule

                    root = native_schema_rule(schema, self.profile, builder=builder)
        else:
            raise ValueError(f"unsupported DLM output format {wire!r}")
        return self._prepare_graph(builder, root, wire, markers, grammar, thinking)

    def _prepare_graph(self, builder, root, wire, markers, grammar=None, thinking=None):
        raw = marshal_rtn(
            builder,
            root,
            byte_envelope=True,
            alternate_stop=len(self.stops) > 1,
            thinking=thinking.format if thinking else None,
            implicit_tool=getattr(builder, "thought_tool_entry", None),
        )
        return self._prepare(raw, wire, markers, grammar, thinking)

    def _prepare(self, raw, wire, markers, grammar=None, thinking=None):
        program = Program(raw, raw=True)
        vocab = self._vocabulary(wire, dict(markers), thinking)
        projected = program.prepare_tokens(vocab)
        stack = StackSchema(
            program, vocab, projected, vocab.model_mapping.token_ids, self.profile, {}
        )
        stack.prepare_windows(self.horizon)
        implicit = (
            markers[MARKERS[0]]
            if thinking and thinking.format == GEMMA and wire == "tool_call"
            else None
        )
        return CompiledGrammar(
            stack,
            self.vocab_size,
            self.stops,
            wire,
            grammar,
            thinking,
            implicit,
            self._device_resources,
        )
