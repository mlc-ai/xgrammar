"""Compile reusable DLM programs independently of the engine and model sampler."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from threading import Lock

from ..grammar import Grammar
from ._compilation import Compilation, CompilationCache, CompilationPool, prefill_overlap
from ._device_resources import DeviceResources
from ._formats import TOOL_FORMATS, TOOL_WIRES, build_tool_program
from ._formats.schema import SyntaxProfile, call_schema, native_schema_rules
from ._impl.rtn import _RTNBuilder, encode_ordinary, marshal_rtn
from ._impl.stack_compiler.runtime import StackRequest, StackSchema, Vocabulary
from .limits import check_any_order_fields, validate_any_order_limit
from .thinking import FORMATS, BoundThinking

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
    answer_start: int | None = None

    @cached_property
    def _cuda_mask_id(self):
        admitted = self._stack.vocabulary.local_ids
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
    """Compile once per key. Submit before prefill and resolve before constrained decode.

    max_threads bounds background builds. Synchronous callers run cache misses
    inline. Both paths share in-flight results and the completed-grammar LRU.
    """

    @classmethod
    def from_huggingface(
        cls,
        tokenizer,
        *,
        vocab_size,
        stop_token_ids=None,
        mask_token_id=None,
        control_token_ids=(),
        **options,
    ):
        """Share the byte vocabulary across engines. Renoising models need no mask ID."""
        from .adapters.huggingface.tokenizer import tokenizer_info

        stops = None if stop_token_ids is None else tuple(stop_token_ids)
        reserved = set(tokenizer.all_special_ids).union(control_token_ids)
        if mask_token_id is not None:
            if type(mask_token_id) is not int or not 0 <= mask_token_id < vocab_size:
                raise ValueError("the mask must be a physical token ID")
            reserved.add(mask_token_id)
        info = tokenizer_info(tokenizer, vocab_size=vocab_size, stop_token_ids=stops)
        if mask_token_id in info.stop_token_ids:
            raise ValueError("the mask must be distinct from the stops")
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
        max_threads=None,
        _device_resources=None,
        _compilation_pool=None,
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
        self.profile = SyntaxProfile(property_order, depth)
        self._vocabs = {}
        self._physical_markers = {}
        self._thinking = {}
        self._lock = Lock()  # Tokenizer construction only. Never wait on a job under this lock.
        self._owns_devices = _device_resources is None
        self._device_resources = _device_resources or DeviceResources()
        self.prefill_overlap = prefill_overlap()
        self._owns_pool = _compilation_pool is None
        self._pool = _compilation_pool or CompilationPool(max_threads)
        self._cache = CompilationCache(cache_size, self._pool)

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

    def submit_json_schema(self, schema, *, thinking=None) -> Compilation:
        return self.submit_schema(schema, thinking=thinking)

    def compile_grammar(self, grammar: Grammar, *, thinking=None):
        """Use the native grammar's byte language and this compiler's token and stop IDs."""
        return self._grammar(grammar, thinking, False).result()

    def submit_grammar(self, grammar: Grammar, *, thinking=None) -> Compilation:
        return self._grammar(grammar, thinking, True)

    def _grammar(self, grammar, thinking, background):
        if not isinstance(grammar, Grammar):
            raise TypeError("expected an xgrammar.Grammar")
        key = (_GrammarInput(id(grammar), grammar), "json", (), 0, 256, thinking)
        return self._cache.request(key, self._build, background=background)

    def compile_tool_calls(
        self, tools, *, protocol, marker_ids=None, start_index=0, max_new_tokens=256, thinking=None
    ):
        """Accept OpenAI function definitions or name/parameters mappings in declaration order."""
        return self._tools(
            False,
            tools,
            protocol=protocol,
            marker_ids=marker_ids,
            start_index=start_index,
            max_new_tokens=max_new_tokens,
            thinking=thinking,
        ).result()

    def submit_tool_calls(self, tools, **options) -> Compilation:
        """Snapshot tool definitions using the same options as compile_tool_calls."""
        return self._tools(True, tools, **options)

    def _tools(
        self,
        background,
        tools,
        *,
        protocol,
        marker_ids=None,
        start_index=0,
        max_new_tokens=256,
        thinking=None,
    ):
        return self._schema(
            background,
            call_schema(tools),
            output_format=TOOL_WIRES[protocol],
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
        """Compile a schema in the specified output format, in the calling thread."""
        return self._schema(
            False,
            schema,
            output_format=output_format,
            native_marker_ids=native_marker_ids,
            native_start_index=native_start_index,
            native_max_new_tokens=native_max_new_tokens,
            thinking=thinking,
        ).result()

    def submit_schema(self, schema, **options) -> Compilation:
        """Start CPU compilation without waiting for prefill or initializing CUDA."""
        return self._schema(True, schema, **options)

    def prepare_schema(self, schema, **options) -> Compilation:
        """Admit a host request. With overlap disabled, surface errors immediately."""
        job = self._schema(self.prefill_overlap, schema, **options)
        if not self.prefill_overlap:
            job.result()
        return job

    def _schema(
        self,
        background,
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
        # Snapshot mutable caller data. The declaration order is significant.
        text = json.dumps(schema, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        markers = tuple(sorted((native_marker_ids or {}).items()))
        if any(type(token) is not int for _, token in markers):
            raise ValueError("physical marker IDs must be integers")
        if type(native_start_index) is not int or type(native_max_new_tokens) is not int:
            raise ValueError("the tool index and output budget must be integers")
        # Output budget and counter offset affect the language only for numbered calls.
        fmt = TOOL_FORMATS.get(output_format)
        if fmt is None or not fmt.numbered:
            native_start_index, native_max_new_tokens = 0, 256
        key = (text, output_format, markers, native_start_index, native_max_new_tokens, thinking)
        return self._cache.request(key, self._build, background=background)

    def _bind_thinking(self, thinking):
        if thinking is None:
            return None
        if thinking not in FORMATS:
            raise ValueError(f"unsupported thinking channel {thinking!r}")
        if thinking not in self._thinking:
            fmt = FORMATS[thinking]
            pair = self._marker_ids((fmt.opening, fmt.closing), ())
            if len(pair) != 2:
                raise ValueError("thinking requires both physical channel markers in the tokenizer")
            self._thinking[thinking] = BoundThinking(
                fmt, pair[fmt.opening], pair[fmt.closing], self._decoded
            )
        return self._thinking[thinking]

    def clear_cache(self):
        self._cache.clear()

    def close(self):
        """Drain CPU tasks before releasing the tokenizer and reusable CUDA storage."""
        self._cache.close()
        if self._owns_pool:
            self._pool.close()
        with self._lock:
            if self._owns_devices:
                self._device_resources.close()
            self._vocabs.clear()
            self._thinking.clear()
            self._physical_markers.clear()
            self.__dict__.pop("_decoded", None)
            self.__dict__.pop("_pieces", None)

    def _marker_ids(self, required, supplied):
        if supplied or not required:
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

    def _vocabulary(self, fmt, markers, thinking):
        # Plain JSON and JSON tool calls share the same tokenizer projection.
        encode = fmt.encode if fmt else None
        key = encode, tuple(sorted(markers.items())), thinking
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
        ordinary = {i: p for i, p in self._pieces.items() if i not in ids} if ids else self._pieces
        if encode:
            pieces = encode(ordinary, markers, self.stops)
        else:
            pieces = {i: encode_ordinary(p) for i, p in ordinary.items()}
        if fmt is None or fmt.byte_envelope:
            pieces.update({t: bytes((1, int(t != self.stops[0]))) for t in self.stops})
        pieces.update(extra)
        vocab = Vocabulary(pieces)
        self._vocabs[key] = vocab
        return vocab

    def _build(self, text, wire, markers, start, budget, thinking):
        self._device_resources.check_open()
        fmt = TOOL_FORMATS.get(wire)
        if fmt is None and wire != "json":
            raise ValueError(f"unsupported DLM output format {wire!r}")
        # Only tokenizer-wide assets require mutual exclusion.
        with self._lock:
            channel = self._bind_thinking(thinking)
            if fmt is not None:
                ids = self._marker_ids(fmt.required + fmt.optional, markers)
                markers = fmt.markers(ids, channel)
            elif markers:
                raise ValueError("plain JSON has no physical tool markers")
            vocab = self._vocabulary(fmt, dict(markers), channel)

        order = self.profile.property_order
        depth = self.profile.max_nesting_depth
        alternate = len(self.stops) > 1
        if order == "any" and self.max_any_order_fields is not None and isinstance(text, str):
            check_any_order_fields(json.loads(text), self.max_any_order_fields)
        grammar = None
        implicit = False
        if fmt is not None:
            worker = self._pool.tool_worker
            build = worker.build if worker is not None else build_tool_program
            raw, implicit = build(
                wire, text, order, depth, tuple(markers), start, budget, thinking, alternate
            )
        else:
            builder = _RTNBuilder.for_parameters()
            if isinstance(text, _GrammarInput):
                from .xgrammar_ext import from_grammar

                grammar = text.grammar
                root = from_grammar(grammar, builder)
            elif order == "schema":
                from .xgrammar_ext.stack_program import fixed_schema

                grammar, root = fixed_schema(text, depth, builder)
            else:
                rules = native_schema_rules([(0, json.loads(text))], self.profile, builder=builder)
                root = rules[0]
            raw = marshal_rtn(
                builder,
                root,
                byte_envelope=True,
                alternate_stop=alternate,
                thinking=channel.format if channel else None,
            )

        envelope = fmt is None or fmt.byte_envelope
        return CompiledGrammar(
            StackSchema(raw, vocab, self.profile, self.horizon),
            self.vocab_size,
            self.stops if envelope else self.stops[:1],
            wire,
            grammar,
            channel,
            implicit_tool_end=markers[fmt.required[0]] if implicit else None,
            answer_start=markers[fmt.required[0]] if not envelope else None,
            _device_resources=self._device_resources,
        )
