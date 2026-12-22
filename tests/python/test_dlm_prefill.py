"""Compiler admission, host-independent decoding and adapter contracts."""

import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from threading import Barrier, Event, get_ident

import pytest

import xgrammar as xgr

pytest.importorskip("xgrammar.dlm")
from xgrammar.dlm import GrammarCompiler
from xgrammar.dlm._native_library import find_parameters_library, find_stack_library

pytestmark = pytest.mark.skipif(
    not find_stack_library() or not find_parameters_library(), reason="DLM extensions not built"
)

SCHEMA = {"type": "integer", "enum": [1]}


def info():
    return xgr.TokenizerInfo([bytes([x]) for x in range(128)] + [b"<eos>"], stop_token_ids=[128])


@pytest.fixture
def compiler():
    c = GrammarCompiler(info(), max_threads=2, horizon=2)
    yield c
    c.close()


def slow_compile(monkeypatch, compiler):
    started, release = Event(), Event()
    built = []
    original = compiler._build

    def build(*args):
        built.append(get_ident())
        started.set()
        assert release.wait(10), "compilation blocked prefill"
        return original(*args)

    monkeypatch.setattr(compiler, "_build", build)
    return started, release, built


def test_duplicate_request_isolation_and_snapshot(monkeypatch, compiler):
    started, release, built = slow_compile(monkeypatch, compiler)
    data = {"type": "integer", "enum": [1]}
    a = compiler.submit_json_schema(data)
    assert started.wait(5)
    data["enum"][0] = 2
    b = compiler.submit_schema(SCHEMA)
    assert not b.done() and not a.cache_hit and not b.cache_hit
    with pytest.raises(FutureTimeout):
        b.result(timeout=0)
    del a
    release.set()
    grammar = b.result(timeout=5)
    assert len(built) == 1 and built[0] != get_ident()
    assert compiler.compile_json_schema(SCHEMA) is grammar
    assert compiler.submit_schema(SCHEMA).cache_hit
    assert compiler.compile_json_schema(data) is not grammar
    left, right = grammar.new_decoder(), grammar.new_decoder()
    try:
        left.prepare_block(2, require_complete=True)
        left.commit([ord("1"), 128])
        assert left.complete and not right.complete
    finally:
        left.close()
        right.close()


def test_unrelated_builds_and_cache_hits_do_not_serialize(monkeypatch, compiler):
    ready = compiler.compile_json_schema(True)
    original = compiler._build
    gate = Barrier(3, timeout=8)
    release = Event()

    def build(*args):
        gate.wait()
        assert release.wait(8)
        return original(*args)

    monkeypatch.setattr(compiler, "_build", build)
    a = compiler.submit_schema(SCHEMA)
    b = compiler.submit_schema({"const": "b"})
    try:
        gate.wait()
        assert compiler.compile_json_schema(True) is ready
    finally:
        release.set()
    assert a.result(5) is not b.result(5)


def test_reset_during_compilation_cannot_repopulate_cache(monkeypatch, compiler):
    started, release, built = slow_compile(monkeypatch, compiler)
    old = compiler.submit_schema(SCHEMA)
    assert started.wait(5)
    compiler.clear_cache()
    new = compiler.submit_schema(SCHEMA)
    release.set()
    assert new.result(5) is not old.result(5)
    assert compiler.compile_schema(SCHEMA) is new.result()
    assert len(built) == 2


def test_error_does_not_poison_cache(monkeypatch, compiler):
    original = compiler._build
    with monkeypatch.context() as mp:

        def fail(*args):
            raise ValueError("bad grammar")

        mp.setattr(compiler, "_build", fail)
        with pytest.raises(ValueError, match="bad grammar"):
            compiler.submit_schema(SCHEMA).result(5)
    assert compiler._build == original
    assert compiler.compile_schema(SCHEMA).output_format == "json"


def test_close_drains_and_prevents_reuse(monkeypatch, compiler):
    started, release, _ = slow_compile(monkeypatch, compiler)
    pending = compiler.submit_schema(SCHEMA)
    assert started.wait(5)
    with ThreadPoolExecutor(max_workers=1) as executor:
        closing = executor.submit(compiler.close)
        release.set()
        closing.result(timeout=10)
    assert pending.done()
    with pytest.raises(RuntimeError, match="closed"):
        compiler.submit_schema(SCHEMA)
    with pytest.raises(RuntimeError, match="closed"):
        pending.result().new_decoder()


def test_async_tool_calls_and_grammar(compiler):
    tools = [{"name": "a", "parameters": {"type": "object", "properties": {}}}]
    result = compiler.submit_tool_calls(tools, protocol="json")
    assert result.result(5) is compiler.compile_tool_calls(tools, protocol="json")
    grammar = xgr.Grammar.from_ebnf('root ::= "abc"')
    compiled = compiler.submit_grammar(grammar).result(5)
    assert compiled is compiler.compile_grammar(grammar)
    assert compiler.compile_grammar(xgr.Grammar.from_ebnf('root ::= "abc"')) is not compiled


@pytest.mark.thread_unsafe
def test_worker_limit(monkeypatch):
    monkeypatch.setenv("XGRAMMAR_DLM_COMPILE_THREADS", "0")
    with pytest.raises(ValueError, match="positive"):
        GrammarCompiler(info())
    c = GrammarCompiler(info(), max_threads=1, cache_size=0)
    try:
        assert c.submit_schema(SCHEMA).result(5) is not c.submit_schema(SCHEMA).result(5)
    finally:
        c.close()


# Independent grammar programs may share the same immutable token projection.
def test_lru_and_synchronous_build_share_a_ticket():
    c = GrammarCompiler(info(), max_threads=1, cache_size=1)
    try:
        first = c.compile_schema(SCHEMA)
        hot = c.submit_json_schema(SCHEMA)
        assert hot.cache_hit and hot.result() is first
        assert hot.compile_seconds >= 0
        c.submit_json_schema({"const": False}).result(5)
        other = c.submit_schema(SCHEMA)
        assert not other.cache_hit and other.result(5) is not first
    finally:
        c.close()


@pytest.mark.thread_unsafe
def test_sglang_prefill_and_error_boundary(monkeypatch, compiler):
    """Exercise both scheduler interfaces without requiring SGLang in a CPU wheel."""
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    class Backend:
        def __init__(self):
            self.executor = ThreadPoolExecutor(max_workers=1)

        def _init_value_dispatch(self, key, reasoning):
            return self.dispatch_json(key[1])

    class Handle:
        def maybe_init_reasoning(self, enabled):
            pass

    base = SimpleNamespace(
        BaseGrammarBackend=Backend,
        BaseGrammarObject=Handle,
        GrammarStats=SimpleNamespace,
        InvalidGrammarObject=ValueError,
        INVALID_GRAMMAR_OBJ=None,
    )
    modules = {
        "sglang.srt.constrained.base_grammar_backend": base,
        "sglang.srt.managers.req_types": SimpleNamespace(
            FINISH_ABORT=lambda *args: args, FINISH_MATCHED_TOKEN=None
        ),
        "sglang.srt.distributed.parallel_state": SimpleNamespace(
            get_tp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1)
        ),
        "sglang.srt.dllm.utils": SimpleNamespace(get_block_size=None, load_algorithm_config=None),
    }
    with patch.dict(sys.modules, modules):
        from xgrammar.dlm.adapters.sglang.backend import _LLaDAGrammarBackend
        from xgrammar.dlm.adapters.sglang.joint_threshold import JsonBackend
        from xgrammar.dlm.adapters.sglang.llada_window import LLaDAWindow, _Row

    class Owner:
        seqlen = 1
        output_ids = []
        sampling_params = SimpleNamespace(max_new_tokens=2)

        def request_finish(self, reason):
            self.reason = reason

    key = ("json", '{"type":"integer","enum":[1]}')
    algorithm = SimpleNamespace(block_size=2, mask_id=120, delete_token_id=121, split_token_id=122)
    owner = Owner()
    monkeypatch.setattr(compiler, "prefill_overlap", True)
    started, release, built = slow_compile(monkeypatch, compiler)
    backend = JsonBackend(None, compiler, 64)
    fork = _LLaDAGrammarBackend(None, None, 129, None, SimpleNamespace(close=lambda: None))
    fork.compiler = compiler
    try:
        window, ready = backend.get_cached_or_future_value(key, False)
        assert ready and started.wait(5)
        handle, ready = fork.get_cached_or_future_value(key, False)
        assert ready and not window.job.done() and not handle.job.done()
        window.bind_dllm_request(owner)
        assert window._open(algorithm, {"prompt_len": 2}) == slice(2, 2)
        assert window.decoder is None and handle.decoder is None
        release.set()
        window._open(algorithm, {"prompt_len": 0})
        handle.prepare(2, True, 2)
        assert len(built) == 1 and window.decoder is not handle.decoder
        assert window.decoder.grammar is handle.decoder.grammar
        handle.retire()
        window.decoder.close()

        # The scheduler knows the output cap at admission. Numbered tools
        # must not start a second compile on the first decode window.
        numbered = ("json", '{"x-xgrammar-dlm-format":"kimi_tool_call"}')
        with patch.object(compiler, "prepare_schema", return_value=window.job) as submit:
            tool, ready = fork.get_cached_or_future_value(numbered, False, max_new_tokens=128)
            assert ready
            tool.prepare(2, False, 128)
            submit.assert_called_once_with(
                {}, output_format="kimi_tool_call", native_max_new_tokens=128, thinking=None
            )
            tool.retire()

        # A late compile error must abort the request without publishing its draft.
        def fail(*args):
            raise RuntimeError("invalid schema")

        monkeypatch.setattr(compiler, "_build", fail)
        bad, ready = backend.get_cached_or_future_value(("json", "false"), False)
        assert ready
        bad.bind_dllm_request(owner)
        state = {"prompt_len": 0}
        canvas = torch.full((2,), 120, dtype=torch.long)
        scores = torch.zeros(2, 129)
        _, indices = bad.project_dllm_step(
            algorithm, state, canvas, scores, canvas.clone(), canvas.eq(120)
        )
        assert not indices.numel() and state["finished"]
        batch = SimpleNamespace(input_ids=canvas)
        assert not bad.seal_dllm_block(algorithm, state, batch, scores, 0, True)
        assert bad.seal_dllm_block(algorithm, state, batch, scores, 0, True)
        assert owner.reason[0] == "invalid schema" and owner.finished_len == 0

        # In the release scheduler a rejected row never obtained a decoder.
        # Padding its physical KV window must not abort another row's commit.
        broken, _ = fork.get_cached_or_future_value(("json", "false"), False)
        healthy, _ = fork.get_cached_or_future_value(key, False)
        healthy.prepare(2, True, 2)
        with pytest.raises(ValueError, match="invalid schema"):
            broken.prepare(2, True, 2)
        algorithm._reserved = (120, 121, 122)
        rows = [_Row(broken, 0, 2), _Row(healthy, 0, 2)]
        ids = torch.tensor([[120, 120], [ord("1"), 128]])
        win = LLaDAWindow(
            algorithm,
            True,
            None,
            None,
            SimpleNamespace(return_step_maps=False),
            ids,
            rows,
            [owner, owner],
            None,
        )
        win.failed[0] = True
        win.preview(torch.zeros(2, 2, 129))
        assert win.wire[0].tolist() == [128, 128, -1, 1]
        assert len(win.commits) == 1 and win.commits[0].apply()
        broken.retire()
        healthy.retire()
    finally:
        release.set()
        fork.close()
        backend.close()


def test_vllm_defers_until_selected_and_releases_pending_slots(monkeypatch, compiler):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from xgrammar.dlm.adapters.vllm.diffusion_gemma import DiffusionGemmaWindowPolicy

    tok = Mock(pad_token_id=None, bos_token_id=None, unk_token_id=None)
    names = []

    def encode(text, **kwargs):
        names.append(text)
        return [len(names) - 1]

    tok.encode.side_effect = encode
    tok.convert_ids_to_tokens.side_effect = names.__getitem__
    policy = DiffusionGemmaWindowPolicy(
        tok, width=2, vocab_size=129, discard_logprobs=lambda slot: None
    )
    monkeypatch.setattr(compiler, "prefill_overlap", True)
    policy.compiler = Mock(return_value=compiler)
    params = SimpleNamespace(
        extra_args={
            "xgrammar_dlm": {"schema": SCHEMA, "protocol": "json", "enable_thinking": False}
        },
        stop=None,
        min_tokens=0,
        stop_token_ids=[],
        ignore_eos=False,
        eos_token_id=128,
        max_tokens=4,
    )
    request = SimpleNamespace(
        req_id="one",
        sampling_params=params,
        prompt_token_ids=[11],
        prefill_token_ids=[11, ord("1")],
    )
    started, release, built = slow_compile(monkeypatch, compiler)
    try:
        native = Mock()
        policy.admit(0, request, 32, native)
        assert not names
        assert started.wait(5) and native.called and policy.by_slot[0].decoder is None
        request.req_id = "two"
        policy.admit(1, request, 32, native)
        policy.release("one")
        assert 0 not in policy.by_slot and policy.plan_tile(torch.tensor([0])) is None
        live = policy.by_slot[1]
        assert live.decoder is None
        release.set()
        plan = policy.plan_tile(torch.tensor([1]))
        live = policy.by_slot[1]
        assert plan is not None and len(built) == 1 and live.decoder is not None
        assert live.remaining == 3 and live.committed_windows == live.emitted_windows == 1
        # A resumed row can publish its next block using either sampler interface.
        slots = torch.tensor([1])
        scores = torch.zeros(1, 2, 129)
        noise = torch.zeros(1, 2, dtype=torch.long)
        tape = torch.tensor([[128, 128]])
        canvas = torch.zeros(2, 2, dtype=torch.long)
        argmax = canvas.clone()
        argmax[1] = tape[0]
        mask = torch.ones_like(tape, dtype=torch.bool)
        ready = torch.tensor([True])
        publish = Mock()
        plan.finish(
            (scores, scores, tape, noise, mask, ready, ready),
            slots,
            torch.tensor([0]),
            torch.tensor([2]),
            canvas,
            argmax,
            slots,
            ready,
            canvas.clone(),
            slots.clone(),
            publish,
            [2],
            [0],
        )
        assert live.decoder.complete and live.committed_windows == 2
        assert canvas[1].tolist() == [128, 128] and canvas[0].tolist() == [0, 0]
        publish.assert_called_once_with(1, 2)
        plan.abort()
        assert not policy.by_slot and not policy.slots

        params.extra_args["xgrammar_dlm"]["schema"] = {"const": 2}
        request.req_id = "invalid-replay"
        policy.admit(1, request, 32, native)
        for _ in range(2):
            with pytest.raises(ValueError):
                policy.plan_tile(torch.tensor([1]))
        policy.release(request.req_id)
        assert not policy.by_slot and not policy.slots
    finally:
        release.set()
        policy.close()


@pytest.mark.thread_unsafe
def test_prefill_switch_preserves_the_explicit_async_api(monkeypatch):
    monkeypatch.setenv("XGRAMMAR_DLM_PREFILL_OVERLAP", "0")
    c = GrammarCompiler(info(), horizon=2, max_threads=1)
    try:
        job = c.prepare_schema(SCHEMA)
        assert job.done() and not job.cache_hit
        assert c.prepare_schema(SCHEMA).cache_hit
        assert job.result() is c.compile_json_schema(SCHEMA)
        started, release, _ = slow_compile(monkeypatch, c)
        try:
            first = c.submit_schema({"const": 2})
            assert started.wait(5)
            second = c.submit_schema({"const": 3})
            assert not first.done() and not second.done()
        finally:
            release.set()
        assert first.result(5) is not second.result(5)
    finally:
        c.close()


@pytest.mark.parametrize("protocol", ["json", "gemma", "kimi"])
def test_tool_protocols_have_private_cursors_and_physical_markers(protocol):
    from xgrammar.dlm._formats import TOOL_FORMATS, TOOL_WIRES

    fmt = TOOL_FORMATS[TOOL_WIRES[protocol]]
    pieces = [bytes([i]) for i in range(128)] + [b"<eos>"] + [s.encode() for s in fmt.required]
    vocab = xgr.TokenizerInfo(pieces, stop_token_ids=[128])
    c = GrammarCompiler(vocab, horizon=4, control_token_ids=range(129, len(pieces)))
    tools = [
        {
            "name": "foo",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }
    ]
    try:
        gram = c.submit_tool_calls(tools, protocol=protocol).result(15)
        assert gram.output_format == TOOL_WIRES[protocol]
        varied = c.compile_tool_calls(tools, protocol=protocol, start_index=2, max_new_tokens=128)
        assert (gram is varied) == (protocol != "kimi")
        assert gram is c.compile_tool_calls(tools, protocol=protocol)
        a, b = gram.new_decoder(), gram.new_decoder()
        try:
            a.prepare_block(4)
            assert b.prepared is None
            if fmt.required:
                assert a.admits_native_claims([129, -1, -1, -1], ())
                assert not a.admits_native_claims([ord("<"), -1, -1, -1], ())
        finally:
            a.close()
            b.close()
    finally:
        c.close()


@pytest.mark.thread_unsafe
@pytest.mark.skipif(os.name != "posix", reason="optional POSIX worker")
def test_tool_worker_and_closed_pipe_fallback(monkeypatch):
    monkeypatch.setenv("XGRAMMAR_DLM_TOOL_FRONTEND", "process")
    monkeypatch.setenv("XGRAMMAR_DLM_PREFILL_OVERLAP", "1")
    c = GrammarCompiler(info(), horizon=2, cache_size=0)
    tools = [{"name": "read", "parameters": {"type": "object", "properties": {}}}]
    try:
        first = c.submit_tool_calls(tools, protocol="json").result(60)
        worker = c._pool.tool_worker
        assert worker.ready and worker.stop.alive
        worker.pipe.close()
        other = c.submit_tool_calls(tools, protocol="json").result(10)
        assert not worker.stop.alive and other is not first
        assert (
            first._stack.cached_head_graph.edges.tolist()
            == other._stack.cached_head_graph.edges.tolist()
        )
    finally:
        c.close()


@pytest.mark.parametrize("masked", [False, True])
def test_shared_step_seal_and_preempted_replay(compiler, masked, monkeypatch):
    """A new host supplies its proposal and the fallback for unselected positions."""
    import torch

    from xgrammar.dlm import ModelOutput

    grammar = compiler.prepare_schema(SCHEMA).result()
    decoder = grammar.new_decoder()
    restored = grammar.new_decoder()
    try:
        mask_id = 127
        scores = torch.zeros(2, 129)
        scores[0, ord("1")] = scores[1, 128] = 5
        canvas = torch.full((2,), mask_id, dtype=torch.long)
        native = ModelOutput(scores, torch.tensor([ord("1"), 128]), torch.tensor([True, False]))
        decoder.prepare_block(2, require_complete=True)
        step = decoder.step(
            native,
            canvas,
            torch.zeros_like(canvas, dtype=torch.bool),
            reserved_token_ids=(mask_id,),
        )
        draft = step.apply_to(canvas if masked else torch.zeros_like(canvas))
        assert draft.tolist() == [ord("1"), mask_id if masked else 0]
        fixed, tape, ticket = decoder.seal(
            scores,
            draft.int() if masked else draft,
            (mask_id,),
            mask_token_id=mask_id if masked else None,
        )
        assert fixed.tolist() == tape == [ord("1"), 128] and not decoder.complete
        assert ticket.apply() and decoder.complete
        with pytest.raises(RuntimeError):
            ticket.apply()
        with monkeypatch.context() as mp:
            mp.setattr(
                restored.cursor,
                "prepare_cpu",
                lambda *a, **k: pytest.fail("replay planned a new window"),
            )
            with pytest.raises(ValueError):
                restored.replay([ord("2")])
            assert not restored.replay([ord("1")])
        restored.prepare_block(1, require_complete=True)
        assert restored.commit([128])
    finally:
        decoder.close()
        restored.close()


def test_any_order_field_boundary_and_replay():
    fields = {"k%d" % i: {"const": i} for i in range(31)}
    schema = {
        "type": "object",
        "properties": dict(list(fields.items())[:30]),
        "additionalProperties": False,
        "required": ["k29"],
    }
    c = GrammarCompiler(info(), horizon=2, property_order="any")
    try:
        decoder = c.compile_schema(schema).new_decoder()
        try:
            assert not decoder.replay(b'{"k29":29')
            with pytest.raises(ValueError):
                decoder.replay(b',"k29":29')
            assert decoder.replay([ord("}"), 128])
        finally:
            decoder.close()
        with pytest.raises((RuntimeError, ValueError), match="max_any_order_properties"):
            c.compile_schema(dict(schema, properties=fields))
    finally:
        c.close()

    # The bitmask limit only applies to objects with arbitrary key order.
    c = GrammarCompiler(info(), horizon=2, property_order="schema")
    try:
        decoder = c.compile_schema(dict(schema, properties=fields)).new_decoder()
        try:
            assert decoder.replay(list(b'{"k29":29}') + [128])
        finally:
            decoder.close()
    finally:
        c.close()


@pytest.mark.parametrize("mask", [None, 127])
def test_hf_token_controls_and_batch_projection(monkeypatch, mask):
    from types import SimpleNamespace

    import torch

    from xgrammar.dlm import BatchDecoder, ModelOutput
    from xgrammar.dlm.adapters.huggingface import tokenizer as hf

    monkeypatch.setattr(hf, "tokenizer_info", lambda *a, **kw: info())
    c = GrammarCompiler.from_huggingface(
        SimpleNamespace(all_special_ids=[125]),
        vocab_size=129,
        stop_token_ids=[128],
        mask_token_id=mask,
        control_token_ids=(126,),
        horizon=2,
    )
    try:
        g = c.prepare_schema(SCHEMA).result()
        ids = g._stack.vocabulary.local_ids
        assert 125 not in ids and 126 not in ids and (127 in ids) == (mask is None)
        with BatchDecoder([g, g]) as batch:
            batch.prepare_block(2, require_complete=True)
            targets = torch.tensor([[ord("1"), 128]] * 2)
            scores = torch.zeros(2, 2, 129).scatter_(2, targets.unsqueeze(-1), 5)
            selected = torch.tensor([[True, False], [False, True]])
            canvas = torch.full_like(targets, mask if mask is not None else ord("0"))
            result = batch.step(
                ModelOutput(scores, targets, selected), canvas, torch.zeros_like(selected)
            )
            assert torch.equal(result.apply_to(canvas), torch.where(selected, targets, canvas))
            assert batch.commit(targets) == [True, True]
    finally:
        c.close()
