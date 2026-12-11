"""Bridge XGrammar's optimized parameter rules to DLM stack programs."""

from collections import deque
from functools import lru_cache
from struct import iter_unpack

from .._impl.dconstrain._core.grammars.json.actions import ChoiceOp, ChoiceSpec
from .._native_library import require_parameters_library


@lru_cache(maxsize=1)
def _module():
    lib_path = require_parameters_library()
    import tvm_ffi

    return tvm_ffi.load_module(str(lib_path))


def _tail_returns(count, ends, edges):
    """Find states that can only return through epsilon edges."""
    remaining = [0] * count
    parents = [[] for _ in range(count)]
    for source, target, kind, *_ in edges:
        remaining[source] += 1
        if kind == 0:
            parents[target].append(source)
    ready = deque(state for state in set(ends) if not remaining[state])
    tail = set(ready)
    while ready:
        for parent in parents[ready.popleft()]:
            remaining[parent] -= 1
            if not remaining[parent]:
                ready.append(parent)
                tail.add(parent)
    return tail


def _link_states(count, ends, edges):
    """Resolve unobservable single-target jumps introduced at native rule boundaries."""
    tail = _tail_returns(count, ends, edges)
    edges = [
        (s, a, 0, 0, 0, 0) if kind == 2 and t in tail else (s, t, kind, a, b, c)
        for s, t, kind, a, b, c in edges
    ]
    destinations = [None] * count
    for s, t, kind, *_ in edges:
        destinations[s] = t if kind == 0 and destinations[s] is None else -1
    for end in ends:
        destinations[end] = -1
    targets = list(range(count))
    for s in range(count):
        path = []
        v = s
        while destinations[v] is not None and destinations[v] >= 0:
            path.append(v)
            nxt, destinations[v] = destinations[v], -1
            v = nxt
        for vtx in path:
            targets[vtx] = targets[v]
    return targets, edges


def _repeat(builder, source, target, rule, lower, upper):
    count = lower if upper < 0 else upper
    if count + 1 > builder.max_states - len(builder.call_edges):
        raise ValueError(
            f"schema PDA RTN exceeded max_rtn_states={builder.max_states} during construction"
        )
    step = builder.state()
    builder.eps(source, step)
    for i in range(count):
        if i >= lower:
            builder.eps(step, target)
        nxt = builder.state()
        builder.call_edges[step].append((rule, nxt))
        step = nxt
    builder.eps(step, target)
    if upper < 0:
        builder.call_edges[step].append((rule, step))


def _inline_repeat_calls(builder, start):
    """Link a native zero-or-more rule directly to its caller's continuation."""
    calls = {}
    for pc in range(start, len(builder.call_edges)):
        row = builder.call_edges[pc]
        if len(row) == 1 and not (
            builder.byte_edges[pc] or builder.choice_edges[pc] or builder.epsilon_edges[pc]
        ):
            calls[pc] = row[0]
    # Such a rule can return immediately or call its body and come back to itself.
    loops = {
        pc: body for pc, (body, ret) in calls.items() if pc == ret and pc in builder.rule_accepts
    }
    for pc, (rule, ret) in calls.items():
        if rule in loops and pc not in builder.rule_accepts:
            builder.eps(pc, ret)
            builder.call_edges[pc][0] = (loops[rule], pc)


def compile_rules(documents, profile, builder, *, wire="json", argument_count=0):
    """Compile independent documents and bind their roots to one host stack program."""
    if not documents:
        return {}
    keys, texts = zip(*documents)
    lowered = _module()["compile_parameters"](
        list(texts),
        profile.property_order == "any",
        profile.whitespace == "json",
        profile.max_any_order_properties,
        wire == "gemma",
        argument_count,
        profile.max_nesting_depth,
        profile.max_generic_nesting_depth,
    )
    return _append(builder, keys, lowered)


def fixed_schema(text, depth, builder):
    from xgrammar import Grammar

    ast, lowered = _module()["fixed_schema"](text, depth)
    return Grammar.deserialize_json(str(ast)), _append(builder, (0,), lowered)[0]


def from_grammar(grammar, builder):
    """Consume an existing public XGrammar AST without reparsing its schema."""
    return _append(builder, (0,), _module()["lower_grammar"](grammar.serialize_json()))[0]


def _append(builder, keys, lowered):
    count, ends, entries, required, packed, wire_ports = lowered
    edges = list(iter_unpack("=6i", bytes(packed)))
    targets, edges = _link_states(count, ends, edges)
    start = len(builder.call_edges)
    live = {i: builder.state() for i, target in enumerate(targets) if i == target}
    states = [live[i] for i in targets]
    builder.rule_accepts.update(states[i] for i in ends)
    specs = [
        builder.choice_spec(ChoiceSpec(n, sum(1 << i for i in fields))) for n, *fields in required
    ]
    guards = ("push", "select_first", "select_next", "close")
    for src, dst, kind, a, b, c in edges:
        if src != targets[src]:
            continue
        source, target = states[src], states[dst]
        if kind == 0:
            builder.eps(source, target)
        elif kind == 1:
            for byte in range(a, b + 1):
                builder.byte(source, byte, target, container_delta=c)
        elif kind == 2:
            builder.call_edges[source].append((states[a], target))
        elif kind == 3:
            _repeat(builder, source, target, states[a], b, c)
        elif kind == 4:
            builder.choice(source, target, ChoiceOp(guards[a], specs[b], c))
        else:
            kind, literal = wire_ports[a]
            builder.wire_literal(str(kind), str(literal), source, target)
    _inline_repeat_calls(builder, start)
    roots = {}
    if len(keys) != len(entries):
        raise ValueError("keys and entries must have the same length")
    for key, entry in zip(keys, entries):
        rule = builder.rule()
        builder.call_edges[rule.start].append((states[entry], rule.accept))
        roots[key] = rule
    return roots
