// Cold, existential suffix certificates. No concrete stack, mask or request
// is enumerated. A failed certificate is inconclusive and uses the exact DFS.
// These two opcodes exist ONLY in verified completion proofs. They are never
// grammar transitions, serialized RTN instructions, or default env programs.
constexpr U completion_fill_next = 5, completion_fill_first = 6, completion_close_range = 7;
template <class Get, class Make>
U apply_completion_op(const Program& p, U env, const Op& op, Get get, Make make) {
  if (op.kind <= 4) return apply_environment_op(p, env, op, get, make);
  if (op.kind == completion_close_range) {
    if (!env || get(env).spec < op.spec || get(env).spec > U(op.field)) return NONE;
    return get(env).parent;
  }
  require(
      op.kind == completion_fill_next || op.kind == completion_fill_first,
      "invalid completion opcode"
  );
  if (!env || get(env).spec != op.spec) return NONE;
  const auto& frame = get(env);
  bool required = false, nonzero = false;
  for (auto word : p.specs.at(op.spec).required) required |= word != 0;
  for (auto word : frame.mask) nonzero |= word != 0;
  if (required && ((op.kind == completion_fill_next && !nonzero) ||
                   (op.kind == completion_fill_first && nonzero)))
    return NONE;
  return frame.parent;
}
struct CompletionCertificate {
  bool known = false;
  int64_t delta = 0, need = 0, maximum = 0;
  std::vector<Op> ops;
};
CompletionCertificate join_completion(
    const CompletionCertificate& a, const CompletionCertificate& b
) {
  CompletionCertificate out;
  if (!a.known || !b.known || a.ops.size() + b.ops.size() > 4096) return out;
  out.known = true;
  out.delta = a.delta + b.delta;
  out.need = std::max(a.need, b.need - a.delta);
  out.maximum = std::max(a.maximum, a.delta + b.maximum);
  out.ops = a.ops;
  out.ops.insert(out.ops.end(), b.ops.begin(), b.ops.end());
  return out;
}
struct CompletionMacro {
  U target;
  CompletionCertificate step;
};
struct CompletionStep {
  std::vector<std::pair<U, I>> bytes;
  U target = NONE;
  int64_t delta = 0, minimum = 0, maximum = 0;
};
struct CompletionCertificates {
  std::vector<CompletionCertificate> pc;
  std::vector<CompletionStep> fallback;
  uint64_t stored_ops = 0;
  uint64_t completion_loops = 0, completion_first_loops = 0, loop_analysis_work = 0,
           loop_analysis_passes = 0, completion_ranges = 0;
  explicit CompletionCertificates(const Program& p) {
    U n = p.nodes.size();
    pc.resize(n);
    fallback.resize(n);
    std::vector<std::pair<U, I>> single(n, {NONE, 0});
    for (U id = 0; id < n; ++id) {
      const auto& node = p.nodes[id];
      auto& step = fallback[id];
      step.target = id;
      for (const auto& edge : node.bytes)
        step.bytes.insert(step.bytes.end(), edge.second.begin(), edge.second.end());
      std::sort(step.bytes.begin(), step.bytes.end());
      step.bytes.erase(std::unique(step.bytes.begin(), step.bytes.end()), step.bytes.end());
      // Preserve the exact DFS alternative order; this sorting is invariant
      // across requests and must not be repeated for every concrete env.
      std::stable_sort(step.bytes.begin(), step.bytes.end(), [&](auto a, auto b) {
        return p.minimum[a.first] > p.minimum[b.first];
      });
      if (node.accept || !node.calls.empty() || !node.choices.empty() || p.minimum[id] == INF)
        continue;
      auto next = step.bytes;
      for (U target : node.eps) next.emplace_back(target, 0);
      std::sort(next.begin(), next.end());
      next.erase(std::unique(next.begin(), next.end()), next.end());
      if (next.size() == 1) single[id] = next[0];
    }
    // Linear functional-graph compression, retaining all intermediate depth
    // bounds. Closed cycles conservatively keep their original instructions.
    std::vector<uint8_t> done(n);
    std::vector<U> marks(n, NONE), path;
    for (U seed = 0; seed < n; ++seed) {
      if (done[seed]) continue;
      path.clear();
      U current = seed;
      while (!done[current] && marks[current] != seed) {
        marks[current] = seed;
        path.push_back(current);
        if (single[current].first == NONE) {
          done[current] = 1;
          break;
        }
        current = single[current].first;
      }
      if (!done[current]) {
        for (U id : path) done[id] = 1;
        continue;
      }
      for (auto it = path.rbegin(); it != path.rend(); ++it) {
        U id = *it;
        if (done[id]) continue;
        auto [next, delta] = single[id];
        const auto& suffix = fallback[next];
        auto& step = fallback[id];
        step.target = suffix.target;
        step.delta = int64_t(delta) + suffix.delta;
        step.minimum = std::min<int64_t>(0, int64_t(delta) + suffix.minimum);
        step.maximum = std::max<int64_t>(0, int64_t(delta) + suffix.maximum);
        done[id] = 1;
      }
    }
    std::vector<std::vector<CompletionMacro>> macros(n);
    // Exact OR of zero-field CLOSE guards with the same continuation. This
    // matters for protocol counter tags: choosing only one tag makes an
    // otherwise generic object-completion proof fail at its caller suffix.
    for (U source = 0; source < n; ++source) {
      std::map<U, std::vector<U>> groups;
      for (auto [target, op] : p.nodes[source].choices)
        if (op.kind == 3 && p.specs[op.spec].fields == 0) groups[target].push_back(op.spec);
      for (auto& entry : groups) {
        auto& ids = entry.second;
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        for (size_t begin = 0; begin < ids.size();) {
          size_t end = begin + 1;
          while (end < ids.size() && ids[end] == ids[end - 1] + 1) ++end;
          if (end - begin >= 2) {
            CompletionCertificate step;
            step.known = true;
            step.ops = {{completion_close_range, ids[begin], I(ids[end - 1])}};
            macros[source].push_back({entry.first, std::move(step)});
            ++completion_ranges;
          }
          begin = end;
        }
      }
    }
    derive_pc(p, macros);
    // Each round can use only independently proved member returns from the
    // previous round. Thus recursive/cyclic objects cannot certify themselves.
    for (U round = 0; round < 16 && loop_analysis_work < 8000000; ++round) {
      ++loop_analysis_passes;
      if (!discover_completion_loops(p, macros)) break;
      derive_pc(p, macros);
    }
  }
  void derive_pc(const Program& p, const std::vector<std::vector<CompletionMacro>>& macros) {
    const U n = p.nodes.size();
    pc.assign(n, {});
    stored_ops = 0;
    std::vector<uint64_t> cost(n, INF);
    std::vector<std::vector<U>> reverse(n), callers(n);
    std::vector<std::array<U, 3>> calls;
    for (U source = 0; source < n; ++source) {
      const auto& node = p.nodes[source];
      for (U target : node.eps) reverse[target].push_back(source);
      for (const auto& edge : node.bytes)
        for (auto target : edge.second) reverse[target.first].push_back(source);
      // Missing required fields may need SELECT. Those seeds retain exact
      // search; this certificate optimizes only an independently valid suffix.
      for (auto edge : node.choices)
        if (edge.second.kind != 1 && edge.second.kind != 2) reverse[edge.first].push_back(source);
      for (const auto& macro : macros[source]) reverse[macro.target].push_back(source);
      for (auto edge : node.calls) {
        U id = calls.size();
        calls.push_back({source, edge.first, edge.second});
        callers[edge.first].push_back(id);
        if (edge.first != edge.second) callers[edge.second].push_back(id);
      }
    }
    std::deque<U> work;
    auto relax = [&](U id, uint64_t value) {
      if (value < cost[id]) {
        cost[id] = value;
        work.push_back(id);
      }
    };
    for (U id = 0; id < n; ++id)
      if (p.nodes[id].accept) relax(id, 0);
    while (!work.empty()) {
      U id = work.front();
      work.pop_front();
      for (U source : reverse[id]) relax(source, cost[id] + 1);
      for (U call : callers[id]) {
        auto [source, child, next] = calls[call];
        if (cost[child] != INF && cost[next] != INF)
          relax(source, std::min(INF, cost[child] + cost[next] + 1));
      }
    }
    std::vector<U> ordered(n);
    for (U id = 0; id < n; ++id) ordered[id] = id;
    std::stable_sort(ordered.begin(), ordered.end(), [&](U a, U b) { return cost[a] < cost[b]; });
    for (U id : ordered) {
      if (cost[id] == INF) continue;
      const auto& node = p.nodes[id];
      CompletionCertificate candidate;
      if (node.accept) candidate.known = true;
      // Prefer the proved loop over its direct CLOSE with the same suffix.
      // The direct guard remains available to the exact fallback.
      for (const auto& macro : macros[id])
        if (!candidate.known && cost[macro.target] + 1 == cost[id])
          candidate = join_completion(macro.step, pc[macro.target]);
      for (U target : node.eps)
        if (!candidate.known && cost[target] + 1 == cost[id]) candidate = pc[target];
      for (const auto& edge : node.bytes)
        for (auto [target, delta] : edge.second)
          if (!candidate.known && cost[target] + 1 == cost[id]) {
            CompletionCertificate step;
            step.known = true;
            step.delta = delta;
            step.need = std::max<int64_t>(0, -int64_t(delta));
            step.maximum = std::max<int64_t>(0, delta);
            candidate = join_completion(step, pc[target]);
          }
      for (auto [target, op] : node.choices)
        if (!candidate.known && op.kind != 1 && op.kind != 2 && cost[target] + 1 == cost[id]) {
          CompletionCertificate step;
          step.known = true;
          if (op.kind != 4) step.ops.push_back(op);
          candidate = join_completion(step, pc[target]);
        }
      for (auto [child, next] : node.calls)
        if (!candidate.known && cost[child] != INF && cost[next] != INF &&
            cost[child] + cost[next] + 1 == cost[id])
          candidate = join_completion(pc[child], pc[next]);
      if (candidate.known && candidate.ops.size() <= 1000000 - stored_ops) {
        stored_ops += candidate.ops.size();
        pc[id] = std::move(candidate);
      }
    }
  }
#include "completion_loops.hpp"
};
