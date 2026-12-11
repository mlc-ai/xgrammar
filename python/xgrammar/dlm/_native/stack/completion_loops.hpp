// Included in CompletionCertificates. Sufficient, checked proof of the
// frontend's finite-choice-without-replacement loop; no frontend trust flag.
// A required SELECT_NEXT must have a path back to the SAME dispatch, with
// balanced calls, no borrowed env access, and zero net container depth.
// Completing the still-unseen required fields in any fixed order then CLOSE
// is a finite witness for every nonempty mask. Its cost is O(fields) at cold
// compile and O(env nesting) when binding, instead of one DFS per seen mask.
bool neutral_completion(const Program& p, const CompletionCertificate& proof) const {
  if (!proof.known) return false;
  std::vector<Env> frames{{0, 0, {}}};
  U env = 0;
  auto get = [&](U id) -> const Env& { return frames.at(id); };
  auto make = [&](U parent, U spec, std::vector<uint64_t> mask) {
    U id = frames.size();
    frames.push_back({parent, spec, std::move(mask)});
    return id;
  };
  for (const auto& op : proof.ops) {
    env = apply_completion_op(p, env, op, get, make);
    if (env == NONE) return false;
  }
  return env == 0;
}
bool discover_completion_loops(
    const Program& p, std::vector<std::vector<CompletionMacro>>& macros
) {
  const U n = p.nodes.size();
  bool changed = false;
  struct Edge {
    U source;
    int64_t delta, need, maximum;
  };
  std::vector<std::vector<Edge>> reverse(n);
  std::vector<bool> neutral(n);
  for (U id = 0; id < n; ++id) neutral[id] = neutral_completion(p, pc[id]);
  for (U source = 0; source < n; ++source) {
    const auto& node = p.nodes[source];
    for (U target : node.eps) reverse[target].push_back({source, 0, 0, 0});
    for (auto [target, delta] : fallback[source].bytes)
      reverse[target].push_back(
          {source, delta, std::max<int64_t>(0, -int64_t(delta)), std::max<int64_t>(0, delta)}
      );
    for (auto [target, op] : node.choices)
      if (op.kind == 4) reverse[target].push_back({source, 0, 0, 0});
    for (auto [child, target] : node.calls)
      if (neutral[child]) {
        const auto& proof = pc[child];
        reverse[target].push_back({source, proof.delta, proof.need, proof.maximum});
      }
  }
  std::vector<std::vector<std::pair<U, std::pair<U, I>>>> first(p.specs.size());
  for (U source = 0; source < n; ++source)
    for (auto [target, op] : p.nodes[source].choices)
      if (op.kind == 1) first[op.spec].push_back({source, {target, op.field}});
  for (U dispatch = 0; dispatch < n; ++dispatch) {
    const auto& node = p.nodes[dispatch];
    for (auto [close_target, close_op] : node.choices) {
      if (close_op.kind != 3) continue;
      const U spec = close_op.spec;
      const auto& fields = p.specs[spec];
      std::vector<U> required;
      for (U field = 0; field < fields.fields; ++field)
        if ((fields.required[field / 64] >> (field % 64)) & 1) required.push_back(field);
      if (required.empty()) continue;
      if (std::any_of(macros[dispatch].begin(), macros[dispatch].end(), [&](const auto& m) {
            return m.step.ops[0].kind == completion_fill_next && m.step.ops[0].spec == spec;
          }))
        continue;
      // Reject missing required branches before allocating any search state.
      bool covered = true;
      for (U field : required)
        if (std::none_of(node.choices.begin(), node.choices.end(), [&](const auto& edge) {
              return edge.second.kind == 2 && edge.second.spec == spec &&
                     U(edge.second.field) == field;
            })) {
          covered = false;
          break;
        }
      if (!covered) continue;
      std::vector<CompletionCertificate> reach(n);
      reach[dispatch].known = true;
      std::deque<U> work{dispatch};
      while (!work.empty()) {
        U target = work.front();
        work.pop_front();
        for (const auto& edge : reverse[target]) {
          if (++loop_analysis_work > 8000000) return changed;
          if (reach[edge.source].known) continue;
          CompletionCertificate step;
          step.known = true;
          step.delta = edge.delta;
          step.need = edge.need;
          step.maximum = edge.maximum;
          reach[edge.source] = join_completion(step, reach[target]);
          work.push_back(edge.source);
        }
      }
      CompletionCertificate loop;
      loop.known = true;
      for (U field : required) {
        const CompletionCertificate* found = nullptr;
        for (auto [target, op] : node.choices)
          if (op.kind == 2 && op.spec == spec && U(op.field) == field && reach[target].known &&
              reach[target].delta == 0) {
            found = &reach[target];
            break;
          }
        if (!found) {
          covered = false;
          break;
        }
        loop.need = std::max(loop.need, found->need);
        loop.maximum = std::max(loop.maximum, found->maximum);
      }
      if (!covered) continue;
      loop.ops = {{completion_fill_next, spec, -1}};
      macros[dispatch].push_back({close_target, loop});
      ++completion_loops;
      changed = true;
      // At an empty first-dispatch, every required member is unseen. One
      // independently proved first member suffices to enter the next-loop.
      for (const auto& entry : first[spec]) {
        U source = entry.first, target = entry.second.first, field = U(entry.second.second);
        if (!((fields.required[field / 64] >> (field % 64)) & 1) || !reach[target].known ||
            reach[target].delta != 0)
          continue;
        if (std::any_of(macros[source].begin(), macros[source].end(), [&](const auto& m) {
              return m.step.ops[0].kind == completion_fill_first && m.step.ops[0].spec == spec;
            }))
          continue;
        CompletionCertificate initial = loop;
        initial.ops[0].kind = completion_fill_first;
        initial.need = std::max(initial.need, reach[target].need);
        initial.maximum = std::max(initial.maximum, reach[target].maximum);
        macros[source].push_back({close_target, std::move(initial)});
        ++completion_first_loops;
      }
    }
  }
  return changed;
}
