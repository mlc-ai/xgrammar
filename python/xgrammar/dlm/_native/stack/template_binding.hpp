// Included in Session. All concrete stack IDs and state instances are private.
std::shared_ptr<const TemplateGraph> templates;
std::vector<TemplateBinding> template_bindings;
std::unordered_map<Threads, TemplateBinding, ThreadsHash> structural_bindings;
InstancePages template_instance_ids;
ObservationCount template_fast_rows = 0, template_partial_rows = 0, template_miss_rows = 0;
ObservationCount template_instances = 0, template_return_holes = 0, template_targets = 0,
                 template_guard_rows = 0;
ObservationCount template_return_dispatches = 0;
ObservationCount template_instance_hits = 0;
ObservationCount template_thread_uses = 0;
void bind_templates(std::shared_ptr<const TemplateGraph> g) {
  require(
      !templates && rows.empty() && token_program.get() == g->tokens.get(),
      "template binding identity/lifecycle mismatch"
  );
  templates = std::move(g);
}
TemplateBinding template_binding(U state) {
  NS_PROF(6);
  auto known = known_template_binding(state);
  if (known.node != NONE) return known;
  const auto& input = state_at(state);
  if (input.empty()) return {};
  U env = input[0][3];
  for (const auto& t : input)
    if (t[0] < 0 || U(t[3]) != env) return {};
  auto memoize = [&](TemplateBinding binding) {
    if (binding.node != NONE) {
      binding.env = env;
      remember_template_binding(state, binding);
      template_instance_ids.put(
          Thread{I(binding.node), I(binding.stack), binding.depth, I(env)}, state
      );
    }
    return binding;
  };
  if (input.size() == 1) {
    const auto& t = input[0];
    U node = templates->singleton_nodes[U(t[0])];
    return memoize({node, U(t[1]), t[2], env});
  }
  // The same PC/continuation/depth shape recurs for thousands of seen masks.
  // Cache its template lookup independently of the concrete env operand.
  Threads structural = input;
  for (auto& t : structural) t[3] = 0;
  if (shared_head) {
    auto old = shared_head->structural_bindings.find(structural);
    if (old != shared_head->structural_bindings.end()) return memoize(old->second);
  }
  auto old = structural_bindings.find(structural);
  if (old != structural_bindings.end()) return memoize(old->second);
  Symbols shape;
  shape.reserve(input.size());
  std::vector<U> common;
  I depth = input[0][2];
  bool first = true;
  for (const auto& t : input) {
    std::vector<U> path;
    for (U frame = t[1]; frame; frame = stack_at(frame).parent) path.push_back(stack_at(frame).pc);
    std::reverse(path.begin(), path.end());
    if (first) {
      common = path;
      first = false;
    } else {
      size_t n = 0;
      while (n < common.size() && n < path.size() && common[n] == path[n]) ++n;
      common.resize(n);
    }
    depth = std::min(depth, t[2]);
    shape.push_back({t[0], t[2], 0, std::move(path), {}});
  }
  U base = input[0][1];
  for (size_t n = shape[0].push.size(); n > common.size(); --n) base = stack_at(base).parent;
  for (auto& s : shape) {
    s.delta -= depth;
    s.push.erase(s.push.begin(), s.push.begin() + common.size());
  }
  std::sort(shape.begin(), shape.end());
  shape.erase(std::unique(shape.begin(), shape.end()), shape.end());
  auto found = templates->ids.find(shape);
  TemplateBinding binding{found == templates->ids.end() ? NONE : found->second, base, depth, 0};
  if (structural_bindings.size() < 65536)
    structural_bindings.emplace(std::move(structural), binding);
  return memoize(binding);
}
U instantiate_template(const TemplateLink& link, const TemplateBinding& source) {
  NS_PROF(7);
  U base = source.stack;
  for (U ret : link.push) base = push(base, ret);
  int64_t depth = int64_t(source.depth) + link.delta;
  require(depth >= 0 && depth <= INT32_MAX, "template instance depth overflow");
  Thread key{I(link.node), I(base), I(depth), I(source.env)};
  if (shared_head && base < head_stacks && source.env < head_envs) {
    U found = shared_head->template_instance_ids.find(key);
    if (found != NONE) {
      ++template_instance_hits;
      return found;
    }
  }
  U known = template_instance_ids.find(key);
  if (known != NONE) {
    ++template_instance_hits;
    return known;
  }
  Threads ready;
  const auto& shape = templates->nodes[link.node].shape;
  ready.reserve(shape.size());
  for (const auto& s : shape) {
    U stack = base;
    for (U ret : s.push) stack = push(stack, ret);
    int64_t d = depth + s.delta;
    require(d <= INT32_MAX, "template instance target depth overflow");
    ready.push_back({s.pc, I(stack), I(d), I(source.env)});
    ++template_targets;
  }
  U id = intern(std::move(ready));
  ++template_instances;
  template_instance_ids.put(key, id);
  remember_template_binding(id, {link.node, base, I(depth), source.env});
  return id;
}
Row instantiate_template_row(const TemplateNode& node, const TemplateBinding& binding) {
  NS_PROF(9);
  auto& destinations = row_destinations;
  destinations.clear();
  destinations.reserve(node.destinations.size());
  for (size_t i = 0; i < node.destinations.size(); ++i) {
    TemplateBinding target = binding;
    for (const auto& op : node.destination_ops[i]) {
      target.env = apply(target.env, op);
      if (target.env == NONE) break;
    }
    destinations.push_back(
        target.env == NONE ? 0 : instantiate_template(node.destinations[i], target)
    );
  }
  Row result;
  result.reserve(node.plan->parts.size());
  for (const auto& part : node.plan->parts) {
    ++bound_parts;
    U dst = destinations[part.owner];
    if (dst) result.emplace_back(part.group, dst);
  }
  finish_row_vector(destinations, 4096);
  return result;
}
void template_contributions(const TemplateNode& node, const TemplateBinding& binding) {
  for (const auto& emission : node.emit) {
    Threads* target = nullptr;
    for (const auto& s : emission.effects) {
      if (int64_t(binding.depth) + s.minimum < 0) continue;
      U env = binding.env;
      for (const auto& op : s.ops) {
        env = apply(env, op);
        if (env == NONE) break;
      }
      if (env == NONE) continue;
      U stack = binding.stack;
      for (U ret : s.push) stack = push(stack, ret);
      int64_t depth = int64_t(binding.depth) + s.delta;
      require(depth <= INT32_MAX, "template target depth overflow");
      if (!target) target = &contribution_scratch.get(emission.group);
      target->push_back({s.pc, I(stack), I(depth), I(env)});
      ++template_targets;
    }
  }
  for (const auto& hole : node.holes) {
    if (int64_t(binding.depth) + hole.minimum < 0) continue;
    U env = binding.env;
    for (const auto& op : hole.ops) {
      env = apply(env, op);
      if (env == NONE) break;
    }
    if (env == NONE) continue;
    int64_t depth = int64_t(binding.depth) + hole.delta;
    require(depth <= INT32_MAX, "template return depth overflow");
    ++template_return_holes;
    if (binding.stack) {
      const auto frame = stack_at(binding.stack);
      row_work.push_back(
          {Thread{I(frame.pc), I(frame.parent), I(depth), I(env)},
           token_program->find(frame.pc, hole.node)}
      );
    } else if (depth == 0 && env == 0)
      contribution_scratch.get(hole.terminal_group).push_back({-1, 0, 0, 0});
  }
}
const TemplateNode* return_variant(U node_id, U& stack, bool record_dispatch = true) {
  const auto* node = &templates->nodes[node_id];
  if (!stack || node->by_return.empty()) return node;
  const auto frame = stack_at(stack);
  const auto branch = std::lower_bound(
      node->by_return.begin(),
      node->by_return.end(),
      frame.pc,
      [](const auto& entry, U pc) { return entry.first < pc; }
  );
  if (branch == node->by_return.end() || branch->first != frame.pc) return node;
  stack = frame.parent;
  if (record_dispatch) ++template_return_dispatches;
  return branch->second.get();
}
bool template_thread_contributions(const Thread& t) {
  if (!templates) return false;
  U node_id = templates->singleton_nodes[U(t[0])];
  if (node_id == NONE) return false;
  TemplateBinding binding{node_id, U(t[1]), t[2], U(t[3])};
  const auto* node = return_variant(binding.node, binding.stack);
  ++template_thread_uses;
  template_contributions(*node, binding);
  return true;
}
