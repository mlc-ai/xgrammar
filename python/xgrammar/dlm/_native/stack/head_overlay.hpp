// Included in Session. A published H-bounded prefix is immutable; request
// registries append only states/stacks not already present in that prefix.
std::shared_ptr<const Session> shared_head;
U head_states = 0, head_stacks = 0, head_envs = 0;
ObservationCount shared_row_hits = 0, shared_state_hits = 0, shared_stack_hits = 0,
                 shared_env_hits = 0;
// Missing views of a shared state stay sparse; private arrays use only the
// appended suffix. A new request must not allocate O(head_states) slots.
std::unordered_map<U, TemplateBinding> head_binding_memos;
std::unordered_map<U, bool> head_productivity_memos;
size_t state_count() const { return size_t(head_states) + states.size(); }
size_t stack_count() const { return size_t(head_stacks) + stacks.size(); }
size_t env_count() const { return size_t(head_envs) + envs.size(); }
const Env& env_at(U id) const {
  return id < head_envs ? shared_head->envs.at(id) : envs.at(id - head_envs);
}
const Threads& state_at(U id) const {
  return id < head_states ? shared_head->states.at(id) : states.at(id - head_states);
}
const Return& stack_at(U id) const {
  return id < head_stacks ? shared_head->stacks.at(id) : stacks.at(id - head_stacks);
}
const ReturnSummary& stack_summary(U id) const {
  return id < head_stacks ? shared_head->stack_summaries.at(id)
                          : stack_summaries.at(id - head_stacks);
}
U find_shared_state(const Threads& value) {
  NS_PROF(5);
  if (!shared_head) return NONE;
  for (const auto& t : value)
    if (U(t[1]) >= head_stacks || U(t[3]) >= head_envs) return NONE;
  U id = NONE;
  if (value.size() == 1)
    id = shared_head->single_states.find(value[0]);
  else
    id =
        shared_head->state_ids.find(value, StateIndex::hash(value), [&](U state) -> const Threads& {
          return shared_head->state_at(state);
        });
  if (id != NONE) ++shared_state_hits;
  return id;
}

TemplateBinding known_template_binding(U state) const {
  if (state < head_states) {
    if (state < shared_head->template_bindings.size() &&
        shared_head->template_bindings[state].node != NONE)
      return shared_head->template_bindings[state];
    auto found = head_binding_memos.find(state);
    return found == head_binding_memos.end() ? TemplateBinding{} : found->second;
  }
  U offset = state - head_states;
  return offset < template_bindings.size() ? template_bindings[offset] : TemplateBinding{};
}
void remember_template_binding(U state, TemplateBinding binding) {
  if (state < head_states) {
    head_binding_memos[state] = binding;
    return;
  }
  U offset = state - head_states;
  if (template_bindings.size() <= offset) template_bindings.resize(size_t(offset) + 1);
  template_bindings[offset] = binding;
}
int known_productivity(U state) const {
  if (state < head_states) {
    if (state < shared_head->productive_cache.size() && shared_head->productive_cache[state] >= 0)
      return shared_head->productive_cache[state];
    auto found = head_productivity_memos.find(state);
    return found == head_productivity_memos.end() ? -1 : int(found->second);
  }
  U offset = state - head_states;
  return offset < productive_cache.size() ? productive_cache[offset] : -1;
}
void remember_productivity(U state, bool value) {
  if (state < head_states) {
    head_productivity_memos[state] = value;
    return;
  }
  U offset = state - head_states;
  if (productive_cache.size() <= offset) productive_cache.resize(size_t(offset) + 1, -1);
  productive_cache[offset] = value;
}
explicit Session(std::shared_ptr<const Session> base)
    : p(base->p), cap(base->cap), start(base->start) {
  require(
      !base->shared_head && base->lazy_productivity && base->rows.size() == 1,
      "invalid shared head snapshot"
  );
  shared_head = std::move(base);
  head_states = shared_head->states.size();
  head_stacks = shared_head->stacks.size();
  head_envs = shared_head->envs.size();
  states.clear();
  state_ids.clear();
  single_states.clear();
  stacks.clear();
  stack_ids.clear();
  envs.clear();
  env_ids.clear();
  small_env_ids.clear();
  token_program = shared_head->token_program;
  templates = shared_head->templates;
  lazy_productivity = true;
}
