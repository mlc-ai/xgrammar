// An accepting DFS path is a reusable proof for the same PC/stack/depth.
// Keep only its existing env instructions; recheck every guard against the
// next concrete env. No concrete env ID or speculative state is retained.
using CompletionPrograms = std::vector<std::vector<Op>>;
std::unordered_map<Thread, CompletionPrograms, ThreadHash> completion_programs;
static constexpr size_t completion_key_limit = 8192, completion_variants = 8,
                        completion_op_limit = 524288;
size_t completion_stored_ops = 0;
ObservationCount completion_memo_queries = 0, completion_memo_hits = 0, completion_memo_checks = 0,
                 completion_memo_stored = 0;
bool check_completion_program(const Thread& seed, const std::vector<Op>& ops) const {
  U env = U(seed[3]), base = env_count();
  std::vector<Env> temporary;
  auto get = [&](U id) -> const Env& { return id < base ? env_at(id) : temporary.at(id - base); };
  auto make = [&](U parent, U spec, std::vector<uint64_t> mask) {
    require(uint64_t(base) + temporary.size() < UINT32_MAX, "completion proof env ID overflow");
    U id = base + temporary.size();
    temporary.push_back({parent, spec, std::move(mask)});
    return id;
  };
  for (const auto& op : ops) {
    env = apply_environment_op(*p, env, op, get, make);
    if (env == NONE) return false;
  }
  return env == 0;
}
bool try_completion_programs(const Thread& seed) {
  ++completion_memo_queries;
  Thread key = seed;
  key[3] = 0;
  auto try_map = [&](const auto& map) {
    auto found = map.find(key);
    if (found == map.end()) return false;
    for (const auto& program : found->second) {
      ++completion_memo_checks;
      if (check_completion_program(seed, program)) {
        ++completion_memo_hits;
        return true;
      }
    }
    return false;
  };
  if (shared_head && U(seed[1]) < head_stacks && try_map(shared_head->completion_programs))
    return true;
  return try_map(completion_programs);
}
bool remember_completion_program(const Thread& seed, std::vector<Op> ops) {
  Thread key = seed;
  key[3] = 0;
  auto found = completion_programs.find(key);
  if (found != completion_programs.end()) {
    for (const auto& prior : found->second)
      if (prior == ops) return true;
    if (found->second.size() == completion_variants) return false;
  } else if (completion_programs.size() == completion_key_limit)
    return false;
  if (ops.size() > 4096 || ops.size() > completion_op_limit - completion_stored_ops) return false;
  require(
      check_completion_program(seed, ops), "reconstructed completion proof failed original env"
  );
  if (found == completion_programs.end())
    found = completion_programs.emplace(key, CompletionPrograms{}).first;
  completion_stored_ops += ops.size();
  found->second.push_back(std::move(ops));
  ++completion_memo_stored;
  return true;
}
