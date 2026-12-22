// An accepting DFS path is a reusable proof for the same PC/stack/depth.
// Keep only its existing env instructions; recheck every guard against the
// next concrete env. No concrete env ID or speculative state is retained.
using CompletionPrograms = std::vector<std::vector<Op>>;
std::unordered_map<Thread, CompletionPrograms, ThreadHash> completion_programs;
static constexpr size_t completion_key_limit = 8192, completion_variants = 8,
                        completion_op_limit = 524288;
size_t completion_stored_ops = 0;
bool check_completion_program(const Thread& seed, const std::vector<Op>& ops) const {
  U env = U(seed[3]);
  Environments frames(UINT32_MAX, &envs, true);
  for (const auto& op : ops) {
    env = frames.apply(*p, env, op);
    if (env == NONE) return false;
  }
  return env == 0;
}
bool try_completion_programs(const Thread& seed) {
  Thread key = seed;
  key[3] = 0;
  auto try_map = [&](const auto& map) {
    auto found = map.find(key);
    if (found == map.end()) return false;
    for (const auto& program : found->second) {
      if (check_completion_program(seed, program)) {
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
  return true;
}
