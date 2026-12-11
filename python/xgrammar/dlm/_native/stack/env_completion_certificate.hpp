// Session member: bind the cold witness to the actual stack/env. Temporary
// PUSH frames never enter concrete request registries or the shared head.
ObservationCount env_certificate_hits = 0, env_certificate_attempts = 0;
bool try_env_completion_certificate(const Thread& seed) {
  if (seed[0] < 0) return seed == Thread{-1, 0, 0, 0};
  ++env_certificate_attempts;
  U env = U(seed[3]);
  int64_t depth = seed[2];
  const U base = env_count();
  std::vector<Env> temporary;
  auto get = [&](U id) -> const Env& { return id < base ? env_at(id) : temporary.at(id - base); };
  auto make = [&](U parent, U spec, std::vector<uint64_t> mask) {
    require(temporary.size() < uint64_t(cap) * 8, "env certificate temporary frame cap");
    require(uint64_t(base) + temporary.size() < UINT32_MAX, "env certificate frame ID overflow");
    U id = base + temporary.size();
    temporary.push_back({parent, spec, std::move(mask)});
    return id;
  };
  auto apply = [&](U pc) {
    const auto& proof = token_program->productivity.env_completion->pc[pc];
    if (!proof.known || depth < proof.need || depth + proof.maximum > INT32_MAX) return false;
    for (const auto& op : proof.ops) {
      env = apply_completion_op(*p, env, op, get, make);
      if (env == NONE) return false;
    }
    depth += proof.delta;
    return true;
  };
  if (!apply(U(seed[0]))) return false;
  for (U stack = seed[1]; stack;) {
    const auto frame = stack_at(stack);
    if (!apply(frame.pc)) return false;
    stack = frame.parent;
  }
  if (depth != 0 || env != 0) return false;
  ++env_certificate_hits;
  return true;
}
