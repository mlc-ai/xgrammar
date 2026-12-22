// Session member: bind the cold witness to the actual stack/env. Temporary
// PUSH frames never enter concrete request registries or the shared head.
bool try_env_completion_certificate(const Thread& seed) {
  if (seed[0] < 0) return seed == Thread{-1, 0, 0, 0};
  U env = U(seed[3]);
  int64_t depth = seed[2];
  Environments frames(envs.size() + cap * 8, &envs, true);
  auto apply = [&](U pc) {
    const auto& proof = token_program->productivity.env_completion->pc[pc];
    if (!proof.known || depth < proof.need || depth + proof.maximum > INT32_MAX) return false;
    for (const auto& op : proof.ops) {
      env = apply_completion_op(*p, env, op, frames);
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
  return true;
}
