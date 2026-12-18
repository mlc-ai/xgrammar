// Included in Session. Exact existential completion against a concrete env.
// The atomic-token certificate makes a byte suffix realizable by token pieces.
// This search owns scratch stacks/envs: it neither adds token rows beyond H nor
// pollutes a request's concrete configuration registry with speculative nodes.
std::unordered_map<Thread, bool, ThreadHash> env_completion_cache;
ObservationCount env_completion_queries = 0, env_completion_hits = 0, env_completion_work = 0;
uint64_t env_completion_peak = 0;
bool environment_productive(const Thread& seed) {
  NS_PROF(8);
  ++env_completion_queries;
  if (seed[0] < 0) return seed == Thread{-1, 0, 0, 0};
  require(
      token_program->productivity.phase.at(seed[0]) == 0,
      "env witness requires atomic token boundary"
  );
  // The caller already memoizes productivity by dense state ID. A positive
  // cold certificate is cheaper than allocating/looking up another Thread
  // hash entry; reserve this second memo for the expensive exact fallback.
  if (try_env_completion_certificate(seed)) return true;
  if (try_completion_programs(seed)) return true;
  if (shared_head && U(seed[1]) < head_stacks && U(seed[3]) < head_envs) {
    auto found = shared_head->env_completion_cache.find(seed);
    if (found != shared_head->env_completion_cache.end()) {
      ++env_completion_hits;
      return found->second;
    }
  }
  auto found = env_completion_cache.find(seed);
  if (found != env_completion_cache.end()) {
    ++env_completion_hits;
    return found->second;
  }
  std::vector<Return> returns{{0, 0, true}};
  std::unordered_map<uint64_t, U> return_ids;
  std::vector<Env> frames{{0, 0, {}}};
  std::unordered_map<std::vector<uint64_t>, U, VecHash<uint64_t>> frame_ids;
  auto push_return = [&](U parent, U pc) {
    uint64_t key = (uint64_t(parent) << 32) | pc;
    auto it = return_ids.find(key);
    if (it != return_ids.end()) return it->second;
    require(returns.size() < cap, "env witness return-stack cap");
    U id = returns.size();
    returns.push_back({parent, pc, returns[parent].live && p->minimum[pc] != INF});
    return_ids.emplace(key, id);
    return id;
  };
  auto push_env = [&](U parent, U spec, std::vector<uint64_t> mask) {
    std::vector<uint64_t> key{parent, spec};
    key.insert(key.end(), mask.begin(), mask.end());
    auto it = frame_ids.find(key);
    if (it != frame_ids.end()) return it->second;
    require(frames.size() < cap, "env witness environment cap");
    U id = frames.size();
    frames.push_back({parent, spec, std::move(mask)});
    frame_ids.emplace(std::move(key), id);
    return id;
  };
  std::vector<U> path;
  for (U id = seed[1]; id; id = stack_at(id).parent) path.push_back(id);
  U stack = 0;
  for (auto i = path.rbegin(); i != path.rend(); ++i) stack = push_return(stack, stack_at(*i).pc);
  path.clear();
  for (U id = seed[3]; id; id = env_at(id).parent) path.push_back(id);
  U env = 0;
  for (auto i = path.rbegin(); i != path.rend(); ++i) {
    const auto& f = env_at(*i);
    env = push_env(env, f.spec, f.mask);
  }
  struct Trace {
    U parent;
    Op op;
  };
  struct Job {
    Thread thread;
    U trace;
  };
  std::vector<Trace> trace{{0, {4, 0, -1}}};
  bool recording = true;
  U accepted_trace = 0;
  std::vector<Job> work{{{seed[0], I(stack), seed[2], I(env)}, 0}};
  std::unordered_set<Thread, ThreadHash> seen;
  bool result = false;
  uint64_t visits = 0;
  while (!work.empty()) {
    require(work.size() <= uint64_t(cap) * 8, "env completion witness frontier cap");
    Job job = work.back();
    work.pop_back();
    Thread t = job.thread;
    if (!seen.insert(t).second) continue;
    require(++visits <= uint64_t(cap) * 8, "env completion witness work cap");
    if (t[0] < 0) {
      if (t == Thread{-1, 0, 0, 0}) {
        result = true;
        accepted_trace = job.trace;
        break;
      }
      continue;
    }
    if (p->minimum[t[0]] == INF || !returns[t[1]].live) continue;
    const auto& jump = token_program->productivity.env_completion->fallback[t[0]];
    if (int64_t(t[2]) + jump.minimum < 0 || int64_t(t[2]) + jump.maximum > INT32_MAX) continue;
    t[0] = I(jump.target);
    t[2] = I(int64_t(t[2]) + jump.delta);
    const auto& node = p->nodes[t[0]];
    // DFS follows a witness instead of breadth-first enumeration of every
    // seen-mask combination. Deduplicate byte targets before scheduling.
    const auto& bytes = token_program->productivity.env_completion->fallback[t[0]].bytes;
    for (auto [next, delta] : bytes) {
      int64_t d = int64_t(t[2]) + delta;
      if (d >= 0 && d <= INT32_MAX) work.push_back({{I(next), t[1], I(d), t[3]}, job.trace});
    }
    for (U next : node.eps) work.push_back({{I(next), t[1], t[2], t[3]}, job.trace});
    for (auto [child, ret] : node.calls)
      if (p->minimum[child] != INF && p->minimum[ret] != INF)
        work.push_back({{I(child), I(push_return(t[1], ret)), t[2], t[3]}, job.trace});
    // All alternatives remain scheduled. LIFO explores a valid CLOSE
    // first, then missing required fields, then optional fields. Arbitrary
    // optional-first witnesses encode many irrelevant seen-mask exclusions
    // and exhaust the small reusable-program cache on any-order schemas.
    auto priority = [&](const Op& op) {
      if (op.kind == 3) return 2;
      if (op.kind == 1 || op.kind == 2) {
        const auto& required = p->specs[op.spec].required;
        if ((required[U(op.field) / 64] >> (U(op.field) % 64)) & 1) return 1;
      }
      return 0;
    };
    for (int level = 0; level < 3; ++level)
      for (auto it = node.choices.rbegin(); it != node.choices.rend(); ++it) {
        if (priority(it->second) != level) continue;
        U next = apply_environment_op(
            *p, t[3], it->second, [&](U id) -> const Env& { return frames.at(id); }, push_env
        );
        if (next != NONE) {
          U next_trace = job.trace;
          if (recording) {
            if (trace.size() == 65536)
              recording = false;
            else {
              next_trace = trace.size();
              trace.push_back({job.trace, it->second});
            }
          }
          work.push_back({{I(it->first), t[1], t[2], I(next)}, next_trace});
        }
      }
    if (node.accept) {
      if (t[1]) {
        const auto ret = returns[t[1]];
        work.push_back({{I(ret.pc), I(ret.parent), t[2], t[3]}, job.trace});
      } else if (t[2] == 0 && t[3] == 0) {
        result = true;
        accepted_trace = job.trace;
        break;
      }
    }
  }
  env_completion_work += visits;
  if (result && recording) {
    std::vector<Op> ops;
    for (U cursor = accepted_trace; cursor; cursor = trace[cursor].parent)
      ops.push_back(trace[cursor].op);
    std::reverse(ops.begin(), ops.end());
    if (remember_completion_program(seed, std::move(ops))) return true;
  }
  // False is published only after exhausting the whole reachable search,
  // never from a DFS back-edge. A cap failure throws without caching false.
  require(env_completion_cache.size() < uint64_t(cap) * 8, "env completion memo cap");
  env_completion_cache.emplace(seed, result);
  return result;
}
