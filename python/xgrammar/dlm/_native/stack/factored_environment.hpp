// Default planner's exact env instruction interpreter, with request-owned
// columns. Stack/control structure is deliberately absent from its keys.
namespace choice = fa_decode::choice_frontier;
template <class T>
choice::Span<T> span(const std::vector<T>& v) {
  return {v.data(), v.size()};
}
template <class T>
choice::MutableSpan<T> mutable_span(std::vector<T>& v) {
  return {v.data(), v.size()};
}

struct ChoicePrograms {
  std::vector<U> fields, required, effects{0}, steps{0}, programs{0}, specs;
  std::vector<uint8_t> commits, kinds;
  std::vector<I> operands;
  using Key = std::pair<std::vector<Op>, std::vector<std::vector<Op>>>;
  std::map<Key, I> ids;
  mutable choice::RerootableTopologyView cached_view;
  mutable bool view_valid = false;
  explicit ChoicePrograms(const Program& p) {
    for (const auto& s : p.specs) {
      require(s.fields <= 30, "factored env requires at most 30 fields");
      fields.push_back(s.fields);
      required.push_back(s.required.empty() ? 0 : U(s.required[0]));
    }
  }
  I intern(const std::vector<Op>& ops) { return transition(ops, {}); }
  I transition(const std::vector<Op>& common, std::vector<std::vector<Op>> guards) {
    // An empty pending program witnesses the OR guard unconditionally.
    if (std::any_of(guards.begin(), guards.end(), [](const auto& x) { return x.empty(); }))
      guards.clear();
    std::sort(guards.begin(), guards.end());
    guards.erase(std::unique(guards.begin(), guards.end()), guards.end());
    if (common.empty() && guards.empty()) return -1;
    Key key{common, std::move(guards)};
    auto old = ids.find(key);
    if (old != ids.end()) return old->second;
    require(ids.size() < 1000000, "factored choice-program cap");
    I id = ids.size();
    view_valid = false;
    auto program = [&](const std::vector<Op>& ops) {
      for (const auto& op : ops) {
        require(op.kind < 4 && op.spec < fields.size(), "factored choice operand");
        kinds.push_back(op.kind);
        specs.push_back(op.spec);
        operands.push_back(op.field);
      }
      programs.push_back(kinds.size());
    };
    if (!common.empty()) {
      program(common);
      commits.push_back(1);
      steps.push_back(programs.size() - 1);
    }
    if (!key.second.empty()) {
      for (const auto& ops : key.second) program(ops);
      commits.push_back(0);
      steps.push_back(programs.size() - 1);
    }
    effects.push_back(commits.size());
    ids.emplace(std::move(key), id);
    return id;
  }
  const choice::RerootableTopologyView& view() const {
    if (view_valid) return cached_view;
    choice::RerootableTopologyView v;
    v.spec_field_counts = span(fields);
    v.spec_required_masks = span(required);
    v.effect_step_offsets = span(effects);
    v.step_program_offsets = span(steps);
    v.step_commits = span(commits);
    v.program_op_offsets = span(programs);
    v.op_kinds = span(kinds);
    v.op_specs = span(specs);
    v.op_fields = span(operands);
    cached_view = v;
    view_valid = true;
    return cached_view;
  }
};

// Exact specialization of a *linear accepting witness*, not a claim that all
// structurally live rows are productive. PUSH/local updates are constants;
// each consumed input frame lowers to spec/mask conditions. The original
// interpreter remains the fallback when no compiled witness accepts.
struct CompletionGuard {
  struct Frame {
    U spec = NONE, last_spec = NONE, required = 0, forbidden = 0;
    bool zero = false, nonzero = false;
    bool operator<(const Frame& b) const {
      return std::tie(spec, last_spec, required, forbidden, zero, nonzero) <
             std::tie(b.spec, b.last_spec, b.required, b.forbidden, b.zero, b.nonzero);
    }
    bool operator==(const Frame& b) const {
      return std::tie(spec, last_spec, required, forbidden, zero, nonzero) ==
             std::tie(b.spec, b.last_spec, b.required, b.forbidden, b.zero, b.nonzero);
    }
  };
  std::vector<Frame> frames;
  bool possible = true;
  CompletionGuard(const Program& p, const std::vector<Op>& ops) {
    struct Value {
      bool input;
      U level, spec, added;
    };
    Value current{true, 0, NONE, 0};
    std::vector<Value> stack;
    for (const auto& op : ops) {
      if (op.kind == 4) continue;
      if (op.kind > completion_close_range || op.spec >= p.specs.size() ||
          p.specs[op.spec].fields > 30) {
        possible = false;
        break;
      }
      if (op.kind == 0) {
        stack.push_back(current);
        current = {false, 0, op.spec, 0};
        continue;
      }
      U last_spec = op.spec;
      if (op.kind == completion_close_range) {
        if (op.field < 0 || U(op.field) < op.spec || U(op.field) >= p.specs.size()) {
          possible = false;
          break;
        }
        last_spec = U(op.field);
        for (U spec = op.spec; spec <= last_spec; ++spec)
          if (p.specs[spec].fields) {
            possible = false;
            break;
          }
        if (!possible) break;
      }
      Frame* guard = nullptr;
      if (current.input) {
        if (frames.size() <= current.level) frames.resize(size_t(current.level) + 1);
        guard = &frames[current.level];
        if (guard->spec == NONE) {
          guard->spec = op.spec;
          guard->last_spec = last_spec;
        } else {
          guard->spec = std::max(guard->spec, op.spec);
          guard->last_spec = std::min(guard->last_spec, last_spec);
        }
        if (guard->spec > guard->last_spec) {
          possible = false;
          break;
        }
      } else if (current.spec < op.spec || current.spec > last_spec) {
        possible = false;
        break;
      }
      if (op.kind == 1 || op.kind == 2) {
        if (op.field < 0 || U(op.field) >= p.specs[op.spec].fields) {
          possible = false;
          break;
        }
        const U bit = U(1) << op.field;
        if (current.added & bit) {
          possible = false;
          break;
        }
        if (guard) {
          if (op.kind == 1) {
            if (current.added) {
              possible = false;
              break;
            }
            guard->zero = true;
          } else if (!current.added)
            guard->nonzero = true;
          guard->forbidden |= bit;
        } else if ((op.kind == 1 && current.added) || (op.kind == 2 && !current.added)) {
          possible = false;
          break;
        }
        current.added |= bit;
      } else {
        U required = p.specs[op.spec].required.empty() ? 0 : U(p.specs[op.spec].required[0]);
        if (op.kind == 3) {
          if (guard)
            guard->required |= required & ~current.added;
          else if ((current.added & required) != required) {
            possible = false;
            break;
          }
        } else if (required) {
          // Verified loop macros, never transition opcodes. At first dispatch
          // require an empty frame; at next dispatch require a nonempty frame.
          if (op.kind == completion_fill_first) {
            if (current.added) {
              possible = false;
              break;
            }
            if (guard) guard->zero = true;
          } else if (!current.added) {
            if (guard)
              guard->nonzero = true;
            else {
              possible = false;
              break;
            }
          }
        }
        if (current.input)
          current = {true, current.level + 1, NONE, 0};
        else {
          require(!stack.empty(), "completion local frame parent");
          current = stack.back();
          stack.pop_back();
        }
      }
    }
    possible &= current.input && stack.empty() && frames.size() == current.level;
    for (const auto& frame : frames)
      possible &=
          !(frame.required & frame.forbidden) && !(frame.zero && (frame.required || frame.nonzero));
  }
  bool operator==(const CompletionGuard& b) const {
    return possible == b.possible && frames == b.frames;
  }
  bool accepts(
      U env, const std::vector<U>& specs, const std::vector<U>& masks, const std::vector<U>& parents
  ) const {
    if (!possible) return false;
    for (const auto& frame : frames) {
      if (!env || specs[env] < frame.spec || specs[env] > frame.last_spec) return false;
      U mask = masks[env];
      if ((mask & frame.required) != frame.required || (mask & frame.forbidden) ||
          (frame.zero && mask) || (frame.nonzero && !mask))
        return false;
      env = parents[env];
    }
    return env == 0;
  }
};

struct FactoredEnvironments {
  Session& session;
  ChoicePrograms programs;
  std::vector<U> specs, masks, parents, depths, hash_ids, hash_stamps;
  std::vector<U> to_session;
  choice::EffectMemo memo;
  size_t count = 0;
  U limit;
  uint64_t applications = 0;
  explicit FactoredEnvironments(Session& s) : session(s), programs(*s.p), limit(s.cap) {
    count = s.env_count();
    size_t capacity = std::min<size_t>(limit, std::max<size_t>(1024, count * 2));
    specs.resize(capacity);
    masks.resize(capacity);
    parents.resize(capacity);
    depths.resize(capacity);
    to_session.resize(count);
    for (U i = 0; i < count; ++i) {
      const auto& e = s.env_at(i);
      specs[i] = e.spec;
      masks[i] = e.mask.empty() ? 0 : U(e.mask[0]);
      parents[i] = e.parent;
      depths[i] = i ? depths[e.parent] + 1 : 0;
      to_session[i] = i;
    }
    size_t slots = 256;
    while (slots < std::min<size_t>(1 << 18, count * 8)) slots *= 2;
    memo.effects.resize(slots);
    reindex();
  }
  choice::RerootableTopologyRegistryIndexView view() {
    choice::RerootableTopologyRegistryIndexView v;
    v.registry_specs = mutable_span(specs);
    v.registry_masks = mutable_span(masks);
    v.registry_parents = mutable_span(parents);
    v.registry_depths = mutable_span(depths);
    v.registry_count = count;
    v.hash_indices = mutable_span(hash_ids);
    v.hash_stamps = mutable_span(hash_stamps);
    v.hash_epoch = 1;
    return v;
  }
  void reindex() {
    size_t n = 1;
    while (n < specs.size() * 2) n *= 2;
    hash_ids.resize(n);
    hash_stamps.resize(n);
    require(
        choice::ReindexChoiceRegistryTrusted(view()) == choice::Status::kOk, "factored env index"
    );
  }
  void grow() {
    require(specs.size() < limit, "factored environment cap");
    size_t n = std::min<size_t>(limit, specs.size() * 2);
    specs.resize(n);
    masks.resize(n);
    parents.resize(n);
    depths.resize(n);
    reindex();
  }
  U apply(U env, I program) {
    if (program < 0) return env;
    ++applications;
    bool valid = false;
    U target = 0;
    for (;;) {
      auto status = choice::AppendChoiceEffectIndexedTrusted(
          programs.view(), view(), &count, &memo, env, program, &valid, &target
      );
      if (status == choice::Status::kInsufficientOutput) {
        grow();
        continue;
      }
      require(status == choice::Status::kOk, "factored choice execution");
      return valid ? target : NONE;
    }
  }
  U intern(U spec, U mask, U parent) {
    U target = 0;
    for (;;) {
      auto status = choice::InternChoiceEnvironmentIndexedTrusted(
          view(), &count, spec, mask, parent, &target
      );
      if (status == choice::Status::kInsufficientOutput) {
        grow();
        continue;
      }
      require(status == choice::Status::kOk, "factored env import");
      return target;
    }
  }
  U export_env(U env) {
    require(env < count, "factored env ID");
    if (env < to_session.size() && to_session[env] != NONE) return to_session[env];
    if (to_session.size() < count) to_session.resize(count, NONE);
    std::vector<U> missing;
    U cursor = env;
    while (to_session[cursor] == NONE) {
      missing.push_back(cursor);
      cursor = parents[cursor];
    }
    for (auto i = missing.rbegin(); i != missing.rend(); ++i) {
      U id = *i;
      std::vector<uint64_t> mask(session.p->specs[specs[id]].required.size());
      if (!mask.empty()) mask[0] = masks[id];
      U target = session.environment(to_session[parents[id]], specs[id], std::move(mask));
      to_session[id] = target;
    }
    return to_session[env];
  }
};
