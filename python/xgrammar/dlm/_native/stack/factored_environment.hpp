// Intern common operations and optional disjunctive guards once. References
// into the ordered map remain stable as more structural rows are discovered.
namespace choice = fa_decode::choice_frontier;

struct ChoicePrograms {
  using Key = std::pair<std::vector<Op>, std::vector<std::vector<Op>>>;
  std::map<Key, I> ids;
  std::vector<const Key*> actions;
  I transition(const std::vector<Op>& common, std::vector<std::vector<Op>> guards = {}) {
    // An empty pending program witnesses the OR guard unconditionally.
    if (std::any_of(guards.begin(), guards.end(), [](const auto& x) { return x.empty(); }))
      guards.clear();
    std::sort(guards.begin(), guards.end());
    guards.erase(std::unique(guards.begin(), guards.end()), guards.end());
    if (common.empty() && guards.empty()) return -1;
    Key key{common, std::move(guards)};

    auto [it, added] = ids.emplace(std::move(key), I(actions.size()));
    if (added) {
      require(ids.size() <= 1000000, "factored choice-program cap");
      actions.push_back(&it->first);
    }
    return it->second;
  }
  U run(const Program& p, Environments& table, U source, U effect) const {
    auto apply = [&](U id, const std::vector<Op>& ops) {
      for (const Op& op : ops) {
        id = table.apply(p, id, op);
        if (id == NONE) break;
      }
      return id;
    };
    const auto& [common, guards] = *actions.at(effect);
    U target = apply(source, common);
    if (target == NONE || guards.empty()) return target;
    // Evaluate every guard in canonical order: even non-committing programs
    // contribute frame IDs to the deterministic numbering of the frontier.
    bool valid = false;
    for (const auto& guard : guards) valid |= apply(target, guard) != NONE;
    return valid ? target : NONE;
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
      if (op.kind == Op::Semantic) continue;
      if (op.kind > completion_close_range || op.spec >= p.specs.size() ||
          p.specs[op.spec].fields > 30) {
        possible = false;
        break;
      }
      if (op.kind == Op::Push) {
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
      if (op.is_selection()) {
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
          if (op.kind == Op::First) {
            if (current.added) {
              possible = false;
              break;
            }
            guard->zero = true;
          } else if (!current.added)
            guard->nonzero = true;
          guard->forbidden |= bit;
        } else if ((op.kind == Op::First && current.added) ||
                   (op.kind == Op::Next && !current.added)) {
          possible = false;
          break;
        }
        current.added |= bit;
      } else {
        U required = p.specs[op.spec].required;
        if (op.kind == Op::Close) {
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

  bool accepts(U env, const Environments& table) const {
    if (!possible) return false;
    for (const auto& frame : frames) {
      if (!env) return false;
      const auto& current = table.at(env);
      if (current.spec < frame.spec || current.spec > frame.last_spec) return false;
      const U mask = current.mask;
      if ((mask & frame.required) != frame.required || (mask & frame.forbidden) ||
          (frame.zero && mask) || (frame.nonzero && !mask))
        return false;
      env = current.parent;
    }
    return env == 0;
  }
};

struct EffectMemo {
  struct Entry {
    uint64_t key = UINT64_MAX;
    U target = NONE;
  };
  std::vector<Entry> entries;
  explicit EffectMemo(size_t count) : entries(count) {}
  static uint64_t key(U source, U effect) { return (uint64_t(effect) << 32) | source; }
  size_t slot(uint64_t key) const {
    auto x = (key ^ (key >> 29)) * UINT64_C(0x9e3779b97f4a7c15);
    return (x ^ (x >> 32)) & (entries.size() - 1);
  }
  template <class Compute>
  U get(uint64_t key, Compute compute) {
    auto& entry = entries[slot(key)];
    if (entry.key != key) entry = {key, compute()};
    return entry.target;
  }
};

// The scalar and bulk walks extend a private snapshot. Only a completion
// proof needing the concrete stack exports its chain back to the session.
struct FactoredEnvironments {
  Session& session;
  Environments table;
  ChoicePrograms programs;
  EffectMemo memo;
  U initial;
  std::vector<U> exported;
  explicit FactoredEnvironments(Session& s)
      : session(s), table(s.cap, &s.envs), memo(256), initial(table.size()) {
    size_t slots = 256;
    while (slots < std::min<size_t>(1 << 18, size_t(initial) * 8)) slots *= 2;
    memo.entries.resize(slots);
  }
  U size() const { return table.size(); }
  U apply(U source, I effect) {
    if (effect < 0) return source;
    return memo.get(EffectMemo::key(source, effect), [&] {
      return programs.run(*session.p, table, source, effect);
    });
  }
  U export_env(U id) {
    if (id < initial) return id;
    if (exported.size() < size() - initial) exported.resize(size() - initial, NONE);
    std::vector<U> path;
    while (id >= initial && exported[id - initial] == NONE) {
      path.push_back(id);
      id = table.at(id).parent;
    }
    U parent = id < initial ? id : exported[id - initial];
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      const auto& frame = table.at(*it);
      parent = session.envs.intern(parent, frame.spec, frame.mask);
      exported[*it - initial] = parent;
    }
    return parent;
  }
};
