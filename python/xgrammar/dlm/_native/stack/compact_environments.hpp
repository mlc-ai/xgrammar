// A frame tracks which keys of one JSON object have appeared. The grammar
// frontend admits at most 30 keys per any-order object. Fixed-order objects
// use ordinary grammar rules and do not consume a frame.
struct Env {
  U parent, spec, mask;
  bool operator==(Env b) const { return parent == b.parent && spec == b.spec && mask == b.mask; }
  size_t hash() const {
    uint64_t x = (uint64_t(parent) << 32) | spec;
    x ^= mask + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    return size_t(x ^ (x >> 31));
  }
};

struct EnvLimit : std::runtime_error {
  EnvLimit() : std::runtime_error("native environment cap") {}
};

// The concrete cursor, symbolic traversal and completion search all execute
// the same instructions. Borrowing a prefix snapshots its ID range only.
class Environments {
  const Environments* prefix;
  U base, limit;
  bool transient;
  std::vector<Env> frames;
  std::vector<U> slots;
  size_t lookup(Env key) const {
    size_t i = key.hash() & (slots.size() - 1);
    while (slots[i] && !(frames[slots[i] - base] == key)) i = (i + 1) & (slots.size() - 1);
    return i;
  }
  U find(Env key) const {
    if (prefix && key.parent < base) {
      U id = prefix->find(key);
      if (id < base) return id;
    }
    U id = slots.empty() ? 0 : slots[lookup(key)];
    return id ? id : NONE;
  }

 public:
  explicit Environments(U cap, const Environments* parent = nullptr, bool transient = false)
      : prefix(parent), base(parent ? parent->size() : 0), limit(cap), transient(transient) {
    if (!parent) frames.push_back({0, 0, 0});  // Empty stack, never indexed.
  }
  U size() const { return base + frames.size(); }
  const Env& at(U id) const { return id < base ? prefix->at(id) : frames.at(id - base); }
  // Per-thread overlays are reset after each independent look-up.
  void reset() {
    frames.clear();
    std::fill(slots.begin(), slots.end(), 0);
  }
  U intern(U parent, U spec, U mask) {
    Env key{parent, spec, mask};
    // A linear completion proof can never compare or publish frame IDs.
    // Avoid a hash allocation and prefix lookups for its temporary stack.
    if (transient) {
      if (size() >= limit) throw EnvLimit();
      frames.push_back(key);
      return size() - 1;
    }
    if (prefix && parent < base) {
      U known = prefix->find(key);
      if (known < base) return known;
    }
    if ((frames.size() + 1) * 2 > slots.size()) {
      slots.assign(std::max<size_t>(16, slots.size() * 2), 0);
      for (U i = base ? 0 : 1; i < frames.size(); ++i) slots[lookup(frames[i])] = base + i;
    }
    auto& id = slots[lookup(key)];
    if (id) return id;
    if (size() >= limit) throw EnvLimit();
    frames.push_back(key);
    id = size() - 1;
    return id;
  }
  U apply(const Program& p, U env, const Op& op) {
    if (op.kind == Op::Semantic) return env;
    if (op.kind == Op::Push) return intern(env, op.spec, 0);
    if (!env || at(env).spec != op.spec) return NONE;
    const auto frame = at(env);
    if (op.is_selection()) {
      U bit = U(1) << U(op.field);
      if ((op.kind == Op::First) != (frame.mask == 0) || (frame.mask & bit)) return NONE;
      return intern(frame.parent, op.spec, frame.mask | bit);
    }
    const U required = p.specs[op.spec].required;
    return (frame.mask & required) == required ? frame.parent : NONE;
  }
};
