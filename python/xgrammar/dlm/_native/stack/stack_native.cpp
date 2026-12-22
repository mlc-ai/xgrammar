// Isolated native implementation. No Python API, callbacks, Torch, or GPU.
// V3 cold: shared RTN + symbolic token programs, including residual RETURN.
// Warm: apply immutable token programs and build a unique-state adjacency view.
// clang-format off
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "choice_frontier_core.hpp"
#include "identity_ranges.hpp"
#include "planner_parallel.hpp"
#include "../token_partition.hpp"
#include "symbolic_choice_core.hpp"
// clang-format on

namespace ns {
using U = uint32_t;
using I = int32_t;
void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
constexpr U NONE = UINT32_MAX;
constexpr uint64_t INF = UINT64_MAX / 4;
struct Reader {
  const uint8_t* p;
  size_t n, k = 0;
  Reader(const void* d, size_t len) : p(static_cast<const uint8_t*>(d)), n(len) {
    require(d || !len, "null input");
    require(len <= (size_t(512) << 20), "input byte cap");
  }
  U u() {
    require(n - k >= 4, "truncated input");
    U x = 0;
    for (int j = 0; j < 4; ++j) x |= U(p[k++]) << (8 * j);
    return x;
  }
  I i() { return static_cast<I>(u()); }
  uint64_t q() {
    uint64_t lo = u();
    return lo | (uint64_t(u()) << 32);
  }
  U count(U cap = 1000000) {
    U x = u();
    require(x <= cap && x <= n - k, "invalid/capped count");
    return x;
  }
  void magic(const char* s) {
    require(n - k >= 8 && std::memcmp(p + k, s, 8) == 0, "artifact ABI/magic mismatch");
    k += 8;
  }
  void end() { require(k == n, "unexpected trailing bytes"); }
};
template <class T>
struct VecHash {
  size_t operator()(const std::vector<T>& v) const {
    size_t h = v.size();
    for (auto x : v) h ^= std::hash<T>{}(x) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};
using Op = dconstrain::symbolic_choice::ChoiceOp;
struct Spec {
  U fields;
  U required = 0;
};
struct Node {
  bool accept = false;
  std::vector<U> eps;
  std::vector<std::pair<U, U>> calls;
  std::vector<std::pair<U, Op>> choices;
  // Rows are immutable after loading. Keep them contiguous and ordered
  // instead of allocating a separate tree node for every possible byte.
  std::vector<std::pair<U, std::vector<std::pair<U, I>>>> bytes;
  std::array<U, 256> effect;
  Node() { effect.fill(NONE); }
};
struct Effect {
  I pc;
  I delta;
  std::vector<U> push;
  std::vector<Op> ops;
  bool operator<(const Effect& b) const {
    return std::tie(pc, delta, push, ops) < std::tie(b.pc, b.delta, b.push, b.ops);
  }
};
struct Program {
  U root = 0;
  std::vector<Node> nodes;
  std::vector<Spec> specs;
  std::vector<uint64_t> minimum;
  std::vector<std::vector<Effect>> effects;
  // No concrete stack/config/environment registry can be owned here.
};
Op get_op(Reader& r) { return {r.u(), r.u(), r.i()}; }
void read_raw(Reader& r, Program& p) {
  p.root = r.u();
  U n = r.count(100000), m = r.count(100000);
  require(n && p.root < n, "invalid root");
  p.specs.resize(m);
  for (auto& s : p.specs) {
    s.fields = r.u();
    require(s.fields <= 30, "choice field cap");
    require(r.u() == U(s.fields != 0), "choice mask shape");
    uint64_t mask = s.fields ? r.q() : 0;
    require(!(mask >> s.fields), "required mask overflow");
    s.required = U(mask);
  }
  p.nodes.resize(n);
  for (auto& a : p.nodes) {
    U ac = r.u();
    require(ac < 2, "invalid accept bit");
    a.accept = ac;
    for (U j = r.count(); j; --j) {
      U x = r.u();
      require(x < n, "bad epsilon target");
      a.eps.push_back(x);
    }
    for (U j = r.count(); j; --j) {
      U x = r.u(), y = r.u();
      require(x < n && y < n, "bad call target");
      a.calls.emplace_back(x, y);
    }
    for (U j = r.count(); j; --j) {
      U x = r.u();
      Op o = get_op(r);
      require(x < n && o.kind <= Op::Semantic, "bad choice target/op");
      if (o.kind != Op::Semantic) {
        require(o.spec < m, "bad choice spec");
        if (o.is_selection())
          require(o.field >= 0 && U(o.field) < p.specs[o.spec].fields, "bad choice field");
        else
          require(o.field == -1, "bad choice sentinel");
      }
      a.choices.emplace_back(x, o);
    }
    const U width = r.count(256);
    a.bytes.reserve(width);
    std::array<bool, 256> seen{};
    bool ordered = true;
    for (U j = 0; j < width; ++j) {
      U b = r.u();
      require(b < 256 && !seen[b], "duplicate/invalid byte");
      seen[b] = true;
      if (j && b < a.bytes.back().first) ordered = false;
      a.bytes.emplace_back();
      a.bytes.back().first = b;
      auto& row = a.bytes.back().second;
      for (U k = r.count(); k; --k) {
        U x = r.u();
        I d = r.i();
        require(x < n && d >= -1 && d <= 1, "bad byte edge");
        row.emplace_back(x, d);
      }
      require(!row.empty(), "empty byte row");
    }
    if (!ordered)
      std::sort(a.bytes.begin(), a.bytes.end(), [](const auto& x, const auto& y) {
        return x.first < y.first;
      });
  }
}
void minimums(Program& p) {
  U n = p.nodes.size();
  p.minimum.assign(n, INF);
  std::vector<std::vector<std::pair<U, U>>> rev(n);
  std::vector<std::array<U, 3>> calls;
  std::vector<std::vector<U>> rev_calls(n);
  for (U s = 0; s < n; ++s) {
    auto& a = p.nodes[s];
    for (U x : a.eps) rev[x].emplace_back(s, 0);
    for (auto& [x, o] : a.choices) {
      (void)o;
      rev[x].emplace_back(s, 0);
    }
    for (auto& [b, row] : a.bytes) {
      (void)b;
      for (auto [x, d] : row) {
        (void)d;
        rev[x].emplace_back(s, 1);
      }
    }
    for (auto [x, y] : a.calls) {
      U id = calls.size();
      calls.push_back({s, x, y});
      rev_calls[x].push_back(id);
      if (x != y) rev_calls[y].push_back(id);
    }
  }
  std::deque<U> q;
  auto relax = [&](U x, uint64_t d) {
    if (d < p.minimum[x]) {
      p.minimum[x] = d;
      q.push_back(x);
    }
  };
  for (U x = 0; x < n; ++x)
    if (p.nodes[x].accept) relax(x, 0);
  while (!q.empty()) {
    U x = q.front();
    q.pop_front();
    for (auto [s, c] : rev[x]) relax(s, std::min(INF, p.minimum[x] + c));
    for (U id : rev_calls[x]) {
      auto [s, a, b] = calls[id];
      if (p.minimum[a] != INF && p.minimum[b] != INF)
        relax(s, std::min(INF, p.minimum[a] + p.minimum[b]));
    }
  }
}
std::vector<Effect> local_effect(const Program& p, const std::vector<std::pair<U, I>>& byte_edges) {
  // All pushed PCs below are literal instruction operands. No incoming caller
  // stack or concrete choice environment is instantiated by this cold pass.
  std::deque<Effect> todo;
  std::set<Effect> seen, out;
  for (auto [pc, d] : byte_edges) todo.push_back({I(pc), d, {}, {}});
  while (!todo.empty()) {
    auto t = std::move(todo.front());
    todo.pop_front();
    if (!seen.insert(t).second) continue;
    require(seen.size() <= 100000, "cold local-program closure cap");
    auto& n = p.nodes.at(t.pc);
    for (U x : n.eps) {
      auto v = t;
      v.pc = x;
      todo.push_back(std::move(v));
    }
    for (auto [x, ret] : n.calls) {
      auto v = t;
      v.pc = x;
      v.push.push_back(ret);
      require(v.push.size() <= 1024, "local PUSH sequence cap");
      todo.push_back(std::move(v));
    }
    for (auto& [x, o] : n.choices) {
      auto v = t;
      v.pc = x;
      if (o.kind != Op::Semantic) v.ops.push_back(o);
      require(v.ops.size() <= 4096, "local choice sequence cap");
      todo.push_back(std::move(v));
    }
    if (n.accept) {
      auto v = t;
      if (v.push.empty()) {
        v.pc = -1;
        out.insert(std::move(v));
      } else {
        v.pc = v.push.back();
        v.push.pop_back();
        todo.push_back(std::move(v));
      }
    }
    if (!n.bytes.empty()) out.insert(t);
  }
  return {out.begin(), out.end()};
}
void compile(Program& p) {
  minimums(p);
  // Give each distinct transition list an ID in bytecode order before
  // computing the independent closures. Map keys have stable addresses.
  using Edges = std::vector<std::pair<U, I>>;
  std::map<Edges, U> memo;
  std::vector<const Edges*> inputs;
  // Repeated deterministic transitions can reuse the assigned ID before closure expansion.
  std::vector<U> singleton(p.nodes.size(), NONE);
  for (auto& node : p.nodes)
    for (auto& [b, raw] : node.bytes) {
      if (raw.size() == 1 && raw.front().second == 0) {
        U& previous = singleton[raw.front().first];
        if (previous != NONE) {
          node.effect[b] = previous;
          continue;
        }
      }
      auto key = raw;
      std::sort(key.begin(), key.end());
      key.erase(std::unique(key.begin(), key.end()), key.end());
      auto [it, inserted] = memo.try_emplace(std::move(key), U(inputs.size()));
      if (inserted) inputs.push_back(&it->first);
      node.effect[b] = it->second;
      if (raw.size() == 1 && raw.front().second == 0) singleton[raw.front().first] = it->second;
    }
  p.effects.resize(inputs.size());
  auto compute = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) p.effects[i] = local_effect(p, *inputs[i]);
  };
  if (inputs.size() >= 256)
    fa_decode::planner_parallel::SharedTeam().For(inputs.size(), 32, compute);
  else
    compute(0, inputs.size());
}
std::shared_ptr<const Program> load(const void* data, size_t length) {
  Reader r(data, length);
  r.magic("NSRAW001");
  auto p = std::make_shared<Program>();
  read_raw(r, *p);
  r.end();
  compile(*p);
  return p;
}
using Thread = std::array<I, 4>;  // pc, stack, depth, environment
using Threads = std::vector<Thread>;
struct ThreadsHash {
  size_t operator()(const Threads& v) const {
    size_t h = 0;
    for (auto t : v)
      for (auto x : t) h ^= std::hash<I>{}(x) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};
struct ThreadHash {
  size_t operator()(const Thread& v) const {
    size_t h = 0;
    for (auto x : v) h ^= std::hash<I>{}(x) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};
#include "instance_pages.hpp"
#include "state_index.hpp"
void canonicalize(Threads& a) {
  std::sort(a.begin(), a.end());
  a.erase(std::unique(a.begin(), a.end()), a.end());
}
struct Return {
  U parent, pc;
  bool live;
};
#include "compact_environments.hpp"
struct TrieBuildNode {
  std::map<uint8_t, U> children;
  std::vector<U> tokens;
};
struct TrieNode {
  U edge_begin = 0, edge_end = 0;
  std::vector<U> tokens;
};
using TokenSet = std::shared_ptr<const std::vector<U>>;
struct LexicalProjection;
struct Vocabulary {
  mutable std::mutex lexical_mutex;
  mutable std::vector<std::shared_ptr<const LexicalProjection>> lexical_rows;
  U count = 0;
  std::vector<TrieNode> trie;
  std::vector<std::pair<uint8_t, U>> edges;
  std::vector<U> pads;
  std::array<bool, 256> atomic_bytes{};
  std::array<std::array<bool, 256>, 2> atomic_pairs{};
  bool pair_aligned = true;
  explicit Vocabulary(Reader& r) {
    r.magic("NSVOC001");
    count = r.count(1000000);
    std::vector<TrieBuildNode> building{{}};
    for (U t = 0; t < count; ++t) {
      I len = r.i();
      if (len == -1) {
        pads.push_back(t);
        continue;
      }
      require(len >= 0 && len <= 1048576 && size_t(len) <= r.n - r.k, "bad token length");
      U node = 0;
      if (len == 1) atomic_bytes[r.p[r.k]] = true;
      if (len == 2 && r.p[r.k] < 2) atomic_pairs[r.p[r.k]][r.p[r.k + 1]] = true;
      if (len % 2) pair_aligned = false;
      for (I j = 0; j < len; ++j) {
        auto b = r.p[r.k++];
        auto it = building[node].children.find(b);
        if (!(j % 2) && b > 1) pair_aligned = false;
        if (it == building[node].children.end()) {
          U dst = building.size();
          building[node].children.emplace(b, dst);
          building.emplace_back();
          node = dst;
        } else
          node = it->second;
        require(building.size() <= 4000000, "vocabulary trie cap");
      }
      building[node].tokens.push_back(t);
    }
    r.end();
    // Model-owned immutable CSR edges preserve trie IDs and byte order.
    // Release all builder maps before any schema token projection begins.
    trie.reserve(building.size());
    edges.reserve(building.size() - 1);
    for (auto& node : building) {
      U begin = edges.size();
      for (auto edge : node.children) edges.push_back(edge);
      trie.push_back({begin, U(edges.size()), std::move(node.tokens)});
    }
  }
};
// clang-format off
#include "lexical_projection.hpp"
#include "productivity.hpp"
#include "token_program.hpp"
#include "template_graph.hpp"
#include "row_scratch.hpp"
// clang-format on
struct Session {
  std::unique_ptr<std::unordered_map<U, U>> completion_tokens;
  std::shared_ptr<const Program> p;
  U cap, start;
  std::vector<Return> stacks{{0, 0, true}};
  std::unordered_map<uint64_t, U> stack_ids;
  Environments envs;
  std::vector<Threads> states{{}};
  StateIndex state_ids;
  InstancePages single_states;
  std::unordered_map<Threads, U, ThreadsHash> closures;
  using Row = std::vector<std::pair<U, U>>;
  std::unordered_map<U, Row> rows;
  // Exact disjoint token partitions: shared token IDs, not one edge per spelling.
  std::shared_ptr<const TokenProgram> token_program;
  // Enabled only by the explicit lazy-window path. The immutable cold object
  // owns per-PC summaries; only actual request stacks are composed here.
  bool lazy_productivity = false;
  std::vector<ReturnSummary> stack_summaries;
  std::vector<int8_t> productive_cache;
  std::unordered_map<std::vector<U>, std::shared_ptr<const PartitionRecipe>, VecHash<U>> recipes;
  uint64_t recipe_bytes = 0;
  static constexpr uint64_t recipe_budget = 8ull << 20;
  RowScratch contribution_scratch;
  RowJobSet row_seen;
  std::vector<RowJob> row_work;
  std::vector<U> row_groups, row_destinations;
  std::vector<const Threads*> row_targets;
  Threads row_combined;
  // clang-format off
#include "template_binding.hpp"
#include "head_overlay.hpp"
#include "env_completion_certificate.hpp"
#include "completion_memo.hpp"
#include "env_productivity.hpp"
  // clang-format on
  explicit Session(std::shared_ptr<const TokenProgram> tokens, U limit)
      : p(tokens->program), cap(limit), envs(limit), token_program(std::move(tokens)) {
    require(cap >= 2 && cap <= 8000000, "session cap range");
    state_ids.insert(StateIndex::hash({}), 0);
    start = closure({Thread{I(p->root), 0, 0, 0}});
  }
  const std::vector<U>& tokens(U group) const { return *token_program->groups.values.at(group); }
  U intern(Threads v) {
    canonicalize(v);
    return intern_canonical(v);
  }
  U intern_canonical(const Threads& v) {
    U base = find_shared_state(v);
    if (base != NONE) return base;
    U known = NONE, hash = 0;
    if (v.size() == 1)
      known = single_states.find(v[0]);
    else {
      hash = StateIndex::hash(v);
      known = state_ids.find(v, hash, [&](U id) -> const Threads& { return state_at(id); });
    }
    if (known != NONE) return known;
    require(state_count() < cap, "native state cap");
    U id = state_count();
    states.push_back(v);
    if (v.size() == 1)
      single_states.put(v[0], id);
    else
      state_ids.insert(hash, id);
    return id;
  }
  U push(U parent, U ret) {
    uint64_t k = (uint64_t(parent) << 32) | ret;
    if (shared_head && parent < head_stacks) {
      auto found = shared_head->stack_ids.find(k);
      if (found != shared_head->stack_ids.end()) {
        return found->second;
      }
    }
    auto it = stack_ids.find(k);
    if (it != stack_ids.end()) return it->second;
    require(stack_count() < cap, "native return-stack cap");
    U id = stack_count();
    bool live = stack_at(parent).live && p->minimum[ret] != INF;
    stacks.push_back({parent, ret, live});
    stack_ids.emplace(k, id);
    if (lazy_productivity)
      stack_summaries.push_back(
          compose_return(token_program->productivity.pc[ret], stack_summary(parent))
      );
    return id;
  }
  void enable_lazy_productivity() {
    require(
        token_program && token_program->productivity.valid,
        "lazy productivity certificate unavailable"
    );
    if (lazy_productivity) return;
    stack_summaries.reserve(stack_count());
    stack_summaries.push_back({0, 0});
    for (U i = 1; i < stack_count(); ++i) {
      auto frame = stack_at(i);
      stack_summaries.push_back(
          compose_return(token_program->productivity.pc[frame.pc], stack_summary(frame.parent))
      );
    }
    lazy_productivity = true;
  }
  bool productive(U state) {
    require(
        lazy_productivity && state < state_count(), "lazy productivity not bound/invalid state"
    );
    int cached = known_productivity(state);
    if (cached >= 0) return cached;
    bool result = false;
    const auto& proof = token_program->productivity;
    for (const auto& t : state_at(state)) {
      if (!p->specs.empty()) {
        if (environment_productive(t)) {
          result = true;
          break;
        }
        continue;
      }
      if (t[0] < 0) {
        if (t == Thread{-1, 0, 0, 0}) {
          result = true;
          break;
        }
        continue;
      }
      const auto local = proof.pc[t[0]];
      if (!local.known()) continue;
      require(proof.phase[t[0]] == 0, "lazy productivity requires atomic token boundary");
      auto suffix = compose_return(local, stack_summary(t[1]));
      if (suffix.known() && t[2] >= suffix.need && int64_t(t[2]) + suffix.delta == 0) {
        result = true;
        break;
      }
    }
    remember_productivity(state, result);
    return result;
  }
  U apply(U env, const Op& o) { return envs.apply(*p, env, o); }
  bool live(const Thread& t) const {
    return t[0] == -1 || (p->minimum[t[0]] != INF && stack_at(t[1]).live);
  }
  U closure(Threads seeds) {
    canonicalize(seeds);
    auto known = closures.find(seeds);
    if (known != closures.end()) return known->second;
    require(closures.size() < cap, "native closure-cache cap");
    std::deque<Thread> q(seeds.begin(), seeds.end());
    std::unordered_set<Thread, ThreadHash> seen;
    Threads ready;
    while (!q.empty()) {
      Thread t = q.front();
      q.pop_front();
      if (!seen.insert(t).second) continue;
      require(seen.size() < cap, "native epsilon closure cap");
      if (!live(t)) continue;
      if (t[0] == -1) {
        ready.push_back(t);
        continue;
      }
      auto& n = p->nodes[t[0]];
      for (U x : n.eps) {
        auto v = t;
        v[0] = x;
        q.push_back(v);
      }
      for (auto [x, ret] : n.calls) {
        auto v = t;
        v[0] = x;
        v[1] = push(t[1], ret);
        q.push_back(v);
      }
      for (auto& [x, o] : n.choices) {
        U e = apply(t[3], o);
        if (e != NONE) {
          auto v = t;
          v[0] = x;
          v[3] = e;
          q.push_back(v);
        }
      }
      if (n.accept) {
        if (t[1]) {
          auto ret = stack_at(t[1]);
          q.push_back({I(ret.pc), I(ret.parent), t[2], t[3]});
        } else if (t[2] == 0 && t[3] == 0)
          ready.push_back({-1, 0, 0, 0});
      }
      if (!n.bytes.empty()) ready.push_back(t);
    }
    U id = intern(std::move(ready));
    closures.emplace(std::move(seeds), id);
    return id;
  }
  bool complete(U state) const {
    require(state < state_count(), "unknown session state");
    auto& s = state_at(state);
    return std::binary_search(s.begin(), s.end(), Thread{-1, 0, 0, 0});
  }
  std::shared_ptr<const PartitionRecipe> recipe(const std::vector<U>& groups) {
    if (shared_head) {
      auto found = shared_head->recipes.find(groups);
      if (found != shared_head->recipes.end()) {
        return found->second;
      }
    }
    auto found = recipes.find(groups);
    if (found != recipes.end()) {
      return found->second;
    }
    auto result = make_partition_recipe(*token_program, groups);
    uint64_t bytes = result->storage_bytes() + groups.capacity() * sizeof(U) + 96;
    if (bytes <= recipe_budget - recipe_bytes) {
      recipes.emplace(groups, result);
      recipe_bytes += bytes;
    }
    return result;
  }
  bool apply_symbol(const Thread& t, const Symbol& e, Thread& result) {
    if (int64_t(t[2]) + e.minimum < 0) return false;
    U env = t[3];
    for (const auto& op : e.ops) {
      env = apply(env, op);
      if (env == NONE) return false;
    }
    U stack = t[1];
    for (U ret : e.push) stack = push(stack, ret);
    int64_t depth = int64_t(t[2]) + e.delta;
    require(depth <= INT32_MAX, "container depth overflow");
    result = {e.pc, I(stack), I(depth), I(env)};
    return live(result);
  }
  const Row& row(U state) {
    if (shared_head && state < head_states) {
      const auto& base = shared_head->rows;
      auto found = base.find(state);
      if (found != base.end()) {
        return found->second;
      }
    }
    auto known = rows.find(state);
    if (known != rows.end()) {
      return known->second;
    }
    require(rows.size() < cap, "native token row cap");
    TemplateBinding binding;
    const TemplateNode* pattern = nullptr;
    if (templates) {
      binding = template_binding(state);
      if (binding.node != NONE) {
        pattern = return_variant(binding.node, binding.stack);
        if (pattern->uniform_environment && pattern->holes.empty() &&
            binding.depth >= pattern->need &&
            int64_t(binding.depth) + pattern->max_delta <= INT32_MAX) {
          auto packed = instantiate_template_row(*pattern, binding);
          return rows.emplace(state, std::move(packed)).first->second;
        }
      }
    }
    // Contributions have already-compiled token selectors. No token-trie walk,
    // byte replay, or per-token target sorting occurs in this path.
    contribution_scratch.begin(token_program->source_group_count);
    auto contribution = [&](U group) -> Threads& { return contribution_scratch.get(group); };
    auto& work = row_work;
    work.clear();
    auto& seen = row_seen;
    seen.begin();
    if (pattern)
      template_contributions(*pattern, binding);
    else {
      const auto& input =
          state_at(state);  // No state interning occurs until after this input loop.
      for (auto t : input) {
        if (t[0] == -1) {
          contribution(token_program->pad_group).push_back(t);
          contribution(token_program->empty_piece_group).push_back(t);
        } else if (!template_thread_contributions(t))
          work.push_back({t, token_program->find(t[0], 0)});
      }
    }
    while (!work.empty()) {
      auto job = work.back();
      work.pop_back();
      if (!seen.insert(job)) continue;
      require(seen.size() < uint64_t(cap) * 8, "token residual dispatch cap");
      const auto& r = token_program->rows[job.row];
      for (const auto& e : r.emit) {
        Threads* dst = nullptr;
        for (const auto& effect : e.effects) {
          Thread target;
          if (apply_symbol(job.thread, effect, target)) {
            if (!dst) dst = &contribution(e.group);
            dst->push_back(target);
          }
        }
      }
      for (const auto& e : r.residual) {
        Thread t;
        if (!apply_symbol(job.thread, e.effect, t)) continue;
        if (t[1]) {
          auto ret = stack_at(t[1]);
          t[0] = ret.pc;
          t[1] = ret.parent;
          work.push_back({t, token_program->find(ret.pc, e.node)});
        } else if (t[2] == 0 && t[3] == 0)
          contribution(e.terminal_group).push_back({-1, 0, 0, 0});
      }
    }
    auto& groups = row_groups;
    groups.clear();
    auto& targets = row_targets;
    targets.clear();
    contribution_scratch.each([&](U group, Threads& target) {
      if (!group || target.empty()) return;
      canonicalize(target);
      groups.push_back(group);
      targets.push_back(&target);
    });
    auto plan = pattern && groups == pattern->groups ? pattern->plan : recipe(groups);
    Row packed;
    packed.reserve(plan->parts.size());
    // A recipe names symbolic contribution slots, never concrete stacks/envs.
    // Bind each distinct union once; disjoint targets are referenced, not copied.
    auto& destinations = row_destinations;
    destinations.clear();
    destinations.reserve(plan->owners.size());
    for (const auto& owners : plan->owners) {
      U dst = 0;
      if (owners.size() == 1) {
        const auto& target = *targets[owners[0]];
        dst = intern_canonical(target);
      } else {
        auto& combined = row_combined;
        combined.clear();
        size_t n = 0;
        for (U i : owners) n += targets[i]->size();
        combined.reserve(n);
        for (U i : owners) combined.insert(combined.end(), targets[i]->begin(), targets[i]->end());
        canonicalize(combined);
        dst = intern_canonical(combined);
      }
      destinations.push_back(dst);
    }
    for (const auto& part : plan->parts) {
      U dst = destinations[part.owner];
      if (dst) packed.emplace_back(part.group, dst);
    }
    contribution_scratch.finish();
    finish_row_vector(work, 1024);
    finish_row_vector(groups, 4096);
    finish_row_vector(targets, 4096);
    finish_row_vector(destinations, 4096);
    finish_row_vector(row_combined, 256);
    return rows.emplace(state, std::move(packed)).first->second;
  }
};
// clang-format off
#include "compact_window.hpp"
#include "proposal_window.hpp"
#include "deferred_env_window.hpp"
// clang-format on
// Own the entire cold result as one unit. Windows retain their token
// program, and each cursor either overlays the first block or builds exact
// windows when the tokenizer has incomplete byte coverage.
struct Schema {
  std::shared_ptr<const TokenProgram> tokens;
  std::shared_ptr<const Session> head;
  U edge_cap = 5000000;

  std::unique_ptr<Window> prepare(U horizon, bool any_order) {
    if (!tokens->productivity.valid) return {};
    if (any_order) edge_cap = 80000000;
    auto base = std::make_shared<Session>(tokens, any_order ? 8000000 : 100000);
    base->bind_templates(compile_templates(tokens, 8192));
    base->enable_lazy_productivity();
    auto window = build(base.get(), base->start, horizon, false, base->cap, edge_cap, false, true);
    head = std::move(base);
    return window;
  }
};
}  // namespace ns

namespace {
thread_local std::string error;
using VocabularyHandle = std::shared_ptr<const ns::Vocabulary>;
using ns::Schema;
using ns::Session;
using ns::U;
using ns::Window;
// C ABI calls return pointers or nonnegative results. Keep a single
// per-thread exception boundary, including for Python's worker pool.
template <class Fn>
auto checked(Fn fn) noexcept -> decltype(fn()) {
  try {
    return fn();
  } catch (const std::exception& e) {
    error = e.what();
  } catch (...) {
    error = "unknown native exception";
  }
  if constexpr (std::is_pointer_v<decltype(fn())>)
    return nullptr;
  else
    return -1;
}
}  // namespace
extern "C" {
const char* ns_error() { return error.c_str(); }
void* ns_vocab(const void* b, size_t n) {
  return checked([&] {
    ns::Reader r(b, n);
    return new VocabularyHandle(std::make_shared<ns::Vocabulary>(r));
  });
}
void ns_vocab_delete(VocabularyHandle* v) { delete v; }
Schema* ns_compile_stack(
    const void* b, size_t n, VocabularyHandle* v, U horizon, int any_order, Window** first
) {
  return checked([&] {
    auto schema = std::make_unique<Schema>();
    schema->tokens = ns::compile_tokens(ns::load(b, n), *v);
    *first = schema->prepare(horizon, any_order).release();
    return schema.release();
  });
}
void ns_schema_delete(Schema* s) { delete s; }
Session* ns_request(const Schema* s, U* start) {
  return checked([&] {
    auto session =
        s->head ? std::make_unique<Session>(s->head) : std::make_unique<Session>(s->tokens, 100000);
    *start = session->start;
    return session.release();
  });
}
void ns_session_delete(Session* s) { delete s; }
int ns_state_productive(Session* s, U state) {
  return checked([&] {
    s->enable_lazy_productivity();
    return int(s->productive(state));
  });
}
// Validate a whole tape with a single GIL release. State zero means rejection.
U ns_replay(Session* s, U state, const U* tape, size_t n) {
  return checked([&] {
    for (size_t i = 0; i < n && state; ++i) {
      ns::require(tape[i] < s->token_program->vocab->count, "token ID out of range");
      U next = 0;
      for (auto [group, target] : s->row(state)) {
        const auto& ids = s->tokens(group);
        if (std::binary_search(ids.begin(), ids.end(), tape[i])) {
          next = target;
          break;
        }
      }
      state = next;
    }
    return state;
  });
}
Window* ns_prepare_window(
    Session* s, const Schema* schema, U state, U h, int final, int64_t future, int adaptive
) {
  return checked([&] {
    ns::require(s->token_program == schema->tokens, "window token program mismatch");
    const auto cells = s->cap, edges = schema->edge_cap;
    if (future >= 0 && (uint64_t(future) <= h || schema->head)) {
      ns::require(uint64_t(future) <= UINT32_MAX, "future budget out of range");
      return ns::budget_window(s, state, h, U(future), cells, edges).release();
    }
    if (!schema->head) return ns::build(s, state, h, final, cells, edges, !final).release();
    if (adaptive) return ns::build_factored(s, state, h, final, cells, edges, true).release();
    return ns::build(s, state, h, final, cells, edges, false, true).release();
  });
}
int ns_window_admits_proposal(
    const Window* w, const U* tape, size_t n, const U* reserved, size_t nr
) {
  return checked([&] {
    ns::require(tape && n == w->horizon && reserved, "proposal shape mismatch");
    return int(ns::admits_proposal(*w, tape, reserved, nr));
  });
}
void ns_window_delete(Window* w) { delete w; }
U* ns_graph_columns(const Window* w, const U* groups, size_t n, size_t* count) {
  return checked([&] { return ns::graph_columns(*w, groups, n, count); });
}
void ns_graph_delete(U* data) { delete[] data; }
int64_t* ns_member_columns(
    const Window* w, const U* groups, size_t n, const int64_t* ids, size_t size, size_t* count
) {
  return checked([&] { return ns::member_columns(*w, groups, n, ids, size, count); });
}
void ns_members_delete(int64_t* data) { delete[] data; }
}
