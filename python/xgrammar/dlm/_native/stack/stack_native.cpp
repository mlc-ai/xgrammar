// Isolated native implementation. No Python API, callbacks, Torch, or GPU.
// V3 cold: shared RTN + symbolic token programs, including residual RETURN.
// Warm: apply immutable token programs and build a unique-state adjacency view.
// clang-format off
#include <algorithm>
#include <array>
#include <atomic>
#include "../observation_clock.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "choice_frontier_core.hpp"
#include "identity_ranges.hpp"
#include "planner_parallel.hpp"
#include "planner_dma_bridge.h"
#include "symbolic_choice_core.hpp"
// clang-format on

namespace ns {
using U = uint32_t;
using I = int32_t;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(xgrammar::dlm::ObservationTime() - t).count();
}
void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
constexpr U NONE = UINT32_MAX;
constexpr uint64_t INF = UINT64_MAX / 4;
struct Profile {};
#define NS_PROF(ID) ((void)0)
struct ObservationCount {
  constexpr ObservationCount(uint64_t = 0) {}
  void operator++() {}
  void operator+=(uint64_t) {}
};
struct Blob {
  std::vector<uint8_t> b;
};
struct Writer : Blob {
  void u(U v) {
    for (int i = 0; i < 4; ++i) b.push_back((v >> (8 * i)) & 255);
  }
  void i(I v) { u(static_cast<U>(v)); }
  void q(uint64_t v) {
    u(U(v));
    u(U(v >> 32));
  }
  void d(double v) {
    uint64_t x;
    std::memcpy(&x, &v, 8);
    q(x);
  }
  void magic(const char* s) { b.insert(b.end(), s, s + 8); }
};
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
  double d() {
    auto x = q();
    double v;
    std::memcpy(&v, &x, 8);
    return v;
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
uint64_t hash_bytes(const uint8_t* b, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
template <class T>
struct VecHash {
  size_t operator()(const std::vector<T>& v) const {
    size_t h = v.size();
    for (auto x : v) h ^= std::hash<T>{}(x) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};
struct Op {
  U kind, spec;
  I field;
  bool operator<(const Op& b) const {
    return std::tie(kind, spec, field) < std::tie(b.kind, b.spec, b.field);
  }
  bool operator==(const Op& b) const {
    return kind == b.kind && spec == b.spec && field == b.field;
  }
};
struct Spec {
  U fields;
  std::vector<uint64_t> required;
};
struct Node {
  bool accept = false;
  std::vector<U> eps;
  std::vector<std::pair<U, U>> calls;
  std::vector<std::pair<U, Op>> choices;
  std::map<U, std::vector<std::pair<U, I>>> bytes;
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
  double cold_ms = 0;
  uint64_t cold_local_work = 0;
  // No concrete stack/config/environment registry can be owned here.
};
void put_op(Writer& w, const Op& o) {
  w.u(o.kind);
  w.u(o.spec);
  w.i(o.field);
}
Op get_op(Reader& r) { return {r.u(), r.u(), r.i()}; }
void put_raw(Writer& w, const Program& p) {
  w.u(p.root);
  w.u(p.nodes.size());
  w.u(p.specs.size());
  for (auto& s : p.specs) {
    w.u(s.fields);
    w.u(s.required.size());
    for (auto x : s.required) w.q(x);
  }
  for (auto& n : p.nodes) {
    w.u(n.accept);
    w.u(n.eps.size());
    for (auto x : n.eps) w.u(x);
    w.u(n.calls.size());
    for (auto [x, y] : n.calls) {
      w.u(x);
      w.u(y);
    }
    w.u(n.choices.size());
    for (auto& [x, o] : n.choices) {
      w.u(x);
      put_op(w, o);
    }
    w.u(n.bytes.size());
    for (auto& [b, row] : n.bytes) {
      w.u(b);
      w.u(row.size());
      for (auto [x, d] : row) {
        w.u(x);
        w.i(d);
      }
    }
  }
}
void read_raw(Reader& r, Program& p) {
  p.root = r.u();
  U n = r.count(100000), m = r.count(100000);
  require(n && p.root < n, "invalid root");
  p.specs.resize(m);
  for (auto& s : p.specs) {
    s.fields = r.u();
    require(s.fields <= 4096, "choice field cap");
    U words = r.count(64);
    require(words == (s.fields + 63) / 64, "choice mask shape");
    for (U j = 0; j < words; ++j) s.required.push_back(r.q());
    if (words && s.fields % 64)
      require(!(s.required.back() >> (s.fields % 64)), "required mask overflow");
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
      require(x < n && o.kind <= 4, "bad choice target/op");
      if (o.kind != 4) {
        require(o.spec < m, "bad choice spec");
        if (o.kind == 1 || o.kind == 2)
          require(o.field >= 0 && U(o.field) < p.specs[o.spec].fields, "bad choice field");
        else
          require(o.field == -1, "bad choice sentinel");
      }
      a.choices.emplace_back(x, o);
    }
    for (U j = r.count(256); j; --j) {
      U b = r.u();
      require(b < 256 && !a.bytes.count(b), "duplicate/invalid byte");
      auto& row = a.bytes[b];
      for (U k = r.count(); k; --k) {
        U x = r.u();
        I d = r.i();
        require(x < n && d >= -1 && d <= 1, "bad byte edge");
        row.emplace_back(x, d);
      }
      require(!row.empty(), "empty byte row");
    }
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
std::vector<Effect> local_effect(Program& p, const std::vector<std::pair<U, I>>& byte_edges) {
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
    ++p.cold_local_work;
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
      if (o.kind != 4) v.ops.push_back(o);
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
  auto t = xgrammar::dlm::ObservationTime();
  minimums(p);
  std::map<std::vector<std::pair<U, I>>, U> memo;
  for (auto& node : p.nodes)
    for (auto& [b, raw] : node.bytes) {
      auto key = raw;
      std::sort(key.begin(), key.end());
      key.erase(std::unique(key.begin(), key.end()), key.end());
      auto it = memo.find(key);
      U id;
      if (it != memo.end())
        id = it->second;
      else {
        id = p.effects.size();
        auto e = local_effect(p, key);
        p.effects.push_back(std::move(e));
        memo.emplace(std::move(key), id);
      }
      node.effect[b] = id;
    }
  p.cold_ms = ms(t);
}
Blob export_program(const Program& p) {
  Writer w;
  w.magic("NSPROG01");
  put_raw(w, p);
  w.u(p.minimum.size());
  for (auto x : p.minimum) w.q(x);
  w.u(p.effects.size());
  for (auto& row : p.effects) {
    w.u(row.size());
    for (auto& e : row) {
      w.i(e.pc);
      w.i(e.delta);
      w.u(e.push.size());
      for (U x : e.push) w.u(x);
      w.u(e.ops.size());
      for (auto& o : e.ops) put_op(w, o);
    }
  }
  for (auto& n : p.nodes)
    for (auto& [b, row] : n.bytes) {
      (void)row;
      w.u(n.effect[b]);
    }
  w.q(hash_bytes(w.b.data(), w.b.size()));
  return w;
}
std::shared_ptr<const Program> load(const void* data, size_t length, bool raw) {
  Reader r(data, length);
  auto p = std::make_shared<Program>();
  r.magic(raw ? "NSRAW001" : "NSPROG01");
  read_raw(r, *p);
  if (raw) {
    r.end();
    compile(*p);
  } else {
    U n = r.count(100000);
    require(n == p->nodes.size(), "minimum shape");
    for (U j = 0; j < n; ++j) {
      auto x = r.q();
      require(x <= INF, "minimum overflow");
      p->minimum.push_back(x);
    }
    U m = r.count(1000000);
    p->effects.resize(m);
    for (auto& row : p->effects)
      for (U j = r.count(); j; --j) {
        Effect e;
        e.pc = r.i();
        e.delta = r.i();
        require(e.pc >= -1 && e.pc < I(n) && e.delta >= -1 && e.delta <= 1, "bad effect");
        for (U k = r.count(1024); k; --k) {
          U x = r.u();
          require(x < n, "bad effect PUSH");
          e.push.push_back(x);
        }
        for (U k = r.count(4096); k; --k) {
          Op o = get_op(r);
          require(o.kind < 4 && o.spec < p->specs.size(), "bad effect choice");
          if (o.kind == 1 || o.kind == 2)
            require(o.field >= 0 && U(o.field) < p->specs[o.spec].fields, "bad effect field");
          else
            require(o.field == -1, "bad effect sentinel");
          e.ops.push_back(o);
        }
        require(e.pc != -1 || e.push.empty(), "invalid opaque RETURN");
        row.push_back(std::move(e));
      }
    for (auto& a : p->nodes)
      for (auto& [b, row] : a.bytes) {
        (void)row;
        U id = r.u();
        require(id < m, "invalid program ID");
        a.effect[b] = id;
      }
    size_t prefix = r.k;
    auto checksum = r.q();
    require(checksum == hash_bytes(r.p, prefix), "artifact checksum mismatch");
    r.end();
  }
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
struct Env {
  U parent, spec;
  std::vector<uint64_t> mask;
};
#include "compact_environments.hpp"
#include "env_action_cache.hpp"
// One authority for guards/updates, used by both concrete transitions and
// the isolated completion-witness search. Failed guards never commit a mask.
template <class Get, class Make>
U apply_environment_op(const Program& p, U env, const Op& o, Get get, Make make) {
  if (o.kind == 4) return env;
  const auto& spec = p.specs.at(o.spec);
  if (o.kind == 0) return make(env, o.spec, std::vector<uint64_t>(spec.required.size()));
  if (!env || get(env).spec != o.spec) return NONE;
  const auto& frame = get(env);
  bool nonzero = false;
  for (auto word : frame.mask) nonzero |= word != 0;
  if (o.kind == 1 || o.kind == 2) {
    if ((o.kind == 1 && nonzero) || (o.kind == 2 && !nonzero)) return NONE;
    U word = U(o.field) / 64;
    uint64_t bit = uint64_t(1) << (U(o.field) % 64);
    if (frame.mask[word] & bit) return NONE;
    auto mask = frame.mask;
    mask[word] |= bit;
    return make(frame.parent, o.spec, std::move(mask));
  }
  for (size_t i = 0; i < frame.mask.size(); ++i)
    if ((frame.mask[i] & spec.required[i]) != spec.required[i]) return NONE;
  return frame.parent;
}
struct TrieBuildNode {
  std::map<uint8_t, U> children;
  std::vector<U> tokens;
};
struct TrieNode {
  U edge_begin = 0, edge_end = 0;
  std::vector<U> tokens;
};
std::atomic<uint64_t> next_vocab{1};
using TokenSet = std::shared_ptr<const std::vector<U>>;
struct LexicalProjection;
struct Vocabulary {
  mutable std::mutex lexical_mutex;
  mutable std::vector<std::shared_ptr<const LexicalProjection>> lexical_rows;
  uint64_t id = next_vocab.fetch_add(1), fingerprint = 0;
  U count = 0;
  std::vector<TrieNode> trie;
  std::vector<std::pair<uint8_t, U>> edges;
  std::vector<U> pads;
  std::array<bool, 256> atomic_bytes{};
  std::array<std::array<bool, 256>, 2> atomic_pairs{};
  bool pair_aligned = true;
  explicit Vocabulary(Reader& r) {
    fingerprint = hash_bytes(r.p, r.n);
    if (r.n >= 8 && std::memcmp(r.p, "NSVPR001", 8) == 0) {
      ReadPrefixVocabulary(r);
      return;
    }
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

  // The XGrammar tokenizer already ordered these records and determined their
  // common prefixes. Extend the previous path by its new suffix only, then
  // transpose the insertion-order edges to the CSR consumed by token programs.
  void ReadPrefixVocabulary(Reader& r) {
    r.magic("NSVPR001");
    count = r.count();
    require(size_t(count) * 4 <= r.n - r.k, "truncated prefix token IDs");
    r.k += size_t(count) * 4;  // Python retains the packed local-to-model IDs.
    trie.emplace_back();
    std::vector<std::pair<U, uint8_t>> incoming;
    std::vector<U> path{0};
    std::vector<bool> seen(count, false);
    std::array<uint8_t, 2> first{};
    for (U i = 0; i < count; ++i) {
      U token = r.u(), keep = r.u(), added = r.u();
      require(token < count && !seen[token], "invalid prefix token ID");
      seen[token] = true;
      require(
          keep < path.size() && added <= r.n - r.k && uint64_t(keep) + added <= 1048576,
          "invalid token prefix length"
      );
      require(incoming.size() + added < 4000000, "vocabulary trie cap");
      path.resize(keep + 1);
      for (U pos = keep; pos < keep + added; ++pos) {
        uint8_t byte = r.p[r.k++];
        if (pos < 2) first[pos] = byte;
        if (!(pos % 2) && byte > 1) pair_aligned = false;
        U parent = path.back();
        incoming.emplace_back(parent, byte);
        ++trie[parent].edge_end;
        path.push_back(trie.size());
        trie.emplace_back();
      }
      U length = keep + added;
      if (length % 2) pair_aligned = false;
      if (length == 1) atomic_bytes[first[0]] = true;
      if (length == 2 && first[0] < 2) atomic_pairs[first[0]][first[1]] = true;
      trie[path.back()].tokens.push_back(token);
    }
    r.end();
    U offset = 0;
    for (auto& node : trie) {
      U degree = node.edge_end;
      node.edge_begin = node.edge_end = offset;
      offset += degree;
      std::sort(node.tokens.begin(), node.tokens.end());
    }
    edges.resize(incoming.size());
    for (U i = 0; i < incoming.size(); ++i) {
      auto [parent, byte] = incoming[i];
      auto& node = trie[parent];
      require(
          node.edge_begin == node.edge_end || edges[node.edge_end - 1].first < byte,
          "token prefixes are out of order"
      );
      edges[node.edge_end++] = {byte, i + 1};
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
  Profile profile;
  std::shared_ptr<const Program> p;
  U cap, start;
  std::vector<Return> stacks{{0, 0, true}};
  std::unordered_map<uint64_t, U> stack_ids;
  std::vector<Env> envs{{0, 0, {}}};
  std::unordered_map<std::vector<uint64_t>, U, VecHash<uint64_t>> env_ids;
  std::unordered_map<SmallEnvKey, U, SmallEnvHash> small_env_ids;
  ObservationCount env_apply_calls = 0, env_small_lookups = 0, env_small_hits = 0,
                   env_small_creations = 0;
  EnvActionCache env_actions;
  ObservationCount env_select_hits = 0, env_select_misses = 0;
  std::vector<Threads> states{{}};
  StateIndex state_ids;
  InstancePages single_states;
  std::unordered_map<Threads, U, ThreadsHash> closures;
  std::unordered_map<uint64_t, U> byte_cache;
  using Row = std::vector<std::pair<U, U>>;
  std::unordered_map<uint64_t, std::unordered_map<U, Row>> rows;
  // Exact disjoint token partitions: shared token IDs, not one edge per spelling.
  std::shared_ptr<const TokenProgram> token_program;
  // Enabled only by the explicit lazy-window path. The immutable cold object
  // owns per-PC summaries; only actual request stacks are composed here.
  bool lazy_productivity = false;
  std::vector<ReturnSummary> stack_summaries;
  std::vector<int8_t> productive_cache;
  std::unordered_map<std::vector<U>, std::shared_ptr<const PartitionRecipe>, VecHash<U>> recipes;
  uint64_t recipe_bytes = 0;
  ObservationCount recipe_hits = 0, recipe_builds = 0, recipe_unretained = 0;
  ObservationCount bound_parts = 0, union_parts = 0, target_items_bound = 0;
  static constexpr uint64_t recipe_budget = 8ull << 20;
  RowScratch contribution_scratch;
  RowJobSet row_seen;
  std::vector<RowJob> row_work;
  std::vector<U> row_groups, row_destinations;
  std::vector<const Threads*> row_targets;
  Threads row_combined;
  ObservationCount token_program_applications = 0, residual_dispatches = 0, partition_splits = 0;
  ObservationCount byte_miss = 0, byte_hit = 0, closure_work = 0, effect_work = 0, returns = 0,
                   row_miss = 0, row_hit = 0;
  // clang-format off
#include "template_binding.hpp"
#include "head_overlay.hpp"
#include "env_completion_certificate.hpp"
#include "completion_memo.hpp"
#include "env_productivity.hpp"
  // clang-format on
  explicit Session(std::shared_ptr<const Program> g, U limit) : p(std::move(g)), cap(limit) {
    require(cap >= 2 && cap <= 8000000, "session cap range");
    state_ids.insert(StateIndex::hash({}), 0);
    start = closure({Thread{I(p->root), 0, 0, 0}});
  }
  void bind_tokens(std::shared_ptr<const TokenProgram> t) {
    require(!token_program && rows.empty(), "token program already bound");
    require(
        p.get() == t->program.get() || program_identity(*p) == program_identity(*t->program),
        "token program grammar identity mismatch"
    );
    token_program = std::move(t);
  }
  const std::vector<U>& tokens(U group) const { return *token_program->groups.values.at(group); }
  U intern(Threads v) {
    canonicalize(v);
    return intern_canonical(v);
  }
  U intern_canonical(const Threads& v) {
    NS_PROF(1);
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
    NS_PROF(2);
    uint64_t k = (uint64_t(parent) << 32) | ret;
    if (shared_head && parent < head_stacks) {
      auto found = shared_head->stack_ids.find(k);
      if (found != shared_head->stack_ids.end()) {
        ++shared_stack_hits;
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
    NS_PROF(3);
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
  U environment(U parent, U spec, std::vector<uint64_t> mask) {
    if (mask.size() <= 1 && mask.size() == p->specs.at(spec).required.size())
      return small_environment(parent, spec, mask.empty() ? 0 : mask[0]);
    std::vector<uint64_t> key{parent, spec};
    key.insert(key.end(), mask.begin(), mask.end());
    if (shared_head && parent < head_envs) {
      auto found = shared_head->env_ids.find(key);
      if (found != shared_head->env_ids.end()) {
        ++shared_env_hits;
        return found->second;
      }
    }
    auto it = env_ids.find(key);
    if (it != env_ids.end()) return it->second;
    require(env_count() < cap, "native environment cap");
    U id = env_count();
    envs.push_back({parent, spec, std::move(mask)});
    env_ids.emplace(std::move(key), id);
    return id;
  }
  U small_environment(U parent, U spec, uint64_t mask) {
    ++env_small_lookups;
    SmallEnvKey key{parent, spec, mask};
    if (shared_head && parent < head_envs) {
      auto found = shared_head->small_env_ids.find(key);
      if (found != shared_head->small_env_ids.end()) {
        ++shared_env_hits;
        ++env_small_hits;
        return found->second;
      }
    }
    auto found = small_env_ids.find(key);
    if (found != small_env_ids.end()) {
      ++env_small_hits;
      return found->second;
    }
    require(env_count() < cap, "native environment cap");
    U id = env_count();
    std::vector<uint64_t> words(p->specs.at(spec).required.size());
    if (!words.empty()) words[0] = mask;
    envs.push_back({parent, spec, std::move(words)});
    small_env_ids.emplace(key, id);
    ++env_small_creations;
    return id;
  }
  U apply(U env, const Op& o) {
    NS_PROF(4);
    ++env_apply_calls;
    if (o.kind == 4) return env;
    const auto& spec = p->specs.at(o.spec);
    if (spec.required.size() <= 1) {
      if (o.kind == 0) return small_environment(env, o.spec, 0);
      if (!env || env_at(env).spec != o.spec) return NONE;
      const auto& frame = env_at(env);
      uint64_t mask = frame.mask.empty() ? 0 : frame.mask[0];
      if (o.kind == 1 || o.kind == 2) {
        if ((o.kind == 1 && mask) || (o.kind == 2 && !mask)) return NONE;
        uint64_t bit = uint64_t(1) << U(o.field);
        if (mask & bit) return NONE;
        U known = NONE;
        if (shared_head && env < head_envs) known = shared_head->env_actions.find(env, U(o.field));
        if (known == NONE) known = env_actions.find(env, U(o.field));
        if (known != NONE) {
          ++env_select_hits;
          return known;
        }
        ++env_select_misses;
        U target = small_environment(frame.parent, o.spec, mask | bit);
        env_actions.put(env, U(o.field), spec.fields, target);
        return target;
      }
      uint64_t required = spec.required.empty() ? 0 : spec.required[0];
      return (mask & required) == required ? frame.parent : NONE;
    }
    return apply_environment_op(
        *p,
        env,
        o,
        [&](U id) -> const Env& { return env_at(id); },
        [&](U parent, U spec, std::vector<uint64_t> mask) {
          return environment(parent, spec, std::move(mask));
        }
    );
  }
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
      ++closure_work;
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
  U byte(U state, uint8_t b) {
    require(state < state_count(), "unknown session state");
    if (!state) return 0;
    uint64_t key = (uint64_t(state) << 8) | b;
    auto known = byte_cache.find(key);
    if (known != byte_cache.end()) {
      ++byte_hit;
      return known->second;
    }
    ++byte_miss;
    require(byte_cache.size() < uint64_t(cap) * 8, "native byte cache cap");
    Threads ready, residuals;
    auto input = state_at(state);
    for (auto t : input) {
      if (t[0] == -1) continue;
      U id = p->nodes[t[0]].effect[b];
      if (id == NONE) continue;
      ++effect_work;
      for (auto& e : p->effects[id]) {
        I depth = t[2] + e.delta;
        if (depth < 0) continue;
        U env = t[3];
        for (auto& o : e.ops) {
          env = apply(env, o);
          if (env == NONE) break;
        }
        if (env == NONE) continue;
        U stack = t[1];
        for (U ret : e.push) stack = push(stack, ret);
        if (e.pc >= 0) {
          Thread v{e.pc, I(stack), depth, I(env)};
          if (live(v)) ready.push_back(v);
        } else {
          ++returns;
          if (stack) {
            auto ret = stack_at(stack);
            residuals.push_back({I(ret.pc), I(ret.parent), depth, I(env)});
          } else if (depth == 0 && env == 0)
            ready.push_back({-1, 0, 0, 0});
        }
      }
    }
    U r = closure(std::move(residuals));
    ready.insert(ready.end(), state_at(r).begin(), state_at(r).end());
    U out = intern(std::move(ready));
    byte_cache.emplace(key, out);
    return out;
  }
  U advance(U state, const uint8_t* b, size_t n) {
    require(state < state_count(), "unknown session state");
    for (size_t j = 0; j < n && state; ++j) state = byte(state, b[j]);
    return state;
  }
  std::shared_ptr<const PartitionRecipe> recipe(const std::vector<U>& groups) {
    if (shared_head) {
      auto found = shared_head->recipes.find(groups);
      if (found != shared_head->recipes.end()) {
        ++recipe_hits;
        return found->second;
      }
    }
    auto found = recipes.find(groups);
    if (found != recipes.end()) {
      ++recipe_hits;
      return found->second;
    }
    ++recipe_builds;
    auto result = make_partition_recipe(*token_program, groups);
    uint64_t bytes = result->storage_bytes() + groups.capacity() * sizeof(U) + 96;
    if (bytes <= recipe_budget - recipe_bytes) {
      recipes.emplace(groups, result);
      recipe_bytes += bytes;
    } else
      ++recipe_unretained;  // Exact cheap recipe construction, not a cold-compiler/solver fallback.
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
  const Row& row(U state, const Vocabulary& v) {
    NS_PROF(0);
    require(
        token_program && token_program->vocab->fingerprint == v.fingerprint,
        "required cold token program missing or tokenizer mismatch; no warm compilation"
    );
    if (shared_head && state < head_states) {
      const auto& base = shared_head->rows.begin()->second;
      auto found = base.find(state);
      if (found != base.end()) {
        ++row_hit;
        ++shared_row_hits;
        return found->second;
      }
    }
    auto& cache = rows[v.id];
    auto known = cache.find(state);
    if (known != cache.end()) {
      ++row_hit;
      return known->second;
    }
    ++row_miss;
    require(cache.size() < cap, "native token row cap");
    TemplateBinding binding;
    const TemplateNode* pattern = nullptr;
    if (templates) {
      binding = template_binding(state);
      if (binding.node != NONE) {
        pattern = return_variant(binding.node, binding.stack);
        if (pattern->uniform_environment && pattern->holes.empty() &&
            binding.depth >= pattern->need &&
            int64_t(binding.depth) + pattern->max_delta <= INT32_MAX) {
          ++template_fast_rows;
          auto packed = instantiate_template_row(*pattern, binding);
          return cache.emplace(state, std::move(packed)).first->second;
        }
        ++template_partial_rows;
        if (binding.depth < pattern->need) ++template_guard_rows;
      } else
        ++template_miss_rows;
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
      ++token_program_applications;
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
        ++residual_dispatches;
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
        target_items_bound += target.size();
        dst = intern_canonical(target);
      } else {
        ++union_parts;
        auto& combined = row_combined;
        combined.clear();
        size_t n = 0;
        for (U i : owners) n += targets[i]->size();
        combined.reserve(n);
        for (U i : owners) combined.insert(combined.end(), targets[i]->begin(), targets[i]->end());
        target_items_bound += n;
        canonicalize(combined);
        dst = intern_canonical(combined);
      }
      destinations.push_back(dst);
    }
    for (const auto& part : plan->parts) {
      ++bound_parts;
      U dst = destinations[part.owner];
      if (dst) packed.emplace_back(part.group, dst);
    }
    contribution_scratch.finish();
    finish_row_vector(work, 1024);
    finish_row_vector(groups, 4096);
    finish_row_vector(targets, 4096);
    finish_row_vector(destinations, 4096);
    finish_row_vector(row_combined, 256);
    return cache.emplace(state, std::move(packed)).first->second;
  }
};
// clang-format off
#include "compact_window.hpp"
#include "proposal_window.hpp"
#include "cached_head.hpp"
#include "deferred_env_window.hpp"
// clang-format on
}  // namespace ns

namespace {
thread_local std::string error;
using PH = std::shared_ptr<const ns::Program>;
using SH = std::shared_ptr<ns::Session>;
using VH = std::shared_ptr<ns::Vocabulary>;
using TH = std::shared_ptr<const ns::TokenProgram>;
using GH = std::shared_ptr<const ns::TemplateGraph>;
using HH = std::shared_ptr<const ns::CachedHead>;
using WH = std::shared_ptr<const ns::Window>;
const ns::Window& window(void* handle) { return **static_cast<WH*>(handle); }
}  // namespace
#define NS_TRY   \
  error.clear(); \
  try
#define NS_CATCH_NULL                   \
  catch (const std::exception& e) {     \
    error = e.what();                   \
    return nullptr;                     \
  }                                     \
  catch (...) {                         \
    error = "unknown native exception"; \
    return nullptr;                     \
  }
extern "C" {
const char* ns_error() { return error.c_str(); }
void* ns_program(const void* b, size_t n, int raw) {
  NS_TRY { return new PH(ns::load(b, n, raw != 0)); }
  NS_CATCH_NULL
}
void ns_program_delete(void* p) { delete static_cast<PH*>(p); }
void* ns_program_dump(void* p) {
  NS_TRY { return new ns::Blob(ns::export_program(**static_cast<PH*>(p))); }
  NS_CATCH_NULL
}
void* ns_vocab(const void* b, size_t n) {
  NS_TRY {
    ns::Reader r(b, n);
    return new VH(std::make_shared<ns::Vocabulary>(r));
  }
  NS_CATCH_NULL
}
void ns_vocab_delete(void* p) { delete static_cast<VH*>(p); }
void* ns_token_program(void* p, void* v) {
  NS_TRY { return new TH(ns::compile_tokens(*static_cast<PH*>(p), *static_cast<VH*>(v))); }
  NS_CATCH_NULL
}
void* ns_token_load(void* p, void* v, const void* b, size_t n) {
  NS_TRY { return new TH(ns::load_tokens(*static_cast<PH*>(p), *static_cast<VH*>(v), b, n)); }
  NS_CATCH_NULL
}
void* ns_token_dump(void* p) {
  NS_TRY { return new ns::Blob(ns::dump_token_program(**static_cast<TH*>(p))); }
  NS_CATCH_NULL
}
const char* ns_productivity_error(void* p) {
  const auto& certificate = (*static_cast<TH*>(p))->productivity;
  return certificate.valid ? nullptr : certificate.reason.c_str();
}
void ns_token_delete(void* p) { delete static_cast<TH*>(p); }
void* ns_template_graph(void* t, uint32_t cap) {
  NS_TRY { return new GH(ns::compile_templates(*static_cast<TH*>(t), cap)); }
  NS_CATCH_NULL
}
void ns_template_delete(void* p) { delete static_cast<GH*>(p); }
void* ns_bind_templates(void* s, void* g) {
  NS_TRY {
    (*static_cast<SH*>(s))->bind_templates(*static_cast<GH*>(g));
    return s;
  }
  NS_CATCH_NULL
}
void* ns_bind_tokens(void* s, void* t) {
  NS_TRY {
    (*static_cast<SH*>(s))->bind_tokens(*static_cast<TH*>(t));
    return s;
  }
  NS_CATCH_NULL
}
void* ns_prepare_head(
    void* p, void* t, void* v, void* g, uint32_t h, int final, uint32_t cap, uint32_t edges
) {
  NS_TRY {
    return new HH(ns::prepare_head(
        *static_cast<PH*>(p),
        *static_cast<TH*>(t),
        *static_cast<VH*>(v),
        g ? *static_cast<GH*>(g) : GH{},
        h,
        final != 0,
        cap,
        edges
    ));
  }
  NS_CATCH_NULL
}
void ns_head_delete(void* p) { delete static_cast<HH*>(p); }
uint32_t ns_head_start(void* p) { return (*static_cast<HH*>(p))->base->start; }
void* ns_head_request(void* p) {
  NS_TRY { return new SH(std::make_shared<ns::Session>((*static_cast<HH*>(p))->base)); }
  NS_CATCH_NULL
}
void* ns_head_window(void* p) {
  NS_TRY { return new WH((*static_cast<HH*>(p))->first); }
  NS_CATCH_NULL
}
void* ns_session(void* p, uint32_t cap) {
  NS_TRY { return new SH(std::make_shared<ns::Session>(*static_cast<PH*>(p), cap)); }
  NS_CATCH_NULL
}
void ns_session_delete(void* p) { delete static_cast<SH*>(p); }
int ns_state_productive(void* p, uint32_t state) {
  try {
    auto& session = **static_cast<SH*>(p);
    session.enable_lazy_productivity();
    return session.productive(state);
  } catch (const std::exception& e) {
    error = e.what();
    return -1;
  }
}
uint32_t ns_start(void* p) { return (*static_cast<SH*>(p))->start; }
uint32_t ns_advance(void* p, uint32_t state, const void* b, size_t n) {
  NS_TRY {
    ns::require(b || !n, "null token bytes");
    return (*static_cast<SH*>(p))->advance(state, static_cast<const uint8_t*>(b), n);
  }
  catch (const std::exception& e) {
    error = e.what();
    return ns::NONE;
  }
}
uint32_t ns_token_target(void* p, void* v, uint32_t state, uint32_t token) {
  NS_TRY {
    auto& s = **static_cast<SH*>(p);
    auto& vocab = **static_cast<VH*>(v);
    ns::require(token < vocab.count, "token ID out of range");
    for (auto [group, target] : s.row(state, vocab)) {
      const auto& ids = s.tokens(group);
      if (std::binary_search(ids.begin(), ids.end(), token)) return target;
    }
    return 0;
  }
  catch (const std::exception& e) {
    error = e.what();
    return ns::NONE;
  }
}
void* ns_window(
    void* s, void* v, uint32_t start, uint32_t h, int final, uint32_t cells, uint32_t edges
) {
  NS_TRY {
    return new WH(
        ns::build(*static_cast<SH*>(s), *static_cast<VH*>(v), start, h, final != 0, cells, edges)
    );
  }
  NS_CATCH_NULL
}
void* ns_lazy_window(
    void* s, void* v, uint32_t start, uint32_t h, int final, uint32_t cells, uint32_t edges
) {
  NS_TRY {
    auto session = *static_cast<SH*>(s);
    session->enable_lazy_productivity();
    return new WH(
        ns::build(session, *static_cast<VH*>(v), start, h, final != 0, cells, edges, false, true)
    );
  }
  NS_CATCH_NULL
}
void* ns_adaptive_window(
    void* s, void* v, uint32_t start, uint32_t h, int final, uint32_t cells, uint32_t edges
) {
  NS_TRY {
    auto session = *static_cast<SH*>(s);
    session->enable_lazy_productivity();
    return new WH(
        ns::build_factored(session, *static_cast<VH*>(v), start, h, final != 0, cells, edges, true)
    );
  }
  NS_CATCH_NULL
}
int ns_window_admits_proposal(
    void* p, const uint32_t* tape, size_t len, const uint32_t* reserved, size_t nr
) {
  NS_TRY {
    const auto& w = window(p);
    ns::require(tape && len == w.horizon && reserved, "proposal shape mismatch");
    return ns::admits_proposal(w, tape, reserved, nr) ? 1 : 0;
  }
  catch (const std::exception& e) {
    error = e.what();
    return -1;
  }
}
void ns_window_delete(void* p) { delete static_cast<WH*>(p); }
void* ns_packed_graph_compact(void* p, void* tokens, const uint32_t* groups, size_t count) {
  NS_TRY {
    const auto& w = window(p);
    ns::require(
        w.token_program.get() == static_cast<TH*>(tokens)->get(),
        "packed graph token owner mismatch"
    );
    return new ns::Blob(ns::dump_packed_graph(w, groups, count));
  }
  NS_CATCH_NULL
}
void* ns_packed_members(void* p, void* tokens, const int64_t* ids, size_t n) {
  NS_TRY {
    auto& w = window(p);
    ns::require(
        w.token_program.get() == static_cast<TH*>(tokens)->get(),
        "window token program owner mismatch"
    );
    return new ns::Blob(ns::dump_packed_members(w, ids, n));
  }
  NS_CATCH_NULL
}
void* ns_budget_window(
    void* session,
    void* vocab,
    uint32_t start,
    uint32_t horizon,
    uint32_t future,
    uint32_t cells,
    uint32_t edges
) {
  NS_TRY {
    return new WH(ns::budget_window(
        *static_cast<SH*>(session), *static_cast<VH*>(vocab), start, horizon, future, cells, edges
    ));
  }
  NS_CATCH_NULL
}
void* ns_exact_partial_window(
    void* s, void* v, uint32_t start, uint32_t h, uint32_t cells, uint32_t edges
) {
  NS_TRY {
    return new WH(
        ns::build(*static_cast<SH*>(s), *static_cast<VH*>(v), start, h, false, cells, edges, true)
    );
  }
  NS_CATCH_NULL
}
const void* ns_blob_data(void* p) { return static_cast<ns::Blob*>(p)->b.data(); }
size_t ns_blob_size(void* p) { return static_cast<ns::Blob*>(p)->b.size(); }
void ns_blob_delete(void* p) { delete static_cast<ns::Blob*>(p); }
}
