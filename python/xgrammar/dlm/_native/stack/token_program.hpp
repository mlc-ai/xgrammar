// Included inside namespace ns, after the shared RTN and Vocabulary definitions.
// No Session, concrete incoming stack, environment registry, or H graph here.
struct Symbol {
  I pc = 0, delta = 0, minimum = 0;
  std::vector<U> push;
  std::vector<Op> ops;
  bool operator<(const Symbol& b) const {
    return std::tie(pc, delta, minimum, push, ops) <
           std::tie(b.pc, b.delta, b.minimum, b.push, b.ops);
  }
  bool operator==(const Symbol& b) const { return !(*this < b) && !(b < *this); }
};
using Symbols = std::vector<Symbol>;
struct TokenGroups {
  std::vector<TokenSet> values;
  std::unordered_multimap<uint64_t, U> hashes;
  U intern(std::vector<U> tokens) {
    // Token IDs have a bounded integer domain. Large selectors do not need
    // comparison sorting (often repeated for the same string membership).
    // Keep the generic sparse-ID path for small or non-vocabulary inputs.
    U maximum = tokens.size() >= 4096 ? *std::max_element(tokens.begin(), tokens.end()) : NONE;
    if (maximum < 1000000) {
      std::vector<uint64_t> bits(size_t(maximum) / 64 + 1, 0);
      for (U token : tokens) bits[token / 64] |= uint64_t(1) << (token % 64);
      size_t count = 0;
      for (size_t word = 0; word < bits.size(); ++word) {
        auto remaining = bits[word];
        while (remaining) {
          const U bit = fa_decode::choice_frontier::LeastBit(remaining);
          tokens[count++] = U(word * 64) + bit;
          remaining &= remaining - 1;
        }
      }
      tokens.resize(count);
    } else {
      std::sort(tokens.begin(), tokens.end());
      tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    }
    return intern_sorted(std::move(tokens));
  }
  U intern_sorted(std::vector<U> tokens) {
    return intern_shared(std::make_shared<const std::vector<U>>(std::move(tokens)));
  }
  U intern_shared(TokenSet tokens) {
    uint64_t key =
        hash_bytes(reinterpret_cast<const uint8_t*>(tokens->data()), tokens->size() * sizeof(U));
    auto range = hashes.equal_range(key);
    for (auto i = range.first; i != range.second; ++i)
      if (values[i->second] == tokens || *values[i->second] == *tokens) return i->second;
    require(values.size() < 4000000, "token-group cap");
    U id = values.size();
    values.push_back(std::move(tokens));
    hashes.emplace(key, id);
    return id;
  }
};
struct TokenEmission {
  U group;
  Symbols effects;
};
struct TokenResidual {
  U node, terminal_group;
  Symbol effect;
};
struct TokenProgramRow {
  U pc, node;
  std::vector<TokenEmission> emit;
  std::vector<TokenResidual> residual;
};
// Static caller scopes are shared by cold token projection and template construction.
// Byte, epsilon and guard edges stay in one activation. A nested call can only
// resume at its own return address. Cycles are visited once per callee entry.
struct CallerScopes {
  std::vector<std::vector<U>> by_pc;
  uint64_t visits = 0;
  bool complete() const { return !by_pc.empty(); }
};

CallerScopes derive_caller_scopes(const Program& program) {
  CallerScopes scopes;
  scopes.by_pc.resize(program.nodes.size());
  std::map<U, std::set<U>> calls;
  for (const auto& node : program.nodes)
    for (auto [child, ret] : node.calls) calls[child].insert(ret);
  std::vector<U> visited(program.nodes.size(), NONE), pending;
  for (const auto& [entry, returns] : calls) {
    pending.push_back(entry);
    while (!pending.empty()) {
      U pc = pending.back();
      pending.pop_back();
      if (visited[pc] == entry) continue;
      visited[pc] = entry;
      scopes.visits += returns.size();
      if (scopes.visits > 8000000) {
        scopes.by_pc.clear();
        return scopes;
      }
      auto& targets = scopes.by_pc[pc];
      targets.insert(targets.end(), returns.begin(), returns.end());
      const auto& node = program.nodes[pc];
      pending.insert(pending.end(), node.eps.begin(), node.eps.end());
      for (const auto& edge : node.choices) pending.push_back(edge.first);
      for (const auto& edge : node.bytes)
        for (auto target : edge.second) pending.push_back(target.first);
      for (auto [child, ret] : node.calls)
        if (program.minimum[child] != INF) pending.push_back(ret);
    }
  }
  for (auto& targets : scopes.by_pc) {
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
  }
  return scopes;
}

struct TokenProgram {
  std::shared_ptr<const Program> program;
  std::shared_ptr<const Vocabulary> vocab;
  Productivity productivity;
  TokenGroups groups;
  std::vector<TokenProgramRow> rows;
  std::unordered_map<uint64_t, U> lookup;
  std::vector<U> returns;
  CallerScopes caller_scopes;
  bool scoped_returns = false;
  const std::vector<U>& returns_for(U pc) const {
    return scoped_returns ? caller_scopes.by_pc[pc] : returns;
  }
  U source_group_count = 0, pad_group = 0, empty_piece_group = 0;
  std::vector<U> atom_groups;
  std::vector<std::vector<U>> selector_atoms;
  double partition_cold_ms = 0;
  double cold_ms = 0;
  uint64_t trie_visits = 0, symbol_work = 0;
  static uint64_t key(U pc, U node) { return (uint64_t(pc) << 32) | node; }
  U find(U pc, U node) const {
    auto it = lookup.find(key(pc, node));
    require(it != lookup.end(), "required cold token program missing; no warm compilation");
    return it->second;
  }
};
#include "selector_partition.hpp"
Symbols symbol_close(const Program& p, Symbols seeds, uint64_t& work) {
  if (seeds.empty()) return {};  // Avoid allocating a deque for an empty closure.
  std::deque<Symbol> q(seeds.begin(), seeds.end());
  std::set<Symbol> seen, out;
  while (!q.empty()) {
    Symbol t = std::move(q.front());
    q.pop_front();
    if (!seen.insert(t).second) continue;
    require(seen.size() < 100000, "symbolic epsilon-closure cap");
    ++work;
    require(t.push.size() <= 1024 && t.ops.size() <= 4096, "symbolic instruction cap");
    if (t.pc == -1) {
      if (t.push.empty()) {
        out.insert(std::move(t));
        continue;
      }
      t.pc = t.push.back();
      t.push.pop_back();
      q.push_back(std::move(t));
      continue;
    }
    if (p.minimum[t.pc] == INF) continue;
    const auto& n = p.nodes[t.pc];
    for (U x : n.eps) {
      auto a = t;
      a.pc = x;
      q.push_back(std::move(a));
    }
    for (auto [x, ret] : n.calls) {
      auto a = t;
      a.pc = x;
      a.push.push_back(ret);
      q.push_back(std::move(a));
    }
    for (const auto& [x, op] : n.choices) {
      auto a = t;
      a.pc = x;
      if (op.kind != 4) a.ops.push_back(op);
      q.push_back(std::move(a));
    }
    if (n.accept) {
      auto a = t;
      a.pc = -1;
      q.push_back(std::move(a));
    }
    if (!n.bytes.empty()) out.insert(std::move(t));
  }
  return {out.begin(), out.end()};
}
Symbols symbol_byte(const Program& p, const Symbols& input, uint8_t byte, uint64_t& work) {
  Symbols ready, needs_close;
  for (const auto& t : input) {
    if (t.pc < 0) continue;
    U id = p.nodes[t.pc].effect[byte];
    if (id == NONE) continue;
    for (const auto& e : p.effects[id]) {
      Symbol a = t;
      a.pc = e.pc;
      a.delta += e.delta;
      a.minimum = std::min(a.minimum, a.delta);
      a.push.insert(a.push.end(), e.push.begin(), e.push.end());
      a.ops.insert(a.ops.end(), e.ops.begin(), e.ops.end());
      require(a.push.size() <= 1024 && a.ops.size() <= 4096, "symbolic instruction cap");
      if (a.pc == -1 && !a.push.empty())
        needs_close.push_back(std::move(a));
      else
        ready.push_back(std::move(a));
    }
  }
  auto closed = symbol_close(p, std::move(needs_close), work);
  ready.insert(ready.end(), closed.begin(), closed.end());
  std::sort(ready.begin(), ready.end());
  ready.erase(std::unique(ready.begin(), ready.end()), ready.end());
  return ready;
}
// Compilation-only memo table. Most lookups hit one of a few hot symbolic
// states; direct byte indexing avoids hashing all token-trie edges. Pages are
// allocated only for queried states, at most 32 MiB, with the original sparse
// representation for larger IDs. The existing 8M entry cap still applies.
struct SymbolByteMemo {
  static constexpr U dense_states = 32768;
  using Page = std::array<U, 256>;
  std::vector<std::unique_ptr<Page>> pages;
  std::unordered_map<uint64_t, U> sparse;
  uint64_t entries = 0;
  U get(U state, uint8_t byte) const {
    if (state < dense_states)
      return state < pages.size() && pages[state] ? (*pages[state])[byte] : NONE;
    auto found = sparse.find((uint64_t(state) << 8) | byte);
    return found == sparse.end() ? NONE : found->second;
  }
  void put(U state, uint8_t byte, U value) {
    if (state < dense_states) {
      if (pages.size() <= state) pages.resize(state + 1);
      if (!pages[state]) {
        pages[state] = std::make_unique<Page>();
        pages[state]->fill(NONE);
      }
      (*pages[state])[byte] = value;
    } else
      sparse.emplace((uint64_t(state) << 8) | byte, value);
    ++entries;
  }
};
std::shared_ptr<const TokenProgram> compile_tokens(
    std::shared_ptr<const Program> p, std::shared_ptr<const Vocabulary> v
) {
  auto begin = xgrammar::dlm::ObservationTime();
  auto out = std::make_shared<TokenProgram>();
  out->program = p;
  out->vocab = v;
  out->groups.intern({});
  out->productivity = derive_productivity(*p, *v);
  std::set<U> returns;
  for (const auto& n : p->nodes)
    for (auto [child, ret] : n.calls) {
      (void)child;
      returns.insert(ret);
    }
  out->returns.assign(returns.begin(), returns.end());
  out->caller_scopes = derive_caller_scopes(*p);
  out->scoped_returns = out->caller_scopes.complete();
  std::unordered_set<uint64_t> seeded_returns;
  // Factor the token-trie product by symbolic state. Long string vocabulary
  // branches repeatedly visit the same local effect; interpret each (effect,
  // byte) once in cold, not once per spelling/trie node.
  struct SymbolState {
    Symbols ready, external;
    U ready_id;
  };
  std::map<Symbols, U> state_ids, ready_ids;
  std::deque<SymbolState> symbolic_states;
  std::deque<Symbols> ready_sets;
  SymbolByteMemo symbolic_bytes;
  auto intern_symbols = [&](Symbols all) -> U {
    auto known = state_ids.find(all);
    if (known != state_ids.end()) return known->second;
    require(symbolic_states.size() < 1000000, "cold symbolic-state cap");
    SymbolState state;
    for (const auto& e : all) {
      if (e.pc == -1)
        state.external.push_back(e);
      else
        state.ready.push_back(e);
    }
    auto found = ready_ids.find(state.ready);
    if (found == ready_ids.end()) {
      state.ready_id = ready_sets.size();
      ready_ids.emplace(state.ready, state.ready_id);
      ready_sets.push_back(state.ready);
    } else
      state.ready_id = found->second;
    U id = symbolic_states.size();
    state_ids.emplace(std::move(all), id);
    symbolic_states.push_back(std::move(state));
    return id;
  };
  U empty_symbol = intern_symbols({});
  auto advance_symbols = [&](U state, uint8_t byte) -> U {
    U found = symbolic_bytes.get(state, byte);
    if (found != NONE) return found;
    require(symbolic_bytes.entries < 8000000, "cold symbolic-byte cache cap");
    U result =
        intern_symbols(symbol_byte(*p, symbolic_states[state].ready, byte, out->symbol_work));
    symbolic_bytes.put(state, byte, result);
    return result;
  };
  auto request = [&](U pc, U node) {
    auto key = TokenProgram::key(pc, node);
    if (out->lookup.count(key)) return;
    require(out->rows.size() < 100000, "cold token-program row cap");
    U id = out->rows.size();
    out->lookup.emplace(key, id);
    out->rows.push_back({pc, node, {}, {}});
  };
  // Initial closure depends on PC, not the residual trie root. Cache its
  // interned symbolic state once for this cold compilation.
  std::vector<U> initial_states(p->nodes.size(), NONE);
  // At most 4 bytes per trie node (the vocabulary caps nodes at 4M).
  // This cold-only table also records which RETURN cross-product was seeded.
  std::vector<U> residual_groups(v->trie.size(), NONE);
  // Local PCs only. No (PC, concrete continuation) products are enumerated.
  for (U pc = 0; pc < p->nodes.size(); ++pc)
    if (!p->nodes[pc].bytes.empty()) request(pc, 0);
  for (U r : out->returns) request(r, 0);
  request(p->root, 0);
  for (U row_id = 0; row_id < out->rows.size(); ++row_id) {
    U pc = out->rows[row_id].pc, root = out->rows[row_id].node;
    struct Job {
      U node, state;
    };
    std::vector<Job> todo;
    if (initial_states[pc] == NONE)
      initial_states[pc] =
          intern_symbols(symbol_close(*p, {Symbol{I(pc), 0, 0, {}, {}}}, out->symbol_work));
    todo.push_back({root, initial_states[pc]});
    auto bind_return = [&](U node) {
      U& group = residual_groups[node];
      const bool first_node = group == NONE;
      if (first_node) group = out->groups.intern(v->trie[node].tokens);
      // The external RETURN restores the frame that owned this row's entry PC.
      // Only its actual caller continuations can consume the remaining bytes.
      const bool first_scope = out->scoped_returns
                                   ? !out->returns_for(pc).empty() &&
                                         seeded_returns.insert(TokenProgram::key(pc, node)).second
                                   : first_node;
      if (first_scope)
        for (U ret : out->returns_for(pc)) request(ret, node);
      return group;
    };
    if (root == 0 && v->trie.size() >= 8192) {
      std::vector<U> real;
      if (auto projection = project_lexical_row(*p, pc, *v, real)) {
        out->trie_visits += projection->visits;
        require(out->trie_visits < 100000000, "cold token-trie work cap");
        std::map<U, TokenSet> groups;
        for (U state : projection->encounter) {
          I bound = projection->table[state][256] ? -1 : I(real[state]);
          U symbolic = intern_symbols({Symbol{bound, 0, 0, {}, {}}});
          if (!projection->members[state]->empty())
            groups.emplace(symbolic_states[symbolic].ready_id, projection->members[state]);
        }
        std::vector<TokenResidual> residuals;
        for (U node : projection->returns)
          residuals.push_back({node, bind_return(node), Symbol{-1, 0, 0, {}, {}}});
        auto& row = out->rows[row_id];
        row.residual = std::move(residuals);
        for (const auto& [ready, members] : groups)
          row.emit.push_back({out->groups.intern_shared(members), ready_sets[ready]});
        continue;
      }
    }
    std::map<U, std::vector<U>> grouped;
    std::vector<TokenResidual> residuals;
    while (!todo.empty()) {
      auto job = std::move(todo.back());
      todo.pop_back();
      require(++out->trie_visits < 100000000, "cold token-trie work cap");
      const auto& state = symbolic_states[job.state];
      if (!state.external.empty()) {
        U group = bind_return(job.node);
        for (const auto& e : state.external) residuals.push_back({job.node, group, e});
      }
      if (state.ready.empty()) continue;
      if (!v->trie[job.node].tokens.empty()) {
        auto& tokens = grouped[state.ready_id];
        tokens.insert(
            tokens.end(), v->trie[job.node].tokens.begin(), v->trie[job.node].tokens.end()
        );
      }
      const auto& node = v->trie[job.node];
      for (U edge = node.edge_begin; edge < node.edge_end; ++edge) {
        auto [byte, next] = v->edges[edge];
        U result = advance_symbols(job.state, byte);
        if (result != empty_symbol) todo.push_back({next, result});
      }
    }
    std::vector<TokenEmission> emit;
    for (auto& [ready_id, tokens] : grouped)
      emit.push_back({out->groups.intern(std::move(tokens)), ready_sets[ready_id]});
    out->rows[row_id].emit = std::move(emit);
    out->rows[row_id].residual = std::move(residuals);
  }
  compile_selector_partition(*out);
  out->cold_ms = ms(begin);
  return out;
}
void put_symbol(Writer& w, const Symbol& e) {
  w.i(e.pc);
  w.i(e.delta);
  w.i(e.minimum);
  w.u(e.push.size());
  for (U x : e.push) w.u(x);
  w.u(e.ops.size());
  for (const auto& op : e.ops) put_op(w, op);
}
Symbol read_symbol(Reader& r, const Program& p) {
  Symbol e;
  e.pc = r.i();
  e.delta = r.i();
  e.minimum = r.i();
  require(
      e.pc >= -1 && e.pc < I(p.nodes.size()) && e.minimum <= 0 && e.minimum <= e.delta &&
          e.delta >= -1048576 && e.delta <= 1048576 && e.minimum >= -1048576,
      "invalid token effect"
  );
  for (U k = r.count(1024); k; --k) {
    U pc = r.u();
    require(pc < p.nodes.size(), "invalid token PUSH");
    e.push.push_back(pc);
  }
  for (U k = r.count(4096); k; --k) {
    Op op = get_op(r);
    require(op.kind < 4 && op.spec < p.specs.size(), "invalid token choice");
    if (op.kind == 1 || op.kind == 2)
      require(op.field >= 0 && U(op.field) < p.specs[op.spec].fields, "invalid token field");
    else
      require(op.field == -1, "invalid token sentinel");
    e.ops.push_back(op);
  }
  require(e.pc != -1 || e.push.empty(), "invalid residual PUSH");
  return e;
}
uint64_t program_identity(const Program& p) {
  auto b = export_program(p);
  return hash_bytes(b.b.data(), b.b.size());
}
Blob dump_token_program(const TokenProgram& t) {
  Writer w;
  w.magic(t.scoped_returns ? "NSTOK004" : "NSTOK003");
  w.q(program_identity(*t.program));
  w.q(t.vocab->fingerprint);
  w.u(t.vocab->count);
  w.u(t.groups.values.size());
  for (const auto& g : t.groups.values) {
    w.u(g->size());
    for (U x : *g) w.u(x);
  }
  w.u(t.rows.size());
  for (const auto& row : t.rows) {
    w.u(row.pc);
    w.u(row.node);
    w.u(row.emit.size());
    for (const auto& e : row.emit) {
      w.u(e.group);
      w.u(e.effects.size());
      for (const auto& s : e.effects) put_symbol(w, s);
    }
    w.u(row.residual.size());
    for (const auto& e : row.residual) {
      w.u(e.node);
      w.u(e.terminal_group);
      put_symbol(w, e.effect);
    }
  }
  put_selector_partition(w, t);
  w.q(hash_bytes(w.b.data(), w.b.size()));
  return w;
}
std::shared_ptr<const TokenProgram> load_tokens(
    std::shared_ptr<const Program> p,
    std::shared_ptr<const Vocabulary> v,
    const void* data,
    size_t len
) {
  Reader r(data, len);
  const bool scoped = r.n - r.k >= 8 && std::memcmp(r.p + r.k, "NSTOK004", 8) == 0;
  r.magic(scoped ? "NSTOK004" : "NSTOK003");
  require(
      r.q() == program_identity(*p) && r.q() == v->fingerprint && r.u() == v->count,
      "token artifact program/vocabulary identity mismatch"
  );
  auto out = std::make_shared<TokenProgram>();
  out->program = p;
  out->vocab = v;
  for (U n = r.count(4000000), i = 0; i < n; ++i) {
    std::vector<U> g;
    for (U j = r.count(); j; --j) {
      U token = r.u();
      require(token < v->count, "invalid token group");
      g.push_back(token);
    }
    require(
        std::is_sorted(g.begin(), g.end()) && std::adjacent_find(g.begin(), g.end()) == g.end(),
        "noncanonical token group"
    );
    require(out->groups.intern(std::move(g)) == i, "duplicate token group");
  }
  require(
      !out->groups.values.empty() && out->groups.values[0]->empty(), "missing empty token group"
  );
  for (U n = r.count(100000), i = 0; i < n; ++i) {
    TokenProgramRow row;
    row.pc = r.u();
    row.node = r.u();
    require(row.pc < p->nodes.size() && row.node < v->trie.size(), "invalid token row");
    require(
        out->lookup.emplace(TokenProgram::key(row.pc, row.node), i).second, "duplicate token row"
    );
    for (U j = r.count(); j; --j) {
      TokenEmission e;
      e.group = r.u();
      require(e.group < out->groups.values.size(), "invalid emission group");
      for (U k = r.count(100000); k; --k) {
        auto symbol = read_symbol(r, *p);
        require(symbol.pc >= 0, "unresolved terminal effect");
        e.effects.push_back(std::move(symbol));
      }
      row.emit.push_back(std::move(e));
    }
    for (U j = r.count(); j; --j) {
      TokenResidual e;
      e.node = r.u();
      e.terminal_group = r.u();
      require(
          e.node < v->trie.size() && e.terminal_group < out->groups.values.size(),
          "invalid residual reference"
      );
      e.effect = read_symbol(r, *p);
      require(
          e.effect.pc == -1 && *out->groups.values[e.terminal_group] == v->trie[e.node].tokens,
          "invalid residual effect/group"
      );
      row.residual.push_back(std::move(e));
    }
    out->rows.push_back(std::move(row));
  }
  read_selector_partition(r, *out);
  size_t prefix = r.k;
  require(r.q() == hash_bytes(r.p, prefix), "token artifact checksum mismatch");
  r.end();
  validate_selector_partition(*out);
  for (U pc = 0; pc < p->nodes.size(); ++pc)
    if (!p->nodes[pc].bytes.empty()) out->find(pc, 0);
  std::set<U> returns;
  for (const auto& n : p->nodes)
    for (auto [child, ret] : n.calls) {
      (void)child;
      returns.insert(ret);
    }
  out->returns.assign(returns.begin(), returns.end());
  out->caller_scopes = derive_caller_scopes(*p);
  require(!scoped || out->caller_scopes.complete(), "scoped token artifact exceeds caller budget");
  out->scoped_returns = scoped;
  out->find(p->root, 0);
  for (U ret : returns) out->find(ret, 0);
  for (const auto& row : out->rows)
    for (const auto& e : row.residual)
      for (U ret : out->returns_for(row.pc)) out->find(ret, e.node);
  out->productivity = derive_productivity(*p, *v);
  return out;
}
