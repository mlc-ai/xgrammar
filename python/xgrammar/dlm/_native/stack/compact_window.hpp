// Native unique-state topology. Numerical positions remain separate in solve.
struct Edge {
  U src, token, dst;
};
struct Window {
  Window() = default;
  Window(const Window&) = delete;
  std::shared_ptr<Session> session;
  std::shared_ptr<Vocabulary> vocab;
  std::shared_ptr<const TokenProgram> token_program;
  U horizon = 0;
  bool final = false;
  std::vector<U> states, terminal, distance;
  mutable std::vector<Edge> edges;
  std::vector<FaDecodeApplicationRangeV1> ranges;
  U applications = 0;
  bool ranged = false;
  mutable bool adjacency_ready = true;
  size_t edge_count() const { return ranged ? applications : edges.size(); }
  // Exact diagnostic/CPU solver materialization only. Production transfers
  // affine segments through the default runtime's existing ABI 13 callback.
  void materialize_edges() const {
    if (adjacency_ready) return;
    if (ranged && edges.empty()) {
      edges.reserve(applications);
      for (const auto& r : ranges)
        for (U i = 0; i < r.count; ++i) edges.push_back({r.source + i, r.group, r.target + i});
    }
    std::stable_sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
      return a.src < b.src;
    });
    adjacency_ready = true;
  }
  const std::vector<U>& tokens(U group) const { return *token_program->groups.values.at(group); }
};
// Exact shortest token distance to any accepting state on a closed topology.
std::vector<U> completion_distances(const Window& w) {
  std::vector<std::vector<U>> parents(w.states.size());
  for (const auto& edge : w.edges) parents[edge.dst].push_back(edge.src);
  std::vector<U> distance(w.states.size(), NONE), queue = w.terminal;
  for (U state : queue) distance[state] = 0;
  for (size_t i = 0; i < queue.size(); ++i) {
    U state = queue[i];
    for (U parent : parents[state])
      if (distance[parent] == NONE) {
        distance[parent] = distance[state] + 1;
        queue.push_back(parent);
      }
  }
  return distance;
}
void mark_exact_productive(Window& w) {
  const auto steps = completion_distances(w);
  w.terminal.clear();
  for (U i = 0; i < steps.size(); ++i)
    if (steps[i] != NONE) w.terminal.push_back(i);
}
// For a nonfinal exact request graph, a legal edge to a productive state
// proves its predecessor productive. Work backwards from known witnesses,
// falling back to the ordinary proof for any remaining (including H-boundary)
// state. The compact graph and its original terminal order are unchanged.
void mark_guarded_productive(Window& w, Session& s) {
  constexpr uint64_t workspace_limit = 16u << 20;
  const size_t n = w.states.size();
  const uint64_t bytes = sizeof(U) * (w.edges.size() + 2ull * n + 1) + n;
  if (bytes > workspace_limit) {
    for (U i = 0; i < n; ++i)
      if (s.productive(w.states[i])) w.terminal.push_back(i);
    return;
  }
  std::vector<U> offsets(w.states.size() + 1, 0), parents(w.edges.size()), queue;
  for (const auto& edge : w.edges) ++offsets[edge.dst];
  for (size_t i = 1; i < offsets.size(); ++i) offsets[i] += offsets[i - 1];
  // Inclusive ends become starts as each predecessor is inserted.
  for (const auto& edge : w.edges) parents[--offsets[edge.dst]] = edge.src;
  queue.reserve(w.states.size());
  std::vector<uint8_t> live(w.states.size(), 0);
  auto witness = [&](U local) {
    if (!live[local]) {
      live[local] = 1;
      queue.push_back(local);
    }
  };
  for (U i = 0; i < w.states.size(); ++i) {
    U state = w.states[i];
    if (s.known_productivity(state) == 1 || s.complete(state)) witness(i);
  }
  size_t done = 0;
  auto propagate_back = [&] {
    while (done < queue.size()) {
      U dst = queue[done++];
      for (U j = offsets[dst]; j < offsets[dst + 1]; ++j) witness(parents[j]);
    }
  };
  propagate_back();
  for (size_t i = w.states.size(); i-- > 0;) {
    if (!live[i] && s.productive(w.states[i])) {
      witness(U(i));
      propagate_back();
    }
  }
  for (U i = 0; i < w.states.size(); ++i)
    if (live[i]) {
      if (s.known_productivity(w.states[i]) < 0) s.remember_productivity(w.states[i], true);
      w.terminal.push_back(i);
    }
}
std::unique_ptr<Window> build(
    std::shared_ptr<Session> s,
    std::shared_ptr<Vocabulary> v,
    U start,
    U h,
    bool final,
    U cell_cap,
    U edge_cap,
    bool exact_partial = false,
    bool lazy = false,
    U lookahead = 0
) {
  require(h > 0 && h <= 1024, "horizon cap/range");
  require(start < s->state_count(), "invalid start");
  require(cell_cap > 0 && edge_cap > 0, "invalid graph caps");
  require(
      s->token_program && s->token_program->vocab->fingerprint == v->fingerprint,
      "required cold token program missing or tokenizer mismatch; no warm compilation"
  );
  auto w = std::make_unique<Window>();
  w->session = s;
  w->token_program = s->token_program;
  w->vocab = v;
  w->horizon = h;
  w->final = final;
  w->states.push_back(start);
  w->distance.push_back(0);
  WindowStateIds ids(s->cap);
  auto local_id = [&](U state) -> U& { return ids.at(state); };
  local_id(start) = 0;
  // Every concrete outgoing edge is a legal first token. If its target can
  // finish, its source has a witness too. Compute terminals after discovery
  // on guarded request windows so many predecessors share one suffix proof.
  const bool propagate = lazy && !final && s->shared_head && !s->p->specs.empty();
  // Breadth-first discovery: a state/row is assembled at most once, regardless
  // of how many H positions can reach it. No H copies of edges are allocated.
  for (U src = 0; src < w->states.size(); ++src) {
    if (!propagate && (lazy ? (final ? s->complete(w->states[src]) : s->productive(w->states[src]))
                            : ((!final && !exact_partial) || s->complete(w->states[src]))))
      w->terminal.push_back(src);
    if (!exact_partial && w->distance[src] >= h + lookahead) continue;
    for (auto [group, target] : s->row(w->states[src], *v)) {
      U& known = local_id(target);
      U dst = known;
      if (dst == NONE) {
        require(w->states.size() < cell_cap, "native compact graph cell cap");
        dst = w->states.size();
        known = dst;
        w->states.push_back(target);
        w->distance.push_back(w->distance[src] + 1);
      }
      require(w->edges.size() < edge_cap, "native compact graph edge cap");
      w->edges.push_back({src, group, dst});
    }
  }
  if (propagate) mark_guarded_productive(*w, *s);
  if (exact_partial && !final) mark_exact_productive(*w);
  return w;
}
// A long structured continuation can remain productive while consuming so much
// legal whitespace that its mandatory suffix no longer fits. Reuse exact graph
// construction once per request on small closed topologies. Keep lengths only.
std::unique_ptr<Window> budget_window(
    std::shared_ptr<Session> s,
    std::shared_ptr<Vocabulary> v,
    U start,
    U h,
    U future,
    U cells,
    U edges
) {
  if (future <= h) {
    // Every suffix that can still fit is inside this BFS. Only the current
    // window is sent to the solver, with its terminal rows filtered by suffix cost.
    auto w = build(s, v, start, h, true, cells, edges, false, false, future);
    const auto costs = completion_distances(*w);
    const U kept =
        std::upper_bound(w->distance.begin(), w->distance.end(), h) - w->distance.begin();
    const U expanded =
        std::lower_bound(w->distance.begin(), w->distance.end(), h) - w->distance.begin();
    w->edges.erase(
        std::lower_bound(
            w->edges.begin(),
            w->edges.end(),
            expanded,
            [](const Edge& edge, U index) { return edge.src < index; }
        ),
        w->edges.end()
    );
    w->states.resize(kept);
    w->distance.resize(kept);
    w->terminal.clear();
    for (U i = 0; i < kept; ++i) {
      if (costs[i] <= future) w->terminal.push_back(i);
    }
    w->final = false;
    return w;
  }
  s->enable_lazy_productivity();
  auto w = build(s, v, start, h, false, cells, edges, false, true);
  if (!s->completion_tokens) {
    auto lengths = std::make_unique<std::unordered_map<U, U>>();
    constexpr U max_states = 8192, max_edges = 65536;
    if (w->states.size() <= max_states && w->edges.size() <= max_edges &&
        s->state_count() + max_states < s->cap) {
      try {
        auto full = build(
            s, v, start, 1, true, std::min(cells, max_states), std::min(edges, max_edges), true
        );
        const auto distance = completion_distances(*full);
        lengths->reserve(distance.size());
        for (U i = 0; i < distance.size(); ++i) lengths->emplace(full->states[i], distance[i]);
      } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        if (message != "native compact graph cell cap" &&
            message != "native compact graph edge cap")
          throw;
      }
    }
    s->completion_tokens = std::move(lengths);
  }
  const auto& lengths = *s->completion_tokens;
  if (!lengths.empty()) {
    auto& terminal = w->terminal;
    terminal.erase(
        std::remove_if(
            terminal.begin(),
            terminal.end(),
            [&](U state) { return lengths.at(w->states[state]) > future; }
        ),
        terminal.end()
    );
  }
  return w;
}

// GPU lowering exports unique edges + shared group CSR, never H-expanded
// token edges. This is a BLOCK transfer, not part of the numerical solve.

// Dynamic graph only. Members retain their immutable SCHEMA group identity;
// protocol-guard intersections are explicitly marked request-owned instead.
struct PackedGroups {
  std::vector<U> ids, groups;
  explicit PackedGroups(const Window& w) : ids(w.token_program->groups.values.size(), NONE) {
    auto take = [&](U group) {
      U& id = ids.at(group);
      if (id == NONE) {
        id = groups.size();
        groups.push_back(group);
      }
    };
    if (w.ranged) {
      for (const auto& r : w.ranges) take(r.group);
    } else
      for (auto e : w.edges) take(e.token);
    // Stable SCHEMA group ordering makes equivalent selections share one
    // membership pack even when prefix traversal discovers edges differently.
    std::sort(groups.begin(), groups.end());
    for (U i = 0; i < groups.size(); ++i) ids[groups[i]] = i;
  }
};
Blob dump_packed_graph(const Window& w, const U* preferred, size_t preferred_size) {
  if (!w.ranged) w.materialize_edges();
  PackedGroups selected(w);
  if (preferred_size) {
    require(preferred && preferred_size <= selected.ids.size(), "preferred group shape");
    require(
        std::is_sorted(preferred, preferred + preferred_size) &&
            std::adjacent_find(preferred, preferred + preferred_size) == preferred + preferred_size,
        "preferred group order"
    );
    require(preferred[preferred_size - 1] < selected.ids.size(), "preferred group ID");
    if (std::includes(
            preferred, preferred + preferred_size, selected.groups.begin(), selected.groups.end()
        )) {
      selected.groups.assign(preferred, preferred + preferred_size);
      std::fill(selected.ids.begin(), selected.ids.end(), NONE);
      for (U i = 0; i < selected.groups.size(); ++i) selected.ids[selected.groups[i]] = i;
    }
  }
  const auto& ids = selected.ids;
  const auto& groups = selected.groups;
  if (w.ranged) {
    Writer b;
    size_t bytes = 40 + w.ranges.size() * 20 + (w.terminal.size() + groups.size()) * 4;
    b.b.reserve(bytes);
    b.magic("NSRNG003");
    for (U x :
         {w.horizon,
          U(w.states.size()),
          w.applications,
          U(w.terminal.size()),
          U(groups.size()),
          1u,
          U(w.ranges.size()),
          0u})
      b.u(x);
    b.b.resize(bytes);
    uint8_t* dst = b.b.data() + 40;
    auto put = [&](U value) {
      dst[0] = uint8_t(value);
      dst[1] = uint8_t(value >> 8);
      dst[2] = uint8_t(value >> 16);
      dst[3] = uint8_t(value >> 24);
      dst += 4;
    };
    for (const auto& r : w.ranges) {
      put(r.first);
      put(r.count);
      put(r.source);
      put(r.target);
      put(ids.at(r.group));
    }
    for (U t : w.terminal) put(t);
    for (U g : groups) put(g);
    return b;
  }
  Writer b;
  size_t bytes = 32 + w.edges.size() * 12 + (w.terminal.size() + groups.size()) * 4;
  b.b.reserve(bytes);
  b.magic("NSGRP002");
  b.u(w.horizon);
  b.u(w.states.size());
  b.u(w.edges.size());
  b.u(w.terminal.size());
  b.u(groups.size());
  b.u(1);
  b.b.resize(bytes);
  uint8_t* dst = b.b.data() + 32;
  auto put = [&](U value) {
    dst[0] = uint8_t(value);
    dst[1] = uint8_t(value >> 8);
    dst[2] = uint8_t(value >> 16);
    dst[3] = uint8_t(value >> 24);
    dst += 4;
  };
  for (auto e : w.edges) {
    put(e.src);
    put(ids.at(e.token));
    put(e.dst);
  }
  for (U t : w.terminal) put(t);
  for (U g : groups) put(g);
  return b;
}

// Materialize one immutable selected-membership pack on a cache miss. No
// Python integer objects, concrete stacks or environments enter this pack.
Blob dump_packed_members(const Window& w, const int64_t* model_ids, size_t count) {
  require(model_ids && count == w.vocab->count, "model token mapping shape mismatch");
  PackedGroups selected(w);
  const auto& groups = selected.groups;
  uint64_t size = 0;
  for (U group : groups) size += w.tokens(group).size();
  require(size <= (SIZE_MAX - 24) / 16, "packed membership size overflow");
  Writer b;
  b.b.reserve(24 + size * 16);
  b.magic("NSMEM002");
  b.u(groups.size());
  b.u(0);
  b.q(size);
  // Identical little-endian bytes; reserve exact storage once, then fill it.
  size_t offset = b.b.size();
  b.b.resize(offset + size * 16);
  uint8_t* dst = b.b.data() + offset;
  auto put64 = [&](uint64_t value) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    value = __builtin_bswap64(value);
#endif
    std::memcpy(dst, &value, sizeof(value));
    dst += sizeof(value);
  };
  for (U g : groups)
    for (U token : w.tokens(g)) {
      require(token < count && model_ids[token] >= 0, "invalid model token mapping");
      put64(uint64_t(model_ids[token]));
    }
  for (U g = 0; g < groups.size(); ++g) {
    const size_t n = w.tokens(groups[g]).size();
    for (size_t i = 0; i < n; ++i) put64(g);
  }
  return b;
}
