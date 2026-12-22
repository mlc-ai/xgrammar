// Native unique-state topology. Numerical positions remain separate in solve.
struct Edge {
  U src, token, dst;
};
struct ApplicationRange {
  U first, count, source, target, group;
};
struct Window {
  std::shared_ptr<const TokenProgram> token_program;
  U horizon;
  std::vector<U> states, terminal, distance;
  std::vector<Edge> edges;
  std::vector<ApplicationRange> ranges;
  U applications = 0;
  bool ranged = false;
  Window(const Session& session, U h) : token_program(session.token_program), horizon(h) {}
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
    Session* s,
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
  auto w = std::make_unique<Window>(*s, h);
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
    for (auto [group, target] : s->row(w->states[src])) {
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
std::unique_ptr<Window> budget_window(Session* s, U start, U h, U future, U cells, U edges) {
  if (future <= h) {
    // Every suffix that can still fit is inside this BFS. Only the current
    // window is sent to the solver, with its terminal rows filtered by suffix cost.
    auto w = build(s, start, h, true, cells, edges, false, false, future);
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
    return w;
  }
  s->enable_lazy_productivity();
  auto w = build(s, start, h, false, cells, edges, false, true);
  if (!s->completion_tokens) {
    auto lengths = std::make_unique<std::unordered_map<U, U>>();
    constexpr U max_states = 8192, max_edges = 65536;
    if (w->states.size() <= max_states && w->edges.size() <= max_edges &&
        s->state_count() + max_states < s->cap) {
      try {
        auto full =
            build(s, start, 1, true, std::min(cells, max_states), std::min(edges, max_edges), true);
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

// Group IDs stay stable across windows. A covering pack may be reused even
// when the reachable subgraph references only a subset of its groups.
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
// Both layouts are process-local, immutable NumPy columns. No file format,
// Python objects per edge, or intermediate serialization buffers.
U* graph_columns(const Window& w, const U* preferred, size_t preferred_size, size_t* count) {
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
  const size_t columns = w.ranged ? 5 : 3;
  const size_t rows = w.ranged ? w.ranges.size() : w.edges.size();
  *count = 7 + rows * columns + w.terminal.size() + groups.size();
  std::unique_ptr<U[]> result(new U[*count]);
  U* dst = result.get();
  for (U value :
       {w.horizon,
        U(w.states.size()),
        w.ranged ? w.applications : U(rows),
        U(rows),
        U(columns),
        U(w.terminal.size()),
        U(groups.size())})
    *dst++ = value;
  if (w.ranged) {
    for (const auto& r : w.ranges) {
      *dst++ = r.first;
      *dst++ = r.count;
      *dst++ = r.source;
      *dst++ = r.target;
      *dst++ = ids[r.group];
    }
  } else {
    for (const auto& e : w.edges) {
      *dst++ = e.src;
      *dst++ = ids[e.token];
      *dst++ = e.dst;
    }
  }
  dst = std::copy(w.terminal.begin(), w.terminal.end(), dst);
  std::copy(groups.begin(), groups.end(), dst);
  return result.release();
}

// Use exactly the graph's selected IDs, including a retained covering pack.
// Never rescan the edges to rediscover them on a membership-cache miss.
int64_t* member_columns(
    const Window& w, const U* groups, size_t n, const int64_t* ids, size_t size, size_t* count
) {
  require(ids && size == w.token_program->vocab->count, "model token mapping shape mismatch");
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) total += w.tokens(groups[i]).size();
  require(total <= SIZE_MAX / (2 * sizeof(int64_t)), "packed membership size overflow");
  *count = 2 * total;
  std::unique_ptr<int64_t[]> result(new int64_t[*count]);
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    for (U token : w.tokens(groups[i])) {
      require(token < size && ids[token] >= 0, "invalid model token mapping");
      result[k] = ids[token];
      result[total + k++] = i;
    }
  return result.release();
}
