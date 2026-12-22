// The existing window uses schema group IDs in both edge representations.
template <class Fn>
void each_proposal_edge(const Window& w, Fn&& f) {
  if (w.ranged) {
    for (const auto& range : w.ranges)
      for (U i = 0; i < range.count; ++i) f(range.source + i, range.group, range.target + i);
  } else {
    for (const auto& edge : w.edges) f(edge.src, edge.token, edge.dst);
  }
}

// A wildcard consumes exactly one token. Reserved-only groups cannot witness it.
bool admits_proposal(const Window& w, const U* tape, const U* reserved, size_t nr) {
  if (w.states.empty() || w.terminal.empty()) return false;
  const size_t groups = w.token_program->groups.values.size();
  std::vector<uint8_t> live(w.states.size()), next(live.size()), allowed(groups);
  std::vector<U> stamp(groups, NONE);
  live[0] = 1;
  for (U pos = 0; pos < w.horizon; ++pos) {
    const U id = tape[pos];
    if (id != NONE && std::find(reserved, reserved + nr, id) != reserved + nr) return false;
    std::fill(next.begin(), next.end(), 0);
    bool found = false;
    each_proposal_edge(w, [&](U source, U group, U target) {
      if (!live[source] || next[target]) return;
      if (stamp[group] != pos) {
        const auto& members = w.tokens(group);
        allowed[group] =
            id == NONE
                ? (members.size() > nr ||
                   std::any_of(
                       members.begin(),
                       members.end(),
                       [&](U v) { return std::find(reserved, reserved + nr, v) == reserved + nr; }
                   ))
                : std::binary_search(members.begin(), members.end(), id);
        stamp[group] = pos;
      }
      if (allowed[group]) {
        next[target] = 1;
        found = true;
      }
    });
    if (!found) return false;
    if (live == next)
      while (pos + 1 < w.horizon && tape[pos + 1] == id) ++pos;
    live.swap(next);
  }
  return std::any_of(w.terminal.begin(), w.terminal.end(), [&](U x) { return live[x] != 0; });
}
