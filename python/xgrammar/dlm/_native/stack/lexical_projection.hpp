// A closed deterministic byte rule can be numbered locally. Its token spellings
// then depend only on that transition table and the vocabulary, across schemas.
struct LexicalProjection {
  using Row = std::array<uint8_t, 257>;  // byte transitions plus an accepting bit
  static constexpr uint8_t reject = 255;
  std::vector<Row> table;
  std::vector<U> encounter, returns;
  std::vector<TokenSet> members;
  uint64_t visits = 0;
};

std::shared_ptr<const LexicalProjection> project_lexical_row(
    const Program& p, U pc, const Vocabulary& vocab, std::vector<U>& real
) {
  using Lex = LexicalProjection;
  // Most literal rows prune the token trie immediately. Identify a wide first
  // byte class, allowing the tag preceding ordinary bytes in an encoded RTN.
  auto wide = [](const Node& n) { return n.bytes.size() >= 32 && n.bytes.count('a'); };
  const auto& start = p.nodes[pc];
  if (!wide(start)) {
    auto first = start.bytes.find(0);
    if (first == start.bytes.end() || first->second.size() != 1 ||
        !wide(p.nodes[first->second[0].first]))
      return {};
  }
  std::vector<Lex::Row> table;
  real.push_back(pc);
  for (size_t i = 0; i < real.size(); ++i) {
    const auto& n = p.nodes[real[i]];
    if (!n.eps.empty() || !n.calls.empty() || !n.choices.empty() || p.minimum[real[i]] == INF ||
        n.accept != n.bytes.empty())
      return {};
    Lex::Row row;
    row.fill(Lex::reject);
    row[256] = n.accept;
    for (const auto& [byte, edges] : n.bytes) {
      if (edges.size() != 1 || edges[0].second != 0) return {};
      U dest = edges[0].first;
      auto found = std::find(real.begin(), real.end(), dest);
      size_t local = size_t(found - real.begin());
      if (found == real.end()) {
        if (local == 32) return {};
        real.push_back(dest);
      }
      row[byte] = uint8_t(local);
    }
    table.push_back(row);
  }

  {
    std::lock_guard<std::mutex> lock(vocab.lexical_mutex);
    for (const auto& saved : vocab.lexical_rows)
      if (saved->table == table) return saved;
  }

  auto result = std::make_shared<Lex>();
  result->table = std::move(table);
  std::vector<std::vector<U>> tokens(real.size());
  std::vector<bool> seen(real.size(), false);
  seen[0] = true;
  result->encounter.push_back(0);
  std::vector<std::pair<U, U>> pending{{0, 0}};
  while (!pending.empty()) {
    auto [node, state] = pending.back();
    pending.pop_back();
    ++result->visits;
    const auto& row = result->table[state];
    if (row[256]) {
      // The caller can consume the rest of this token. Rebind its actual return
      // addresses in the current program, even if the lexical tables coincide.
      result->returns.push_back(node);
      continue;
    }
    const auto& trie = vocab.trie[node];
    auto& members = tokens[state];
    members.insert(members.end(), trie.tokens.begin(), trie.tokens.end());
    for (U edge = trie.edge_begin; edge < trie.edge_end; ++edge) {
      auto [byte, next] = vocab.edges[edge];
      U target = row[byte];
      if (target == Lex::reject) continue;
      if (!seen[target]) {
        seen[target] = true;
        result->encounter.push_back(target);
      }
      pending.emplace_back(next, target);
    }
  }
  size_t bytes = result->returns.size() * sizeof(U);
  for (auto& group : tokens) {
    bytes += group.size() * sizeof(U);
    std::sort(group.begin(), group.end());
    result->members.push_back(std::make_shared<const std::vector<U>>(std::move(group)));
  }
  if (result->visits >= 8192 && bytes <= 8 * 1024 * 1024) {
    // Independent compiler instances may share a vocabulary. Never serialize
    // their trie walks and never publish the same table twice.
    std::lock_guard<std::mutex> lock(vocab.lexical_mutex);
    for (const auto& saved : vocab.lexical_rows)
      if (saved->table == result->table) return saved;
    if (vocab.lexical_rows.size() == 8) vocab.lexical_rows.erase(vocab.lexical_rows.begin());
    vocab.lexical_rows.push_back(result);
  }
  return result;
}
