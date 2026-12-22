// Only used to narrow the in-memory lookup. Equality is still checked
// against all token IDs.
uint64_t token_set_key(const std::vector<U>& tokens) {
  if (tokens.empty()) return 0;
  const std::string_view bytes(
      reinterpret_cast<const char*>(tokens.data()), tokens.size() * sizeof(U)
  );
  return std::hash<std::string_view>{}(bytes);
}

void sort_token_ids(std::vector<U>& tokens) {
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
}

// A closed deterministic byte rule can be numbered locally. Its token spellings
// then depend only on that transition table and the vocabulary, across schemas.
struct LexicalProjection {
  using Row = std::array<uint8_t, 257>;  // byte transitions plus an accepting bit
  static constexpr uint8_t reject = 255;
  std::vector<Row> table;
  U entry = 0;
  std::vector<uint64_t> member_keys;
  std::vector<U> encounter, returns;
  std::vector<TokenSet> members;
  uint64_t visits = 0;
  size_t bytes = 0;
};

// Keep PC bindings local to a single grammar. All entry points of a closed
// byte component share one validated table, including enveloped byte rows.
struct LexicalComponent {
  std::vector<U> real;
  std::vector<LexicalProjection::Row> table;
};
struct LexicalContext {
  std::deque<LexicalComponent> components;
  std::unordered_map<U, std::pair<const LexicalComponent*, U>> entries;
  std::vector<uint8_t> index;
};

std::shared_ptr<const LexicalProjection> project_lexical_row(
    const Program& p, U pc, const Vocabulary& vocab, std::vector<U>& real, LexicalContext& context
) {
  using Lex = LexicalProjection;
  // Most literal rows prune the token trie immediately. Identify a wide first
  // byte class, allowing the tag preceding ordinary bytes in an encoded RTN.
  auto wide = [](const Node& n) {
    return n.bytes.size() >= 32 && n.effect[static_cast<uint8_t>('a')] != NONE;
  };
  const auto& start = p.nodes[pc];
  if (!wide(start)) {
    auto first = start.bytes.begin();
    if (first == start.bytes.end() || first->first != 0 || first->second.size() != 1 ||
        !wide(p.nodes[first->second[0].first]))
      return {};
  }
  auto found = context.entries.find(pc);
  if (found == context.entries.end()) {
    std::vector<Lex::Row> table;
    // A raw native value recognizes several complete XML delimiters. The
    // enveloped deterministic byte machine can easily exceed 32 states.
    if (context.index.empty()) context.index.assign(p.nodes.size(), Lex::reject);
    auto& index = context.index;
    // Clear touched entries on success and on every fallback.
    struct Reset {
      std::vector<uint8_t>& indices;
      const std::vector<U>& pcs;
      ~Reset() {
        for (auto x : pcs) indices[x] = LexicalProjection::reject;
      }
    } reset{index, real};
    index[pc] = 0;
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
        if (index[dest] == Lex::reject) {
          if (real.size() >= 128) return {};
          index[dest] = uint8_t(real.size());
          real.push_back(dest);
        }
        row[byte] = index[dest];
      }
      table.push_back(row);
    }

    context.components.push_back({real, std::move(table)});
    const auto* component = &context.components.back();
    for (U j = 0; j < real.size(); ++j)
      context.entries.emplace(real[j], std::make_pair(component, j));
    found = context.entries.find(pc);
  } else {
    real = found->second.first->real;
  }
  const auto& table = found->second.first->table;
  const U entry = found->second.second;
  {
    std::lock_guard<std::mutex> lock(vocab.lexical_mutex);
    for (const auto& saved : vocab.lexical_rows)
      if (saved->entry == entry && saved->table == table) return saved;
  }

  auto result = std::make_shared<Lex>();
  result->table = table;
  result->entry = entry;
  std::vector<std::vector<U>> tokens(real.size());
  std::vector<bool> seen(real.size(), false);
  seen[entry] = true;
  result->encounter.push_back(entry);
  std::vector<std::pair<U, U>> pending{{0, entry}};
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
    sort_token_ids(group);
    result->member_keys.push_back(token_set_key(group));
    result->members.push_back(std::make_shared<const std::vector<U>>(std::move(group)));
  }
  if (result->visits >= 8192 && bytes <= 8 * 1024 * 1024) {
    // Independent compiler instances may share a vocabulary. Never serialize
    // their trie walks and never publish the same table twice.
    std::lock_guard<std::mutex> lock(vocab.lexical_mutex);
    for (const auto& saved : vocab.lexical_rows)
      if (saved->entry == entry && saved->table == result->table) return saved;
    constexpr size_t budget = 64 * 1024 * 1024;
    result->bytes = sizeof(Lex) + result->table.capacity() * sizeof(Lex::Row) +
                    (result->returns.capacity() + result->encounter.capacity()) * sizeof(U) +
                    result->member_keys.capacity() * sizeof(uint64_t) +
                    result->members.capacity() * sizeof(TokenSet);
    for (const auto& members : result->members)
      result->bytes += sizeof(std::vector<U>) + members->capacity() * sizeof(U) + 32;
    if (result->bytes > budget) return result;
    size_t total = result->bytes;
    for (const auto& saved : vocab.lexical_rows) total += saved->bytes;
    while (!vocab.lexical_rows.empty() && (vocab.lexical_rows.size() >= 128 || total > budget)) {
      total -= vocab.lexical_rows.front()->bytes;
      vocab.lexical_rows.erase(vocab.lexical_rows.begin());
    }
    vocab.lexical_rows.push_back(result);
  }
  return result;
}
