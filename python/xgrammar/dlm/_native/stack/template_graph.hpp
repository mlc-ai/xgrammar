// Caller-independent deterministic row templates. An incoming stack is an
// opaque parameter, never a Session stack ID or a concrete root continuation.
// Common literal PUSH prefixes and depth offsets are factored onto graph links.
// An external RETURN stays a hole carrying the residual token-trie node.
struct TemplateLink {
  U node;
  I delta;
  std::vector<U> push;
};
struct TemplateHole {
  U node, terminal_group;
  I delta, minimum;
  std::vector<Op> ops;
};
struct TemplateNode {
  Symbols shape;
  std::vector<TokenEmission> emit;
  std::vector<TemplateHole> holes;
  std::vector<U> groups;
  std::shared_ptr<const PartitionRecipe> plan;
  std::vector<TemplateLink> destinations;
  // One-level symbolic RETURN dispatch. Each key is an instruction operand,
  // never a concrete stack. Its body is parameterized by the caller's parent.
  std::vector<std::pair<U, std::shared_ptr<const TemplateNode>>> by_return;
  I need = 0, max_delta = 0;
  bool environmental = false, uniform_environment = true;
  std::vector<std::vector<Op>> destination_ops;
};
struct TemplateGraph {
  std::shared_ptr<const TokenProgram> tokens;
  std::deque<TemplateNode> nodes;
  std::vector<U> singleton_nodes;
  std::map<Symbols, U> ids;
  U node_cap;
  uint64_t jobs = 0, parts = 0, holes = 0, max_local_push = 0, stored_symbols = 0;
  uint64_t return_variants = 0, caller_visits = 0;
  uint64_t skipped_unaligned_seeds = 0;
  double cold_ms = 0;
  explicit TemplateGraph(std::shared_ptr<const TokenProgram> t, U cap)
      : tokens(std::move(t)), node_cap(cap) {}
  TemplateLink intern(Symbols shape) {
    require(!shape.empty(), "empty template target");
    I depth = shape[0].delta;
    std::vector<U> prefix = shape[0].push;
    for (const auto& s : shape) {
      require(s.pc >= 0 && s.ops.empty(), "template shape must have applied incoming env effects");
      depth = std::min(depth, s.delta);
      size_t common = 0;
      while (common < prefix.size() && common < s.push.size() && prefix[common] == s.push[common])
        ++common;
      prefix.resize(common);
    }
    for (auto& s : shape) {
      int64_t relative = int64_t(s.delta) - depth;
      require(relative <= INT32_MAX, "template depth range cap");
      s.delta = I(relative);
      s.minimum = 0;
      s.push.erase(s.push.begin(), s.push.begin() + prefix.size());
      max_local_push = std::max(max_local_push, uint64_t(s.push.size()));
    }
    std::sort(shape.begin(), shape.end());
    shape.erase(std::unique(shape.begin(), shape.end()), shape.end());
    auto found = ids.find(shape);
    U id;
    if (found != ids.end())
      id = found->second;
    else {
      require(nodes.size() < node_cap, "template budget: node cap");
      stored_symbols += shape.size();
      require(stored_symbols <= 1000000, "template budget: symbol cap");
      id = nodes.size();
      ids.emplace(shape, id);
      nodes.emplace_back();
      nodes.back().shape = std::move(shape);
    }
    return {id, depth, std::move(prefix)};
  }
  Symbol compose(const Symbol& source, const Symbol& effect) const {
    Symbol result = source;
    result.pc = effect.pc;
    int64_t depth = int64_t(source.delta) + effect.delta;
    int64_t minimum = std::min(int64_t(source.minimum), int64_t(source.delta) + effect.minimum);
    require(
        depth >= INT32_MIN && depth <= INT32_MAX && minimum >= INT32_MIN, "template depth overflow"
    );
    result.delta = I(depth);
    result.minimum = I(minimum);
    result.push.insert(result.push.end(), effect.push.begin(), effect.push.end());
    result.ops.insert(result.ops.end(), effect.ops.begin(), effect.ops.end());
    require(result.push.size() <= 1024, "template budget: local PUSH cap");
    require(result.ops.size() <= 4096, "template budget: env program cap");
    return result;
  }
  bool live(const Symbol& s) const {
    if (s.pc >= 0 && tokens->program->minimum[s.pc] == INF) return false;
    for (U ret : s.push)
      if (tokens->program->minimum[ret] == INF) return false;
    return true;
  }
  using RecipeCache =
      std::unordered_map<std::vector<U>, std::shared_ptr<const PartitionRecipe>, VecHash<U>>;
  void build_body(
      TemplateNode& node, RecipeCache& recipes, const TemplateNode* base = nullptr, U ret = NONE
  ) {
    struct Job {
      Symbol symbol;
      U row;
      bool operator<(const Job& b) const {
        if (symbol < b.symbol) return true;
        if (b.symbol < symbol) return false;
        return row < b.row;
      }
    };
    std::vector<Job> work;
    std::set<Job> seen;
    std::map<U, Symbols> contributions;
    if (base && tokens->program->minimum[ret] != INF) {
      // A supplied frame changes only holes that escaped the base activation.
      // All other effects retain it underneath their literal pushes.
      for (const auto& emission : base->emit) {
        auto& effects = contributions[emission.group] = emission.effects;
        for (auto& effect : effects) {
          require(effect.push.size() < 1024, "template budget: local PUSH cap");
          effect.push.insert(effect.push.begin(), ret);
        }
      }
      for (const auto& h : base->holes) {
        U row = tokens->find(ret, h.node);
        if (!tokens->rows[row].emit.empty() || !tokens->rows[row].residual.empty())
          work.push_back({Symbol{I(ret), h.delta, h.minimum, {}, h.ops}, row});
      }
    } else if (!base) {
      for (const auto& s : node.shape) work.push_back({s, tokens->find(s.pc, 0)});
    }
    while (!work.empty()) {
      auto job = std::move(work.back());
      work.pop_back();
      if (!seen.insert(job).second) continue;
      require(++jobs <= 2000000, "template budget: instruction cap");
      const auto& row = tokens->rows[job.row];
      for (const auto& emission : row.emit)
        for (const auto& effect : emission.effects) {
          auto target = compose(job.symbol, effect);
          if (!live(target)) continue;
          if (emission.group) contributions[emission.group].push_back(std::move(target));
        }
      for (const auto& residual : row.residual) {
        auto target = compose(job.symbol, residual.effect);
        if (!live(target)) continue;
        if (!target.push.empty()) {
          U ret = target.push.back();
          target.push.pop_back();
          target.pc = ret;
          work.push_back({std::move(target), tokens->find(ret, residual.node)});
        } else
          node.holes.push_back(
              {residual.node,
               residual.terminal_group,
               target.delta,
               target.minimum,
               std::move(target.ops)}
          );
      }
    }
    for (auto& item : contributions) {
      auto& symbols = item.second;
      std::sort(symbols.begin(), symbols.end());
      symbols.erase(std::unique(symbols.begin(), symbols.end()), symbols.end());
      for (const auto& s : symbols) {
        node.environmental |= !s.ops.empty();
        require(s.minimum > INT32_MIN, "template depth minimum cap");
        node.need = std::max(node.need, -s.minimum);
        node.max_delta = std::max(node.max_delta, s.delta);
      }
      node.groups.push_back(item.first);
      node.emit.push_back({item.first, std::move(symbols)});
    }
    for (const auto& h : node.holes) {
      node.environmental |= !h.ops.empty();
      require(h.minimum > INT32_MIN, "template depth minimum cap");
      node.need = std::max(node.need, -h.minimum);
      node.max_delta = std::max(node.max_delta, h.delta);
    }
    auto [recipe, added] = recipes.try_emplace(node.groups);
    if (added) recipe->second = make_partition_recipe(*tokens, node.groups);
    node.plan = recipe->second;
    for (const auto& owners : node.plan->owners) {
      Symbols target;
      for (U index : owners) {
        const auto& s = node.emit[index].effects;
        target.insert(target.end(), s.begin(), s.end());
      }
      // Env effects stay on the edge. Enumerate structural successor shapes,
      // never seen masks or histories of already-executed env instructions.
      const auto ops = target.front().ops;
      for (const auto& symbol : target)
        if (symbol.ops != ops) node.uniform_environment = false;
      node.destination_ops.push_back(ops);
      for (auto& symbol : target) symbol.ops.clear();
      node.destinations.push_back(intern(std::move(target)));
    }
    parts += node.plan->parts.size();
    holes += node.holes.size();
    require(parts <= 1000000 && holes <= 1000000, "template budget: edge cap");
  }
  void build(U id, RecipeCache& recipes) {
    auto& node = nodes[id];
    build_body(node, recipes);
    if (node.holes.empty()) return;
    std::vector<U> possible;
    bool first = true;
    for (const auto& s : node.shape) {
      const auto& scope = tokens->caller_scopes.by_pc[s.push.empty() ? U(s.pc) : s.push.front()];
      if (first) {
        possible = scope;
        first = false;
      } else {
        std::vector<U> intersection;
        std::set_intersection(
            possible.begin(),
            possible.end(),
            scope.begin(),
            scope.end(),
            std::back_inserter(intersection)
        );
        possible = std::move(intersection);
      }
    }
    for (U ret : possible) {
      require(++return_variants <= 20000, "template budget: RETURN variant cap");
      auto variant = std::make_shared<TemplateNode>();
      // Do not normalize away this supplied top-frame operand: this body is a
      // dispatch branch, not a state keyed by an actual incoming stack.
      build_body(*variant, recipes, &node, ret);
      node.by_return.emplace_back(ret, std::move(variant));
    }
  }
};
std::shared_ptr<const TemplateGraph> compile_templates(
    std::shared_ptr<const TokenProgram> tokens, U cap
) {
  require(cap >= 1 && cap <= 100000, "template node cap range");
  auto begin = xgrammar::dlm::ObservationTime();
  auto graph = std::make_shared<TemplateGraph>(tokens, cap);
  require(tokens->caller_scopes.complete(), "template budget: caller-scope cap");
  graph->caller_visits = tokens->caller_scopes.visits;
  for (U pc = 0; pc < tokens->program->nodes.size(); ++pc) {
    if (tokens->program->nodes[pc].bytes.empty() || tokens->program->minimum[pc] == INF) continue;
    // With a proven atomic encoding, payload-byte PCs cannot be token-boundary
    // state entries. Uncertified grammars retain the conservative all-PC seeds;
    // any unmapped runtime shape still uses the original exact interpreter.
    if (tokens->productivity.valid && tokens->productivity.alphabet == 2 &&
        tokens->productivity.phase[pc] != 0) {
      ++graph->skipped_unaligned_seeds;
      continue;
    }
    graph->intern({Symbol{I(pc), 0, 0, {}, {}}});
  }
  uint64_t work = 0;
  auto initial =
      symbol_close(*tokens->program, {Symbol{I(tokens->program->root), 0, 0, {}, {}}}, work);
  for (auto& symbol : initial) symbol.ops.clear();
  if (!initial.empty() &&
      std::all_of(initial.begin(), initial.end(), [](const auto& s) { return s.pc >= 0; }))
    graph->intern(std::move(initial));
  TemplateGraph::RecipeCache recipes;
  for (U id = 0; id < graph->nodes.size(); ++id) graph->build(id, recipes);
  graph->singleton_nodes.resize(tokens->program->nodes.size(), NONE);
  for (U pc = 0; pc < graph->singleton_nodes.size(); ++pc) {
    auto found = graph->ids.find(Symbols{Symbol{I(pc), 0, 0, {}, {}}});
    if (found != graph->ids.end()) graph->singleton_nodes[pc] = found->second;
  }
  graph->cold_ms = ms(begin);
  return graph;
}
struct TemplateBinding {
  U node = NONE, stack = 0;
  I depth = 0;
  U env = 0;
};
