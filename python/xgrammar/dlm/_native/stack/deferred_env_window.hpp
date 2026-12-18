// Default symbolic choice normalization and native env execution, adapted to
// cold token templates and runtime RETURN stacks. No cross-request graph cache.
#include "factored_environment.hpp"
namespace symbolic_choice = dconstrain::symbolic_choice;
using DelayedOp = symbolic_choice::ChoiceOp;
using DelayedPair = symbolic_choice::SymbolicPair;
using DelayedState = std::vector<DelayedPair>;
DelayedOp delayed_op(const Op& op) {
  static const uint8_t kinds[] = {1, 2, 3, 0, 4};
  return {kinds[op.kind], op.spec, op.field};
}
std::vector<Op> native_ops(const std::vector<DelayedOp>& ops) {
  static const U kinds[] = {3, 0, 1, 2, 4};
  std::vector<Op> out;
  out.reserve(ops.size());
  for (const auto& op : ops) out.push_back({kinds[op.kind], op.spec, op.field});
  return out;
}
struct OperandCellIds {
  static constexpr U width = 256;
  using Page = std::array<U, width>;
  std::vector<std::unique_ptr<Page>> pages;
  U& at(U env, U cap) {
    require(env < cap, "factored cell environment cap");
    U index = env / width;
    if (pages.size() <= index) pages.resize(size_t(index) + 1);
    if (!pages[index]) {
      pages[index] = std::make_unique<Page>();
      pages[index]->fill(NONE);
    }
    return (*pages[index])[env % width];
  }
};
struct DelayedRow {
  struct Edge {
    U group, target;
    I effect;
  };
  DelayedState shape;
  bool built = false, terminal_only = false;
  std::vector<I> pending;
  std::vector<U> witnesses, complete_witnesses;
  bool proofs_ready = false;
  std::vector<Edge> edges;
  OperandCellIds ids;
};
// Adjacent applications may share a range if both endpoints advance together.
void append_application_range(
    std::vector<FaDecodeApplicationRangeV1>& ranges, U offset, U source, U target, U length, U group
) {
  if (!ranges.empty()) {
    auto& tail = ranges.back();
    if (tail.group == group && tail.source + tail.count == source &&
        tail.target + tail.count == target) {
      tail.count += length;
      return;
    }
  }
  ranges.push_back({offset, length, source, target, group});
}

struct DelayedBuilder {
  static constexpr size_t topology_budget = 2048;
  Session& s;
  Vocabulary& vocab;
  FactoredEnvironments env;
  Window& w;
  U cell_cap, edge_cap;
  std::deque<DelayedRow> rows;
  std::map<DelayedState, U> row_ids;
  std::vector<std::pair<U, U>> cells;
  struct Witness {
    CompletionGuard guard;
    std::vector<uint64_t> known, accepted;
  };
  std::deque<Witness> witnesses;
  std::map<std::vector<CompletionGuard::Frame>, U> witness_ids;
  size_t witness_bytes = 0;
  U intern_witness(CompletionGuard proof) {
    auto found = witness_ids.find(proof.frames);
    if (found != witness_ids.end()) return found->second;
    U id = witnesses.size();
    witness_ids.emplace(proof.frames, id);
    witnesses.push_back({std::move(proof), {}, {}});
    return id;
  }
  uint64_t witness_bits(U id, size_t word, uint64_t candidates) {
    if (!candidates) return 0;
    auto& proof = witnesses[id];
    if (word >= proof.known.size()) {
      size_t n = 4;
      while (n < choice::RegistryWordCount(env.count)) n *= 2;
      size_t added = (n - proof.known.size()) * 16;
      if (added <= size_t(16 * 1024 * 1024) - witness_bytes) {
        witness_bytes += added;
        proof.known.resize(n);
        proof.accepted.resize(n);
      }
    }
    uint64_t known = word < proof.known.size() ? proof.known[word] : 0;
    uint64_t accepted = word < proof.accepted.size() ? proof.accepted[word] : 0;
    uint64_t pending = candidates & ~known;
    while (pending) {
      U bit = choice::LeastBit(pending);
      pending &= pending - 1;
      if (proof.guard.accepts(U(word * 64 + bit), env.specs, env.masks, env.parents))
        accepted |= uint64_t(1) << bit;
    }
    if (word < proof.known.size()) {
      proof.known[word] |= candidates;
      proof.accepted[word] = accepted;
    }
    return accepted & candidates;
  }
  bool accepts_witness(U id, U environment) {
    return witness_bits(id, environment / 64, uint64_t(1) << (environment % 64)) != 0;
  }
  uint64_t structural_jobs = 0, template_uses = 0;
  double structure_ms = 0, productivity_ms = 0, edges_ms = 0;
  uint64_t bulk_cells = 0;
  DelayedBuilder(Session& s, Vocabulary& v, Window& w, U cc, U ec)
      : s(s), vocab(v), env(s), w(w), cell_cap(cc), edge_cap(ec) {}
  U intern(DelayedState shape) {
    require(!shape.empty(), "empty delayed state");
    auto old = row_ids.find(shape);
    if (old != row_ids.end()) return old->second;
    require(rows.size() < s.cap, "factored structural row cap");
    U id = rows.size();
    row_ids.emplace(shape, id);
    rows.emplace_back();
    auto& row = rows.back();
    row.shape = std::move(shape);
    row.terminal_only = true;
    for (const auto& p : row.shape) {
      row.pending.push_back(env.programs.intern(native_ops(p.atom.ops)));
      row.terminal_only &= p.atom.pc < 0;
    }
    return id;
  }
  U add(U row, U environment, U distance) {
    U& id = rows[row].ids.at(environment, s.cap);
    if (id != NONE) return id;
    require(cells.size() < cell_cap, "native compact graph cell cap");
    id = cells.size();
    cells.emplace_back(row, environment);
    // IDs here are window-local; authoritative Session replay is unchanged.
    w.states.push_back(id);
    w.distance.push_back(distance);
    return id;
  }
  std::pair<U, I> normalize(std::set<DelayedPair> ready) {
    auto common = symbolic_choice::CanonicalizeSymbolicReady(ready);
    if (ready.empty()) return {NONE, -1};
    std::vector<std::vector<Op>> guards;
    for (const auto& p : ready) guards.push_back(native_ops(p.atom.ops));
    I effect = env.programs.transition(native_ops(common), std::move(guards));
    return {intern(DelayedState(ready.begin(), ready.end())), effect};
  }
  void start(U state) {
    std::set<DelayedPair> ready;
    // Keep already-seen common fields in the env operand, not in every
    // atom's pending program. Replaying full masks from zero embeds prefix
    // history into structural keys and causes a second combinatorial closure.
    const auto& input = s.state_at(state);
    std::vector<std::vector<U>> paths;
    size_t shared_depth = SIZE_MAX;
    for (auto t : input) {
      std::vector<U> path;
      for (U e = t[3]; e; e = s.env_at(e).parent) path.push_back(e);
      std::reverse(path.begin(), path.end());
      shared_depth = std::min(shared_depth, path.size());
      paths.push_back(std::move(path));
    }
    U base = 0;
    size_t common = 0;
    uint64_t base_mask = 0;
    for (size_t level = 0; level < shared_depth; ++level) {
      const auto& first = s.env_at(paths[0][level]);
      U spec = first.spec;
      uint64_t mask = first.mask.empty() ? 0 : first.mask[0];
      bool same_spec = true;
      for (const auto& path : paths) {
        const auto& frame = s.env_at(path[level]);
        same_spec &= frame.spec == spec;
        mask &= frame.mask.empty() ? 0 : frame.mask[0];
      }
      if (!same_spec) break;
      base = env.intern(spec, U(mask), base);
      base_mask = mask;
      ++common;
      bool equal = true;
      for (const auto& path : paths) {
        const auto& frame = s.env_at(path[level]);
        equal &= (frame.mask.empty() ? 0 : frame.mask[0]) == mask;
      }
      if (!equal) break;
    }
    for (size_t index = 0; index < input.size(); ++index) {
      auto t = input[index];
      DelayedPair p{{t[0], t[2], {}}, U(t[1])};
      auto select = [&](const Env& frame, uint64_t seen) {
        uint64_t mask = frame.mask.empty() ? 0 : frame.mask[0];
        for (U field = 0; field < s.p->specs[frame.spec].fields; ++field)
          if ((mask & ~seen) & (uint64_t(1) << field)) {
            p.atom.ops.push_back({uint8_t(seen ? 3 : 2), frame.spec, I(field)});
            seen |= uint64_t(1) << field;
          }
      };
      if (common) select(s.env_at(paths[index][common - 1]), base_mask);
      for (size_t level = common; level < paths[index].size(); ++level) {
        const auto& frame = s.env_at(paths[index][level]);
        p.atom.ops.push_back({1, frame.spec, -1});
        select(frame, 0);
      }
      ready.insert(std::move(p));
    }
    auto [row, effect] = normalize(std::move(ready));
    require(row != NONE, "invalid delayed initial state");
    U initial = env.apply(base, effect);
    require(initial != NONE, "invalid initial environment reconstruction");
    add(row, initial, 0);
  }
  struct Job {
    DelayedPair pair;
    U row;
    bool operator<(const Job& b) const {
      if (pair < b.pair) return true;
      if (b.pair < pair) return false;
      return row < b.row;
    }
  };
  bool compose(const DelayedPair& source, const Symbol& symbol, DelayedPair& out) {
    if (int64_t(source.atom.depth) + symbol.minimum < 0) return false;
    int64_t depth = int64_t(source.atom.depth) + symbol.delta;
    require(depth >= 0 && depth <= INT32_MAX, "factored depth overflow");
    U stack = source.stack;
    for (U ret : symbol.push) stack = s.push(stack, ret);
    if (symbol.pc >= 0 && (s.p->minimum[symbol.pc] == INF || !s.stack_at(stack).live)) return false;
    out = {{symbol.pc, I(depth), source.atom.ops}, stack};
    for (const auto& op : symbol.ops) out.atom.ops.push_back(delayed_op(op));
    require(out.atom.ops.size() <= 4096, "factored pending instruction cap");
    return symbolic_choice::SymbolicPendingCanApply(out.atom.ops);
  }
  void build_row(U id) {
    auto& row = rows[id];
    if (row.built) return;
    auto begin = xgrammar::dlm::ObservationTime();
    std::map<U, std::set<DelayedPair>> contributions;
    std::vector<Job> work;
    std::set<Job> seen;
    auto emit = [&](U group, DelayedPair value) {
      if (group) contributions[group].insert(std::move(value));
    };
    auto residual = [&](DelayedPair target, U trie, U terminal) {
      if (target.stack) {
        auto frame = s.stack_at(target.stack);
        target.atom.pc = frame.pc;
        target.stack = frame.parent;
        work.push_back({std::move(target), s.token_program->find(frame.pc, trie)});
      } else if (target.atom.depth == 0) {
        target.atom.pc = -1;
        emit(terminal, std::move(target));
      }
    };
    for (const auto& pair : row.shape) {
      if (pair.atom.pc < 0) {
        emit(s.token_program->pad_group, pair);
        emit(s.token_program->empty_piece_group, pair);
        continue;
      }
      const TemplateNode* pattern = nullptr;
      auto source = pair;
      if (s.templates) {
        U node = s.templates->singleton_nodes[pair.atom.pc];
        if (node != NONE) pattern = s.return_variant(node, source.stack, false);
      }
      if (!pattern) {
        work.push_back({pair, s.token_program->find(pair.atom.pc, 0)});
        continue;
      }
      ++template_uses;
      for (const auto& emission : pattern->emit)
        for (const auto& symbol : emission.effects) {
          DelayedPair target;
          if (compose(source, symbol, target)) emit(emission.group, std::move(target));
        }
      for (const auto& hole : pattern->holes) {
        DelayedPair target;
        Symbol symbol{-1, hole.delta, hole.minimum, {}, hole.ops};
        if (compose(source, symbol, target))
          residual(std::move(target), hole.node, hole.terminal_group);
      }
    }
    while (!work.empty()) {
      auto job = std::move(work.back());
      work.pop_back();
      if (!seen.insert(job).second) continue;
      require(++structural_jobs <= uint64_t(s.cap) * 8, "factored symbolic dispatch cap");
      const auto& code = s.token_program->rows[job.row];
      for (const auto& emission : code.emit)
        for (const auto& symbol : emission.effects) {
          DelayedPair target;
          if (compose(job.pair, symbol, target)) emit(emission.group, std::move(target));
        }
      for (const auto& r : code.residual) {
        DelayedPair target;
        if (compose(job.pair, r.effect, target))
          residual(std::move(target), r.node, r.terminal_group);
      }
    }
    std::vector<U> groups;
    std::vector<const std::set<DelayedPair>*> emissions;
    for (const auto& c : contributions) {
      groups.push_back(c.first);
      emissions.push_back(&c.second);
    }
    auto plan = s.recipe(groups);
    std::vector<std::pair<U, I>> targets;
    for (const auto& owners : plan->owners) {
      std::set<DelayedPair> ready;
      for (U owner : owners) ready.insert(emissions[owner]->begin(), emissions[owner]->end());
      targets.push_back(normalize(std::move(ready)));
    }
    for (const auto& part : plan->parts) {
      auto target = targets[part.owner];
      if (target.first != NONE) row.edges.push_back({part.group, target.first, target.second});
    }
    row.built = true;
    structure_ms += ms(begin);
  }
  bool complete(U row_id, U environment) {
    const auto& row = rows[row_id];
    for (size_t i = 0; i < row.shape.size(); ++i) {
      const auto& pair = row.shape[i];
      if (pair.atom.pc == -1 && pair.atom.depth == 0 && !pair.stack &&
          env.apply(environment, row.pending[i]) == 0)
        return true;
    }
    return false;
  }
  void prepare_witnesses(U row_id, bool refresh = false) {
    auto& row = rows[row_id];
    if (row.proofs_ready && !refresh) return;
    auto remember =
        [&](const DelayedPair& pair, const std::vector<Op>& suffix, bool completed = false) {
          auto ops = native_ops(pair.atom.ops);
          ops.insert(ops.end(), suffix.begin(), suffix.end());
          CompletionGuard guard(*s.p, ops);
          if (!guard.possible) return;
          U id = intern_witness(std::move(guard));
          if (std::find(row.witnesses.begin(), row.witnesses.end(), id) == row.witnesses.end())
            row.witnesses.push_back(id);
          if (completed &&
              std::find(row.complete_witnesses.begin(), row.complete_witnesses.end(), id) ==
                  row.complete_witnesses.end())
            row.complete_witnesses.push_back(id);
        };
    for (const auto& pair : row.shape) {
      Thread key{pair.atom.pc, I(pair.stack), pair.atom.depth, 0};
      if (!row.proofs_ready) {
        if (pair.atom.pc < 0) {
          if (!pair.stack && !pair.atom.depth) remember(pair, {}, true);
        } else {
          int64_t depth = pair.atom.depth;
          std::vector<Op> proof;
          auto append = [&](U pc) {
            const auto& p = s.token_program->productivity.env_completion->pc[pc];
            if (!p.known || depth < p.need || depth + p.maximum > INT32_MAX) return false;
            depth += p.delta;
            proof.insert(proof.end(), p.ops.begin(), p.ops.end());
            return true;
          };
          bool known = append(U(pair.atom.pc));
          for (U stack = pair.stack; known && stack;) {
            auto frame = s.stack_at(stack);
            known = append(frame.pc);
            stack = frame.parent;
          }
          if (known && depth == 0) remember(pair, proof);
        }
      }
      auto take = [&](const auto& map) {
        auto found = map.find(key);
        if (found != map.end())
          for (const auto& proof : found->second) remember(pair, proof);
      };
      if (s.shared_head && pair.stack < s.head_stacks) take(s.shared_head->completion_programs);
      take(s.completion_programs);
    }
    row.proofs_ready = true;
  }
  bool productive(U row_id, U environment, bool final) {
    if (final) return complete(row_id, environment);
    if (!s.p->specs.empty()) {
      prepare_witnesses(row_id);
      for (U proof : rows[row_id].witnesses)
        if (accepts_witness(proof, environment)) return true;
    }
    const auto& row = rows[row_id];
    for (size_t i = 0; i < row.shape.size(); ++i) {
      const auto& pair = row.shape[i];
      U e = env.apply(environment, row.pending[i]);
      if (e == NONE) continue;
      Thread t{pair.atom.pc, I(pair.stack), pair.atom.depth, I(env.export_env(e))};
      if (s.p->specs.empty()) {
        if (s.productive(s.intern({t}))) return true;
      } else if (s.environment_productive(t)) {
        prepare_witnesses(row_id, true);
        return true;
      }
    }
    return false;
  }
  bool run(U initial, U horizon, bool final, bool adaptive) {
    start(initial);
    // Bulk setup pays only for a substantial live env registry. Small
    // requests stay truly on-demand; no speculative grammar closure is needed.
    if (horizon >= 16 && env.count >= 1024 && run_bulk(horizon, final)) return true;
    for (U src = 0; src < cells.size(); ++src) {
      // The scalar factored walk interns residual programs into the shape.
      // On a branching prefix that shape space itself can grow much faster
      // than the concrete stack graph. Reuse the same topology admission as
      // the bulk builder before spending the whole window on symbolic rows.
      if (adaptive && rows.size() > topology_budget) return false;
      auto [row_id, environment] = cells[src];
      if (productive(row_id, environment, final)) w.terminal.push_back(src);
      if (w.distance[src] >= horizon) continue;
      U distance = w.distance[src] + 1;
      build_row(row_id);
      for (const auto& edge : rows[row_id].edges) {
        U e = env.apply(environment, edge.effect);
        if (e == NONE) continue;
        if (rows[edge.target].terminal_only && !complete(edge.target, e)) continue;
        U dst = add(edge.target, e, distance);
        require(w.edges.size() < edge_cap, "native compact graph edge cap");
        w.edges.push_back({src, edge.group, dst});
      }
    }
    return true;
  }
  bool run_bulk(U horizon, bool final) {
    const auto [start_row, start_env] = cells[0];
    std::vector<U> distance(rows.size(), NONE), queue{start_row};
    distance[start_row] = 0;
    for (size_t i = 0; i < queue.size(); ++i) {
      // Admission limits speculative work, never the accepted language. The
      // existing scalar path consumes the same rows lazily after a fallback.
      if (rows.size() > topology_budget || queue.size() > topology_budget) return false;
      U row = queue[i];
      if (distance[row] >= horizon) continue;
      build_row(row);
      if (rows.size() > topology_budget) return false;
      if (distance.size() < rows.size()) distance.resize(rows.size(), NONE);
      for (const auto& edge : rows[row].edges)
        if (distance[edge.target] == NONE) {
          distance[edge.target] = distance[row] + 1;
          queue.push_back(edge.target);
        }
    }
    std::vector<U> offsets{0}, targets;
    std::vector<I> effects;
    for (U row = 0; row < rows.size(); ++row) {
      for (const auto& edge : rows[row].edges) {
        targets.push_back(edge.target);
        effects.push_back(edge.effect);
      }
      offsets.push_back(targets.size());
    }
    auto view = env.programs.view();
    view.row_offsets = span(offsets);
    view.transition_targets = span(targets);
    view.transition_effects = span(effects);
    view.registry_specs = {env.specs.data(), env.count};
    view.registry_masks = {env.masks.data(), env.count};
    view.registry_parents = {env.parents.data(), env.count};
    view.registry_depths = {env.depths.data(), env.count};
    require(
        choice::ValidateRerootableTopology(view) == choice::Status::kOk,
        "factored default topology validation"
    );
    choice::FrontierResult storage;
    size_t capacity = std::min<size_t>(s.cap, std::max<size_t>(64, env.count * 2));
    for (;;) {
      auto status =
          choice::MaterializeFrontier(view, {start_row, start_env, horizon}, capacity, storage);
      if (status == choice::Status::kWorkspaceLimit) return false;
      if (status == choice::Status::kOk) break;
      require(
          status == choice::Status::kInsufficientOutput, "factored default topology materialization"
      );
      if (capacity == s.cap) return false;
      capacity = std::min<size_t>(s.cap, capacity * 2);
    }
    const size_t closed = storage.registry_count, stride = storage.word_stride,
                 active = storage.active.size();
    env.specs.swap(storage.specs);
    env.masks.swap(storage.masks);
    env.parents.swap(storage.parents);
    env.depths.swap(storage.depths);
    env.count = closed;
    env.reindex();
    env.memo = std::move(storage.memo);
    std::vector<U> lookup(rows.size(), NONE);
    auto phase = xgrammar::dlm::ObservationTime();
    // Only the completion witnesses determine which reachable cells can finish.
    std::vector<uint64_t> productive_words(active * stride);
    for (U index = 0; index < active; ++index) {
      U row = storage.active[index];
      lookup[row] = index;
      prepare_witnesses(row);
      auto* reachable = storage.compact.data() + size_t(index) * stride;
      auto* accepted = productive_words.data() + size_t(index) * stride;
      size_t applied = 0;
      auto apply = [&] {
        const auto& programs =
            (final || rows[row].terminal_only) ? rows[row].complete_witnesses : rows[row].witnesses;
        while (applied < programs.size()) {
          U id = programs[applied++];
          for (size_t word = 0; word < stride; ++word)
            accepted[word] |= witness_bits(id, word, reachable[word] & ~accepted[word]);
        }
      };
      apply();
      if (rows[row].terminal_only) {
        for (size_t word = 0; word < stride; ++word) reachable[word] &= accepted[word];
      } else if (!final) {
        for (size_t word = 0; word < stride; ++word) {
          uint64_t pending = reachable[word] & ~accepted[word];
          while (pending) {
            U bit = choice::LeastBit(pending);
            pending &= pending - 1;
            U e = U(word * 64 + bit);
            if (productive(row, e, false)) {
              accepted[word] |= uint64_t(1) << bit;
              apply();
              pending &= ~accepted[word];
            }
          }
        }
      }
    }
    productivity_ms += ms(phase);
    // Default planner's fused cell layout: offsets/ranks from bitmap words,
    // then only env IDs and terminal flags. No Nx3 int64 coordinate table.
    std::vector<size_t> row_offsets(active + 1);
    std::vector<U> ranks(active * stride);
    size_t count = 0;
    for (size_t index = 0; index < active; ++index) {
      row_offsets[index] = count;
      U sum = 0;
      for (size_t word = 0; word < stride; ++word) {
        size_t at = index * stride + word;
        ranks[at] = sum;
        sum += choice::CountBits(storage.compact[at]);
      }
      count += sum;
      require(count <= cell_cap, "native compact graph cell cap");
    }
    row_offsets[active] = count;
    require(count > 0, "factored empty graph");
    auto find = [&](U row, U e) -> U {
      U active_row = lookup[row];
      if (active_row == NONE || e >= closed) return NONE;
      size_t at = size_t(active_row) * stride + e / 64;
      uint64_t bit = uint64_t(1) << (e % 64), word = storage.compact[at];
      return (word & bit)
                 ? U(row_offsets[active_row] + ranks[at] + choice::CountBits(word & (bit - 1)))
                 : NONE;
    };
    U start = find(start_row, start_env);
    require(start != NONE, "factored start cell disappeared");
    auto remap = [&](U id) { return id == start ? 0 : id == 0 ? start : id; };
    w.states.resize(count);
    w.edges.clear();
    w.terminal.clear();
    w.terminal.reserve(count);
    std::vector<U> cell_env(count);
    w.ranged = true;
    w.adjacency_ready = false;
    w.applications = 0;
    const size_t start_at = size_t(lookup[start_row]) * stride + start_env / 64;
    if (productive_words[start_at] & (uint64_t(1) << (start_env % 64))) w.terminal.push_back(0);
    bool first_accepted = false;
    U cursor = 0;
    for (size_t index = 0; index < active; ++index)
      for (size_t word = 0; word < stride; ++word) {
        size_t at = index * stride + word;
        uint64_t pending = storage.compact[at];
        while (pending) {
          U bit = choice::LeastBit(pending);
          pending &= pending - 1;
          U raw = cursor++;
          w.states[raw] = raw;
          cell_env[raw] = U(word * 64 + bit);
          bool accepted = (productive_words[at] & (uint64_t(1) << bit)) != 0;
          if (raw == 0)
            first_accepted = accepted;
          else if (raw == start) {
            if (first_accepted) w.terminal.push_back(raw);
          } else if (accepted)
            w.terminal.push_back(raw);
        }
      }
    require(cursor == count, "factored cell count mismatch");
    phase = xgrammar::dlm::ObservationTime();
    auto emit_piece = [&](U source, U target, U length, U group) {
      require(length <= edge_cap - w.applications, "native compact graph edge cap");
      if (w.ranged) {
        append_application_range(w.ranges, w.applications, source, target, length, group);
      } else
        for (U i = 0; i < length; ++i) w.edges.push_back({source + i, group, target + i});
      w.applications += length;
    };
    auto emit = [&](U source, U target, U length, U group) {
      // Swapping start into cell zero can split an affine interval at four
      // positions. Preserve every edge and the exact application multiplicity.
      while (length) {
        if (source == 0 || source == start || target == 0 || target == start) {
          emit_piece(remap(source), remap(target), 1, group);
          ++source;
          ++target;
          --length;
          continue;
        }
        U take = length;
        if (start > source) take = std::min(take, start - source);
        if (start > target) take = std::min(take, start - target);
        emit_piece(source, target, take, group);
        source += take;
        target += take;
        length -= take;
      }
      return true;
    };
    // Default planner traversal: bind one structural edge over its env row.
    // A frozen prefix permits the default native team to process independent
    // rows; each worker owns its speculative tail and memo. Joining rows in
    // source order preserves deterministic application order and multiplicity.
    struct BoundRow {
      std::vector<FaDecodeApplicationRangeV1> ranges;
      U count = 0;
      uint64_t effects = 0;
    };
    std::vector<BoundRow> bound(active);
    const auto topology = env.programs.view();
    const auto registry = env.view();
    auto process = [&](size_t begin, size_t end) {
      std::vector<U> scratch(4 * 64);
      std::vector<choice::EffectMemoEntry> local_memo(1 << 15);
      auto resolve = [&](U source, I effect) -> U {
        const auto key = choice::EffectMemoEntry::Key(effect, source);
        const auto& warm =
            env.memo.effects[choice::EffectMemoEntry::Slot(key, env.memo.effects.size())];
        if (warm.key == key) return warm.valid ? warm.target : NONE;
        auto& memo = local_memo[choice::EffectMemoEntry::Slot(key, local_memo.size())];
        if (memo.key == key) return memo.valid ? memo.target : NONE;
        bool valid = false;
        U target = NONE;
        for (;;) {
          auto status = choice::EvaluateChoiceEffectReadOnlyTrusted(
              topology, registry, mutable_span(scratch), source, effect, &valid, &target
          );
          if (status == choice::Status::kInsufficientOutput) {
            require(scratch.size() / 4 < s.cap, "range binding scratch cap");
            scratch.resize(4 * std::min<size_t>(s.cap, scratch.size() / 2));
            continue;
          }
          require(status == choice::Status::kOk, "range choice binding");
          break;
        }
        valid = valid && target < closed;
        memo = {key, valid ? target : 0, valid};
        return valid ? target : NONE;
      };
      for (size_t index = begin; index < end; ++index) {
        U row = storage.active[index];
        auto& out = bound[index];
        auto append = [&](U source, U target, U length, U group) {
          require(length <= edge_cap - out.count, "native compact graph edge cap");
          append_application_range(out.ranges, out.count, source, target, length, group);
          out.count += length;
          return true;
        };
        for (const auto& edge : rows[row].edges) {
          U target_index = lookup[edge.target];
          if (target_index == NONE) continue;
          if (edge.effect < 0) {
            for (U word = 0; word < stride; ++word) {
              size_t a = index * stride + word, b = size_t(target_index) * stride + word;
              fa_decode::planner::EmitIdentityWordRanges(
                  storage.compact[a],
                  storage.compact[b],
                  U(row_offsets[index] + ranks[a]),
                  U(row_offsets[target_index] + ranks[b]),
                  [&](U src, U dst, U length) { return append(src, dst, length, edge.group); }
              );
            }
          } else {
            out.effects += row_offsets[index + 1] - row_offsets[index];
            for (U src = row_offsets[index]; src < row_offsets[index + 1]; ++src) {
              U e = cell_env[src];
              U target_env = resolve(e, edge.effect);
              if (target_env == NONE) continue;
              U dst = find(edge.target, target_env);
              if (dst != NONE) append(src, dst, 1, edge.group);
            }
          }
        }
      }
    };
    auto& team = fa_decode::planner_parallel::SharedTeam();
    if (!team.TryWeighted(
            active,
            65536,
            [&](size_t i) {
              return (row_offsets[i + 1] - row_offsets[i]) * rows[storage.active[i]].edges.size();
            },
            process
        ))
      process(0, active);
    size_t reserve = 0, total = 0;
    for (const auto& row : bound) {
      reserve += row.ranges.size();
      total += row.count;
    }
    require(total <= edge_cap, "native compact graph edge cap");
    // Geometry is already known at the join. Early first-row admission can
    // wrongly reject a later highly compressible suffix.
    w.ranged = reserve * sizeof(FaDecodeApplicationRangeV1) < total * 8;
    if (w.ranged)
      w.ranges.reserve(reserve + 16);
    else
      w.edges.reserve(total);
    for (const auto& row : bound) {
      env.applications += row.effects;
      for (const auto& r : row.ranges) emit(r.source, r.target, r.count, r.group);
    }
    edges_ms += ms(phase);
    bulk_cells = count;
    return true;
  }
};
std::unique_ptr<Window> build_factored(
    std::shared_ptr<Session> s,
    std::shared_ptr<Vocabulary> v,
    U start,
    U h,
    bool final,
    U cells,
    U edges,
    bool adaptive = false
) {
  require(
      h > 0 && h <= 1024 && start < s->state_count() && cells > 0 && edges > 0,
      "factored window arguments"
  );
  require(
      s->lazy_productivity && s->token_program &&
          s->token_program->vocab->fingerprint == v->fingerprint,
      "factored window token authority"
  );
  if (s->state_at(start).empty()) return build(s, v, start, h, final, cells, edges, false, true);
  for (const auto& spec : s->p->specs)
    if (spec.fields > 30) return build(s, v, start, h, final, cells, edges, false, true);
  // Small env grammars are cheaper in the existing template/stack builder.
  // Bound that exact trial so a nested combination cannot reintroduce the
  // old exponential case. A cap retry keeps the authoritative prefix intact.
  bool small = true;
  for (const auto& spec : s->p->specs) small &= spec.fields <= 8;
  if (adaptive && small && s->env_count() < 1024) {
    const U trial_cells = std::min<U>(cells, 65536), trial_edges = std::min<U>(edges, 262144);
    try {
      return build(s, v, start, h, final, trial_cells, trial_edges, false, true);
    } catch (const std::runtime_error& error) {
      const std::string message = error.what();
      if (!((trial_cells < cells && message == "native compact graph cell cap") ||
            (trial_edges < edges && message == "native compact graph edge cap")))
        throw;
    }
  }
  {
    auto w = std::make_unique<Window>();
    w->session = s;
    w->token_program = s->token_program;
    w->vocab = v;
    w->horizon = h;
    w->final = final;
    DelayedBuilder b(*s, *v, *w, cells, edges);
    if (b.run(start, h, final, adaptive)) {
      return w;
    }
  }
  // The immutable prefix, property-order semantics and public caps are shared
  // by both builders. Release the partial symbolic geometry before retrying.
  return build(s, v, start, h, final, cells, edges, false, true);
}
