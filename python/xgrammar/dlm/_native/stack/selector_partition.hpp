// Immutable, caller-independent token partition. No Session/stack/env here.
// Source selectors are unions of disjoint atoms; grammar effects stay symbolic.
void compile_selector_partition(TokenProgram& t) {
  t.pad_group = t.groups.intern(t.vocab->pads);
  t.empty_piece_group = t.groups.intern(t.vocab->trie[0].tokens);
  t.source_group_count = t.groups.values.size();
  TokenPartition partition(t.vocab->count);
  uint64_t incidence = 0;
  for (U group = 1; group < t.source_group_count; ++group) {
    const auto& tokens = *t.groups.values[group];
    incidence += tokens.size();
    require(incidence <= 16000000, "selector incidence cap");
    for (U token : tokens) partition.add(token, group);
  }
  t.selector_atoms.resize(t.source_group_count);
  std::vector<std::vector<U>> pieces;
  partition.visit(
      [&](U atom, U group) {
        require(atom < 1000000, "selector atom cap");
        t.selector_atoms[group].push_back(atom);
      },
      [&](U atom, U token) {
        if (atom == pieces.size()) pieces.emplace_back();
        pieces[atom].push_back(token);
      }
  );
  for (auto& members : pieces) t.atom_groups.push_back(t.groups.intern_sorted(std::move(members)));
}

struct RecipePart {
  U group, owner;
};
struct PartitionRecipe {
  std::vector<std::vector<U>> owners;
  std::vector<RecipePart> parts;
  uint64_t storage_bytes() const {
    uint64_t n = sizeof(*this) + owners.capacity() * sizeof(std::vector<U>) +
                 parts.capacity() * sizeof(RecipePart);
    for (const auto& x : owners) n += x.capacity() * sizeof(U);
    return n;
  }
};
std::shared_ptr<const PartitionRecipe> make_partition_recipe(
    const TokenProgram& t, const std::vector<U>& groups
) {
  require(
      std::is_sorted(groups.begin(), groups.end()) &&
          std::adjacent_find(groups.begin(), groups.end()) == groups.end(),
      "noncanonical recipe selectors"
  );
  auto out = std::make_shared<PartitionRecipe>();
  // Work is proportional to active selector->atom incidences, not selector pairs
  // or vocabulary size. Only owner slot IDs, never concrete target vectors.
  std::vector<std::pair<U, U>> incidence;
  size_t total = 0;
  for (U g : groups) {
    require(g < t.source_group_count, "unknown recipe source selector");
    total += t.selector_atoms[g].size();
  }
  require(total <= 16000000, "recipe incidence cap");
  incidence.reserve(total);
  for (U i = 0; i < groups.size(); ++i)
    for (U atom : t.selector_atoms[groups[i]]) incidence.emplace_back(atom, i);
  std::sort(incidence.begin(), incidence.end());
  struct Segment {
    U atom;
    size_t begin, end;
  };
  std::vector<Segment> segments;
  std::vector<bool> overlaps(groups.size(), false);
  for (size_t begin = 0; begin < incidence.size();) {
    size_t end = begin + 1;
    while (end < incidence.size() && incidence[end].first == incidence[begin].first) ++end;
    segments.push_back({incidence[begin].first, begin, end});
    if (end - begin > 1)
      for (size_t i = begin; i < end; ++i) overlaps[incidence[i].second] = true;
    begin = end;
  }
  // Entire non-overlapping selectors stay as one original group: no splitting,
  // no copying a large token set, no rebuilding every prior partition.
  for (U i = 0; i < groups.size(); ++i)
    if (!overlaps[i] && !t.selector_atoms[groups[i]].empty()) {
      U id = out->owners.size();
      out->owners.push_back({i});
      out->parts.push_back({groups[i], id});
    }
  std::map<std::vector<U>, U> union_ids;
  for (const auto& segment : segments) {
    if (!overlaps[incidence[segment.begin].second]) continue;
    std::vector<U> owners;
    owners.reserve(segment.end - segment.begin);
    for (size_t i = segment.begin; i < segment.end; ++i) owners.push_back(incidence[i].second);
    auto found = union_ids.find(owners);
    U id;
    if (found == union_ids.end()) {
      id = out->owners.size();
      union_ids.emplace(owners, id);
      out->owners.push_back(std::move(owners));
    } else
      id = found->second;
    out->parts.push_back({t.atom_groups[segment.atom], id});
  }
  std::sort(out->parts.begin(), out->parts.end(), [](auto a, auto b) { return a.group < b.group; });
  return out;
}
