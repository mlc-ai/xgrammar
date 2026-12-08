// Immutable, caller-independent token partition. No Session/stack/env here.
// Source selectors are unions of disjoint atoms; grammar effects stay symbolic.
void compile_selector_partition(TokenProgram& t) {
  auto begin = xgrammar::dlm::ObservationTime();
  t.pad_group = t.groups.intern(t.vocab->pads);
  t.empty_piece_group = t.groups.intern(t.vocab->trie[0].tokens);
  t.source_group_count = t.groups.values.size();
  // Add one selector at a time. Tokens with the same previous membership
  // acquire the same new signature; retain one chain per distinct signature.
  struct Signature {
    U parent, group, last_child;
  };
  std::vector<Signature> signatures{{0, 0, 0}};
  std::vector<U> owner(t.vocab->count, 0);
  uint64_t incidence = 0;
  for (U group = 1; group < t.source_group_count; ++group) {
    const auto& tokens = *t.groups.values[group];
    incidence += tokens.size();
    require(incidence <= 16000000, "selector incidence cap");
    for (U token : tokens) {
      U previous = owner[token], child = signatures[previous].last_child;
      if (signatures[child].group != group) {
        child = signatures.size();
        signatures.push_back({previous, group, 0});
        signatures[previous].last_child = child;
      }
      owner[token] = child;
    }
  }
  t.selector_atoms.resize(t.source_group_count);
  std::vector<U> atom_for(signatures.size(), NONE);
  std::vector<std::vector<U>> pieces;
  for (U token = 0; token < owner.size(); ++token) {
    U signature = owner[token];
    if (!signature) continue;
    U& atom = atom_for[signature];
    if (atom == NONE) {
      atom = pieces.size();
      require(atom < 1000000, "selector atom cap");
      pieces.emplace_back();
      for (U id = signature; id; id = signatures[id].parent)
        t.selector_atoms[signatures[id].group].push_back(atom);
    }
    pieces[atom].push_back(token);
  }
  for (auto& members : pieces) t.atom_groups.push_back(t.groups.intern_sorted(std::move(members)));
  t.partition_cold_ms = ms(begin);
}

void put_selector_partition(Writer& w, const TokenProgram& t) {
  w.u(t.source_group_count);
  w.u(t.pad_group);
  w.u(t.empty_piece_group);
  w.u(t.atom_groups.size());
  for (U g : t.atom_groups) w.u(g);
  w.u(t.selector_atoms.size());
  for (const auto& row : t.selector_atoms) {
    w.u(row.size());
    for (U a : row) w.u(a);
  }
}
void read_selector_partition(Reader& r, TokenProgram& t) {
  t.source_group_count = r.u();
  t.pad_group = r.u();
  t.empty_piece_group = r.u();
  require(
      t.source_group_count > 0 && t.source_group_count <= t.groups.values.size(),
      "invalid source selector count"
  );
  for (U n = r.count(1000000); n; --n) t.atom_groups.push_back(r.u());
  U n = r.count(4000000);
  require(n == t.source_group_count, "selector map shape");
  t.selector_atoms.resize(n);
  uint64_t count = 0;
  for (auto& row : t.selector_atoms) {
    U m = r.count(1000000);
    count += m;
    require(count <= 16000000, "selector map incidence cap");
    for (U i = 0; i < m; ++i) row.push_back(r.u());
  }
}
void validate_selector_partition(const TokenProgram& t) {
  require(
      t.pad_group < t.source_group_count && t.empty_piece_group < t.source_group_count,
      "invalid control selector"
  );
  require(
      *t.groups.values[t.pad_group] == t.vocab->pads &&
          *t.groups.values[t.empty_piece_group] == t.vocab->trie[0].tokens,
      "control selector identity mismatch"
  );
  std::vector<U> token_atom(t.vocab->count, NONE);
  for (U atom = 0; atom < t.atom_groups.size(); ++atom) {
    U group = t.atom_groups[atom];
    require(
        group < t.groups.values.size() && !t.groups.values[group]->empty(),
        "invalid/empty partition atom"
    );
    for (U token : *t.groups.values[group]) {
      require(token_atom[token] == NONE, "overlapping partition atoms");
      token_atom[token] = atom;
    }
  }
  for (U group = 0; group < t.source_group_count; ++group) {
    const auto& atoms = t.selector_atoms[group];
    require(
        std::is_sorted(atoms.begin(), atoms.end()) &&
            std::adjacent_find(atoms.begin(), atoms.end()) == atoms.end(),
        "noncanonical selector atom row"
    );
    uint64_t size = 0;
    for (U atom : atoms) {
      require(atom < t.atom_groups.size(), "invalid selector atom ID");
      size += t.groups.values[t.atom_groups[atom]]->size();
    }
    require(size == t.groups.values[group]->size(), "selector atom coverage size mismatch");
    for (U token : *t.groups.values[group])
      require(
          std::binary_search(atoms.begin(), atoms.end(), token_atom[token]),
          "selector atom coverage mismatch"
      );
  }
  for (const auto& row : t.rows) {
    for (const auto& e : row.emit)
      require(e.group < t.source_group_count, "emission not a source selector");
    for (const auto& e : row.residual)
      require(e.terminal_group < t.source_group_count, "residual not a source selector");
  }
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
