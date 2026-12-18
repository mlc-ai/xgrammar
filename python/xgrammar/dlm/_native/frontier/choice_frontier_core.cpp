#include "choice_frontier_core.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#include "planner_parallel.hpp"

namespace fa_decode::choice_frontier {
namespace {

constexpr std::uint32_t kNoRow = std::numeric_limits<std::uint32_t>::max();

bool OrderedOffsets(Span<std::uint32_t> offsets, std::size_t terminal) {
  if (!ValidSpan(offsets) || offsets.size == 0 || offsets.data[0] != 0 ||
      offsets.data[offsets.size - 1] != terminal) {
    return false;
  }
  for (std::size_t index = 1; index < offsets.size; ++index) {
    if (offsets.data[index] < offsets.data[index - 1]) return false;
  }
  return true;
}

struct RuntimeRegistry {
  MutableSpan<std::uint32_t> specs;
  MutableSpan<std::uint32_t> masks;
  MutableSpan<std::uint32_t> parents;
  MutableSpan<std::uint32_t> depths;
  std::size_t count = 0;
  MutableSpan<std::uint32_t> hash_indices{};
  MutableSpan<std::uint32_t> hash_stamps{};
  std::uint32_t hash_epoch = 0;
  // Resolve-only overlay: indices below prefix->count refer to immutable
  // published columns; new indices refer to caller-owned speculative storage.
  const RuntimeRegistry* prefix = nullptr;
  EffectMemo* memo = nullptr;
  // Zero for ordinary/published registries. Compact speculative storage holds
  // only [storage_base, count), while IDs still use the frozen prefix namespace.
  std::size_t storage_base = 0;

  std::size_t Capacity() const { return storage_base + specs.size; }

  std::uint32_t Spec(std::size_t i) const {
    return prefix && i < prefix->count ? prefix->specs.data[i] : specs.data[i - storage_base];
  }
  std::uint32_t Mask(std::size_t i) const {
    return prefix && i < prefix->count ? prefix->masks.data[i] : masks.data[i - storage_base];
  }
  std::uint32_t Parent(std::size_t i) const {
    return prefix && i < prefix->count ? prefix->parents.data[i] : parents.data[i - storage_base];
  }
  std::uint32_t Depth(std::size_t i) const {
    return prefix && i < prefix->count ? prefix->depths.data[i] : depths.data[i - storage_base];
  }
};

std::uint64_t HashRegistryEntry(std::uint32_t spec, std::uint32_t mask, std::uint32_t parent) {
  std::uint64_t value = static_cast<std::uint64_t>(spec) << 32 | mask;
  value ^= static_cast<std::uint64_t>(parent) + UINT64_C(0x9e3779b97f4a7c15) + (value << 6) +
           (value >> 2);
  value ^= value >> 33;
  value *= UINT64_C(0xff51afd7ed558ccd);
  value ^= value >> 33;
  return value;
}

bool RegistryHashEnabled(const RuntimeRegistry& registry) {
  return registry.hash_epoch != 0 && registry.hash_indices.size != 0 &&
         registry.hash_indices.size == registry.hash_stamps.size &&
         registry.specs.size <= std::numeric_limits<std::size_t>::max() / 2 &&
         registry.hash_indices.size >= registry.specs.size * 2 &&
         (registry.hash_indices.size & (registry.hash_indices.size - 1)) == 0;
}

Status InsertRegistryHash(RuntimeRegistry* registry, std::uint32_t index) {
  const std::size_t mask = registry->hash_indices.size - 1;
  std::size_t bucket = static_cast<std::size_t>(HashRegistryEntry(
                           registry->Spec(index), registry->Mask(index), registry->Parent(index)
                       )) &
                       mask;
  for (std::size_t probe = 0; probe < registry->hash_indices.size; ++probe) {
    if (registry->hash_stamps.data[bucket] != registry->hash_epoch) {
      registry->hash_stamps.data[bucket] = registry->hash_epoch;
      registry->hash_indices.data[bucket] = index;
      return Status::kOk;
    }
    const std::uint32_t existing = registry->hash_indices.data[bucket];
    if (existing >= registry->count) return Status::kInvalidInput;
    if (registry->Spec(existing) == registry->Spec(index) &&
        registry->Mask(existing) == registry->Mask(index) &&
        registry->Parent(existing) == registry->Parent(index)) {
      return Status::kOk;
    }
    bucket = (bucket + 1) & mask;
  }
  return Status::kInsufficientOutput;
}

Status Intern(
    RuntimeRegistry* registry,
    std::uint32_t spec,
    std::uint32_t mask,
    std::uint32_t parent,
    std::uint32_t* result
) {
  if (parent >= registry->count) return Status::kInvalidInput;
  if (registry->prefix != nullptr) {
    const auto& prefix = *registry->prefix;
    const auto hash_mask = prefix.hash_indices.size - 1;
    std::size_t bucket = HashRegistryEntry(spec, mask, parent) & hash_mask;
    for (std::size_t probe = 0; probe < prefix.hash_indices.size; ++probe) {
      if (prefix.hash_stamps.data[bucket] != prefix.hash_epoch) break;
      const auto index = prefix.hash_indices.data[bucket];
      if (index > 0 && index < prefix.count && prefix.specs.data[index] == spec &&
          prefix.masks.data[index] == mask && prefix.parents.data[index] == parent) {
        *result = index;
        return Status::kOk;
      }
      bucket = (bucket + 1) & hash_mask;
    }
  }
  if (RegistryHashEnabled(*registry)) {
    const std::size_t hash_mask = registry->hash_indices.size - 1;
    std::size_t bucket =
        static_cast<std::size_t>(HashRegistryEntry(spec, mask, parent)) & hash_mask;
    for (std::size_t probe = 0; probe < registry->hash_indices.size; ++probe) {
      if (registry->hash_stamps.data[bucket] != registry->hash_epoch) break;
      const std::uint32_t index = registry->hash_indices.data[bucket];
      if (index >= registry->Capacity()) return Status::kInvalidInput;
      if (index >= registry->count) return Status::kInvalidInput;
      if (registry->Spec(index) == spec && registry->Mask(index) == mask &&
          registry->Parent(index) == parent) {
        *result = index;
        return Status::kOk;
      }
      bucket = (bucket + 1) & hash_mask;
    }
  } else {
    for (std::size_t index = registry->prefix ? registry->prefix->count : 1;
         index < registry->count;
         ++index) {
      if (registry->Spec(index) == spec && registry->Mask(index) == mask &&
          registry->Parent(index) == parent) {
        *result = static_cast<std::uint32_t>(index);
        return Status::kOk;
      }
    }
  }
  if (registry->count >= registry->Capacity() ||
      registry->count >= std::numeric_limits<std::uint32_t>::max() ||
      registry->Depth(parent) == std::numeric_limits<std::uint32_t>::max()) {
    return registry->count >= registry->Capacity() ? Status::kInsufficientOutput
                                                   : Status::kOverflow;
  }
  const std::size_t index = registry->count++;
  const auto local = index - registry->storage_base;
  registry->specs.data[local] = spec;
  registry->masks.data[local] = mask;
  registry->parents.data[local] = parent;
  registry->depths.data[local] = registry->Depth(parent) + 1;
  if (RegistryHashEnabled(*registry)) {
    const Status inserted = InsertRegistryHash(registry, static_cast<std::uint32_t>(index));
    if (inserted != Status::kOk) return inserted;
  }
  *result = static_cast<std::uint32_t>(index);
  return Status::kOk;
}

Status ApplyOp(
    RuntimeRegistry* registry,
    const RerootableTopologyView& topology,
    std::uint32_t source,
    std::uint32_t op_index,
    bool* valid,
    std::uint32_t* target
) {
  const std::uint8_t kind = topology.op_kinds.data[op_index];
  const std::uint32_t spec = topology.op_specs.data[op_index];
  if (kind == 0) {
    *valid = true;
    return Intern(registry, spec, 0, source, target);
  }
  if (source == 0 || source >= registry->count || registry->Spec(source) != spec) {
    *valid = false;
    return Status::kOk;
  }
  const std::uint32_t seen = registry->Mask(source);
  if (kind == 1 || kind == 2) {
    const std::int32_t field = topology.op_fields.data[op_index];
    if ((kind == 1 && seen != 0) || (kind == 2 && seen == 0)) {
      *valid = false;
      return Status::kOk;
    }
    const std::uint32_t field_bit = std::uint32_t{1} << field;
    if ((seen & field_bit) != 0) {
      *valid = false;
      return Status::kOk;
    }
    *valid = true;
    return Intern(registry, spec, seen | field_bit, registry->Parent(source), target);
  }
  if ((seen & topology.spec_required_masks.data[spec]) != topology.spec_required_masks.data[spec]) {
    *valid = false;
    return Status::kOk;
  }
  *valid = true;
  *target = registry->Parent(source);
  return Status::kOk;
}

Status ApplyProgramUncached(
    RuntimeRegistry* registry,
    const RerootableTopologyView& topology,
    std::uint32_t source,
    std::uint32_t program_index,
    bool* valid,
    std::uint32_t* target
) {
  std::uint32_t current = source;
  for (std::uint32_t op = topology.program_op_offsets.data[program_index];
       op < topology.program_op_offsets.data[program_index + 1];
       ++op) {
    bool op_valid = false;
    const Status status = ApplyOp(registry, topology, current, op, &op_valid, &current);
    if (status != Status::kOk) return status;
    if (!op_valid) {
      *valid = false;
      return Status::kOk;
    }
  }
  *valid = true;
  *target = current;
  return Status::kOk;
}

template <typename Function>
Status Memoized(
    RuntimeRegistry* registry,
    std::vector<EffectMemoEntry> EffectMemo::* table,
    std::uint32_t source,
    std::uint32_t operation,
    bool* valid,
    std::uint32_t* target,
    Function&& evaluate
) {
  if (!registry->memo || (registry->memo->*table).empty()) return evaluate();
  auto& entries = registry->memo->*table;
  const auto key = EffectMemoEntry::Key(operation, source);
  auto& entry = entries[EffectMemoEntry::Slot(key, entries.size())];
  if (entry.key == key) {
    *valid = entry.valid;
    if (*valid) *target = entry.target;
    return Status::kOk;
  }
  const auto status = evaluate();
  if (status == Status::kOk) entry = {key, *valid ? *target : 0, *valid};
  return status;
}

Status ApplyProgram(
    RuntimeRegistry* registry,
    const RerootableTopologyView& topology,
    std::uint32_t source,
    std::uint32_t program_index,
    bool* valid,
    std::uint32_t* target
) {
  return Memoized(registry, &EffectMemo::programs, source, program_index, valid, target, [&] {
    return ApplyProgramUncached(registry, topology, source, program_index, valid, target);
  });
}

Status ApplyEffectUncached(
    RuntimeRegistry* registry,
    const RerootableTopologyView& topology,
    std::uint32_t source,
    std::uint32_t effect,
    bool* valid,
    std::uint32_t* target
) {
  std::uint32_t current = source;
  for (std::uint32_t step = topology.effect_step_offsets.data[effect];
       step < topology.effect_step_offsets.data[effect + 1];
       ++step) {
    bool any_valid = false;
    std::uint32_t first_target = 0;
    for (std::uint32_t candidate = topology.step_program_offsets.data[step];
         candidate < topology.step_program_offsets.data[step + 1];
         ++candidate) {
      bool candidate_valid = false;
      std::uint32_t candidate_target = 0;
      const Status status =
          ApplyProgram(registry, topology, current, candidate, &candidate_valid, &candidate_target);
      if (status != Status::kOk) return status;
      if (candidate_valid) {
        if (!any_valid) first_target = candidate_target;
        any_valid = true;
      }
    }
    if (!any_valid) {
      *valid = false;
      return Status::kOk;
    }
    if (topology.step_commits.data[step] != 0) current = first_target;
  }
  *valid = true;
  *target = current;
  return Status::kOk;
}

Status ApplyEffect(
    RuntimeRegistry* registry,
    const RerootableTopologyView& topology,
    std::uint32_t source,
    std::uint32_t effect,
    bool* valid,
    std::uint32_t* target
) {
  return Memoized(registry, &EffectMemo::effects, source, effect, valid, target, [&] {
    return ApplyEffectUncached(registry, topology, source, effect, valid, target);
  });
}

}  // namespace

Status ValidateRerootableTopology(const RerootableTopologyView& topology) {
  const bool spans_valid =
      ValidSpan(topology.row_offsets) && ValidSpan(topology.transition_targets) &&
      ValidSpan(topology.transition_effects) && ValidSpan(topology.spec_field_counts) &&
      ValidSpan(topology.spec_required_masks) && ValidSpan(topology.registry_specs) &&
      ValidSpan(topology.registry_masks) && ValidSpan(topology.registry_parents) &&
      ValidSpan(topology.registry_depths) && ValidSpan(topology.effect_step_offsets) &&
      ValidSpan(topology.step_program_offsets) && ValidSpan(topology.step_commits) &&
      ValidSpan(topology.program_op_offsets) && ValidSpan(topology.op_kinds) &&
      ValidSpan(topology.op_specs) && ValidSpan(topology.op_fields);
  if (!spans_valid || topology.row_offsets.size < 2 || topology.registry_specs.size == 0 ||
      topology.effect_step_offsets.size == 0 || topology.program_op_offsets.size == 0) {
    return Status::kInvalidInput;
  }
  const std::size_t row_count = topology.row_offsets.size - 1;
  const std::size_t transition_count = topology.transition_targets.size;
  const std::size_t registry_count = topology.registry_specs.size;
  const std::size_t spec_count = topology.spec_field_counts.size;
  const std::size_t step_count = topology.step_commits.size;
  const std::size_t program_count = topology.program_op_offsets.size - 1;
  const std::size_t op_count = topology.op_kinds.size;
  const std::size_t effect_count = topology.effect_step_offsets.size - 1;
  if (row_count > std::numeric_limits<std::uint32_t>::max() ||
      transition_count > std::numeric_limits<std::uint32_t>::max() ||
      registry_count > std::numeric_limits<std::uint32_t>::max() ||
      step_count > std::numeric_limits<std::uint32_t>::max() ||
      program_count > std::numeric_limits<std::uint32_t>::max() ||
      op_count > std::numeric_limits<std::uint32_t>::max() ||
      effect_count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return Status::kOverflow;
  }
  if (transition_count != topology.transition_effects.size ||
      spec_count != topology.spec_required_masks.size ||
      registry_count != topology.registry_masks.size ||
      registry_count != topology.registry_parents.size ||
      registry_count != topology.registry_depths.size ||
      topology.step_program_offsets.size != step_count + 1 || op_count != topology.op_specs.size ||
      op_count != topology.op_fields.size ||
      !OrderedOffsets(topology.row_offsets, transition_count) ||
      !OrderedOffsets(topology.effect_step_offsets, step_count) ||
      !OrderedOffsets(topology.step_program_offsets, program_count) ||
      !OrderedOffsets(topology.program_op_offsets, op_count)) {
    return Status::kInvalidInput;
  }
  for (std::size_t spec = 0; spec < spec_count; ++spec) {
    if (topology.spec_field_counts.data[spec] > 30 ||
        (topology.spec_required_masks.data[spec] >> topology.spec_field_counts.data[spec]) != 0) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t op = 0; op < op_count; ++op) {
    const std::uint8_t kind = topology.op_kinds.data[op];
    const std::uint32_t spec = topology.op_specs.data[op];
    if (kind > 3 || spec >= spec_count ||
        ((kind == 1 || kind == 2) &&
         (topology.op_fields.data[op] < 0 || static_cast<std::uint32_t>(topology.op_fields.data[op]
                                             ) >= topology.spec_field_counts.data[spec]))) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t step = 0; step < step_count; ++step) {
    const std::uint32_t count =
        topology.step_program_offsets.data[step + 1] - topology.step_program_offsets.data[step];
    if (count == 0 || (topology.step_commits.data[step] != 0 && count != 1)) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t edge = 0; edge < transition_count; ++edge) {
    if (topology.transition_targets.data[edge] >= row_count ||
        topology.transition_effects.data[edge] < -1 ||
        topology.transition_effects.data[edge] >= static_cast<std::int32_t>(effect_count)) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t environment = 1; environment < registry_count; ++environment) {
    const std::uint32_t spec = topology.registry_specs.data[environment];
    const std::uint32_t parent = topology.registry_parents.data[environment];
    if (spec >= spec_count || parent >= environment ||
        topology.registry_masks.data[environment] >=
            (std::uint32_t{1} << topology.spec_field_counts.data[spec]) ||
        topology.registry_depths.data[environment] != topology.registry_depths.data[parent] + 1) {
      return Status::kInvalidInput;
    }
  }
  return Status::kOk;
}

namespace {
using Row = std::uint32_t;
using Word = std::uint64_t;

template <class T>
MutableSpan<T> Mutable(std::vector<T>& values) {
  return {values.data(), values.size()};
}

std::size_t HashCapacity(std::size_t count) {
  std::size_t size = 1;
  while (size < 2 * count) size *= 2;
  return size;
}

Word HashWord(Word hash, Word value) {
  value ^= value >> 33;
  value *= UINT64_C(0xff51afd7ed558ccd);
  value ^= value >> 33;
  return (hash ^ value) * UINT64_C(0x100000001b3);
}

Word FinishHash(Word hash) {
  hash ^= hash >> 33;
  hash *= UINT64_C(0xc4ceb9fe1a85ec53);
  return hash ^ (hash >> 33);
}

constexpr Word kHashSeed = UINT64_C(0xcbf29ce484222325);

// One window owns these matrices. A row's width ends at its last live word.
// The consumer exports only the reachable rows after the last iteration.
class FrontierRows {
 public:
  FrontierRows(std::size_t rows, std::size_t stride)
      : stride_(stride),
        reachable_(rows * stride),
        current_(rows * stride),
        next_(rows * stride),
        width_(rows),
        next_width_(rows),
        hash_(rows),
        seen_(rows) {}

  void Seed(Row row, Row environment) {
    const auto width = environment / 64 + 1;
    auto* words = current_.data() + row * stride_;
    words[width - 1] = Word{1} << (environment % 64);
    reachable_[row * stride_ + width - 1] = words[width - 1];
    Word hash = kHashSeed;
    for (Row i = 0; i < width; ++i) hash = HashWord(hash, words[i]);
    width_[row] = width;
    hash_[row] = FinishHash(hash);
    live.push_back(row);
    Discover(row);
  }

  bool Equal(Row a, Row b) const {
    return hash_[a] == hash_[b] && width_[a] == width_[b] &&
           std::equal(Words(a), Words(a) + width_[a], Words(b));
  }
  const Word* Words(Row row) const { return current_.data() + row * stride_; }
  Row Width(Row row) const { return width_[row]; }
  Word Hash(Row row) const { return hash_[row]; }

  void Merge(Row row, const Word* source, Row count) {
    if (!count) return;
    auto* dest = next_.data() + row * stride_;
    if (!next_width_[row]) {
      following_.push_back(row);
      std::copy_n(source, count, dest);
    } else {
      for (Row i = 0; i < count; ++i) dest[i] |= source[i];
    }
    next_width_[row] = std::max(next_width_[row], count);
  }

  void Advance(std::size_t registry_words, planner_parallel::Team& team, bool balanced) {
    auto update = [&](std::size_t begin, std::size_t end) {
      for (auto i = begin; i < end; ++i) AdvanceRow(following_[i]);
    };
    const auto count = following_.size();
    const bool joined =
        balanced && count * registry_words >= 32768 &&
        team.TryWeighted(
            count, 32768, [&](std::size_t i) { return next_width_[following_[i]]; }, update
        );
    if (!joined) {
      if (!balanced && count >= 4096 && count * registry_words >= 8192) {
        team.For(count, 512, update);
      } else {
        update(0, count);
      }
    }
    live.clear();
    for (Row row : following_) {
      if (!width_[row]) continue;
      live.push_back(row);
      Discover(row);
    }
    following_.clear();
  }

  void Export(FrontierResult& output, planner_parallel::Team& team, bool balanced) {
    std::sort(active_.begin(), active_.end());
    output.active = std::move(active_);
    const auto words = output.word_stride = RegistryWordCount(output.registry_count);
    const auto count = output.active.size();
    output.compact.resize(count * words);
    auto copy = [&](std::size_t begin, std::size_t end) {
      for (auto i = begin; i < end; ++i) {
        std::copy_n(
            reachable_.data() + output.active[i] * stride_, words, output.compact.data() + i * words
        );
      }
    };
    if (balanced ? count >= team.width() * 2 && count * words >= 32768
                 : count >= 2048 && count * words >= 16384) {
      team.For(count, balanced ? std::max<std::size_t>(1, 8192 / words) : 256, copy);
    } else {
      copy(0, count);
    }
  }

  std::vector<Row> live;

 private:
  void Discover(Row row) {
    if (seen_[row]) return;
    seen_[row] = true;
    active_.push_back(row);
  }
  void AdvanceRow(Row row) {
    const auto base = row * stride_;
    Row width = 0;
    Word hash = kHashSeed, live_hash = hash;
    for (Row i = 0; i < next_width_[row]; ++i) {
      const Word novel = next_[base + i] & ~reachable_[base + i];
      next_[base + i] = 0;
      current_[base + i] = novel;
      reachable_[base + i] |= novel;
      hash = HashWord(hash, novel);
      if (novel) {
        width = i + 1;
        live_hash = hash;
      }
    }
    width_[row] = width;
    hash_[row] = FinishHash(live_hash);
    next_width_[row] = 0;
  }
  std::size_t stride_;
  std::vector<Word> reachable_, current_, next_;
  std::vector<Row> width_, next_width_, following_, active_;
  std::vector<Word> hash_;
  std::vector<std::uint8_t> seen_;
};

// Hash equal environment bitsets together. Group order and the order of its
// sources follow the original frontier, independent of hash-table iteration.
class SourceGroups {
 public:
  explicit SourceGroups(std::size_t rows) : groups_(rows), slots_(HashCapacity(rows), kNoRow) {}

  std::size_t Partition(const FrontierRows& rows) {
    std::fill(slots_.begin(), slots_.end(), kNoRow);
    std::size_t count = 0;
    for (Row row : rows.live) {
      auto bucket = rows.Hash(row) & (slots_.size() - 1);
      while (slots_[bucket] != kNoRow && !rows.Equal(row, groups_[slots_[bucket]].front())) {
        bucket = (bucket + 1) & (slots_.size() - 1);
      }
      auto& group = slots_[bucket];
      if (group == kNoRow) {
        group = count++;
        groups_[group].clear();
      }
      groups_[group].push_back(row);
    }
    return count;
  }
  const std::vector<Row>& operator[](Row group) const { return groups_[group]; }

 private:
  std::vector<std::vector<Row>> groups_;
  std::vector<Row> slots_;
};

// Only consecutive identical source groups can reuse a target union.
// Plain targets retain discovery order. Effect/target pairs use effect order
// so all edges sharing an effect reuse its exact environment result.
class TargetUnion {
 public:
  explicit TargetUnion(std::size_t rows) : stamps_(rows) {}
  void Collect(const RerootableTopologyView& graph, const std::vector<Row>& sources) {
    if (cache_ && previous_ == sources) {
      reused_ = true;
      return;
    }
    if (cache_) {
      previous_ = sources;
      if (!reused_ && ++misses_ == 128) cache_ = false;
    }
    if (++epoch_ == 0) {
      std::fill(stamps_.begin(), stamps_.end(), 0);
      ++epoch_;
    }
    plain.clear();
    choices.clear();
    for (Row source : sources) {
      for (Row i = graph.row_offsets.data[source]; i < graph.row_offsets.data[source + 1]; ++i) {
        const auto target = graph.transition_targets.data[i];
        const auto effect = graph.transition_effects.data[i];
        if (effect >= 0) {
          choices.push_back((Word(effect) << 32) | target);
        } else if (stamps_[target] != epoch_) {
          stamps_[target] = epoch_;
          plain.push_back(target);
        }
      }
    }
    if (!std::is_sorted(choices.begin(), choices.end())) std::sort(choices.begin(), choices.end());
    choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
  }
  std::vector<Row> plain;
  std::vector<Word> choices;

 private:
  std::vector<Row> previous_, stamps_;
  Row epoch_ = 0;
  std::size_t misses_ = 0;
  bool cache_ = true, reused_ = false;
};

Status ResolveRow(
    RuntimeRegistry& registry,
    const RerootableTopologyView& graph,
    Row effect,
    const Word* source,
    Row count,
    std::vector<Word>& output,
    Row& width
) {
  std::fill_n(output.begin(), width, 0);
  width = 0;
  for (Row index = 0; index < count; ++index) {
    for (Word bits = source[index]; bits; bits &= bits - 1) {
      const auto environment = index * 64 + LeastBit(bits);
      bool valid = false;
      Row resolved = 0;
      const auto status = ApplyEffect(&registry, graph, environment, effect, &valid, &resolved);
      if (status != Status::kOk) return status;
      if (valid) {
        output[resolved / 64] |= Word{1} << (resolved % 64);
        width = std::max(width, resolved / 64 + 1);
      }
    }
  }
  return Status::kOk;
}
}  // namespace

Status MaterializeFrontier(
    const RerootableTopologyView& graph,
    const RerootableTopologyInput& input,
    std::size_t capacity,
    FrontierResult& output
) {
  const auto rows = graph.row_offsets.size - 1;
  const auto initial = graph.registry_specs.size;
  if (!input.horizon || input.start_row >= rows || input.start_environment >= initial)
    return Status::kInvalidInput;
  if (capacity < initial || capacity > std::numeric_limits<Row>::max())
    return Status::kInsufficientOutput;
  const auto stride = RegistryWordCount(capacity);
  // Preserve the original admission budget across allocation retries.
  if (rows && stride > ((std::size_t{512} << 20) / 40) / rows) return Status::kWorkspaceLimit;

  auto seed = [&](std::vector<Row>& dest, Span<Row> source) {
    dest.resize(capacity);
    std::copy_n(source.data, initial, dest.begin());
  };
  seed(output.specs, graph.registry_specs);
  seed(output.masks, graph.registry_masks);
  seed(output.parents, graph.registry_parents);
  seed(output.depths, graph.registry_depths);
  std::vector<Row> indices(HashCapacity(capacity)), stamps(indices.size());
  RuntimeRegistry registry{
      Mutable(output.specs),
      Mutable(output.masks),
      Mutable(output.parents),
      Mutable(output.depths),
      initial,
      Mutable(indices),
      Mutable(stamps),
      1
  };
  for (Row i = 1; i < initial; ++i) {
    const auto status = InsertRegistryHash(&registry, i);
    if (status != Status::kOk) return status;
  }
  output.memo.effects.assign(1 << 18, EffectMemoEntry{});
  output.memo.programs.assign(1 << 16, EffectMemoEntry{});
  registry.memo = &output.memo;

  FrontierRows frontier(rows, stride);
  frontier.Seed(input.start_row, input.start_environment);
  SourceGroups sources(rows);
  TargetUnion targets(rows);
  std::vector<Word> effect_row(stride);
  Row effect_width = 0;
  auto& team = planner_parallel::SharedTeam();
  const bool balanced = planner_parallel::WorkBalancedEnabled();
  for (Row position = 0; position < input.horizon && !frontier.live.empty(); ++position) {
    const auto group_count = sources.Partition(frontier);
    for (Row i = 0; i < group_count; ++i) {
      const auto& group = sources[i];
      const Row first = group.front();
      targets.Collect(graph, group);
      for (Row target : targets.plain) {
        frontier.Merge(target, frontier.Words(first), frontier.Width(first));
      }
      Row previous = kNoRow;
      for (Word pair : targets.choices) {
        const Row effect = pair >> 32;
        if (effect != previous) {
          const auto status = ResolveRow(
              registry,
              graph,
              effect,
              frontier.Words(first),
              frontier.Width(first),
              effect_row,
              effect_width
          );
          if (status != Status::kOk) return status;
          previous = effect;
        }
        frontier.Merge(static_cast<Row>(pair), effect_row.data(), effect_width);
      }
    }
    frontier.Advance(RegistryWordCount(registry.count), team, balanced);
  }
  output.registry_count = registry.count;
  frontier.Export(output, team, balanced);
  return Status::kOk;
}
Status ReindexChoiceRegistryTrusted(const RerootableTopologyRegistryIndexView& view) {
  RuntimeRegistry r{
      view.registry_specs,
      view.registry_masks,
      view.registry_parents,
      view.registry_depths,
      view.registry_count,
      view.hash_indices,
      view.hash_stamps,
      view.hash_epoch
  };
  if (!RegistryHashEnabled(r) || !r.count || r.count > r.specs.size) return Status::kInvalidInput;
  std::fill_n(r.hash_stamps.data, r.hash_stamps.size, 0);
  for (std::size_t i = 1; i < r.count; ++i) {
    auto status = InsertRegistryHash(&r, static_cast<std::uint32_t>(i));
    if (status != Status::kOk) return status;
  }
  return Status::kOk;
}

Status InternChoiceEnvironmentIndexedTrusted(
    const RerootableTopologyRegistryIndexView& view,
    std::size_t* count,
    std::uint32_t spec,
    std::uint32_t mask,
    std::uint32_t parent,
    std::uint32_t* target
) {
  if (!count || !target || *count != view.registry_count || parent >= *count)
    return Status::kInvalidInput;
  RuntimeRegistry r{
      view.registry_specs,
      view.registry_masks,
      view.registry_parents,
      view.registry_depths,
      *count,
      view.hash_indices,
      view.hash_stamps,
      view.hash_epoch
  };
  if (!RegistryHashEnabled(r)) return Status::kInvalidInput;
  auto status = Intern(&r, spec, mask, parent, target);
  *count = r.count;
  return status;
}

Status AppendChoiceEffectIndexedTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& view,
    std::size_t* count,
    EffectMemo* memo,
    std::uint32_t source,
    std::int32_t effect,
    bool* valid,
    std::uint32_t* target
) {
  if (!count || !valid || !target || effect < -1 || source >= *count ||
      *count != view.registry_count || *count > view.registry_specs.size ||
      (effect >= 0 && std::size_t(effect) + 1 >= topology.effect_step_offsets.size))
    return Status::kInvalidInput;
  if (effect < 0) {
    *valid = true;
    *target = source;
    return Status::kOk;
  }
  RuntimeRegistry r{
      view.registry_specs,
      view.registry_masks,
      view.registry_parents,
      view.registry_depths,
      *count,
      view.hash_indices,
      view.hash_stamps,
      view.hash_epoch
  };
  if (!RegistryHashEnabled(r)) return Status::kInvalidInput;
  r.memo = memo;
  auto status = ApplyEffect(&r, topology, source, effect, valid, target);
  // Appends are retained even on capacity failure. Retrying an effect after
  // growth must never leave its memo/index pointing outside the live prefix.
  *count = r.count;
  return status;
}

Status EvaluateChoiceEffectReadOnlyTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& view,
    MutableSpan<std::uint32_t> scratch,
    std::uint32_t source,
    std::int32_t effect,
    bool* valid,
    std::uint32_t* target
) {
  if (!valid || !target || effect < -1 || source >= view.registry_count || scratch.size % 4 ||
      !ValidSpan(scratch) ||
      (effect >= 0 && std::size_t(effect) + 1 >= topology.effect_step_offsets.size))
    return Status::kInvalidInput;
  if (effect < 0) {
    *valid = true;
    *target = source;
    return Status::kOk;
  }
  RuntimeRegistry prefix{
      view.registry_specs,
      view.registry_masks,
      view.registry_parents,
      view.registry_depths,
      view.registry_count,
      view.hash_indices,
      view.hash_stamps,
      view.hash_epoch
  };
  if (!RegistryHashEnabled(prefix)) return Status::kInvalidInput;
  const auto capacity = scratch.size / 4;
  RuntimeRegistry local{
      {scratch.data, capacity},
      {scratch.data + capacity, capacity},
      {scratch.data + 2 * capacity, capacity},
      {scratch.data + 3 * capacity, capacity},
      prefix.count
  };
  local.prefix = &prefix;
  local.storage_base = prefix.count;
  return ApplyEffect(&local, topology, source, static_cast<std::uint32_t>(effect), valid, target);
}

}  // namespace fa_decode::choice_frontier
