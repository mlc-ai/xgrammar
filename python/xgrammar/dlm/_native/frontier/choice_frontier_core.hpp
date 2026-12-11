#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace fa_decode::planner_parallel {
class Team;
}

namespace fa_decode::choice_frontier {

enum class Status : std::uint32_t {
  kOk = 0,
  kInvalidInput = 1,
  kInsufficientOutput = 2,
  kOverflow = 3,
  kWorkspaceLimit = 4,
};

template <typename T>
struct Span {
  const T* data = nullptr;
  std::size_t size = 0;
};

template <typename T>
struct MutableSpan {
  T* data = nullptr;
  std::size_t size = 0;
};

template <typename T>
inline bool ValidSpan(Span<T> span) {
  return span.size == 0 || span.data != nullptr;
}

template <typename T>
inline bool ValidSpan(MutableSpan<T> span) {
  return span.size == 0 || span.data != nullptr;
}

// Number of uint64 words required for one live registry prefix.  Use division
// instead of (count + 63) so the maximum size_t value remains well-defined.
inline constexpr std::size_t RegistryWordCount(std::size_t count) {
  return count / 64 + (count % 64 != 0 ? 1 : 0);
}

// Immutable topology/program/registry columns. Dynamic start/H and all
// request-local workspace are deliberately absent.
struct RerootableTopologyView {
  Span<std::uint32_t> row_offsets;
  Span<std::uint32_t> transition_targets;
  Span<std::int32_t> transition_effects;
  Span<std::uint32_t> spec_field_counts;
  Span<std::uint32_t> spec_required_masks;
  Span<std::uint32_t> registry_specs;
  Span<std::uint32_t> registry_masks;
  Span<std::uint32_t> registry_parents;
  Span<std::uint32_t> registry_depths;
  Span<std::uint32_t> effect_step_offsets;
  Span<std::uint32_t> step_program_offsets;
  Span<std::uint8_t> step_commits;
  Span<std::uint32_t> program_op_offsets;
  Span<std::uint8_t> op_kinds;
  Span<std::uint32_t> op_specs;
  Span<std::int32_t> op_fields;
};

struct RerootableTopologyInput {
  std::uint32_t start_row = 0;
  std::uint32_t start_environment = 0;
  std::uint32_t horizon = 0;
};

// A memo belongs to one environment registry. The bulk traversal hands it to
// the scalar binder together with that registry, never to a different request.
struct EffectMemoEntry {
  std::uint64_t key = std::numeric_limits<std::uint64_t>::max();
  std::uint32_t target = 0;
  bool valid = false;

  static std::uint64_t Key(std::uint32_t operation, std::uint32_t source) {
    return (std::uint64_t(operation) << 32) | source;
  }
  static std::size_t Slot(std::uint64_t key, std::size_t size) {
    const auto mixed = (key ^ (key >> 29)) * UINT64_C(0x9e3779b97f4a7c15);
    return (mixed ^ (mixed >> 32)) % size;
  }
};

struct EffectMemo {
  std::vector<EffectMemoEntry> effects, programs;
};

struct FrontierResult {
  std::vector<std::uint32_t> specs, masks, parents, depths;
  std::vector<std::uint32_t> active;
  std::vector<std::uint64_t> compact;
  std::size_t registry_count = 0, word_stride = 0;
  EffectMemo memo;
};

// Read-only view of the request-slot registry closure and the exact
// open-addressing index built while materializing that closure. Entries in
// the backing registry/index beyond registry_count are transaction-local
// productivity scratch and must never be returned by lookup-only users.
struct RerootableTopologyRegistryIndexView {
  MutableSpan<std::uint32_t> registry_specs;
  MutableSpan<std::uint32_t> registry_masks;
  MutableSpan<std::uint32_t> registry_parents;
  MutableSpan<std::uint32_t> registry_depths;
  std::size_t registry_count = 0;
  MutableSpan<std::uint32_t> hash_indices;
  MutableSpan<std::uint32_t> hash_stamps;
  std::uint32_t hash_epoch = 0;
};

Status ValidateRerootableTopology(const RerootableTopologyView& topology);

// The immutable topology is validated at its admission boundary. Scratch
// dimensions follow from that topology, the output capacity and the horizon.
Status MaterializeFrontier(
    const RerootableTopologyView& topology,
    const RerootableTopologyInput& input,
    std::size_t capacity,
    FrontierResult& output
);

// Indexed request-owned registry operations shared by both compiler backends.
// Reindex rebuilds the hash; Intern and Append may extend the live prefix.
// Append preserves intermediate nodes on capacity failure, so callers must
// retain the returned count before growing storage and retrying.
Status ReindexChoiceRegistryTrusted(const RerootableTopologyRegistryIndexView& registry);
Status InternChoiceEnvironmentIndexedTrusted(
    const RerootableTopologyRegistryIndexView& registry,
    std::size_t* count,
    std::uint32_t spec,
    std::uint32_t mask,
    std::uint32_t parent,
    std::uint32_t* target
);
Status AppendChoiceEffectIndexedTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& registry,
    std::size_t* count,
    EffectMemo* memo,
    std::uint32_t source,
    std::int32_t effect,
    bool* valid,
    std::uint32_t* target
);

// Exact non-publishing evaluation against a frozen env prefix. Temporary
// intermediate nodes live in caller-owned compact columns, never the request.
Status EvaluateChoiceEffectReadOnlyTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& registry,
    MutableSpan<std::uint32_t> scratch,
    std::uint32_t source,
    std::int32_t effect,
    bool* valid,
    std::uint32_t* target
);

inline unsigned CountBits(std::uint64_t value) {
#if defined(_MSC_VER)
  unsigned count = 0;
  while (value != 0) {
    value &= value - 1;
    ++count;
  }
  return count;
#else
  return static_cast<unsigned>(__builtin_popcountll(value));
#endif
}

inline unsigned LeastBit(std::uint64_t value) {
#if defined(_MSC_VER)
  unsigned bit = 0;
  while (((value >> bit) & 1U) == 0) ++bit;
  return bit;
#else
  return static_cast<unsigned>(__builtin_ctzll(value));
#endif
}

}  // namespace fa_decode::choice_frontier
