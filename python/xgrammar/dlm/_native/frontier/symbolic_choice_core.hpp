#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

// Shared verbatim normalization from the default symbolic compiler.
namespace dconstrain::symbolic_choice {
struct ChoiceOp {
  // Numeric order deliberately matches Python string order:
  // close < push < select_first < select_next < semantic.
  std::uint8_t kind = 0;
  std::uint32_t spec = 0;
  std::int32_t field = -1;

  auto Key() const { return std::tie(kind, spec, field); }
  bool operator<(const ChoiceOp& other) const { return Key() < other.Key(); }
  bool operator==(const ChoiceOp& other) const { return Key() == other.Key(); }
};

struct SymbolicAtom {
  std::int32_t pc = 0, depth = 0;
  std::vector<ChoiceOp> ops;
  auto Key() const { return std::tie(pc, depth, ops); }
  bool operator<(const SymbolicAtom& other) const { return Key() < other.Key(); }
  bool operator==(const SymbolicAtom& other) const { return Key() == other.Key(); }
};

struct SymbolicPair {
  SymbolicAtom atom;
  std::uint32_t stack = 0;
  bool operator<(const SymbolicPair& other) const {
    if (atom < other.atom) return true;
    if (other.atom < atom) return false;
    return stack < other.stack;
  }
  bool operator==(const SymbolicPair& other) const {
    return atom == other.atom && stack == other.stack;
  }
};

inline void IntersectChoicePrefix(std::vector<ChoiceOp>& common, const std::vector<ChoiceOp>& ops) {
  const auto limit = std::min(common.size(), ops.size());
  std::size_t size = 0;
  while (size < limit && common[size] == ops[size]) ++size;
  common.resize(size);
}

inline void CanonicalizePendingSelections(std::vector<ChoiceOp>& ops) {
  // Selection guards on one frame commute: their conjunction requires every
  // selected field to be absent initially and leaves the same final seen set.
  // Keep first/next at its original first position, preserve all other ops.
  // Provenance-carrying programs are intentionally outside this MAP rewrite.
  if (std::any_of(ops.begin(), ops.end(), [](const ChoiceOp& op) { return op.kind == 4; })) return;
  for (std::size_t i = 0; i < ops.size();) {
    if (ops[i].kind != 2 && ops[i].kind != 3) {
      ++i;
      continue;
    }
    auto j = i + 1;
    while (j < ops.size() && ops[j].spec == ops[i].spec && ops[j].kind == 3) ++j;
    const auto first_kind = ops[i].kind;
    std::sort(ops.begin() + i, ops.begin() + j, [](const ChoiceOp& a, const ChoiceOp& b) {
      return a.field < b.field;
    });
    for (auto k = i; k < j; ++k) ops[k].kind = k == i ? first_kind : 3;
    i = j;
  }
}

inline bool SymbolicPendingCanApply(const std::vector<ChoiceOp>& ops) {
  struct Frame {
    std::uint32_t spec;
    bool initially_empty;
    std::set<std::int32_t> selected;
  };
  std::vector<Frame> frames;
  for (const auto& op : ops) {
    if (op.kind == 4) continue;  // semantic provenance is an environment identity.
    if (op.kind == 1) {
      frames.push_back({op.spec, true, {}});
      continue;
    }
    // The unknown input may have an arbitrarily deep stack. Once a known
    // suffix is popped, conservatively admit a matching unknown parent.
    if (frames.empty()) frames.push_back({op.spec, false, {}});
    auto& frame = frames.back();
    if (frame.spec != op.spec) return false;
    if (op.kind == 0) {
      // Required-field validation remains with the original exact guard;
      // this conservative precheck needs no schema-specific required masks.
      frames.pop_back();
    } else if (op.kind == 2 || op.kind == 3) {
      if (op.kind == 2 && !frame.selected.empty()) return false;
      if (op.kind == 3 && frame.initially_empty && frame.selected.empty()) return false;
      if (!frame.selected.insert(op.field).second) return false;
    } else {
      throw std::invalid_argument("invalid pending choice operation kind");
    }
  }
  return true;
}

inline std::vector<ChoiceOp> CanonicalizeSymbolicReady(std::set<SymbolicPair>& ready) {
  if (ready.empty()) return {};
  auto common = ready.begin()->atom.ops;
  for (const auto& pair : ready) IntersectChoicePrefix(common, pair.atom.ops);
  if (!SymbolicPendingCanApply(common)) {
    ready.clear();
    return {};
  }
  const bool semantic_prefix =
      std::any_of(common.begin(), common.end(), [](const ChoiceOp& op) { return op.kind == 4; });
  std::set<SymbolicPair> canonical;
  while (!ready.empty()) {
    // Extract before mutating a tree key; reuse its node and operation buffer.
    auto node = ready.extract(ready.begin());
    auto& ops = node.value().atom.ops;
    ops.erase(ops.begin(), ops.begin() + common.size());
    if (!SymbolicPendingCanApply(ops)) continue;
    if (!semantic_prefix) CanonicalizePendingSelections(ops);
    canonical.insert(std::move(node));
  }
  ready.swap(canonical);
  if (ready.empty()) return {};
  auto suffix = ready.begin()->atom.ops;
  for (const auto& pair : ready) IntersectChoicePrefix(suffix, pair.atom.ops);
  common.insert(common.end(), suffix.begin(), suffix.end());
  if (!suffix.empty() && !SymbolicPendingCanApply(common)) {
    ready.clear();
    return {};
  }
  if (!suffix.empty()) {
    // A shared prefix removal preserves order and cannot merge two distinct
    // (atom, stack) keys. Reuse the tree nodes and op buffers themselves;
    // never mutate a key while it is still owned by the ordered container.
    std::vector<std::set<SymbolicPair>::node_type> nodes;
    nodes.reserve(ready.size());
    while (!ready.empty()) {
      auto node = ready.extract(ready.begin());
      auto& ops = node.value().atom.ops;
      ops.erase(ops.begin(), ops.begin() + suffix.size());
      nodes.push_back(std::move(node));
    }
    for (auto& node : nodes) ready.insert(ready.end(), std::move(node));
  }
  return common;
}
}  // namespace dconstrain::symbolic_choice
