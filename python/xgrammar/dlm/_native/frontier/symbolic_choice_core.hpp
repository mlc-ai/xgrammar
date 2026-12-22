#pragma once
#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

namespace dconstrain::symbolic_choice {
// The wire format, parser, completion proofs and symbolic planner all use
// the same instruction. Only the symbolic ordering of Close differs.
struct ChoiceOp {
  enum : std::uint32_t { Push, First, Next, Close, Semantic };
  std::uint32_t kind, spec;
  std::int32_t field;

  bool is_selection() const { return kind == First || kind == Next; }
  auto symbolic_key() const { return std::make_tuple(kind != Close, kind, spec, field); }
  auto Key() const { return std::tie(kind, spec, field); }
  bool operator<(const ChoiceOp& other) const { return Key() < other.Key(); }
  bool operator==(const ChoiceOp& other) const { return Key() == other.Key(); }
};

struct SymbolicPair {
  std::int32_t pc = 0, depth = 0;
  std::vector<ChoiceOp> ops;
  std::uint32_t stack = 0;
  bool operator<(const SymbolicPair& other) const {
    if (pc != other.pc) return pc < other.pc;
    if (depth != other.depth) return depth < other.depth;
    // Preserve close < push < first < next, including the original tie order.
    auto mismatch = std::mismatch(ops.begin(), ops.end(), other.ops.begin(), other.ops.end());
    if (mismatch.first == ops.end() || mismatch.second == other.ops.end())
      return ops.size() == other.ops.size() ? stack < other.stack : ops.size() < other.ops.size();
    return mismatch.first->symbolic_key() < mismatch.second->symbolic_key();
  }
  bool operator==(const SymbolicPair& other) const {
    return pc == other.pc && depth == other.depth && stack == other.stack && ops == other.ops;
  }
};

inline void CanonicalizePendingSelections(std::vector<ChoiceOp>& ops) {
  // Selection guards on one frame commute: their conjunction requires every
  // selected field to be absent initially and leaves the same final seen set.
  // Keep first/next at its original first position, preserve all other ops.
  for (std::size_t i = 0; i < ops.size();) {
    if (!ops[i].is_selection()) {
      ++i;
      continue;
    }
    auto j = i + 1;
    while (j < ops.size() && ops[j].spec == ops[i].spec && ops[j].kind == ChoiceOp::Next) ++j;
    const auto first_kind = ops[i].kind;
    std::sort(ops.begin() + i, ops.begin() + j, [](const ChoiceOp& a, const ChoiceOp& b) {
      return a.field < b.field;
    });
    for (auto k = i; k < j; ++k) ops[k].kind = k == i ? first_kind : ChoiceOp::Next;
    i = j;
  }
}

// Conservative precheck of the known suffix. The exact guard checks the
// unknown input prefix and required fields. The reader bounds fields to 30.
inline bool SymbolicPendingCanApply(const std::vector<ChoiceOp>& ops) {
  struct Frame {
    std::uint32_t spec, selected;
    bool initially_empty;
  };
  std::vector<Frame> frames;
  for (const auto& op : ops) {
    if (op.kind == ChoiceOp::Push) {
      frames.push_back({op.spec, 0, true});
      continue;
    }
    if (frames.empty()) frames.push_back({op.spec, 0, false});
    auto& frame = frames.back();
    if (frame.spec != op.spec) return false;
    if (op.kind == ChoiceOp::Close) {
      frames.pop_back();
    } else if (op.is_selection()) {
      if (op.kind == ChoiceOp::First && frame.selected) return false;
      if (op.kind == ChoiceOp::Next && frame.initially_empty && !frame.selected) return false;
      const auto bit = std::uint32_t(1) << op.field;
      if (frame.selected & bit) return false;
      frame.selected |= bit;
    }
  }
  return true;
}

inline std::vector<ChoiceOp> TakeCommonPrefix(std::vector<SymbolicPair>& ready) {
  if (ready.empty()) return {};
  auto prefix = ready.front().ops;
  for (const auto& pair : ready) {
    if (prefix.empty()) return {};
    auto end = std::mismatch(prefix.begin(), prefix.end(), pair.ops.begin(), pair.ops.end());
    prefix.erase(end.first, prefix.end());
  }
  for (auto& pair : ready) pair.ops.erase(pair.ops.begin(), pair.ops.begin() + prefix.size());
  return prefix;
}

// Work directly in the row's destination vector. Reordering commuting
// fields may expose a second common prefix or merge equivalent guards.
inline std::vector<ChoiceOp> CanonicalizeSymbolicReady(std::vector<SymbolicPair>& ready) {
  auto common = TakeCommonPrefix(ready);
  auto dead = [](const SymbolicPair& pair) { return !SymbolicPendingCanApply(pair.ops); };
  ready.erase(std::remove_if(ready.begin(), ready.end(), dead), ready.end());
  for (auto& pair : ready) CanonicalizePendingSelections(pair.ops);
  std::sort(ready.begin(), ready.end());
  ready.erase(std::unique(ready.begin(), ready.end()), ready.end());
  auto suffix = TakeCommonPrefix(ready);
  common.insert(common.end(), suffix.begin(), suffix.end());
  if (!SymbolicPendingCanApply(common)) ready.clear();
  return common;
}
}  // namespace dconstrain::symbolic_choice
