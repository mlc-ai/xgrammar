#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "planner_parallel.hpp"

namespace fa_decode::choice_frontier {
using Row = std::uint32_t;
using Word = std::uint64_t;
using Bits = std::vector<Word>;

inline size_t RegistryWordCount(size_t n) { return n / 64 + (n % 64 != 0); }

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

// Breadth-first expansion over (grammar row, field state). The graph and
// the field interpreter belong to the caller. A row stores words only up
// to its highest live ID, so growing the registry needs no traversal retry.
struct FrontierResult {
  std::vector<Row> active;
  Bits compact;
  size_t word_stride = 0;
};

template <class Rows, class Environments>
bool MaterializeFrontier(
    const Rows& rows,
    Row start,
    Row environment,
    Row horizon,
    Environments& env,
    FrontierResult& output
) {
  struct State {
    Bits seen, current, next;
  };
  const size_t limit = (size_t(512) << 20) / 40 / rows.size();
  if (RegistryWordCount(env.size()) > limit) return false;
  std::vector<State> states(rows.size());
  auto& initial = states[start];
  initial.current.resize(environment / 64 + 1);
  initial.current.back() = Word{1} << (environment % 64);
  initial.seen = initial.current;
  std::vector<Row> live{start}, following;
  std::vector<std::vector<Row>> groups(rows.size());
  std::unordered_map<std::string_view, size_t> grouped;
  std::vector<Row> plain, stamps(rows.size());
  std::vector<Word> choices;
  Bits resolved;
  Row stamp = 0;
  auto merge = [&](Row row, const Bits& src) {
    if (src.empty()) return;
    auto& dest = states[row].next;
    if (dest.empty()) following.push_back(row);
    if (dest.size() < src.size()) dest.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) dest[i] |= src[i];
  };
  auto& team = planner_parallel::SharedTeam();
  for (Row step = 0; step < horizon && !live.empty(); ++step) {
    // Group identical bitsets without copying their words. Preserve discovery
    // order independently of the implementation's hash-table iteration.
    for (Row id : live) {
      const auto& words = states[id].current;
      std::string_view key(
          reinterpret_cast<const char*>(words.data()), words.size() * sizeof(Word)
      );
      auto [it, fresh] = grouped.emplace(key, grouped.size());
      auto& group = groups[it->second];
      if (fresh) group.clear();
      group.push_back(id);
    }
    for (size_t i = 0; i < grouped.size(); ++i) {
      const auto& group = groups[i];
      const auto& bits = states[group.front()].current;
      plain.clear();
      choices.clear();
      ++stamp;  // bounded by horizon times the structural row cap
      for (Row source : group)
        for (const auto& edge : rows[source].edges) {
          if (edge.effect >= 0)
            choices.push_back((Word(edge.effect) << 32) | edge.target);
          else if (stamps[edge.target] != stamp) {
            stamps[edge.target] = stamp;
            plain.push_back(edge.target);
          }
        }
      for (Row row : plain) merge(row, bits);
      std::sort(choices.begin(), choices.end());
      choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
      // All destinations of an identical program share its result.
      Row previous = UINT32_MAX;
      for (auto key : choices) {
        Row effect = key >> 32;
        if (effect != previous) {
          previous = effect;
          resolved.clear();
          for (Row j = 0; j < bits.size(); ++j)
            for (auto rest = bits[j]; rest; rest &= rest - 1) {
              Row id = env.apply(j * 64 + LeastBit(rest), effect);
              if (id == UINT32_MAX) continue;
              if (id / 64 >= limit) return false;
              if (resolved.size() <= id / 64) resolved.resize(id / 64 + 1);
              resolved[id / 64] |= Word{1} << (id % 64);
            }
          if (RegistryWordCount(env.size()) > limit) return false;
        }
        merge(Row(key), resolved);
      }
    }
    grouped.clear();
    auto update = [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i) {
        auto& state = states[following[i]];
        state.current.swap(state.next);
        state.next.clear();
        if (state.seen.size() < state.current.size()) state.seen.resize(state.current.size());
        for (size_t j = 0; j < state.current.size(); ++j) {
          state.current[j] &= ~state.seen[j];
          state.seen[j] |= state.current[j];
        }
        while (!state.current.empty() && !state.current.back()) state.current.pop_back();
      }
    };
    if (!planner_parallel::WorkBalancedEnabled() ||
        !team.TryWeighted(
            following.size(),
            32768,
            [&](size_t i) { return states[following[i]].next.size(); },
            update
        ))
      update(0, following.size());
    live.clear();
    for (auto id : following)
      if (!states[id].current.empty()) live.push_back(id);
    following.clear();
  }
  for (Row row = 0; row < states.size(); ++row)
    if (!states[row].seen.empty()) output.active.push_back(row);
  output.word_stride = RegistryWordCount(env.size());
  output.compact.resize(output.active.size() * output.word_stride);
  for (size_t i = 0; i < output.active.size(); ++i) {
    const auto& seen = states[output.active[i]].seen;
    std::copy(seen.begin(), seen.end(), output.compact.begin() + i * output.word_stride);
  }
  return true;
}
}  // namespace fa_decode::choice_frontier
