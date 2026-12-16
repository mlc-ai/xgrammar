/*!
 * Copyright (c) 2026 by Contributors
 * \file xgrammar/json_literal_decoder.h
 * \brief On-demand JSON escapes alongside canonical byte FSMs.
 */
#ifndef XGRAMMAR_JSON_LITERAL_DECODER_H_
#define XGRAMMAR_JSON_LITERAL_DECODER_H_
#include <picojson.h>

#include <algorithm>
#include <string_view>

#include "grammar_impl.h"
#include "support/encoding.h"
namespace xgrammar {
inline constexpr int kJSONScalarEdgeBase = 0x110000;
inline std::string CanonicalJSONCharacter(int cp) {
  // JSON permits raw DEL, but picojson always serializes it as a Unicode escape.
  // The escape decoder covers that spelling separately.
  if (cp == 0x7f) return "\x7f";
  auto quoted = picojson::value(CharToUTF8(cp)).serialize(false);
  return quoted.substr(1, quoted.size() - 2);
}
// ToCompact sorts by edge.min. Scalar labels therefore form a contiguous suffix
// of each row, even when simplification merges several scalars into one range.
struct JSONEdgeViews {
  using Row = Compact2DArray<FSMEdge>::Row;
  Row ordinary;
  Row escapes;
};

inline JSONEdgeViews SplitJSONEdges(JSONEdgeViews::Row edges) {
  if (edges.size() == 0 || edges[edges.size() - 1].min < kJSONScalarEdgeBase) {
    return {edges, {edges.end(), 0}};
  }
  auto boundary = std::partition_point(edges.begin(), edges.end(), [](const FSMEdge& edge) {
    return edge.min < kJSONScalarEdgeBase;
  });
  int count = static_cast<int>(boundary - edges.begin());
  return {edges.Slice(0, count), edges.Slice(count, edges.size())};
}

// Keep the unit labels disjoint from literal scalar labels, even after range merging.
inline constexpr int kJSONUnitEdgeBase = 0x230000;

// A pending unit keeps its source FSM row and a prefix of up to three hex digits.
// Once the whole prefix maps to one continuation, only a digit count is needed.
// Both tags are above the largest (scalar << 4) | phase used by JSONStringLiteral.
inline constexpr int kJSONUnitPrefix = 1 << 25;
inline constexpr int kJSONHexTail = 1 << 26;

inline int JSONHexValue(uint8_t c) {
  if ('0' <= c && c <= '9') return c - '0';
  if ('a' <= c && c <= 'f') return c - 'a' + 10;
  if ('A' <= c && c <= 'F') return c - 'A' + 10;
  return -1;
}

// Called after the opening backslash. The same transition is used for parsing,
// mask construction, jump-forward and explicit suffix/stop automata.
template <typename Row, typename Emit>
inline void AdvanceJSONUnit(const Row& edges, int source, int pending, uint8_t byte, Emit emit) {
  if (pending >= kJSONHexTail) {
    if (JSONHexValue(byte) >= 0) emit(source, pending == kJSONHexTail + 1 ? 0 : pending - 1);
    return;
  }
  int phase = pending & 7;
  int prefix = (pending - kJSONUnitPrefix) >> 3;
  int remaining = 0;
  if (phase == 0) {
    if (byte == 'u') {
      emit(source, kJSONUnitPrefix + 1);
      return;
    }
    constexpr std::string_view codes = "\"\\/bfnrt";
    constexpr std::string_view decoded = "\"\\/\b\f\n\r\t";
    auto pos = codes.find(static_cast<char>(byte));
    if (pos == std::string_view::npos) return;
    prefix = decoded[pos];
  } else {
    int digit = JSONHexValue(byte);
    if (digit < 0 || phase > 4) return;
    prefix = (prefix << 4) | digit;
    remaining = 4 - phase;
  }
  const int lower = kJSONUnitEdgeBase + (prefix << (4 * remaining));
  const int upper = lower + (1 << (4 * remaining)) - 1;
  // With overlapping alternatives, defer all targets until the prefix determines
  // them. This also keeps one pending state for thousands of sibling keys.
  if (remaining) {
    for (const auto& edge : edges) {
      if (edge.min > upper) break;
      if (edge.max >= lower && (edge.min > lower || edge.max < upper)) {
        emit(source, kJSONUnitPrefix | (prefix << 3) | (phase + 1));
        return;
      }
    }
  }
  for (const auto& edge : edges) {
    if (edge.min > upper) break;
    if (edge.max >= lower) emit(edge.target, remaining ? kJSONHexTail + remaining : 0);
  }
}

// phase 0: boundary; 1: backslash consumed; 2..5: BMP/high hex;
// 6,7: low-surrogate backslash/u; 8..11: low hex. No graph nodes are allocated.
inline bool AdvanceJSONEscape(int cp, int phase, uint8_t byte, int* next_phase) {
  *next_phase = phase;
  if (phase == 0) {
    if (byte != '\\') return false;
    *next_phase = 1;
    return true;
  }
  if (phase == 1) {
    if (byte == 'u') {
      *next_phase = 2;
      return true;
    }
    static constexpr char controls[] = "\"\\/\b\f\n\r\t";
    static constexpr char spellings[] = "\"\\/bfnrt";
    for (int i = 0; i < 8; ++i) {
      if (cp == controls[i] && byte == spellings[i]) {
        *next_phase = 0;
        return true;
      }
    }
    return false;
  }
  if (phase == 6 || phase == 7) {
    if (cp <= 0xffff || byte != (phase == 6 ? '\\' : 'u')) return false;
    *next_phase = phase + 1;
    return true;
  }
  if ((phase >= 2 && phase <= 5) || (phase >= 8 && phase <= 11)) {
    bool low = phase >= 8;
    if (low && cp <= 0xffff) return false;
    int unit = cp <= 0xffff
                   ? cp
                   : (low ? 0xdc00 + ((cp - 0x10000) & 1023) : 0xd800 + ((cp - 0x10000) >> 10));
    int expected = (unit >> (4 * (low ? 11 - phase : 5 - phase))) & 15;
    int got = JSONHexValue(byte);
    if (got != expected) return false;
    *next_phase = phase == 11 || (phase == 5 && cp <= 0xffff) ? 0 : phase + 1;
    return true;
  }
  return false;
}

inline bool CanAdvanceJSONEscape(const CompactFSM& fsm, int source, int pending, uint8_t byte) {
  if (pending < kJSONUnitPrefix) {
    int phase;
    return AdvanceJSONEscape(pending >> 4, pending & 15, byte, &phase);
  }
  bool possible = false;
  AdvanceJSONUnit(
      SplitJSONEdges(fsm.GetEdges(source)).escapes,
      source,
      pending,
      byte,
      [&](int, int) { possible = true; }
  );
  return possible;
}

}  // namespace xgrammar
#endif
