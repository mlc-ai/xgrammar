/*!
 * Copyright (c) 2026 by Contributors
 * \file xgrammar/json_literal_decoder.h
 * \brief On-demand JSON escapes alongside canonical byte FSMs.
 */
#ifndef XGRAMMAR_JSON_LITERAL_DECODER_H_
#define XGRAMMAR_JSON_LITERAL_DECODER_H_
#include <picojson.h>

#include <algorithm>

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
    int got = byte >= '0' && byte <= '9'   ? byte - '0'
              : byte >= 'a' && byte <= 'f' ? byte - 'a' + 10
              : byte >= 'A' && byte <= 'F' ? byte - 'A' + 10
                                           : -1;
    if (got != expected) return false;
    *next_phase = phase == 11 || (phase == 5 && cp <= 0xffff) ? 0 : phase + 1;
    return true;
  }
  return false;
}

}  // namespace xgrammar
#endif
