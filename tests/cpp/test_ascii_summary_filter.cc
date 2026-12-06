/*!
 * Copyright (c) 2024 by Contributors
 * \file tests/cpp/test_ascii_summary_filter.cc
 * \brief Differential tests for selective ASCII vocabulary scans.
 */
#include <gtest/gtest.h>
#include <xgrammar/compiler.h>
#include <xgrammar/matcher.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <variant>
#include <vector>

#include "character_class_token_summary.h"
#include "tokenizer_info_impl.h"

namespace xgrammar {
// Independent byte-by-byte oracle for positive ASCII classes. Deliberately avoids
// sorted-prefix reuse, interval searches, and tokenizer-derived routing metadata.
static std::vector<CharacterClassTokenSummary> ReferenceAsciiSummaries(
    const std::vector<int32_t>& cls, const std::vector<std::pair<int32_t, std::string>>& vocab
) {
  std::vector<CharacterClassTokenSummary> result;
  for (size_t i = 0; i < vocab.size(); ++i) {
    const auto& token = vocab[i].second;
    size_t matched = 0;
    for (unsigned char byte : token) {
      bool member = false;
      for (size_t r = 1; r < cls.size(); r += 2) {
        member |= byte >= cls[r] && byte <= cls[r + 1];
      }
      if (!member) break;
      ++matched;
    }
    if (matched != 0 || token.empty()) {
      result.push_back(
          {static_cast<int32_t>(i), static_cast<int32_t>(matched), matched == token.size()}
      );
    }
  }
  return result;
}
TEST(AsciiSummaryFilter, RandomizedSummariesEqualIndependentOracle) {
  std::mt19937 rng(1059);
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) vocab.push_back(std::string(1, char(i)));
  for (int i = 0; i < 2000; ++i) {
    std::string s;
    int n = 1 + rng() % 12;
    while (n--) s += char(rng() % 256);
    vocab.push_back(s);
  }
  for (auto s : {"q", "qa", "qa!", "qa!", "z)", "aab", "a!", "000", "_ab", "xyz", "中文"})
    vocab.push_back(s);
  TokenizerInfo info(vocab);
  const auto& sorted = info.GetSortedDecodedVocab();
  for (int trial = 0; trial < 1000; ++trial) {
    std::vector<int32_t> cls{0};
    for (int ch = 0; ch < 128; ++ch)
      if (rng() % 100 < unsigned(trial % 101)) {
        cls.push_back(ch);
        cls.push_back(ch);
      }
    auto before = ReferenceAsciiSummaries(cls, sorted);
    auto after = BuildCharacterClassTokenSummaries(
        cls,
        sorted,
        info->GetSortedVocabLCPWithPrevious(),
        info->GetAsciiStringSafeBitset(),
        &info->GetFirstByteTokenCounts()
    );
    ASSERT_EQ(after.size(), before.size()) << trial;
    for (size_t i = 0; i < before.size(); ++i) {
      ASSERT_EQ(after[i].sorted_vocab_index, before[i].sorted_vocab_index) << trial;
      ASSERT_EQ(after[i].locally_consumed_characters, before[i].locally_consumed_characters)
          << trial;
      ASSERT_EQ(after[i].consumed_whole_token, before[i].consumed_whole_token) << trial;
    }
  }
}
TEST(AsciiSummaryFilter, SmallVocabularyAndAsciiBoundariesMatchOracle) {
  std::vector<std::pair<int32_t, std::string>> vocab = {
      {0, ""},
      {1, std::string("\0", 1)},
      {2, "a!"},
      {3, "a!x"},
      {4, "b"},
      {5, "q!"},
      {6, "q!x"},
      {7, "q!x"},
      {8, "qa"},
      {9, "z)"},
      {10, std::string("\x7f", 1)},
      {11, std::string("\x80", 1)}
  };
  std::vector<int32_t> lcp(vocab.size());
  for (size_t i = 1; i < vocab.size(); ++i) {
    while (size_t(lcp[i]) < std::min(vocab[i - 1].second.size(), vocab[i].second.size()) &&
           vocab[i - 1].second[lcp[i]] == vocab[i].second[lcp[i]])
      ++lcp[i];
  }
  DynamicBitset safe(vocab.size());
  std::vector<int32_t> cls = {0, 'q', 'q', 127, 127};
  std::array<int32_t, 257> counts{};
  for (const auto& t : vocab) ++counts[t.second.empty() ? 256 : static_cast<uint8_t>(t.second[0])];
  auto result = BuildCharacterClassTokenSummaries(cls, vocab, lcp, safe, &counts);
  auto old = ReferenceAsciiSummaries(cls, vocab);
  ASSERT_EQ(result.size(), old.size());
  EXPECT_LE(result.capacity(), vocab.size());
  for (size_t i = 0; i < old.size(); ++i) {
    EXPECT_EQ(result[i].sorted_vocab_index, old[i].sorted_vocab_index);
    EXPECT_EQ(result[i].locally_consumed_characters, old[i].locally_consumed_characters);
    EXPECT_EQ(result[i].consumed_whole_token, old[i].consumed_whole_token);
  }
}
static std::vector<int32_t> GetMask(GrammarMatcher& m, int n) {
  int64_t sh[] = {1, GetBitmaskSize(n)};
  std::vector<int32_t> b(sh[1]);
  DLTensor t{};
  t.data = b.data();
  t.device = {kDLCPU, 0};
  t.ndim = 2;
  t.dtype = GetBitmaskDLType();
  t.shape = sh;
  m.FillNextTokenBitmask(&t);
  return b;
}
TEST(AsciiSummaryFilter, PublicMasksEqualEagerAndTokenAcceptance) {
  std::vector<std::string> v;
  for (int i = 0; i < 256; ++i) v.push_back(std::string(1, char(i)));
  for (auto s : {"ab", "ab)", "qa!", "qz", "12", "12>", "_a", "中文", "\xe4\xb8"}) v.push_back(s);
  TokenizerInfo info(v);
  for (auto cls :
       {"[q-z]", "[abc]", "[a-z0-9_]", "[\\x00-\\x7f]", "[\\t\\n ]", "[]", "[^a-z]", "[中-文]"})
    for (bool plus : {false, true}) {
      std::string src = std::string("root ::= \"(\" r \")\" | \"<\" r \">\"\nr ::= ") + cls +
                        (plus ? std::string(" | ") + cls + " r" : "");
      GrammarCompiler ec(info, 1, false), dc(info, 1, true, 6000, true);
      auto e = ec.CompileGrammar(src), d = dc.CompileGrammar(src);
      GrammarMatcher em(e), dm(d);
      ASSERT_TRUE(em.AcceptString("("));
      ASSERT_TRUE(dm.AcceptString("("));
      auto expected = GetMask(em, v.size()), actual = GetMask(dm, v.size());
      ASSERT_EQ(actual, expected) << src;
      for (int i = 0; i < (int)v.size(); ++i) {
        auto fork = dm.Fork();
        EXPECT_EQ(fork.AcceptToken(i), bool(actual[i / 32] & (1u << (i % 32))))
            << src << " token " << i;
      }
    }
}
}  // namespace xgrammar
namespace xgrammar {
TEST(AsciiSummaryFilter, CountsSurviveSerializationAndSparseRoutingAvoidsFullReservation) {
  std::vector<std::string> vocab(10000, "abc");
  vocab.insert(vocab.end(), {"q", "q!", "z", std::string("\x80", 1), "", "<stop>"});
  TokenizerInfo info(
      vocab, VocabType::RAW, std::nullopt, std::vector<int32_t>{int32_t(vocab.size() - 1)}
  );
  auto decoded = TokenizerInfo::DeserializeJSON(info.SerializeJSON());
  ASSERT_TRUE(std::holds_alternative<TokenizerInfo>(decoded));
  for (const auto& ti : {info, std::get<TokenizerInfo>(decoded)}) {
    std::array<int32_t, 257> expected{};
    for (const auto& t : ti.GetSortedDecodedVocab())
      ++expected[t.second.empty() ? 256 : static_cast<uint8_t>(t.second[0])];
    EXPECT_EQ(ti->GetFirstByteTokenCounts(), expected);
    auto result = BuildCharacterClassTokenSummaries(
        std::vector<int32_t>{0, 'q', 'z'},
        ti.GetSortedDecodedVocab(),
        ti->GetSortedVocabLCPWithPrevious(),
        ti->GetAsciiStringSafeBitset(),
        &ti->GetFirstByteTokenCounts()
    );
    EXPECT_EQ(result.size(), 3u);
    EXPECT_LT(result.capacity(), 10u);
  }
}
}  // namespace xgrammar
