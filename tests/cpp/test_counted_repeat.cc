/*!
 *  Copyright (c) 2026 by Contributors
 * \file tests/cpp/test_counted_repeat.cc
 * \brief Regression tests for counted repetitions with large bounds ({n}, {m,n} and {0,n} with
 *        n > 128). The tests only use public APIs (GrammarCompiler, GrammarMatcher and token
 *        bitmasks), so they do not depend on how counted repeats are represented internally.
 */

#include <gtest/gtest.h>
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xgrammar {
namespace {

TokenizerInfo SmallTokenizer() {
  std::vector<std::string> vocab;
  for (int ch = 32; ch < 127; ++ch) {
    vocab.emplace_back(1, static_cast<char>(ch));
  }
  vocab.emplace_back("<eos>");
  return TokenizerInfo(
      vocab,
      VocabType::RAW,
      std::nullopt,
      std::vector<int32_t>{static_cast<int32_t>(vocab.size() - 1)}
  );
}

bool AcceptsComplete(const CompiledGrammar& grammar, const std::string& input) {
  GrammarMatcher matcher(grammar, std::nullopt, true);
  return matcher.AcceptString(input) && matcher.IsTerminated();
}

std::string Repeat(const std::string& value, int count) {
  std::string result;
  for (int i = 0; i < count; ++i) {
    result += value;
  }
  return result;
}

std::vector<int32_t> AllowedTokens(GrammarMatcher* matcher, int vocab_size) {
  int64_t shape[] = {1, GetBitmaskSize(vocab_size)};
  std::vector<int32_t> storage(shape[1], 0);
  DLTensor tensor{};
  tensor.data = storage.data();
  tensor.device = {kDLCPU, 0};
  tensor.ndim = 2;
  tensor.dtype = GetBitmaskDLType();
  tensor.shape = shape;
  matcher->FillNextTokenBitmask(&tensor);
  std::vector<int32_t> allowed;
  for (int32_t id = 0; id < vocab_size; ++id) {
    if ((static_cast<uint32_t>(storage[id / 32]) >> (id % 32)) & 1U) {
      allowed.push_back(id);
    }
  }
  return allowed;
}

bool Contains(const std::vector<int32_t>& ids, int32_t id) {
  return std::find(ids.begin(), ids.end(), id) != ids.end();
}

// Token id of a printable ASCII character in SmallTokenizer().
int32_t CharToken(char ch) { return static_cast<int32_t>(ch) - 32; }

TEST(XGrammarCountedRepeatTest, LiteralAndNonterminalTailBounds) {
  for (bool cache_enabled : {false, true}) {
    GrammarCompiler compiler(SmallTokenizer(), 1, cache_enabled);
    for (int count : {2, 128, 129, 255, 512}) {
      SCOPED_TRACE(count);
      SCOPED_TRACE(cache_enabled);
      for (const auto& body :
           {std::string("\",\" \"0\""), std::string("\",\" tail"), std::string("tail \",\"")}) {
        SCOPED_TRACE(body);
        auto compiled = compiler.CompileGrammar(
            "root ::= (" + body + "){" + std::to_string(count) + "}\ntail ::= \"0\"\n"
        );
        const std::string atom = body.front() == 't' ? "0," : ",0";
        EXPECT_TRUE(AcceptsComplete(compiled, Repeat(atom, count)));
        EXPECT_FALSE(AcceptsComplete(compiled, Repeat(atom, count - 1)));
        EXPECT_FALSE(AcceptsComplete(compiled, Repeat(atom, count + 1)));
      }
    }
  }
}

TEST(XGrammarCountedRepeatTest, RangeAndNullableTail) {
  for (bool cache_enabled : {false, true}) {
    GrammarCompiler compiler(SmallTokenizer(), 1, cache_enabled);
    auto range = compiler.CompileGrammar("root ::= (\",\" tail){129,131}\ntail ::= \"0\"\n");
    for (int count : {0, 127, 128, 129, 130, 131, 132, 512}) {
      SCOPED_TRACE(count);
      EXPECT_EQ(AcceptsComplete(range, Repeat(",0", count)), count >= 129 && count <= 131);
    }
    auto nullable = compiler.CompileGrammar("root ::= (\",\" tail){129}\ntail ::= \"\" | \"0\"\n");
    for (int count : {128, 129, 130}) {
      SCOPED_TRACE(count);
      EXPECT_EQ(AcceptsComplete(nullable, Repeat(",0", count)), count == 129);
      EXPECT_EQ(AcceptsComplete(nullable, Repeat(",", count)), count == 129);
    }
    auto maximum = compiler.CompileGrammar("root ::= (\",\" tail){0,512}\ntail ::= \"0\"\n");
    for (int count : {0, 1, 127, 128, 129, 511, 512, 513, 1739}) {
      SCOPED_TRACE(count);
      EXPECT_EQ(AcceptsComplete(maximum, Repeat(",0", count)), count <= 512);
    }
  }
}

TEST(XGrammarCountedRepeatTest, NestedTailAndOrdinaryCaller) {
  GrammarCompiler compiler(SmallTokenizer(), 1, false);
  auto nested = compiler.CompileGrammar(
      "root ::= \"x\" middle \"|\" (\"a\" middle){129}\n"
      "middle ::= \"(\" tail\n"
      "tail ::= \"b\" | \"bc\"\n"
  );
  EXPECT_TRUE(AcceptsComplete(nested, "x(b|" + Repeat("a(b", 129)));
  EXPECT_TRUE(AcceptsComplete(nested, "x(bc|" + Repeat("a(bc", 129)));
  EXPECT_FALSE(AcceptsComplete(nested, "x(b|" + Repeat("a(b", 128)));
  EXPECT_FALSE(AcceptsComplete(nested, "x(b|" + Repeat("a(b", 130)));
}

TEST(XGrammarCountedRepeatTest, ContextFreeTailBounds) {
  for (bool cache_enabled : {false, true}) {
    GrammarCompiler compiler(SmallTokenizer(), 1, cache_enabled);
    auto compiled = compiler.CompileGrammar(
        "root ::= (\",\" tail){129}\n"
        "tail ::= \"0\" | \"(\" tail \")\"\n"
    );
    for (const auto& atom : {std::string(",0"), std::string(",((0))")}) {
      EXPECT_TRUE(AcceptsComplete(compiled, Repeat(atom, 129)));
      EXPECT_FALSE(AcceptsComplete(compiled, Repeat(atom, 128)));
      EXPECT_FALSE(AcceptsComplete(compiled, Repeat(atom, 130)));
    }
  }
}

TEST(XGrammarCountedRepeatTest, SimultaneousOrdinaryAndCountedParents) {
  // `unit` is referenced both directly and as the body of a counted repeat.
  GrammarCompiler compiler(SmallTokenizer(), 1, false);
  auto compiled = compiler.CompileGrammar(
      "root ::= \"x\" repeated \"!\" | \"x\" unit \"?\"\n"
      "repeated ::= unit{129}\n"
      "unit ::= \",\" tail\n"
      "tail ::= \"0\"\n"
  );
  EXPECT_TRUE(AcceptsComplete(compiled, "x" + Repeat(",0", 129) + "!"));
  EXPECT_TRUE(AcceptsComplete(compiled, "x,0?"));
  EXPECT_FALSE(AcceptsComplete(compiled, "x" + Repeat(",0", 128) + "!"));
  EXPECT_FALSE(AcceptsComplete(compiled, "x" + Repeat(",0", 130) + "!"));
  EXPECT_FALSE(AcceptsComplete(compiled, "x,0,0?"));
}

TEST(XGrammarCountedRepeatTest, FullyNullableBody) {
  GrammarCompiler compiler(SmallTokenizer(), 1, false);
  auto compiled =
      compiler.CompileGrammar("root ::= \"[\" (\"a\"? tail){129} \"]\"\ntail ::= \"\" | \"0\"\n");
  EXPECT_TRUE(AcceptsComplete(compiled, "[]"));
  for (const auto& atom : {std::string("a"), std::string("0"), std::string("a0")}) {
    EXPECT_TRUE(AcceptsComplete(compiled, "[" + Repeat(atom, 129) + "]"));
    EXPECT_FALSE(AcceptsComplete(compiled, "[" + Repeat(atom, 130) + "]"));
  }
}

TEST(XGrammarCountedRepeatTest, NestedCountedBodies) {
  GrammarCompiler compiler(SmallTokenizer(), 1, false);
  auto compiled = compiler.CompileGrammar(
      "root ::= \"[\" (\"a\" inner){129} \"]\"\n"
      "inner ::= \"(\" (\"b\" tail){129} \")\"\n"
      "tail ::= \"0\" | \"01\"\n"
  );
  const std::string atom = "a(" + Repeat("b0", 129) + ")";
  EXPECT_TRUE(AcceptsComplete(compiled, "[" + Repeat(atom, 129) + "]"));
  EXPECT_FALSE(AcceptsComplete(compiled, "[" + Repeat(atom, 128) + "]"));
  EXPECT_FALSE(AcceptsComplete(compiled, "[" + Repeat(atom, 130) + "]"));
  EXPECT_FALSE(AcceptsComplete(compiled, "[a(" + Repeat("b0", 128) + ")" + Repeat(atom, 128) + "]")
  );
}

TEST(XGrammarCountedRepeatTest, RollbackAndRejectedInputAreTransactional) {
  GrammarCompiler compiler(SmallTokenizer(), 1, false);
  auto compiled =
      compiler.CompileGrammar("root ::= \"[\" (\",\" tail){129} \"]\"\ntail ::= \"0\"\n");
  GrammarMatcher matcher(compiled, std::nullopt, true);
  ASSERT_TRUE(matcher.AcceptString("[" + Repeat(",0", 128)));
  ASSERT_TRUE(matcher.AcceptString(",0]"));
  ASSERT_TRUE(matcher.IsTerminated());
  matcher.Rollback(1);
  ASSERT_FALSE(matcher.IsTerminated());
  EXPECT_FALSE(matcher.AcceptString(",0,0]"));
  ASSERT_TRUE(matcher.AcceptString(",0]"));
  ASSERT_TRUE(matcher.IsTerminated());
  matcher.Rollback(1);
  ASSERT_TRUE(matcher.AcceptString(",0"));
  ASSERT_FALSE(matcher.IsTerminated());
  ASSERT_TRUE(matcher.AcceptString("]"));
  ASSERT_TRUE(matcher.IsTerminated());
  matcher.Reset();
  EXPECT_TRUE(matcher.AcceptString("[" + Repeat(",0", 129) + "]"));
  EXPECT_TRUE(matcher.IsTerminated());
}

TEST(XGrammarCountedRepeatTest, LargeJSONSchemaArrayBounds) {
  const int vocab_size = SmallTokenizer().GetVocabSize();
  for (bool cache_enabled : {false, true}) {
    GrammarCompiler compiler(SmallTokenizer(), 1, cache_enabled);
    for (bool exact : {false, true}) {
      const std::string minimum = exact ? "\"minItems\":512," : "";
      auto compiled = compiler.CompileJSONSchema(
          "{\"type\":\"object\",\"properties\":{\"values\":{\"type\":\"array\"," + minimum +
          "\"maxItems\":512,\"items\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":999999999}}},"
          "\"required\":[\"values\"],\"additionalProperties\":false}"
      );
      for (int count : {0, 1, 127, 128, 129, 511, 512, 513, 1739}) {
        SCOPED_TRACE(count);
        const auto values = count == 0 ? "" : "0" + Repeat(",0", count - 1);
        const auto input = "{\"values\":[" + values + "]}";
        EXPECT_EQ(AcceptsComplete(compiled, input), exact ? count == 512 : count <= 512);
      }
      GrammarMatcher matcher(compiled);
      ASSERT_TRUE(matcher.AcceptString("{\"values\":[0" + Repeat(",0", 510)));
      auto allowed = AllowedTokens(&matcher, vocab_size);
      EXPECT_TRUE(Contains(allowed, CharToken(',')));
      EXPECT_EQ(Contains(allowed, CharToken(']')), !exact);
      ASSERT_TRUE(matcher.AcceptString(",0"));
      allowed = AllowedTokens(&matcher, vocab_size);
      EXPECT_FALSE(Contains(allowed, CharToken(',')));
      EXPECT_TRUE(Contains(allowed, CharToken(']')));
      EXPECT_FALSE(matcher.AcceptString(","));
      EXPECT_TRUE(matcher.AcceptString("]}"));
    }
  }
}

TEST(XGrammarCountedRepeatTest, TokenBitmaskAtRepeatBounds) {
  const auto tokenizer = SmallTokenizer();
  const int vocab_size = tokenizer.GetVocabSize();
  const int32_t eos = vocab_size - 1;
  const std::vector<int32_t> only_separator = {CharToken(',')};
  const std::vector<int32_t> only_close = {CharToken(']')};
  const std::vector<int32_t> separator_or_close = {CharToken(','), CharToken(']')};
  for (bool cache_enabled : {false, true}) {
    SCOPED_TRACE(cache_enabled);
    GrammarCompiler compiler(tokenizer, 1, cache_enabled);
    struct Case {
      std::string repeat;
      int min;
      int max;
    };
    for (const auto& c :
         {Case{"{129}", 129, 129},
          Case{"{129,131}", 129, 131},
          Case{"{0,512}", 0, 512},
          Case{"{512}", 512, 512}}) {
      SCOPED_TRACE(c.repeat);
      auto compiled = compiler.CompileGrammar(
          "root ::= \"[\" (\",\" tail)" + c.repeat + " \"]\"\ntail ::= \"0\"\n"
      );
      GrammarMatcher matcher(compiled);
      ASSERT_TRUE(matcher.AcceptString("["));
      for (int count = 0; count <= c.max; ++count) {
        if (count == 0 || count >= c.min - 1) {
          SCOPED_TRACE(count);
          const auto allowed = AllowedTokens(&matcher, vocab_size);
          if (count < c.min) {
            EXPECT_EQ(allowed, only_separator);
          } else if (count < c.max) {
            EXPECT_EQ(allowed, separator_or_close);
          } else {
            // After the max-th item only the closing bracket is allowed.
            EXPECT_EQ(allowed, only_close);
          }
        }
        if (count < c.max) {
          ASSERT_TRUE(matcher.AcceptString(",0"));
        }
      }
      EXPECT_FALSE(matcher.AcceptToken(CharToken(',')));
      ASSERT_TRUE(matcher.AcceptToken(CharToken(']')));
      EXPECT_EQ(AllowedTokens(&matcher, vocab_size), std::vector<int32_t>{eos});
      ASSERT_TRUE(matcher.AcceptToken(eos));
      EXPECT_TRUE(matcher.IsTerminated());
    }
  }
}

TokenizerInfo MultiCharTokenizer() {
  // Several tokens span the boundary between two repeat iterations (",0,", "0,", ",0,0") or
  // between the last iteration and the closing bracket ("0]", ",0]").
  return TokenizerInfo(
      {"[", "]", ",", "0", ",0", "0,", ",0,", ",0]", "0]", ",0,0", "<eos>"},
      VocabType::RAW,
      std::nullopt,
      std::vector<int32_t>{10}
  );
}

enum MultiCharToken : int32_t {
  kOpen = 0,
  kClose = 1,
  kComma = 2,
  kZero = 3,
  kCommaZero = 4,
  kZeroComma = 5,
  kCommaZeroComma = 6,
  kCommaZeroClose = 7,
  kZeroClose = 8,
  kCommaZeroCommaZero = 9,
  kEos = 10,
};

TEST(XGrammarCountedRepeatTest, MultiCharacterTokensAcrossIterationBoundaries) {
  const auto tokenizer = MultiCharTokenizer();
  const int vocab_size = tokenizer.GetVocabSize();
  GrammarCompiler compiler(tokenizer, 1, false);
  for (int count : {129, 512}) {
    SCOPED_TRACE(count);
    for (bool exact : {true, false}) {
      SCOPED_TRACE(exact);
      const std::string bound =
          exact ? "{" + std::to_string(count) + "}" : "{0," + std::to_string(count) + "}";
      auto compiled = compiler.CompileGrammar(
          "root ::= \"[\" (\",\" tail)" + bound + " \"]\"\ntail ::= \"0\"\n"
      );

      // "[" "," ("0,")*(count-1) "0]": every "0," token closes one iteration and opens the next.
      {
        GrammarMatcher matcher(compiled);
        ASSERT_TRUE(matcher.AcceptToken(kOpen));
        ASSERT_TRUE(matcher.AcceptToken(kComma));
        for (int i = 0; i < count - 1; ++i) {
          ASSERT_TRUE(matcher.AcceptToken(kZeroComma));
        }
        // The last item is open: "0" and "0]" may end it, "0," would start item count + 1.
        const auto allowed = AllowedTokens(&matcher, vocab_size);
        EXPECT_TRUE(Contains(allowed, kZero));
        EXPECT_TRUE(Contains(allowed, kZeroClose));
        EXPECT_FALSE(Contains(allowed, kZeroComma));
        EXPECT_FALSE(matcher.AcceptToken(kZeroComma));
        ASSERT_TRUE(matcher.AcceptToken(kZeroClose));
        ASSERT_TRUE(matcher.AcceptToken(kEos));
        EXPECT_TRUE(matcher.IsTerminated());
      }

      // "[" (",0,0")*(count/2) [",0"] then probe the mask after the max-th item.
      {
        GrammarMatcher matcher(compiled);
        ASSERT_TRUE(matcher.AcceptToken(kOpen));
        for (int i = 0; i < count / 2; ++i) {
          ASSERT_TRUE(matcher.AcceptToken(kCommaZeroCommaZero));
        }
        if (count % 2 == 1) {
          ASSERT_TRUE(matcher.AcceptToken(kCommaZero));
        }
        EXPECT_EQ(AllowedTokens(&matcher, vocab_size), std::vector<int32_t>{kClose});
        for (int32_t token :
             {kComma, kCommaZero, kCommaZeroComma, kCommaZeroClose, kCommaZeroCommaZero}) {
          EXPECT_FALSE(matcher.AcceptToken(token));
        }
        ASSERT_TRUE(matcher.AcceptToken(kClose));
        ASSERT_TRUE(matcher.AcceptToken(kEos));
        EXPECT_TRUE(matcher.IsTerminated());
      }

      // "[" (",0")*(count-1) ",0]" ends the last iteration and the array in one token; one more
      // item is rejected, and with an exact bound so is one item fewer.
      {
        GrammarMatcher matcher(compiled);
        ASSERT_TRUE(matcher.AcceptToken(kOpen));
        for (int i = 0; i < count - 2; ++i) {
          ASSERT_TRUE(matcher.AcceptToken(kCommaZero));
        }
        // count - 2 items so far: ",0,0" reaches exactly count items, and ",0]" (count - 1
        // items) is allowed only without an exact lower bound.
        auto allowed = AllowedTokens(&matcher, vocab_size);
        EXPECT_TRUE(Contains(allowed, kCommaZeroComma));
        EXPECT_TRUE(Contains(allowed, kCommaZeroCommaZero));
        EXPECT_EQ(Contains(allowed, kCommaZeroClose), !exact);
        ASSERT_TRUE(matcher.AcceptToken(kCommaZero));
        allowed = AllowedTokens(&matcher, vocab_size);
        EXPECT_TRUE(Contains(allowed, kCommaZeroClose));
        EXPECT_FALSE(Contains(allowed, kCommaZeroComma));
        EXPECT_FALSE(Contains(allowed, kCommaZeroCommaZero));
        EXPECT_EQ(Contains(allowed, kClose), !exact);
        ASSERT_TRUE(matcher.AcceptToken(kCommaZeroClose));
        ASSERT_TRUE(matcher.AcceptToken(kEos));
        EXPECT_TRUE(matcher.IsTerminated());
      }
    }
  }
}

}  // namespace
}  // namespace xgrammar
