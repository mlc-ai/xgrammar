#include <gtest/gtest.h>
#include <xgrammar/xgrammar.h>

namespace xgrammar {
namespace {

// These test vocabularies each fit in one mask word.
uint32_t NextMask(GrammarMatcher& matcher) {
  int32_t word = 0;
  int64_t shape[] = {1};
  DLTensor tensor{&word, {kDLCPU, 0}, 1, GetBitmaskDLType(), shape, nullptr, 0};
  matcher.FillNextTokenBitmask(&tensor);
  return static_cast<uint32_t>(word);
}

void ExpectMaskMatchesAccept(
    GrammarMatcher& matcher, const GrammarMatcher& reference, int vocab_size
) {
  uint32_t mask = NextMask(matcher);
  for (int id = 0; id < vocab_size; ++id) {
    EXPECT_EQ(bool(mask & (1u << id)), reference.Fork().AcceptToken(id)) << "token id " << id;
  }
  EXPECT_EQ(matcher.GetCaptures(false), reference.GetCaptures(false));
  EXPECT_EQ(matcher.IsCompleted(), reference.IsCompleted());
}

TEST(OverrideStopTokens, AcceptedSetIncludesOnlyLegalToken) {
  TokenizerInfo info({"a", "~", "b", "c"}, VocabType::RAW, std::nullopt, std::vector<int>{0});
  GrammarMatcher matcher(
      GrammarCompiler(info).CompileGrammar(R"(root ::= "a")"), std::vector<int>{1}
  );
  EXPECT_EQ(NextMask(matcher), 1u);
  EXPECT_TRUE(matcher.AcceptToken(0));
  EXPECT_TRUE(matcher.IsCompleted());
}

TEST(OverrideStopTokens, RejectedSetClassifiesFormerStop) {
  TokenizerInfo info(
      {"a", "~", "b", "c", "d", "e", "f", "g"}, VocabType::RAW, std::nullopt, std::vector<int>{0}
  );
  GrammarCompiler compiler(info);
  for (bool allows_a : {false, true}) {
    auto compiled = compiler.CompileGrammar(allows_a ? "root ::= [a-z]+" : "root ::= [b-z]+");
    GrammarMatcher matcher(compiled, std::vector<int>{1});
    EXPECT_EQ(bool(NextMask(matcher) & 1u), allows_a);
    EXPECT_EQ(matcher.AcceptToken(0), allows_a);
  }
}

TEST(OverrideStopTokens, AtomicAndMidTokenEdgesPreserveCapturesAndRollback) {
  TokenizerInfo info(
      {"px", "~", "py", "!", "", "p"}, VocabType::RAW, std::nullopt, std::vector<int>{0, 2, 4}
  );
  auto compiled = GrammarCompiler(info).CompileGrammar(
      "root ::= item \"p\" ExcludeToken(0) \"!\"\nitem[capture=\"item\"] ::= Token(0)"
  );
  GrammarMatcher matcher(compiled, std::vector<int>{1});
  auto reference = matcher.Fork();
  // ID 4 matches zero bytes, ID 0 matches atomically, and ID 2 crosses the exclude edge.
  for (int id : {4, 0, 2, 3, 1}) {
    SCOPED_TRACE(id);
    ExpectMaskMatchesAccept(matcher, reference, info.GetVocabSize());
    ASSERT_TRUE(reference.AcceptToken(id));
    ASSERT_TRUE(matcher.AcceptToken(id));
  }
  EXPECT_TRUE(matcher.IsTerminated());
  EXPECT_EQ(
      matcher.GetCaptures(), (std::vector<std::pair<std::string, std::string>>{{"item", "px"}})
  );
  matcher.Rollback(5);
  reference.Rollback(5);
  ExpectMaskMatchesAccept(matcher, reference, info.GetVocabSize());
  ASSERT_TRUE(matcher.AcceptToken(0));
  ASSERT_TRUE(matcher.AcceptToken(2));
  ASSERT_TRUE(matcher.AcceptToken(3));
  EXPECT_TRUE(matcher.IsCompleted());
}

TEST(OverrideStopTokens, TokenBudgetSkipsExpiredStates) {
  TokenizerInfo info({"a", "~", "b", "!"}, VocabType::RAW, std::nullopt, std::vector<int>{0});
  auto compiled =
      GrammarCompiler(info).CompileGrammar("root ::= body \"!\"\nbody[max_tokens=1] ::= [a-z]*");
  GrammarMatcher matcher(compiled, std::vector<int>{1});
  EXPECT_TRUE(NextMask(matcher) & 1u);
  ASSERT_TRUE(matcher.AcceptToken(2));
  EXPECT_FALSE(NextMask(matcher) & 1u);
  EXPECT_FALSE(matcher.AcceptToken(0));
  ASSERT_TRUE(matcher.AcceptToken(3));
  EXPECT_TRUE(matcher.IsCompleted());
}

TEST(OverrideStopTokens, CharacterBudgetClosesInsideFormerStop) {
  TokenizerInfo info(
      {"aa!", "~", "aaa", "<|tail|>", "a", "!", ""},
      VocabType::RAW,
      std::nullopt,
      std::vector<int>{0, 2, 3, 6}
  );
  auto compiled = GrammarCompiler(info).CompileLark(
      "start: body \"!\" <|tail|>\nbody[max_chars=2, suffix=\">\", capture]: /[a-z]+/"
  );
  GrammarMatcher matcher(compiled, std::vector<int>{1});
  auto reference = matcher.Fork();
  for (int id : {0, 3}) {
    SCOPED_TRACE(id);
    ExpectMaskMatchesAccept(matcher, reference, info.GetVocabSize());
    ASSERT_TRUE(reference.AcceptToken(id));
    ASSERT_TRUE(matcher.AcceptToken(id));
  }
  EXPECT_TRUE(matcher.IsCompleted());
  EXPECT_EQ(matcher.GetCaptures(false), reference.GetCaptures(false));
}

}  // namespace
}  // namespace xgrammar
