/**
 * \file tests/cpp/test_fsm_builder.cc
 * \brief Test FSM builders: regex, trie, etc.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <vector>

#include "fsm.h"
#include "fsm_builder.h"
#include "grammar_builder.h"
#include "grammar_functor.h"
#include "xgrammar/grammar.h"

using namespace xgrammar;

TEST(XGrammarFSMBuilderTest, TestTrieFSMBuilder) {
  TrieFSMBuilder trie_builder;
  std::vector<std::string> patterns = {"hello", "hi", "哈哈", "哈", "hili", "good"};
  auto fsm_result = trie_builder.Build(patterns, {});
  EXPECT_TRUE(fsm_result.has_value());
  auto fsm = std::move(fsm_result).value();

  // Test1: The printed result of FSM

  // Test2: The printed result of CompactFSM
  CompactFSMWithStartEnd compact_fsm(fsm.GetFsm().ToCompact(), fsm.GetStart(), fsm.GetEnds());

  // Test3: Walk through the FSM
  int state = fsm.GetStart();
  EXPECT_EQ(state, 0);

  // Test "hello"
  state = fsm.GetStart();
  EXPECT_EQ(fsm.GetFsm().GetNextState(state, 'h'), 1);
  EXPECT_EQ(fsm.GetFsm().GetNextState(1, 'e'), 2);
  EXPECT_EQ(fsm.GetFsm().GetNextState(2, 'l'), 3);
  EXPECT_EQ(fsm.GetFsm().GetNextState(3, 'l'), 4);
  EXPECT_EQ(fsm.GetFsm().GetNextState(4, 'o'), 5);
  EXPECT_TRUE(fsm.IsEndState(5));

  // Test "hil"
  state = fsm.GetStart();
  EXPECT_EQ(fsm.GetFsm().GetNextState(state, 'h'), 1);
  EXPECT_EQ(fsm.GetFsm().GetNextState(1, 'i'), 6);
  EXPECT_EQ(fsm.GetFsm().GetNextState(6, 'l'), 13);
  EXPECT_FALSE(fsm.IsEndState(13));

  // Test walk failure
  state = fsm.GetStart();
  EXPECT_EQ(fsm.GetFsm().GetNextState(state, 'g'), 15);
  EXPECT_EQ(fsm.GetFsm().GetNextState(15, 'o'), 16);
  EXPECT_EQ(fsm.GetFsm().GetNextState(16, 'e'), -1);
}

TEST(XGrammarFSMBuilderTest, TestTrieExcludedSuffixes) {
  // Following a longer pattern must not hide an excluded suffix at an explicit
  // trie node, including suffixes inherited through multiple failure links.
  const std::vector<std::vector<std::string>> excluded_sets = {
      {"b", "abx"}, {"abx", "b"}, {"b", "abx", "xabxx"}, {"ab", "ab", "abx"}
  };
  for (const auto& excludes : excluded_sets) {
    auto result = TrieFSMBuilder::Build({}, excludes, nullptr, true, true);
    ASSERT_TRUE(result.has_value());
    const auto& fsm = result->GetFsm();
    // Compare the byte FSM against an independent substring predicate for every
    // string up to length five, rather than depending on generated state numbers.
    std::vector<std::string> inputs = {""};
    for (int length = 0; length <= 5; ++length) {
      std::vector<std::string> next;
      for (const auto& input : inputs) {
        bool expected = true;
        for (const auto& excluded : excludes) {
          expected = expected && input.find(excluded) == std::string::npos;
        }
        int state = result->GetStart();
        for (uint8_t byte : input) {
          state = fsm.GetNextState(state, byte);
          if (state == FSM::kNoNextState) break;
        }
        EXPECT_EQ(state != FSM::kNoNextState, expected) << input;
        if (length < 5) {
          for (char byte : {'a', 'b', 'x'}) next.push_back(input + byte);
        }
      }
      inputs = std::move(next);
    }
  }
}

TEST(XGrammarFSMBuilderTest, TestTagDispatchFSMBuilder1) {
  // Case 1. loop_after_dispatch = true
  Grammar::Impl::TagDispatch tag_dispatch = {
      /* tag_rule_pairs = */ {{"hel", 1}, {"hi", 2}, {"哈", 3}},
      /* loop_after_dispatch = */ true,
      /* excludes = */ {}
  };
  auto fsm_result = GrammarFSMBuilder::TagDispatch(tag_dispatch);
  EXPECT_TRUE(fsm_result.has_value());
  auto fsm = std::move(fsm_result).value();
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed = R"(FSM(num_states=8, start=0, end=[0, 1, 2, 5, 6], edges=[
0: [[\0-g]->0, 'h'->1, [i-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
1: [[\0-d]->0, 'e'->2, [f-g]->0, 'h'->1, 'i'->4, [j-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
2: [[\0-g]->0, 'h'->1, [i-k]->0, 'l'->3, [m-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
3: [Rule(1)->0]
4: [Rule(2)->0]
5: [[\0-g]->0, 'h'->1, [i-\x92]->0, '\x93'->6, [\x94-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
6: [[\0-g]->0, 'h'->1, [i-\x87]->0, '\x88'->7, [\x89-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
7: [Rule(3)->0]
]))";

  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestTagDispatchFSMBuilder2) {
  // Case 2. loop_after_dispatch = false
  Grammar::Impl::TagDispatch tag_dispatch = {
      /* tag_rule_pairs = */ {{"hel", 1}, {"hi", 2}, {"哈", 3}},
      /* loop_after_dispatch = */ false,
      /* excludes = */ {}
  };
  auto fsm_result = GrammarFSMBuilder::TagDispatch(tag_dispatch);
  EXPECT_TRUE(fsm_result.has_value());
  auto fsm = std::move(fsm_result).value();
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed =
      R"(FSM(num_states=11, start=0, end=[0, 1, 2, 5, 6, 8, 9, 10], edges=[
0: [[\0-g]->0, 'h'->1, [i-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
1: [[\0-d]->0, 'e'->2, [f-g]->0, 'h'->1, 'i'->4, [j-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
2: [[\0-g]->0, 'h'->1, [i-k]->0, 'l'->3, [m-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
3: [Rule(1)->8]
4: [Rule(2)->9]
5: [[\0-g]->0, 'h'->1, [i-\x92]->0, '\x93'->6, [\x94-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
6: [[\0-g]->0, 'h'->1, [i-\x87]->0, '\x88'->7, [\x89-\xe4]->0, '\xe5'->5, [\xe6-\xff]->0]
7: [Rule(3)->10]
8: []
9: []
10: []
]))";

  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestTagDispatchFSMBuilder3) {
  // Case 3. string excludes are compiled into the trie
  Grammar::Impl::TagDispatch tag_dispatch = {
      /* tag_rule_pairs = */ {{"hel", 1}, {"hi", 2}, {"哈", 3}},
      /* loop_after_dispatch = */ true,
      /* excludes = */ {"hos", "eos"}
  };
  auto fsm_result = GrammarFSMBuilder::TagDispatch(tag_dispatch);
  EXPECT_TRUE(fsm_result.has_value());
  auto fsm = std::move(fsm_result).value();
  auto fsm_printed = fsm.ToString();
  EXPECT_NE(fsm_printed.find("Rule(1)->0"), std::string::npos);
  EXPECT_NE(fsm_printed.find("Rule(2)->0"), std::string::npos);
  EXPECT_NE(fsm_printed.find("Rule(3)->0"), std::string::npos);
}

TEST(XGrammarFSMBuilderTest, TestTokenTagDispatchFSMBuilder) {
  Grammar::Impl::TokenTagDispatch ttd = {
      /* trigger_rule_pairs = */ {{3, 1}, {5, 2}},
      /* loop_after_dispatch = */ false,
      /* excludes = */ {7}
  };
  auto fsm_result = GrammarFSMBuilder::TokenTagDispatch(ttd);
  EXPECT_TRUE(fsm_result.has_value());
  auto fsm = std::move(fsm_result).value();
  auto fsm_printed = fsm.ToString();
  EXPECT_NE(fsm_printed.find("Token"), std::string::npos);
  EXPECT_NE(fsm_printed.find("ExcludeToken"), std::string::npos);
}
using GrammarExpr = Grammar::Impl::GrammarExpr;
using GrammarExprType = Grammar::Impl::GrammarExprType;

TEST(XGrammarFSMBuilderTest, TestByteStringFSMBuilder1) {
  int32_t byte_string[] = {'h', 'e', 'l', 'l', 'o'};
  GrammarExpr grammar_expr = {GrammarExprType::kByteString, byte_string, 5};
  auto fsm = GrammarFSMBuilder::ByteString(grammar_expr);
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed =
      R"(FSM(num_states=6, start=0, end=[5], edges=[
0: ['h'->1]
1: ['e'->2]
2: ['l'->3]
3: ['l'->4]
4: ['o'->5]
5: []
]))";
  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestByteStringFSMBuilder2) {
  std::string byte_string = "你好";
  std::vector<int32_t> byte_string_vec(byte_string.begin(), byte_string.end());
  GrammarExpr grammar_expr = {
      GrammarExprType::kByteString,
      byte_string_vec.data(),
      static_cast<int32_t>(byte_string_vec.size())
  };
  auto fsm = GrammarFSMBuilder::ByteString(grammar_expr);
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed =
      R"(FSM(num_states=7, start=0, end=[6], edges=[
0: ['\xe4'->1]
1: ['\xbd'->2]
2: ['\xa0'->3]
3: ['\xe5'->4]
4: ['\xa5'->5]
5: ['\xbd'->6]
6: []
]))";
  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestRuleRefFSMBuilder) {
  int32_t rule_ref = 1;
  GrammarExpr grammar_expr = {GrammarExprType::kRuleRef, &rule_ref, 1};
  auto fsm = GrammarFSMBuilder::RuleRef(grammar_expr);
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed =
      R"(FSM(num_states=2, start=0, end=[1], edges=[
0: [Rule(1)->1]
1: []
]))";
  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestCharacterClassFSMBuilder1) {
  std::vector<int32_t> datas = {0, 'a', 'z', 'A', 'Z'};
  GrammarExpr grammar_expr = {
      GrammarExprType::kCharacterClass, datas.data(), static_cast<int32_t>(datas.size())
  };
  auto fsm = GrammarFSMBuilder::CharacterClass(grammar_expr);
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed =
      R"(FSM(num_states=2, start=0, end=[1], edges=[
0: [[a-z]->1, [A-Z]->1]
1: []
]))";
  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestCharacterClassFSMBuilder2) {
  std::vector<int32_t> datas = {0, 'a', 'z', 'A', 'Z'};
  GrammarExpr grammar_expr = {
      GrammarExprType::kCharacterClassStar, datas.data(), static_cast<int32_t>(datas.size())
  };
  auto fsm = GrammarFSMBuilder::CharacterClass(grammar_expr);
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed =
      R"(FSM(num_states=1, start=0, end=[0], edges=[
0: [[a-z]->0, [A-Z]->0]
]))";
  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestCharacterClassFSMBuilder3) {
  std::vector<int32_t> datas = {1, 'a', 'z', 'A', 'Z'};
  GrammarExpr grammar_expr = {
      GrammarExprType::kCharacterClass, datas.data(), static_cast<int32_t>(datas.size())
  };
  auto fsm = GrammarFSMBuilder::CharacterClass(grammar_expr);
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed =
      R"(FSM(num_states=16, start=0, end=[1], edges=[
0: [[\0-@]->1, [[-`]->1, [{-\x7f]->1, [\xc2-\xdf]->2, '\xe0'->3, [\xe1-\xef]->5, '\xf0'->7, '\xf4'->10, [\xf1-\xf3]->13]
1: []
2: [[\x80-\xbf]->1]
3: [[\xa0-\xbf]->4]
4: [[\x80-\xbf]->1]
5: [[\x80-\xbf]->6]
6: [[\x80-\xbf]->1]
7: [[\x90-\xbf]->8]
8: [[\x80-\xbf]->9]
9: [[\x80-\xbf]->1]
10: [[\x80-\x8f]->11]
11: [[\x80-\xbf]->12]
12: [[\x80-\xbf]->1]
13: [[\x80-\xbf]->14]
14: [[\x80-\xbf]->15]
15: [[\x80-\xbf]->1]
]))";
  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestCharacterClassFSMBuilder4) {
  std::vector<int32_t> datas = {1, 'a', 'z', 'A', 'Z'};
  GrammarExpr grammar_expr = {
      GrammarExprType::kCharacterClassStar, datas.data(), static_cast<int32_t>(datas.size())
  };
  auto fsm = GrammarFSMBuilder::CharacterClass(grammar_expr);
  auto fsm_printed = fsm.ToString();
  std::string expected_fsm_printed =
      R"(FSM(num_states=15, start=0, end=[0], edges=[
0: [[\0-@]->0, [[-`]->0, [{-\x7f]->0, [\xc2-\xdf]->1, '\xe0'->2, [\xe1-\xef]->4, '\xf0'->6, '\xf4'->9, [\xf1-\xf3]->12]
1: [[\x80-\xbf]->0]
2: [[\xa0-\xbf]->3]
3: [[\x80-\xbf]->0]
4: [[\x80-\xbf]->5]
5: [[\x80-\xbf]->0]
6: [[\x90-\xbf]->7]
7: [[\x80-\xbf]->8]
8: [[\x80-\xbf]->0]
9: [[\x80-\x8f]->10]
10: [[\x80-\xbf]->11]
11: [[\x80-\xbf]->0]
12: [[\x80-\xbf]->13]
13: [[\x80-\xbf]->14]
14: [[\x80-\xbf]->0]
]))";
  EXPECT_EQ(fsm_printed, expected_fsm_printed);
}

TEST(XGrammarFSMBuilderTest, TestSequenceFSMBuilder) {
  std::string test_grammar = R"(
    root ::= rule1 rule2 rule3
    rule1 ::= "a" [a-z]* rule3
    rule2 ::= "c" [A-Z] rule3
    rule3 ::= "a" rule3
  )";
  auto grammar = Grammar::FromEBNF(test_grammar);
  std::string expected_fsm_root = R"(FSM(num_states=4, start=2, end=[3], edges=[
0: [Rule(2)->1]
1: [Rule(3)->3]
2: [Rule(1)->0]
3: []
]))";
  auto fsm_root_result = GrammarFSMBuilder::Choices(
      grammar->GetGrammarExpr(grammar->GetRootRule().body_expr_id), grammar
  );
  EXPECT_TRUE(fsm_root_result.has_value());
  EXPECT_EQ(fsm_root_result->ToString(), expected_fsm_root);

  auto fsm_rule1_result = GrammarFSMBuilder::Choices(
      grammar->GetGrammarExpr(grammar->GetRule(1).body_expr_id), grammar
  );
  std::string expected_fsm_rule1 = R"(FSM(num_states=3, start=1, end=[2], edges=[
0: [Rule(3)->2, [a-z]->0]
1: ['a'->0]
2: []
]))";

  EXPECT_TRUE(fsm_rule1_result.has_value());
  EXPECT_EQ(fsm_rule1_result->ToString(), expected_fsm_rule1);

  auto fsm_rule2_result = GrammarFSMBuilder::Choices(
      grammar->GetGrammarExpr(grammar->GetRule(2).body_expr_id), grammar
  );
  std::string expected_fsm_rule2 = R"(FSM(num_states=4, start=2, end=[3], edges=[
0: [[A-Z]->1]
1: [Rule(3)->3]
2: ['c'->0]
3: []
]))";

  EXPECT_TRUE(fsm_rule2_result.has_value());
  EXPECT_EQ(fsm_rule2_result->ToString(), expected_fsm_rule2);

  auto fsm_rule3_result = GrammarFSMBuilder::Choices(
      grammar->GetGrammarExpr(grammar->GetRule(3).body_expr_id), grammar
  );
  std::string expected_fsm_rule3 = R"(FSM(num_states=3, start=1, end=[2], edges=[
0: [Rule(3)->2]
1: ['a'->0]
2: []
]))";

  EXPECT_TRUE(fsm_rule3_result.has_value());
  EXPECT_EQ(fsm_rule3_result->ToString(), expected_fsm_rule3);
}

TEST(XGrammarFSMBuilderTest, TestChoicesFSMBuilder) {
  std::string test_grammar = R"(
      root ::= rule1 | rule2
      rule1 ::= "" | "hello" rule2
      rule2 ::= [a-z]* "A" | "B" rule2
  )";
  auto grammar = Grammar::FromEBNF(test_grammar);
  auto fsm_root_result = GrammarFSMBuilder::Choices(
      grammar->GetGrammarExpr(grammar->GetRootRule().body_expr_id), grammar
  );
  std::string expected_fsm_root = R"(FSM(num_states=3, start=0, end=[1, 2], edges=[
0: [Rule(1)->1, Rule(2)->2]
1: []
2: []
]))";

  EXPECT_TRUE(fsm_root_result.has_value());
  EXPECT_EQ(fsm_root_result->ToString(), expected_fsm_root);

  auto fsm_rule1_result = GrammarFSMBuilder::Choices(
      grammar->GetGrammarExpr(grammar->GetRule(1).body_expr_id), grammar
  );
  std::string expected_fsm_rule1 = R"(FSM(num_states=7, start=0, end=[0, 6], edges=[
0: ['h'->2]
1: [Rule(2)->6]
2: ['e'->3]
3: ['l'->4]
4: ['l'->5]
5: ['o'->1]
6: []
]))";

  EXPECT_TRUE(fsm_rule1_result.has_value());
  EXPECT_EQ(fsm_rule1_result->ToString(), expected_fsm_rule1);

  auto fsm_rule2_result = GrammarFSMBuilder::Choices(
      grammar->GetGrammarExpr(grammar->GetRule(2).body_expr_id), grammar
  );
  std::string expected_fsm_rule2 = R"(FSM(num_states=4, start=1, end=[0], edges=[
0: []
1: [Eps->2, 'B'->3]
2: ['A'->0, [a-z]->2]
3: [Rule(2)->0]
]))";

  EXPECT_TRUE(fsm_rule2_result.has_value());
  EXPECT_EQ(fsm_rule2_result->ToString(), expected_fsm_rule2);
}

TEST(XGrammarFSMBuilderTest, TestRegexBuildWithForbiddenChars) {
  // \S matches any non-whitespace byte. With the JSON forbidden characters removed, the
  // quote and the backslash must be rejected while other printable characters stay.
  const auto& forbidden = GrammarFSMBuilder::JSONStringForbiddenChars();
  auto fsm_wse = RegexFSMBuilder::BuildWithForbiddenChars("\\S+", forbidden).Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("abc"));
  EXPECT_TRUE(fsm_wse.AcceptString("a!~z"));
  EXPECT_FALSE(fsm_wse.AcceptString("a\"b"));
  EXPECT_FALSE(fsm_wse.AcceptString("a\\b"));
  EXPECT_FALSE(fsm_wse.AcceptString("a b"));

  // A positive class spanning the quote and the backslash is split around them.
  fsm_wse = RegexFSMBuilder::BuildWithForbiddenChars("[ -~]+", forbidden).Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("A z!"));
  EXPECT_FALSE(fsm_wse.AcceptString("\""));
  EXPECT_FALSE(fsm_wse.AcceptString("\\"));

  // . matches any byte; the control characters must be rejected as well.
  fsm_wse = RegexFSMBuilder::BuildWithForbiddenChars(".", forbidden).Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("a"));
  EXPECT_FALSE(fsm_wse.AcceptString("\t"));
  EXPECT_FALSE(fsm_wse.AcceptString("\n"));
  EXPECT_FALSE(fsm_wse.AcceptString("\""));

  // Epsilon transitions are preserved: the pattern still accepts the empty string.
  fsm_wse = RegexFSMBuilder::BuildWithForbiddenChars("(ab)*", forbidden).Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString(""));
  EXPECT_TRUE(fsm_wse.AcceptString("abab"));
  EXPECT_FALSE(fsm_wse.AcceptString("a"));

  // A pattern that requires a forbidden character becomes the empty language.
  fsm_wse = RegexFSMBuilder::BuildWithForbiddenChars("a\"b", forbidden).Unwrap();
  EXPECT_FALSE(fsm_wse.AcceptString("a\"b"));
  EXPECT_FALSE(fsm_wse.AcceptString("ab"));
  EXPECT_FALSE(fsm_wse.AcceptString(""));

  // Multi-byte UTF-8 characters (bytes >= 0x80) are not affected by the JSON exclusion.
  fsm_wse = RegexFSMBuilder::BuildWithForbiddenChars(".+", forbidden).Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("你好"));
}

TEST(XGrammarFSMBuilderTest, TestRegexBuildWithForbiddenCharsPreservesRepeatAuxData) {
  const auto& forbidden = GrammarFSMBuilder::JSONStringForbiddenChars();
  GrammarBuilder builder;

  auto fsm_wse =
      RegexFSMBuilder::BuildWithForbiddenChars("[^\\n\\r]{1,129}", forbidden, &builder).Unwrap();
  const auto& fsm = fsm_wse.GetFsm();
  const auto& aux_data = fsm.GetEdgeAuxData();
  ASSERT_FALSE(aux_data.empty());

  bool found_repeat_edge = false;
  for (int state = 0; state < fsm.NumStates(); ++state) {
    for (const auto& edge : fsm.GetEdges(state)) {
      if (!edge.IsRepeatRef()) {
        continue;
      }
      found_repeat_edge = true;
      ASSERT_GE(edge.GetAuxIndex(), 0);
      ASSERT_LT(edge.GetAuxIndex() + 2, static_cast<int32_t>(aux_data.size()));

      auto repeat_info = fsm.GetRepeatEdgeInfo(edge.GetAuxIndex());
      EXPECT_EQ(repeat_info.Lower(), 1);
      EXPECT_EQ(repeat_info.Upper(), 129);
    }
  }
  EXPECT_TRUE(found_repeat_edge);
}

TEST(XGrammarFSMBuilderTest, TestRegexBuildWithForbiddenCharsPreservesCountedLanguage) {
  const auto& forbidden = GrammarFSMBuilder::JSONStringForbiddenChars();
  // The no-builder path remains self-contained and supports direct FSM matching.
  auto fsm_wse = RegexFSMBuilder::BuildWithForbiddenChars("[^\\n\\r]{1,129}", forbidden).Unwrap();

  EXPECT_TRUE(fsm_wse.AcceptString("a"));
  EXPECT_TRUE(fsm_wse.AcceptString(std::string(129, 'a')));
  EXPECT_FALSE(fsm_wse.AcceptString(""));
  EXPECT_FALSE(fsm_wse.AcceptString(std::string(130, 'a')));
  for (const auto* input : {"a\n", "a\r", "a\"", "a\\", "a\t", "a\x01"}) {
    EXPECT_FALSE(fsm_wse.AcceptString(input));
  }
  // With a builder, retain the counted reference and mark its child for JSON filtering.
  GrammarBuilder builder;
  auto counted =
      RegexFSMBuilder::BuildWithForbiddenChars("[^\\n\\r]{1,129}", forbidden, &builder).Unwrap();
  ASSERT_EQ(builder.NumRules(), 1);
  EXPECT_LT(counted.NumStates(), 16);
  bool found_repeat = false;
  for (int state = 0; state < counted.NumStates(); ++state) {
    for (const auto& edge : counted.GetFsm().GetEdges(state)) {
      if (edge.IsRepeatRef()) {
        const auto info = counted.GetFsm().GetRepeatEdgeInfo(edge.GetAuxIndex());
        EXPECT_EQ(info.RuleId(), 0);
        EXPECT_EQ(info.Lower(), 1);
        EXPECT_EQ(info.Upper(), 129);
        found_repeat = true;
      }
    }
  }
  EXPECT_TRUE(found_repeat);
  const auto grammar = builder.Get(0);
  const auto expr = grammar->GetGrammarExpr(grammar->GetRootRule().body_expr_id);
  EXPECT_EQ(grammar->GetRegexString(expr), "[^\\n\\r]");
  EXPECT_TRUE(grammar->GetRegexIsJSONString(expr));
}

TEST(XGrammarFSMBuilderTest, TestJSONCountedRepeatFiltersChildContent) {
  const std::vector<std::string> vocab = {
      "\"", "-", " ", "a", "b", "\\", "\t", "\r", "\n", "\x01", "<eos>"
  };
  TokenizerInfo tokenizer(vocab, VocabType::RAW, vocab.size(), std::vector<int32_t>{10});
  GrammarCompiler compiler(tokenizer, 1, /*cache_enabled=*/true);
  auto compiled =
      compiler.CompileJSONSchema(R"({"type":"string","pattern":"^- [^\\r\\n]{1,900}$"})");
  auto accepts = [&](const std::string& text) {
    GrammarMatcher matcher(compiled, std::nullopt, /*terminate_without_stop_token=*/true);
    return matcher.AcceptString(text) && matcher.IsTerminated();
  };

  const auto grammar = compiled.GetGrammar();
  bool found_repeat = false;
  for (int state = 0; state < grammar->complete_fsm.NumStates(); ++state) {
    for (const auto& edge : grammar->complete_fsm.GetEdges(state)) {
      found_repeat |= edge.IsRepeatRef();
    }
  }
  EXPECT_TRUE(found_repeat);
  EXPECT_LT(grammar->complete_fsm.NumStates(), 128);
  EXPECT_TRUE(accepts("\"- a\""));
  EXPECT_TRUE(accepts("\"- " + std::string(900, 'a') + "\""));
  EXPECT_FALSE(accepts("\"- \""));
  EXPECT_FALSE(accepts("\"- " + std::string(901, 'a') + "\""));
  for (char forbidden : {'"', '\\', '\t', '\r', '\n', '\x01'}) {
    EXPECT_FALSE(accepts(std::string("\"- a") + forbidden + "b\""));
  }
}

TEST(XGrammarFSMBuilderTest, TestJSONCountedRepeatFiltersDescendantContent) {
  // AcceptString consumes raw bytes, so only a stop token is needed in the vocabulary.
  const std::vector<std::string> vocab = {"<eos>"};
  TokenizerInfo tokenizer(vocab, VocabType::RAW, vocab.size(), std::vector<int32_t>{0});
  GrammarCompiler compiler(tokenizer, 1, /*cache_enabled=*/false);
  struct RepeatCase {
    const char* regex;
    std::string valid;
    bool nullable;
  };
  const std::vector<RepeatCase> cases = {
      {R"(.{1,129})", "xxx", false},
      {R"([\s\S]{1,129})", "xxx", false},
      {R"([^q]{1,129})", "xxx", false},
      {R"((x|.){1,129})", "xxx", false},
      {R"((.?){1,129})", "xxx", true},
      // Exercise both the mandatory RepeatRef and the trailing starred RuleRef.
      {R"(.{129,})", std::string(130, 'x'), false},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.regex);
    for (bool json_string : {true, false}) {
      SCOPED_TRACE(json_string);
      for (int depth : {2, 3}) {
        SCOPED_TRACE(depth);
        // Each bound exceeds the expansion threshold, forcing a chain of repeat rules.
        // Every case admits all JSON-forbidden bytes before JSON filtering.
        std::string regex = "(a" + std::string(test_case.regex) + "b){1,129}";
        if (depth == 3) {
          regex = "(c" + regex + "d){1,129}";
        }
        // Build the JSON-string regex directly: the schema converter's no-builder
        // feasibility check expands these nested bounds and falls back to CFG rules.
        GrammarBuilder builder;
        int quote = builder.AddByteString("\"");
        int body = builder.AddRegex(regex, json_string);
        builder.AddRule("root", builder.AddSequence({quote, body, quote}));
        auto compiled = compiler.CompileGrammar(GrammarNormalizer::Apply(builder.Get()));
        auto accepts = [&](const std::string& content) {
          GrammarMatcher matcher(compiled, std::nullopt, /*terminate_without_stop_token=*/true);
          return matcher.AcceptString("\"" + content + "\"") && matcher.IsTerminated();
        };

        const auto grammar = compiled.GetGrammar();
        // Check the actual reference chain: nested parentheses alone do not guarantee
        // that filtering is exercised in a grandchild or great-grandchild rule.
        auto repeat_depth = [&](auto&& self, int rule_id) -> int {
          const auto& rule_fsm = grammar->per_rule_fsms[rule_id].value().GetFsm();
          const auto& fsm = rule_fsm.GetFsm();
          std::unordered_set<int> states;
          rule_fsm.GetReachableStates(&states);
          int result = 0;
          for (int state : states) {
            for (const auto& edge : fsm.GetEdges(state)) {
              if (edge.IsRepeatRef()) {
                int child_id = fsm.GetRepeatEdgeInfo(edge.GetAuxIndex()).RuleId();
                result = std::max(result, 1 + self(self, child_id));
              } else if (edge.IsRuleRef()) {
                result = std::max(result, self(self, edge.GetRefRuleId()));
              }
            }
          }
          return result;
        };
        ASSERT_EQ(repeat_depth(repeat_depth, grammar->GetRootRuleId()), depth);

        auto wrap = [&](const std::string& inner) -> std::string {
          return depth == 2 ? "a" + inner + "b" : "ca" + inner + "bd";
        };
        EXPECT_TRUE(accepts(wrap(test_case.valid)));
        // Preserve allowed bytes next to the excluded ranges, DEL, and UTF-8.
        EXPECT_TRUE(accepts(wrap(test_case.valid + " !#[]~\x7f你好")));
        if (test_case.nullable) {
          EXPECT_TRUE(accepts(wrap("")));
        }
        // Define the expected set independently of the production filter. Replace
        // a byte so rejection cannot be explained by a different length.
        for (int byte = 0; byte <= '\\'; ++byte) {
          if (byte < 0x20 || byte == '"' || byte == '\\') {
            SCOPED_TRACE(byte);
            for (size_t position :
                 {size_t{0}, test_case.valid.size() / 2, test_case.valid.size() - 1}) {
              SCOPED_TRACE(position);
              auto invalid = test_case.valid;
              invalid[position] = static_cast<char>(byte);
              EXPECT_EQ(accepts(wrap(invalid)), !json_string);
              // A later outer repetition must inherit the same filtering context.
              if (position == test_case.valid.size() - 1) {
                EXPECT_EQ(accepts(wrap(test_case.valid) + wrap(invalid)), !json_string);
              }
            }
          }
        }
      }
    }
  }
}

TEST(XGrammarFSMBuilderTest, TestGrammarFSMBuilderRegex) {
  // The compiled regex automaton must preserve the language after simplification.
  auto fsm_wse = GrammarFSMBuilder::Regex("(ab)+").Unwrap();
  EXPECT_FALSE(fsm_wse.AcceptString(""));
  EXPECT_FALSE(fsm_wse.AcceptString("a"));
  EXPECT_TRUE(fsm_wse.AcceptString("ab"));
  EXPECT_TRUE(fsm_wse.AcceptString("abab"));

  fsm_wse = GrammarFSMBuilder::Regex("[0-9]{5}$").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("12345"));
  EXPECT_FALSE(fsm_wse.AcceptString("1234"));
  EXPECT_FALSE(fsm_wse.AcceptString("123456"));

  // json_string=true excludes the JSON forbidden characters.
  fsm_wse = GrammarFSMBuilder::Regex("\\S+", /*json_string=*/true).Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("abc"));
  EXPECT_FALSE(fsm_wse.AcceptString("a\"b"));
  EXPECT_FALSE(fsm_wse.AcceptString("a\\b"));

  // Without the flag, the quote is accepted.
  fsm_wse = GrammarFSMBuilder::Regex("\\S+").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("a\"b"));

  // Invalid patterns report an error.
  EXPECT_TRUE(GrammarFSMBuilder::Regex("+a").IsErr());
}

TEST(XGrammarFSMBuilderTest, TestRegexRepeatZero) {
  // {0} / {0,0} matches exactly the empty string (ECMA-262 semantics, and consistent
  // with the EBNF parser and the CFG fallback path).
  auto fsm_wse = RegexFSMBuilder::Build("a{0}").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString(""));
  EXPECT_FALSE(fsm_wse.AcceptString("a"));

  fsm_wse = RegexFSMBuilder::Build("a{0,0}").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString(""));
  EXPECT_FALSE(fsm_wse.AcceptString("a"));

  fsm_wse = RegexFSMBuilder::Build("(ab){0}").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString(""));
  EXPECT_FALSE(fsm_wse.AcceptString("ab"));

  // In a concatenation the {0} element contributes nothing.
  fsm_wse = RegexFSMBuilder::Build("ba{0}c").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("bc"));
  EXPECT_FALSE(fsm_wse.AcceptString("bac"));

  // The empty-string FSM survives the simplification passes.
  fsm_wse = GrammarFSMBuilder::Regex("ba{0}c").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("bc"));
  EXPECT_FALSE(fsm_wse.AcceptString("bac"));

  // A lower bound larger than the upper bound is an error in every regex dialect.
  EXPECT_TRUE(RegexFSMBuilder::Build("a{3,1}").IsErr());
  EXPECT_TRUE(RegexFSMBuilder::Build("a{1,0}").IsErr());
}

TEST(XGrammarFSMBuilderTest, TestRegexCaseInsensitiveFlag) {
  // The (?i) prefix folds ASCII letters in literals, alternations and repeats.
  auto fsm_wse = RegexFSMBuilder::Build("(?i)abc").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("abc"));
  EXPECT_TRUE(fsm_wse.AcceptString("ABC"));
  EXPECT_TRUE(fsm_wse.AcceptString("aBc"));
  EXPECT_FALSE(fsm_wse.AcceptString("abd"));

  fsm_wse = RegexFSMBuilder::Build("(?i)(ab|cd)+").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("aBcD"));
  EXPECT_FALSE(fsm_wse.AcceptString("ac"));

  // Positive classes fold both the explicit letters and letter ranges.
  fsm_wse = RegexFSMBuilder::Build("(?i)[a-dx]").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("b"));
  EXPECT_TRUE(fsm_wse.AcceptString("B"));
  EXPECT_TRUE(fsm_wse.AcceptString("X"));
  EXPECT_FALSE(fsm_wse.AcceptString("e"));
  EXPECT_FALSE(fsm_wse.AcceptString("E"));

  // Negated classes exclude both cases of the folded letters.
  fsm_wse = RegexFSMBuilder::Build("(?i)[^k]").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("a"));
  EXPECT_FALSE(fsm_wse.AcceptString("k"));
  EXPECT_FALSE(fsm_wse.AcceptString("K"));

  // Only ASCII letters are folded; non-ASCII characters match literally.
  fsm_wse = RegexFSMBuilder::Build("(?i)Σ").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("Σ"));
  EXPECT_FALSE(fsm_wse.AcceptString("σ"));

  // Without the prefix the match stays case-sensitive.
  fsm_wse = RegexFSMBuilder::Build("abc").Unwrap();
  EXPECT_FALSE(fsm_wse.AcceptString("ABC"));
}

TEST(XGrammarFSMBuilderTest, TestRegexEscapes) {
  // \xHH, \uHHHH and \u{...} escapes, both standalone and inside classes.
  auto fsm_wse = RegexFSMBuilder::Build("\\x41\\u0042\\u{43}").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("ABC"));

  fsm_wse = RegexFSMBuilder::Build("\\u{1F600}").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("😀"));
  EXPECT_FALSE(fsm_wse.AcceptString("😁"));

  fsm_wse = RegexFSMBuilder::Build("[\\u0041-\\u0043]+").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("ABC"));
  EXPECT_FALSE(fsm_wse.AcceptString("D"));

  // A quantifier after a multi-byte character applies to the whole codepoint.
  fsm_wse = RegexFSMBuilder::Build("好*").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString(""));
  EXPECT_TRUE(fsm_wse.AcceptString("好好"));
  EXPECT_FALSE(fsm_wse.AcceptString("\xbd"));

  // \s is the ECMAScript whitespace class: the ASCII whitespace characters plus every other
  // WhiteSpace and LineTerminator code point (U+00A0, U+1680, U+2000-U+200A, U+2028, U+2029,
  // U+202F, U+205F, U+3000, U+FEFF).
  fsm_wse = RegexFSMBuilder::Build("\\s+").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString(" \t\n\r\f\v"));
  EXPECT_TRUE(fsm_wse.AcceptString("\xC2\xA0"));                  // U+00A0
  EXPECT_TRUE(fsm_wse.AcceptString("\xE1\x9A\x80"));              // U+1680
  EXPECT_TRUE(fsm_wse.AcceptString("\xE2\x80\x80\xE2\x80\x8A"));  // U+2000 U+200A
  EXPECT_TRUE(fsm_wse.AcceptString("\xE2\x80\xA8\xE2\x80\xA9"));  // U+2028 U+2029
  EXPECT_TRUE(fsm_wse.AcceptString("\xE2\x80\xAF\xE2\x81\x9F"));  // U+202F U+205F
  EXPECT_TRUE(fsm_wse.AcceptString("\xE3\x80\x80\xEF\xBB\xBF"));  // U+3000 U+FEFF
  EXPECT_FALSE(fsm_wse.AcceptString(std::string(1, '\0')));
  EXPECT_FALSE(fsm_wse.AcceptString("\x01"));
  EXPECT_FALSE(fsm_wse.AcceptString("\xC2\x85"));      // U+0085 NEL is not WhiteSpace
  EXPECT_FALSE(fsm_wse.AcceptString("\xE2\x80\x8B"));  // U+200B ZWSP is not WhiteSpace

  // \S is the codepoint-domain complement, so non-ASCII characters are accepted.
  fsm_wse = RegexFSMBuilder::Build("\\S").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("好"));
  EXPECT_TRUE(fsm_wse.AcceptString(std::string(1, '\0')));
  EXPECT_TRUE(fsm_wse.AcceptString("\xE2\x80\x8B"));  // U+200B
  EXPECT_FALSE(fsm_wse.AcceptString(" "));
  EXPECT_FALSE(fsm_wse.AcceptString("\xC2\xA0"));      // U+00A0
  EXPECT_FALSE(fsm_wse.AcceptString("\xE3\x80\x80"));  // U+3000
}

TEST(XGrammarFSMBuilderTest, TestRegexUnsupportedFeatures) {
  // Word boundaries, Unicode properties and backreferences raise errors.
  EXPECT_TRUE(RegexFSMBuilder::Build("a\\b").IsErr());
  EXPECT_TRUE(RegexFSMBuilder::Build("a\\B").IsErr());
  EXPECT_TRUE(RegexFSMBuilder::Build("\\p{L}").IsErr());
  EXPECT_TRUE(RegexFSMBuilder::Build("(a)\\1").IsErr());
  EXPECT_TRUE(RegexFSMBuilder::Build("(?<name>a)\\k<name>").IsErr());
  EXPECT_TRUE(RegexFSMBuilder::Build("(?<=a)b").IsErr());
  EXPECT_TRUE(RegexFSMBuilder::Build("[]").IsErr());
  EXPECT_TRUE(RegexFSMBuilder::Build("[^]").IsErr());

  // Lookahead assertions are ignored with a warning (treated as the empty string).
  auto fsm_wse = RegexFSMBuilder::Build("a(?=b)c").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("ac"));
  fsm_wse = RegexFSMBuilder::Build("a(?!b)c").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("ac"));

  // Named groups compile like plain groups; the name is ignored.
  fsm_wse = RegexFSMBuilder::Build("(?<name>ab)+").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("abab"));
  fsm_wse = RegexFSMBuilder::Build("(?P<name>ab)c").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("abc"));

  // Mid-pattern anchors are ignored with a warning.
  fsm_wse = RegexFSMBuilder::Build("a^b$c").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("abc"));

  // Non-greedy quantifiers behave like their greedy counterparts.
  fsm_wse = RegexFSMBuilder::Build(
                "a*?b+?c?"
                "?(de){1,2}?"
  )
                .Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("aabbcde"));
  EXPECT_TRUE(fsm_wse.AcceptString("bdede"));

  // Empty alternatives match the empty string.
  fsm_wse = RegexFSMBuilder::Build("(a|)b").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("ab"));
  EXPECT_TRUE(fsm_wse.AcceptString("b"));
  fsm_wse = RegexFSMBuilder::Build("a|").Unwrap();
  EXPECT_TRUE(fsm_wse.AcceptString("a"));
  EXPECT_TRUE(fsm_wse.AcceptString(""));
}

TEST(XGrammarFSMBuilderTest, TestRegexErrorMessages) {
  // Parse errors mirror the RegexConverter format and carry the 1-based position.
  auto error_message = [](const std::string& regex) {
    return std::string(RegexFSMBuilder::Build(regex).UnwrapErr().what());
  };
  EXPECT_EQ(
      error_message("+a"),
      "Regex parsing error at position 1: There is nothing to repeat before '+'"
  );
  EXPECT_EQ(error_message("ab)"), "Regex parsing error at position 3: Unmatched ')'");
  EXPECT_EQ(error_message("a]"), "Regex parsing error at position 2: Unmatched ']'");
  EXPECT_EQ(
      error_message("a(bc"), "Regex parsing error at position 2: The parenthesis is not closed"
  );
  EXPECT_EQ(error_message("a[bc"), "Regex parsing error at position 2: Unclosed '['");
  EXPECT_EQ(
      error_message("a[]"),
      "Regex parsing error at position 2: Empty character class is not allowed in regex"
  );
  EXPECT_EQ(
      error_message("a{,2}"),
      "Regex parsing error at position 2: Invalid repetition count: expected a number after '{'"
  );
  EXPECT_EQ(
      error_message("a{3,1}"),
      "Regex parsing error at position 2: Invalid repetition count: the lower bound 3 is larger "
      "than the upper bound 1"
  );
  EXPECT_EQ(
      error_message("a{1,9999999999}"),
      "Regex parsing error at position 2: Invalid repetition count: the count 9999999999 is too "
      "large"
  );
  EXPECT_EQ(
      error_message("a\\b"),
      "Regex parsing error at position 2: Word boundary assertion \\b is not supported in regex"
  );
  EXPECT_EQ(
      error_message("(?<name)a"), "Regex parsing error at position 1: Invalid named capturing group"
  );
  // The position includes the "(?i)" prefix when present.
  EXPECT_EQ(
      error_message("(?i)+a"),
      "Regex parsing error at position 5: There is nothing to repeat before '+'"
  );
}

TEST(XGrammarFSMBuilderTest, TestRegexMatchesEmpty) {
  EXPECT_TRUE(RegexFSMBuilder::MatchesEmpty("a*").Unwrap());
  EXPECT_TRUE(RegexFSMBuilder::MatchesEmpty("(a|)").Unwrap());
  EXPECT_TRUE(RegexFSMBuilder::MatchesEmpty("a{0,10}").Unwrap());
  EXPECT_TRUE(RegexFSMBuilder::MatchesEmpty("(ab)?").Unwrap());
  EXPECT_FALSE(RegexFSMBuilder::MatchesEmpty("a+").Unwrap());
  EXPECT_FALSE(RegexFSMBuilder::MatchesEmpty("a{1,10}").Unwrap());
  EXPECT_FALSE(RegexFSMBuilder::MatchesEmpty("ab|cd").Unwrap());
  // No FSM is built, so huge bounded repetitions are cheap to check.
  EXPECT_FALSE(RegexFSMBuilder::MatchesEmpty("(abc){2,1000000}").Unwrap());
  EXPECT_TRUE(RegexFSMBuilder::MatchesEmpty("(abc){0,1000000}").Unwrap());
  EXPECT_TRUE(RegexFSMBuilder::MatchesEmpty("(?i)A*").Unwrap());
  EXPECT_TRUE(RegexFSMBuilder::MatchesEmpty("\\b").IsErr());
}

TEST(XGrammarFSMBuilderTest, TestRegexLargeRepeatWithoutBuilder) {
  // Without a GrammarBuilder, moderate repetitions are unrolled physically.
  auto fsm_wse = RegexFSMBuilder::Build("a{2,300}").Unwrap();
  EXPECT_FALSE(fsm_wse.AcceptString("a"));
  EXPECT_TRUE(fsm_wse.AcceptString("aa"));
  EXPECT_TRUE(fsm_wse.AcceptString(std::string(300, 'a')));
  EXPECT_FALSE(fsm_wse.AcceptString(std::string(301, 'a')));

  // Repetitions whose estimated state count is too large report an error instead of hanging.
  EXPECT_TRUE(RegexFSMBuilder::Build("(abcdefghij){1,100000}").IsErr());
}

TEST(XGrammarFSMBuilderTest, TestValidRegexWithRepeatRulesBuildsAfterRuleVectorGrowth) {
  // Control: repetitions that need repeat rules also grow the rule vector, and the regex builds.
  auto grammar = Grammar::FromEBNF("root ::= \"x\" other\nother ::= Regex(\"a{200}b{300}\")\n");
  const int num_rules_before = grammar->NumRules();
  EXPECT_NO_THROW(GrammarFSMBuilder::Apply(&grammar));
  EXPECT_GT(grammar->NumRules(), num_rules_before);
}

TEST(XGrammarFSMBuilderTest, TestRegexErrorNamesRuleAfterRuleVectorGrowth) {
  // `a{200}` makes the regex builder add a repeat rule, which grows the grammar's rule vector,
  // and the repetition of the long group then exceeds the unrolling limit. The error is raised
  // after the growth and must still name the rule that was being built. The first case needs no
  // repeat rule, so it never grows the vector.
  const std::string long_group = "(" + std::string(1000, 'b') + "){100}";
  const std::string regex = "a{200}" + long_group;
  const std::string repeat_error =
      "The bounded repetition {100,100} is too large to compile into a FSM";
  struct Case {
    std::string ebnf;
    std::string rule_name;
    std::string expected_regex;
  };
  const std::vector<Case> cases = {
      {"root ::= Regex(\"" + long_group + "\")\n", "root", long_group},
      {"root ::= other\nother ::= Regex(\"" + regex + "\")\n", "other", regex},
      {"root ::= \"x\" other\nfiller ::= \"y\"\nother ::= Regex(\"" + regex + "\")\n",
       "other",
       regex},
      {"root ::= Regex(\"" + regex + "\")\n", "root", regex},
  };
  for (const auto& [ebnf, rule_name, expected_regex] : cases) {
    auto grammar = Grammar::FromEBNF(ebnf);
    try {
      GrammarFSMBuilder::Apply(&grammar);
      FAIL() << "Expected the regex in rule " << rule_name << " to be rejected";
    } catch (const std::runtime_error& e) {
      const std::string expected = "Failed to build the automaton for rule " + rule_name +
                                   " with regex " + expected_regex + ": " + repeat_error;
      EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
    }
  }
}

TEST(XGrammarFSMBuilderTest, TestValidRegexesSharingRuleBodyBuildAfterRuleVectorGrowth) {
  // Control: two regexes inline in one rule body. The grammar is built directly, so normalization
  // does not give each regex its own rule. The first needs repeat rules and grows the rule vector.
  GrammarBuilder builder;
  int32_t first = builder.AddRegex("a{200}b{300}");
  int32_t second = builder.AddRegex("c{250}");
  builder.AddRule("root", builder.AddChoices({builder.AddSequence({first, second})}));
  Grammar grammar = builder.Get("root");
  const int num_rules_before = grammar->NumRules();
  EXPECT_NO_THROW(GrammarFSMBuilder::Apply(&grammar));
  EXPECT_GT(grammar->NumRules(), num_rules_before);
}

TEST(XGrammarFSMBuilderTest, TestRegexErrorNamesRuleWhenRegexesShareRuleBody) {
  // Same shape as the control, but the second regex cannot be built. The rule name is read when the
  // second regex starts, after the first one has grown the rule vector, and must still be valid.
  const std::string long_group = "(" + std::string(1000, 'b') + "){100}";
  GrammarBuilder builder;
  int32_t first = builder.AddRegex("a{200}b{300}");
  int32_t second = builder.AddRegex(long_group);
  builder.AddRule("root", builder.AddChoices({builder.AddSequence({first, second})}));
  Grammar grammar = builder.Get("root");
  try {
    GrammarFSMBuilder::Apply(&grammar);
    FAIL() << "Expected the second regex to be rejected";
  } catch (const std::runtime_error& e) {
    const std::string expected =
        "Failed to build the automaton for rule root with regex " + long_group +
        ": The bounded repetition {100,100} is too large to compile into a FSM";
    EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
  }
}
