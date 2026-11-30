/*!
 *  Copyright (c) 2026 by Contributors
 * \file tests/cpp/test_repetition_range.cc
 * \brief Regression test for RepetitionRangeExpander segfault when
 *        grammar_expr_id (a builder ID) is looked up in base_grammar_.
 */

#include <gtest/gtest.h>
#include <xgrammar/xgrammar.h>

#include "grammar_functor.h"

using namespace xgrammar;

// HandleRepetitionRange looks up grammar_expr_id (a builder ID) in
// base_grammar_ instead of builder_. The first expansion inflates the
// builder's ID space; the second expansion's grammar_expr_id then
// exceeds base_grammar_'s expression count, causing an OOB / segfault.
TEST(RepetitionRangeExpanderTest, UnboundedRepetitionAboveThresholdDoesNotCrash) {
  // Two unbounded repeats with lower > kUnzipThreshold (128) in the
  // same rule. The first expand creates many builder expressions; the
  // second's grammar_expr_id lands out of bounds in base_grammar_.
  auto grammar = Grammar::FromEBNF(R"(root ::= [a-z]{129,} [0-9]{129,})");
  EXPECT_NO_THROW(RepetitionRangeExpander::Apply(grammar));
}

namespace {

// Verifies that FillNextTokenBitmask matches Fork().AcceptToken() for every token in `vocab`
// across every step of `accept_seq`.
void CheckBitmaskMatchesAcceptOracle(
    const Grammar& grammar,
    const std::vector<std::string>& vocab,
    const std::vector<int32_t>& stop_ids,
    const std::vector<int32_t>& accept_seq
) {
  TokenizerInfo tok_info(vocab, VocabType::RAW, static_cast<int>(vocab.size()), stop_ids);
  GrammarCompiler compiler(tok_info, 1, false);
  auto compiled = compiler.CompileGrammar(grammar);
  GrammarMatcher matcher(compiled);

  const int32_t bitmask_words = GetBitmaskSize(static_cast<int>(vocab.size()));
  std::vector<int32_t> bitmask(bitmask_words, 0);
  int64_t shape[1] = {bitmask_words};
  DLTensor tensor{};
  tensor.data = bitmask.data();
  tensor.device = DLDevice{kDLCPU, 0};
  tensor.ndim = 1;
  tensor.dtype = GetBitmaskDLType();
  tensor.shape = shape;

  auto check_state = [&](size_t step) {
    ASSERT_FALSE(matcher.IsTerminated()) << "terminated early at step " << step;
    std::fill(bitmask.begin(), bitmask.end(), -1);
    bool restricted = matcher.FillNextTokenBitmask(&tensor, 0, false);
    for (int32_t tid = 0; tid < static_cast<int32_t>(vocab.size()); ++tid) {
      bool mask_ok = !restricted || ((bitmask[tid / 32] >> (tid % 32)) & 1) != 0;
      auto probe = matcher.Fork();
      bool accept_ok = probe.AcceptToken(tid, false);
      ASSERT_EQ(mask_ok, accept_ok)
          << "mismatch at step " << step << " token " << tid << " (" << vocab[tid] << ")";
    }
  };

  check_state(0);
  for (size_t i = 0; i < accept_seq.size(); ++i) {
    ASSERT_TRUE(matcher.AcceptToken(accept_seq[i], false))
        << "failed to accept token " << accept_seq[i] << " at step " << i;
    if (!matcher.IsTerminated()) {
      check_state(i + 1);
    }
  }
}

}  // namespace

TEST(RepetitionRangeExpanderTest, PositiveCharacterClassCountedRepeatMatchesAcceptOracle) {
  // Rich vocab with single-byte, multi-byte, boundary-crossing, UTF-8, and stop tokens.
  const std::vector<std::string> vocab = {
      "\"",       // 0
      "a",        // 1
      "b",        // 2
      "ab",       // 3
      "abc",      // 4
      "abcd",     // 5
      "abcde",    // 6
      "a\"",      // 7
      "ab\"",     // 8
      "abc\"",    // 9
      "a\"!",     // 10
      "\"a",      // 11
      "\"ab\"",   // 12
      "0",        // 13
      "12",       // 14
      "123",      // 15
      ".",        // 16
      "1.",       // 17
      "12.",      // 18
      "12.3",     // 19
      ".45",      // 20
      "\n",       // 21
      "!",        // 22
      " ",        // 23
      "a b",      // 24
      "中",       // 25 (3-byte UTF-8)
      "中文",     // 26 (6-byte UTF-8)
      "中\"",     // 27
      "\xe4",     // 28 (partial UTF-8 lead byte)
      "\xe4\xb8", // 29 (partial 2-byte UTF-8 prefix of 中)
      "\xad",     // 30 (final byte of 中)
      "<eos>",    // 31
  };
  const std::vector<int32_t> stop_ids = {31};

  // 1. Positive class with lower=0, upper=4: [a-z]{0,4} followed by '"'
  CheckBitmaskMatchesAcceptOracle(
      Grammar::FromRegex(R"("[a-z]{0,4}"!)"), vocab, stop_ids, {0, 3, 1, 0, 22}
  );
  // 2. Positive class with lower=1, upper=4: [a-z]{1,4} followed by '"'
  CheckBitmaskMatchesAcceptOracle(
      Grammar::FromRegex(R"("[a-z]{1,4}"!)"), vocab, stop_ids, {0, 1, 3, 0, 22}
  );
  // 3. Exact bound lower=upper=3: [a-z]{3,3} followed by '"'
  CheckBitmaskMatchesAcceptOracle(
      Grammar::FromRegex(R"("[a-z]{3,3}"!)"), vocab, stop_ids, {0, 3, 7, 22}
  );
  // 4. Unbounded upper: [a-z]{2,} followed by '"'
  CheckBitmaskMatchesAcceptOracle(
      Grammar::FromRegex(R"("[a-z]{2,}"!)"), vocab, stop_ids, {0, 1, 3, 8, 22}
  );
  // 5. Adjacent counted numeric fields: [0-9]{1,2}\.[0-9]{0,2}\n
  CheckBitmaskMatchesAcceptOracle(
      Grammar::FromRegex(R"([0-9]{1,2}\.[0-9]{0,2}\n)"), vocab, stop_ids, {13, 16, 14, 21}
  );
  // 6. Follow byte inside positive class ([a-z]{1,4}a) — must fall back cleanly and match oracle
  CheckBitmaskMatchesAcceptOracle(
      Grammar::FromRegex(R"("[a-z]{1,4}a"!)"), vocab, stop_ids, {0, 3, 7, 22}
  );
  // 7. Alternation with a literal sharing the prefix '"'
  CheckBitmaskMatchesAcceptOracle(
      Grammar::FromRegex(R"(("abc"|"[a-z]{1,4}")!)"), vocab, stop_ids, {0, 3, 7, 22}
  );
  // 8. Multi-byte UTF-8 positive class [a-z\u4e00-\u9fff]{1,3} followed by '"'
  CheckBitmaskMatchesAcceptOracle(
      Grammar::FromEBNF(R"(root ::= "\"" [a-z\u4e00-\u9fff]{1,3} "\"" "!")"),
      vocab,
      stop_ids,
      {0, 29, 30, 25, 0, 22}
  );
}
