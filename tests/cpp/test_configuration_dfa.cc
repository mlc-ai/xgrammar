#include <gtest/gtest.h>
#include <xgrammar/compiler.h>
#include <xgrammar/matcher.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace xgrammar;

namespace {

// Every string of one to four of these symbols, and a few tokens with multi-byte characters.
// Many states then have more than 2,048 uncertain tokens, which is where the matcher checks
// them through a configuration DFA. The last token is the stop token.
std::vector<std::string> LargeVocab() {
  const std::vector<std::string> alphabet = {"a", "b", "0", "f", "u", "\"", "\\", ",", "]", "["};
  std::vector<std::string> vocab;
  std::vector<std::string> strings_of_length = {""};
  for (int length = 1; length <= 4; ++length) {
    std::vector<std::string> longer;
    for (const auto& prefix : strings_of_length) {
      for (const auto& symbol : alphabet) {
        longer.push_back(prefix + symbol);
      }
    }
    vocab.insert(vocab.end(), longer.begin(), longer.end());
    strings_of_length = std::move(longer);
  }
  vocab.push_back("\xc3\xa9");
  vocab.push_back("\xc3");
  vocab.push_back("</s>");
  return vocab;
}

std::vector<int32_t> FillNextTokenBitmask(GrammarMatcher* matcher, int vocab_size) {
  std::vector<int32_t> bitmask(GetBitmaskSize(vocab_size));
  int64_t shape[] = {1, static_cast<int64_t>(bitmask.size())};
  DLTensor tensor{};
  tensor.data = bitmask.data();
  tensor.device = {kDLCPU, 0};
  tensor.ndim = 2;
  tensor.dtype = GetBitmaskDLType();
  tensor.shape = shape;
  matcher->FillNextTokenBitmask(&tensor);
  return bitmask;
}

// A token is allowed by the mask exactly when a fork of the matcher accepts its bytes, and the
// stop token exactly when the grammar is completed.
void ExpectMaskMatchesMatcher(GrammarMatcher* matcher, const std::vector<std::string>& vocab) {
  const int vocab_size = static_cast<int>(vocab.size());
  const auto bitmask = FillNextTokenBitmask(matcher, vocab_size);
  for (int token_id = 0; token_id < vocab_size; ++token_id) {
    const bool allowed = (static_cast<uint32_t>(bitmask[token_id / 32]) >> (token_id % 32)) & 1;
    const bool expected = token_id == vocab_size - 1
                              ? matcher->IsCompleted()
                              : matcher->Fork().AcceptString(vocab[token_id]);
    ASSERT_EQ(allowed, expected) << "token " << token_id << ": " << vocab[token_id];
  }
}

}  // namespace

TEST(XGrammarConfigurationDfaTest, MasksMatchMatcher) {
  const auto vocab = LargeVocab();
  const int vocab_size = static_cast<int>(vocab.size());
  TokenizerInfo tokenizer_info(
      vocab, VocabType::RAW, std::nullopt, std::vector<int32_t>{vocab_size - 1}
  );
  const std::string ebnf =
      "root ::= \"[\" str (\",\" str)* \"]\"\n"
      "str ::= \"\\\"\" chars (= [,\\]])\n"
      "chars ::= \"\\\"\" | [^\"\\\\] chars | \"\\\\\" esc chars\n"
      "esc ::= [\"\\\\/bfnrt] | \"u\" [0-9a-f] [0-9a-f] [0-9a-f] [0-9a-f]\n";
  const std::vector<std::string> prefixes = {
      "", "[", "[\"", "[\"a", "[\"a\\", "[\"a\\u0", "[\"a\\u0f0", "[\"a\",\"b", "[\"ab\\\""
  };

  // The masks must also be the same for every way of compiling the grammar.
  std::optional<std::vector<std::vector<int32_t>>> first_masks;
  const std::vector<std::pair<int, bool>> max_threads_and_cache_enabled = {
      {1, false}, {4, false}, {1, true}
  };
  for (const auto& [max_threads, cache_enabled] : max_threads_and_cache_enabled) {
    GrammarCompiler compiler(tokenizer_info, max_threads, cache_enabled);
    GrammarMatcher matcher(compiler.CompileGrammar(Grammar::FromEBNF(ebnf)));
    std::vector<std::vector<int32_t>> masks;
    for (const auto& prefix : prefixes) {
      matcher.Reset();
      ASSERT_TRUE(matcher.AcceptString(prefix)) << prefix;
      ExpectMaskMatchesMatcher(&matcher, vocab);
      // A fork starts with an empty DFA.
      GrammarMatcher fork = matcher.Fork();
      ExpectMaskMatchesMatcher(&fork, vocab);
      masks.push_back(FillNextTokenBitmask(&matcher, vocab_size));
    }

    // After a rollback, the matcher is at a position whose transitions the DFA already has.
    matcher.Reset();
    for (char ch : std::string("[\"ab\\u")) {
      ASSERT_TRUE(matcher.AcceptString(std::string(1, ch)));
    }
    ExpectMaskMatchesMatcher(&matcher, vocab);
    matcher.Rollback(3);
    ExpectMaskMatchesMatcher(&matcher, vocab);

    if (!first_masks.has_value()) {
      first_masks = masks;
    } else {
      EXPECT_EQ(masks, first_masks.value());
    }
  }
}

// Nested brackets make the parser configuration grow with the depth. From some depth on it is
// too large for the DFA, and the tokens are checked with the parser alone.
TEST(XGrammarConfigurationDfaTest, ConfigurationsTooLargeForDfa) {
  const auto vocab = LargeVocab();
  const int vocab_size = static_cast<int>(vocab.size());
  TokenizerInfo tokenizer_info(
      vocab, VocabType::RAW, std::nullopt, std::vector<int32_t>{vocab_size - 1}
  );
  GrammarCompiler compiler(tokenizer_info, 1, false);
  const std::string ebnf = "root ::= value\nvalue ::= \"[\" value \"]\" | [abf0]*";
  GrammarMatcher matcher(compiler.CompileGrammar(Grammar::FromEBNF(ebnf)));
  for (int depth : {0, 3, 15, 16, 17, 30}) {
    matcher.Reset();
    ASSERT_TRUE(matcher.AcceptString(std::string(depth, '[') + "ab"));
    ExpectMaskMatchesMatcher(&matcher, vocab);
  }
}
