#include <gtest/gtest.h>
#include <xgrammar/compiler.h>
#include <xgrammar/matcher.h>

#include <variant>

#include "grammar_builder.h"
using namespace xgrammar;

static uint64_t CheckLiteral(
    const CompiledGrammar& compiled, const std::string& text, int vocab_size
) {
  GrammarMatcher matcher(compiled, std::nullopt, true);
  int64_t shape = (vocab_size + 31) / 32;
  std::vector<int32_t> bits(shape);
  DLTensor mask{};
  mask.data = bits.data();
  mask.device = {kDLCPU, 0};
  mask.ndim = 1;
  mask.dtype = {kDLInt, 32, 1};
  mask.shape = &shape;
  uint64_t digest = 1469598103934665603ULL;
  for (unsigned char c : text) {
    matcher.FillNextTokenBitmask(&mask);
    for (auto word : bits) {
      digest ^= uint32_t(word);
      digest *= 1099511628211ULL;
    }
    EXPECT_NE(uint32_t(bits[c / 32]) & (uint32_t(1) << (c % 32)), 0u);
    EXPECT_TRUE(matcher.AcceptToken(c));
  }
  EXPECT_TRUE(matcher.IsCompleted());
  return digest;
}

TEST(JSONStringLiteral, EscapesAndSerializationRoundtrips) {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) vocab.emplace_back(1, char(i));
  for (auto token : {"name", "é😀", "\\u006e", "\\uD83D\\uDE00", "\"name\""})
    vocab.emplace_back(token);
  TokenizerInfo info(vocab);
  std::vector<std::pair<std::string, std::vector<std::string>>> examples = {
      {"", {"\"\""}},
      {std::string("p*\x1e") + "ecz", {"\"p*\\u001eecz\""}},
      {"éface", {"\"éface\"", "\"\\u00e9face\""}},
      {"name", {"\"name\"", "\"\\u006Eame\"", "\"n\\u0061m\\u0065\""}},
      {std::string(1, '\0'), {"\"\\u0000\""}},
      {"\"\\/\b\f\n\r\t",
       {"\"\\\"\\\\\\/\\b\\f\\n\\r\\t\"", "\"\\u0022\\u005C/\\u0008\\u000C\\u000A\\u000D\\u0009\""}
      },
      {"é😀", {"\"é😀\"", "\"\\u00e9\\uD83D\\uDE00\"", "\"é\\ud83d\\ude00\""}},
      {std::string(512, 'a'), {"\"" + std::string(512, 'a') + "\""}}
  };
  for (const auto& [key, spellings] : examples) {
    GrammarBuilder b;
    b.AddRule("root", b.AddJSONStringLiteral(key));
    auto g = b.Get("root");
    auto printed = Grammar::FromEBNF(g.ToString());
    auto restored = Grammar::DeserializeJSON(g.SerializeJSON());
    ASSERT_TRUE(std::holds_alternative<Grammar>(restored));
    for (bool dynamic : {false, true}) {
      GrammarCompiler compiler(info, 1, false, -1, dynamic);
      auto reference = compiler.CompileGrammar(g);
      for (auto use : {g, printed, std::get<Grammar>(restored)}) {
        auto compiled = compiler.CompileGrammar(use);
        auto cg_restored = CompiledGrammar::DeserializeJSON(compiled.SerializeJSON(), info);
        ASSERT_TRUE(std::holds_alternative<CompiledGrammar>(cg_restored));
        for (const auto& text : spellings) {
          auto digest = CheckLiteral(reference, text, vocab.size());
          EXPECT_EQ(CheckLiteral(compiled, text, vocab.size()), digest);
          EXPECT_EQ(
              CheckLiteral(std::get<CompiledGrammar>(cg_restored), text, vocab.size()), digest
          );
        }
        for (const auto& text :
             {std::string(""),
              std::string("\"wrong\""),
              std::string("\"\\uD83D\""),
              std::string("\"\\U006eame\"")}) {
          GrammarMatcher invalid(compiled, std::nullopt, true);
          EXPECT_FALSE(invalid.AcceptString(text) && invalid.IsCompleted());
        }
      }
    }
  }
}

TEST(JSONStringLiteral, InvalidInput) {
  for (auto ebnf :
       {"root ::= JSONStringLiteral()",
        "root ::= JSONStringLiteral(1)",
        "root ::= JSONStringLiteral(\"x\", \"y\")",
        "root ::= JSONStringLiteral(\"x\", extra=true)"}) {
    EXPECT_ANY_THROW(Grammar::FromEBNF(ebnf));
  }
  GrammarBuilder b;
  EXPECT_ANY_THROW(b.AddJSONStringLiteral(std::string("\xed\xa0\x80", 3)));
  EXPECT_ANY_THROW(b.AddJSONStringLiteral(std::string("\xf4\x90\x80\x80", 4)));
  EXPECT_ANY_THROW(b.AddJSONStringLiteral(std::string("\xc0\x80", 2)));
}
