#include <gtest/gtest.h>
#include <xgrammar/compiler.h>
#include <xgrammar/matcher.h>

#include <thread>
#include <variant>

#include "compiled_grammar_impl.h"
#include "grammar_builder.h"
#include "json_literal_decoder.h"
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
      {"\x7f", {"\"\x7f\"", "\"\\u007f\"", "\"\\u007F\""}},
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
TEST(SharedDecoder, PhaseRollbackJumpAndCrossGrammarCache) {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) vocab.emplace_back(1, char(i));
  for (auto s : {"\\u", "0061", "\\uD83D", "\\uDE00", "a\""}) vocab.emplace_back(s);
  TokenizerInfo info(vocab);
  for (bool dynamic : {false, true}) {
    GrammarCompiler compiler(info, 1, true, -1, dynamic);
    for (auto key : {"a", "b", "😀"}) {
      GrammarBuilder b;
      b.AddRule("root", b.AddJSONStringLiteral(key));
      auto cg = compiler.CompileGrammar(b.Get("root"));
      GrammarMatcher m(cg, std::nullopt, true, 32);
      EXPECT_EQ(m.FindJumpForwardString(), "\"");
      ASSERT_TRUE(m.AcceptString("\"\\u"));
      EXPECT_EQ(
          m.FindJumpForwardString(),
          key == std::string("😀")  ? ""
          : key == std::string("a") ? "0061\""
                                    : "0062\""
      );
      m.Rollback(1);
      ASSERT_TRUE(m.AcceptString("\""));
      ASSERT_TRUE(m.AcceptString(key));
      ASSERT_TRUE(m.AcceptString("\""));
      EXPECT_TRUE(m.IsCompleted());
    }
  }
}

TEST(SharedDecoder, EscapeBoundaryMasksDoNotGrowCache) {
  std::vector<std::string> v;
  for (int i = 0; i < 256; i++) v.emplace_back(1, char(i));
  for (auto s :
       {"eame\":1}",
        "Eame\":1}",
        "eame\":\"s\"}",
        "eame\"x",
        "eame\"",
        "eame\":",
        "eame\":1}x",
        "e\\u0061me\":1}",
        "e\\u0062me\":1}",
        "006eame\":1}",
        "u006eame\":1}",
        "006E",
        "6e",
        "eame",
        "eameX"})
    v.emplace_back(s);
  TokenizerInfo info(v);
  int checks = 0;
  for (bool dynamic : {false, true}) {
    GrammarCompiler compiler(info, 1, false, -1, dynamic);
    auto cg = compiler.CompileJSONSchema(
        R"({"type":"object","properties":{"name":{"type":"integer"}},"required":["name"],"additionalProperties":false})"
    );
    auto restored = CompiledGrammar::DeserializeJSON(cg.SerializeJSON(), info);
    for (auto g : {cg, std::get<CompiledGrammar>(restored)}) {
      size_t before = g->adaptive_token_mask_cache.size();
      for (auto prefix : {"{\"\\", "{\"\\u", "{\"\\u0", "{\"\\u00", "{\"\\u006"}) {
        GrammarMatcher m(g, std::nullopt, true);
        if (!m.AcceptString(prefix)) throw std::runtime_error("prefix");
        int64_t shape = (v.size() + 31) / 32;
        std::vector<int32_t> bits(shape);
        DLTensor mask{};
        mask.data = bits.data();
        mask.device = {kDLCPU, 0};
        mask.ndim = 1;
        mask.dtype = {kDLInt, 32, 1};
        mask.shape = &shape;
        m.FillNextTokenBitmask(&mask);
        for (int i = 0; i < (int)v.size(); i++) {
          GrammarMatcher test(g, std::nullopt, true);
          test.AcceptString(prefix);
          bool bit = (uint32_t(bits[i / 32]) >> (i % 32)) & 1;
          if (bit != test.AcceptToken(i))
            throw std::runtime_error(std::string(prefix) + " id " + std::to_string(i));
          checks++;
        }
      }
      if (before != g->adaptive_token_mask_cache.size())
        throw std::runtime_error("ordinary cache grew");
      EXPECT_FALSE(g->json_escape_masks.empty());
      for (const auto& kv : g->adaptive_token_mask_cache)
        if (kv.first.sub_element_id) throw std::runtime_error("escape mask materialized");
    }
  }
  EXPECT_GT(checks, 0);
}

TEST(JSONStringLiteral, OrdinaryGraphAndLazyPhases) {
  std::vector<std::string> v;
  for (int i = 0; i < 256; ++i) v.emplace_back(1, char(i));
  for (bool dynamic : {false, true}) {
    GrammarCompiler c(TokenizerInfo(v), 1, true, -1, dynamic);
    auto g = c.CompileGrammar(Grammar::FromEBNF("root ::= JSONStringLiteral(\"face\")"));
    EXPECT_TRUE(g->json_escape_masks.empty());
    EXPECT_EQ(g.GetGrammar()->complete_fsm.NumStates(), 7);
    const auto& graph = g.GetGrammar()->complete_fsm;
    int labels = 0;
    for (int state = 0; state < graph.NumStates(); ++state) {
      auto row = graph.GetEdges(state);
      auto views = SplitJSONEdges(row);
      EXPECT_EQ(views.ordinary.begin(), row.begin());
      EXPECT_EQ(views.ordinary.end(), views.escapes.begin());
      EXPECT_EQ(views.escapes.end(), row.end());
      for (const auto& edge : views.ordinary) EXPECT_LT(edge.min, kJSONScalarEdgeBase);
      for (const auto& edge : views.escapes) EXPECT_GE(edge.min, kJSONScalarEdgeBase);
      labels += views.escapes.size();
    }
    EXPECT_EQ(labels, 4);
    CheckLiteral(g, "\"face\"", v.size());
    EXPECT_TRUE(g->json_escape_masks.empty());
    CheckLiteral(g, "\"\\u0066ace\"", v.size());
    EXPECT_FALSE(g->json_escape_masks.empty());
    auto n = g->json_escape_masks.size();
    CheckLiteral(g, "\"\\u0066ace\"", v.size());
    EXPECT_EQ(g->json_escape_masks.size(), n);
    auto ordinary = c.CompileGrammar(Grammar::FromEBNF("root ::= \"\\\"face\\\"\""));
    GrammarMatcher m(ordinary, std::nullopt, true);
    EXPECT_FALSE(m.AcceptString("\"\\u0066ace\""));
    auto other = c.CompileGrammar(Grammar::FromEBNF("root ::= JSONStringLiteral(\"fade\")"));
    CheckLiteral(other, "\"\\u0066ade\"", v.size());
  }
}

TEST(JSONStringLiteral, ConcurrentLazyEscapeMasks) {
  std::vector<std::string> v;
  for (int i = 0; i < 256; ++i) v.emplace_back(1, char(i));
  GrammarCompiler compiler(TokenizerInfo(v), 1, true);
  auto cg = compiler.CompileGrammar(Grammar::FromEBNF("root ::= JSONStringLiteral(\"face\")"));
  size_t normal_count = cg->adaptive_token_mask_cache.size();
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&] {
      for (int k = 0; k < 10; ++k) CheckLiteral(cg, "\"\\u0066\\u0061ce\"", v.size());
    });
  }
  for (auto& t : threads) t.join();
  EXPECT_EQ(cg->adaptive_token_mask_cache.size(), normal_count);
  EXPECT_FALSE(cg->json_escape_masks.empty());
}

TEST(JSONStringLiteral, InlineAlternativesPreserveEscapeIdentity) {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) vocab.emplace_back(1, char(i));
  TokenizerInfo info(vocab);
  for (bool dynamic : {false, true}) {
    GrammarCompiler compiler(info, 1, true, -1, dynamic);
    auto grammar = Grammar::FromEBNF(
        R"(root ::= "{" (JSONStringLiteral("ab") | JSONStringLiteral("ac")) ":1}")"
    );
    auto compiled = compiler.CompileGrammar(grammar);
    auto canonical =
        compiler.CompileGrammar(Grammar::FromEBNF(R"(root ::= "{" ("\"ab\"" | "\"ac\"") ":1}")"));
    EXPECT_EQ(compiled.GetGrammar()->NumRules(), canonical.GetGrammar()->NumRules());
    for (auto text :
         {R"({"ab":1})",
          R"({"ac":1})",
          R"({"\u0061b":1})",
          R"({"a\u0063":1})",
          R"({"\u0061\u0062":1})"}) {
      CheckLiteral(compiled, text, vocab.size());
    }
    auto serialized = CompiledGrammar::DeserializeJSON(compiled.SerializeJSON(), info);
    ASSERT_TRUE(std::holds_alternative<CompiledGrammar>(serialized));
    CheckLiteral(std::get<CompiledGrammar>(serialized), R"({"\u0061\u0063":1})", vocab.size());

    // An ordinary alternative must not acquire the escaped spelling of a neighboring literal.
    auto mixed =
        compiler.CompileGrammar(Grammar::FromEBNF(R"(root ::= JSONStringLiteral("ab") | "\"a\"")"));
    CheckLiteral(mixed, R"("a")", vocab.size());
    CheckLiteral(mixed, R"("\u0061b")", vocab.size());
    for (auto text : {R"("\u0061")", R"("ad")", R"("\u0061d")"}) {
      GrammarMatcher matcher(mixed, std::nullopt, true);
      EXPECT_FALSE(matcher.AcceptString(text) && matcher.IsCompleted());
    }
    // Identical canonical bytes do not imply identical escape semantics for the rule cache.
    auto ordinary = compiler.CompileGrammar(Grammar::FromEBNF(R"(root ::= "{\"ab\":1}")"));
    GrammarMatcher matcher(ordinary, std::nullopt, true);
    EXPECT_FALSE(matcher.AcceptString(R"({"\u0061b":1})"));
  }
}

TEST(JSONEscapeRange, PrefixMasksAndRoundtrip) {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) vocab.emplace_back(1, char(i));
  TokenizerInfo info(vocab);
  for (auto bad : {"JSONEscapeRange(-1, 1)", "JSONEscapeRange(2, 1)", "JSONEscapeRange(0, 65536)"})
    EXPECT_THROW(Grammar::FromEBNF(std::string("root ::= ") + bad), std::exception);
  for (bool dynamic : {false, true}) {
    GrammarCompiler compiler(info, 1, true, -1, dynamic);
    auto grammar = Grammar::FromEBNF(
        R"(root ::= JSONEscapeRange(97, 97) "!" | JSONEscapeRange(97, 98) "?" | "x")"
    );
    auto compiled = compiler.CompileGrammar(Grammar::FromEBNF(grammar.ToString()));
    EXPECT_TRUE(compiled->json_escape_masks.empty());
    GrammarMatcher prefix(compiled, std::nullopt, true);
    ASSERT_TRUE(prefix.AcceptString("\\"));
    EXPECT_EQ(prefix.FindJumpForwardString(), "u006");
    auto restored = CompiledGrammar::DeserializeJSON(compiled.SerializeJSON(), info);
    ASSERT_TRUE(std::holds_alternative<CompiledGrammar>(restored));
    for (auto cg : {compiled, std::get<CompiledGrammar>(restored)}) {
      for (auto good : {"\\u0061!", "\\u0061?", "\\u0062?", "x"})
        CheckLiteral(cg, good, vocab.size());
      for (auto bad : {"\\u0062!", "\\u0063", "\\u0g", "\\x", "\\t", "a!"}) {
        GrammarMatcher m(cg, std::nullopt, true);
        EXPECT_FALSE(m.AcceptString(bad)) << bad;
      }
    }
    auto any = compiler.CompileGrammar("root ::= JSONEscapeRange(0, 65535)");
    CheckLiteral(any, "\\u1234", vocab.size());
    auto size = any->json_escape_masks.size();
    CheckLiteral(any, "\\uFECa", vocab.size());
    EXPECT_EQ(any->json_escape_masks.size(), size);
    CheckLiteral(any, "\\t", vocab.size());
  }
}

TEST(JSONEscapeRange, AdditionalKeyFallback) {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) vocab.emplace_back(1, char(i));
  for (bool dynamic : {false, true}) {
    GrammarCompiler compiler(TokenizerInfo(vocab), 1, false, -1, dynamic);
    auto cg = compiler.CompileJSONSchema(
        R"({"type":"object","properties":{"a":{"type":"integer"},"a😀":{"type":"integer"}},"additionalProperties":{"type":"string"}})"
    );
    CheckLiteral(cg, R"({"b":"s"})", vocab.size());
    EXPECT_TRUE(cg->json_escape_masks.empty());
    CheckLiteral(cg, R"({"\u0062":"s"})", vocab.size());
    EXPECT_FALSE(cg->json_escape_masks.empty());
    CheckLiteral(cg, R"({"a\uD83d\uDE00":1})", vocab.size());
    CheckLiteral(cg, R"({"a\uD83d\uDE01":"s"})", vocab.size());
    for (auto text : {R"({"\u0061":"s"})", R"({"a\uD83d\uDE00":"s"})", R"({"\u4ZZZ":1})"}) {
      GrammarMatcher m(cg, std::nullopt, true);
      EXPECT_FALSE(m.AcceptString(text)) << text;
    }
  }
}

TEST(JSONEscapeRange, SuffixStopUsesBytePaths) {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) vocab.emplace_back(1, char(i));
  GrammarCompiler compiler(TokenizerInfo(vocab), 1, false);
  GrammarBuilder builder;
  int root = builder.AddRule("root", builder.AddJSONEscapeRange(10, 0xafff));
  GrammarBuilder::SuffixStopInfo suffix;
  suffix.hidden_suffix_bytes = 1;
  builder.UpdateSuffixStopInfo(root, suffix);
  auto compiled = compiler.CompileGrammar(builder.Get("root"));
  ASSERT_TRUE(compiled.GetGrammar()->HasSuffixStopInfo());
  const auto& fsm = compiled.GetGrammar()->complete_fsm;
  for (int i = 0; i < fsm.NumStates(); ++i)
    for (auto edge : fsm.GetEdges(i)) EXPECT_LE(edge.max, 255);
  for (auto text : {"\\n", "\\u000a", "\\u0Bec", "\\uAffF"})
    CheckLiteral(compiled, text, vocab.size());
  for (auto text : {"\\t", "\\u0009", "\\ub000", "\\uX"}) {
    GrammarMatcher matcher(compiled, std::nullopt, true);
    EXPECT_FALSE(matcher.AcceptString(text));
  }
}
