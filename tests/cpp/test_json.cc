#include <gtest/gtest.h>
#include <xgrammar/xgrammar.h>

#include <optional>
#include <string>
#include <vector>

namespace xgrammar {
namespace {

TEST(JSONTest, PatternKeysAcceptDecodedEscapeSpellings) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  auto compiled = compiler.CompileJSONSchema(
      R"({"type":"object","patternProperties":{".*":{"type":"string"}},"additionalProperties":false})",
      true
  );
  for (const auto& text :
       {R"({"é":"x"})", R"({"\u00e9":"x"})", R"({"a\"b":"x"})", R"({"a\u0022b":"x"})"}) {
    GrammarMatcher matcher(compiled, std::nullopt, true);
    EXPECT_TRUE(matcher.AcceptString(text) && matcher.IsTerminated()) << text;
  }
}

TEST(JSONTest, PatternKeysKeepDecodedConstraints) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  auto compiled = compiler.CompileJSONSchema(
      R"({"type":"object","patternProperties":{"^[a-c]{2}$":{"type":"string"}},"additionalProperties":false})",
      true
  );
  for (const auto& text : {R"({"ab":"x"})", R"({"\u0061b":"x"})", R"({"\u0061\u0062":"x"})"}) {
    GrammarMatcher matcher(compiled, std::nullopt, true);
    EXPECT_TRUE(matcher.AcceptString(text) && matcher.IsTerminated()) << text;
  }
  for (const auto& text :
       {R"({"ad":"x"})", R"({"a\u0064":"x"})", R"({"\u0061":"x"})", R"({"ab":1})"}) {
    GrammarMatcher matcher(compiled, std::nullopt, true);
    EXPECT_FALSE(matcher.AcceptString(text) && matcher.IsTerminated()) << text;
  }
}

TEST(JSONTest, PatternStringsCountDecodedCodepoints) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  auto compiled = compiler.CompileJSONSchema(R"({"type":"string","pattern":"^[\\s\\S]$"})", true);
  for (const auto& text :
       {R"("a")",
        R"("\u0061")",
        R"("\u00E9")",
        R"("é")",
        R"("\n")",
        R"("\"")",
        R"("\\")",
        R"("\/")",
        R"("😀")",
        R"("\uD83d\uDe00")"}) {
    GrammarMatcher matcher(compiled, std::nullopt, true);
    for (char byte : std::string(text))
      EXPECT_TRUE(matcher.AcceptString(std::string(1, byte))) << text;
    EXPECT_TRUE(matcher.IsTerminated()) << text;
  }
  for (const auto& text : std::vector<std::string>{
           R"("")", R"("ab")", R"("\u0061b")", R"("\q")", R"("\uXYZ0")", std::string("\"a\n\"")
       }) {
    GrammarMatcher matcher(compiled, std::nullopt, true);
    EXPECT_FALSE(matcher.AcceptString(text) && matcher.IsTerminated()) << text;
  }
}

bool MatchesEntireString(const CompiledGrammar& grammar, const std::string& input) {
  GrammarMatcher matcher(grammar, std::nullopt, /*terminate_without_stop_token=*/true);
  return matcher.AcceptString(input) && matcher.IsTerminated();
}

TEST(JSONTest, BuiltinGrammarAcceptsAllRFCWhitespace) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  auto compiled = compiler.CompileBuiltinJSONGrammar();

  EXPECT_TRUE(MatchesEntireString(compiled, "{\r\"value\"\r:\r3\r}"));
  EXPECT_TRUE(MatchesEntireString(compiled, "{\r\n\"value\"\r\n:\r\n3\r\n}"));
  EXPECT_TRUE(MatchesEntireString(compiled, "{ \t\r\n\"value\"\n\r\t :\r 3\t\n}"));
}

TEST(JSONTest, JSONSchemaCarriageReturnWhitespaceModes) {
  constexpr const char* kSchema = R"({
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": false
  })";
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);

  auto flexible = compiler.CompileJSONSchema(kSchema, /*any_whitespace=*/true);
  EXPECT_TRUE(MatchesEntireString(flexible, "{\r\"value\"\r:\r3\r}"));
  EXPECT_TRUE(MatchesEntireString(flexible, "{\r\n\"value\"\r\n:\r\n3\r\n}"));
  EXPECT_TRUE(MatchesEntireString(flexible, "{ \t\r\n\"value\"\n\r\t :\r 3\t\n}"));

  auto fixed = compiler.CompileJSONSchema(kSchema, /*any_whitespace=*/false);
  EXPECT_TRUE(MatchesEntireString(fixed, R"({"value": 3})"));
  EXPECT_FALSE(MatchesEntireString(fixed, "{\r\"value\"\r:\r3\r}"));

  auto capped = compiler.CompileJSONSchema(
      kSchema,
      /*any_whitespace=*/true,
      /*indent=*/std::nullopt,
      /*separators=*/std::nullopt,
      /*strict_mode=*/true,
      /*max_whitespace_cnt=*/2
  );
  EXPECT_TRUE(MatchesEntireString(capped, "{\r\n\"value\"\r:\t3\n\r}"));
  EXPECT_FALSE(MatchesEntireString(capped, "{\r\n\r\"value\": 3}"));
}

}  // namespace
}  // namespace xgrammar
