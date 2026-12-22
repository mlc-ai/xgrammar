#include <gtest/gtest.h>
#include <xgrammar/xgrammar.h>

#include <optional>
#include <string>
#include <vector>

namespace xgrammar {
namespace {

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

TEST(JSONTest, SiblingConstraintsBesideEnumConstAndRef) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);

  constexpr const char* kEnumMaxSchema = R"({
    "type": "integer",
    "enum": [1, 2, 30],
    "maximum": 10
  })";
  auto enum_max = compiler.CompileJSONSchema(kEnumMaxSchema, true, std::nullopt, std::nullopt, true);
  EXPECT_TRUE(MatchesEntireString(enum_max, "1"));
  EXPECT_TRUE(MatchesEntireString(enum_max, "2"));
  EXPECT_FALSE(MatchesEntireString(enum_max, "30"));

  constexpr const char* kConstPatternMismatch = R"({
    "type": "string",
    "const": "ABC",
    "pattern": "^[a-z]+$"
  })";
  EXPECT_THROW(
      compiler.CompileJSONSchema(kConstPatternMismatch, true, std::nullopt, std::nullopt, true),
      std::exception
  );

  constexpr const char* kConstPatternMatch = R"({
    "type": "string",
    "const": "abc",
    "pattern": "^[a-z]+$"
  })";
  auto const_ok =
      compiler.CompileJSONSchema(kConstPatternMatch, true, std::nullopt, std::nullopt, true);
  EXPECT_TRUE(MatchesEntireString(const_ok, R"("abc")"));

  constexpr const char* kRefMaxLen = R"({
    "$defs": {"s": {"type": "string"}},
    "$ref": "#/$defs/s",
    "maxLength": 2
  })";
  auto ref_maxlen = compiler.CompileJSONSchema(kRefMaxLen, true, std::nullopt, std::nullopt, true);
  EXPECT_TRUE(MatchesEntireString(ref_maxlen, R"("ab")"));
  EXPECT_FALSE(MatchesEntireString(ref_maxlen, R"("abcd")"));

  constexpr const char* kRefObjectProps = R"({
    "$defs": {"o": {"type": "object"}},
    "$ref": "#/$defs/o",
    "properties": {"a": {"type": "integer"}},
    "required": ["a"],
    "additionalProperties": false
  })";
  auto ref_obj = compiler.CompileJSONSchema(kRefObjectProps, true, std::nullopt, std::nullopt, true);
  EXPECT_TRUE(MatchesEntireString(ref_obj, R"({"a": 1})"));
  EXPECT_FALSE(MatchesEntireString(ref_obj, "{}"));
}

}  // namespace
}  // namespace xgrammar
