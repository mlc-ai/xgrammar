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

TEST(JSONTest, NumberBoundsAcceptScientificNotation) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);

  constexpr const char* kOpenIntervalSchema = R"({
    "type": "object",
    "properties": {"x": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 10}},
    "required": ["x"],
    "additionalProperties": false
  })";
  auto open_interval = compiler.CompileJSONSchema(
      kOpenIntervalSchema, /*any_whitespace=*/true, std::nullopt, std::nullopt, /*strict_mode=*/true
  );
  EXPECT_TRUE(MatchesEntireString(open_interval, R"({"x": 1e-3})"));
  EXPECT_TRUE(MatchesEntireString(open_interval, R"({"x": 2.5E-2})"));
  EXPECT_TRUE(MatchesEntireString(open_interval, R"({"x": 5e0})"));
  EXPECT_TRUE(MatchesEntireString(open_interval, R"({"x": 0.5e1})"));
  EXPECT_TRUE(MatchesEntireString(open_interval, R"({"x": 1e-12})"));
  EXPECT_FALSE(MatchesEntireString(open_interval, R"({"x": 0})"));
  EXPECT_FALSE(MatchesEntireString(open_interval, R"({"x": 0e-3})"));
  EXPECT_FALSE(MatchesEntireString(open_interval, R"({"x": 1e1})"));
  EXPECT_FALSE(MatchesEntireString(open_interval, R"({"x": 10000e-3})"));
  EXPECT_FALSE(MatchesEntireString(open_interval, R"({"x": 2e1})"));
  EXPECT_FALSE(MatchesEntireString(open_interval, R"({"x": -1e-3})"));

  constexpr const char* kClosedNegativeSchema = R"({
    "type": "number",
    "minimum": -10,
    "maximum": -0.5
  })";
  auto closed_neg = compiler.CompileJSONSchema(kClosedNegativeSchema);
  EXPECT_TRUE(MatchesEntireString(closed_neg, "-5e-1"));
  EXPECT_TRUE(MatchesEntireString(closed_neg, "-1E1"));
  EXPECT_TRUE(MatchesEntireString(closed_neg, "-2.5e0"));
  EXPECT_FALSE(MatchesEntireString(closed_neg, "-1e-3"));
  EXPECT_FALSE(MatchesEntireString(closed_neg, "-1.5e1"));
  EXPECT_FALSE(MatchesEntireString(closed_neg, "0e0"));

  constexpr const char* kLowerOpenEndedSchema = R"({
    "type": "number",
    "minimum": 5e18
  })";
  auto lower_large = compiler.CompileJSONSchema(kLowerOpenEndedSchema);
  EXPECT_TRUE(MatchesEntireString(lower_large, "5e18"));
  EXPECT_TRUE(MatchesEntireString(lower_large, "6e18"));
  EXPECT_TRUE(MatchesEntireString(lower_large, "1e20"));
  EXPECT_FALSE(MatchesEntireString(lower_large, "4e18"));
  EXPECT_FALSE(MatchesEntireString(lower_large, "1e-3"));
}

}  // namespace
}  // namespace xgrammar
