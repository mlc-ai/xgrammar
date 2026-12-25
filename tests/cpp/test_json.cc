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

TEST(JSONTest, FormatIPv4RejectsLeadingZeros) {
  constexpr const char* kSchema = R"({"type": "string", "format": "ipv4"})";
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  for (bool strict_mode : {true, false}) {
    auto compiled = compiler.CompileJSONSchema(
        kSchema, /*any_whitespace=*/true, std::nullopt, std::nullopt, strict_mode
    );
    EXPECT_TRUE(MatchesEntireString(compiled, R"("0.0.0.0")"));
    EXPECT_TRUE(MatchesEntireString(compiled, R"("10.0.0.255")"));
    EXPECT_TRUE(MatchesEntireString(compiled, R"("192.168.1.1")"));
    EXPECT_TRUE(MatchesEntireString(compiled, R"("255.255.255.255")"));

    EXPECT_FALSE(MatchesEntireString(compiled, R"("00.00.00.00")"));
    EXPECT_FALSE(MatchesEntireString(compiled, R"("000.000.000.000")"));
    EXPECT_FALSE(MatchesEntireString(compiled, R"("004.93.92.89")"));
    EXPECT_FALSE(MatchesEntireString(compiled, R"("01.2.3.4")"));
    EXPECT_FALSE(MatchesEntireString(compiled, R"("192.168.01.1")"));
    EXPECT_FALSE(MatchesEntireString(compiled, R"("256.0.0.1")"));
  }
}

TEST(JSONTest, FormatDateAndDateTimeValidateCalendarDates) {
  constexpr const char* kDateSchema = R"({"type": "string", "format": "date"})";
  constexpr const char* kDateTimeSchema = R"({"type": "string", "format": "date-time"})";
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  for (bool strict_mode : {true, false}) {
    auto date_compiled = compiler.CompileJSONSchema(
        kDateSchema, /*any_whitespace=*/true, std::nullopt, std::nullopt, strict_mode
    );
    EXPECT_TRUE(MatchesEntireString(date_compiled, R"("0000-02-29")"));
    EXPECT_TRUE(MatchesEntireString(date_compiled, R"("2000-02-29")"));
    EXPECT_TRUE(MatchesEntireString(date_compiled, R"("2024-02-29")"));
    EXPECT_TRUE(MatchesEntireString(date_compiled, R"("2025-02-28")"));
    EXPECT_TRUE(MatchesEntireString(date_compiled, R"("2025-04-30")"));
    EXPECT_TRUE(MatchesEntireString(date_compiled, R"("2025-01-31")"));

    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("2025-02-29")"));
    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("1900-02-29")"));
    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("2100-02-29")"));
    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("2025-02-30")"));
    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("2025-02-31")"));
    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("2025-04-31")"));
    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("2025-06-31")"));
    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("2025-09-31")"));
    EXPECT_FALSE(MatchesEntireString(date_compiled, R"("2025-11-31")"));

    auto dt_compiled = compiler.CompileJSONSchema(
        kDateTimeSchema, /*any_whitespace=*/true, std::nullopt, std::nullopt, strict_mode
    );
    EXPECT_TRUE(MatchesEntireString(dt_compiled, R"("2024-02-29T12:00:00Z")"));
    EXPECT_TRUE(MatchesEntireString(dt_compiled, R"("2000-02-29T23:59:60.5+02:00")"));
    EXPECT_FALSE(MatchesEntireString(dt_compiled, R"("2025-02-30T12:00:00Z")"));
    EXPECT_FALSE(MatchesEntireString(dt_compiled, R"("2025-02-29T12:00:00Z")"));
    EXPECT_FALSE(MatchesEntireString(dt_compiled, R"("1900-02-29T12:00:00Z")"));
    EXPECT_FALSE(MatchesEntireString(dt_compiled, R"("2025-04-31T12:00:00Z")"));
  }
}

}  // namespace
}  // namespace xgrammar
