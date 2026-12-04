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

TEST(JSONTest, PropertyNamesPatternWithLengthBounds) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);

  auto bounded = compiler.CompileJSONSchema(
      R"({"type":"object","propertyNames":{"pattern":"^a+$","minLength":1,"maxLength":2}})"
  );
  EXPECT_TRUE(MatchesEntireString(bounded, "{}"));
  EXPECT_TRUE(MatchesEntireString(bounded, R"({"a":1})"));
  EXPECT_TRUE(MatchesEntireString(bounded, R"({"aa":1})"));
  EXPECT_FALSE(MatchesEntireString(bounded, R"({"":1})"));
  EXPECT_FALSE(MatchesEntireString(bounded, R"({"aaa":1})"));

  // Unsatisfiable propertyNames still permits {} and must not accept a dead-end opening quote.
  GrammarCompiler token_compiler(TokenizerInfo(std::vector<std::string>{"{", "}", "\""}), 1, false);
  auto unsat_keys = token_compiler.CompileJSONSchema(
      R"({"type":"object","propertyNames":{"pattern":"^a{5}$","maxLength":2}})"
  );
  EXPECT_TRUE(MatchesEntireString(unsat_keys, "{}"));
  EXPECT_FALSE(MatchesEntireString(unsat_keys, R"({"aa":1})"));
  GrammarMatcher matcher(unsat_keys, std::nullopt, true);
  EXPECT_TRUE(matcher.AcceptString("{"));
  EXPECT_FALSE(matcher.AcceptString("\""));
  EXPECT_TRUE(matcher.AcceptString("}"));
  EXPECT_TRUE(matcher.IsTerminated());
}

TEST(JSONTest, StringPatternAndFormatWithLengthBounds) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);

  auto alt = compiler.CompileJSONSchema(
      R"({"type":"string","pattern":"^(cat|dog|ox)+$","minLength":3,"maxLength":5})"
  );
  EXPECT_TRUE(MatchesEntireString(alt, R"("cat")"));
  EXPECT_TRUE(MatchesEntireString(alt, R"("oxox")"));
  EXPECT_TRUE(MatchesEntireString(alt, R"("catox")"));
  EXPECT_FALSE(MatchesEntireString(alt, R"("ox")"));
  EXPECT_FALSE(MatchesEntireString(alt, R"("catdog")"));

  // UTF-8 multi-byte and supplementary codepoints count by Unicode codepoint, not UTF-8 byte.
  auto utf8 = compiler.CompileJSONSchema(
      "{\"type\":\"string\",\"pattern\":\"^[\xc3\xa4\xf0\x9f\x98\x80]+$\","
      "\"minLength\":2,\"maxLength\":2}"
  );
  EXPECT_FALSE(MatchesEntireString(utf8, "\"\xc3\xa4\""));
  EXPECT_TRUE(MatchesEntireString(utf8, "\"\xc3\xa4\xf0\x9f\x98\x80\""));
  EXPECT_TRUE(MatchesEntireString(utf8, "\"\xf0\x9f\x98\x80\xf0\x9f\x98\x80\""));
  EXPECT_FALSE(MatchesEntireString(utf8, "\"\xf0\x9f\x98\x80\xf0\x9f\x98\x80\xf0\x9f\x98\x80\""));

  // JSON escapes inside built-in formats count by decoded character length.
  auto jp =
      compiler.CompileJSONSchema(R"({"type":"string","format":"json-pointer","maxLength":2})");
  EXPECT_TRUE(MatchesEntireString(jp, R"("/a")"));
  EXPECT_TRUE(MatchesEntireString(jp, R"("/\n")"));
  EXPECT_TRUE(MatchesEntireString(jp, R"("/\u0000")"));
  EXPECT_FALSE(MatchesEntireString(jp, R"("/ab")"));
  EXPECT_FALSE(MatchesEntireString(jp, R"("/\n\n")"));

  // Large repetition bounds use the linear-chain Repeat fast path without state blowup.
  auto large = compiler.CompileJSONSchema(
      R"({"type":"string","pattern":"^[a-z][a-z0-9_]*$","minLength":2,"maxLength":50000})"
  );
  EXPECT_FALSE(MatchesEntireString(large, R"("a")"));
  EXPECT_TRUE(MatchesEntireString(large, R"("a0")"));
}

}  // namespace
}  // namespace xgrammar
