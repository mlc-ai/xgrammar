#include <gtest/gtest.h>
#include <xgrammar/xgrammar.h>

#include <optional>
#include <string>
#include <vector>

namespace xgrammar {
namespace {

TEST(JSONTest, StructuredConstantsRespectWhitespace) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  for (const auto& schema : {R"({"const":{"a":1}})", R"({"enum":[{"a":1}]})"}) {
    auto compiled = compiler.CompileJSONSchema(schema, true);
    GrammarMatcher matcher(compiled, std::nullopt, true);
    EXPECT_TRUE(matcher.AcceptString(R"({ "a" : 1 })"));
    EXPECT_TRUE(matcher.IsTerminated());
  }
  for (const auto& schema : {R"({"const":[1,2]})", R"({"enum":[[1,2]]})"}) {
    auto compiled = compiler.CompileJSONSchema(schema, true);
    GrammarMatcher matcher(compiled, std::nullopt, true);
    EXPECT_TRUE(matcher.AcceptString("[1, 2]"));
    EXPECT_TRUE(matcher.IsTerminated());
  }
}

TEST(JSONTest, StructuredConstantControls) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  auto object = compiler.CompileJSONSchema(R"({"const":{"a":1}})", true);
  GrammarMatcher canonical(object, std::nullopt, true);
  EXPECT_TRUE(canonical.AcceptString(R"({"a":1})"));
  EXPECT_TRUE(canonical.IsTerminated());
  GrammarMatcher wrong(object, std::nullopt, true);
  EXPECT_FALSE(wrong.AcceptString(R"({"a":2})"));
  auto array = compiler.CompileJSONSchema(R"({"const":[1,2]})", true);
  GrammarMatcher array_canonical(array, std::nullopt, true);
  EXPECT_TRUE(array_canonical.AcceptString("[1,2]"));
  EXPECT_TRUE(array_canonical.IsTerminated());
  GrammarMatcher array_wrong(array, std::nullopt, true);
  EXPECT_FALSE(array_wrong.AcceptString("[1,3]"));
}

bool MatchesEntireString(const CompiledGrammar& grammar, const std::string& input) {
  GrammarMatcher matcher(grammar, std::nullopt, /*terminate_without_stop_token=*/true);
  return matcher.AcceptString(input) && matcher.IsTerminated();
}

TEST(JSONTest, StructuredConstantsRejectChangedMembers) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  for (bool any_order : {false, true}) {
    auto object = compiler.CompileGrammar(Grammar::FromJSONSchema(
        R"({"const":{"a":1,"b":[true,null]}})",
        true,
        std::nullopt,
        std::nullopt,
        true,
        std::nullopt,
        false,
        any_order
    ));
    EXPECT_TRUE(MatchesEntireString(object, R"({ "a" : 1, "b" : [ true, null ] })"));
    for (const auto& bad :
         {R"({"a":1})",
          R"({"a":1,"b":[true,null],"extra":0})",
          R"({"a":1,"a":1,"b":[true,null]})",
          R"({"a":2,"b":[true,null]})",
          R"({"a":1,"b":[null,true]})",
          R"({"a":1,"b":[true,null,0]})"}) {
      EXPECT_FALSE(MatchesEntireString(object, bad)) << bad;
    }
  }
}

TEST(JSONTest, StructuredConstantFormattingAndEnumAlternatives) {
  GrammarCompiler compiler(TokenizerInfo(std::vector<std::string>{}), 1, false);
  auto fixed = compiler.CompileJSONSchema(R"({"const":{"a":[1,2]}})", false);
  EXPECT_TRUE(MatchesEntireString(fixed, R"({"a":[1,2]})"));
  EXPECT_FALSE(MatchesEntireString(fixed, R"({"a": [1, 2]})"));
  EXPECT_FALSE(MatchesEntireString(fixed, R"({ "a" : [1, 2] })"));
  auto alternatives =
      compiler.CompileJSONSchema(R"({"enum":[{"a":1},{"b":2},[],{},["x y",false]]})", true);
  for (const auto& good :
       {R"({ "a" : 1 })", R"({ "b" : 2 })", "[ ]", "{ }", R"([ "x y", false ])"}) {
    EXPECT_TRUE(MatchesEntireString(alternatives, good)) << good;
  }
  for (const auto& bad : {R"({"a":2})", R"({"a":1,"b":2})", R"(["xy",false])"}) {
    EXPECT_FALSE(MatchesEntireString(alternatives, bad)) << bad;
  }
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
