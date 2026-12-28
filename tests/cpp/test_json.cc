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

namespace {

std::string CompileOneOfAndCaptureStderr(const std::string& schema) {
  testing::internal::CaptureStderr();
  auto grammar = Grammar::FromJSONSchema(schema, /*any_whitespace=*/false);
  std::string stderr_output = testing::internal::GetCapturedStderr();
  EXPECT_FALSE(grammar.IsNull());
  return stderr_output;
}

bool HasOneOfFallbackWarning(const std::string& schema) {
  return CompileOneOfAndCaptureStderr(schema).find("falling back to anyOf semantics") !=
         std::string::npos;
}

std::string BuildConstOneOfSchema(int count, bool collide_last) {
  std::string schema = R"({"oneOf":[)";
  for (int i = 0; i < count; ++i) {
    if (i > 0) schema += ',';
    int value = (collide_last && i == count - 1) ? 0 : i;
    schema += R"({"const":"v)" + std::to_string(value) + R"("})";
  }
  schema += "]}";
  return schema;
}

std::string BuildDiscriminatedOneOfSchema(int count, bool collide_last) {
  std::string schema = R"({"oneOf":[)";
  for (int i = 0; i < count; ++i) {
    if (i > 0) schema += ',';
    int value = (collide_last && i == count - 1) ? 0 : i;
    schema += R"({"type":"object","required":["kind"],"properties":{"kind":{"const":"k)" +
              std::to_string(value) + R"("}}})";
  }
  schema += "]}";
  return schema;
}

}  // namespace

TEST(JSONTest, OneOfDisjointnessLargeSchemas) {
  EXPECT_FALSE(HasOneOfFallbackWarning(BuildConstOneOfSchema(4000, /*collide_last=*/false)));
  EXPECT_TRUE(HasOneOfFallbackWarning(BuildConstOneOfSchema(4000, /*collide_last=*/true)));
  EXPECT_FALSE(
      HasOneOfFallbackWarning(BuildDiscriminatedOneOfSchema(4000, /*collide_last=*/false))
  );
  EXPECT_TRUE(HasOneOfFallbackWarning(BuildDiscriminatedOneOfSchema(4000, /*collide_last=*/true)));
}

TEST(JSONTest, OneOfDisjointnessEdgeCases) {
  // Large 64-bit integers remain exact; mixing int64 and double stays conservative.
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":1},{"const":2}]})"));
  EXPECT_FALSE(HasOneOfFallbackWarning(
      R"({"oneOf":[{"type":"object","required":["kind"],"properties":{"kind":{"const":1}}},{"type":"object","required":["kind"],"properties":{"kind":{"const":2}}}]})"
  ));
  EXPECT_FALSE(HasOneOfFallbackWarning(
      R"({"oneOf":[{"const":9007199254740992},{"const":9007199254740993}]})"
  ));
  EXPECT_TRUE(HasOneOfFallbackWarning(
      R"({"oneOf":[{"const":9007199254740993},{"const":9007199254740993.0}]})"
  ));
  EXPECT_TRUE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":1.5},{"const":2.5}]})"));
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":1.5},{"const":"a"}]})"));
  EXPECT_TRUE(HasOneOfFallbackWarning(R"({"oneOf":[{"enum":[1,1.0]},{"const":2}]})"));

  // Boolean and null scalar disjointness.
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":true},{"const":false}]})"));
  EXPECT_TRUE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":true},{"const":true}]})"));
  EXPECT_TRUE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":null},{"const":null}]})"));
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":null},{"const":false}]})"));

  // Duplicate values inside a single arm do not make distinct arms overlap.
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"enum":["a","a"]},{"const":"b"}]})"));

  // Object keys are compared independent of insertion order; distinct int objects stay exact.
  EXPECT_TRUE(
      HasOneOfFallbackWarning(R"({"oneOf":[{"const":{"a":1,"b":2}},{"const":{"b":2,"a":1}}]})")
  );
  EXPECT_FALSE(
      HasOneOfFallbackWarning(R"({"oneOf":[{"const":{"a":1,"b":2}},{"const":{"a":1,"b":3}}]})")
  );
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":{"a,b":1}},{"const":{"a":"b"}}]})"));
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":"a,b"},{"const":["a","b"]}]})"));

  // Nested doubles trigger bounded recursive overlap checking.
  EXPECT_TRUE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":[1,1.5]},{"const":[1,2]}]})"));
  EXPECT_TRUE(
      HasOneOfFallbackWarning(R"({"oneOf":[{"const":{"a":1,"b":1.5}},{"const":{"b":2.5,"a":1}}]})")
  );
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":[1,1.5]},{"const":"a"}]})"));

  // Numeric type arms overlap floats in either arm order; disjoint types do not.
  EXPECT_TRUE(HasOneOfFallbackWarning(R"({"oneOf":[{"type":"integer"},{"const":1.5}]})"));
  EXPECT_TRUE(HasOneOfFallbackWarning(R"({"oneOf":[{"const":1.5},{"type":"integer"}]})"));
  EXPECT_FALSE(HasOneOfFallbackWarning(R"({"oneOf":[{"type":"string"},{"type":"integer"}]})"));

  // Bounded fallback fails closed rather than scanning quadratically.
  std::string large_nested_double = R"({"oneOf":[)";
  for (int i = 0; i < 400; ++i) {
    if (i > 0) large_nested_double += ',';
    if (i == 399) {
      large_nested_double += R"({"const":[1,1.5]})";
    } else {
      large_nested_double += R"({"const":"v)" + std::to_string(i) + R"("})";
    }
  }
  large_nested_double += "]}";
  EXPECT_TRUE(HasOneOfFallbackWarning(large_nested_double));
}

}  // namespace
}  // namespace xgrammar
