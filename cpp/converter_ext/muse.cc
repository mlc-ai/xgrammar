/*!
 *  Copyright (c) 2024 by Contributors
 * \file xgrammar/converter_ext/muse.cc
 * \brief Muse ATEM XML parameter format and attribute escaping.
 */
#include <array>
#include <string>
#include <utility>

#include "../json_schema_converter_ext.h"
#include "../support/json_parse.h"

namespace xgrammar {
namespace converter_ext {

XMLWrapper GetMuseXMLWrapper() {
  return {"<atem:parameter name=\"", "\">", "", "</atem:parameter>"};
}

namespace {

// Replace every non-overlapping occurrence of `from`, scanning left to right like Jinja's
// `replace` filter.
std::string ReplaceAll(const std::string& text, const std::string& from, const std::string& to) {
  std::string result;
  result.reserve(text.size());
  size_t start = 0;
  for (size_t pos = text.find(from); pos != std::string::npos; pos = text.find(from, start)) {
    result.append(text, start, pos - start);
    result += to;
    start = pos + from.size();
  }
  result.append(text, start, std::string::npos);
  return result;
}

}  // namespace

std::string EscapeMuseAttrValue(const std::string& value) {
  // The chat template's esc_attr: esc, then esc_header, then the XML attribute entities, applied
  // in this order.
  static const std::array<std::pair<const char*, const char*>, 11> kReplacements = {{
      // esc: break special tokens and media placeholders.
      {"<|", "< |"},
      {"<image>", "< image>"},
      {"<video>", "< video>"},
      {"<audio>", "< audio>"},
      // esc_header: keep the attribute on one line.
      {"\r", " "},
      {"\n", " "},
      // esc_attr: XML attribute entities.
      {"&", "&amp;"},
      {"\"", "&quot;"},
      {"'", "&#39;"},
      {"<", "&lt;"},
      {">", "&gt;"},
  }};
  std::string escaped = value;
  for (const auto& [from, to] : kReplacements) {
    escaped = ReplaceAll(escaped, from, to);
  }
  return escaped;
}

}  // namespace converter_ext

int32_t XMLToolCallingConverter::FormatMuseValue(
    const SchemaSpecPtr& schema, int32_t value_rule_id, const std::string& rule_name
) {
  // Raw string values in muse_xml preserve surrounding whitespace, so only non-string
  // values and non-string union/enum alternatives may be padded.
  const bool composite = schema && (std::holds_alternative<RefSpec>(schema->spec) ||
                                    std::holds_alternative<AnyOfSpec>(schema->spec) ||
                                    std::holds_alternative<OneOfSpec>(schema->spec) ||
                                    std::holds_alternative<TypeArraySpec>(schema->spec) ||
                                    std::holds_alternative<AllOfSpec>(schema->spec));
  int32_t formatted_rule = -1;
  if (composite) {
    auto it = muse_formatted_value_rules_.find(value_rule_id);
    if (it != muse_formatted_value_rules_.end()) return RuleRef(it->second);
    formatted_rule = builder_.AddEmptyRuleWithHint(rule_name + "_formatted_value");
    // Publish the placeholder before descending through recursive schema alternatives.
    muse_formatted_value_rules_[value_rule_id] = formatted_rule;
  }
  auto finish = [&](int32_t body) {
    if (formatted_rule == -1) return body;
    builder_.UpdateRuleBody(formatted_rule, body);
    return RuleRef(formatted_rule);
  };
  if (schema) {
    if (const auto* ref = std::get_if<RefSpec>(&schema->spec)) {
      auto resolved = ResolveRefRejectingCycles(*ref, rule_name);
      return finish(FormatMuseValue(resolved, CreateRule(resolved, rule_name + "_value"), rule_name)
      );
    }
    const std::vector<SchemaSpecPtr>* options = nullptr;
    if (const auto* any = std::get_if<AnyOfSpec>(&schema->spec)) options = &any->options;
    if (const auto* one = std::get_if<OneOfSpec>(&schema->spec)) options = &one->options;
    if (const auto* types = std::get_if<TypeArraySpec>(&schema->spec))
      options = &types->type_schemas;
    if (const auto* all = std::get_if<AllOfSpec>(&schema->spec); all && all->schemas.size() == 1) {
      options = &all->schemas;
    }
    if (options) {
      std::vector<int32_t> choices;
      choices.reserve(options->size());
      for (size_t i = 0; i < options->size(); ++i) {
        const auto& option = (*options)[i];
        auto name = rule_name + "_value_" + std::to_string(i);
        choices.push_back(FormatMuseValue(option, CreateRule(option, name), name));
      }
      return finish(Choice(choices));
    }
    if (std::holds_alternative<StringSpec>(schema->spec)) {
      return finish(RuleRef(value_rule_id));
    }
    if (const auto* cnst = std::get_if<ConstSpec>(&schema->spec)) {
      picojson::value value;
      if (ParseJSON(value, cnst->json_value).empty() && value.is<std::string>()) {
        return finish(RuleRef(value_rule_id));
      }
    }
    if (const auto* enm = std::get_if<EnumSpec>(&schema->spec)) {
      std::vector<int32_t> choices;
      choices.reserve(enm->json_values.size());
      for (const auto& json_value : enm->json_values) {
        int32_t alt = GenerateConst(ConstSpec{json_value}, rule_name);
        picojson::value value;
        if (ParseJSON(value, json_value).empty() && value.is<std::string>()) {
          choices.push_back(alt);
        } else {
          choices.push_back(Sequence({WhitespaceExpression(), alt, WhitespaceExpression()}));
        }
      }
      return finish(Choice(choices));
    }
  }
  if (value_rule_id == builder_.GetRuleId(kXMLString)) return finish(RuleRef(value_rule_id));
  return finish(Sequence({WhitespaceExpression(), RuleRef(value_rule_id), WhitespaceExpression()}));
}

}  // namespace xgrammar
