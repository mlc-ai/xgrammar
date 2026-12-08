// Copyright (c) 2026 by Contributors
// 0.2.8 keeps SchemaParser translation-unit-private. Compile the unmodified,
// pinned provider here so both converters share its parsed nodes and resolver.
// clang-format off
#include "json_schema_converter.cc"
#include "parameter_grammar.h"
#include "depth_limit.h"
// clang-format on

namespace xgrammar::dlm {
namespace {
using Json = picojson::value;
void Unsupported(const std::string& path, const std::string& keyword) {
  throw XGrammarError("Unsupported XGrammar 0.2.8 assertion at " + path + ": " + keyword);
}

bool IsAssertion(const std::string& key) {
  static const std::unordered_set<std::string> keywords{
      "$ref",
      "type",
      "const",
      "enum",
      "anyOf",
      "oneOf",
      "allOf",
      "properties",
      "required",
      "additionalProperties",
      "unevaluatedProperties",
      "propertyNames",
      "patternProperties",
      "minProperties",
      "maxProperties",
      "items",
      "prefixItems",
      "unevaluatedItems",
      "minItems",
      "maxItems",
      "minimum",
      "maximum",
      "exclusiveMinimum",
      "exclusiveMaximum",
      "multipleOf",
      "minLength",
      "maxLength",
      "pattern",
      "format"
  };
  return keywords.count(key);
}

// Refuse documented relaxations instead of publishing a wider grammar.
// The parser, including its oneOf proof and integer range limits, stays upstream.
void Check(
    SchemaParser& parser,
    const Json& root,
    const Json& node,
    const std::string& path,
    int32_t argument_count,
    std::unordered_set<const Json*>& seen
) {
  if (!node.is<picojson::object>() || !seen.insert(&node).second) return;
  const auto& obj = node.get<picojson::object>();
  auto reject = [&](const std::string& k) { Unsupported(path, k); };
  for (auto k :
       {"if",
        "then",
        "else",
        "not",
        "dependentSchemas",
        "dependentRequired",
        "dependencies",
        "contains",
        "minContains",
        "maxContains",
        "$dynamicRef",
        "$recursiveRef",
        "additionalItems"}) {
    if (obj.count(k)) reject(k);
  }
  if (obj.count("uniqueItems") && node.get("uniqueItems") != Json(false)) reject("uniqueItems");

  if (!obj.count("type") && !obj.count("$ref") && !obj.count("const") && !obj.count("enum") &&
      !obj.count("anyOf") && !obj.count("oneOf") && !obj.count("allOf") &&
      std::any_of(obj.begin(), obj.end(), [](const auto& item) {
        return IsAssertion(item.first);
      })) {
    auto parsed = parser.Parse(node);
    if (parsed.IsErr()) throw XGrammarError(parsed.ErrRef().what());
    if (std::holds_alternative<AnySpec>(parsed.ValueRef()->spec)) reject("untyped assertions");
  }
  for (auto k : {"$ref", "const", "enum", "anyOf", "oneOf", "allOf"}) {
    if (!obj.count(k)) continue;
    for (const auto& [key, value] : obj) {
      if (key == k || !IsAssertion(key)) continue;
      if (key == "type" && (obj.count("anyOf") || obj.count("oneOf")) && value.is<std::string>() &&
          node.get(k).is<picojson::array>()) {
        const auto& t = value.get<std::string>();
        auto same_type = [&](const Json& branch) {
          auto parsed = parser.Parse(branch);
          if (parsed.IsErr()) throw XGrammarError(parsed.ErrRef().what());
          const auto& spec = parsed.ValueRef()->spec;
          return (t == "object" && std::holds_alternative<ObjectSpec>(spec)) ||
                 (t == "array" && std::holds_alternative<ArraySpec>(spec)) ||
                 (t == "string" && std::holds_alternative<StringSpec>(spec)) ||
                 ((t == "integer" || t == "number") && std::holds_alternative<IntegerSpec>(spec)) ||
                 (t == "number" && std::holds_alternative<NumberSpec>(spec)) ||
                 (t == "boolean" && std::holds_alternative<BooleanSpec>(spec)) ||
                 (t == "null" && std::holds_alternative<NullSpec>(spec));
        };
        const auto& branches = node.get(k).get<picojson::array>();
        if (std::all_of(branches.begin(), branches.end(), same_type)) continue;
      }
      if (key == "type" && (obj.count("const") || obj.count("enum"))) {
        std::unordered_set<std::string> types;
        auto matches = [&](const Json& v) {
          for (const auto& t : types)
            if (ValueMatchesType(v, t)) return true;
          return false;
        };
        if (NormalizeTypeSet(value, &types) &&
            (obj.count("const") ? matches(node.get("const"))
                                : node.get("enum").is<picojson::array>() &&
                                      std::all_of(
                                          node.get("enum").get<picojson::array>().begin(),
                                          node.get("enum").get<picojson::array>().end(),
                                          matches
                                      )))
          continue;
      }
      reject(std::string(k) + " with " + key);
    }
    break;
  }

  if (obj.count("$ref") && node.get("$ref").is<std::string>()) {
    const auto& ref = node.get("$ref").get<std::string>();
    if (argument_count && ref.rfind("urn:dlm:tool-parameter:", 0) == 0) {
      for (int i = 0; i < argument_count; ++i) {
        if (ref != "urn:dlm:tool-parameter:" + std::to_string(i)) continue;
        if (path == "#/items/anyOf/" + std::to_string(i) + "/properties/parameters" ||
            (argument_count == 1 && path == "#/items/properties/parameters"))
          return;
      }
      reject("$ref " + ref);
    }
    if (ref == "#") return;
    if (ref.rfind("#/", 0) || ref.back() == '/' || ref.find("//") != std::string::npos ||
        ref.find_first_of("%~") != std::string::npos)
      reject("$ref " + ref);
    const Json* target = &root;
    std::stringstream parts(ref.substr(2));
    for (std::string key; std::getline(parts, key, '/');) {
      if (!target->is<picojson::object>() || !target->contains(key))
        throw XGrammarError("Unresolved XGrammar reference " + ref);
      target = &target->get(key);
    }
    Check(parser, root, *target, ref, argument_count, seen);
    return;
  }
  if (obj.count("oneOf") && node.get("oneOf").is<picojson::array>() &&
      !TryProvePairwiseDisjointOneOf(node.get("oneOf").get<picojson::array>()))
    reject("oneOf");
  if (obj.count("allOf") && node.get("allOf").is<picojson::array>() &&
      node.get("allOf").get<picojson::array>().size() != 1)
    reject("allOf");
  if (obj.count("multipleOf") || obj.count("format") || obj.count("pattern") ||
      obj.count("minLength") || obj.count("maxLength")) {
    auto result = parser.Parse(node);
    if (result.IsErr()) throw XGrammarError(result.ErrRef().what());
    auto check = [&](const SchemaSpecPtr& s) {
      if (const auto* integer = std::get_if<IntegerSpec>(&s->spec)) {
        if (obj.count("multipleOf") && !integer->multiple_of) reject("multipleOf");
      } else if (const auto* str = std::get_if<StringSpec>(&s->spec)) {
        if (str->format && !JSONSchemaConverter::IsBuiltinFormat(*str->format)) reject("format");
        if (str->format && str->pattern) reject("format with pattern");
        if ((str->format || str->pattern) && (str->min_length || str->max_length != -1))
          reject("pattern/format with length bounds");
        if (obj.count("maxLength") && str->max_length == -1) reject("maxLength");
      } else if (std::holds_alternative<NumberSpec>(s->spec) && obj.count("multipleOf")) {
        reject("multipleOf");
      } else if (std::holds_alternative<AnySpec>(s->spec)) {
        reject("untyped scalar assertions");
      }
    };
    auto spec = std::move(result).Unwrap();
    if (auto types = std::get_if<TypeArraySpec>(&spec->spec)) {
      for (const auto& child : types->type_schemas) check(child);
    } else
      check(spec);
  }
  for (const auto& [key, value] : obj) {
    if ((key == "properties" || key == "patternProperties") && value.is<picojson::object>()) {
      for (const auto& [name, child] : value.get<picojson::object>())
        Check(parser, root, child, path + "/" + key + "/" + name, argument_count, seen);
    } else if ((key == "prefixItems" || key == "oneOf" || key == "anyOf" || key == "allOf") &&
               value.is<picojson::array>()) {
      int i = 0;
      for (const auto& child : value.get<picojson::array>())
        Check(
            parser, root, child, path + "/" + key + "/" + std::to_string(i++), argument_count, seen
        );
    } else if (key == "items" || key == "propertyNames" || key == "additionalProperties" ||
               key == "unevaluatedProperties" || key == "unevaluatedItems") {
      Check(parser, root, value, path + "/" + key, argument_count, seen);
    }
  }
}
}  // namespace

Grammar CompileDocument(
    const std::string& text,
    Parameters* ports,
    bool any,
    bool gemma,
    bool whitespace,
    int32_t max_fields,
    int32_t argument_count,
    int32_t depth,
    int32_t generic_depth
) {
  Json root;
  auto error = ParseJSON(root, text);
  if (!error.empty()) throw XGrammarError(error);
  SchemaParser parser(root, {true, JSONFormat::kJSON});
  std::unordered_set<const Json*> seen;
  Check(parser, root, root, "#", argument_count, seen);
  auto parsed = parser.Parse(root);
  if (parsed.IsErr()) throw XGrammarError(parsed.ErrRef().what());
  auto resolve = [&parser](const std::string& ref, const std::string& name) {
    auto result = parser.ResolveRef(ref, name);
    if (result.IsErr()) throw XGrammarError(result.ErrRef().what());
    return std::move(result).Unwrap();
  };
  DepthLimit limits(depth, generic_depth, resolve);
  auto bounded = limits.Bind(std::move(parsed).Unwrap());
  auto bound_ref = [&limits](const std::string& ref, const std::string& name) {
    return limits.Resolve(ref, name);
  };
  // An exported Grammar contains only upstream byte rules. When lowering
  // straight to a stack, all documents share the same native primitive FSMs.
  if (!ports) {
    JSONSchemaConverter converter(
        std::nullopt, std::make_pair(",", ":"), whitespace, std::nullopt, bound_ref
    );
    return converter.Convert(bounded);
  }
  return ParameterGrammar(*ports, bound_ref, any, gemma, whitespace, max_fields, argument_count)
      .Build(bounded);
}
}  // namespace xgrammar::dlm
