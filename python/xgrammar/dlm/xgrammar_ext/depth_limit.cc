// Copyright (c) 2026 by Contributors
#include "depth_limit.h"

#include <set>

#include "xgrammar/exception.h"

namespace xgrammar::dlm {
namespace {
constexpr char kBackref[] = "urn:dlm:depth-target:";
SchemaSpecPtr OpenObject(SchemaSpecPtr child, const std::string& key) {
  ObjectSpec object;
  object.allow_unevaluated_properties = false;
  object.allow_additional_properties = true;
  object.additional_properties_schema = std::move(child);
  return SchemaSpec::Make(std::move(object), key);
}
}  // namespace

SchemaSpecPtr DepthLimit::Generic(int32_t remaining) {
  remaining = std::min(remaining, generic_);
  if (remaining < int32_t(levels_.size())) return levels_[remaining];
  // The converter reuses these native rules across every occurrence in this document.
  std::vector<SchemaSpecPtr> scalars{
      SchemaSpec::Make(NumberSpec{}, R"({"type":"number"})"),
      SchemaSpec::Make(StringSpec{}, R"({"type":"string"})"),
      SchemaSpec::Make(BooleanSpec{}, R"({"type":"boolean"})"),
      SchemaSpec::Make(NullSpec{}, R"({"type":"null"})")
  };
  while (int32_t(levels_.size()) <= remaining) {
    AnyOfSpec values{scalars};
    auto key = "dlm-depth-value/" + std::to_string(levels_.size());
    if (!levels_.empty()) {
      ArraySpec array;
      array.additional_items = levels_.back();
      values.options.push_back(SchemaSpec::Make(std::move(array), key + "/array"));
      values.options.push_back(OpenObject(levels_.back(), key + "/object"));
    }
    levels_.push_back(SchemaSpec::Make(std::move(values), key));
  }
  return levels_[remaining];
}

SchemaSpecPtr DepthLimit::Resolve(const std::string& uri, const std::string& name) const {
  if (uri.rfind(kBackref, 0) == 0) return targets_.at(std::stoi(uri.substr(sizeof(kBackref) - 1)));
  return upstream_(uri, name);
}

SchemaSpecPtr DepthLimit::Visit(const SchemaSpecPtr& node, int32_t remaining) {
  if (!node) return {};
  const auto& spec = node->spec;
  if (std::holds_alternative<AnySpec>(spec)) return Generic(remaining);
  auto key = std::make_pair(node.get(), remaining);
  if (auto it = memo_.find(key); it != memo_.end()) return it->second;
  if (auto it = visiting_.find(node.get()); it != visiting_.end()) {
    return SchemaSpec::Make(RefSpec{kBackref + std::to_string(it->second)});
  }
  // Native scalar, const and enum rules do not spend a container level.
  if (std::holds_alternative<NumberSpec>(spec) || std::holds_alternative<IntegerSpec>(spec) ||
      std::holds_alternative<StringSpec>(spec) || std::holds_alternative<BooleanSpec>(spec) ||
      std::holds_alternative<NullSpec>(spec) || std::holds_alternative<ConstSpec>(spec) ||
      std::holds_alternative<EnumSpec>(spec))
    return node;

  const int32_t id = targets_.size();
  targets_.push_back({});
  visiting_.emplace(node.get(), id);
  const auto cache = "dlm-depth-node/" + std::to_string(id);
  const int32_t next = std::max(0, remaining - 1);
  SchemaSpecPtr result;
  if (auto ref = std::get_if<RefSpec>(&spec)) {
    result = ref->uri.rfind("urn:dlm:tool-parameter:", 0) == 0
                 ? node
                 : Visit(upstream_(ref->uri, node->rule_name_hint), remaining);
  } else if (auto object = std::get_if<ObjectSpec>(&spec)) {
    auto bounded = *object;
    const bool basic = node->cache_key == R"({"type":"object"})";
    // In the released profile a free object begins its own local budget. Its
    // opening brace counts even at depth zero, so scalar members remain legal.
    const bool free_object = object->properties.empty() && object->pattern_properties.empty() &&
                             !object->property_names && object->required.empty() &&
                             object->min_properties == 0 && object->max_properties == -1;
    const auto members = free_object ? std::max(0, generic_ - 1) : next;
    if (basic) {
      bounded.allow_additional_properties = true;
      bounded.additional_properties_schema = Generic(members);
    } else {
      bounded.additional_properties_schema = Visit(object->additional_properties_schema, members);
      bounded.unevaluated_properties_schema = Visit(object->unevaluated_properties_schema, members);
      if (bounded.allow_additional_properties && !bounded.additional_properties_schema)
        bounded.additional_properties_schema = Generic(members);
      else if (bounded.allow_unevaluated_properties && !bounded.additional_properties_schema &&
               !bounded.unevaluated_properties_schema)
        bounded.unevaluated_properties_schema = Generic(members);
      else if (bounded.properties.empty() && bounded.pattern_properties.empty() &&
               bounded.property_names && !bounded.allow_additional_properties &&
               !bounded.allow_unevaluated_properties) {
        // Stock uses its basic-any rule for the values of this propertyNames branch.
        bounded.allow_additional_properties = true;
        bounded.additional_properties_schema = Generic(next);
      }
    }
    for (auto& p : bounded.properties) p.schema = Visit(p.schema, next);
    for (auto& p : bounded.pattern_properties) p.schema = Visit(p.schema, next);
    // Object rules enforce required names through their declared property slots.
    // Required-only names in an open object inherit its bounded additional value schema.
    if (!bounded.required.empty() && bounded.allow_additional_properties &&
        bounded.additional_properties_schema && !bounded.property_names &&
        bounded.pattern_properties.empty()) {
      std::set<std::string> missing(bounded.required.begin(), bounded.required.end());
      for (const auto& property : bounded.properties) missing.erase(property.name);
      for (const auto& key : missing)
        bounded.properties.push_back({key, bounded.additional_properties_schema});
    }
    result = SchemaSpec::Make(std::move(bounded), cache);
  } else if (auto array = std::get_if<ArraySpec>(&spec)) {
    auto bounded = *array;
    for (auto& child : bounded.prefix_items) child = Visit(child, next);
    if (node->cache_key == R"({"type":"array"})") {
      bounded.allow_additional_items = true;
      bounded.additional_items = Generic(next);
    } else {
      bounded.additional_items = Visit(array->additional_items, next);
    }
    result = SchemaSpec::Make(std::move(bounded), cache);
  } else {
    auto bind = [&](std::vector<SchemaSpecPtr>& options) {
      for (auto& child : options) child = Visit(child, remaining);
    };
    auto copy = *node;
    if (auto s = std::get_if<AnyOfSpec>(&copy.spec))
      bind(s->options);
    else if (auto s = std::get_if<OneOfSpec>(&copy.spec))
      bind(s->options);
    else if (auto s = std::get_if<AllOfSpec>(&copy.spec))
      bind(s->schemas);
    else if (auto s = std::get_if<TypeArraySpec>(&copy.spec))
      bind(s->type_schemas);
    copy.cache_key = cache;
    result = std::make_shared<SchemaSpec>(std::move(copy));
  }
  visiting_.erase(node.get());
  targets_[id] = result;
  memo_.emplace(key, result);
  return result;
}
}  // namespace xgrammar::dlm
