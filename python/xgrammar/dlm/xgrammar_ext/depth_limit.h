// Copyright (c) 2026 by Contributors
#pragma once

#include "json_schema_converter.h"

namespace xgrammar::dlm {

// Specialize only free JSON recursion. Explicit object/array schemas and
// productive recursive $refs keep their declared structure.
class DepthLimit {
 public:
  using Resolver = JSONSchemaConverter::RefResolver;
  DepthLimit(int32_t nesting, int32_t generic, Resolver resolver)
      : nesting_(nesting), generic_(generic), upstream_(std::move(resolver)) {}
  SchemaSpecPtr Bind(const SchemaSpecPtr& root) { return Visit(root, nesting_); }
  SchemaSpecPtr Resolve(const std::string& uri, const std::string& name) const;

 private:
  SchemaSpecPtr Visit(const SchemaSpecPtr& spec, int32_t remaining);
  SchemaSpecPtr Generic(int32_t remaining);
  int32_t nesting_, generic_;
  Resolver upstream_;
  std::vector<SchemaSpecPtr> levels_, targets_;
  std::map<std::pair<const SchemaSpec*, int32_t>, SchemaSpecPtr> memo_;
  std::map<const SchemaSpec*, int32_t> visiting_;
};
}  // namespace xgrammar::dlm
