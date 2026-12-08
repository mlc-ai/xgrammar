// Copyright (c) 2026 by Contributors
#pragma once

#include "grammar_functor.h"
#include "json_schema_converter.h"

namespace xgrammar::dlm {
enum class SymbolKind { Push, First, Next, Close, Document, DocumentRef, Value, Wire };
struct Symbol {
  SymbolKind kind;
  int32_t operand;
  int32_t field;
};

// These ports carry host bytes and DLM actions through XGrammar's optimizer.
struct Parameters {
  std::vector<Symbol> symbols;
  std::vector<std::pair<int32_t, std::vector<int32_t>>> required;
  std::vector<FSMWithStartEnd> values;
  std::vector<std::pair<std::string, std::string>> wires;
  std::map<std::pair<std::string, bool>, int32_t> common;
  int32_t Mark(GrammarBuilder& builder, SymbolKind kind, int32_t operand, int32_t field = -1);
  int32_t CommonValue(const std::string& type, bool physical_string);
};

Grammar CompileDocument(
    const std::string& json,
    Parameters* ports,
    bool any_order,
    bool gemma,
    bool whitespace,
    int32_t max_fields,
    int32_t argument_count,
    int32_t depth,
    int32_t generic_depth
);

FSMWithStartEnd RegularValue(Grammar grammar, bool physical_string);

class ParameterGrammar final : public JSONSchemaConverter {
 public:
  ParameterGrammar(
      Parameters& ports,
      RefResolver resolve,
      bool any_order,
      bool gemma,
      bool whitespace,
      int32_t max_fields,
      int32_t argument_count
  );
  Grammar Build(const SchemaSpecPtr& root);
  // Only for grammars created by JSONSchemaConverter in this process. A caller-supplied
  // EBNF grammar can use these rule names for an entirely different language.
  static void BindBasicValues(GrammarBuilder& builder, Parameters& ports, bool physical_string);

 private:
  int32_t GenerateObject(const ObjectSpec& object, const std::string& name, bool braces) override;
  int32_t FormatProperty(
      const std::string& key,
      int32_t value,
      const std::string& name,
      int64_t index,
      const SchemaSpecPtr& schema
  ) override;
  int32_t FormatPropertyKey(const std::string& key, const SchemaSpecPtr& schema) override;
  int32_t FormatOtherProperty(
      int32_t key,
      int32_t value,
      const std::string& name,
      const std::string& suffix,
      const SchemaSpecPtr& schema
  ) override;
  int32_t GenerateString(const StringSpec& spec, const std::string& name) override;
  int32_t GenerateRef(const RefSpec& spec, const std::string& name) override;
  int32_t GenerateConst(const ConstSpec& spec, const std::string& name) override;
  int32_t GenerateEnum(const EnumSpec& spec, const std::string& name) override;
  int32_t Wire(const std::string& kind, const std::string& text);
  int32_t StringPort(int32_t expression, int32_t exclude = -1);
  int32_t ClosedObject(const ObjectSpec& object, const std::string& name, int32_t spec);
  std::map<int32_t, std::vector<std::string>> names_;
  Parameters& ports_;
  bool gemma_;
  int32_t max_fields_, argument_count_, active_object_ = -1;
  std::vector<std::pair<int32_t, int32_t>> strings_;
};
}  // namespace xgrammar::dlm
