// Copyright (c) 2026 by Contributors
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/function.h>

#include <limits>

#include "grammar_functor.h"
#include "grammar_printer.h"
#include "parameter_grammar.h"
#include "xgrammar/exception.h"

namespace {
using namespace xgrammar;
using dlm::Parameters;
using dlm::SymbolKind;
namespace ffi = tvm::ffi;

// Six signed words per sparse edge. Byte ranges stay compact until the DLM
// builder writes its byte-indexed program. C++ and Python run in one process.
enum EdgeKind { Epsilon, Bytes, Call, Repeat, ChoiceGuard, Wire };

// Preserve the distinction between R{m,} and an explicitly bounded repeat before
// the AR optimizer represents an unbounded character count as INT32_MAX.
class OpenRepeatLoops final : public GrammarMutator {
 private:
  int32_t VisitRepeat(const GrammarExpr& expr) final {
    if (expr[2] != -1) return GrammarMutator::VisitRepeat(expr);
    // tail ::= "" | body tail. Keep the lower bound as an exact prefix.
    int32_t tail = builder_->AddEmptyRule(builder_->GetNewRuleName(cur_rule_name_ + "_tail"));
    int32_t tail_ref = builder_->AddRuleRef(tail);
    int32_t body = builder_->AddRuleRef(expr[0]);
    builder_->UpdateRuleBody(
        tail,
        builder_->AddChoices({builder_->AddEmptyStr(), builder_->AddSequence({body, tail_ref})})
    );
    if (expr[1] == 0) return tail_ref;
    int32_t prefix = expr[1] == 1 ? body : builder_->AddRepeat(expr[0], expr[1], expr[1]);
    int32_t rule = builder_->AddRuleWithHint(
        cur_rule_name_ + "_open_repeat",
        builder_->AddChoices({builder_->AddSequence({prefix, tail_ref})})
    );
    return builder_->AddRuleRef(rule);
  }
};

ffi::Array<ffi::Any> LowerNormalized(
    const Grammar& source, Parameters& ports, int32_t documents, bool check_open_bounds = true
) {
  auto grammar = GrammarOptimizer::Apply(source);
  const auto& fsm = grammar->complete_fsm;
  std::vector<int32_t> starts;
  ffi::Array<int64_t> ends;
  for (const auto& rule : grammar->per_rule_fsms) {
    const auto& automaton = rule.value().GetFsm();
    starts.push_back(automaton.GetStart());
    for (int32_t end : automaton.GetEnds()) ends.push_back(end);
  }
  std::vector<int32_t> entries(documents, -1);
  std::vector<int32_t> words;
  std::vector<size_t> references;
  int32_t count = fsm.NumStates();
  std::vector<int32_t> values(ports.values.size(), -1);
  auto value_start = [&](int32_t index) {
    if (values.at(index) >= 0) return values[index];
    const auto& value = ports.values[index];
    const int32_t offset = count;
    values[index] = offset + value.GetStart();
    for (auto end : value.GetEnds()) ends.push_back(offset + end);
    const auto& local = value.GetFsm();
    for (int32_t s = 0; s < local.NumStates(); ++s) {
      for (const auto& e : local.GetEdges(s)) {
        words.insert(words.end(), {offset + s, offset + e.target, Bytes, e.min, e.max, 0});
      }
    }
    count += local.NumStates();
    return values[index];
  };
  for (int32_t s = 0; s < fsm.NumStates(); ++s) {
    for (const auto& edge : fsm.GetEdges(s)) {
      auto add = [&](EdgeKind op, int32_t a = 0, int32_t b = 0, int32_t c = 0) {
        words.insert(words.end(), {s, edge.target, op, a, b, c});
      };
      if (edge.IsCharRange()) {
        add(Bytes, edge.min, edge.max);
      } else if (edge.IsEpsilon()) {
        add(Epsilon);
      } else if (edge.IsRuleRef()) {
        add(Call, starts.at(edge.GetRefRuleId()));
      } else if (edge.IsRepeatRef()) {
        auto repeat = fsm.GetRepeatEdgeInfo(edge.GetAuxIndex());
        if (check_open_bounds && repeat.Upper() == std::numeric_limits<int32_t>::max()) {
          // Only the source AST distinguishes an open range from a finite INT32_MAX.
          // Rewrite its open ranges once; leave all finite bounds to the usual lowering.
          return LowerNormalized(OpenRepeatLoops().Apply(source), ports, documents, false);
        }
        add(Repeat, starts.at(repeat.RuleId()), repeat.Lower(), repeat.Upper());
      } else if (edge.IsToken()) {
        auto ids = fsm.GetTokenEdgeInfo(edge.GetAuxIndex());
        for (int32_t i = 0; i < ids.Count(); ++i) {
          int token = ids.TokenIds()[i];
          if (token < 0 || size_t(token) >= ports.symbols.size())
            throw XGrammarError("Physical token terminals are not part of the DLM byte grammar");
          const auto& symbol = ports.symbols[token];
          if (symbol.kind == SymbolKind::Document) {
            auto& entry = entries.at(symbol.operand);
            if (entry != -1 && entry != edge.target) throw XGrammarError("Ambiguous DLM entry");
            entry = edge.target;
          } else if (symbol.kind == SymbolKind::Wire) {
            add(Wire, symbol.operand);
          } else if (symbol.kind == SymbolKind::Value) {
            add(Call, value_start(symbol.operand));
          } else if (symbol.kind == SymbolKind::DocumentRef) {
            references.push_back(words.size() + 3);
            add(Call, symbol.operand);
          } else {
            add(ChoiceGuard, static_cast<int32_t>(symbol.kind), symbol.operand, symbol.field);
          }
        }
      } else {
        throw XGrammarError("Unsupported edge in optimized parameter grammar");
      }
    }
  }
  if (!documents) entries.push_back(starts.at(grammar->GetRootRuleId()));
  for (auto index : references) words[index] = entries.at(words[index]);
  ffi::Array<int64_t> roots;
  for (int32_t entry : entries) {
    if (entry < 0) throw XGrammarError("Parameter entry lost during optimization");
    roots.push_back(entry);
  }
  ffi::Array<ffi::Array<int64_t>> specs;
  for (const auto& [count, required] : ports.required) {
    ffi::Array<int64_t> fields{count};
    for (int32_t i : required) fields.push_back(i);
    specs.push_back(std::move(fields));
  }
  ffi::Array<ffi::Array<ffi::String>> wires;
  for (const auto& [kind, literal] : ports.wires) wires.push_back({kind, literal});
  return {
      count,
      std::move(ends),
      std::move(roots),
      std::move(specs),
      ffi::Bytes(reinterpret_cast<const char*>(words.data()), words.size() * sizeof(int32_t)),
      std::move(wires)
  };
}
ffi::Array<ffi::Any> Compile(
    ffi::Array<ffi::String> documents,
    bool any_order,
    bool whitespace,
    int32_t max_fields,
    bool gemma,
    int32_t argument_count,
    int32_t depth,
    int32_t generic_depth
) {
  Parameters ports;
  GrammarBuilder builder;
  std::vector<int32_t> choices;
  for (int i = 0; i < int(documents.size()); ++i) {
    auto grammar = dlm::CompileDocument(
        documents[i],
        &ports,
        any_order,
        gemma,
        whitespace,
        max_fields,
        i == argument_count ? argument_count : 0,
        depth,
        generic_depth
    );
    auto entry = SubGrammarAdder::Apply(&builder, grammar);
    choices.push_back(builder.AddSequence(
        {ports.Mark(builder, SymbolKind::Document, i), builder.AddRuleRef(entry)}
    ));
  }
  auto grammar = builder.Get(builder.AddRuleWithHint("documents", builder.AddChoices(choices)));
  return LowerNormalized(GrammarNormalizer::Apply(grammar), ports, documents.size());
}

ffi::Array<ffi::Any> FromGrammar(ffi::String json) {
  auto result = Grammar::DeserializeJSON(json);
  if (auto err = std::get_if<SerializationError>(&result)) {
    std::visit([](const auto& e) { throw XGrammarError(e.what()); }, *err);
  }
  auto grammar = DeadCodeEliminator::Apply(std::get<Grammar>(result));
  std::map<int32_t, std::string> assertions;
  GrammarPrinter printer(grammar);
  for (int i = 0; i < grammar->NumRules(); ++i) {
    auto& rule = grammar->GetRule(i);
    if (rule.lookahead_assertion_id >= 0) {
      assertions.emplace(i, printer.PrintGrammarExpr(rule.lookahead_assertion_id));
      rule.lookahead_assertion_id = -1;
      rule.is_exact_lookahead = false;
    }
  }
  if (!assertions.empty()) {
    auto derived = LookaheadAssertionAnalyzer::Apply(grammar);
    GrammarPrinter repr(derived);
    for (const auto& [rule, text] : assertions) {
      int id = derived->GetRule(rule).lookahead_assertion_id;
      if (id < 0 || repr.PrintGrammarExpr(id) != text)
        throw XGrammarError("unverified lookahead assertion in DLM byte grammar");
    }
  }
  Parameters ports;
  return LowerNormalized(GrammarNormalizer::Apply(grammar), ports, 0);
}
ffi::Array<ffi::Any> FixedSchema(ffi::String text, int32_t depth) {
  auto doc = dlm::CompileDocument(text, nullptr, false, false, true, 0, 0, depth, depth);
  // Export the original, byte-only XGrammar AST. The executable copy may use
  // the same immutable scalar FSMs as tool envelopes, including for plain JSON.
  GrammarBuilder executable(doc);
  auto public_ast = GrammarNormalizer::Apply(doc).SerializeJSON();
  Parameters ports;
  dlm::ParameterGrammar::BindBasicValues(executable, ports, false);
  auto lowered = GrammarNormalizer::Apply(executable.Get(doc->GetRootRuleId()));
  return {ffi::String(public_ast), LowerNormalized(lowered, ports, 0)};
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fixed_schema, FixedSchema);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(compile_parameters, Compile);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(lower_grammar, FromGrammar);
