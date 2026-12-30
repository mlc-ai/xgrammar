/*!
 *  Copyright (c) 2026 by Contributors
 * \file xgrammar/char_budget_boundary.cc
 */
#include "char_budget_boundary.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>

#include "fsm.h"
#include "grammar_functor.h"
#include "grammar_impl.h"
#include "support/encoding.h"
#include "support/memory_size.h"

namespace xgrammar {

namespace {

using ByteSet = std::bitset<256>;

/*! \brief How many bytes after a budgeted rule are compared with a token. */
constexpr int kFollowLength = 4;

/*! \brief The bytes that can be at each of the first positions after a rule (a superset). */
using FollowBytes = std::array<ByteSet, kFollowLength>;

bool IsContinuationByte(int byte) { return (byte & 0xC0) == 0x80; }

/*! \brief Whether the character edge accepts a byte that starts a codepoint. */
bool StartsCodepoint(const FSMEdge& edge) { return edge.min < 0x80 || edge.max > 0xBF; }

class CharBudgetBoundaryAnalyzer {
 public:
  explicit CharBudgetBoundaryAnalyzer(const Grammar& grammar)
      : grammar_(grammar), fsm_(grammar->complete_fsm) {}

  /*! \brief For each rule, the bytes that can follow its budgeted occurrences, if it qualifies. */
  std::vector<std::optional<FollowBytes>> Analyze() {
    const int num_rules = grammar_->NumRules();
    std::vector<std::optional<FollowBytes>> result(num_rules);
    std::vector<int32_t> budget_rules;
    for (int rule_id = 0; rule_id < num_rules; ++rule_id) {
      if (grammar_->GetRule(rule_id).max_chars >= 0) budget_rules.push_back(rule_id);
    }
    if (budget_rules.empty()) return result;

    IndexStates();
    std::vector<int32_t> disqualified_rules;
    for (int32_t budget_rule : budget_rules) {
      std::set<int32_t> body_rules;
      if (CanEndAfterEveryCodepoint(budget_rule, &body_rules)) {
        const FollowBytes follow = GetFollowBytes(budget_rule);
        for (int32_t rule_id : body_rules) {
          if (!result[rule_id].has_value()) result[rule_id] = FollowBytes();
          for (int i = 0; i < kFollowLength; ++i) (*result[rule_id])[i] |= follow[i];
        }
      } else {
        disqualified_rules.push_back(budget_rule);
      }
    }
    // A state does not know which budget its deadline comes from, so no rule below a disqualified
    // one can use the analysis of another budgeted rule.
    const auto is_below = CharLimitedRulesAnalyzer::ReachableRules(grammar_, disqualified_rules);
    for (int rule_id = 0; rule_id < num_rules; ++rule_id) {
      if (is_below[rule_id]) result[rule_id] = std::nullopt;
    }
    return result;
  }

 private:
  /*! \brief The states reachable from a state without consuming a byte. */
  struct Closure {
    std::vector<int> states;
    /*! \brief Whether the budgeted rule can end here. */
    bool can_end = false;
  };

  void IndexStates() {
    const int num_rules = grammar_->NumRules();
    rule_of_state_.assign(fsm_.NumStates(), -1);
    is_end_state_.assign(fsm_.NumStates(), false);
    reference_targets_.assign(num_rules, {});
    is_repeated_.assign(num_rules, false);
    for (int rule_id = 0; rule_id < num_rules; ++rule_id) {
      std::unordered_set<int> states;
      const auto& rule_fsm = grammar_->per_rule_fsms[rule_id]->GetFsm();
      rule_fsm.GetReachableStates(&states);
      for (int state : states) {
        rule_of_state_[state] = rule_id;
        is_end_state_[state] = rule_fsm.IsEndState(state);
        for (const auto& edge : fsm_.GetEdges(state)) {
          if (edge.IsRuleRef()) {
            reference_targets_[edge.GetRefRuleId()].push_back(edge.target);
          } else if (edge.IsRepeatRef()) {
            const int32_t body = fsm_.GetRepeatEdgeInfo(edge.GetAuxIndex()).RuleId();
            reference_targets_[body].push_back(edge.target);
            is_repeated_[body] = true;
          }
        }
      }
    }
  }

  int GetStart(int32_t rule_id) const {
    return grammar_->per_rule_fsms[rule_id]->GetFsm().GetStart();
  }

  bool IsPlainRule(int32_t rule_id) const {
    const auto& rule = grammar_->GetRule(rule_id);
    return !rule.is_lazy && rule.max_tokens < 0 && grammar_->GetSuffixStopInfo(rule_id) == nullptr;
  }

  /*!
   * \brief Compute the closure of a state in the body of a budgeted rule. Every rule reference must
   * be at the end of the referring rule, so that ending the referred rule ends the budgeted rule.
   * \return False if the body uses something the analysis does not cover.
   */
  bool GetClosure(int state, std::set<int32_t>* body_rules, Closure* closure) const {
    std::unordered_set<int> visited{state};
    closure->states = {state};
    auto visit = [&](int target) {
      if (visited.insert(target).second) closure->states.push_back(target);
    };
    for (size_t i = 0; i < closure->states.size(); ++i) {
      const int current = closure->states[i];
      closure->can_end = closure->can_end || is_end_state_[current];
      for (const auto& edge : fsm_.GetEdges(current)) {
        if (edge.IsCharRange()) continue;
        if (edge.IsEpsilon()) {
          visit(edge.target);
          continue;
        }
        if (!edge.IsRuleRef() || !is_end_state_[edge.target] ||
            fsm_.GetEdges(edge.target).size() != 0) {
          return false;
        }
        const int32_t rule_id = edge.GetRefRuleId();
        // A nested budget would make the deadline depend on the path.
        const auto& rule = grammar_->GetRule(rule_id);
        if (!IsPlainRule(rule_id) || rule.max_chars >= 0 || rule.min_chars > 0) return false;
        body_rules->insert(rule_id);
        visit(GetStart(rule_id));
      }
    }
    return true;
  }

  /*!
   * \brief Whether the rule can end after every codepoint. Then its budget is enforced wherever it
   * runs out, and never relaxed.
   * \param body_rules Return value. The rules a state of which can inherit the budget.
   */
  bool CanEndAfterEveryCodepoint(int32_t budget_rule, std::set<int32_t>* body_rules) const {
    body_rules->insert(budget_rule);
    const auto& rule = grammar_->GetRule(budget_rule);
    if (!IsPlainRule(budget_rule) || rule.min_chars > rule.max_chars) return false;
    std::unordered_set<int> visited{GetStart(budget_rule)};
    std::vector<int> worklist{GetStart(budget_rule)};
    while (!worklist.empty()) {
      Closure closure;
      if (!GetClosure(worklist.back(), body_rules, &closure)) return false;
      worklist.pop_back();
      for (int state : closure.states) {
        for (const auto& edge : fsm_.GetEdges(state)) {
          if (!edge.IsCharRange()) continue;
          // Inside a codepoint, the rule cannot end, but it cannot exceed the budget either.
          if (!closure.can_end && StartsCodepoint(edge)) return false;
          if (visited.insert(edge.target).second) worklist.push_back(edge.target);
        }
      }
    }
    return true;
  }

  /*!
   * \brief Compute the bytes after the rule, at every place that refers to it. The positions are
   * computed independently of each other and of the place, so the result is a superset.
   */
  FollowBytes GetFollowBytes(int32_t budget_rule) const {
    FollowBytes result;
    std::unordered_set<int> next_states;
    for (int i = 0; i < kFollowLength; ++i) {
      std::unordered_set<int> visited;
      std::set<int32_t> ended_rules;
      std::vector<int> worklist;
      auto visit = [&](int state) {
        if (visited.insert(state).second) worklist.push_back(state);
      };
      auto visit_follow = [&](int32_t rule_id) {
        if (!ended_rules.insert(rule_id).second) return;
        for (int target : reference_targets_[rule_id]) visit(target);
        if (is_repeated_[rule_id]) visit(GetStart(rule_id));
      };
      if (i == 0) visit_follow(budget_rule);
      for (int state : next_states) visit(state);
      next_states.clear();
      while (!worklist.empty()) {
        const int state = worklist.back();
        worklist.pop_back();
        if (is_end_state_[state]) visit_follow(rule_of_state_[state]);
        for (const auto& edge : fsm_.GetEdges(state)) {
          if (edge.IsCharRange()) {
            for (int byte = edge.min; byte <= std::min<int>(edge.max, 0xFF); ++byte) {
              result[i].set(byte);
            }
            next_states.insert(edge.target);
          } else if (edge.IsEpsilon()) {
            visit(edge.target);
          } else if (edge.IsRuleRef()) {
            const int32_t rule_id = edge.GetRefRuleId();
            visit(GetStart(rule_id));
            if (AllowsEmpty(rule_id)) visit(edge.target);
          } else if (edge.IsRepeatRef()) {
            visit(GetStart(fsm_.GetRepeatEdgeInfo(edge.GetAuxIndex()).RuleId()));
            visit(edge.target);
          }
        }
      }
    }
    return result;
  }

  bool AllowsEmpty(int32_t rule_id) const {
    const auto& ids = grammar_->allow_empty_rule_ids;
    return std::find(ids.begin(), ids.end(), rule_id) != ids.end();
  }

  const Grammar& grammar_;
  const CompactFSM& fsm_;
  std::vector<int32_t> rule_of_state_;
  std::vector<bool> is_end_state_;
  /*! \brief For each rule, the targets of the edges that refer to it. */
  std::vector<std::vector<int>> reference_targets_;
  std::vector<bool> is_repeated_;
};

/*! \brief Whether a continuation byte of the token continues no valid character. */
bool HasInvalidSequenceOfClass(const std::string& token) {
  UTF8CharCounter::State state = 0;
  for (char c : token) {
    const uint8_t byte = static_cast<uint8_t>(c);
    if (UTF8CharCounter::Step(&state, byte) && IsContinuationByte(byte)) return true;
  }
  return false;
}

/*! \brief Find the tokens in which the rule can end, with something of its follow after it. */
CharBudgetBoundaryInfo::ExitTokens FindExitTokens(
    const std::vector<std::pair<int32_t, std::string>>& sorted_decoded_vocab,
    const FollowBytes& follow
) {
  CharBudgetBoundaryInfo::ExitTokens result;
  for (int32_t index = 0; index < static_cast<int32_t>(sorted_decoded_vocab.size()); ++index) {
    const std::string& token = sorted_decoded_vocab[index].second;
    const int length = static_cast<int>(token.size());
    // Two kinds of tokens are always replayed. The leading continuation bytes of a token may belong
    // to the previous character, so the number of characters depends on the context. And character
    // classes accept some invalid sequences (e.g. surrogates) as one character, inside which the
    // rule cannot end although several characters are counted.
    if (length > 0 &&
        (IsContinuationByte(static_cast<uint8_t>(token[0])) || HasInvalidSequenceOfClass(token))) {
      result.indices.push_back(index);
      result.num_chars_before_exit.push_back(0);
      continue;
    }
    UTF8CharCounter::State utf8_state = 0;
    int32_t num_chars = 0;
    for (int position = 0; position < length; ++position) {
      int matched = 0;
      const int num_compared = std::min(kFollowLength, length - position);
      while (matched < num_compared &&
             follow[matched][static_cast<uint8_t>(token[position + matched])]) {
        ++matched;
      }
      if (matched == num_compared) {
        result.indices.push_back(index);
        result.num_chars_before_exit.push_back(num_chars);
        break;
      }
      num_chars += UTF8CharCounter::Step(&utf8_state, static_cast<uint8_t>(token[position]));
    }
  }
  return result;
}

}  // namespace

CharBudgetBoundaryInfo CharBudgetBoundaryInfo::Build(
    const Grammar& grammar, const TokenizerInfo& tokenizer_info
) {
  CharBudgetBoundaryInfo result;
  if (grammar->complete_fsm.IsNull()) return result;
  const auto follow_bytes = CharBudgetBoundaryAnalyzer(grammar).Analyze();
  std::map<std::string, int32_t> follow_to_id;
  for (size_t rule_id = 0; rule_id < follow_bytes.size(); ++rule_id) {
    if (!follow_bytes[rule_id].has_value()) continue;
    if (result.rule_to_exit_tokens.empty()) {
      result.rule_to_exit_tokens.assign(follow_bytes.size(), -1);
    }
    std::string key;
    for (const ByteSet& bytes : *follow_bytes[rule_id]) key += bytes.to_string();
    auto [it, inserted] =
        follow_to_id.emplace(key, static_cast<int32_t>(result.exit_tokens.size()));
    if (inserted) {
      result.exit_tokens.push_back(
          FindExitTokens(tokenizer_info.GetSortedDecodedVocab(), *follow_bytes[rule_id])
      );
    }
    result.rule_to_exit_tokens[rule_id] = it->second;
  }
  return result;
}

std::size_t MemorySize(const CharBudgetBoundaryInfo& info) {
  std::size_t size = MemorySize(info.rule_to_exit_tokens);
  for (const auto& tokens : info.exit_tokens) {
    size += MemorySize(tokens.indices) + MemorySize(tokens.num_chars_before_exit);
  }
  return size;
}

}  // namespace xgrammar
