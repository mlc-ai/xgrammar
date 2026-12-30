/*!
 *  Copyright (c) 2025 by Contributors
 * \file xgrammar/compiled_grammar.cc
 */

#include <xgrammar/compiler.h>

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <map>
#include <optional>
#include <unordered_set>
#include <vector>

#include "compiled_grammar_impl.h"
#include "support/int_set.h"
#include "support/json_parse.h"
#include "support/json_serializer.h"
#include "testing.h"
#include "tokenizer_info_impl.h"
#include "xgrammar/exception.h"

namespace xgrammar {

namespace {

using ByteSet = std::bitset<256>;

/*!
 * \brief Follow single-element choice/sequence wrappers down to the element that is actually
 * matched; the optimizer may or may not leave those wrappers in place.
 */
Grammar::Impl::GrammarExpr UnwrapSingleElement(
    const Grammar& grammar, Grammar::Impl::GrammarExpr expr
) {
  using GrammarExprType = Grammar::Impl::GrammarExprType;
  for (int depth = 0; depth < 4; ++depth) {
    const bool wrapper =
        expr.type == GrammarExprType::kChoices || expr.type == GrammarExprType::kSequence;
    if (!wrapper || expr.size() != 1) {
      break;
    }
    expr = grammar->GetGrammarExpr(expr[0]);
  }
  return expr;
}

/*!
 * \brief The next state after `byte` in an FSM whose outgoing character ranges do not overlap.
 * \return -1 when no edge accepts the byte.
 */
int NextStateOnByte(const CompactFSM& fsm, int state, uint8_t byte) {
  for (const auto& edge : fsm.GetEdges(state)) {
    if (edge.min <= byte && byte <= edge.max) {
      return edge.target;
    }
  }
  return -1;
}

/*!
 * \brief Whether rule `rule_id` matches exactly one codepoint of a character class through a
 * deterministic byte FSM, with no rule-level semantics attached. Sets `first_bytes` to the bytes
 * such a codepoint can start with.
 */
bool IsPlainCharacterClassRule(const Grammar& grammar, int32_t rule_id, ByteSet* first_bytes) {
  const auto& rule = grammar->GetRule(rule_id);
  if (rule_id == grammar->GetRootRuleId() || rule.lookahead_assertion_id != -1 ||
      rule.max_tokens >= 0 || rule.max_chars >= 0 || !rule.capture_name.empty() || rule.is_lazy ||
      rule.temperature.has_value() || grammar->GetSuffixStopInfo(rule_id) != nullptr) {
    return false;
  }
  const auto body = UnwrapSingleElement(grammar, grammar->GetGrammarExpr(rule.body_expr_id));
  const auto& rule_fsm = grammar->per_rule_fsms[rule_id];
  if (body.type != Grammar::Impl::GrammarExprType::kCharacterClass || !rule_fsm.has_value()) {
    return false;
  }
  const auto& fsm = rule_fsm->GetFsm();
  if (fsm.IsEndState(fsm.GetStart())) {
    return false;
  }
  std::unordered_set<int> reachable_states;
  fsm.GetReachableStates(&reachable_states);
  for (int state : reachable_states) {
    ByteSet seen;
    for (const auto& edge : fsm.GetFsm().GetEdges(state)) {
      if (!edge.IsCharRange() || edge.max > 0xFF || fsm.IsEndState(state)) {
        return false;
      }
      for (int byte = edge.min; byte <= edge.max; ++byte) {
        if (seen[byte]) {
          return false;
        }
        seen.set(byte);
      }
    }
    if (state == fsm.GetStart()) {
      *first_bytes = seen;
    }
  }
  return true;
}

/*!
 * \brief The bytes that can follow a counted repetition across all its references.
 */
struct RepetitionFollowBytes {
  ByteSet under_all;
  ByteSet non_star_any;
  ByteSet star_any;
  int32_t max_upper = 0;
  bool has_overlap = false;
};

/*!
 * \brief Collect conservative FIRST/FOLLOW bytes reachable from `start_state` in `rule_id`'s FSM.
 * When `separate_start_star` is true, ASCII self-loops directly at `start_state` go to `star`.
 */
void CollectStateBytes(
    const Grammar& grammar,
    int32_t rule_id,
    int start_state,
    const std::vector<ByteSet>& rule_first,
    const std::vector<bool>& rule_nullable,
    bool separate_start_star,
    ByteSet* non_star,
    ByteSet* star,
    bool* reaches_end,
    bool* direct_char_only
) {
  const auto& fsm = grammar->per_rule_fsms[rule_id]->GetFsm();
  *reaches_end = false;
  if (direct_char_only != nullptr) {
    *direct_char_only = true;
  }
  auto clear_direct = [&]() {
    if (direct_char_only != nullptr) {
      *direct_char_only = false;
    }
  };
  std::unordered_set<int> visited;
  std::vector<int> stack = {start_state};
  visited.insert(start_state);
  while (!stack.empty()) {
    int s = stack.back();
    stack.pop_back();
    if (fsm.IsEndState(s)) {
      *reaches_end = true;
      clear_direct();
    }
    for (const auto& e : fsm.GetFsm().GetEdges(s)) {
      if (e.IsCharRange() && e.max <= 0xFF) {
        if (separate_start_star && s == start_state && e.target == s && e.max < 0x80) {
          clear_direct();
          for (int b = e.min; b <= e.max; ++b) {
            star->set(b);
          }
        } else {
          for (int b = e.min; b <= e.max; ++b) {
            non_star->set(b);
          }
        }
      } else if (e.IsEpsilon()) {
        clear_direct();
        if (visited.insert(e.target).second) {
          stack.push_back(e.target);
        }
      } else if (e.IsRuleRef()) {
        clear_direct();
        int32_t t = e.GetRefRuleId();
        *non_star |= rule_first[t];
        if (rule_nullable[t] && visited.insert(e.target).second) {
          stack.push_back(e.target);
        }
      } else if (e.IsRepeatRef()) {
        clear_direct();
        auto info = grammar->complete_fsm.GetRepeatEdgeInfo(e.GetAuxIndex());
        int32_t t = info.RuleId();
        *non_star |= rule_first[t];
        if ((info.Lower() == 0 || rule_nullable[t]) && visited.insert(e.target).second) {
          stack.push_back(e.target);
        }
      } else {
        clear_direct();
        non_star->set();
      }
    }
  }
  if (star != nullptr) {
    *star &= ~(*non_star);
  }
}

/*!
 * \brief Compute conservative FIRST byte sets and nullability for every rule in the grammar.
 */
void ComputeRuleFirstSets(
    const Grammar& grammar, std::vector<ByteSet>* rule_first, std::vector<bool>* rule_nullable
) {
  const int32_t num_rules = grammar->NumRules();
  rule_first->assign(num_rules, ByteSet{});
  rule_nullable->assign(num_rules, false);
  std::vector<bool> skip_rule(num_rules, false);
  for (int32_t r = 0; r < num_rules; ++r) {
    const auto body = grammar->GetGrammarExpr(grammar->GetRule(r).body_expr_id);
    if (body.type == Grammar::Impl::GrammarExprType::kTagDispatch ||
        body.type == Grammar::Impl::GrammarExprType::kTokenTagDispatch ||
        !grammar->per_rule_fsms[r].has_value()) {
      (*rule_first)[r].set();
      (*rule_nullable)[r] = true;
      skip_rule[r] = true;
    }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (int32_t r = 0; r < num_rules; ++r) {
      if (skip_rule[r]) {
        continue;
      }
      const ByteSet old_first = (*rule_first)[r];
      const bool old_null = (*rule_nullable)[r];
      bool reaches_end = false;
      CollectStateBytes(
          grammar,
          r,
          grammar->per_rule_fsms[r]->GetFsm().GetStart(),
          *rule_first,
          *rule_nullable,
          /*separate_start_star=*/false,
          &(*rule_first)[r],
          nullptr,
          &reaches_end,
          nullptr
      );
      if (reaches_end) {
        (*rule_nullable)[r] = true;
      }
      if ((*rule_first)[r] != old_first || (*rule_nullable)[r] != old_null) {
        changed = true;
      }
    }
  }
}

/*!
 * \brief The rules whose start state gets the counted-repetition fast path.
 *
 * A rule qualifies when it matches one codepoint of a character class (IsPlainCharacterClassRule)
 * and every reference to it is a repeat edge. Follow bytes are resolved conservatively across rule
 * boundaries and optional ASCII self-loops (e.g. `[ \n\r\t]* "</parameter>"` or closing quotes in
 * parent JSON rules). When follow bytes overlap the body's first bytes, tokens staying inside the
 * class still take the O(1) bitset path and only overlapping exit candidates are replayed near the
 * upper bound.
 */
std::vector<std::optional<RepetitionFollowBytes>> FindCountedRepetitionBodies(const Grammar& grammar
) {
  const int32_t num_rules = grammar->NumRules();
  std::vector<std::optional<RepetitionFollowBytes>> result(num_rules);
  std::vector<std::optional<ByteSet>> first_bytes(num_rules);
  bool has_plain_body = false;
  for (int32_t rule_id = 0; rule_id < num_rules; ++rule_id) {
    // The matcher bypasses the fast path when character budgets are enforced.
    if (grammar->GetRule(rule_id).max_chars >= 0) {
      return result;
    }
    ByteSet bytes;
    if (IsPlainCharacterClassRule(grammar, rule_id, &bytes)) {
      first_bytes[rule_id] = bytes;
      has_plain_body = true;
    }
  }
  if (!has_plain_body) {
    return result;
  }

  std::vector<bool> disqualified(num_rules, false);
  std::vector<bool> referenced(num_rules, false);
  struct RawCallEdge {
    int32_t caller;
    int target_state;  // -1 for TagDispatch / TokenTagDispatch
    int32_t callee;
    int32_t repeat_upper;  // >= 0 iff repeat edge to a plain body rule, else -1
    bool is_dispatch_loop;
  };
  std::vector<RawCallEdge> raw_call_edges;

  for (int32_t r = 0; r < num_rules; ++r) {
    if (const auto* suffix_stop_info = grammar->GetSuffixStopInfo(r)) {
      for (int32_t ref : {suffix_stop_info->body_rule_id, suffix_stop_info->marker_rule_id}) {
        if (ref >= 0) {
          disqualified[ref] = true;
        }
      }
    }
    const auto body = grammar->GetGrammarExpr(grammar->GetRule(r).body_expr_id);
    if (body.type == Grammar::Impl::GrammarExprType::kTagDispatch) {
      auto td = grammar->GetTagDispatch(body);
      for (const auto& [tag, target_rule] : td.tag_rule_pairs) {
        disqualified[target_rule] = true;
        raw_call_edges.push_back({r, -1, target_rule, -1, td.loop_after_dispatch});
      }
      continue;
    }
    if (body.type == Grammar::Impl::GrammarExprType::kTokenTagDispatch) {
      auto ttd = grammar->GetTokenTagDispatch(body);
      for (const auto& [tok, target_rule] : ttd.trigger_rule_pairs) {
        disqualified[target_rule] = true;
        raw_call_edges.push_back({r, -1, target_rule, -1, ttd.loop_after_dispatch});
      }
      continue;
    }
    if (!grammar->per_rule_fsms[r].has_value()) {
      continue;
    }
    const auto& fsm = grammar->per_rule_fsms[r]->GetFsm();
    std::unordered_set<int> reachable;
    fsm.GetReachableStates(&reachable);
    for (int s : reachable) {
      for (const auto& e : fsm.GetFsm().GetEdges(s)) {
        if (e.IsRuleRef()) {
          int32_t callee = e.GetRefRuleId();
          disqualified[callee] = true;
          raw_call_edges.push_back({r, e.target, callee, -1, false});
        } else if (e.IsRepeatRef()) {
          auto info = grammar->complete_fsm.GetRepeatEdgeInfo(e.GetAuxIndex());
          int32_t callee = info.RuleId();
          int32_t upper = -1;
          if (first_bytes[callee].has_value()) {
            referenced[callee] = true;
            // The expander writes INT32_MAX for an unbounded counted repetition.
            XGRAMMAR_DCHECK(info.Upper() >= 0);
            upper = info.Upper();
          }
          raw_call_edges.push_back({r, e.target, callee, upper, false});
        }
      }
    }
  }

  bool has_eligible_body = false;
  for (int32_t r = 0; r < num_rules; ++r) {
    if (first_bytes[r].has_value() && referenced[r] && !disqualified[r]) {
      has_eligible_body = true;
      break;
    }
  }
  if (!has_eligible_body) {
    return result;
  }

  std::vector<ByteSet> rule_first;
  std::vector<bool> rule_nullable;
  ComputeRuleFirstSets(grammar, &rule_first, &rule_nullable);

  // Fixed-point FOLLOW sets and root-end reachability per rule.
  std::vector<ByteSet> rule_follow_non_star(num_rules);
  std::vector<ByteSet> rule_follow_star(num_rules);
  std::vector<bool> rule_reaches_root_end(num_rules, false);
  rule_reaches_root_end[grammar->GetRootRuleId()] = true;

  struct CallEdge {
    int32_t caller;
    int32_t callee;
    ByteSet non_star;
    ByteSet star;
    bool reaches_end;
    bool direct_char_only;
    int32_t repeat_upper;
  };
  std::vector<CallEdge> call_edges;
  call_edges.reserve(raw_call_edges.size());
  for (const auto& rc : raw_call_edges) {
    if (rc.target_state < 0) {
      if (rc.is_dispatch_loop) {
        rule_follow_non_star[rc.callee].set();
      } else {
        call_edges.push_back({rc.caller, rc.callee, ByteSet{}, ByteSet{}, true, false, -1});
      }
      continue;
    }
    ByteSet ns;
    ByteSet st;
    bool ends = false;
    bool direct = false;
    CollectStateBytes(
        grammar,
        rc.caller,
        rc.target_state,
        rule_first,
        rule_nullable,
        /*separate_start_star=*/true,
        &ns,
        &st,
        &ends,
        &direct
    );
    call_edges.push_back({rc.caller, rc.callee, ns, st, ends, direct, rc.repeat_upper});
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (const auto& ce : call_edges) {
      ByteSet ns = rule_follow_non_star[ce.callee] | ce.non_star;
      ByteSet st = rule_follow_star[ce.callee] | ce.star;
      bool reaches_root = rule_reaches_root_end[ce.callee];
      if (ce.reaches_end) {
        ns |= rule_follow_non_star[ce.caller];
        st |= rule_follow_star[ce.caller];
        reaches_root = reaches_root || rule_reaches_root_end[ce.caller];
      }
      st &= ~ns;
      if (ns != rule_follow_non_star[ce.callee] || st != rule_follow_star[ce.callee] ||
          reaches_root != rule_reaches_root_end[ce.callee]) {
        rule_follow_non_star[ce.callee] = ns;
        rule_follow_star[ce.callee] = st;
        rule_reaches_root_end[ce.callee] = reaches_root;
        changed = true;
      }
    }
  }

  std::vector<RepetitionFollowBytes> follow_bytes(
      num_rules, {ByteSet().set(), ByteSet{}, ByteSet{}}
  );
  for (const auto& ce : call_edges) {
    if (ce.repeat_upper < 0 || disqualified[ce.callee]) {
      continue;
    }
    ByteSet ns = ce.non_star;
    ByteSet st = ce.star;
    if (ce.reaches_end) {
      ns |= rule_follow_non_star[ce.caller];
      st |= rule_follow_star[ce.caller];
    }
    st &= ~ns;
    const bool can_finish = ce.reaches_end && rule_reaches_root_end[ce.caller];
    if (ns.none() && st.none() && !can_finish) {
      // Unsatisfiable suffix immediately after the repeat: completing Upper() rejects the token.
      disqualified[ce.callee] = true;
      continue;
    }
    auto& fb = follow_bytes[ce.callee];
    if (ce.direct_char_only) {
      fb.under_all &= ns;
    } else {
      fb.under_all.reset();
    }
    fb.non_star_any |= ns;
    fb.star_any |= st;
    fb.star_any &= ~fb.non_star_any;
    fb.max_upper = std::max(fb.max_upper, ce.repeat_upper);
  }

  for (int32_t rule_id = 0; rule_id < num_rules; ++rule_id) {
    if (first_bytes[rule_id].has_value() && referenced[rule_id] && !disqualified[rule_id]) {
      auto& fb = follow_bytes[rule_id];
      fb.has_overlap = ((fb.non_star_any | fb.star_any) & *first_bytes[rule_id]).any();
      if (fb.has_overlap) {
        fb.under_all.reset();
      }
      result[rule_id] = fb;
    }
  }
  return result;
}

/*! \brief How the body state of a counted repetition decides a token. */
struct RepetitionTokenClass {
  enum Kind {
    // Legal exactly when the budget left covers `num_repetitions`.
    kBudget,
    // Legal whenever budget covers `num_repetitions`, and may also exit early when budget is lower.
    kBudgetAndOverlapExit,
    // Leaves the repetition on its last byte: legal exactly when the budget left covers
    // `num_repetitions` and they complete the lower bound.
    kExit,
    // Never legal from this state.
    kRejected,
    // Depends on what follows the repetition: left to the matcher's replay.
    kUndecided,
  };
  Kind kind;
  int32_t num_repetitions = 0;
};

/*!
 * \brief Classify `token` in the start state of a counted-repetition body rule whose FSM is `fsm`.
 */
RepetitionTokenClass ClassifyRepetitionToken(
    const CompactFSMWithStartEnd& fsm,
    const RepetitionFollowBytes& follow_bytes,
    const std::string& token
) {
  if (token.empty()) {
    return {RepetitionTokenClass::kUndecided};
  }
  const ByteSet follow_any = follow_bytes.non_star_any | follow_bytes.star_any;
  int32_t num_repetitions = 0;
  int state = fsm.GetStart();
  bool saw_non_star_exit = false;
  bool in_star_loop = false;
  for (size_t i = 0; i < token.size(); ++i) {
    const auto byte = static_cast<uint8_t>(token[i]);
    if ((state == fsm.GetStart() && num_repetitions > 0) || in_star_loop) {
      if (follow_bytes.non_star_any[byte]) {
        saw_non_star_exit = true;
        in_star_loop = false;
      } else {
        in_star_loop = follow_bytes.star_any[byte];
      }
    }
    const int next_state = NextStateOnByte(fsm.GetFsm(), state, byte);
    if (next_state == -1) {
      if (saw_non_star_exit || in_star_loop) {
        return {RepetitionTokenClass::kUndecided};
      }
      if (state != fsm.GetStart() || num_repetitions == 0 || !follow_any[byte]) {
        return {RepetitionTokenClass::kRejected};
      }
      if (!follow_bytes.has_overlap && i + 1 == token.size() && follow_bytes.under_all[byte]) {
        // The parent consumes this last byte right after `num_repetitions` codepoints.
        return {RepetitionTokenClass::kExit, num_repetitions};
      }
      return {RepetitionTokenClass::kUndecided};
    }
    state = next_state;
    if (fsm.IsEndState(state)) {
      ++num_repetitions;
      state = fsm.GetStart();
      if (num_repetitions > follow_bytes.max_upper) {
        return (saw_non_star_exit || in_star_loop)
                   ? RepetitionTokenClass{RepetitionTokenClass::kUndecided}
                   : RepetitionTokenClass{RepetitionTokenClass::kRejected};
      }
    }
  }
  // A token ending inside a codepoint uses one more repetition to complete it.
  if (state != fsm.GetStart()) {
    ++num_repetitions;
  }
  if (num_repetitions > follow_bytes.max_upper) {
    return (saw_non_star_exit || in_star_loop)
               ? RepetitionTokenClass{RepetitionTokenClass::kUndecided}
               : RepetitionTokenClass{RepetitionTokenClass::kRejected};
  }
  if (follow_bytes.has_overlap && (saw_non_star_exit || in_star_loop)) {
    return {RepetitionTokenClass::kBudgetAndOverlapExit, num_repetitions};
  }
  return {RepetitionTokenClass::kBudget, num_repetitions};
}

}  // namespace

void PopulateRepeatInteriorBitsets(
    const Grammar& grammar,
    const TokenizerInfo& tokenizer_info,
    std::unordered_map<ParserState, AdaptiveTokenMask, StateHashForCache, StateEqualForCache>* cache
) {
  using StoreType = AdaptiveTokenMask::StoreType;
  bool has_candidate_state = false;
  for (auto& [state, mask] : *cache) {
    mask.repeat_interior_char_counts.clear();
    mask.repeat_interior_bitsets.clear();
    mask.repeat_exit_tokens.clear();
    mask.repeat_overlap_exit_candidates.clear();
    mask.repeat_overlap_max_reps = 0;
    if (!has_candidate_state && state.rule_id >= 0 &&
        grammar->per_rule_fsms[state.rule_id].has_value() &&
        state.element_id == grammar->per_rule_fsms[state.rule_id]->GetFsm().GetStart()) {
      const auto body = UnwrapSingleElement(
          grammar, grammar->GetGrammarExpr(grammar->GetRule(state.rule_id).body_expr_id)
      );
      if (body.type == Grammar::Impl::GrammarExprType::kCharacterClass) {
        has_candidate_state = true;
      }
    }
  }
  if (!has_candidate_state) {
    return;
  }
  const auto& sorted_vocab = tokenizer_info.GetSortedDecodedVocab();
  const auto counted_repetition_bodies = FindCountedRepetitionBodies(grammar);
  for (auto& [state, mask] : *cache) {
    if (state.rule_id < 0 || !counted_repetition_bodies[state.rule_id].has_value()) {
      continue;
    }
    const auto& fsm = grammar->per_rule_fsms[state.rule_id]->GetFsm();
    if (state.element_id != fsm.GetStart()) {
      continue;
    }
    // Bucket the budget-decided tokens by the repetitions they consume, keeping the
    // sorted-vocabulary order.
    std::map<int32_t, std::vector<int32_t>> tokens_by_repetitions;
    std::vector<int32_t> decided_indices;
    for (int32_t index = 0; index < static_cast<int32_t>(sorted_vocab.size()); ++index) {
      const auto token_class = ClassifyRepetitionToken(
          fsm, *counted_repetition_bodies[state.rule_id], sorted_vocab[index].second
      );
      if (token_class.kind == RepetitionTokenClass::kBudget ||
          token_class.kind == RepetitionTokenClass::kBudgetAndOverlapExit) {
        tokens_by_repetitions[token_class.num_repetitions].push_back(index);
        if (token_class.kind == RepetitionTokenClass::kBudgetAndOverlapExit) {
          mask.repeat_overlap_exit_candidates.emplace_back(index, token_class.num_repetitions);
          mask.repeat_overlap_max_reps =
              std::max(mask.repeat_overlap_max_reps, token_class.num_repetitions);
        }
      } else if (token_class.kind == RepetitionTokenClass::kExit) {
        mask.repeat_exit_tokens.emplace_back(
            token_class.num_repetitions, sorted_vocab[index].first
        );
        decided_indices.push_back(index);
      } else if (token_class.kind == RepetitionTokenClass::kRejected) {
        decided_indices.push_back(index);
      }
    }
    if (tokens_by_repetitions.empty() && mask.repeat_exit_tokens.empty()) {
      continue;
    }

    for (auto& [num_repetitions, indices] : tokens_by_repetitions) {
      DynamicBitset cumulative = mask.repeat_interior_bitsets.empty()
                                     ? DynamicBitset(tokenizer_info.GetVocabSize())
                                     : mask.repeat_interior_bitsets.back();
      for (int32_t index : indices) {
        cumulative.Set(sorted_vocab[index].first, true);
        decided_indices.push_back(index);
      }
      mask.repeat_interior_char_counts.push_back(num_repetitions);
      mask.repeat_interior_bitsets.push_back(std::move(cumulative));
    }
    std::sort(decided_indices.begin(), decided_indices.end());

    // Take the decided tokens out of every static class: the matcher accepts the budget and exit
    // tokens that fit the repetition bounds, and nothing else of them. A kRejected mask would
    // accept them implicitly, so it is turned into an accepted bitset first; the mask then never
    // accepts a token it does not list, whatever the other states of the row decide.
    if (mask.store_type == StoreType::kRejected) {
      std::vector<int32_t> not_accepted = mask.rejected_indices;
      IntsetUnion(&not_accepted, mask.uncertain_indices);
      IntsetUnion(&not_accepted, decided_indices);
      mask.accepted_bitset = DynamicBitset(tokenizer_info.GetVocabSize());
      auto it = not_accepted.begin();
      for (int32_t index = 0; index < static_cast<int32_t>(sorted_vocab.size()); ++index) {
        while (it != not_accepted.end() && *it < index) {
          ++it;
        }
        if (it == not_accepted.end() || *it != index) {
          mask.accepted_bitset.Set(sorted_vocab[index].first, true);
        }
      }
      mask.rejected_indices.clear();
      mask.store_type = StoreType::kAcceptedBitset;
    } else if (mask.store_type == StoreType::kAcceptedBitset) {
      for (int32_t index : decided_indices) {
        mask.accepted_bitset.Set(sorted_vocab[index].first, false);
      }
    } else {
      IntsetDifference(&mask.accepted_indices, decided_indices);
    }
    IntsetDifference(&mask.uncertain_indices, decided_indices);
  }
}

/******************* AdaptiveTokenMask *******************/

AdaptiveTokenMask::AdaptiveTokenMask(
    size_t vocab_size,
    const std::vector<std::pair<int32_t, std::string>>& sorted_decoded_vocab,
    const std::vector<int32_t>& accepted_indices,
    const std::vector<int32_t>& rejected_indices,
    const std::vector<int32_t>& uncertain_indices
) {
  auto size_acc = accepted_indices.size();
  auto size_rej = rejected_indices.size();

  store_type = size_acc >= USE_BITSET_THRESHOLD && size_rej >= USE_BITSET_THRESHOLD
                   ? StoreType::kAcceptedBitset
               : size_acc < size_rej ? StoreType::kAccepted
                                     : StoreType::kRejected;

  if (store_type == StoreType::kAcceptedBitset) {
    accepted_bitset = DynamicBitset(vocab_size);
    for (auto idx : accepted_indices) {
      accepted_bitset.Set(sorted_decoded_vocab[idx].first, true);
    }
  } else if (store_type == StoreType::kAccepted) {
    this->accepted_indices = accepted_indices;
  } else {
    this->rejected_indices = rejected_indices;
  }

  this->uncertain_indices = uncertain_indices;
}

AdaptiveTokenMask::AdaptiveTokenMask(
    size_t vocab_size,
    const std::vector<std::pair<int32_t, std::string>>& sorted_decoded_vocab,
    const std::vector<int32_t>& accepted_indices,
    const std::vector<int32_t>& uncertain_indices
) {
  auto size_acc = accepted_indices.size();

  store_type = size_acc >= USE_BITSET_THRESHOLD ? StoreType::kAcceptedBitset : StoreType::kAccepted;

  if (store_type == StoreType::kAcceptedBitset) {
    accepted_bitset = DynamicBitset(vocab_size);
    for (auto idx : accepted_indices) {
      accepted_bitset.Set(sorted_decoded_vocab[idx].first, true);
    }
  } else {
    XGRAMMAR_DCHECK(store_type == StoreType::kAccepted);
    this->accepted_indices = accepted_indices;
  }
  this->uncertain_indices = uncertain_indices;
}

std::string AdaptiveTokenMask::Print(const TokenizerInfo& tokenizer_info) const {
  constexpr int kMaxPrintTokens = 100;
  std::stringstream ss;
  const auto& sorted_decoded_vocab = tokenizer_info.GetSortedDecodedVocab();
  std::vector<int32_t> accepted_indices;
  std::vector<int32_t> rejected_indices;
  std::unordered_set<int32_t> uncertain_indices_set(
      uncertain_indices.begin(), uncertain_indices.end()
  );

  accepted_indices.reserve(sorted_decoded_vocab.size());
  rejected_indices.reserve(sorted_decoded_vocab.size());

  if (store_type == StoreType::kAcceptedBitset) {
    for (int i = 0; i < static_cast<int>(sorted_decoded_vocab.size()); ++i) {
      if (uncertain_indices_set.count(i)) {
        continue;
      }
      if (accepted_bitset[sorted_decoded_vocab[i].first]) {
        accepted_indices.push_back(i);
      } else {
        rejected_indices.push_back(i);
      }
    }
  } else if (store_type == StoreType::kAccepted) {
    accepted_indices = this->accepted_indices;
    // Reject indices = [0, sorted_decoded_vocab.size()) \ accepted_indices \ uncertain_indices
    int acc_ptr = 0;
    for (int i = 0; i < static_cast<int>(sorted_decoded_vocab.size()); ++i) {
      while (acc_ptr < static_cast<int>(accepted_indices.size()) && accepted_indices[acc_ptr] < i) {
        ++acc_ptr;
      }
      if (acc_ptr < static_cast<int>(accepted_indices.size()) && accepted_indices[acc_ptr] == i) {
        continue;
      }
      if (uncertain_indices_set.count(i)) {
        continue;
      }
      rejected_indices.push_back(i);
    }
  } else {
    XGRAMMAR_DCHECK(store_type == StoreType::kRejected);
    rejected_indices = this->rejected_indices;
    // Accepted indices = [0, sorted_decoded_vocab.size()) \ rejected_indices \ uncertain_indices
    int rej_ptr = 0;
    for (int i = 0; i < static_cast<int>(sorted_decoded_vocab.size()); ++i) {
      while (rej_ptr < static_cast<int>(rejected_indices.size()) && rejected_indices[rej_ptr] < i) {
        ++rej_ptr;
      }
      if (rej_ptr < static_cast<int>(rejected_indices.size()) && rejected_indices[rej_ptr] == i) {
        continue;
      }
      if (uncertain_indices_set.count(i)) {
        continue;
      }
      accepted_indices.push_back(i);
    }
  }

  std::string storage_type_str = store_type == StoreType::kAcceptedBitset ? "AcceptedBitset"
                                 : store_type == StoreType::kAccepted     ? "Accepted"
                                                                          : "Rejected";

  ss << "AdaptiveTokenMask(num_tokens=" << sorted_decoded_vocab.size()
     << ", accepted_num=" << accepted_indices.size() << ", rejected_num=" << rejected_indices.size()
     << ", uncertain_num=" << uncertain_indices.size() << ", storage_type=" << storage_type_str
     << ",\n";

  // Convert indices to token ids for printing
  std::vector<int32_t> accepted_token_ids;
  std::vector<int32_t> rejected_token_ids;
  std::vector<int32_t> uncertain_token_ids;
  accepted_token_ids.reserve(accepted_indices.size());
  rejected_token_ids.reserve(rejected_indices.size());
  uncertain_token_ids.reserve(uncertain_indices.size());

  for (auto idx : accepted_indices) {
    accepted_token_ids.push_back(sorted_decoded_vocab[idx].first);
  }
  std::sort(accepted_token_ids.begin(), accepted_token_ids.end());
  for (auto idx : rejected_indices) {
    rejected_token_ids.push_back(sorted_decoded_vocab[idx].first);
  }
  std::sort(rejected_token_ids.begin(), rejected_token_ids.end());
  for (auto idx : uncertain_indices) {
    uncertain_token_ids.push_back(sorted_decoded_vocab[idx].first);
  }
  std::sort(uncertain_token_ids.begin(), uncertain_token_ids.end());

  ss << "accepted=" << PrintTokenByIds(accepted_token_ids, tokenizer_info, kMaxPrintTokens)
     << ",\nrejected=" << PrintTokenByIds(rejected_token_ids, tokenizer_info, kMaxPrintTokens)
     << ",\nuncertain=" << PrintTokenByIds(uncertain_token_ids, tokenizer_info, kMaxPrintTokens)
     << "\n)";
  return ss.str();
}

/************** CompiledGrammar::Impl **************/

picojson::value SerializeJSONValue(const CompiledGrammar::Impl& impl) {
  auto result = picojson::object{};
  result["grammar"] = AutoSerializeJSONValue(impl.grammar);
  result["tokenizer_metadata"] = impl.tokenizer_info->DumpMetadataValue();
  std::unique_lock<std::mutex> lock(impl.adaptive_token_mask_cache_mutex, std::defer_lock);
  if (impl.enable_dynamic_compilation) {
    lock.lock();
  }
  result["adaptive_token_mask_cache"] = AutoSerializeJSONValue(impl.adaptive_token_mask_cache);
  return picojson::value(result);
}

std::optional<SerializationError> DeserializeJSONValue(
    CompiledGrammar::Impl* impl,
    const picojson::value& json_value,
    const TokenizerInfo& tokenizer_info
) {
  const auto& type_name = "CompiledGrammar";
  if (!json_value.is<picojson::object>()) {
    return ConstructDeserializeError("Expect an object", type_name);
  }
  const auto& object = json_value.get<picojson::object>();
  if (object.find("grammar") == object.end()) {
    return ConstructDeserializeError("Expect a 'grammar' field", type_name);
  }
  if (auto error = AutoDeserializeJSONValue(&(impl->grammar), object["grammar"], type_name)) {
    return error;
  }
  if (impl->grammar.IsNull()) {
    return ConstructDeserializeError("Expect a non-null grammar", type_name);
  }
  if (object.find("tokenizer_metadata") == object.end()) {
    return ConstructDeserializeError("Expect a 'tokenizer_metadata' field", type_name);
  }
  const auto& tokenizer_metadata = object["tokenizer_metadata"];
  if (auto error = tokenizer_info->CheckMetadataMatch(tokenizer_metadata)) {
    return ConstructDeserializeError(
        std::string("Tokenizer metadata mismatch: ") + error->what(), type_name
    );
  }
  impl->tokenizer_info = tokenizer_info;
  if (object.find("adaptive_token_mask_cache") == object.end()) {
    return ConstructDeserializeError("Expect a 'adaptive_token_mask_cache' field", type_name);
  }
  if (auto error = AutoDeserializeJSONValue(
          &(impl->adaptive_token_mask_cache), object["adaptive_token_mask_cache"], type_name
      )) {
    return error;
  }
  // The masks index sorted_decoded_vocab and are OR-ed into a vocab_size-bit bitset, so their
  // contents must match the tokenizer they are deserialized with.
  const int64_t num_sorted_tokens = tokenizer_info.GetSortedDecodedVocab().size();
  auto indices_ok = [&](const std::vector<int32_t>& indices) {
    return std::all_of(indices.begin(), indices.end(), [&](int32_t index) {
      return index >= 0 && index < num_sorted_tokens;
    });
  };
  for (const auto& [state, mask] : impl->adaptive_token_mask_cache) {
    // PopulateRepeatInteriorBitsets below looks the state's rule up in the grammar.
    if (state.rule_id >= impl->grammar->NumRules()) {
      return ConstructDeserializeError(
          "adaptive_token_mask_cache contains a state whose rule does not exist", type_name
      );
    }
    using StoreType = AdaptiveTokenMask::StoreType;
    const bool store_type_ok = mask.store_type == StoreType::kAccepted ||
                               mask.store_type == StoreType::kRejected ||
                               mask.store_type == StoreType::kAcceptedBitset;
    const bool bitset_ok = mask.store_type != StoreType::kAcceptedBitset ||
                           mask.accepted_bitset.Size() == tokenizer_info.GetVocabSize();
    if (!store_type_ok || !bitset_ok || !indices_ok(mask.accepted_indices) ||
        !indices_ok(mask.rejected_indices) || !indices_ok(mask.uncertain_indices)) {
      return ConstructDeserializeError(
          "adaptive_token_mask_cache contains a mask that does not match the tokenizer", type_name
      );
    }
  }
  // The repeat-interior fast path is derived from the grammar, so it is rebuilt here instead of
  // being part of the serialized form.
  PopulateRepeatInteriorBitsets(impl->grammar, tokenizer_info, &impl->adaptive_token_mask_cache);
  return std::nullopt;
}

/************** CompiledGrammar **************/

std::size_t MemorySize(const CompiledGrammar::Impl& impl) {
  std::unique_lock<std::mutex> lock(impl.adaptive_token_mask_cache_mutex, std::defer_lock);
  if (impl.enable_dynamic_compilation) {
    lock.lock();
  }
  return MemorySize(impl.grammar) + MemorySize(impl.adaptive_token_mask_cache) +
         MemorySize(impl.tag_dispatch_rule_id_to_second_slicing_bitset);
}

std::size_t CompiledGrammar::MemorySizeBytes() const { return MemorySize(*pimpl_); }

Grammar CompiledGrammar::GetGrammar() const { return pimpl_->GetGrammar(); }

TokenizerInfo CompiledGrammar::GetTokenizerInfo() const { return pimpl_->GetTokenizerInfo(); }

/*! \brief Return the serialized JSON string of the compiled grammar. */
std::string CompiledGrammar::SerializeJSON() const {
  if (pimpl_->enable_dynamic_compilation) {
    pimpl_->MaterializeAdaptiveTokenMaskCache();
  }
  return AutoSerializeJSON(*this, true);
}

/*! \brief Deserialize a compiled grammar from a JSON string and tokenizer info. */
std::variant<CompiledGrammar, SerializationError> CompiledGrammar::DeserializeJSON(
    const std::string& json_string, const TokenizerInfo& tokenizer_info
) {
  picojson::value json_value;
  if (auto error = ParseJSON(json_value, json_string); !error.empty()) {
    return InvalidJSONError("Failed to parse JSON: " + error);
  }
  if (!json_value.is<picojson::object>()) {
    return DeserializeFormatError("Expect an object");
  }
  const auto& object = json_value.get<picojson::object>();
  if (auto error = SerializeVersion::Check(object)) {
    return error.value();
  }
  auto impl = std::make_shared<CompiledGrammar::Impl>();
  if (auto error = DeserializeJSONValue(impl.get(), json_value, tokenizer_info)) {
    return error.value();
  }
  return CompiledGrammar(std::move(impl));
}

}  // namespace xgrammar
