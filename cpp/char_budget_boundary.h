/*!
 *  Copyright (c) 2026 by Contributors
 * \file xgrammar/char_budget_boundary.h
 * \brief Analysis that decides tokens near a character budget (max_chars) without replaying them.
 */
#ifndef XGRAMMAR_CHAR_BUDGET_BOUNDARY_H_
#define XGRAMMAR_CHAR_BUDGET_BOUNDARY_H_

#include <xgrammar/grammar.h>
#include <xgrammar/tokenizer_info.h>

#include <cstdint>
#include <vector>

namespace xgrammar {

/*!
 * \brief Which tokens can still be accepted when they are longer than the remaining budget.
 *
 * Let a state have a budget of R more codepoints. A token of at most R codepoints never meets the
 * budget, so its adaptive token mask entry stands. A longer token must leave the budgeted rule
 * within its first R codepoints. If the budgeted rule can end after every codepoint, the budget is
 * never relaxed, and such a token must have, after at most R codepoints, bytes that can follow the
 * rule. Only the tokens with such bytes have to be replayed by the parser.
 *
 * The analysis is recomputed from the grammar and the tokenizer, and is not serialized.
 */
struct CharBudgetBoundaryInfo {
  struct ExitTokens {
    /*! \brief Sorted vocabulary indices of the tokens that have bytes that can follow the rule, and
     * of the tokens whose characters cannot be counted without the context. */
    std::vector<int32_t> indices;
    /*! \brief For each of them, the number of codepoints before the first such bytes, or 0. */
    std::vector<int32_t> num_chars_before_exit;
  };

  /*!
   * \brief For each rule, the index of its tokens in exit_tokens, or -1 if a state of the rule must
   * use the general replay. Empty if no rule qualifies.
   */
  std::vector<int32_t> rule_to_exit_tokens;
  std::vector<ExitTokens> exit_tokens;

  /*! \brief The exit tokens for the states of the rule, or nullptr for the general replay. */
  const ExitTokens* GetExitTokens(int32_t rule_id) const {
    if (rule_id < 0 || rule_id >= static_cast<int32_t>(rule_to_exit_tokens.size()) ||
        rule_to_exit_tokens[rule_id] < 0) {
      return nullptr;
    }
    return &exit_tokens[rule_to_exit_tokens[rule_id]];
  }

  /*! \brief Analyze an optimized grammar. */
  static CharBudgetBoundaryInfo Build(const Grammar& grammar, const TokenizerInfo& tokenizer_info);

  friend std::size_t MemorySize(const CharBudgetBoundaryInfo& info);
};

}  // namespace xgrammar

#endif  // XGRAMMAR_CHAR_BUDGET_BOUNDARY_H_
