/*!
 *  Copyright (c) 2024 by Contributors
 * \file xgrammar/compiled_grammar_impl.h
 * \brief The header for the data structures of the compiled grammar.
 */
#ifndef XGRAMMAR_COMPILED_GRAMMAR_IMPL_H_
#define XGRAMMAR_COMPILED_GRAMMAR_IMPL_H_

#include <xgrammar/grammar.h>

#include <condition_variable>
#include <exception>
#if XGRAMMAR_BUILD_CXX_TESTS
#include <functional>
#endif
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "earley_parser.h"
#include "support/dynamic_bitset.h"
#include "support/reflection.h"
#include "xgrammar/compiler.h"
#include "xgrammar/exception.h"

namespace xgrammar {

class RuleLevelCache;

/******************* CompiledGrammar Datastructures *******************/

/*!
 * \brief Preprocessed information, for a given specific ParserState, divides the token set
 * into three categories: accepted, rejected, and uncertain.
 * Accepted: tokens that can be determined by the current ParserState to be acceptable
 * Rejected: tokens that can be determined by the current ParserState to be unacceptable
 * Uncertain: tokens that need the state of the parent ParserStates to determine if acceptable
 *
 * \note uncertain indices are stored directly. Accepted / rejected indices have three ways to
 * store to reduce memory and computation usage. See StoreType.
 * \note These indices are the indices of sorted_decoded_vocab in the CompiledGrammar
 * object, instead of the token ids. That helps the matching process.
 */
struct AdaptiveTokenMask {
  enum class StoreType {
    // Only store all accepted token indices. Then rejected indices = all_indices - accepted_indices
    // - uncertain_indices. This is useful when |accepted_indices| < |rejected_indices|.
    kAccepted = 0,
    // Only store all rejected token indices. Then accepted indices = all_indices - rejected_indices
    // - uncertain_indices. This is useful when |accepted_indices| > |rejected_indices|.
    kRejected = 1,
    // Store all accepted token indices in a bitset. This is useful when both |accepted_indices| and
    // |rejected_indices| are large.
    kAcceptedBitset = 2
  };
  StoreType store_type;

  static constexpr int USE_BITSET_THRESHOLD = 1000;

  std::vector<int32_t> accepted_indices;
  std::vector<int32_t> rejected_indices;
  DynamicBitset accepted_bitset;

  std::vector<int32_t> uncertain_indices;

  /*!
   * \brief Fast path for the body state of a counted repetition of a single character class.
   *
   * `repeat_interior_bitsets[i]` holds every token whose legality in this state is decided by the
   * repetition budget alone, and that consumes at most `repeat_interior_char_counts[i]`
   * repetitions; the counts are strictly increasing. Such a token stays inside the class, possibly
   * ending inside a codepoint. It is legal exactly when the repetition budget left in the parent
   * state covers it. That budget is not part of the compiled state, so the matcher reads it from
   * the parse history and picks the matching bitset; the mask itself stays count-independent.
   *
   * `repeat_exit_tokens` lists (repetitions consumed, token id) for every token that leaves the
   * repetition on its last byte. Such a token is legal exactly when the repetitions it consumes
   * fit the budget and, with those before it, reach the lower bound of the repetition.
   *
   * `repeat_parent_exit_tokens` does the same for the tokens that leave the repetition before
   * their last byte, per repetition parent: the bytes after the repetition were classified at
   * compile time from the parent state, with the parent rule's lookahead. A token is listed for
   * the parents that accept those bytes; the parents that reject them reject the token.
   *
   * These tokens are removed from the mask's own accepted and uncertain classes, and the mask
   * lists its accepted tokens explicitly, so a token that does not fit is rejected by this state.
   * Only body rules found by the eligibility analysis in PopulateRepeatInteriorBitsets get them.
   *
   * This is derived data: it is deliberately not part of the serialized form (see
   * XGRAMMAR_MEMBER_TABLE below) and is recomputed by PopulateRepeatInteriorBitsets whenever a
   * compiled grammar is built or deserialized. The serialized mask still lacks the tokens moved
   * here, so a runtime that does not recompute them must not load it: the serialization version
   * was bumped for this.
   */
  std::vector<int32_t> repeat_interior_char_counts;
  std::vector<DynamicBitset> repeat_interior_bitsets;
  std::vector<std::pair<int32_t, int32_t>> repeat_exit_tokens;

  /*! \brief Sorted (parent rule id, parent element id, repetitions consumed, token id). */
  std::vector<std::tuple<int32_t, int32_t, int32_t, int32_t>> repeat_parent_exit_tokens;

  /*! \brief Default constructor. Only for deserialization. */
  AdaptiveTokenMask() = default;

  AdaptiveTokenMask(
      size_t vocab_size,
      const std::vector<std::pair<int32_t, std::string>>& sorted_decoded_vocab,
      const std::vector<int32_t>& accepted_indices,
      const std::vector<int32_t>& rejected_indices,
      const std::vector<int32_t>& uncertain_indices
  );

  AdaptiveTokenMask(
      size_t vocab_size,
      const std::vector<std::pair<int32_t, std::string>>& sorted_decoded_vocab,
      const std::vector<int32_t>& accepted_indices,
      const std::vector<int32_t>& uncertain_indices
  );

  std::string Print(const TokenizerInfo& tokenizer_info) const;

  friend std::size_t MemorySize(const AdaptiveTokenMask& mask) {
    return MemorySize(mask.uncertain_indices) + MemorySize(mask.accepted_indices) +
           MemorySize(mask.rejected_indices) + MemorySize(mask.accepted_bitset) +
           MemorySize(mask.repeat_interior_char_counts) + MemorySize(mask.repeat_interior_bitsets) +
           MemorySize(mask.repeat_exit_tokens) + MemorySize(mask.repeat_parent_exit_tokens);
  }
};

XGRAMMAR_MEMBER_TABLE(
    AdaptiveTokenMask,
    "store_type",
    &AdaptiveTokenMask::store_type,
    "accepted_indices",
    &AdaptiveTokenMask::accepted_indices,
    "rejected_indices",
    &AdaptiveTokenMask::rejected_indices,
    "accepted_bitset",
    &AdaptiveTokenMask::accepted_bitset,
    "uncertain_indices",
    &AdaptiveTokenMask::uncertain_indices
);

/*!
 * \brief All information that we need to match tokens in the tokenizer to the specified grammar.
 * It is the result of preprocessing.
 * \sa xgrammar::GrammarMatcher
 */
class CompiledGrammar::Impl {
 public:
  /*! \brief The grammar for the GrammarMatcher. */
  Grammar grammar{NullObj{}};

  /*! \brief The tokenizer information. */
  TokenizerInfo tokenizer_info{NullObj{}};

  /*! \brief Default constructor. */
  Impl() = default;

  /*! \brief Mapping from the parser state to the adaptive token mask. */
  std::unordered_map<ParserState, AdaptiveTokenMask, StateHashForCache, StateEqualForCache>
      adaptive_token_mask_cache;

  /*! \brief Protects on-demand token mask cache insertion and cache serialization. */
  mutable std::mutex adaptive_token_mask_cache_mutex;

  // Transient coordination, excluded from serialization and persistent mask memory accounting.
  // All fields and both maps are protected by adaptive_token_mask_cache_mutex.
  struct PendingMask {
    std::condition_variable ready;
    bool done{false};
    const AdaptiveTokenMask* result{nullptr};
    std::exception_ptr error;
  };
  std::unordered_map<
      ParserState,
      std::shared_ptr<PendingMask>,
      StateHashForCache,
      StateEqualForCache>
      pending_masks;

#if XGRAMMAR_BUILD_CXX_TESTS
  // Set before starting workers. Builder callbacks run outside the cache mutex; waiter callbacks
  // run under it and must not block or throw. Absent from production builds.
  std::function<void(const ParserState&, bool is_builder)> mask_build_test_hook;
#endif

  /*! \brief Whether missing token mask cache entries should be generated on demand. */
  bool enable_dynamic_compilation{false};

  /*! \brief Reusable cache shared by grammars created from the same compiler. */
  std::shared_ptr<RuleLevelCache> rule_level_cache;

  /*! \brief Tag dispatch data needed to generate token masks on demand. */
  std::unordered_map<int32_t, DynamicBitset> tag_dispatch_rule_id_to_second_slicing_bitset;

  /*! \brief Get an existing token mask or generate and cache it on demand. */
  const AdaptiveTokenMask& GetAdaptiveTokenMask(const ParserState& state);

  // Called only after a dynamic cache miss, with the cache mutex still held. Keep cold-build
  // state and exception cleanup out of the frequently executed completed-cache lookup.
  const AdaptiveTokenMask& GetAdaptiveTokenMaskOnCacheMiss(
      const ParserState& state, std::unique_lock<std::mutex> lock
  );

  /*! \brief Generate every token mask before serialization. */
  void MaterializeAdaptiveTokenMaskCache();

  Grammar GetGrammar() const { return grammar; }

  TokenizerInfo GetTokenizerInfo() const { return tokenizer_info; }

  friend struct member_trait<Impl>;
  friend picojson::value SerializeJSONValue(const Impl& impl);
  friend std::optional<SerializationError> DeserializeJSONValue(
      CompiledGrammar::Impl* impl,
      const picojson::value& json_value,
      const TokenizerInfo& tokenizer_info
  );
  friend std::size_t MemorySize(const Impl& impl);
};

/*! \brief How the state after a counted repetition classifies the bytes a token has left. */
enum class RepeatExitClass { kAccepted, kRejected, kUncertain };

/*!
 * \brief Classify each of `byte_strings` from the state `element_id` of rule `rule_id` the way
 * the token mask of that state classifies a token with those bytes: with the rule's lookahead,
 * and leaving to the matcher what the lookahead cannot decide. Defined in grammar_compiler.cc.
 */
std::vector<RepeatExitClass> ClassifyBytesAfterRepetition(
    const Grammar& grammar,
    const TokenizerInfo& tokenizer_info,
    int32_t rule_id,
    int32_t element_id,
    const std::vector<std::string>& byte_strings
);

/*!
 * \brief Compute the counted-repetition fast path data for every mask in `cache`.
 *
 * Applies to the start state of a rule that matches one codepoint of a character class, when
 * every reference to the rule is a repeat edge followed only by bytes that no codepoint of the
 * class starts with. For those states, record the tokens decided by the repetition bounds alone,
 * with the repetitions they consume, and take them out of the mask's own classes so that the
 * matcher can decide them with a bound check.
 */
void PopulateRepeatInteriorBitsets(
    const Grammar& grammar,
    const TokenizerInfo& tokenizer_info,
    std::unordered_map<ParserState, AdaptiveTokenMask, StateHashForCache, StateEqualForCache>* cache
);

XGRAMMAR_MEMBER_TABLE(
    CompiledGrammar::Impl,
    "grammar",
    &CompiledGrammar::Impl::grammar,
    "tokenizer_info",
    &CompiledGrammar::Impl::tokenizer_info,
    "adaptive_token_mask_cache",
    &CompiledGrammar::Impl::adaptive_token_mask_cache
);

}  // namespace xgrammar

#endif  // XGRAMMAR_COMPILED_GRAMMAR_IMPL_H_
