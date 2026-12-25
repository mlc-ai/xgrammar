#ifndef XGRAMMAR_MATCHER_WORK_H_
#define XGRAMMAR_MATCHER_WORK_H_

#include <cstdint>

namespace xgrammar {

// The scalar matcher is synchronous. Trial copies and recursive calls on the
// same thread must spend the same allowance. No pointer escapes the scope.
class MatcherWork {
 public:
  struct Exhausted {};

  explicit MatcherWork(int64_t limit) : remaining_(limit), previous_(active_) { active_ = this; }
  ~MatcherWork() { active_ = previous_; }
  MatcherWork(const MatcherWork&) = delete;
  MatcherWork& operator=(const MatcherWork&) = delete;

  static void Charge() {
    if (active_ != nullptr) {
      if (active_->remaining_ == 0) {
        throw Exhausted{};
      }
      --active_->remaining_;
    }
  }

 private:
  int64_t remaining_;
  MatcherWork* previous_;
  inline static thread_local MatcherWork* active_ = nullptr;
};

}  // namespace xgrammar
#endif  // XGRAMMAR_MATCHER_WORK_H_
