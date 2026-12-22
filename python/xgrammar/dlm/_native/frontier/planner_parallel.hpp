#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>

namespace fa_decode::planner_parallel {

// One bounded native team per process, not per schema/ticket. The submitting
// planner participates. A busy team is an inline fallback, never another
// request's queue. Callbacks borrow stack/POD spans until the synchronous join;
// no Python, CUDA, task allocation, or per-dispatch thread creation.
class Team final {
 public:
  static constexpr std::size_t kMaxThreads = 8;
  static constexpr std::size_t kDefaultThreads = 4;
  explicit Team(std::size_t threads) : width_(std::clamp(threads, std::size_t{1}, kMaxThreads)) {
    try {
      for (std::size_t i = 1; i < width_; ++i) threads_[i - 1] = std::thread([this] { Worker(); });
    } catch (...) {
      Stop();
      throw;
    }
  }
  ~Team() { Stop(); }
  Team(const Team&) = delete;
  Team& operator=(const Team&) = delete;
  std::size_t width() const { return width_; }

  template <class F>
  bool For(std::size_t count, std::size_t grain, F&& fn) {
    if (!count) return false;
    grain = std::max<std::size_t>(1, grain);
    if (width_ == 1 || count / grain < 2) {
      fn(0, count);
      return false;
    }
    std::unique_lock<std::mutex> admission(admission_, std::try_to_lock);
    if (!admission.owns_lock()) {
      fn(0, count);
      return false;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      context_ = &fn;
      callback_ = [](void* p, std::size_t begin, std::size_t end) {
        (*static_cast<std::remove_reference_t<F>*>(p))(begin, end);
      };
      count_ = count;
      chunk_ = std::max(grain, count / (width_ * 4));
      next_.store(0, std::memory_order_relaxed);
      error_ = nullptr;
      pending_ = width_ - 1;
      ++generation_;
    }
    ready_.notify_all();
    Execute();
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [&] { return pending_ == 0; });
    context_ = nullptr;
    if (error_) std::rethrow_exception(error_);
    return true;
  }

  // Partition whole rows by their actual word work. A row's ordered hash and
  // reduction stay together; only independent rows move between workers.
  // False means NO work was executed (unlike For's inline return value).
  template <class Weight, class F>
  bool TryWeighted(std::size_t count, std::size_t minimum_work, Weight&& weight, F&& fn) {
    if (width_ == 1 || count < width_ * 2) return false;
    std::size_t total = 0;
    for (std::size_t i = 0; i < count; ++i) total += weight(i);
    if (total < minimum_work) return false;
    const auto goal = std::max<std::size_t>(1, total / (width_ * 4));
    std::array<std::size_t, kMaxThreads * 4 + 1> ends{};
    std::size_t parts = 0, work = 0;
    for (std::size_t i = 0; i < count; ++i) {
      work += weight(i);
      if (work >= goal && parts + 1 < width_ * 4 && i + 1 < count) {
        ends[++parts] = i + 1;
        work = 0;
      }
    }
    ends[++parts] = count;
    For(parts, 1, [&](std::size_t begin, std::size_t end) {
      for (auto p = begin; p < end; ++p) fn(ends[p], ends[p + 1]);
    });
    return true;
  }

 private:
  void Execute() noexcept {
    try {
      for (;;) {
        const auto begin = next_.fetch_add(chunk_, std::memory_order_relaxed);
        if (begin >= count_) break;
        callback_(context_, begin, std::min(count_, begin + chunk_));
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!error_) error_ = std::current_exception();
    }
  }
  void Worker() {
    std::size_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return stopping_ || generation_ != seen; });
        if (stopping_) return;
        seen = generation_;
      }
      Execute();
      std::lock_guard<std::mutex> lock(mutex_);
      if (--pending_ == 0) done_.notify_one();
    }
  }
  void Stop() noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_all();
    for (auto& thread : threads_)
      if (thread.joinable()) thread.join();
  }
  const std::size_t width_;
  std::array<std::thread, kMaxThreads - 1> threads_;
  std::mutex admission_, mutex_;
  std::condition_variable ready_, done_;
  bool stopping_ = false;
  std::size_t generation_ = 0, pending_ = 0, count_ = 0, chunk_ = 1;
  std::atomic<std::size_t> next_{0};
  void* context_ = nullptr;
  void (*callback_)(void*, std::size_t, std::size_t) = nullptr;
  std::exception_ptr error_;
};

inline std::size_t ConfiguredThreads() {
  const char* value = std::getenv("FA_DECODE_PLANNER_CPU_THREADS");
  if (value && value[0] >= '1' && value[0] <= '8' && value[1] == '\0')
    return static_cast<std::size_t>(value[0] - '0');
  return std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, Team::kDefaultThreads);
}
inline Team& SharedTeam() {
  static Team team(ConfiguredThreads());  // initialized at service admission
  return team;
}
inline bool WorkBalancedEnabled() {
  static const bool enabled = [] {
    const char* flag = std::getenv("FA_DECODE_PLANNER_WORK_BALANCED");
    return flag && std::strcmp(flag, "1") == 0;
  }();
  return enabled;
}
}  // namespace fa_decode::planner_parallel
