#include <gtest/gtest.h>
#include <xgrammar/xgrammar.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <future>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "support/logging.h"
#include "support/thread_safe_cache.h"

using namespace xgrammar;

struct CompletionFailureKey {
  int value;
  inline static thread_local int hashes_until_failure = -1;
  inline static thread_local std::promise<void>* lookup_started = nullptr;
  bool operator==(const CompletionFailureKey& other) const { return value == other.value; }
};

namespace std {
template <>
struct hash<CompletionFailureKey> {
  size_t operator()(const CompletionFailureKey& key) const {
    if (CompletionFailureKey::lookup_started != nullptr) {
      CompletionFailureKey::lookup_started->set_value();
      CompletionFailureKey::lookup_started = nullptr;
    }
    if (CompletionFailureKey::hashes_until_failure == 0) throw std::bad_alloc();
    if (CompletionFailureKey::hashes_until_failure > 0) {
      --CompletionFailureKey::hashes_until_failure;
    }
    return std::hash<int>{}(key.value);
  }
};
}  // namespace std

namespace {

// static_assert(
//     sizeof(CompiledGrammar) >= sizeof(std::size_t),
//     "Our test requires that CompiledGrammar is at least as large as std::size_t"
// );

// // simulate a CompiledGrammar object
// struct MockGrammar {
//   std::size_t uuid;
//   std::byte padding[sizeof(CompiledGrammar) - sizeof(std::size_t)];
//   MockGrammar() = default;
//   MockGrammar(std::size_t uuid) : uuid(uuid) {}
// };

// struct SizeEstimator {
//   template <typename T>
//   std::size_t operator()(const T&) const {
//     return 1;
//   }
// };

// using namespace std::chrono_literals;

// struct Computer0 {
//   inline static auto counter = std::atomic_size_t{};
//   inline static constexpr auto kSleepTime = 1000ms;
//   MockGrammar operator()(std::size_t key) const {
//     std::this_thread::sleep_for(kSleepTime);  // simulate a slow operation
//     return MockGrammar{counter++};
//   }
// };

// constexpr auto kUnlimited = std::size_t(-1);
// constexpr auto kOverheadRatio = 0.1;

// TEST(XGrammarParallelTest, CacheContention) {
//   XGRAMMAR_LOG_INFO << "Testing the contention performance of the cache (no eviction)";
//   constexpr auto kReadGroup = 8;
//   const auto kNumThreads = int(std::thread::hardware_concurrency()) * 4;

//   // never evict
//   auto cache = ThreadSafeLRUCache<std::size_t, MockGrammar, Computer0,
//   SizeEstimator>{kUnlimited};

//   auto futures = std::vector<std::future<std::size_t>>{};
//   futures.reserve(kNumThreads);
//   const auto tic = std::chrono::high_resolution_clock::now();
//   const auto target = tic + 1s;

//   for (int i = 0; i < kNumThreads; ++i) {
//     futures.push_back(std::async(std::launch::async, [=, &cache] {
//       std::this_thread::sleep_until(target);
//       auto sum = std::size_t{};
//       // write group: they should not compete with each other
//       for (int j = 0; j < kNumThreads; ++j) {
//         sum += cache.Get((i + j) % kNumThreads).uuid;
//       }
//       // read group: they should not compete with each other
//       for (int k = 0; k < kReadGroup; ++k) {
//         for (int j = 0; j < kNumThreads; ++j) {
//           sum += cache.Get((i + j) % kNumThreads).uuid;
//         }
//       }
//       return sum;
//     }));
//   }

//   const auto kResult = std::size_t(kNumThreads) * (kNumThreads - 1) / 2 * (1 + kReadGroup);
//   for (int i = 0; i < kNumThreads; ++i) EXPECT_EQ(futures[i].get(), kResult);

//   const auto toc = std::chrono::high_resolution_clock::now();
//   const auto dur = std::chrono::duration_cast<std::chrono::milliseconds>(toc - tic);

//   // remove 1s sleep time and computing sleep time
//   const auto overhead = dur - 1s - Computer0::kSleepTime;

//   XGRAMMAR_LOG_INFO << "(1 write + " << kReadGroup << " reads) "
//                     << "* " << kNumThreads << " threads | "
//                     << "overhead = " << overhead.count() << "ms";

//   if (overhead > kOverheadRatio * kNumThreads * Computer0::kSleepTime + 1s) {
//     XGRAMMAR_LOG(WARNING) << "The overhead is too high, maybe the cache holds the lock too
//     long?";
//   }
// }

// TEST(XGrammarParallelTest, CacheEviction) {
//   XGRAMMAR_LOG_INFO << "Testing the eviction performance of the cache (always evict)";
//   constexpr auto kInsertGroup = 8;
//   const auto kNumThreads = int(std::thread::hardware_concurrency()) * 4;

//   // always evict
//   auto cache = ThreadSafeLRUCache<std::size_t, MockGrammar, Computer0, SizeEstimator>{0};

//   auto futures = std::vector<std::future<std::size_t>>{};
//   futures.reserve(kNumThreads);
//   const auto tic = std::chrono::high_resolution_clock::now();
//   const auto target = tic + 1s;

//   for (int i = 0; i < kNumThreads; ++i) {
//     futures.push_back(std::async(std::launch::async, [=, &cache] {
//       std::this_thread::sleep_until(target);
//       auto sum = std::size_t{};
//       // each thread writes to a different key
//       for (int j = 0; j < kInsertGroup; ++j) {
//         sum += cache.Get(i * kInsertGroup + j).uuid;
//       }
//       return sum;
//     }));
//   }

//   const auto kNumInsert = std::size_t(kNumThreads) * kInsertGroup;
//   const auto kResult = kNumInsert * (kNumInsert - 1) / 2;

//   auto sum = std::size_t{};
//   for (int i = 0; i < kNumThreads; ++i) sum += futures[i].get();
//   EXPECT_EQ(sum, kResult);

//   const auto toc = std::chrono::high_resolution_clock::now();
//   const auto dur = std::chrono::duration_cast<std::chrono::milliseconds>(toc - tic);

//   // remove 1s sleep time and computing sleep time
//   const auto overhead = dur - 1s - Computer0::kSleepTime * kInsertGroup;

//   XGRAMMAR_LOG_INFO << "(" << kInsertGroup << " writes) "
//                     << "* " << kNumThreads << " threads | "
//                     << "overhead = " << overhead.count() << "ms";

//   // shouldn't exceed compute + sleep time
//   if (overhead > kOverheadRatio * Computer0::kSleepTime * kNumThreads + 1s) {
//     XGRAMMAR_LOG(WARNING) << "The overhead is too high, maybe the cache holds the lock too
//     long?";
//   }
// }

// // A hook to ensure that the object will not be accessed after its destruction
// struct LifeSpanHook {
//  private:
//   inline static std::unordered_set<const void*> manager{};
//   inline static std::mutex mutex{};

//   static void unsafe_construct(const LifeSpanHook* ptr) {
//     // insert will return a pair of iterator and bool
//     EXPECT_TRUE(manager.insert(ptr).second);
//   }
//   static void unsafe_destruct(const LifeSpanHook* ptr) {
//     // erase will return 1 if the element is found and removed
//     EXPECT_TRUE(manager.erase(ptr));
//   }
//   static void unsafe_confirm(const LifeSpanHook* ptr) {
//     // ensure that the object is still alive
//     EXPECT_TRUE(manager.find(ptr) != manager.end());
//   }

//  public:
//   LifeSpanHook() {
//     const auto lock = std::lock_guard{mutex};
//     unsafe_construct(this);
//   }
//   LifeSpanHook(const LifeSpanHook& other) {
//     const auto lock = std::lock_guard{mutex};
//     unsafe_construct(this);
//     unsafe_confirm(&other);
//   }
//   LifeSpanHook& operator=(const LifeSpanHook& other) {
//     const auto lock = std::lock_guard{mutex};
//     unsafe_confirm(this);
//     unsafe_confirm(&other);
//     return *this;
//   }
//   ~LifeSpanHook() {
//     const auto lock = std::lock_guard{mutex};
//     unsafe_destruct(this);
//   }
//   void check() const {
//     const auto lock = std::lock_guard{mutex};
//     unsafe_confirm(this);
//   }
// };

// struct TestObject : LifeSpanHook {
//  private:
//   std::string name;

//  public:
//   TestObject() = default;
//   TestObject(std::string name) : name(std::move(name)) {}
//   TestObject& operator=(std::string name) {
//     this->check();
//     this->name = std::move(name);
//     return *this;
//   }
//   std::string to_string() const {
//     this->check();
//     return this->name;
//   }
//   std::size_t MemorySize() const {
//     this->check();
//     return 1;
//   }
// };

// struct Computer1 {
//   TestObject operator()(const TestObject& key) const {
//     std::this_thread::sleep_for(5s);  // simulate a slow operation
//     return TestObject{key};
//   }
// };

// TEST(XGrammarParallelTest, CacheCorrectness) {
//   auto cache = ThreadSafeLRUCache<std::string, TestObject, Computer1, SizeEstimator>{kUnlimited};

//   const auto kNumThreads = int(std::thread::hardware_concurrency()) * 16;
//   auto futures = std::vector<std::future<std::string>>{};
//   futures.reserve(kNumThreads);

//   for (auto i = 0; i < kNumThreads; ++i) {
//     futures.push_back(std::async(std::launch::async, [&cache, i] {
//       return cache.Get(std::to_string(-i)).to_string();
//     }));
//   }

//   // Wait the futures to block
//   std::this_thread::sleep_for(1s);

//   cache.Clear();

//   for (auto i = 0; i < kNumThreads; ++i) {
//     EXPECT_EQ(futures[i].get(), std::to_string(-i));
//   }
// }

using CacheComputer = std::function<std::size_t(const int&)>;
using CacheEstimator = std::function<std::size_t(const std::size_t&)>;
using SizedCache = ThreadSafeLRUCache<int, std::size_t, CacheComputer, CacheEstimator>;

TEST(ThreadSafeLRUCacheTest, CompletionEnforcesBudgetAndHitUpdatesLRU) {
  std::unordered_map<int, int> calls;
  SizedCache cache(
      100,
      [&](int key) {
        ++calls[key];
        return 40;
      },
      [](std::size_t value) { return value; }
  );
  cache.Get(1);
  cache.Get(2);
  cache.Get(1);  // Make key 2 the least recently used.
  cache.Get(3);
  EXPECT_EQ(cache.MemorySize(), 80);
  cache.Get(1);
  cache.Get(3);
  EXPECT_EQ(calls[1], 1);
  EXPECT_EQ(calls[3], 1);
  cache.Get(2);
  EXPECT_EQ(calls[2], 2);
  EXPECT_LE(cache.MemorySize(), 100);
}

TEST(ThreadSafeLRUCacheTest, OversizedZeroAndExactFit) {
  for (std::size_t budget : {0, 100}) {
    std::unordered_map<int, int> calls;
    SizedCache cache(
        budget,
        [&](int key) {
          ++calls[key];
          return key;
        },
        [](std::size_t value) { return value; }
    );
    cache.Get(static_cast<int>(budget));
    EXPECT_EQ(cache.MemorySize(), budget);
    EXPECT_EQ(cache.Get(101), 101);
    EXPECT_EQ(cache.MemorySize(), budget);
    cache.Get(static_cast<int>(budget));
    EXPECT_EQ(calls[static_cast<int>(budget)], 1);
    cache.Get(101);
    EXPECT_EQ(calls[101], 2);
    cache.Clear();
    EXPECT_EQ(cache.MemorySize(), 0);
    cache.Get(static_cast<int>(budget));
    EXPECT_EQ(calls[static_cast<int>(budget)], 2);
  }
}

TEST(ThreadSafeLRUCacheTest, ConcurrentMissesSkipPendingEntries) {
  std::promise<void> started[3];
  std::promise<void> release[3];
  std::shared_future<void> gates[3];
  for (int i = 0; i < 3; ++i) gates[i] = release[i].get_future().share();
  SizedCache cache(
      100,
      [&](int key) {
        started[key].set_value();
        gates[key].wait();
        return 60;
      },
      [](std::size_t value) { return value; }
  );
  std::future<std::size_t> results[3];
  for (int i = 0; i < 3; ++i) {
    results[i] = std::async(std::launch::async, [&, i] { return cache.Get(i); });
    started[i].get_future().wait();
  }
  EXPECT_EQ(cache.MemorySize(), 0);
  // Complete out of insertion order: eviction must skip pending entries.
  for (int i : {2, 1, 0}) {
    release[i].set_value();
    EXPECT_EQ(results[i].get(), 60);
    EXPECT_EQ(cache.MemorySize(), 60);
  }
}

TEST(ThreadSafeLRUCacheTest, SimultaneousCompletionsEnforceBudget) {
  constexpr int kThreads = 8;
  std::promise<void> started[kThreads];
  std::promise<void> release;
  auto gate = release.get_future().share();
  SizedCache cache(
      100,
      [&](int key) {
        started[key].set_value();
        gate.wait();
        return 60;
      },
      [](std::size_t value) { return value; }
  );
  std::vector<std::future<std::size_t>> results;
  for (int i = 0; i < kThreads; ++i) {
    results.push_back(std::async(std::launch::async, [&, i] { return cache.Get(i); }));
  }
  for (auto& signal : started) signal.get_future().wait();
  release.set_value();
  for (auto& result : results) EXPECT_EQ(result.get(), 60);
  EXPECT_EQ(cache.MemorySize(), 60);
}

TEST(ThreadSafeLRUCacheTest, SameKeyComputesOnce) {
  std::atomic<int> calls{0};
  std::promise<void> started;
  std::promise<void> release;
  auto gate = release.get_future().share();
  SizedCache cache(
      100,
      [&](int) {
        ++calls;
        started.set_value();
        gate.wait();
        return 60;
      },
      [](std::size_t value) { return value; }
  );
  auto first = std::async(std::launch::async, [&] { return cache.Get(1); });
  started.get_future().wait();
  std::vector<std::future<std::size_t>> waiters;
  for (int i = 0; i < 8; ++i) {
    waiters.push_back(std::async(std::launch::async, [&] { return cache.Get(1); }));
  }
  release.set_value();
  EXPECT_EQ(first.get(), 60);
  for (auto& waiter : waiters) EXPECT_EQ(waiter.get(), 60);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(cache.MemorySize(), 60);
}

TEST(ThreadSafeLRUCacheTest, ClearDuringComputationAndUnlimitedAccounting) {
  for (std::size_t budget : {std::size_t(100), SizedCache::kUnlimitedSize}) {
    std::promise<void> started;
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::atomic<int> calls{0};
    SizedCache cache(
        budget,
        [&](int) {
          if (++calls == 1) {
            started.set_value();
            gate.wait();
          }
          return 60;
        },
        [](std::size_t value) { return value; }
    );
    auto result = std::async(std::launch::async, [&] { return cache.Get(1); });
    started.get_future().wait();
    std::promise<void> clearing;
    auto clear = std::async(std::launch::async, [&] {
      clearing.set_value();
      cache.Clear();
    });
    clearing.get_future().wait();
    EXPECT_EQ(clear.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    release.set_value();
    EXPECT_EQ(result.get(), 60);
    clear.get();
    EXPECT_EQ(cache.MemorySize(), 0);
    EXPECT_EQ(cache.Get(1), 60);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(cache.MemorySize(), 60);
  }
}

TEST(ThreadSafeLRUCacheTest, ExceptionsAreSharedAndNotAccounted) {
  for (bool fail_estimator : {false, true}) {
    std::atomic<int> calls{0};
    SizedCache cache(
        100,
        [&](int) -> std::size_t {
          ++calls;
          if (!fail_estimator) throw std::runtime_error("compute failed");
          return 60;
        },
        [](std::size_t) -> std::size_t { throw std::runtime_error("estimate failed"); }
    );
    std::vector<std::future<void>> waiters;
    for (int i = 0; i < 8; ++i) {
      waiters.push_back(std::async(std::launch::async, [&] {
        EXPECT_THROW(cache.Get(1), std::runtime_error);
      }));
    }
    for (auto& waiter : waiters) waiter.get();
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(cache.MemorySize(), 0);
    cache.Clear();
    EXPECT_THROW(cache.Get(1), std::runtime_error);
    EXPECT_EQ(calls, 2);
  }
}

TEST(ThreadSafeLRUCacheTest, FinalizationFailureRollsBackAndCacheRemainsUsable) {
  using Computer = std::function<std::size_t(const CompletionFailureKey&)>;
  using Cache = ThreadSafeLRUCache<CompletionFailureKey, std::size_t, Computer, CacheEstimator>;
  // Fail either before the first eviction or after one successful eviction.
  for (int successful_hashes : {0, 1}) {
    bool inject_failure = true;
    Cache cache(
        100,
        [&](const CompletionFailureKey& key) { return key.value == 3 ? 90 : 40; },
        [&](std::size_t size) {
          if (size == 90 && inject_failure) {
            CompletionFailureKey::hashes_until_failure = successful_hashes;
          }
          return size;
        }
    );
    cache.Get({1});
    cache.Get({2});
    EXPECT_THROW(cache.Get({3}), std::bad_alloc);
    CompletionFailureKey::hashes_until_failure = -1;
    EXPECT_LE(cache.MemorySize(), 80);
    inject_failure = false;
    EXPECT_EQ(cache.Get({3}), 90);
    EXPECT_EQ(cache.MemorySize(), 90);
    cache.Clear();
    EXPECT_EQ(cache.MemorySize(), 0);
    EXPECT_EQ(cache.Get({1}), 40);
  }
}

TEST(ThreadSafeLRUCacheTest, FinalizationFailureNotifiesExistingWaiter) {
  using Computer = std::function<std::size_t(const CompletionFailureKey&)>;
  using Cache = ThreadSafeLRUCache<CompletionFailureKey, std::size_t, Computer, CacheEstimator>;
  std::promise<void> started;
  std::promise<void> release;
  auto gate = release.get_future().share();
  Cache failing_cache(
      100,
      [&](const CompletionFailureKey& key) {
        if (key.value == 2) {
          started.set_value();
          gate.wait();
          CompletionFailureKey::hashes_until_failure = 0;
        }
        return 60;
      },
      [](std::size_t size) { return size; }
  );
  failing_cache.Get({1});
  auto producer = std::async(std::launch::async, [&] { return failing_cache.Get({2}); });
  started.get_future().wait();
  std::promise<void> lookup;
  auto waiter = std::async(std::launch::async, [&] {
    CompletionFailureKey::lookup_started = &lookup;
    return failing_cache.Get({2});
  });
  lookup.get_future().wait();
  release.set_value();
  EXPECT_THROW(producer.get(), std::bad_alloc);
  EXPECT_THROW(waiter.get(), std::bad_alloc);
  failing_cache.Clear();
  EXPECT_EQ(failing_cache.MemorySize(), 0);
}

TEST(ThreadSafeLRUCacheTest, AccountingOverflowNotifiesCallerAndRollsBack) {
  SizedCache cache(
      SizedCache::kUnlimitedSize,
      [](int key) { return key == 1 ? std::size_t(-2) : std::size_t(2); },
      [](std::size_t value) { return value; }
  );
  cache.Get(1);
  EXPECT_THROW(cache.Get(2), std::overflow_error);
  EXPECT_EQ(cache.MemorySize(), std::size_t(-2));
  cache.Clear();
  EXPECT_EQ(cache.Get(2), 2);
  EXPECT_EQ(cache.MemorySize(), 2);
}

}  // namespace
