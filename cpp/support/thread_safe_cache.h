/*!
 * Copyright (c) 2024 by Contributors
 * \file xgrammar/support/thread_safe_cache.h
 * \brief The header for thread-safe caching functionality.
 */
#ifndef XGRAMMAR_SUPPORT_THREAD_SAFE_CACHE_H_
#define XGRAMMAR_SUPPORT_THREAD_SAFE_CACHE_H_

#include <atomic>
#include <chrono>  // IWYU pragma: keep
#include <cstddef>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "container.h"

namespace xgrammar {

/*!
 * \brief Primary template for ThreadSafeCache
 * \details This class provides thread-safe caching functionality in two forms:
 * 1. Single value cache when only Value template parameter is provided
 * 2. Key-value cache when both Key and Value template parameters are provided
 */
template <typename... Args>
class ThreadSafeCache;

/*!
 * \brief Thread-safe cache for a single computed value
 * \tparam Value The type of value being cached
 * \details Specialization that provides:
 * - Thread-safe access to a single cached value
 * - Lazy computation on first access
 * - Reader-writer locking for concurrent reads
 */
template <typename Value>
class ThreadSafeCache<Value> {
 public:
  /*!
   * \brief Constructs a new single-value cache
   * \param compute The function that computes the cached value
   */
  explicit ThreadSafeCache(std::function<Value()> compute) : compute_(std::move(compute)) {}

  /*!
   * \brief Gets or computes the cached value
   * \return The cached or newly computed value
   */
  Value Get() {
    // First try reading from cache with shared lock
    {
      std::shared_lock<std::shared_mutex> cache_lock(cache_mutex_);
      if (cache_.has_value()) {
        return cache_.value();  // Cache hit
      }
    }

    // Acquire exclusive lock to compute value
    std::unique_lock<std::shared_mutex> cache_lock(cache_mutex_);

    // Double-check to prevent redundant computation
    if (cache_.has_value()) {
      return cache_.value();
    }

    Value value = compute_();
    XGRAMMAR_DCHECK(!cache_.has_value());
    cache_ = value;
    return value;
  }

  /*!
   * \brief Clears the cached value
   * This function removes the cached value, so the next call to Get() will recompute it.
   */
  void Clear() {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mutex_);
    cache_.reset();
  }

 private:
  /*! \brief Optional container holding the cached value */
  std::optional<Value> cache_;
  /*! \brief Function used to compute the value when not cached */
  std::function<Value()> compute_;
  /*! \brief Reader-writer lock protecting access to cache_ */
  std::shared_mutex cache_mutex_;
};

/*!
 * \brief A thread-safe key-value cache with on-demand computation
 * \tparam Key The type of keys used to lookup values. Should be hashable.
 * \tparam Value The type of values stored in the cache
 * \details This cache provides thread-safe access to computed values with the following features:
 * - Lazy computation: Values are only computed when first requested
 * - Thread safety: Uses reader-writer locks for concurrent reads
 * - Parallel computation: Different keys can be computed simultaneously
 * - Double-checked locking: Prevents redundant computation
 */
template <typename Key, typename Value>
class ThreadSafeCache<Key, Value> {
 public:
  /*!
   * \brief Constructs a new thread-safe cache
   * \param compute The function that computes values for uncached keys
   */
  explicit ThreadSafeCache(std::function<Value(const Key&)> compute)
      : compute_(std::move(compute)) {}

  /*!
   * \brief Gets or computes the value for a key
   * \param key The key to lookup
   * \return The cached or newly computed value of the key
   */
  Value Get(const Key& key) {
    // Why we need this:
    // - When adding new elements to a unordered_map, the map may be rehashed,
    // - which means all the iterators may be invalidated.
    // - However, cppreference says:
    // - "References and pointers to either key or data stored in the container are only invalidated
    // - by erasing that element, even when the corresponding iterator is invalidated."
    // - (See https://en.cppreference.com/w/cpp/container/unordered_map)
    // - Therefore, we should maintain 2 locks.
    // - When we add something to the cache, we should hold the cache_mutex_.
    // - When we erase something from the cache, we should hold the clear_mutex_.

    auto erase_lock = std::shared_lock(erase_mutex_);

    // First attempt to read from cache_
    {
      auto cache_lock = std::shared_lock(cache_mutex_);
      auto it = cache_.find(key);
      if (it != cache_.end()) {    // Cache hit
        auto& entry = it->second;  // The iterator is invalidated after releasing the lock
        cache_lock.unlock();       // Therefore, we should hold the entry by reference first

        // We should not hold lock here, since this function may be blocking.
        return entry.get(compute_, key);
      }
    }

    // Acquire exclusive lock to compute value
    {
      auto cache_lock = std::unique_lock(cache_mutex_);
      auto& entry = cache_[key];  // Create a new entry
      cache_lock.unlock();        // Release the lock before blocking

      // We should not hold lock here, since this function may be blocking.
      return entry.get(compute_, key);
    }
  }

  /*!
   * \brief Clears all cached values and associated per-key mutexes
   * This function removes all cached key-value pairs, so subsequent calls to Get() will recompute
   * them.
   */
  void Clear() {
    auto erase_lock = std::unique_lock(erase_mutex_);
    cache_.clear();
  }

 private:
  struct Entry {
    Value value;
    std::once_flag flag;
    const Value& get(const std::function<Value(const Key&)>& f, const Key& key) {
      // block in this lambda until the value is computed
      std::call_once(flag, [&] { value = f(key); });
      return value;
    }
  };

  /*! \brief The cache mapping keys to computed values */
  std::unordered_map<Key, Entry> cache_;
  /*! \brief The function used to compute values for uncached keys */
  std::function<Value(const Key&)> compute_;
  /*! \brief Reader-writer lock protecting access to cache_ */
  std::shared_mutex cache_mutex_;
  /*! \brief Mutex protecting removing elements */
  std::shared_mutex erase_mutex_;
};

namespace details {

template <typename Key, typename Value>
class LRUCacheImpl {
 public:
  struct Entry {
    Value value;  // value of the node
    int index;    // node index
  };

  /*! \brief Visits the node and moves it to the back of the LRU list. Return its value. */
  const Value& LRUVisit(const std::pair<const Key, Entry>& pair) {
    const auto& entry = pair.second;
    lru_list_.MoveBack(entry.index);
    return entry.value;
  }

  /*! \brief Initializes the node with the given value and moves it to the back of the LRU list. */
  void LRUInit(std::pair<const Key, Entry>& pair, const Value& init) {
    auto& entry = pair.second;
    entry.value = init;
    entry.index = lru_list_.PushBack(&pair).Index();
  }

  /*!
   * \brief Evicts the least recently used nodes until the predicate returns false.
   * \param predicate The function that returns true if eviction should continue.
   * \param evict The function takes a value and returns true if the value can be evicted.
   * This will be only called when the predicate returns true.
   * If this function returns true, it should update the size information before return.
   * \details This function will evict the least recently used nodes until the predicate returns
   * false. The evict function will be called for each node to determine if it should be evicted.
   */
  template <typename Predicate, typename Evict>
  void LRUEvict(const Predicate& predicate, const Evict& evict) {
    if (!predicate()) return;

    auto iter = lru_list_.begin();
    if (iter == lru_list_.end()) return;

    do {
      auto& [key, entry] = **iter;
      // Hashing may throw. Resolve the map iterator before changing either
      // accounting or the list, then use the non-throwing iterator erase.
      auto map_it = map_.find(key);
      if (evict(entry.value)) {
        iter = lru_list_.Erase(iter);
        map_.erase(map_it);
      } else {
        ++iter;  // simply skip those waiting for computation
      }
    } while (predicate() && iter != lru_list_.end());
  }

  void Clear() {
    lru_list_.Clear();
    map_.clear();
  }

  void LRUErase(typename std::unordered_map<Key, Entry>::iterator it) {
    lru_list_.Erase(
        typename List<std::pair<const Key, Entry>*>::iterator(it->second.index, lru_list_)
    );
    map_.erase(it);
  }

  std::unordered_map<Key, Entry>& GetMap() { return map_; }

 private:
  std::unordered_map<Key, Entry> map_;
  List<std::pair<const Key, Entry>*> lru_list_;
};

}  // namespace details

/**
 * \brief A thread-safe key-value cache with on-demand computation and LRU eviction
 * \tparam Key The type of keys used to lookup values. Should be hashable.
 * \tparam Value The type of values stored in the cache
 * \tparam Computer The functor that computes values for uncached keys
 * \tparam SizeEstimator The functor that estimates the size of a value in bytes
 * \details This cache provides thread-safe access to computed values with the following features:
 * - Lazy computation: Values are only computed when first requested
 * - LRU eviction: Completed entries are accounted and evicted before publishing their results.
 *   Pending computations and values retained by callers are outside the cache memory budget.
 * - Thread safety: Uses reader-writer locks for concurrent reads. Clear waits for active Get calls.
 * \attention Computer must accept a key and return a value; SizeEstimator must accept a value
 * and return its estimated size in bytes. Callbacks must not re-enter this cache.
 * The cache must outlive all calls; callback termination and external lock ordering
 * remain the caller's responsibility.
 */
template <typename Key, typename Value, typename Computer, typename SizeEstimator>
class ThreadSafeLRUCache {
 private:
  struct Entry {
    explicit Entry(std::shared_future<std::shared_ptr<const Value>> result)
        : future(std::move(result)) {}
    std::shared_future<std::shared_ptr<const Value>> future;
    // Protected by map_mutex_. Pending entries are never evicted.
    bool completed = false;
    std::size_t size = 0;
  };

 public:
  inline static constexpr std::size_t kUnlimitedSize = static_cast<std::size_t>(-1);

  explicit ThreadSafeLRUCache(
      std::size_t max_size = kUnlimitedSize,
      const Computer& computer = Computer{},
      const SizeEstimator& size_estimator = SizeEstimator{}
  )
      : max_size_(max_size), computer_(computer), size_estimator_(size_estimator), cache_() {}

  std::size_t MaxMemorySize() const { return max_size_; }
  std::size_t MemorySize() const { return current_size_; }

  Value Get(const Key& key) {
    // Clear must wait without holding the map lock needed by completion.
    const auto lifecycle_lock = std::shared_lock{lifecycle_mutex_};
    return *GetFuture(key).get();
  }

  void Clear() {
    const auto lifecycle_lock = std::unique_lock{lifecycle_mutex_};
    const auto map_lock = std::unique_lock{map_mutex_};
    cache_.Clear();
    current_size_ = 0;
  }

 private:
  std::shared_future<std::shared_ptr<const Value>> GetFuture(const Key& key) {
    auto& map = cache_.GetMap();
    {
      const auto map_lock = std::shared_lock{map_mutex_};
      auto it = map.find(key);
      if (it != map.end()) {
        if (max_size_ == kUnlimitedSize) return it->second.value->future;
        const auto lru_lock = std::lock_guard{lru_mutex_};
        return cache_.LRUVisit(*it)->future;
      }
    }

    // The producer is local: unwinding can never leave a live, unfulfilled
    // promise owned by the cache. Waiters receive broken_promise as a fallback.
    std::promise<std::shared_ptr<const Value>> promise;
    auto entry = std::make_shared<Entry>(promise.get_future().share());
    auto map_lock = std::unique_lock{map_mutex_};
    auto [it, inserted] = map.try_emplace(key);
    if (!inserted) {
      return max_size_ == kUnlimitedSize ? it->second.value->future : cache_.LRUVisit(*it)->future;
    }
    if (max_size_ == kUnlimitedSize) {
      it->second.value = entry;
    } else {
      try {
        cache_.LRUInit(*it, entry);
      } catch (...) {
        map.erase(it);
        throw;
      }
    }
    map_lock.unlock();

    std::shared_ptr<const Value> value;
    std::size_t size;
    try {
      value = std::make_shared<const Value>(computer_(key));
      size = size_estimator_(*value);
    } catch (...) {
      map_lock.lock();
      entry->completed = true;
      promise.set_exception(std::current_exception());
      return entry->future;
    }

    map_lock.lock();
    try {
      if (max_size_ != kUnlimitedSize && size > max_size_) {
        // Return oversized values without discarding useful cached entries.
        cache_.LRUErase(map.find(key));
      } else {
        if (size > std::numeric_limits<std::size_t>::max() - current_size_) {
          throw std::overflow_error("Cache size accounting overflow");
        }
        entry->size = size;
        entry->completed = true;
        current_size_ += size;
        if (max_size_ != kUnlimitedSize) {
          cache_.LRUEvict(
              [&] { return current_size_ > max_size_; },
              [&](const std::shared_ptr<Entry>& candidate) {
                if (!candidate->completed) return false;
                current_size_ -= candidate->size;
                return true;
              }
          );
        }
      }
      entry->completed = true;
      // Publish only after accounting and eviction. Local ownership protects
      // results whose entry was removed from the cache.
      promise.set_value(std::move(value));
    } catch (...) {
      // Roll back this insertion without hashing: the failure may itself have
      // come from a user-provided hash function. Earlier evictions remain valid.
      for (auto pending = map.begin(); pending != map.end(); ++pending) {
        if (pending->second.value == entry) {
          current_size_ -= entry->size;
          if (max_size_ == kUnlimitedSize) {
            map.erase(pending);
          } else {
            cache_.LRUErase(pending);
          }
          break;
        }
      }
      promise.set_exception(std::current_exception());
    }
    return entry->future;
  }

 private:
  const std::size_t max_size_;
  const Computer computer_;
  const SizeEstimator size_estimator_;
  details::LRUCacheImpl<Key, std::shared_ptr<Entry>> cache_;
  std::atomic_size_t current_size_{0};
  // Lock order: lifecycle_mutex_, map_mutex_, then lru_mutex_.
  std::shared_mutex lifecycle_mutex_;
  std::shared_mutex map_mutex_;
  std::mutex lru_mutex_;
};

}  // namespace xgrammar

#endif  // XGRAMMAR_SUPPORT_THREAD_SAFE_CACHE_H_
