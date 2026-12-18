// Request-owned row workspace. Retain only small vectors; large selector
// universes use the original sparse map instead of a dense allocation.
struct RowScratch {
  static constexpr size_t default_slots = 32768, default_threads = 16;
  size_t slot_limit, thread_limit;
  bool dense = false;
  std::vector<Threads> slots;
  std::vector<U> active;
  std::map<U, Threads> sparse;
  explicit RowScratch(size_t max_slots = default_slots, size_t max_threads = default_threads)
      : slot_limit(max_slots), thread_limit(max_threads) {}
  void finish() {
    for (U g : active) {
      auto& row = slots[g];
      if (row.capacity() > thread_limit)
        Threads().swap(row);
      else
        row.clear();
    }
    active.clear();
    sparse.clear();
  }
  void begin(U count) {
    // Also cleans up a previous row that exited through a state/dispatch cap.
    finish();
    dense = count <= slot_limit;
    if (dense && slots.size() != count) {
      std::vector<Threads>(count).swap(slots);
    }
    if (!dense) {
      std::vector<Threads>().swap(slots);
      std::vector<U>().swap(active);
    }
  }
  Threads& get(U group) {
    if (!dense) return sparse[group];
    auto& row = slots.at(group);
    if (row.empty()) active.push_back(group);
    return row;
  }
  template <class F>
  void each(F fn) {
    if (dense) {
      std::sort(active.begin(), active.end());
      for (U group : active) fn(group, slots[group]);
    } else
      for (auto& item : sparse) fn(item.first, item.second);
  }
};

struct RowJob {
  Thread thread;
  U row;
};
// Most rows dispatch only a few RETURN jobs. Reuse a small open-address table
// instead of allocating a tree node for each job in each state row. Keep an
// exact sparse fallback for large rows; no work/cap semantics are relaxed.
struct RowJobSet {
  struct Slot {
    RowJob job{};
    U epoch = 0;
  };
  std::vector<Slot> slots;
  std::set<std::pair<Thread, U>> overflow;
  size_t used = 0, limit;
  U epoch = 0;
  bool sparse = false;
  explicit RowJobSet(size_t max_slots = 4096) : limit(max_slots) {
    if (limit < 2 || (limit & (limit - 1)))
      throw std::invalid_argument("job scratch capacity must be a power of two");
  }
  void begin() {
    used = 0;
    sparse = false;
    overflow.clear();
    if (++epoch == 0) {
      for (auto& slot : slots) slot.epoch = 0;
      epoch = 1;
    }
  }
  static size_t hash(const RowJob& job) {
    size_t h = job.row;
    for (auto x : job.thread) h ^= size_t(uint32_t(x)) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
  bool insert_dense(const RowJob& job) {
    size_t i = hash(job) & (slots.size() - 1);
    for (;; i = (i + 1) & (slots.size() - 1)) {
      auto& slot = slots[i];
      if (slot.epoch != epoch) {
        slot.job = job;
        slot.epoch = epoch;
        ++used;
        return true;
      }
      if (slot.job.row == job.row && slot.job.thread == job.thread) return false;
    }
  }
  bool insert(const RowJob& job) {
    if (sparse) return overflow.emplace(job.thread, job.row).second;
    if (slots.empty()) slots.resize(std::min(size_t(32), limit));
    if (used * 2 >= slots.size()) {
      if (slots.size() == limit) {
        for (const auto& slot : slots)
          if (slot.epoch == epoch) overflow.emplace(slot.job.thread, slot.job.row);
        sparse = true;
        return overflow.emplace(job.thread, job.row).second;
      }
      auto old = std::move(slots);
      slots.resize(old.size() * 2);
      used = 0;
      for (const auto& slot : old)
        if (slot.epoch == epoch) insert_dense(slot.job);
    }
    return insert_dense(job);
  }
  size_t size() const { return sparse ? overflow.size() : used; }
};

template <class T>
void finish_row_vector(std::vector<T>& values, size_t limit) {
  values.clear();
  if (values.capacity() > limit) std::vector<T>().swap(values);
}
