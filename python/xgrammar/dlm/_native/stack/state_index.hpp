// Hash-cons immutable state vectors by reference to their existing owner.
// Slots contain only a fingerprint and ID; equality always checks all threads.
// This avoids a second vector allocation/copy and a hash node for each state.
struct StateIndex {
  struct Slot {
    U hash = 0, id = NONE;
  };
  std::vector<Slot> slots;
  size_t used = 0;
  static U hash(const Threads& value) {
    uint64_t h = ThreadsHash{}(value);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    return U(h ^ (h >> 32));
  }
  template <class Get>
  U find(const Threads& key, U hash, Get get) const {
    if (slots.empty()) return NONE;
    size_t i = hash & (slots.size() - 1);
    for (;; i = (i + 1) & (slots.size() - 1)) {
      const auto& slot = slots[i];
      if (slot.id == NONE) return NONE;
      if (slot.hash == hash && get(slot.id) == key) return slot.id;
    }
  }
  void raw_insert(U hash, U id) {
    size_t i = hash & (slots.size() - 1);
    while (slots[i].id != NONE) i = (i + 1) & (slots.size() - 1);
    slots[i] = {hash, id};
    ++used;
  }
  void insert(U hash, U id) {
    if (slots.empty()) slots.resize(16);
    if ((used + 1) * 10 > slots.size() * 7) {
      auto old = std::move(slots);
      slots.resize(old.size() * 2);
      used = 0;
      for (const auto& slot : old)
        if (slot.id != NONE) raw_insert(slot.hash, slot.id);
    }
    raw_insert(hash, id);
  }
  void clear() {
    slots.clear();
    used = 0;
  }
};

// Dense Session IDs need no per-cell hash node. Allocate only touched pages;
// the complete temporary stays bounded by 4 bytes per admitted Session state.
struct WindowStateIds {
  static constexpr U width = 4096;
  using Page = std::array<U, width>;
  U cap;
  std::vector<std::unique_ptr<Page>> pages;
  explicit WindowStateIds(U limit) : cap(limit), pages((size_t(limit) + width - 1) / width) {}
  U& at(U id) {
    require(id < cap, "window session ID cap");
    auto& page = pages[id / width];
    if (!page) {
      page = std::make_unique<Page>();
      page->fill(NONE);
    }
    return (*page)[id % width];
  }
};
