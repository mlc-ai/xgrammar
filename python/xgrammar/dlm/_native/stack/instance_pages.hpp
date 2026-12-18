// Sparse pages over the env operand: no allocation for every concrete key.
// The page budget is bounded; rare/sparse excess keys keep an exact hash path.
struct InstancePages {
  static constexpr U width = 64, page_limit = 65536;
  using Page = std::array<U, width>;
  std::unordered_map<Thread, std::unique_ptr<Page>, ThreadHash> pages;
  std::unordered_map<Thread, U, ThreadHash> overflow;
  U find(Thread key) const {
    U slot = U(key[3]) % width;
    Thread page = key;
    page[3] = I(U(page[3]) / width);
    auto found = pages.find(page);
    if (found != pages.end()) return (*found->second)[slot];
    auto fallback = overflow.find(key);
    return fallback == overflow.end() ? NONE : fallback->second;
  }
  void put(Thread key, U state) {
    U slot = U(key[3]) % width;
    Thread page = key;
    page[3] = I(U(page[3]) / width);
    auto found = pages.find(page);
    if (found != pages.end()) {
      auto& value = (*found->second)[slot];
      if (value == NONE) value = state;
      return;
    }
    if (pages.size() >= page_limit) {
      overflow.emplace(key, state);
      return;
    }
    auto value = std::make_unique<Page>();
    value->fill(NONE);
    (*value)[slot] = state;
    pages.emplace(page, std::move(value));
  }
  void clear() {
    pages.clear();
    overflow.clear();
  }
};
