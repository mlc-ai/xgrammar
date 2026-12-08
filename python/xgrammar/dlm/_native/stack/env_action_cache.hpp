// A field selection is immutable for an immutable env frame. Store its result
// at [env,field] only when requested; no unseen field is bound in advance.
struct EnvActionCache {
  static constexpr U page_width = 4096;
  using Page = std::array<U, page_width>;
  std::vector<std::unique_ptr<Page>> pages;
  std::vector<U> targets;
  size_t limit, allocated_pages = 0;
  explicit EnvActionCache(size_t max_entries = 8ull << 20) : limit(max_entries) {}
  U find(U env, U field) const {
    size_t page = env / page_width;
    if (page >= pages.size() || !pages[page]) return NONE;
    U offset = (*pages[page])[env % page_width];
    return offset == NONE ? NONE : targets[offset + field];
  }
  void put(U env, U field, U fields, U target) {
    require(env < 8000000 && field < fields && fields <= 64, "env action cache range");
    size_t page = env / page_width;
    U offset = NONE;
    if (page < pages.size() && pages[page]) offset = (*pages[page])[env % page_width];
    if (offset == NONE) {
      if (fields > limit - targets.size()) return;  // Exact registry lookup remains available.
      if (page >= pages.size()) pages.resize(page + 1);
      if (!pages[page]) {
        pages[page] = std::make_unique<Page>();
        pages[page]->fill(NONE);
        ++allocated_pages;
      }
      offset = targets.size();
      targets.resize(targets.size() + fields, NONE);
      (*pages[page])[env % page_width] = offset;
    }
    U& result = targets[offset + field];
    require(result == NONE || result == target, "env action identity changed");
    result = target;
  }
};
