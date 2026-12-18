// Most JSON objects fit in one seen-field word. Look up that immutable value
// directly: a failed lookup is the only place that allocates a stored mask.
struct SmallEnvKey {
  U parent, spec;
  uint64_t mask;
  bool operator==(const SmallEnvKey& b) const {
    return parent == b.parent && spec == b.spec && mask == b.mask;
  }
};
struct SmallEnvHash {
  size_t operator()(const SmallEnvKey& key) const {
    uint64_t x = (uint64_t(key.parent) << 32) | key.spec;
    x ^= key.mask + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return size_t(x ^ (x >> 31));
  }
};
