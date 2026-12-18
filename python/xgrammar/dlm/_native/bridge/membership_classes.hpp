// Exact class numbering follows ascending token IDs in both paths. Keys point
// into one immutable temporary bit matrix; no vector/string allocation per ID.
std::shared_ptr<ClassData> build_classes(
    const int64_t* tokens,
    const int64_t* owners,
    size_t count,
    U groups,
    U vocab,
    size_t byte_limit = 64ull << 20
) {
  auto cd = std::make_shared<ClassData>();
  cd->groups = groups;
  const size_t stride = (size_t(groups) + 7) / 8;
  cd->tids.reserve(std::min(size_t(vocab), count));
  cd->cids.reserve(std::min(size_t(vocab), count));
  if (stride && size_t(vocab) <= byte_limit / stride) {
    std::vector<uint8_t> bits(size_t(vocab) * stride, 0), active(vocab, 0);
    for (size_t i = 0; i < count; ++i) {
      auto t = tokens[i], g = owners[i];
      if (t < 0 || t >= vocab || g < 0 || g >= groups)
        throw std::invalid_argument("membership bounds");
      active[size_t(t)] = 1;
      bits[size_t(t) * stride + size_t(g) / 8] |= uint8_t(1u << (g % 8));
    }
    std::unordered_map<std::string_view, U> classes;
    classes.reserve(std::min(size_t(vocab), size_t(groups) * 2));
    for (U t = 0; t < vocab; ++t)
      if (active[t]) {
        std::string_view key(
            reinterpret_cast<const char*>(bits.data() + size_t(t) * stride), stride
        );
        auto [it, fresh] = classes.emplace(key, U(classes.size()));
        if (fresh)
          cd->rows.insert(
              cd->rows.end(),
              bits.data() + size_t(t) * stride,
              bits.data() + (size_t(t) + 1) * stride
          );
        cd->tids.push_back(t);
        cd->cids.push_back(it->second);
      }
  } else {
    std::vector<std::vector<U>> membership(vocab);
    for (size_t i = 0; i < count; ++i) {
      auto t = tokens[i], g = owners[i];
      if (t < 0 || t >= vocab || g < 0 || g >= groups)
        throw std::invalid_argument("membership bounds");
      membership[size_t(t)].push_back(U(g));
    }
    std::unordered_map<std::string, U> classes;
    for (U t = 0; t < vocab; ++t)
      if (!membership[t].empty()) {
        std::string key(stride, '\0');
        for (U g : membership[t]) key[g / 8] = char(uint8_t(key[g / 8]) | (1u << (g % 8)));
        auto [it, fresh] = classes.emplace(key, U(classes.size()));
        if (fresh) cd->rows.insert(cd->rows.end(), key.begin(), key.end());
        cd->tids.push_back(t);
        cd->cids.push_back(it->second);
      }
  }
  return cd;
}
