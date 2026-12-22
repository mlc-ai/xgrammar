#pragma once

// The host prepares a single immutable block without a CUDA context. The
// solver owns both the upload and consumption on the workspace's stream.
namespace shortrow_detail {
template <typename T>
using Column = py::array_t<T, py::array::c_style>;

// Both the host packer and the pool use this one layout. Graph captures
// reference the workspace allocation, so its addresses never depend on
// the number of live members in a particular request.
struct Capacity {
  int cells, edges, groups, classes, tokens, row_bytes, links;
  int tiles() const { return classes + (tokens + 511) / 512; }
};

int bucket(int64_t value) {
  TORCH_CHECK(value >= 0 && value <= (1LL << 28), "workspace capacity out of bounds");
  int out = 1;
  while (out < value) out *= 2;
  return out;
}

struct Membership {
  int *tokens, *class_offsets, *tile_offsets, *begin, *end, *tile_class;
  int *group_min, *offsets, *ids;
  uint32_t* bits;
  uint8_t* rows;
  uint8_t* terminal;
  size_t bind(Capacity cap, int* data = nullptr) {
    size_t n = 0;
    auto take = [&](size_t count) {
      int* ptr = data ? data + n : nullptr;
      n += count;
      return ptr;
    };
    tokens = take(cap.tokens);
    class_offsets = take(cap.classes + 1);
    tile_offsets = take(cap.classes + 1);
    begin = take(cap.tiles());
    end = take(cap.tiles());
    tile_class = take(cap.tiles());
    group_min = take(cap.groups);
    offsets = take(cap.groups + 1);
    ids = take(cap.links);
    bits = reinterpret_cast<uint32_t*>(take(cap.links));
    rows = reinterpret_cast<uint8_t*>(take((size_t(cap.classes) * cap.row_bytes + 3) / 4));
    terminal = reinterpret_cast<uint8_t*>(take((cap.cells + 3) / 4));
    return n;
  }
};

struct Canvas {
  using U = uint32_t;
  U cells, groups, horizon, vocab, edges, segments, classes = 0, tokens = 0;
  Capacity cap{};
  std::vector<int> payload;

  Canvas(
      Column<U> graph,
      Column<U> terminal,
      Column<int64_t> ids,
      Column<int64_t> owners,
      U num_groups,
      U num_cells,
      U h,
      U width,
      U edge_count
  )
      : cells(num_cells), groups(num_groups), horizon(h), vocab(width), edges(edge_count) {
    py::gil_scoped_release release;
    if (graph.ndim() != 2 || (graph.shape(1) != 3 && graph.shape(1) != 5) ||
        ids.size() != owners.size() || !groups || !cells || !h || h > 256 || !edges ||
        !ids.size() || !vocab || ids.size() > UINT32_MAX)
      throw std::invalid_argument("invalid grouped canvas geometry");
    const U columns = graph.shape(1);
    segments = columns == 5 ? graph.shape(0) : 0;
    uint64_t count = 0;
    for (ssize_t i = 0; i < graph.shape(0); ++i) {
      const U* p = graph.data() + i * columns;
      if (columns == 3) {
        if (p[0] >= cells || p[1] >= groups || p[2] >= cells)
          throw std::invalid_argument("edge bounds");
        ++count;
      } else {
        if (!p[1] || p[0] != count || uint64_t(p[2]) + p[1] > cells ||
            uint64_t(p[3]) + p[1] > cells || p[4] >= groups)
          throw std::invalid_argument("application range bounds/order");
        count += p[1];
      }
    }
    if (count != edges) throw std::invalid_argument("application count mismatch");
    TokenPartition partition(vocab);
    std::vector<int> minima(groups, INT_MAX);
    for (ssize_t i = 0; i < ids.size(); ++i) {
      const auto token = ids.data()[i], group = owners.data()[i];
      if (token < 0 || token >= vocab || group < 0 || group >= groups ||
          (i && group < owners.data()[i - 1]))
        throw std::invalid_argument("invalid grouped token membership");
      minima[group] = std::min(minima[group], int(token));
      partition.add(token, group);
    }
    // A class is emitted exactly once, in ascending order of its first
    // token. Record each nonempty word once in the sparse group index.
    struct Link {
      U group, word, bits;
    };
    std::vector<Link> links;
    std::vector<U> last(groups, UINT32_MAX), counts(groups), sizes;
    std::vector<std::pair<U, U>> members;
    partition.visit(
        [&](U id, U group) {
          U& index = last[group];
          if (index == UINT32_MAX || links[index].word != id / 32) {
            index = links.size();
            links.push_back({group, id / 32, 0});
            ++counts[group];
          }
          links[index].bits |= 1u << (id % 32);
        },
        [&](U id, U token) {
          if (id == sizes.size()) sizes.push_back(0);
          ++sizes[id];
          members.emplace_back(id, token);
        }
    );
    classes = sizes.size();
    tokens = members.size();
    cap = {
        bucket(cells),
        bucket(edges),
        bucket(groups),
        bucket(classes),
        bucket(tokens),
        bucket((size_t(groups) + 7) / 8),
        bucket(links.size())
    };
    Membership m;
    size_t words = m.bind(cap);
    if (words + graph.size() > (size_t(1) << 28))
      throw std::invalid_argument("canvas exceeds transfer limit");
    payload.resize(words + graph.size());
    m.bind(cap, payload.data());
    std::memcpy(payload.data() + words, graph.data(), graph.size() * sizeof(int));
    int tile = 0;
    for (int cl = 0; cl < cap.classes; ++cl) {
      int first = m.class_offsets[cl];
      int end = m.class_offsets[cl + 1] = first + (cl < int(classes) ? sizes[cl] : 0);
      for (int j = first; j < end; j += 512) {
        m.begin[tile] = j;
        m.end[tile] = std::min(j + 512, end);
        m.tile_class[tile++] = cl;
      }
      m.tile_offsets[cl + 1] = tile;
    }
    // Preserve CUB's stable ordering and the 512-token reduction boundaries.
    std::vector<int> cursor(m.class_offsets, m.class_offsets + classes);
    for (auto [cl, t] : members) m.tokens[cursor[cl]++] = t;
    std::copy(minima.begin(), minima.end(), m.group_min);
    for (int i = 0; i < cap.groups; ++i) {
      m.offsets[i + 1] = m.offsets[i] + (i < int(groups) ? counts[i] : 0);
      if (i < int(groups)) last[i] = m.offsets[i];
    }
    for (auto link : links) {
      U i = last[link.group]++;
      m.ids[i] = link.word;
      m.bits[i] = link.bits;
      for (U bit = 0; bit < 32; ++bit)
        if (link.bits & (1u << bit)) {
          U cl = link.word * 32 + bit;
          m.rows[size_t(cl) * cap.row_bytes + link.group / 8] |= uint8_t(1u << (link.group % 8));
        }
    }
    for (ssize_t i = 0; i < terminal.size(); ++i) {
      U cell = terminal.data()[i];
      if (cell >= cells) throw std::invalid_argument("terminal bounds");
      m.terminal[cell] = true;
    }
  }
};

__global__ void bind_edges(
    const int* rows, int count, int segments, int* src, int* dst, int* groups
) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (segments) {
    for (int i = tid / 32; i < segments; i += gridDim.x * (blockDim.x / 32)) {
      const int* r = rows + i * 5;
      for (int j = threadIdx.x % 32; j < r[1]; j += 32) {
        src[r[0] + j] = r[2] + j;
        dst[r[0] + j] = r[3] + j;
        groups[r[0] + j] = r[4];
      }
    }
  } else {
    for (int i = tid; i < count; i += gridDim.x * blockDim.x) {
      src[i] = rows[3 * i];
      groups[i] = rows[3 * i + 1];
      dst[i] = rows[3 * i + 2];
    }
  }
}
}  // namespace shortrow_detail
