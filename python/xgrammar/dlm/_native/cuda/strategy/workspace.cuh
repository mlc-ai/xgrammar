#pragma once
// clang-format off
#include <sstream>
#include <chrono>
#include <limits>
#include <pybind11/stl.h>
#include <c10/cuda/CUDACachingAllocator.h>
// clang-format on

namespace shortrow_detail {
__global__ void metadata(
    int* meta,
    int* okay,
    bool* holes,
    int start,
    int cells,
    int edges,
    int groups,
    int classes,
    int tokens,
    int horizon,
    int r0,
    int r1,
    int r2
) {
  if (!threadIdx.x) {
    meta[0] = start;
    meta[1] = cells;
    meta[2] = edges;
    meta[3] = groups;
    meta[4] = classes;
    meta[5] = tokens;
    meta[6] = r0;
    meta[7] = r1;
    meta[8] = r2;
    okay[0] = 1;
  }
  if (threadIdx.x < horizon) holes[threadIdx.x] = false;
}
// Semantics of _condition_scores + native_tape validation + reserved masking.
// Validation is after conditioning, so NaNs in observed rows are overwritten
// exactly as before. Invalid known token IDs poison status without a host read.
__global__ void initialize_dynamic(
    float* cost, int* valid, const int* prepared, const int* meta, int cells
) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < cells) cost[i] = i == meta[0] ? 0.f : -INFINITY;
  if (!i) valid[0] = prepared[0] == 1 ? 1 : -3;
}
__global__ void validate_edges(
    int* src, int* dst, int* label, int n, int cells, int labels, int* okay
) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (src[i] < 0 || src[i] >= cells) {
    atomicExch(okay, -3);
    src[i] = 0;
  }
  if (dst[i] < 0 || dst[i] >= cells) {
    atomicExch(okay, -3);
    dst[i] = 0;
  }
  if (label[i] < 0 || label[i] >= labels) {
    atomicExch(okay, -3);
    label[i] = 0;
  }
}
__global__ void predicates(uint32_t* dst, int groups, int bound, bool identity, int* okay) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= groups) return;
  if (identity)
    dst[i] = i;
  else if (dst[i] >= unsigned(bound)) {
    atomicExch(okay, -3);
    dst[i] = 0;
  }
}
__global__ void pad_offsets(int* offsets, int actual, int capacity, int count) {
  int i = actual + 1 + blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= capacity) offsets[i] = count;
}
// BLOCK-dependent class tiling is prepared on device: no .cpu(), .item(),
// pinned-host mutation or host download of class offsets on a cache hit.
__global__ void class_tiles(
    const int* offsets,
    int* tile_offsets,
    int* begin,
    int* end,
    int classes,
    int capacity,
    int* okay,
    const uint32_t* live_words
) {
  if (threadIdx.x || blockIdx.x) return;
  int n = 0;
  for (int cl = 0; cl < classes; ++cl) {
    tile_offsets[cl] = n;
    if (!(live_words[cl / 32] & (1u << (cl % 32)))) continue;
    for (int j = offsets[cl]; j < offsets[cl + 1]; j += 512) {
      if (n >= capacity) {
        atomicExch(okay, -3);
        return;
      }
      begin[n] = j;
      end[n] = min(j + 512, offsets[cl + 1]);
      ++n;
    }
  }
  tile_offsets[classes] = n;
  for (int i = n; i < capacity; ++i) {
    begin[i] = end[i] = 0;
  }
}

// Binding only: keep class order and the original 512-token tile boundaries.
// A single block scans integer counts; tile payload and padding are then filled
// in parallel. Both kernels borrow existing storage, with no host readback.
__global__ void class_tile_offsets(
    const int* offsets,
    int* tile_offsets,
    int classes,
    int capacity,
    int* okay,
    const uint32_t* live_words
) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage scratch;
  int carry = 0;
  for (int base = 0; base < classes; base += 256) {
    int cl = base + threadIdx.x, count = 0, prefix, total;
    if (cl < classes && (live_words[cl / 32] & (1u << (cl % 32))))
      count = (offsets[cl + 1] - offsets[cl] + 511) / 512;
    Scan(scratch).ExclusiveSum(count, prefix, total);
    if (cl < classes) tile_offsets[cl] = carry + prefix;
    carry += total;
    __syncthreads();
  }
  if (!threadIdx.x) {
    tile_offsets[classes] = carry;
    if (carry > capacity) atomicExch(okay, -3);
  }
}
__global__ void class_tile_payload(
    const int* offsets, const int* tile_offsets, int* begin, int* end, int classes, int capacity
) {
  int tile = blockIdx.x * blockDim.x + threadIdx.x;
  if (tile >= capacity) return;
  if (tile >= tile_offsets[classes]) {
    begin[tile] = end[tile] = 0;
    return;
  }
  // upper_bound handles empty/dead classes with repeated offsets exactly.
  int lo = 0, hi = classes;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (tile_offsets[mid + 1] <= tile)
      lo = mid + 1;
    else
      hi = mid;
  }
  int first = offsets[lo] + (tile - tile_offsets[lo]) * 512;
  begin[tile] = first;
  end[tile] = min(first + 512, offsets[lo + 1]);
}

__global__ void support_words(
    const uint8_t* rows,
    const uint32_t* predicates,
    uint32_t* words,
    uint32_t* live_words,
    int groups,
    int classes,
    int row_bytes,
    const int* meta
) {
  int lane = threadIdx.x % 32;
  int width = (classes + 31) / 32;
  int64_t word = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (word >= int64_t(groups) * width) return;
  int g = word / width, cl = (word % width) * 32 + lane;
  bool live = false;
  if (g < meta[3] && cl < meta[4]) {
    unsigned p = predicates[g];
    live = rows[int64_t(cl) * row_bytes + p / 8] & (1 << (p % 8));
  }
  unsigned bits = __ballot_sync(0xffffffff, live);
  if (!lane) {
    words[word] = bits;
    if (bits) atomicOr(live_words + word % width, bits);
  }
}
__global__ void validate_token_ids(int* tokens, int count, int vocab, int* okay) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && (tokens[i] < 0 || tokens[i] >= vocab)) {
    atomicExch(okay, -3);
    tokens[i] = 0;
  }
}
__global__ void support_counts(const uint32_t* words, int* counts, int groups, int width) {
  int lane = threadIdx.x % 32, g = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (g >= groups) return;
  int n = 0;
  for (int w = lane; w < width; w += 32) n += words[int64_t(g) * width + w] != 0;
  for (int d = 16; d; d /= 2) n += __shfl_down_sync(0xffffffff, n, d);
  if (!lane) {
    counts[g] = n;
    if (!g) counts[groups] = 0;
  }
}
__global__ void support_scatter(
    const uint32_t* words, const int* offsets, int* ids, uint32_t* bits, int groups, int width
) {
  int lane = threadIdx.x % 32, g = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (g >= groups) return;
  int seen = 0;
  for (int base = 0; base < width; base += 32) {
    int w = base + lane;
    unsigned value = w < width ? words[int64_t(g) * width + w] : 0;
    unsigned live = __ballot_sync(0xffffffff, value != 0);
    if (value) {
      int slot = offsets[g] + seen + __popc(live & ((1u << lane) - 1));
      ids[slot] = w;
      bits[slot] = value;
    }
    seen += __popc(live);
  }
}
#include "load_balance.cuh"
__global__ void fused_grouped_dp(
    const int* source,
    const int* labels,
    const int* offsets,
    const int* permutation,
    const bool* terminal,
    const float* group_values,
    const int* group_tokens,
    int* back_src,
    int* back_tok,
    int64_t* output,
    int* valid,
    int* end_out,
    float* score_out,
    const int* meta,
    int cells,
    int groups,
    int horizon,
    int mask
) {
  extern __shared__ unsigned char memory[];
  float* previous = reinterpret_cast<float*>(memory);
  float* next = previous + cells;
  constexpr int Width = 32;
  int active_cells = meta[1];
  for (int i = threadIdx.x; i < cells; i += blockDim.x)
    previous[i] = i == meta[0] ? 0.f : -INFINITY;
  __syncthreads();
  for (int position = 0; position < horizon; ++position) {
    for (int target = threadIdx.x / Width; target < active_cells; target += blockDim.x / Width) {
      int row_lane = threadIdx.x % Width;
      float best = -INFINITY;
      int winner = INT_MAX;
      for (int j = offsets[target] + row_lane; j < offsets[target + 1]; j += Width) {
        int original = permutation[j], src = source[original], g = labels[original];
        float w = group_values[int64_t(position) * groups + g];
        float score = __fadd_rn(previous[src], w);
        if (isnan(score) || score == INFINITY) {
          atomicExch(valid, -3);
          continue;
        }
        better(score, original, best, winner);
      }
      subgroup_best<Width>(best, winner);
      if (!row_lane) {
        bool okay = isfinite(best) && winner != INT_MAX;
        int64_t slot = int64_t(position) * cells + target;
        next[target] = best;
        back_src[slot] = okay ? source[winner] : -1;
        back_tok[slot] = okay ? group_tokens[int64_t(position) * groups + labels[winner]] : -1;
      }
    }
    __syncthreads();
    float* swap = previous;
    previous = next;
    next = swap;
  }
  if (!threadIdx.x) {
    float best = -INFINITY;
    int state = INT_MAX;
    for (int i = 0; i < active_cells; ++i)
      if (terminal[i]) better(previous[i], i, best, state);
    emit_trace(
        best, state, back_src, back_tok, output, valid, end_out, score_out, horizon, cells, mask
    );
  }
}

struct Capacity {
  int cells, edges, groups, classes, tokens, row_bytes;
};
// clang-format off
#include "score_kernels.cuh"
#include "tiny_groups.cuh"
#include "certificate_kernels.cuh"
#include "prepared_scores.cuh"
// clang-format on
int bucket(int64_t value) {
  TORCH_CHECK(value >= 0 && value <= (1LL << 28), "workspace capacity out of bounds");
  int out = 1;
  while (out < value) out *= 2;
  return out;
}

enum class MapKernel { Fused, Warp32, Edge32, Edge8 };

struct MapPlan {
  MapKernel kernel;
  bool tiny_groups;

  static MapPlan select(int64_t cells, int64_t edges, int groups, int horizon) {
    // Select by the admitted geometry, before bucketing reusable workspace capacity.
    MapKernel kernel = MapKernel::Warp32;
    if (cells >= 65536)
      kernel = MapKernel::Edge8;
    else if (edges > 4096 && edges > 128 * cells)
      kernel = MapKernel::Edge32;
    else if (cells <= 16 && edges <= 256)
      kernel = MapKernel::Fused;
    return {kernel, groups >= (horizon >= 128 ? 2048 : 4096)};
  }
};

class Workspace {
 public:
  Tensor input, holes, costs, bs, bt, out, valid, end, final_score;
  Tensor offsets, permutation, csr_columns, csr_temp, classes_offsets, classes_perm, class_columns,
      class_temp;
  Tensor class_values, class_tokens, group_values, group_tokens;
  Tensor tile_offsets, tile_begin, tile_end, tile_values, tile_tokens;
  int tiles = 0;
  const int* sources = nullptr;
  const int* labels = nullptr;
  const bool* terminal = nullptr;
  const uint32_t* token_ids = nullptr;
  const uint8_t* rows = nullptr;
  const uint32_t* predicates = nullptr;
  int h = 0, c = 0, a = 0, g = 0, k = 0, t = 0, vocab = 0, start = 0, mask = 0, row_bytes = 0;
  bool closed = false;
  cudaStream_t last_stream = nullptr;
  Capacity capacity{};
  Tensor owned_sources, owned_targets, owned_labels, owned_terminal, owned_tokens, owned_classes,
      owned_rows, owned_predicates;
  Tensor meta, prepared, host_status, fixed, fixed_mask, proposals, candidates, source_pointer;
  Tensor word_masks, live_class_words, support_count, support_offset, support_id, support_bits,
      support_scan_temp;
  Tensor job_counts, job_offsets, job_targets, job_begins, job_ends, job_heavy, job_heavy_rows,
      job_meta, job_temp;
  Tensor job_values, job_ids, job_completion, terminal_values, terminal_ids;
  Tensor token_class, frozen_safe, tile_min, class_min, group_min;
  Tensor short_group_ids, long_group_ids, group_bucket_counts;
  Tensor tiny_group_size, tiny_group_classes;
  bool tiny_groups = false;
  bool prepared_fixed = false, prepared_strict_native = false;
  bool parallel_class_tiles = false;
  std::vector<int64_t> prepared_reserved;
  int job_capacity = 0, heavy_capacity = 0;
  bool busy = false;
  uint64_t epoch = 0, binds = 0, runs = 0, status_syncs = 0, captures = 0;
  int actual_c = 0, actual_a = 0, actual_g = 0, actual_k = 0, actual_t = 0;
  cudaEvent_t done = nullptr;
  MapKernel kernel = MapKernel::Warp32;
  bool edge_mode() const { return kernel == MapKernel::Edge8 || kernel == MapKernel::Edge32; }
  bool multi_end() const { return edge_mode() && c >= 4096; }
  // CUDA's default stream is a valid nullptr and must also be fenced.
  cudaError_t dispose() noexcept {
    // The default stream is a valid null pointer. A nonzero epoch means
    // begin() published an owning stream and may already have queued work.
    auto status = epoch ? cudaStreamSynchronize(last_stream) : cudaSuccess;
    if (done) {
      auto error = cudaEventDestroy(done);
      if (status == cudaSuccess) status = error;
      done = nullptr;
    }
    closed = true;
    return status;
  }
  void close() {
    if (!closed) {
      c10::cuda::CUDAGuard guard(input.device());
      C10_CUDA_CHECK(dispose());
    }
  }
  Tensor empty(std::initializer_list<int64_t> shape, torch::ScalarType dtype) {
    return torch::empty(shape, input.options().dtype(dtype));
  }
  void allocate() {
    input = empty({h, vocab}, torch::kFloat32);
    holes = empty({h}, torch::kBool);
    costs = empty({int64_t(h) + 1, c}, torch::kFloat32);
    bs = empty({h, c}, torch::kInt32);
    bt = empty({h, c}, torch::kInt32);
    out = empty({h}, torch::kInt64);
    valid = torch::ones({}, input.options().dtype(torch::kInt32));
    end = empty({}, torch::kInt32);
    final_score = empty({}, torch::kFloat32);
    class_values = empty({h, k}, torch::kFloat32);
    class_tokens = empty({h, k}, torch::kInt32);
    group_values = empty({h, g}, torch::kFloat32);
    group_tokens = empty({h, g}, torch::kInt32);
  }
  ~Workspace() {
    if (closed || !input.defined()) return;
    try {
      c10::cuda::CUDAGuard guard(input.device());
      dispose();
    } catch (...) {
    }
  }

  void reserve_csr(int count, int cells, Tensor& off, Tensor& perm, Tensor& columns, Tensor& temp) {
    size_t bytes = 0;
    C10_CUDA_CHECK(fa_decode::solver::StableCsrTemporaryBytes(count, &bytes));
    off = empty({int64_t(cells) + 1}, torch::kInt32);
    perm = empty({count}, torch::kInt32);
    columns = empty({3, count}, torch::kInt32);
    temp = empty({int64_t(bytes) + 4096}, torch::kUInt8);
  }
  void build_csr(
      const int* keys,
      int count,
      int actual,
      int limit,
      Tensor& off,
      Tensor& perm,
      Tensor& columns,
      Tensor& temp,
      cudaStream_t stream
  ) {
    size_t need = 0;
    C10_CUDA_CHECK(fa_decode::solver::StableCsrTemporaryBytes(count, &need));
    TORCH_CHECK(need <= size_t(temp.numel()), "CSR temporary capacity policy changed");
    int cap = columns.size(1);
    auto ptr = columns.data_ptr<int>();
    fa_decode::solver::StableCsrWorkspace scratch{
        ptr, ptr + cap, ptr + 2 * cap, temp.data_ptr(), size_t(temp.numel()), cap
    };
    C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(
        keys,
        count,
        actual,
        off.data_ptr<int>(),
        perm.data_ptr<int>(),
        prepared.data_ptr<int>(),
        scratch,
        stream
    ));
    if (actual < limit)
      pad_offsets<<<(limit - actual + 255) / 256, 256, 0, stream>>>(
          off.data_ptr<int>(), actual, limit, count
      );
  }
  void reserve(
      Tensor anchor, int horizon, int vocabulary, int mask_id, Capacity cap, MapPlan plan
  ) {
    capacity = cap;
    h = horizon;
    vocab = vocabulary;
    mask = mask_id;
    kernel = plan.kernel;
    tiny_groups = plan.tiny_groups;
    c = cap.cells;
    a = cap.edges;
    g = cap.groups;
    k = cap.classes;
    t = cap.tokens;
    row_bytes = cap.row_bytes;
    const char* parallel_tiles = std::getenv("DCONSTRAIN_PARALLEL_CLASS_TILES");
    parallel_class_tiles = parallel_tiles && std::string(parallel_tiles) == "1";
    input = anchor;
    allocate();
    if (tiny_groups) {
      short_group_ids = empty({g}, torch::kInt32);
      long_group_ids = empty({g}, torch::kInt32);
      group_bucket_counts = empty({2}, torch::kInt32);
      tiny_group_size = empty({g}, torch::kInt32);
      tiny_group_classes = empty({g, 4}, torch::kInt32);
    }
    token_class = empty({vocab}, torch::kInt32);
    frozen_safe = empty({1}, torch::kInt32);
    tile_min = empty({k + (t + 511) / 512}, torch::kInt32);
    class_min = empty({k}, torch::kInt32);
    group_min = empty({g}, torch::kInt32);
    owned_sources = empty({a}, torch::kInt32);
    owned_targets = empty({a}, torch::kInt32);
    owned_labels = empty({a}, torch::kInt32);
    owned_terminal = empty({c}, torch::kBool);
    sources = owned_sources.data_ptr<int>();
    labels = owned_labels.data_ptr<int>();
    terminal = owned_terminal.data_ptr<bool>();
    meta = empty({9}, torch::kInt32);
    prepared = empty({}, torch::kInt32);
    fixed = empty({h}, torch::kInt64);
    fixed_mask = empty({h}, torch::kBool);
    source_pointer = empty({2}, torch::kInt64);
    proposals = empty({h}, torch::kInt64);
    candidates = empty({h}, torch::kBool);
    host_status = torch::empty(
        {}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true)
    );
    reserve_csr(a, c, offsets, permutation, csr_columns, csr_temp);
    owned_tokens = empty({t}, torch::kInt32);
    owned_classes = empty({t}, torch::kInt32);
    owned_rows = empty({k, row_bytes}, torch::kUInt8);
    owned_predicates = empty({g}, torch::kInt32);
    token_ids = reinterpret_cast<const uint32_t*>(owned_tokens.data_ptr<int>());
    rows = owned_rows.data_ptr<uint8_t>();
    predicates = reinterpret_cast<const uint32_t*>(owned_predicates.data_ptr<int>());
    reserve_csr(t, k, classes_offsets, classes_perm, class_columns, class_temp);
    tiles = k + (t + 511) / 512;
    tile_offsets = empty({int64_t(k) + 1}, torch::kInt32);
    tile_begin = empty({tiles}, torch::kInt32);
    tile_end = empty({tiles}, torch::kInt32);
    tile_values = empty({h, tiles}, torch::kFloat32);
    tile_tokens = empty({h, tiles}, torch::kInt32);
    int width = (k + 31) / 32;
    live_class_words = empty({width}, torch::kInt32);
    word_masks = empty({g, width}, torch::kInt32);
    support_count = empty({int64_t(g) + 1}, torch::kInt32);
    support_offset = empty({int64_t(g) + 1}, torch::kInt32);
    support_id = empty({g, width}, torch::kInt32);
    support_bits = empty({g, width}, torch::kInt32);
    size_t scan_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, scan_bytes, support_count.data_ptr<int>(), support_offset.data_ptr<int>(), g + 1
    ));
    support_scan_temp = empty({int64_t(scan_bytes)}, torch::kUInt8);
    if (kernel == MapKernel::Fused) {
      // A smaller cache entry must never lower the limit of an existing CUDA graph.
      cudaFuncAttributes attributes{};
      C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, fused_grouped_dp));
      size_t available = at::cuda::getDeviceProperties(input.get_device())->sharedMemPerBlockOptin -
                         attributes.sharedSizeBytes;
      TORCH_CHECK(2 * size_t(c) * sizeof(float) <= available, "fused DP exceeds shared memory");
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          fused_grouped_dp, cudaFuncAttributeMaxDynamicSharedMemorySize, int(available)
      ));
    }
    if (edge_mode()) {
      job_capacity = c + a / EdgeTile;
      heavy_capacity = std::max(1, std::min(c, a / (EdgeTile + 1)));
      job_counts = empty({int64_t(c) + 1}, torch::kInt32);
      job_offsets = empty({int64_t(c) + 1}, torch::kInt32);
      job_targets = empty({job_capacity}, torch::kInt32);
      job_begins = empty({job_capacity}, torch::kInt32);
      job_ends = empty({job_capacity}, torch::kInt32);
      job_heavy = empty({c}, torch::kInt32);
      job_meta = empty({2}, torch::kInt32);
      job_heavy_rows = empty({heavy_capacity}, torch::kInt32);
      job_values = empty({job_capacity}, torch::kFloat32);
      job_ids = empty({job_capacity}, torch::kInt32);
      job_completion = empty({heavy_capacity}, torch::kInt32);
      size_t bytes = 0;
      C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
          nullptr, bytes, job_counts.data_ptr<int>(), job_offsets.data_ptr<int>(), c + 1
      ));
      job_temp = empty({int64_t(bytes)}, torch::kUInt8);
    }
    if (multi_end()) {
      terminal_values = empty({(c + 255) / 256}, torch::kFloat32);
      terminal_ids = empty({(c + 255) / 256}, torch::kInt32);
    }
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
  }
  void copy(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes) C10_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
  }
  void begin(
      int cells,
      int edges,
      int groups,
      int classes,
      int tokens,
      int start_cell,
      cudaStream_t stream,
      const std::vector<int64_t>& reserved = {}
  ) {
    TORCH_CHECK(!closed && !busy, "workspace is busy or closed");
    TORCH_CHECK(reserved.size() <= 3, "at most three reserved IDs supported");
    prepared_reserved = reserved;
    prepared_fixed = false;
    for (auto token : reserved)
      TORCH_CHECK(token >= 0 && token < vocab, "reserved token out of vocabulary");
    last_stream = stream;
    busy = true;
    ++epoch;
    ++binds;
    actual_c = cells;
    actual_a = edges;
    actual_g = groups;
    actual_k = classes;
    actual_t = tokens;
    start = start_cell;
    metadata<<<1, 256, 0, stream>>>(
        meta.data_ptr<int>(),
        prepared.data_ptr<int>(),
        holes.data_ptr<bool>(),
        start_cell,
        cells,
        edges,
        groups,
        classes,
        tokens,
        h,
        reserved.size() > 0 ? reserved[0] : -1,
        reserved.size() > 1 ? reserved[1] : -1,
        reserved.size() > 2 ? reserved[2] : -1
    );
    C10_CUDA_CHECK(cudaMemsetAsync(owned_terminal.data_ptr(), 0, owned_terminal.nbytes(), stream));
  }
  void finish_bind(cudaStream_t stream) {
    if (actual_a)
      validate_edges<<<(actual_a + 255) / 256, 256, 0, stream>>>(
          owned_sources.data_ptr<int>(),
          owned_targets.data_ptr<int>(),
          owned_labels.data_ptr<int>(),
          actual_a,
          actual_c,
          actual_g,
          prepared.data_ptr<int>()
      );
    build_csr(
        owned_targets.data_ptr<int>(),
        actual_a,
        actual_c,
        c,
        offsets,
        permutation,
        csr_columns,
        csr_temp,
        stream
    );
    if (edge_mode()) {
      C10_CUDA_CHECK(cudaMemsetAsync(job_meta.data_ptr(), 0, job_meta.nbytes(), stream));
      count_row_jobs<<<(c + 256) / 256, 256, 0, stream>>>(
          offsets.data_ptr<int>(),
          job_counts.data_ptr<int>(),
          job_heavy.data_ptr<int>(),
          job_meta.data_ptr<int>(),
          c,
          meta.data_ptr<int>()
      );
      size_t bytes = job_temp.numel();
      C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
          job_temp.data_ptr(),
          bytes,
          job_counts.data_ptr<int>(),
          job_offsets.data_ptr<int>(),
          c + 1,
          stream
      ));
      scatter_row_jobs<<<(actual_c + 255) / 256, 256, 0, stream>>>(
          offsets.data_ptr<int>(),
          job_offsets.data_ptr<int>(),
          job_targets.data_ptr<int>(),
          job_begins.data_ptr<int>(),
          job_ends.data_ptr<int>(),
          job_meta.data_ptr<int>(),
          meta.data_ptr<int>(),
          job_heavy.data_ptr<int>(),
          job_heavy_rows.data_ptr<int>()
      );
    }
    build_csr(
        owned_classes.data_ptr<int>(),
        actual_t,
        actual_k,
        k,
        classes_offsets,
        classes_perm,
        class_columns,
        class_temp,
        stream
    );
    int width = (k + 31) / 32;
    int64_t words = int64_t(g) * width;
    C10_CUDA_CHECK(
        cudaMemsetAsync(live_class_words.data_ptr(), 0, live_class_words.nbytes(), stream)
    );
    support_words<<<(words + 7) / 8, 256, 0, stream>>>(
        rows,
        predicates,
        reinterpret_cast<uint32_t*>(word_masks.data_ptr<int>()),
        reinterpret_cast<uint32_t*>(live_class_words.data_ptr<int>()),
        g,
        k,
        row_bytes,
        meta.data_ptr<int>()
    );
    // A class with no group support can never affect an application score.
    // Token IDs are still checked at bind; full score validation stays in Graph.
    validate_token_ids<<<(actual_t + 255) / 256, 256, 0, stream>>>(
        owned_tokens.data_ptr<int>(), actual_t, vocab, prepared.data_ptr<int>()
    );
    if (parallel_class_tiles) {
      class_tile_offsets<<<1, 256, 0, stream>>>(
          classes_offsets.data_ptr<int>(),
          tile_offsets.data_ptr<int>(),
          k,
          tiles,
          prepared.data_ptr<int>(),
          reinterpret_cast<uint32_t*>(live_class_words.data_ptr<int>())
      );
      class_tile_payload<<<(tiles + 255) / 256, 256, 0, stream>>>(
          classes_offsets.data_ptr<int>(),
          tile_offsets.data_ptr<int>(),
          tile_begin.data_ptr<int>(),
          tile_end.data_ptr<int>(),
          k,
          tiles
      );
    } else
      class_tiles<<<1, 1, 0, stream>>>(
          classes_offsets.data_ptr<int>(),
          tile_offsets.data_ptr<int>(),
          tile_begin.data_ptr<int>(),
          tile_end.data_ptr<int>(),
          k,
          tiles,
          prepared.data_ptr<int>(),
          reinterpret_cast<uint32_t*>(live_class_words.data_ptr<int>())
      );
    support_counts<<<(g + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<uint32_t*>(word_masks.data_ptr<int>()),
        support_count.data_ptr<int>(),
        g,
        width
    );
    size_t scan_bytes = support_scan_temp.numel();
    C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        support_scan_temp.data_ptr(),
        scan_bytes,
        support_count.data_ptr<int>(),
        support_offset.data_ptr<int>(),
        g + 1,
        stream
    ));
    support_scatter<<<(g + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<uint32_t*>(word_masks.data_ptr<int>()),
        support_offset.data_ptr<int>(),
        support_id.data_ptr<int>(),
        reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),
        g,
        width
    );
    if (tiny_groups) {
      C10_CUDA_CHECK(cudaMemsetAsync(group_bucket_counts.data_ptr(), 0, 2 * sizeof(int), stream));
      partition_tiny_groups<<<(actual_g + 255) / 256, 256, 0, stream>>>(
          support_offset.data_ptr<int>(),
          support_id.data_ptr<int>(),
          reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),
          short_group_ids.data_ptr<int>(),
          long_group_ids.data_ptr<int>(),
          group_bucket_counts.data_ptr<int>(),
          tiny_group_size.data_ptr<int>(),
          tiny_group_classes.data_ptr<int>(),
          meta.data_ptr<int>()
      );
    }
    C10_CUDA_CHECK(cudaMemsetAsync(token_class.data_ptr(), 0xff, token_class.nbytes(), stream));
    C10_CUDA_CHECK(cudaMemsetAsync(frozen_safe.data_ptr(), 0, frozen_safe.nbytes(), stream));
    scatter_token_classes<<<(actual_t + 255) / 256, 256, 0, stream>>>(
        owned_tokens.data_ptr<int>(),
        owned_classes.data_ptr<int>(),
        token_class.data_ptr<int>(),
        actual_t,
        vocab,
        k,
        frozen_safe.data_ptr<int>()
    );
    tile_token_minimum<<<(tiles + 7) / 8, 256, 0, stream>>>(
        token_ids,
        classes_perm.data_ptr<int>(),
        tile_begin.data_ptr<int>(),
        tile_end.data_ptr<int>(),
        tile_min.data_ptr<int>(),
        tiles
    );
    class_token_minimum<<<(k + 7) / 8, 256, 0, stream>>>(
        tile_offsets.data_ptr<int>(), tile_min.data_ptr<int>(), class_min.data_ptr<int>(), k
    );
    group_token_minimum<<<(g + 7) / 8, 256, 0, stream>>>(
        support_offset.data_ptr<int>(),
        support_id.data_ptr<int>(),
        reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),
        class_min.data_ptr<int>(),
        group_min.data_ptr<int>(),
        g,
        meta.data_ptr<int>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  void launch_score_inputs(cudaStream_t stream, bool checked) {
    initialize_dynamic<<<(c + 255) / 256, 256, 0, stream>>>(
        costs.data_ptr<float>(),
        valid.data_ptr<int>(),
        prepared.data_ptr<int>(),
        meta.data_ptr<int>(),
        c
    );
    if (checked)
      condition_frozen<<<dim3(std::min(32768, (vocab + 255) / 256), h), 256, 0, stream>>>(
          input.data_ptr<float>(),
          holes.data_ptr<bool>(),
          fixed.data_ptr<int64_t>(),
          fixed_mask.data_ptr<bool>(),
          proposals.data_ptr<int64_t>(),
          candidates.data_ptr<bool>(),
          meta.data_ptr<int>(),
          valid.data_ptr<int>(),
          vocab,
          frozen_safe.data_ptr<int>()
      );
  }
  void launch_scores(cudaStream_t stream, bool checked) {
    launch_score_inputs(stream, checked);
    class_tiles_frozen<<<dim3((tiles + 7) / 8, h), 256, 0, stream>>>(
        input.data_ptr<float>(),
        holes.data_ptr<bool>(),
        fixed_mask.data_ptr<bool>(),
        token_ids,
        classes_perm.data_ptr<int>(),
        tile_begin.data_ptr<int>(),
        tile_end.data_ptr<int>(),
        tile_values.data_ptr<float>(),
        tile_tokens.data_ptr<int>(),
        valid.data_ptr<int>(),
        vocab,
        tiles,
        mask,
        frozen_safe.data_ptr<int>()
    );
    merge_frozen<<<dim3((k + 7) / 8, h), 256, 0, stream>>>(
        tile_offsets.data_ptr<int>(),
        tile_values.data_ptr<float>(),
        tile_tokens.data_ptr<int>(),
        class_values.data_ptr<float>(),
        class_tokens.data_ptr<int>(),
        k,
        tiles,
        holes.data_ptr<bool>(),
        fixed_mask.data_ptr<bool>(),
        fixed.data_ptr<int64_t>(),
        token_class.data_ptr<int>(),
        class_min.data_ptr<int>(),
        vocab,
        meta.data_ptr<int>(),
        frozen_safe.data_ptr<int>()
    );
    if (tiny_groups) {
      launch_tiny_groups(stream);
    } else {
      group_subwarp<8><<<dim3((g + (256 / 8) - 1) / (256 / 8), h), 256, 0, stream>>>(
          support_offset.data_ptr<int>(),
          support_id.data_ptr<int>(),
          reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),
          class_values.data_ptr<float>(),
          class_tokens.data_ptr<int>(),
          group_values.data_ptr<float>(),
          group_tokens.data_ptr<int>(),
          k,
          g,
          meta.data_ptr<int>(),
          holes.data_ptr<bool>(),
          fixed.data_ptr<int64_t>(),
          fixed_mask.data_ptr<bool>(),
          token_class.data_ptr<int>(),
          group_min.data_ptr<int>(),
          rows,
          predicates,
          row_bytes,
          vocab,
          frozen_safe.data_ptr<int>()
      );
    }
  }
  void launch(cudaStream_t stream, bool checked) {
    launch_scores(stream, checked);
    if (edge_mode())
      C10_CUDA_CHECK(cudaMemsetAsync(job_completion.data_ptr(), 0, job_completion.nbytes(), stream)
      );
    if (kernel == MapKernel::Fused) {
      fused_grouped_dp<<<1, 256, 2 * size_t(c) * sizeof(float), stream>>>(
          sources,
          labels,
          offsets.data_ptr<int>(),
          permutation.data_ptr<int>(),
          terminal,
          group_values.data_ptr<float>(),
          group_tokens.data_ptr<int>(),
          bs.data_ptr<int>(),
          bt.data_ptr<int>(),
          out.data_ptr<int64_t>(),
          valid.data_ptr<int>(),
          end.data_ptr<int>(),
          final_score.data_ptr<float>(),
          meta.data_ptr<int>(),
          c,
          g,
          h,
          mask
      );
    } else {
      for (int p = 0; p < h; ++p) {
        switch (kernel) {
          case MapKernel::Edge8:
            launch_edge<8>(p, stream);
            break;
          case MapKernel::Edge32:
            launch_edge<32>(p, stream);
            break;
          case MapKernel::Warp32:
            launch_warp(p, stream);
            break;
          case MapKernel::Fused:
            break;
        }
      }
      if (multi_end()) {
        terminal_tiles<<<(c + 255) / 256, 256, 0, stream>>>(
            costs.data_ptr<float>(),
            terminal,
            terminal_values.data_ptr<float>(),
            terminal_ids.data_ptr<int>(),
            h,
            c,
            meta.data_ptr<int>()
        );
        trace_from_partials<<<1, 256, 0, stream>>>(
            terminal_values.data_ptr<float>(),
            terminal_ids.data_ptr<int>(),
            bs.data_ptr<int>(),
            bt.data_ptr<int>(),
            out.data_ptr<int64_t>(),
            valid.data_ptr<int>(),
            end.data_ptr<int>(),
            final_score.data_ptr<float>(),
            h,
            c,
            mask,
            meta.data_ptr<int>()
        );
      } else {
        trace_parallel<<<1, 256, 0, stream>>>(
            costs.data_ptr<float>(),
            terminal,
            bs.data_ptr<int>(),
            bt.data_ptr<int>(),
            out.data_ptr<int64_t>(),
            valid.data_ptr<int>(),
            end.data_ptr<int>(),
            final_score.data_ptr<float>(),
            h,
            c,
            mask,
            meta.data_ptr<int>()
        );
      }
    }
    if (checked)
      C10_CUDA_CHECK(cudaMemcpyAsync(
          host_status.data_ptr<int>(),
          valid.data_ptr<int>(),
          sizeof(int),
          cudaMemcpyDeviceToHost,
          stream
      ));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  void launch_tiny_groups(cudaStream_t stream) {
    auto ptr = [](Tensor& t) -> int* { return t.defined() ? t.data_ptr<int>() : nullptr; };
    group_tiny_direct<<<dim3(std::min(128, (g + 255) / 256), h), 256, 0, stream>>>(
        short_group_ids.data_ptr<int>(),
        group_bucket_counts.data_ptr<int>(),
        tiny_group_size.data_ptr<int>(),
        tiny_group_classes.data_ptr<int>(),
        class_values.data_ptr<float>(),
        class_tokens.data_ptr<int>(),
        group_values.data_ptr<float>(),
        group_tokens.data_ptr<int>(),
        k,
        g,
        meta.data_ptr<int>(),
        holes.data_ptr<bool>(),
        fixed.data_ptr<int64_t>(),
        fixed_mask.data_ptr<bool>(),
        ptr(token_class),
        ptr(group_min),
        rows,
        predicates,
        row_bytes,
        vocab,
        ptr(frozen_safe)
    );
    group_tiny_regular<<<dim3(std::min(128, (g + 31) / 32), h), 256, 0, stream>>>(
        long_group_ids.data_ptr<int>(),
        group_bucket_counts.data_ptr<int>(),
        support_offset.data_ptr<int>(),
        support_id.data_ptr<int>(),
        reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),
        class_values.data_ptr<float>(),
        class_tokens.data_ptr<int>(),
        group_values.data_ptr<float>(),
        group_tokens.data_ptr<int>(),
        k,
        g,
        meta.data_ptr<int>(),
        holes.data_ptr<bool>(),
        fixed.data_ptr<int64_t>(),
        fixed_mask.data_ptr<bool>(),
        ptr(token_class),
        ptr(group_min),
        rows,
        predicates,
        row_bytes,
        vocab,
        ptr(frozen_safe)
    );
  }
  void launch_warp(int position, cudaStream_t stream) {
    dp_subgroup<32><<<(c + 3) / 4, 128, 0, stream>>>(
        sources,
        labels,
        offsets.data_ptr<int>(),
        permutation.data_ptr<int>(),
        group_values.data_ptr<float>(),
        group_tokens.data_ptr<int>(),
        costs.data_ptr<float>(),
        bs.data_ptr<int>(),
        bt.data_ptr<int>(),
        valid.data_ptr<int>(),
        c,
        g,
        position,
        meta.data_ptr<int>()
    );
  }
  template <int Width>
  void launch_edge(int position, cudaStream_t stream) {
    dp_edge_tiles<Width><<<(job_capacity + (128 / Width) - 1) / (128 / Width), 128, 0, stream>>>(
        sources,
        labels,
        offsets.data_ptr<int>(),
        permutation.data_ptr<int>(),
        group_values.data_ptr<float>(),
        group_tokens.data_ptr<int>(),
        costs.data_ptr<float>(),
        bs.data_ptr<int>(),
        bt.data_ptr<int>(),
        valid.data_ptr<int>(),
        c,
        g,
        position,
        meta.data_ptr<int>(),
        job_meta.data_ptr<int>(),
        job_offsets.data_ptr<int>(),
        job_targets.data_ptr<int>(),
        job_begins.data_ptr<int>(),
        job_ends.data_ptr<int>(),
        job_heavy.data_ptr<int>(),
        job_values.data_ptr<float>(),
        job_ids.data_ptr<int>(),
        job_completion.data_ptr<int>()
    );
  }
  Tensor replay(Tensor scores, Tensor unknown, Tensor ft, Tensor fm, Tensor pt, Tensor cm) {
    TORCH_CHECK(!closed && busy, "workspace lease is not active");
    TORCH_CHECK(
        scores.device() == input.device() && scores.scalar_type() == torch::kFloat32 &&
            scores.sizes() == input.sizes(),
        "workspace scores require FP32 HxV"
    );
    c10::cuda::CUDAGuard guard(input.device());
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    TORCH_CHECK(stream == last_stream, "workspace stream changed");
    cudaStreamCaptureStatus capture_status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    TORCH_CHECK(
        capture_status == cudaStreamCaptureStatusNone,
        "replay solver separately from model-forward capture"
    );
    auto vector = [&](Tensor x, torch::ScalarType type) {
      TORCH_CHECK(
          x.device() == input.device() && x.dim() == 1 && x.numel() == h && x.scalar_type() == type,
          "workspace tape dtype/device/shape mismatch"
      );
    };
    TORCH_CHECK(
        ft.defined() == fm.defined() && pt.defined() == cm.defined(),
        "fixed and proposal tapes require paired masks"
    );
    if (ft.defined()) {
      TORCH_CHECK(
          ft.device() == input.device() && ft.dim() == 1 && ft.numel() == h &&
              c10::isIntegralType(ft.scalar_type(), false),
          "fixed tokens require integer H"
      );
      vector(fm, torch::kBool);
      fixed.copy_(ft);
      fixed_mask.copy_(fm);
    } else
      C10_CUDA_CHECK(cudaMemsetAsync(fixed_mask.data_ptr(), 0, h, stream));
    if (pt.defined()) {
      vector(pt, torch::kInt64);
      vector(cm, torch::kBool);
      proposals.copy_(pt);
      candidates.copy_(cm);
    } else
      C10_CUDA_CHECK(cudaMemsetAsync(candidates.data_ptr(), 0, h, stream));
    input.copy_(scores);
    if (unknown.defined()) {
      TORCH_CHECK(
          unknown.device() == input.device() && unknown.scalar_type() == torch::kBool &&
              unknown.is_contiguous() && unknown.numel() == h,
          "holes require bool H"
      );
      holes.copy_(unknown);
    } else
      C10_CUDA_CHECK(cudaMemsetAsync(holes.data_ptr(), 0, h, stream));
    launch(stream, true);
    C10_CUDA_CHECK(cudaEventRecord(done, stream));
    ++runs;
    return out;
  }
  void release() {
    TORCH_CHECK(busy && !closed, "workspace already released");
    c10::cuda::CUDAGuard guard(input.device());
    TORCH_CHECK(
        at::cuda::getCurrentCUDAStream(input.get_device()).stream() == last_stream,
        "release must use the workspace stream"
    );
    C10_CUDA_CHECK(cudaEventRecord(done, last_stream));
    busy = false;
  }
  int64_t storage_bytes() {
    int64_t n = 0;
    for (const auto& x : std::vector<Tensor>{
             input,
             holes,
             costs,
             bs,
             bt,
             out,
             valid,
             end,
             final_score,
             offsets,
             permutation,
             csr_columns,
             csr_temp,
             classes_offsets,
             classes_perm,
             class_columns,
             class_temp,
             class_values,
             class_tokens,
             group_values,
             group_tokens,
             tile_offsets,
             tile_begin,
             tile_end,
             tile_values,
             tile_tokens,
             owned_sources,
             owned_targets,
             owned_labels,
             owned_terminal,
             owned_tokens,
             owned_classes,
             owned_rows,
             owned_predicates,
             meta,
             prepared,
             fixed,
             fixed_mask,
             proposals,
             candidates,
             source_pointer
         })
      if (x.defined()) n += x.nbytes();
    for (const auto& x : std::vector<Tensor>{
             word_masks,
             live_class_words,
             support_count,
             support_offset,
             support_id,
             support_bits,
             support_scan_temp
         })
      if (x.defined()) n += x.nbytes();
    for (const auto& x : std::vector<Tensor>{
             job_counts,
             job_offsets,
             job_targets,
             job_begins,
             job_ends,
             job_heavy,
             job_heavy_rows,
             job_meta,
             job_temp,
             job_values,
             job_ids,
             job_completion,
             terminal_values,
             terminal_ids
         })
      if (x.defined()) n += x.nbytes();
    for (const auto& x :
         std::vector<Tensor>{token_class, frozen_safe, tile_min, class_min, group_min})
      if (x.defined()) n += x.nbytes();
    for (const auto& x : std::vector<Tensor>{short_group_ids, long_group_ids, group_bucket_counts})
      if (x.defined()) n += x.nbytes();
    for (const auto& x : std::vector<Tensor>{tiny_group_size, tiny_group_classes})
      if (x.defined()) n += x.nbytes();
    return n;
  }
};

class LeaseOwner {
 public:
  std::shared_ptr<Workspace> owner;
  uint64_t epoch;
  bool released = false;
  bool capture_pending = false;
  cudaStream_t preparation_stream = nullptr;
  explicit LeaseOwner(std::shared_ptr<Workspace> w) : owner(w), epoch(w->epoch) {}
  void check() {
    TORCH_CHECK(
        !released && owner->busy && !owner->closed && owner->epoch == epoch,
        "stale or released workspace lease"
    );
  }
  ~LeaseOwner() {
    if (!released && owner->busy && owner->epoch == epoch) {
      try {
        owner->release();
      } catch (...) {
      }
    }
  }
  Tensor run(
      Tensor scores,
      c10::optional<Tensor> holes,
      c10::optional<Tensor> fixed,
      c10::optional<Tensor> fixed_mask,
      c10::optional<Tensor> proposals,
      c10::optional<Tensor> candidates
  ) {
    check();
    return owner->replay(
        scores,
        holes.value_or(Tensor()),
        fixed.value_or(Tensor()),
        fixed_mask.value_or(Tensor()),
        proposals.value_or(Tensor()),
        candidates.value_or(Tensor())
    );
  }
  py::tuple checked_run(
      Tensor scores,
      c10::optional<Tensor> holes,
      c10::optional<Tensor> fixed,
      c10::optional<Tensor> fixed_mask,
      c10::optional<Tensor> proposals,
      c10::optional<Tensor> candidates
  ) {
    auto tokens = run(scores, holes, fixed, fixed_mask, proposals, candidates);
    C10_CUDA_CHECK(cudaEventSynchronize(owner->done));
    ++owner->status_syncs;
    return py::make_tuple(tokens, *owner->host_status.data_ptr<int>());
  }
  void release() {
    check();
    owner->release();
    released = true;
    owner.reset();
  }
  Tensor stabilize_scores(Tensor scores, Tensor offsets, bool in_place) {
    check();
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    TORCH_CHECK(
        scores.device() == w.input.device() && scores.scalar_type() == torch::kFloat32 &&
            scores.is_contiguous() && scores.sizes() == w.input.sizes(),
        "score centering geometry changed"
    );
    TORCH_CHECK(
        offsets.device() == w.input.device() && offsets.scalar_type() == torch::kFloat32 &&
            offsets.is_contiguous() && offsets.dim() == 1 && offsets.numel() == w.h,
        "score centering offsets changed"
    );
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(
        capture == cudaStreamCaptureStatusActive || stream == w.last_stream,
        "score centering stream changed"
    );
    int ids[3] = {-1, -1, -1};
    for (size_t i = 0; i < w.prepared_reserved.size(); ++i) ids[i] = w.prepared_reserved[i];
    Tensor output = scores;
    if (!in_place) {
      output = w.input;
      output.copy_(scores);
    }
    numeric_row_offsets<<<w.h, 256, 0, stream>>>(
        output.data_ptr<float>(),
        w.token_ids,
        offsets.data_ptr<float>(),
        w.actual_t,
        w.vocab,
        ids[0],
        ids[1],
        ids[2]
    );
    center_numeric_values<<<dim3((w.vocab + 4095) / 4096, w.h), 256, 0, stream>>>(
        output.data_ptr<float>(), offsets.data_ptr<float>(), w.vocab
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
  }
  void stage_fixed(Tensor tokens, Tensor observed) {
    check();
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    TORCH_CHECK(stream == w.last_stream, "fixed preparation stream changed");
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(
        capture == cudaStreamCaptureStatusNone, "stage fixed inputs outside model or solver capture"
    );
    TORCH_CHECK(
        tokens.device() == w.input.device() && observed.device() == w.input.device() &&
            tokens.is_contiguous() && observed.is_contiguous() && tokens.dim() == 1 &&
            observed.dim() == 1 && tokens.numel() == w.h && observed.numel() == w.h &&
            tokens.scalar_type() == torch::kInt64 && observed.scalar_type() == torch::kBool,
        "fixed preparation requires dense int64/bool H tapes"
    );
    w.prepared_fixed = true;
    w.fixed.copy_(tokens);
    w.fixed_mask.copy_(observed);
    // A direct conditioned solve has no borrowed native validity receipt.
    C10_CUDA_CHECK(
        cudaMemsetAsync(w.source_pointer.data_ptr<int64_t>() + 1, 0, sizeof(int64_t), stream)
    );
    C10_CUDA_CHECK(cudaMemsetAsync(w.holes.data_ptr(), 0, w.h, stream));
    C10_CUDA_CHECK(cudaMemsetAsync(w.candidates.data_ptr(), 0, w.h, stream));
  }
  void stage_native(
      Tensor canvas,
      Tensor frozen,
      Tensor proposals,
      Tensor candidates,
      Tensor known,
      Tensor holes,
      Tensor packet,
      c10::optional<Tensor> source = c10::nullopt,
      c10::optional<Tensor> validation = c10::nullopt,
      c10::optional<int> model_vocab_size = c10::nullopt
  ) {
    check();
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    TORCH_CHECK(stream == w.last_stream, "native preparation stream changed");
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "stage native inputs outside capture");
    auto vector = [&](const Tensor& t, torch::ScalarType type, int n) {
      TORCH_CHECK(
          t.device() == w.input.device() && t.is_contiguous() && t.dim() == 1 && t.numel() == n &&
              t.scalar_type() == type,
          "native tape dtype/device/shape mismatch"
      );
    };
    vector(canvas, torch::kInt64, w.h);
    vector(frozen, torch::kBool, w.h);
    vector(proposals, torch::kInt64, w.h);
    vector(candidates, torch::kBool, w.h);
    vector(known, torch::kInt64, w.h);
    vector(holes, torch::kBool, w.h);
    vector(packet, torch::kInt64, 3);
    if (source)
      TORCH_CHECK(
          source->device() == w.input.device() && source->scalar_type() == torch::kFloat32 &&
              source->is_contiguous() && source->sizes() == w.input.sizes(),
          "borrowed source geometry changed"
      );
    if (validation) vector(*validation, torch::kInt32, w.h);
    const int logical_vocab = model_vocab_size.value_or(w.vocab);
    TORCH_CHECK(
        logical_vocab > 0 && logical_vocab <= w.vocab, "model vocabulary exceeds the workspace"
    );
    w.prepared_fixed = true;
    stage_native_round<<<1, 256, 0, stream>>>(
        canvas.data_ptr<int64_t>(),
        frozen.data_ptr<bool>(),
        proposals.data_ptr<int64_t>(),
        candidates.data_ptr<bool>(),
        w.fixed.data_ptr<int64_t>(),
        w.fixed_mask.data_ptr<bool>(),
        w.holes.data_ptr<bool>(),
        w.candidates.data_ptr<bool>(),
        known.data_ptr<int64_t>(),
        holes.data_ptr<bool>(),
        packet.data_ptr<int64_t>(),
        w.h,
        logical_vocab,
        source ? source->data_ptr<float>() : nullptr,
        w.source_pointer.data_ptr<int64_t>(),
        validation ? validation->data_ptr<int>() : nullptr
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  void capture_fixed_prepare(
      Tensor logits,
      Tensor scores,
      Tensor invalid,
      const std::vector<int64_t>& reserved,
      bool strict_native = false,
      bool borrowed_source = false
  ) {
    // Reuse the exact checked geometry/alias/owner receipt. The second kernel
    // replaces its score preparation; do not enqueue the unconditioned pair.
    check();
    TORCH_CHECK(!capture_pending, "fixed capture lost its owner");
    c10::cuda::CUDAGuard guard(owner->input.device());
    auto stream = at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream();
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(capture == cudaStreamCaptureStatusActive, "fixed preparation is capture-only");
    for (const auto& t : {logits, scores, invalid})
      TORCH_CHECK(
          t.is_cuda() && t.is_contiguous() && t.device() == owner->input.device(),
          "fixed prepared device/contiguity changed"
      );
    TORCH_CHECK(
        logits.scalar_type() == torch::kFloat32 && scores.scalar_type() == torch::kFloat32 &&
            logits.sizes() == owner->input.sizes() &&
            (scores.numel() == 0 || scores.sizes() == logits.sizes()),
        "fixed prepared FP32 HxV geometry changed"
    );
    TORCH_CHECK(
        invalid.scalar_type() == torch::kInt32 && invalid.dim() == 1 && invalid.numel() == owner->h,
        "fixed prepared invalid rows changed"
    );
    TORCH_CHECK(
        reserved == owner->prepared_reserved && reserved.size() <= 3,
        "fixed prepared reserved IDs changed"
    );
    auto overlap = [](const Tensor& a, const Tensor& b) {
      auto p = reinterpret_cast<uintptr_t>(a.data_ptr()),
           q = reinterpret_cast<uintptr_t>(b.data_ptr());
      return p < q + b.nbytes() && q < p + a.nbytes();
    };
    TORCH_CHECK(
        !overlap(logits, scores) && !overlap(logits, owner->input) &&
            !overlap(scores, owner->input) && !overlap(logits, invalid) &&
            !overlap(scores, invalid) && !overlap(owner->input, invalid),
        "fixed prepared pipeline alias"
    );
    int ids[3] = {-1, -1, -1};
    for (size_t i = 0; i < reserved.size(); ++i) ids[i] = reserved[i];
    reset_prepared_invalid<<<1, 256, 0, stream>>>(invalid.data_ptr<int>(), owner->h);
    prepare_fixed_score_pair<<<dim3((owner->vocab + 4095) / 4096, owner->h), 256, 0, stream>>>(
        logits.data_ptr<float>(),
        scores.numel() ? scores.data_ptr<float>() : nullptr,
        owner->input.data_ptr<float>(),
        invalid.data_ptr<int>(),
        owner->fixed.data_ptr<int64_t>(),
        owner->fixed_mask.data_ptr<bool>(),
        owner->vocab,
        ids[0],
        ids[1],
        ids[2],
        strict_native,
        borrowed_source ? owner->source_pointer.data_ptr<int64_t>() : nullptr,
        owner->frozen_safe.data_ptr<int>(),
        strict_native ? owner->source_pointer.data_ptr<int64_t>() + 1 : nullptr
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    owner->prepared_strict_native = strict_native;
    owner->prepared_fixed = true;
    capture_pending = true;
    preparation_stream = stream;
  }
  Tensor capture_numeric() {
    check();
    auto stream = at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream();
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(
        capture == cudaStreamCaptureStatusActive && capture_pending && stream == preparation_stream,
        "numeric capture lost its exact preparation receipt"
    );
    owner->launch(stream, false);
    capture_pending = false;
    return owner->out;
  }
};

// clang-format off
#include "posterior.cuh"
#include "certificate_graph.cuh"
#include "edit_compaction.cuh"
#include "delete_mask.cuh"
#include "dingo.cuh"
// clang-format on

class Pool {
 public:
  struct Entry {
    std::string key;
    std::shared_ptr<Workspace> workspace;
    uint64_t stamp;
    int64_t bytes;
    std::shared_ptr<DeleteMaskContext> delete_mask;
  };
  std::vector<Entry> entries;
  size_t max_entries;
  int64_t max_bytes;
  uint64_t clock = 0, resource_version = 0;
  int64_t retained_bytes = 0;
  Pool(size_t count, int64_t bytes) : max_entries(count), max_bytes(bytes) {
    TORCH_CHECK(count > 0 && bytes > 0, "positive workspace cache limits required");
  }
  std::string key(Tensor anchor, int h, int vocab, int mask, Capacity cap, MapPlan plan) {
    std::ostringstream o;
    o << anchor.get_device() << ':'
      << reinterpret_cast<uintptr_t>(at::cuda::getCurrentCUDAStream(anchor.get_device()).stream())
      << ':' << h << ':' << vocab << ':' << mask << ':' << cap.cells << ':' << cap.edges << ':'
      << cap.groups << ':' << cap.classes << ':' << cap.tokens << ':' << cap.row_bytes << ':'
      << int(plan.kernel) << ':' << plan.tiny_groups;
    return o.str();
  }
  std::shared_ptr<Workspace> acquire(
      Tensor anchor,
      int h,
      int vocab,
      int mask,
      Capacity cap,
      MapPlan plan,
      py::object before_allocate = py::none()
  ) {
    auto code = key(anchor, h, vocab, mask, cap, plan);
    for (auto& e : entries)
      if (e.key == code && !e.workspace->busy) {
        e.stamp = ++clock;
        return e.workspace;
      }
    // A cache hit reuses fully reserved storage. Driver free-memory queries
    // can block behind unrelated device work, so admit only actual misses.
    // The callback may reclaim idle pool entries; no entry iterator survives.
    if (!before_allocate.is_none()) before_allocate();

    auto w = std::make_shared<Workspace>();
    w->reserve(anchor, h, vocab, mask, cap, plan);
    int64_t bytes = w->storage_bytes();
    while (entries.size() >= max_entries || resident_bytes() + bytes > max_bytes) {
      auto chosen = entries.end();
      for (auto it = entries.begin(); it != entries.end(); ++it)
        if (!it->workspace->busy && (chosen == entries.end() || it->stamp < chosen->stamp))
          chosen = it;
      if (chosen == entries.end()) break;
      retained_bytes -= chosen->bytes;
      chosen->workspace->close();
      entries.erase(chosen);
      ++resource_version;
    }
    if (entries.size() < max_entries && resident_bytes() + bytes <= max_bytes) {
      entries.push_back({code, w, ++clock, bytes});
      retained_bytes += bytes;
      ++resource_version;
    }

    return w;
  }
  void discard(const std::shared_ptr<Workspace>& workspace) {
    auto it = std::find_if(entries.begin(), entries.end(), [&](const Entry& e) {
      return e.workspace == workspace;
    });
    if (it != entries.end()) {
      retained_bytes -= it->bytes;
      entries.erase(it);
      ++resource_version;
    }
  }
  std::shared_ptr<DeleteMaskContext> delete_guard(std::shared_ptr<LeaseOwner> lease) {
    lease->check();
    auto it = std::find_if(entries.begin(), entries.end(), [&](const Entry& e) {
      return e.workspace == lease->owner;
    });
    auto mask = lease->owner->prepared_reserved.at(0);
    if (it != entries.end() && it->delete_mask && it->delete_mask->view.graph.mask == mask)
      return it->delete_mask;
    auto guard = std::make_shared<DeleteMaskContext>(lease, 1, 2);
    // An ephemeral owner or operator can finish this request without pinning
    // more storage. Retained guards follow the pool's existing LRU and budget.
    if (it != entries.end()) {
      auto delta =
          guard->storage_bytes() - (it->delete_mask ? it->delete_mask->storage_bytes() : 0);
      if (retained_bytes + delta <= max_bytes) {
        it->delete_mask = guard;
        it->bytes += delta;
        retained_bytes += delta;
        ++resource_version;
      }
    }
    return guard;
  }
  int64_t resident_bytes() { return retained_bytes; }
  int64_t trim_idle(int device, int64_t wanted, const std::vector<uintptr_t>& protected_owners) {
    int64_t released = 0;
    while (released < wanted) {
      auto chosen = entries.end();
      for (auto it = entries.begin(); it != entries.end(); ++it) {
        auto& w = it->workspace;
        auto id = reinterpret_cast<uintptr_t>(w.get());
        if (w->busy || w->input.get_device() != device ||
            std::find(protected_owners.begin(), protected_owners.end(), id) !=
                protected_owners.end())
          continue;
        if (chosen == entries.end() || it->stamp < chosen->stamp) chosen = it;
      }
      if (chosen == entries.end()) break;
      released += chosen->bytes;
      c10::cuda::CUDAGuard guard(chosen->workspace->input.device());
      retained_bytes -= chosen->bytes;
      chosen->workspace->close();
      entries.erase(chosen);
      ++resource_version;
    }
    return released;
  }
  void clear() {
    for (auto& e : entries) TORCH_CHECK(!e.workspace->busy, "cannot clear a busy workspace cache");
    for (auto& e : entries) e.workspace->close();
    entries.clear();
    retained_bytes = 0;
    ++resource_version;
  }
  void stream_gate(Tensor anchor) {
    TORCH_CHECK(anchor.is_cuda(), "CUDA anchor required");
    cudaStreamCaptureStatus s;
    C10_CUDA_CHECK(
        cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(anchor.get_device()).stream(), &s)
    );
    TORCH_CHECK(
        s == cudaStreamCaptureStatusNone, "prepare workspace outside model-forward capture"
    );
  }
  std::shared_ptr<LeaseOwner> native(
      py::capsule capsule,
      Tensor anchor,
      int mask,
      const std::vector<int64_t>& reserved,
      py::object before_allocate
  ) {
    TORCH_CHECK(
        anchor.is_cuda() && anchor.dim() == 2 && anchor.scalar_type() == torch::kFloat32 &&
            anchor.size(0) > 0 && anchor.size(0) <= 256 && mask >= 0 && mask < anchor.size(1),
        "native anchor/mask geometry invalid"
    );
    c10::cuda::CUDAGuard guard(anchor.device());
    stream_gate(anchor);
    auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
    auto* bridge = static_cast<FaDecodePlannerDmaBridgeV1*>(
        PyCapsule_GetPointer(capsule.ptr(), FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE)
    );
    TORCH_CHECK(
        bridge && bridge->abi_version == FA_DECODE_PLANNER_DMA_BRIDGE_ABI,
        "native planner ABI mismatch"
    );
    FaDecodePlannerDeviceViewV1 v{};
    TORCH_CHECK(
        bridge->wait_on_stream(
            bridge->context, reinterpret_cast<uintptr_t>(stream), &v, bind_ranges
        ) == 5,
        "native planner admission failed"
    );
    Lease lease{bridge, stream};
    TORCH_CHECK(
        v.horizon == anchor.size(0) && v.cell_count && v.group_count && v.packed_class_count &&
            v.token_id_count && v.start_cell < v.cell_count && applications_within(v),
        "native planner geometry invalid"
    );
    auto within = [&](uint64_t o, uint64_t bytes, int align) {
      return o % align == 0 && o <= v.input_bytes && bytes <= v.input_bytes - o;
    };
    TORCH_CHECK(
        within(v.token_ids_offset, uint64_t(v.token_id_count) * 4, 4) &&
            within(v.token_class_ids_offset, uint64_t(v.token_id_count) * 4, 4) &&
            within(v.packed_rows_offset, v.packed_row_byte_count, 1) &&
            within(v.terminal_offset, v.cell_count, 1) &&
            (!v.predicate_count ||
             within(v.group_predicate_ids_offset, uint64_t(v.group_count) * 4, 4)),
        "native planner descriptor bounds"
    );
    int row = (int64_t(v.predicate_count ? v.predicate_count : v.group_count) + 7) / 8;
    TORCH_CHECK(
        uint64_t(row) * v.packed_class_count == v.packed_row_byte_count,
        "packed row geometry invalid"
    );
    Capacity cap{
        bucket(v.cell_count),
        bucket(v.application_count),
        bucket(v.group_count),
        bucket(v.packed_class_count),
        bucket(v.token_id_count),
        bucket(row)
    };
    auto plan = MapPlan::select(v.cell_count, v.application_count, v.group_count, v.horizon);
    auto w = acquire(anchor, v.horizon, anchor.size(1), mask, cap, plan, before_allocate);
    auto base = reinterpret_cast<const uint8_t*>(v.device_address);
    w->begin(
        v.cell_count,
        v.application_count,
        v.group_count,
        v.packed_class_count,
        v.token_id_count,
        v.start_cell,
        stream,
        reserved
    );
    try {
      w->copy(
          w->owned_sources.data_ptr(),
          base + v.application_sources_offset,
          uint64_t(v.application_count) * 4,
          stream
      );
      w->copy(
          w->owned_targets.data_ptr(),
          base + v.application_targets_offset,
          uint64_t(v.application_count) * 4,
          stream
      );
      w->copy(
          w->owned_labels.data_ptr(),
          base + v.application_groups_offset,
          uint64_t(v.application_count) * 4,
          stream
      );
      w->copy(w->owned_terminal.data_ptr(), base + v.terminal_offset, v.cell_count, stream);
      w->copy(
          w->owned_tokens.data_ptr(),
          base + v.token_ids_offset,
          uint64_t(v.token_id_count) * 4,
          stream
      );
      w->copy(
          w->owned_classes.data_ptr(),
          base + v.token_class_ids_offset,
          uint64_t(v.token_id_count) * 4,
          stream
      );
      C10_CUDA_CHECK(cudaMemsetAsync(w->owned_rows.data_ptr(), 0, w->owned_rows.nbytes(), stream));
      C10_CUDA_CHECK(cudaMemcpy2DAsync(
          w->owned_rows.data_ptr(),
          cap.row_bytes,
          base + v.packed_rows_offset,
          row,
          row,
          v.packed_class_count,
          cudaMemcpyDeviceToDevice,
          stream
      ));
      C10_CUDA_CHECK(
          cudaMemsetAsync(w->owned_predicates.data_ptr(), 0, w->owned_predicates.nbytes(), stream)
      );
      if (v.predicate_count)
        w->copy(
            w->owned_predicates.data_ptr(),
            base + v.group_predicate_ids_offset,
            uint64_t(v.group_count) * 4,
            stream
        );
      shortrow_detail::predicates<<<(v.group_count + 255) / 256, 256, 0, stream>>>(
          reinterpret_cast<uint32_t*>(w->owned_predicates.data_ptr<int>()),
          v.group_count,
          v.predicate_count ? v.predicate_count : v.group_count,
          !v.predicate_count,
          w->prepared.data_ptr<int>()
      );
      w->finish_bind(stream);
      lease.finish();
      return std::make_shared<LeaseOwner>(w);
    } catch (...) {
      discard(w);
      throw;
    }
  }
};

}  // namespace shortrow_detail

void bind_workspace(py::module_& m) {
  m.attr("POOL_ALLOCATION_ADMISSION") = true;
  m.attr("CERTIFICATE_SPARSE_PREFIX") = true;
  using shortrow_detail::CertificateGraph;
  using shortrow_detail::LeaseOwner;
  using shortrow_detail::Pool;
  py::class_<shortrow_detail::PosteriorContext, std::shared_ptr<shortrow_detail::PosteriorContext>>(
      m, "PosteriorContext"
  )
      .def(
          py::init<std::shared_ptr<LeaseOwner>, bool>(),
          py::arg("lease"),
          py::arg("frozen_fast") = true
      )
      .def("bind", &shortrow_detail::PosteriorContext::bind)
      .def(
          "launch",
          &shortrow_detail::PosteriorContext::launch,
          py::arg("lease"),
          py::arg("input"),
          py::arg("map_query") = false,
          py::arg("invalid") = py::none(),
          py::arg("borrowed_source") = false
      )
      .def("query", &shortrow_detail::PosteriorContext::query)
      .def("launch_paired", &shortrow_detail::PosteriorContext::launch_paired)
      .def_readonly("queries", &shortrow_detail::PosteriorContext::queries)
      .def_readonly("values", &shortrow_detail::PosteriorContext::values)
      .def_readonly("log_partition", &shortrow_detail::PosteriorContext::log_partition)
      .def_readonly("status", &shortrow_detail::PosteriorContext::status);
  m.def("compact_edit", &shortrow_detail::compact_edit);
  using shortrow_detail::DeleteMaskContext;
  py::class_<DeleteMaskContext, std::shared_ptr<DeleteMaskContext>>(m, "DeleteMaskContext")
      .def(py::init<std::shared_ptr<LeaseOwner>, int64_t, int64_t>())
      .def(
          "run",
          &DeleteMaskContext::run,
          py::arg("lease"),
          py::arg("current"),
          py::arg("kinds"),
          py::arg("requested") = py::none()
      );
  using shortrow_detail::DingoContext;
  py::class_<DingoContext, std::shared_ptr<DingoContext>>(m, "WeightedEditContext")
      .def(py::init<std::shared_ptr<LeaseOwner>, int, bool>())
      .def("bind", &DingoContext::bind)
      .def("capture", &DingoContext::capture)
      .def_readonly("allowed", &DingoContext::allowed)
      .def_readonly("current", &DingoContext::current)
      .def_readonly("current_probability", &DingoContext::other)
      .def_readonly("posterior", &DingoContext::posterior);
  py::class_<CertificateGraph, std::shared_ptr<CertificateGraph>>(m, "CertificateGraph")
      .def(py::init<
           std::shared_ptr<LeaseOwner>,
           uintptr_t,
           std::shared_ptr<shortrow_detail::PosteriorContext>>())
      .def("check_tape", &CertificateGraph::replay_into)
      .def(
          "run_native",
          &CertificateGraph::run_native,
          py::arg("lease"),
          py::arg("logits"),
          py::arg("known"),
          py::arg("holes"),
          py::arg("packet"),
          py::arg("canvas"),
          py::arg("frozen"),
          py::arg("proposals"),
          py::arg("candidates"),
          py::arg("invalid"),
          py::arg("output"),
          py::arg("accepted"),
          py::arg("receipt"),
          py::arg("counters"),
          py::arg("confidence") = py::none(),
          py::arg("stage_status") = py::none()
      )
      .def_readonly("native_packet", &CertificateGraph::native_packet)
      .def_readonly("control", &CertificateGraph::control)
      .def_readonly("verdict", &CertificateGraph::verdict);
  py::class_<LeaseOwner, std::shared_ptr<LeaseOwner>>(m, "WorkspaceLease")
      .def_readonly("epoch", &LeaseOwner::epoch)
      .def("stabilize_scores", &LeaseOwner::stabilize_scores)
      .def("capture_numeric", &LeaseOwner::capture_numeric)
      .def("stage_fixed", &LeaseOwner::stage_fixed)
      .def(
          "stage_native",
          &LeaseOwner::stage_native,
          py::arg("canvas"),
          py::arg("frozen"),
          py::arg("proposals"),
          py::arg("candidates"),
          py::arg("known"),
          py::arg("holes"),
          py::arg("packet"),
          py::arg("source") = py::none(),
          py::arg("validation") = py::none(),
          py::arg("model_vocab_size") = py::none()
      )
      .def(
          "capture_fixed_prepare",
          &LeaseOwner::capture_fixed_prepare,
          py::arg("logits"),
          py::arg("scores"),
          py::arg("invalid"),
          py::arg("reserved"),
          py::arg("strict_native") = false,
          py::arg("borrowed_source") = false
      )
      .def(
          "run",
          &LeaseOwner::run,
          py::arg("scores"),
          py::arg("holes") = py::none(),
          py::arg("fixed_tokens") = py::none(),
          py::arg("fixed_mask") = py::none(),
          py::arg("proposed_tokens") = py::none(),
          py::arg("candidate_mask") = py::none()
      )
      .def(
          "checked_run",
          &LeaseOwner::checked_run,
          py::arg("scores"),
          py::arg("holes") = py::none(),
          py::arg("fixed_tokens") = py::none(),
          py::arg("fixed_mask") = py::none(),
          py::arg("proposed_tokens") = py::none(),
          py::arg("candidate_mask") = py::none()
      )
      .def("release", &LeaseOwner::release)
      .def("close", &LeaseOwner::release)
      .def_property_readonly(
          "status",
          [](LeaseOwner& l) {
            l.check();
            return l.owner->valid;
          }
      )
      .def_property_readonly(
          "end_state",
          [](LeaseOwner& l) {
            l.check();
            return l.owner->end;
          }
      )
      .def_property_readonly("score", [](LeaseOwner& l) {
        l.check();
        return l.owner->final_score;
      });
  py::class_<Pool, std::shared_ptr<Pool>>(m, "WorkspacePool")
      .def_readonly("resource_version", &Pool::resource_version)
      .def("delete_guard", &Pool::delete_guard)
      .def(
          py::init<size_t, int64_t>(),
          py::arg("max_entries") = 8,
          py::arg("max_bytes") = int64_t(1) << 30
      )
      .def(
          "acquire_native",
          &Pool::native,
          py::arg("capsule"),
          py::arg("anchor"),
          py::arg("mask"),
          py::arg("reserved_token_ids") = std::vector<int64_t>{},
          py::arg("before_allocate") = py::none()
      )
      .def("clear", &Pool::clear)
      .def(
          "trim_idle",
          &Pool::trim_idle,
          py::arg("device"),
          py::arg("wanted_bytes"),
          py::arg("protected_owners") = std::vector<uintptr_t>{}
      );
}
