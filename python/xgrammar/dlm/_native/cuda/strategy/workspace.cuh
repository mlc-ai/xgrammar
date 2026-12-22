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
    int start,
    int cells,
    int edges,
    int groups,
    int classes,
    int tokens,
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
}
__global__ void initialize_dynamic(
    float* cost, int* valid, const int* prepared, const int* meta, int cells
) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < cells) cost[i] = i == meta[0] ? 0.f : -INFINITY;
  if (!i) valid[0] = prepared[0] == 1 ? 1 : -3;
}
__global__ void pad_offsets(int* offsets, int actual, int capacity, int count) {
  int i = actual + 1 + blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= capacity) offsets[i] = count;
}
#include "load_balance.cuh"
// clang-format off
#include "score_kernels.cuh"
#include "certificate_kernels.cuh"
#include "prepared_scores.cuh"
// clang-format on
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
  Tensor input, costs, bs, bt, out, valid;
  Tensor offsets, permutation, csr_columns, csr_temp, packed;
  Membership members;
  Tensor class_values, class_tokens, group_values, group_tokens;
  Tensor tile_values, tile_tokens;
  int tiles = 0;
  const int* sources = nullptr;
  const int* labels = nullptr;
  const bool* terminal = nullptr;
  const int* token_ids = nullptr;
  const uint8_t* rows = nullptr;
  int h = 0, c = 0, a = 0, g = 0, k = 0, t = 0, vocab = 0, start = 0, mask = 0, row_bytes = 0;
  bool closed = false;
  cudaStream_t last_stream = nullptr;
  Capacity capacity{};
  Tensor owned_sources, owned_targets, owned_labels;
  Tensor meta, prepared, host_status, fixed, fixed_mask;
  Tensor job_counts, job_offsets, job_targets, job_begins, job_ends, job_heavy, job_heavy_rows,
      job_meta, job_temp;
  Tensor job_values, job_ids, job_completion, terminal_values, terminal_ids;
  Tensor token_class;
  Tensor source_offsets, source_permutation, legal_classes, legal_groups;
  uint64_t reverse_epoch = 0;
  Tensor short_group_ids, long_group_ids, group_bucket_counts;
  Tensor tiny_group_size, tiny_group_classes;
  bool tiny_groups = false;
  bool prepared_fixed = false;
  std::vector<int64_t> prepared_reserved;
  int job_capacity = 0, heavy_capacity = 0;
  bool busy = false;
  uint64_t epoch = 0;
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
  ~Workspace() {
    if (closed || !input.defined()) return;
    try {
      c10::cuda::CUDAGuard guard(input.device());
      dispose();
    } catch (...) {
    }
  }

  int64_t reserve_csr(
      int count, int cells, Tensor& off, Tensor& perm, Tensor& columns, Tensor& temp
  ) {
    size_t bytes = 0;
    C10_CUDA_CHECK(fa_decode::solver::StableCsrTemporaryBytes(count, &bytes));
    off = empty({int64_t(cells) + 1}, torch::kInt32);
    perm = empty({count}, torch::kInt32);
    columns = empty({3, count}, torch::kInt32);
    temp = empty({int64_t(bytes) + 4096}, torch::kUInt8);
    return off.nbytes() + perm.nbytes() + columns.nbytes() + temp.nbytes();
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
  int64_t reserve(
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
    // Charge device storage at allocation rather than maintaining a second
    // list of tensors. Pinned host status and request-local scratch are excluded.
    int64_t retained = 0;
    input = anchor;
    auto allocate = [&](std::initializer_list<int64_t> shape, torch::ScalarType dtype) {
      auto tensor = empty(shape, dtype);
      retained += tensor.nbytes();
      return tensor;
    };
    input = allocate({h, vocab}, torch::kFloat32);
    costs = allocate({int64_t(h) + 1, c}, torch::kFloat32);
    bs = allocate({h, c}, torch::kInt32);
    bt = allocate({h, c}, torch::kInt32);
    out = allocate({h}, torch::kInt64);
    valid = allocate({}, torch::kInt32);
    valid.fill_(1);
    class_values = allocate({h, k}, torch::kFloat32);
    class_tokens = allocate({h, k}, torch::kInt32);
    group_values = allocate({h, g}, torch::kFloat32);
    group_tokens = allocate({h, g}, torch::kInt32);
    if (tiny_groups) {
      short_group_ids = allocate({g}, torch::kInt32);
      long_group_ids = allocate({g}, torch::kInt32);
      group_bucket_counts = allocate({2}, torch::kInt32);
      tiny_group_size = allocate({g}, torch::kInt32);
      tiny_group_classes = allocate({g, 4}, torch::kInt32);
    }
    token_class = allocate({vocab}, torch::kInt32);
    source_offsets = allocate({int64_t(c) + 1}, torch::kInt32);
    source_permutation = allocate({a}, torch::kInt32);
    legal_classes = allocate({k}, torch::kInt32);
    legal_groups = allocate({g}, torch::kInt32);
    owned_sources = allocate({a}, torch::kInt32);
    owned_targets = allocate({a}, torch::kInt32);
    owned_labels = allocate({a}, torch::kInt32);
    sources = owned_sources.data_ptr<int>();
    labels = owned_labels.data_ptr<int>();
    packed = allocate({int64_t(members.bind(cap))}, torch::kInt32);
    members.bind(cap, packed.data_ptr<int>());
    terminal = reinterpret_cast<const bool*>(members.terminal);
    token_ids = members.tokens;
    rows = members.rows;
    meta = allocate({9}, torch::kInt32);
    prepared = allocate({}, torch::kInt32);
    fixed = allocate({h}, torch::kInt64);
    fixed_mask = allocate({h}, torch::kBool);
    host_status = torch::empty(
        {}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true)
    );
    retained += reserve_csr(a, c, offsets, permutation, csr_columns, csr_temp);
    tiles = cap.tiles();
    tile_values = allocate({h, tiles}, torch::kFloat32);
    tile_tokens = allocate({h, tiles}, torch::kInt32);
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
      job_counts = allocate({int64_t(c) + 1}, torch::kInt32);
      job_offsets = allocate({int64_t(c) + 1}, torch::kInt32);
      job_targets = allocate({job_capacity}, torch::kInt32);
      job_begins = allocate({job_capacity}, torch::kInt32);
      job_ends = allocate({job_capacity}, torch::kInt32);
      job_heavy = allocate({c}, torch::kInt32);
      job_meta = allocate({2}, torch::kInt32);
      job_heavy_rows = allocate({heavy_capacity}, torch::kInt32);
      job_values = allocate({job_capacity}, torch::kFloat32);
      job_ids = allocate({job_capacity}, torch::kInt32);
      job_completion = allocate({heavy_capacity}, torch::kInt32);
      size_t bytes = 0;
      C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
          nullptr, bytes, job_counts.data_ptr<int>(), job_offsets.data_ptr<int>(), c + 1
      ));
      job_temp = allocate({int64_t(bytes)}, torch::kUInt8);
    }
    if (multi_end()) {
      terminal_values = allocate({(c + 255) / 256}, torch::kFloat32);
      terminal_ids = allocate({(c + 255) / 256}, torch::kInt32);
    }
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    return retained;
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
    actual_c = cells;
    actual_a = edges;
    actual_g = groups;
    actual_k = classes;
    actual_t = tokens;
    start = start_cell;
    metadata<<<1, 1, 0, stream>>>(
        meta.data_ptr<int>(),
        prepared.data_ptr<int>(),
        start_cell,
        cells,
        edges,
        groups,
        classes,
        tokens,
        reserved.size() > 0 ? reserved[0] : -1,
        reserved.size() > 1 ? reserved[1] : -1,
        reserved.size() > 2 ? reserved[2] : -1
    );
  }
  void finish_bind(cudaStream_t stream) {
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
    if (tiny_groups) {
      C10_CUDA_CHECK(cudaMemsetAsync(group_bucket_counts.data_ptr(), 0, 2 * sizeof(int), stream));
      partition_tiny_groups<<<(actual_g + 255) / 256, 256, 0, stream>>>(
          members.offsets,
          members.ids,
          members.bits,
          short_group_ids.data_ptr<int>(),
          long_group_ids.data_ptr<int>(),
          group_bucket_counts.data_ptr<int>(),
          tiny_group_size.data_ptr<int>(),
          tiny_group_classes.data_ptr<int>(),
          meta.data_ptr<int>()
      );
    }
    C10_CUDA_CHECK(cudaMemsetAsync(token_class.data_ptr(), 0xff, token_class.nbytes(), stream));
    scatter_token_classes<<<(tiles + 7) / 8, 256, 0, stream>>>(
        members, token_class.data_ptr<int>(), tiles
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  // The backwards DP, proposal check and edit queries use the same outgoing
  // edges. Build their index once per window, borrowing the incoming sort
  // scratch after its final use on the owning stream. Direct MAP skips it.
  CertificateView certificate() {
    TORCH_CHECK(
        busy && !closed &&
            at::cuda::getCurrentCUDAStream(input.get_device()).stream() == last_stream,
        "wrong certificate workspace or stream"
    );
    CertificateView v{};
    v.meta = meta.data_ptr<int>();
    v.prepared = prepared.data_ptr<int>();
    v.offsets = offsets.data_ptr<int>();
    v.permutation = permutation.data_ptr<int>();
    v.out_offsets = source_offsets.data_ptr<int>();
    v.out_perm = source_permutation.data_ptr<int>();
    v.source = sources;
    v.target = owned_targets.data_ptr<int>();
    v.label = labels;
    v.terminal = terminal;
    v.cells = c;
    v.groups = g;
    v.classes = k;
    v.horizon = h;
    v.vocab = vocab;
    v.mask = mask;
    v.row_bytes = row_bytes;
    v.lookup = token_class.data_ptr<int>();
    v.rows = rows;
    v.class_offsets = members.class_offsets;
    v.token_ids = members.tokens;
    v.class_legal = legal_classes.data_ptr<int>();
    v.group_legal = legal_groups.data_ptr<int>();
    if (edge_mode()) {
      v.jobs_meta = job_meta.data_ptr<int>();
      v.job_offsets = job_offsets.data_ptr<int>();
      v.job_targets = job_targets.data_ptr<int>();
      v.job_begins = job_begins.data_ptr<int>();
      v.job_ends = job_ends.data_ptr<int>();
      v.heavy_rows = job_heavy_rows.data_ptr<int>();
    }
    if (reverse_epoch != epoch) {
      build_csr(
          sources,
          actual_a,
          actual_c,
          c,
          source_offsets,
          source_permutation,
          csr_columns,
          csr_temp,
          last_stream
      );
      certificate_class_legal<<<(actual_k + 255) / 256, 256, 0, last_stream>>>(v);
      certificate_group_legal<<<(actual_g + 255) / 256, 256, 0, last_stream>>>(
          v, members.offsets, members.ids, members.bits
      );
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      reverse_epoch = epoch;
    }
    return v;
  }
  void launch_score_inputs(cudaStream_t stream, bool checked) {
    initialize_dynamic<<<(c + 255) / 256, 256, 0, stream>>>(
        costs.data_ptr<float>(),
        valid.data_ptr<int>(),
        prepared.data_ptr<int>(),
        meta.data_ptr<int>(),
        c
    );
    if (checked) {
      mask_and_validate<<<dim3(std::min(32768, (vocab + 255) / 256), h), 256, 0, stream>>>(
          input.data_ptr<float>(), meta.data_ptr<int>(), valid.data_ptr<int>(), vocab
      );
    }
  }
  void launch_scores(cudaStream_t stream, bool checked) {
    launch_score_inputs(stream, checked);
    class_tiles_frozen<<<dim3((tiles + 7) / 8, h), 256, 0, stream>>>(
        input.data_ptr<float>(),
        fixed_mask.data_ptr<bool>(),
        token_ids,
        members.begin,
        members.end,
        tile_values.data_ptr<float>(),
        tile_tokens.data_ptr<int>(),
        valid.data_ptr<int>(),
        vocab,
        tiles
    );
    merge_classes<<<dim3((k + 7) / 8, h), 256, 0, stream>>>(
        members.tile_offsets,
        tile_values.data_ptr<float>(),
        tile_tokens.data_ptr<int>(),
        class_values.data_ptr<float>(),
        class_tokens.data_ptr<int>(),
        k,
        tiles,
        fixed_mask.data_ptr<bool>()
    );
    GroupScores v{
        members.offsets,
        members.ids,
        members.bits,
        class_values.data_ptr<float>(),
        class_tokens.data_ptr<int>(),
        group_values.data_ptr<float>(),
        group_tokens.data_ptr<int>(),
        k,
        g,
        meta.data_ptr<int>(),
        fixed.data_ptr<int64_t>(),
        fixed_mask.data_ptr<bool>(),
        token_class.data_ptr<int>(),
        members.group_min,
        rows,
        row_bytes,
        vocab
    };
    const int* selection = nullptr;
    const int* counts = nullptr;
    int blocks = (g + 31) / 32;
    if (tiny_groups) {
      counts = group_bucket_counts.data_ptr<int>();
      reduce_groups<1><<<dim3(std::min(128, (g + 255) / 256), h), 256, 0, stream>>>(
          v,
          short_group_ids.data_ptr<int>(),
          counts,
          tiny_group_size.data_ptr<int>(),
          tiny_group_classes.data_ptr<int>()
      );
      selection = long_group_ids.data_ptr<int>();
      blocks = std::min(128, blocks);
    }
    reduce_groups<8><<<dim3(blocks, h), 256, 0, stream>>>(v, selection, counts, nullptr, nullptr);
  }
  void launch(cudaStream_t stream, bool checked) {
    launch_scores(stream, checked);
    if (edge_mode())
      C10_CUDA_CHECK(cudaMemsetAsync(job_completion.data_ptr(), 0, job_completion.nbytes(), stream)
      );
    const MapView v{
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
        meta.data_ptr<int>(),
        terminal,
        out.data_ptr<int64_t>(),
        c,
        g,
        h,
        mask
    };
    if (kernel == MapKernel::Fused) {
      fused_grouped_dp<<<1, 256, 2 * size_t(c) * sizeof(float), stream>>>(v);
    } else {
      for (int p = 0; p < h; ++p) {
        if (kernel == MapKernel::Edge8)
          launch_edge<8>(v, p, stream);
        else if (kernel == MapKernel::Edge32)
          launch_edge<32>(v, p, stream);
        else
          dp_warp<<<(c + 3) / 4, 128, 0, stream>>>(v, p);
      }
      float* partial = nullptr;
      int* ids = nullptr;
      if (multi_end()) {
        partial = terminal_values.data_ptr<float>();
        ids = terminal_ids.data_ptr<int>();
        terminal_tiles<<<(c + 255) / 256, 256, 0, stream>>>(v, partial, ids);
      }
      trace_best<<<1, 256, 0, stream>>>(v, partial, ids);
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
  template <int Width>
  void launch_edge(const MapView& v, int position, cudaStream_t stream) {
    dp_edge_tiles<Width><<<(job_capacity + (128 / Width) - 1) / (128 / Width), 128, 0, stream>>>(
        v,
        position,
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
  Tensor replay(Tensor scores) {
    TORCH_CHECK(!closed && busy, "workspace lease is not active");
    TORCH_CHECK(
        scores.data_ptr() == input.data_ptr() && scores.sizes() == input.sizes() &&
            scores.scalar_type() == torch::kFloat32 && scores.device() == input.device(),
        "expected the centered workspace matrix"
    );
    c10::cuda::CUDAGuard guard(input.device());
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    TORCH_CHECK(stream == last_stream, "workspace stream changed");
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(
        capture == cudaStreamCaptureStatusNone,
        "replay solver separately from model-forward capture"
    );
    C10_CUDA_CHECK(cudaMemsetAsync(fixed_mask.data_ptr(), 0, h, stream));
    launch(stream, true);
    C10_CUDA_CHECK(cudaEventRecord(done, stream));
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
  py::tuple checked_run(Tensor scores) {
    check();
    auto tokens = owner->replay(scores);
    C10_CUDA_CHECK(cudaEventSynchronize(owner->done));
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
  }
  void stage_native(
      Tensor canvas,
      Tensor frozen,
      Tensor proposals,
      Tensor candidates,
      Tensor known,
      Tensor holes,
      Tensor packet,
      int logical_vocab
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
        known.data_ptr<int64_t>(),
        holes.data_ptr<bool>(),
        packet.data_ptr<int64_t>(),
        w.h,
        logical_vocab
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  void capture_fixed_prepare(Tensor logits, Tensor invalid) {
    check();
    TORCH_CHECK(!capture_pending, "fixed capture lost its owner");
    c10::cuda::CUDAGuard guard(owner->input.device());
    auto stream = at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream();
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(capture == cudaStreamCaptureStatusActive, "fixed preparation is capture-only");
    for (const auto& t : {logits, invalid})
      TORCH_CHECK(
          t.is_cuda() && t.is_contiguous() && t.device() == owner->input.device(),
          "fixed prepared device/contiguity changed"
      );
    TORCH_CHECK(
        logits.scalar_type() == torch::kFloat32 && logits.sizes() == owner->input.sizes(),
        "fixed prepared FP32 HxV geometry changed"
    );
    TORCH_CHECK(
        invalid.scalar_type() == torch::kInt32 && invalid.dim() == 1 && invalid.numel() == owner->h,
        "fixed prepared invalid rows changed"
    );
    const auto& reserved = owner->prepared_reserved;
    auto overlap = [](const Tensor& a, const Tensor& b) {
      auto p = reinterpret_cast<uintptr_t>(a.data_ptr()),
           q = reinterpret_cast<uintptr_t>(b.data_ptr());
      return p < q + b.nbytes() && q < p + a.nbytes();
    };
    TORCH_CHECK(
        !overlap(logits, owner->input) && !overlap(logits, invalid) &&
            !overlap(owner->input, invalid),
        "fixed prepared pipeline alias"
    );
    int ids[3] = {-1, -1, -1};
    for (size_t i = 0; i < reserved.size(); ++i) ids[i] = reserved[i];
    reset_prepared_invalid<<<1, 256, 0, stream>>>(invalid.data_ptr<int>(), owner->h);
    prepare_fixed_score_pair<<<dim3((owner->vocab + 4095) / 4096, owner->h), 256, 0, stream>>>(
        logits.data_ptr<float>(),
        owner->input.data_ptr<float>(),
        invalid.data_ptr<int>(),
        owner->fixed.data_ptr<int64_t>(),
        owner->fixed_mask.data_ptr<bool>(),
        owner->vocab,
        ids[0],
        ids[1],
        ids[2]
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
  uint64_t clock = 0;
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
      << cap.links << ':' << int(plan.kernel) << ':' << plan.tiny_groups;
    return o.str();
  }
  std::shared_ptr<Workspace> acquire(
      Tensor anchor, int h, int vocab, int mask, Capacity cap, MapPlan plan
  ) {
    auto code = key(anchor, h, vocab, mask, cap, plan);
    for (auto& e : entries)
      if (e.key == code && !e.workspace->busy) {
        e.stamp = ++clock;
        return e.workspace;
      }
    auto w = std::make_shared<Workspace>();
    int64_t bytes = w->reserve(anchor, h, vocab, mask, cap, plan);
    while (entries.size() >= max_entries || retained_bytes + bytes > max_bytes) {
      auto chosen = entries.end();
      for (auto it = entries.begin(); it != entries.end(); ++it)
        if (!it->workspace->busy && (chosen == entries.end() || it->stamp < chosen->stamp))
          chosen = it;
      if (chosen == entries.end()) break;
      retained_bytes -= chosen->bytes;
      chosen->workspace->close();
      entries.erase(chosen);
    }
    if (entries.size() < max_entries && retained_bytes + bytes <= max_bytes) {
      entries.push_back({code, w, ++clock, bytes});
      retained_bytes += bytes;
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
      }
    }
    return guard;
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
      const Canvas& v, Tensor anchor, int mask, const std::vector<int64_t>& reserved
  ) {
    TORCH_CHECK(
        anchor.is_cuda() && anchor.dim() == 2 && anchor.scalar_type() == torch::kFloat32 &&
            anchor.size(0) == v.horizon && anchor.size(1) == v.vocab && mask >= 0 &&
            mask < anchor.size(1),
        "native anchor/mask geometry invalid"
    );
    c10::cuda::CUDAGuard guard(anchor.device());
    stream_gate(anchor);
    auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
    const auto& cap = v.cap;
    auto plan = MapPlan::select(v.cells, v.edges, v.groups, v.horizon);
    auto w = acquire(anchor, v.horizon, v.vocab, mask, cap, plan);
    try {
      w->begin(v.cells, v.edges, v.groups, v.classes, v.tokens, 0, stream, reserved);
      // PyTorch records the pinned allocation until the nonblocking copy
      // finishes. All device consumers are enqueued on this same stream.
      auto host = torch::empty(
          {int64_t(v.payload.size())},
          torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true)
      );
      std::memcpy(host.data_ptr(), v.payload.data(), host.nbytes());
      auto size = w->packed.numel();
      w->packed.copy_(host.narrow(0, 0, size), true);
      auto edges = host.narrow(0, size, host.numel() - size).to(anchor.device(), true);
      int blocks = v.segments ? (v.segments + 7) / 8 : (v.edges + 255) / 256;
      bind_edges<<<std::min(32768, blocks), 256, 0, stream>>>(
          edges.data_ptr<int>(),
          v.edges,
          v.segments,
          w->owned_sources.data_ptr<int>(),
          w->owned_targets.data_ptr<int>(),
          w->owned_labels.data_ptr<int>()
      );
      w->finish_bind(stream);
      return std::make_shared<LeaseOwner>(w);
    } catch (...) {
      discard(w);
      throw;
    }
  }
};

}  // namespace shortrow_detail

void bind_workspace(py::module_& m) {
  using shortrow_detail::Canvas;
  using shortrow_detail::CertificateGraph;
  using shortrow_detail::Column;
  using shortrow_detail::LeaseOwner;
  using shortrow_detail::Pool;
  py::class_<Canvas>(m, "Canvas")
      .def(py::init<
           Column<uint32_t>,
           Column<uint32_t>,
           Column<int64_t>,
           Column<int64_t>,
           uint32_t,
           uint32_t,
           uint32_t,
           uint32_t,
           uint32_t>());

  py::class_<shortrow_detail::PosteriorContext, std::shared_ptr<shortrow_detail::PosteriorContext>>(
      m, "PosteriorContext"
  )
      .def(
          py::init<std::shared_ptr<LeaseOwner>, bool>(),
          py::arg("lease"),
          py::arg("frozen_fast") = true
      )
      .def("launch_paired", &shortrow_detail::PosteriorContext::launch_paired)
      .def_readonly("values", &shortrow_detail::PosteriorContext::values)
      .def_readonly("status", &shortrow_detail::PosteriorContext::status);
  m.def("compact_edit", &shortrow_detail::compact_edit);
  using shortrow_detail::DeleteMaskContext;
  py::class_<DeleteMaskContext, std::shared_ptr<DeleteMaskContext>>(m, "DeleteMaskContext")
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
      .def(py::init<std::shared_ptr<LeaseOwner>, int>())
      .def("capture", &DingoContext::capture)
      .def_readonly("allowed", &DingoContext::allowed)
      .def_readonly("current", &DingoContext::current)
      .def_readonly("current_probability", &DingoContext::other)
      .def_readonly("posterior", &DingoContext::posterior);
  py::class_<CertificateGraph, std::shared_ptr<CertificateGraph>>(m, "CertificateGraph")
      .def(py::init<std::shared_ptr<LeaseOwner>, uintptr_t>())
      .def("check_tape", &CertificateGraph::replay_into)
      .def("run_native", &CertificateGraph::run_native)
      .def_readonly("native_packet", &CertificateGraph::native_packet)
      .def_property_readonly("verdict", [](const CertificateGraph& g) { return g.proof.verdict; });
  py::class_<LeaseOwner, std::shared_ptr<LeaseOwner>>(m, "WorkspaceLease")
      .def("stabilize_scores", &LeaseOwner::stabilize_scores)
      .def("capture_numeric", &LeaseOwner::capture_numeric)
      .def("stage_fixed", &LeaseOwner::stage_fixed)
      .def("stage_native", &LeaseOwner::stage_native)
      .def("capture_fixed_prepare", &LeaseOwner::capture_fixed_prepare)
      .def("checked_run", &LeaseOwner::checked_run)
      .def("release", &LeaseOwner::release);
  py::class_<Pool, std::shared_ptr<Pool>>(m, "WorkspacePool")
      .def(py::init<size_t, int64_t>())
      .def("delete_guard", &Pool::delete_guard)
      .def("acquire_native", &Pool::native);
}
