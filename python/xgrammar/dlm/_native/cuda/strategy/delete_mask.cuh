#pragma once
// Exact single-DELETE mask for native fixed-capacity InDel: omit position p,
// shift the suffix left, append one wildcard. Other current tokens are kept.
// F[p] intersects B[p+1], where B includes that trailing wildcard. This is a
// Boolean feasibility query, independent of MAP scores and backpointers.
struct DeleteMaskView {
  CertificateView graph;
  const int *out_offsets, *out_permutation, *targets;
  const int64_t *tokens, *kinds, *proposals;
  int *known, *invalid, *representative;
  uint8_t *prefix, *suffix;
  bool* allowed;
  int64_t editable, active;
  bool deduplicate;
};
__global__ void delete_classify(DeleteMaskView d, cudaGraphConditionalHandle needed) {
  int p = threadIdx.x;
  auto v = d.graph;
  bool bad = false;
  if (p < v.horizon) {
    int64_t t = d.tokens[p];
    bool hole = d.kinds[p] == d.active;
    bad = t < 0 || t >= v.vocab || t == v.meta[6] && t != v.mask || t == v.meta[7] && t != v.mask ||
          t == v.meta[8] && t != v.mask || hole != (t == v.mask);
    int cl = bad ? -2 : hole ? -1 : v.lookup[t];
    d.known[p] = cl < 0 && !hole ? -2 : cl;
    d.allowed[p] = d.proposals[p] != v.meta[7];
    // Removing any one element of an identical token/kind run produces the
    // same constrained sequence. Use its first REQUESTED position; an earlier
    // unrequested row has no feasibility result to reuse. Equal kinds retain
    // the suffix-protection rule, including a frozen row inside a token run.
    int first = p;
    if (d.deduplicate && d.proposals[p] == v.meta[7])
      for (int q = p - 1; q >= 0 && d.tokens[q] == t && d.kinds[q] == d.kinds[p]; --q)
        if (d.proposals[q] == v.meta[7]) first = q;
    d.representative[p] = first;
  }
  bad |= v.prepared[0] != 1 || v.ambiguous[0] != 0;
  int invalid = __syncthreads_or(bad);
  int any = __syncthreads_or(p < v.horizon && d.proposals[p] == v.meta[7]);
  if (!p) {
    d.invalid[0] = invalid;
    cudaGraphSetConditional(needed, any);
  }
}
__device__ bool delete_support(DeleteMaskView d, int known, int group) {
  return known >= -1 && certificate_edge(d.graph, known, group);
}
__device__ bool delete_prefix_cell(DeleteMaskView d, int p, int dst) {
  auto v = d.graph;
  bool hit = false;
  for (int j = v.offsets[dst]; j < v.offsets[dst + 1] && !hit; ++j) {
    int e = v.permutation[j];
    hit = d.prefix[int64_t(p) * v.cells + v.source[e]] && delete_support(d, d.known[p], v.label[e]);
  }
  return hit;
}
__device__ bool delete_suffix_cell(DeleteMaskView d, int p, int src) {
  auto v = d.graph;
  bool hit = false;
  int known = p == v.horizon ? -1 : d.known[p];
  for (int j = d.out_offsets[src]; j < d.out_offsets[src + 1] && !hit; ++j) {
    int e = d.out_permutation[j], dst = d.targets[e];
    hit = delete_support(d, known, v.label[e]) &&
          (p == v.horizon ? v.terminal[dst] : bool(d.suffix[int64_t(p + 1) * v.cells + dst]));
  }
  return hit;
}
__global__ void delete_initialize(DeleteMaskView d) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  auto v = d.graph;
  if (s >= v.meta[1]) return;
  d.prefix[s] = s == v.meta[0];
  d.suffix[int64_t(v.horizon) * v.cells + s] = delete_suffix_cell(d, v.horizon, s);
}
template <bool Backward>
__global__ void delete_layer(DeleteMaskView d, int p) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  auto v = d.graph;
  if (s >= v.meta[1]) return;
  if constexpr (Backward)
    d.suffix[int64_t(p) * v.cells + s] = delete_suffix_cell(d, p, s);
  else
    d.prefix[int64_t(p + 1) * v.cells + s] = delete_prefix_cell(d, p, s);
}
__device__ bool delete_position_protected(DeleteMaskView d, int p) {
  // Every suffix row moves after a deletion. Never move a frozen/committed row.
  for (int q = p; q < d.graph.horizon; ++q)
    if (d.kinds[q] != d.editable && d.kinds[q] != d.active) return true;
  return false;
}
__global__ void delete_intersection(DeleteMaskView d) {
  int p = blockIdx.x;
  auto v = d.graph;
  bool hit = false;
  if (!d.invalid[0] && !delete_position_protected(d, p))
    for (int s = threadIdx.x; s < v.meta[1]; s += blockDim.x)
      hit |= d.prefix[int64_t(p) * v.cells + s] && d.suffix[int64_t(p + 1) * v.cells + s];
  int pass = __syncthreads_or(hit);
  if (!threadIdx.x) d.allowed[p] = pass;
}
__global__ void delete_small(DeleteMaskView d) {
  auto v = d.graph;
  int s = threadIdx.x;
  if (s < v.meta[1]) {
    d.prefix[s] = s == v.meta[0];
    d.suffix[int64_t(v.horizon) * v.cells + s] = delete_suffix_cell(d, v.horizon, s);
  }
  __syncthreads();
  for (int p = 0; p < v.horizon; ++p) {
    if (s < v.meta[1]) d.prefix[int64_t(p + 1) * v.cells + s] = delete_prefix_cell(d, p, s);
    __syncthreads();
  }
  for (int p = v.horizon - 1; p >= 0; --p) {
    if (s < v.meta[1]) d.suffix[int64_t(p) * v.cells + s] = delete_suffix_cell(d, p, s);
    __syncthreads();
  }
  for (int p = 0; p < v.horizon; ++p) {
    bool hit = s < v.meta[1] && d.prefix[int64_t(p) * v.cells + s] &&
               d.suffix[int64_t(p + 1) * v.cells + s];
    int pass = __syncthreads_or(hit);
    if (!s)
      d.allowed[p] = d.proposals[p] != v.meta[7] ||
                     (pass && !d.invalid[0] && !delete_position_protected(d, p));
  }
}
// Large graphs reuse the maintained edge-balanced Boolean propagation rather
// than scanning a high-degree outgoing row serially. No scores or BP needed.
__global__ void delete_query_prepare(DeleteMaskView d, CertificateView v, int deleted) {
  int p = threadIdx.x;
  bool protected_row = delete_position_protected(d, deleted);
  if (p < v.horizon) {
    int known = p == v.horizon - 1 ? -1 : d.known[p < deleted ? p : p + 1];
    v.known[p] = known;
    v.tile_invalid[p] = d.invalid[0] || protected_row || known < -1;
  }
  if (!p) v.round_eligible[0] = 0;
}
__global__ void delete_query_publish(DeleteMaskView d, const int* verdict, int p) {
  if (!threadIdx.x) d.allowed[p] = verdict[0] != 0;
}
__global__ void delete_query_needed(DeleteMaskView d, int p, cudaGraphConditionalHandle handle) {
  if (!threadIdx.x) {
    bool requested = d.proposals[p] == d.graph.meta[7];
    int first = d.representative[p];
    // Query nodes run in position order. The representative's conditional
    // child (including publication) is complete before this gate executes.
    if (requested && first < p) d.allowed[p] = d.allowed[first];
    cudaGraphSetConditional(handle, requested && first == p);
  }
}
class DeleteMaskContext {
 public:
  std::shared_ptr<Workspace> owner;
  uint64_t bound_epoch = 0;
  DeleteMaskView view{};
  Tensor tokens, kinds, proposals, known, invalid, representative, prefix, suffix, allowed,
      legal_classes, legal_groups;
  Tensor out_offsets, out_permutation, out_columns, out_temp;
  Tensor query_known, query_bad, query_control, query_verdict, query_eligible, query_frontiers,
      query_tiles, query_prefix_resume, query_frontier_ids;
  CertificateView query{};
  bool small = false, sparse_prefix = false;
  int blocks = 1;
  cudaGraph_t graph = nullptr, target_graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaGraphNode_t tail = nullptr;
  uint64_t replays = 0, binds = 0;
  DeleteMaskContext(std::shared_ptr<LeaseOwner> lease, int64_t editable, int64_t active)
      : owner(lease->owner) {
    lease->check();
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    TORCH_CHECK(
        w.h <= 128 && w.prepared_reserved.size() == 3,
        "DELETE mask requires current token classes, native InDel IDs and H<=128"
    );
    auto ints = w.input.options().dtype(torch::kInt32), bytes = ints.dtype(torch::kUInt8);
    tokens = torch::empty({w.h}, ints.dtype(torch::kInt64));
    kinds = torch::empty_like(tokens);
    proposals = torch::empty_like(tokens);
    known = torch::empty({w.h}, ints);
    invalid = torch::empty({1}, ints);
    representative = torch::empty_like(known);
    small = w.c <= 128 && w.a <= 4096;
    const char* prefix_setting = std::getenv("DCONSTRAIN_DELETE_SPARSE_PREFIX");
    sparse_prefix =
        !small && w.edge_mode() && (!prefix_setting || std::string(prefix_setting) != "0");
    const char* dedup = std::getenv("DCONSTRAIN_DELETE_DEDUP");
    view.deduplicate = !small && (!dedup || std::string(dedup) != "0");
    prefix = torch::empty({small ? w.h + 1 : 0, w.c}, bytes);
    suffix = torch::empty_like(prefix);
    allowed = torch::empty({w.h}, ints.dtype(torch::kBool));
    legal_classes = torch::empty({w.k}, ints);
    legal_groups = torch::empty({w.g}, ints);
    if (small)
      w.reserve_csr(w.a, w.c, out_offsets, out_permutation, out_columns, out_temp);
    else if (sparse_prefix) {
      // Only the source CSR survives a bind. Reuse the owner's sorting scratch
      // on its bound stream, after the incoming CSR has finished using it.
      out_offsets = torch::empty({int64_t(w.c) + 1}, ints);
      out_permutation = torch::empty({w.a}, ints);
    }
    auto& v = view.graph;
    v.meta = w.meta.data_ptr<int>();
    v.prepared = w.prepared.data_ptr<int>();
    v.offsets = w.offsets.data_ptr<int>();
    v.permutation = w.permutation.data_ptr<int>();
    v.source = w.sources;
    v.label = w.labels;
    v.terminal = w.terminal;
    v.cells = w.c;
    v.horizon = w.h;
    v.vocab = w.vocab;
    v.mask = w.prepared_reserved[0];
    v.row_bytes = w.row_bytes;
    {
      v.lookup = w.token_class.data_ptr<int>();
      v.ambiguous = w.frozen_safe.data_ptr<int>();
      v.rows = w.rows;
      v.predicates = w.predicates;
      v.class_offsets = w.classes_offsets.data_ptr<int>();
      v.class_permutation = w.classes_perm.data_ptr<int>();
      v.token_ids = w.owned_tokens.data_ptr<int>();
    }
    v.class_legal = legal_classes.data_ptr<int>();
    v.group_legal = legal_groups.data_ptr<int>();
    if (small) {
      view.out_offsets = out_offsets.data_ptr<int>();
      view.out_permutation = out_permutation.data_ptr<int>();
    }
    view.targets = w.owned_targets.data_ptr<int>();
    view.tokens = tokens.data_ptr<int64_t>();
    view.kinds = kinds.data_ptr<int64_t>();
    view.proposals = proposals.data_ptr<int64_t>();
    view.known = known.data_ptr<int>();
    view.invalid = invalid.data_ptr<int>();
    view.representative = representative.data_ptr<int>();
    view.prefix = prefix.data_ptr<uint8_t>();
    view.suffix = suffix.data_ptr<uint8_t>();
    view.allowed = allowed.data_ptr<bool>();
    view.editable = editable;
    view.active = active;
    try {
      C10_CUDA_CHECK(cudaGraphCreate(&graph, 0));
      target_graph = graph;
      cudaGraphConditionalHandle needed;
      C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(&needed, graph, 0, 0));
      void* stage_args[] = {&view, &needed};
      append((void*)delete_classify, 1, 128, stage_args);
      target_graph = branch(needed);
      tail = nullptr;
      if (small)
        add((void*)delete_small, 1, 128);
      else {
        query = view.graph;
        query.tiles = 1;
        query_known = torch::empty({w.h}, ints);
        query_bad = torch::empty({w.h}, ints);
        query_control = torch::empty({2}, ints.dtype(torch::kInt64));
        query_verdict = torch::empty({1}, ints);
        query_eligible = torch::empty({1}, ints);
        query_frontiers = torch::empty({2, w.c}, bytes);
        query.known = query_known.data_ptr<int>();
        query.tile_invalid = query_bad.data_ptr<int>();
        query.control = query_control.data_ptr<int64_t>();
        query.verdict = query_verdict.data_ptr<int>();
        query.round_eligible = query_eligible.data_ptr<int>();
        query.frontiers = query_frontiers.data_ptr<uint8_t>();
        void* kernel = (void*)certificate_fused_multi_warp<8>;
        if (w.edge_mode()) {
          query_tiles = torch::empty({w.job_capacity}, bytes);
          query.jobs_meta = w.job_meta.data_ptr<int>();
          query.job_offsets = w.job_offsets.data_ptr<int>();
          query.job_targets = w.job_targets.data_ptr<int>();
          query.job_begins = w.job_begins.data_ptr<int>();
          query.job_ends = w.job_ends.data_ptr<int>();
          query.heavy_rows = w.job_heavy_rows.data_ptr<int>();
          query.tile_reachable = query_tiles.data_ptr<uint8_t>();
          kernel = (void*)certificate_fused_segmented<false, false, false>;
          if (sparse_prefix) {
            query_prefix_resume = torch::empty({2}, ints);
            query_frontier_ids = torch::empty({CertificateFrontierCapacity}, ints);
            query.prefix_resume = query_prefix_resume.data_ptr<int>();
            query.frontier_ids = query_frontier_ids.data_ptr<int>();
            query.out_offsets = out_offsets.data_ptr<int>();
            query.out_perm = out_permutation.data_ptr<int>();
            query.target = w.owned_targets.data_ptr<int>();
            // The maintained prefix kernel resumes the dense recurrence from
            // the last complete frontier if its bounded sparse set overflows.
            kernel = (void*)certificate_fused_segmented<false, false, true>;
          }
        }
        int shared_bytes = sparse_prefix ? CertificateFrontierSharedBytes : 0;
        int active = 0;
        C10_CUDA_CHECK(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 256, shared_bytes)
        );
        auto props = at::cuda::getDeviceProperties(w.input.get_device());
        blocks = std::max(
            1,
            std::min(
                {256,
                 w.edge_mode() ? (w.job_capacity + 31) / 32 : (w.c + 31) / 32,
                 2 * props->multiProcessorCount,
                 active * props->multiProcessorCount}
            )
        );
        for (int p = 0; p < w.h; ++p) {
          cudaGraph_t parent = target_graph;
          cudaGraphConditionalHandle requested;
          C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(&requested, parent, 0, 0));
          void* requested_args[] = {&view, &p, &requested};
          append((void*)delete_query_needed, 1, 1, requested_args);
          target_graph = branch(requested);
          cudaGraphNode_t parent_tail = tail;
          tail = nullptr;
          void* prepare_args[] = {&view, &query, &p};
          append((void*)delete_query_prepare, 1, 128, prepare_args);
          cudaGraphConditionalHandle no_branch = 0;
          void* dp_args[] = {&query, &no_branch};
          append(kernel, blocks, 256, dp_args, true, shared_bytes);
          const int* verdict = query.verdict;
          void* publish_args[] = {&view, &verdict, &p};
          append((void*)delete_query_publish, 1, 1, publish_args);
          target_graph = parent;
          tail = parent_tail;
        }
      }
      C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable, graph, 0));
    } catch (...) {
      if (executable) cudaGraphExecDestroy(executable);
      if (graph) cudaGraphDestroy(graph);
      throw;
    }
  }
  void add(void* fn, int blocks, int threads, int* p = nullptr) {
    void* args[] = {&view, p};
    append(fn, blocks, threads, args);
  }
  cudaGraph_t branch(cudaGraphConditionalHandle handle) {
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeIf;
    params.conditional.size = 1;
    cudaGraphNode_t node;
    C10_CUDA_CHECK(
        add_graph_node(&node, target_graph, tail ? &tail : nullptr, tail ? 1 : 0, &params)
    );
    tail = node;
    return params.conditional.phGraph_out[0];
  }
  void append(
      void* fn, int blocks, int threads, void** args, bool cooperative = false, int shared_bytes = 0
  ) {
    cudaKernelNodeParams params{};
    params.func = fn;
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(threads);
    params.kernelParams = args;
    params.sharedMemBytes = shared_bytes;
    cudaGraphNode_t node;
    C10_CUDA_CHECK(
        cudaGraphAddKernelNode(&node, target_graph, tail ? &tail : nullptr, tail ? 1 : 0, &params)
    );
    tail = node;
    if (cooperative) {
      cudaKernelNodeAttrValue attr{};
      attr.cooperative = 1;
      C10_CUDA_CHECK(
          cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeCooperative, &attr)
      );
    }
  }
  ~DeleteMaskContext() {
    try {
      c10::cuda::CUDAGuard guard(owner->input.device());
      if (executable) cudaGraphExecDestroy(executable);
      if (graph) cudaGraphDestroy(graph);
    } catch (...) {
    }
  }
  Tensor run(
      std::shared_ptr<LeaseOwner> lease,
      Tensor current,
      Tensor slot_kinds,
      c10::optional<Tensor> requested = c10::nullopt
  ) {
    lease->check();
    TORCH_CHECK(lease->owner == owner, "DELETE mask owner changed");
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    TORCH_CHECK(stream == w.last_stream, "DELETE mask stream changed");
    for (const auto& t : {current, slot_kinds})
      TORCH_CHECK(
          t.device() == w.input.device() && t.scalar_type() == torch::kInt64 && t.dim() == 1 &&
              t.numel() == w.h && t.is_contiguous(),
          "DELETE mask input geometry changed"
      );
    if (requested)
      TORCH_CHECK(
          requested->device() == w.input.device() && requested->scalar_type() == torch::kInt64 &&
              requested->dim() == 1 && requested->numel() == w.h && requested->is_contiguous(),
          "DELETE candidate geometry changed"
      );
    if (bound_epoch != lease->epoch) {
      if (small)
        w.build_csr(
            w.sources,
            w.actual_a,
            w.actual_c,
            w.c,
            out_offsets,
            out_permutation,
            out_columns,
            out_temp,
            stream
        );
      else if (sparse_prefix)
        w.build_csr(
            w.sources,
            w.actual_a,
            w.actual_c,
            w.c,
            out_offsets,
            out_permutation,
            w.csr_columns,
            w.csr_temp,
            stream
        );
      {
        certificate_class_legal<<<(w.actual_k + 255) / 256, 256, 0, stream>>>(view.graph);
        certificate_group_legal<<<(w.actual_g + 255) / 256, 256, 0, stream>>>(
            view.graph,
            w.support_offset.data_ptr<int>(),
            w.support_id.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(w.support_bits.data_ptr<int>())
        );
      }
      bound_epoch = lease->epoch;
      ++binds;
    }
    tokens.copy_(current);
    kinds.copy_(slot_kinds);
    if (requested)
      proposals.copy_(*requested);
    else
      proposals.fill_(w.prepared_reserved[1]);
    C10_CUDA_CHECK(cudaGraphLaunch(executable, stream));
    ++replays;
    return allowed;
  }
  int64_t storage_bytes() const {
    int64_t bytes = 0;
    for (const auto& t :
         {tokens,
          kinds,
          proposals,
          known,
          invalid,
          representative,
          prefix,
          suffix,
          allowed,
          legal_classes,
          legal_groups,
          out_offsets,
          out_permutation,
          out_columns,
          out_temp,
          query_known,
          query_bad,
          query_control,
          query_verdict,
          query_eligible,
          query_frontiers,
          query_tiles,
          query_prefix_resume,
          query_frontier_ids})
      if (t.defined()) bytes += t.nbytes();
    return bytes;
  }
};
