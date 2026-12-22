#pragma once
// Exact single-DELETE mask for native fixed-capacity InDel: omit position p,
// shift the suffix left, append one wildcard. Other current tokens are kept.
// F[p] intersects B[p+1], where B includes that trailing wildcard. This is a
// Boolean feasibility query, independent of MAP scores and backpointers.
struct DeleteMaskView {
  CertificateView graph;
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
  bad |= v.prepared[0] != 1;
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
  for (int j = v.out_offsets[src]; j < v.out_offsets[src + 1] && !hit; ++j) {
    int e = v.out_perm[j], dst = v.target[e];
    hit = delete_support(d, known, v.label[e]) &&
          (p == v.horizon ? v.terminal[dst] : bool(d.suffix[int64_t(p + 1) * v.cells + dst]));
  }
  return hit;
}
__device__ bool delete_position_protected(DeleteMaskView d, int p) {
  // Every suffix row moves after a deletion. Never move a frozen/committed row.
  for (int q = p; q < d.graph.horizon; ++q)
    if (d.kinds[q] != d.editable && d.kinds[q] != d.active) return true;
  return false;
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
  DeleteMaskView view{};
  Tensor tokens, kinds, proposals, allowed;
  std::vector<Tensor> scratch;
  Reachability query;
  ConditionalGraph graph;
  int64_t bytes = 0;
  DeleteMaskContext(std::shared_ptr<LeaseOwner> lease, int64_t editable, int64_t active)
      : owner(lease->owner) {
    lease->check();
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    TORCH_CHECK(
        w.h <= 128 && w.prepared_reserved.size() == 3,
        "DELETE mask requires native InDel IDs and H<=128"
    );
    auto alloc = [&](int64_t n, torch::ScalarType dtype) {
      scratch.push_back(w.empty({n}, dtype));
      bytes += scratch.back().nbytes();
      return scratch.back();
    };
    tokens = alloc(w.h, torch::kInt64);
    kinds = alloc(w.h, torch::kInt64);
    proposals = alloc(w.h, torch::kInt64);
    allowed = alloc(w.h, torch::kBool);
    view.graph = w.certificate();
    view.graph.mask = w.prepared_reserved[0];
    view.tokens = tokens.data_ptr<int64_t>();
    view.kinds = kinds.data_ptr<int64_t>();
    view.proposals = proposals.data_ptr<int64_t>();
    view.known = alloc(w.h, torch::kInt32).data_ptr<int>();
    view.invalid = alloc(1, torch::kInt32).data_ptr<int>();
    view.representative = alloc(w.h, torch::kInt32).data_ptr<int>();
    view.allowed = allowed.data_ptr<bool>();
    view.editable = editable;
    view.active = active;
    bool small = w.c <= 128 && w.a <= 4096;
    const char* dedup = std::getenv("DCONSTRAIN_DELETE_DEDUP");
    view.deduplicate = !small && (!dedup || std::strcmp(dedup, "0"));
    if (small) {
      view.prefix = alloc(int64_t(w.h + 1) * w.c, torch::kUInt8).data_ptr<uint8_t>();
      view.suffix = alloc(int64_t(w.h + 1) * w.c, torch::kUInt8).data_ptr<uint8_t>();
    }
    auto root = graph.start();
    auto needed = root.condition();
    void* stage[] = {&view, &needed};
    root.add((void*)delete_classify, 1, 128, stage);
    auto body = root.branch(needed);
    if (small) {
      void* args[] = {&view};
      body.add((void*)delete_small, 1, 128, args);
    } else {
      query.prepare(w, true);
      query.view.mask = view.graph.mask;
      for (int p = 0; p < w.h; ++p) {
        auto requested = body.condition();
        void* test[] = {&view, &p, &requested};
        body.add((void*)delete_query_needed, 1, 1, test);
        auto trial = body.branch(requested);
        void* prepare[] = {&view, &query.view, &p};
        trial.add((void*)delete_query_prepare, 1, 128, prepare);
        query.append(trial, 0);
        const int* verdict = query.view.verdict;
        void* publish[] = {&view, &verdict, &p};
        trial.add((void*)delete_query_publish, 1, 1, publish);
      }
    }
    graph.compile();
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
    w.certificate();
    tokens.copy_(current);
    kinds.copy_(slot_kinds);
    if (requested)
      proposals.copy_(*requested);
    else
      proposals.fill_(w.prepared_reserved[1]);
    graph.launch(stream);
    return allowed;
  }
  int64_t storage_bytes() const { return bytes + query.bytes; }
};
