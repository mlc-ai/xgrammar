#pragma once
// DINGO's DELETE is a weighted epsilon edge, not a Boolean DELETE mask.
// DELETE-only displacement has one exact quotient state: it cannot overflow
// a retained source token. Reuse the existing CSR, scores and backpointers.
struct DingoView {
  int h, c, g, v, del;
  const int *meta, *off, *perm, *src, *group;
  const bool* terminal;
  const float *groups, *raw;
  const int* group_tokens;
  const bool* allowed;
  float* costs;
  int *bs, *bt, *status;
  int64_t* output;
};
// Compare complete prefixes only on equal scores. This retains the historical
// lexicographic token tie rule without a new rank tape or per-layer sort.
__device__ bool dingo_prefix_less(DingoView v, int p, int a, int b) {
  if (a == b) return false;
  int order = 0, aa = a, bb = b;
  for (int i = p - 1; i >= 0; --i) {
    int at = v.bt[int64_t(i) * v.c + aa], bt = v.bt[int64_t(i) * v.c + bb];
    if (at != bt) order = at < bt ? -1 : 1;
    aa = v.bs[int64_t(i) * v.c + aa];
    bb = v.bs[int64_t(i) * v.c + bb];
  }
  return order ? order < 0 : a < b;
}
__device__ bool dingo_better(
    DingoView v, int p, float score, int src, int token, float best, int old_src, int old_token
) {
  if (!isfinite(score)) return false;
  if (score != best) return score > best;
  // Equal prefixes (possibly different automaton cells) compare this token
  // before the final deterministic source-cell tie.
  int order = 0, a = src, b = old_src;
  for (int i = p - 1; i >= 0 && a != b; --i) {
    int x = v.bt[int64_t(i) * v.c + a], y = v.bt[int64_t(i) * v.c + b];
    if (x != y) order = x < y ? -1 : 1;
    a = v.bs[int64_t(i) * v.c + a];
    b = v.bs[int64_t(i) * v.c + b];
  }
  return order ? order < 0 : token != old_token ? token < old_token : src < old_src;
}
template <int Width>
__device__ __forceinline__ void dingo_row(DingoView v, int p, int target) {
  int lane = threadIdx.x % Width;
  if (target >= v.meta[1]) return;
  float best = -INFINITY;
  int src = INT_MAX, token = INT_MAX;
  for (int j = v.off[target] + lane; j < v.off[target + 1]; j += Width) {
    int e = v.perm[j], s = v.src[e], g = v.group[e], t = v.group_tokens[int64_t(p) * v.g + g];
    float score = __fadd_rn(v.costs[int64_t(p) * v.c + s], v.groups[int64_t(p) * v.g + g]);
    if (dingo_better(v, p, score, s, t, best, src, token)) {
      best = score;
      src = s;
      token = t;
    }
  }
  if (!lane && v.allowed[p]) {
    float score = __fadd_rn(v.costs[int64_t(p) * v.c + target], v.raw[int64_t(p) * v.v + v.del]);
    if (dingo_better(v, p, score, target, v.del, best, src, token)) {
      best = score;
      src = target;
      token = v.del;
    }
  }
  constexpr unsigned low = 0xffffffffu >> (32 - Width);
  unsigned members = low << ((threadIdx.x % 32) / Width * Width);
  for (int d = Width / 2; d; d /= 2) {
    float value = __shfl_down_sync(members, best, d, Width);
    int s = __shfl_down_sync(members, src, d, Width),
        t = __shfl_down_sync(members, token, d, Width);
    if (lane + d < Width && dingo_better(v, p, value, s, t, best, src, token)) {
      best = value;
      src = s;
      token = t;
    }
  }
  if (!lane) {
    int64_t slot = int64_t(p) * v.c + target;
    v.costs[slot + v.c] = best;
    v.bs[slot] = isfinite(best) ? src : -1;
    v.bt[slot] = isfinite(best) ? token : -1;
  }
}
template <int Width>
__device__ void dingo_edge_best(DingoView v, int p, float& best, int& winner) {
  constexpr unsigned low = 0xffffffffu >> (32 - Width);
  unsigned members = low << ((threadIdx.x % 32) / Width * Width);
  int lane = threadIdx.x % Width;
  int src = isfinite(best) ? v.src[winner] : INT_MAX;
  int token = isfinite(best) ? v.group_tokens[int64_t(p) * v.g + v.group[winner]] : INT_MAX;
  for (int d = Width / 2; d; d /= 2) {
    float value = __shfl_down_sync(members, best, d, Width);
    int e = __shfl_down_sync(members, winner, d, Width);
    if (lane + d < Width && isfinite(value)) {
      int s = v.src[e], t = v.group_tokens[int64_t(p) * v.g + v.group[e]];
      if (dingo_better(v, p, value, s, t, best, src, token)) {
        best = value;
        winner = e;
        src = s;
        token = t;
      }
    }
  }
}
template <int Width>
__device__ __forceinline__ void dingo_edge_tile(
    DingoView v,
    int p,
    const int* jobs_meta,
    const int* offsets,
    const int* targets,
    const int* begins,
    const int* ends,
    const int* heavy_slot,
    volatile float* values,
    volatile int* ids,
    int* completion
) {
  int job = (blockIdx.x * blockDim.x + threadIdx.x) / Width, lane = threadIdx.x % Width;
  if (!jobs_meta[0]) {
    dingo_row<Width>(v, p, job);
    return;
  }
  if (job >= jobs_meta[1]) return;
  int row = targets[job], src = INT_MAX, token = INT_MAX, winner = INT_MAX;
  float best = -INFINITY;
  for (int j = begins[job] + lane; j < ends[job]; j += Width) {
    int e = v.perm[j], s = v.src[e], g = v.group[e], t = v.group_tokens[int64_t(p) * v.g + g];
    float score = __fadd_rn(v.costs[int64_t(p) * v.c + s], v.groups[int64_t(p) * v.g + g]);
    if (dingo_better(v, p, score, s, t, best, src, token)) {
      best = score;
      winner = e;
      src = s;
      token = t;
    }
  }
  dingo_edge_best<Width>(v, p, best, winner);
  int tiles = offsets[row + 1] - offsets[row], last = tiles == 1;
  if (tiles > 1) {
    if (!lane) {
      values[job] = best;
      ids[job] = winner;
      __threadfence();
      last = atomicAdd(completion + heavy_slot[row], 1) == tiles - 1;
    }
    constexpr unsigned low = 0xffffffffu >> (32 - Width);
    unsigned members = low << ((threadIdx.x % 32) / Width * Width);
    last = __shfl_sync(members, last, 0, Width);
    if (last) {
      best = -INFINITY;
      winner = src = token = INT_MAX;
      for (int j = offsets[row] + lane; j < offsets[row + 1]; j += Width) {
        float value = values[j];
        int e = ids[j];
        if (!isfinite(value)) continue;
        int s = v.src[e], t = v.group_tokens[int64_t(p) * v.g + v.group[e]];
        if (dingo_better(v, p, value, s, t, best, src, token)) {
          best = value;
          winner = e;
          src = s;
          token = t;
        }
      }
      dingo_edge_best<Width>(v, p, best, winner);
    }
  }
  if (last && !lane) {
    src = isfinite(best) ? v.src[winner] : INT_MAX;
    token = isfinite(best) ? v.group_tokens[int64_t(p) * v.g + v.group[winner]] : INT_MAX;
    if (v.allowed[p]) {
      float score = __fadd_rn(v.costs[int64_t(p) * v.c + row], v.raw[int64_t(p) * v.v + v.del]);
      if (dingo_better(v, p, score, row, v.del, best, src, token)) {
        best = score;
        src = row;
        token = v.del;
      }
    }
    int64_t slot = int64_t(p) * v.c + row;
    v.costs[slot + v.c] = best;
    v.bs[slot] = isfinite(best) ? src : -1;
    v.bt[slot] = isfinite(best) ? token : -1;
    if (tiles > 1) completion[heavy_slot[row]] = 0;
  }
}
__device__ void dingo_terminal_reduce(DingoView v, float& best, int& state) {
  __shared__ float values[256];
  __shared__ int states[256];
  values[threadIdx.x] = best;
  states[threadIdx.x] = state;
  __syncthreads();
  for (int d = 128; d; d /= 2) {
    if (threadIdx.x < d) {
      int j = threadIdx.x + d;
      if (isfinite(values[j]) && (values[j] > values[threadIdx.x] ||
                                  (values[j] == values[threadIdx.x] &&
                                   dingo_prefix_less(v, v.h, states[j], states[threadIdx.x])))) {
        values[threadIdx.x] = values[j];
        states[threadIdx.x] = states[j];
      }
    }
    __syncthreads();
  }
  best = values[0];
  state = states[0];
}
__device__ void dingo_finish(DingoView v, float best, int state) {
  if (v.status[0] != 1 || state < 0) {
    if (v.status[0] == 1) v.status[0] = -1;
    for (int p = 0; p < v.h; ++p) v.output[p] = v.meta[6];
    return;
  }
  for (int p = v.h - 1; p >= 0; --p) {
    v.output[p] = v.bt[int64_t(p) * v.c + state];
    state = v.bs[int64_t(p) * v.c + state];
  }
}
__global__ void dingo_trace(DingoView v) {
  float best = -INFINITY;
  int state = -1;
  for (int c = threadIdx.x; c < v.meta[1]; c += 256)
    if (v.terminal[c]) {
      float score = v.costs[int64_t(v.h) * v.c + c];
      if (isfinite(score) &&
          (score > best || (score == best && dingo_prefix_less(v, v.h, c, state)))) {
        best = score;
        state = c;
      }
    }
  dingo_terminal_reduce(v, best, state);
  if (!threadIdx.x) dingo_finish(v, best, state);
}
__global__ void dingo_norm(PosteriorView v, const float* raw, int del) {
  int p = blockIdx.x;
  float m = raw[int64_t(p) * v.v + del], sum = 0;
  if (isnan(m) || m == INFINITY) {
    if (!threadIdx.x) atomicExch(v.status, -3);
    m = -INFINITY;
  }
  for (int t = threadIdx.x; t < v.norm_tiles; t += 32)
    m = fmaxf(m, v.norm_parts[int64_t(p) * v.norm_tiles + t]);
  m = posterior_max<32>(m);
  if (isfinite(m)) {
    for (int t = threadIdx.x; t < v.norm_tiles; t += 32)
      sum += expf(v.norm_parts[int64_t(p) * v.norm_tiles + t] - m);
    if (!threadIdx.x) sum += expf(raw[int64_t(p) * v.v + del] - m);
  }
  sum = posterior_sum<32>(sum);
  if (!threadIdx.x) {
    v.norm[p] = sum > 0 ? m + logf(sum) : 0;
    if (!(sum > 0)) atomicCAS(v.status, 1, -1);
  }
}
template <bool Backward>
__device__ __forceinline__ void dingo_sum_row(
    PosteriorView v, const float* raw, const bool* allowed, int del, int p, int cell
) {
  int lane = threadIdx.x % 8;
  if (cell >= v.c) return;
  bool active = cell < v.meta[1];
  unsigned members = 0xffu << ((threadIdx.x % 32) / 8 * 8);
  float value = active ? posterior_row<Backward, 8>(v, p, cell, lane, members) : -INFINITY;
  if (!lane) {
    if (active && allowed[p]) {
      float other =
          (Backward ? v.beta[int64_t(p + 1) * v.c + cell] : v.alpha[int64_t(p) * v.c + cell]) +
          raw[int64_t(p) * v.v + del] - v.norm[p];
      float m = fmaxf(value, other);
      value = isfinite(m) ? m + logf(expf(value - m) + expf(other - m)) : -INFINITY;
    }
    (Backward ? v.beta + int64_t(p) * v.c : v.alpha + int64_t(p + 1) * v.c)[cell] = value;
  }
}
__global__ void dingo_beta(PosteriorView v, const float* raw, const bool* allowed, int del, int p) {
  dingo_sum_row<true>(v, raw, allowed, del, p, (blockIdx.x * blockDim.x + threadIdx.x) / 8);
}
__global__ void dingo_publish(const int* posterior_status, int* status) {
  if (!threadIdx.x && posterior_status[0] < 0) status[0] = posterior_status[0];
}
__global__ void dingo_validate_map_queries(PosteriorView v) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < v.h && v.map_status[0] == 1 && (v.queries[p] < 0 || v.queries[p] >= v.v))
    atomicExch(v.status, -3);
}
__device__ __forceinline__ void dingo_alpha_delete_row(
    PosteriorView v, const float* raw, const bool* allowed, int del, int p, int cell
) {
  if (!allowed[p] || cell >= v.meta[1]) return;
  float value = v.alpha[int64_t(p + 1) * v.c + cell];
  float other = v.alpha[int64_t(p) * v.c + cell] + raw[int64_t(p) * v.v + del] - v.norm[p];
  float m = fmaxf(value, other);
  v.alpha[int64_t(p + 1) * v.c + cell] =
      isfinite(m) ? m + logf(expf(value - m) + expf(other - m)) : -INFINITY;
}
template <int Width>
__global__ void dingo_joint_rows(DingoView d, PosteriorView v, int p) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
  dingo_row<Width>(d, p, row);
  dingo_sum_row<false>(v, d.raw, d.allowed, d.del, p, row);
}
template <int Width>
__global__ void dingo_joint_tiles(
    DingoView d,
    PosteriorView v,
    int p,
    const int* jobs_meta,
    const int* offsets,
    const int* targets,
    const int* begins,
    const int* ends,
    const int* heavy_slot,
    volatile float* values,
    volatile int* ids,
    int* completion,
    float* partial
) {
  // MAP's tile winner and alpha's log mass use the same CSR job/row mapping.
  // Their tapes are independent; the next layer begins after this graph node.
  dingo_edge_tile<Width>(
      d, p, jobs_meta, offsets, targets, begins, ends, heavy_slot, values, ids, completion
  );
  posterior_alpha_tile<Width>(v, p, jobs_meta, offsets, targets, begins, ends, partial);
  int job = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
  if (job < jobs_meta[1] && threadIdx.x % Width == 0) {
    int row = targets[job];
    if (offsets[row + 1] - offsets[row] == 1)
      dingo_alpha_delete_row(v, d.raw, d.allowed, d.del, p, row);
  }
}
template <int Width>
__global__ void dingo_joint_alpha_merge(
    PosteriorView v,
    const float* raw,
    const bool* allowed,
    int del,
    int p,
    const int* jobs_meta,
    const int* offsets,
    const int* heavy_rows,
    const float* partial
) {
  int stride = gridDim.x * blockDim.x / Width;
  for (int slot = (blockIdx.x * blockDim.x + threadIdx.x) / Width; slot < jobs_meta[0];
       slot += stride) {
    int row = heavy_rows[slot];
    posterior_alpha_merge_row<Width>(v, p, row, offsets, partial);
    if (threadIdx.x % Width == 0) dingo_alpha_delete_row(v, raw, allowed, del, p, row);
  }
}

class DingoContext {
 public:
  std::shared_ptr<Workspace> owner;
  std::shared_ptr<PosteriorContext> posterior;
  Tensor allowed, current, other;
  bool segmented;
  int del;
  uint64_t epoch;
  DingoContext(std::shared_ptr<LeaseOwner> lease, int delete_id)
      : owner(lease->owner), del(delete_id), epoch(lease->epoch) {
    lease->check();
    auto& w = *owner;
    TORCH_CHECK(del >= 0 && del < w.vocab, "invalid DELETE token");
    posterior = std::make_shared<PosteriorContext>(lease, false);
    const char* schedule = std::getenv("DCONSTRAIN_DINGO_EDGE_SCHEDULE");
    segmented = posterior->segmented && !(schedule && std::string(schedule) == "0");
    allowed = w.empty({w.h}, torch::kBool);
    current = w.empty({w.h}, torch::kInt64);
    other = w.empty({w.h}, torch::kFloat32);
  }
  Tensor capture(std::shared_ptr<LeaseOwner> lease, Tensor raw) {
    lease->check();
    auto& w = *owner;
    TORCH_CHECK(lease->owner == owner && epoch == lease->epoch, "DINGO stale BLOCK");
    TORCH_CHECK(
        raw.device() == w.input.device() && raw.scalar_type() == torch::kFloat32 &&
            raw.is_contiguous() && raw.sizes() == w.input.sizes(),
        "DINGO raw score geometry changed"
    );
    c10::cuda::CUDAGuard guard(w.input.device());
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    cudaStreamCaptureStatus state;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &state));
    TORCH_CHECK(
        state == cudaStreamCaptureStatusActive && lease->capture_pending &&
            stream == lease->preparation_stream,
        "DINGO lost preparation receipt"
    );
    w.launch_scores(stream, false);
    lease->capture_pending = false;
    DingoView d{
        w.h,
        w.c,
        w.g,
        w.vocab,
        del,
        w.meta.data_ptr<int>(),
        w.offsets.data_ptr<int>(),
        w.permutation.data_ptr<int>(),
        w.sources,
        w.labels,
        w.terminal,
        w.group_values.data_ptr<float>(),
        raw.data_ptr<float>(),
        w.group_tokens.data_ptr<int>(),
        allowed.data_ptr<bool>(),
        w.costs.data_ptr<float>(),
        w.bs.data_ptr<int>(),
        w.bt.data_ptr<int>(),
        w.valid.data_ptr<int>(),
        w.out.data_ptr<int64_t>()
    };
    auto v = posterior->view(w.input);
    // The MAP trace does not exist yet. Validate it after the joint forward pass.
    posterior_initialize<<<(w.c + 255) / 256, 256, 0, stream>>>(v);
    posterior_norm_tiles<false><<<dim3(v.norm_tiles, w.h), 256, 0, stream>>>(v);
    dingo_norm<<<w.h, 32, 0, stream>>>(v, d.raw, del);
    posterior->aggregate(v, stream);
    if (segmented) {
      C10_CUDA_CHECK(
          cudaMemsetAsync(w.job_completion.data_ptr(), 0, w.job_completion.nbytes(), stream)
      );
    }
    for (int p = 0; p < w.h; ++p) {
      if (segmented) {
        dingo_joint_tiles<8><<<(w.job_capacity + 15) / 16, 128, 0, stream>>>(
            d,
            v,
            p,
            w.job_meta.data_ptr<int>(),
            w.job_offsets.data_ptr<int>(),
            w.job_targets.data_ptr<int>(),
            w.job_begins.data_ptr<int>(),
            w.job_ends.data_ptr<int>(),
            w.job_heavy.data_ptr<int>(),
            w.job_values.data_ptr<float>(),
            w.job_ids.data_ptr<int>(),
            w.job_completion.data_ptr<int>(),
            posterior->alpha_partial.data_ptr<float>()
        );
        dingo_joint_alpha_merge<8><<<std::min(256, (w.heavy_capacity + 31) / 32), 256, 0, stream>>>(
            v,
            raw.data_ptr<float>(),
            allowed.data_ptr<bool>(),
            del,
            p,
            w.job_meta.data_ptr<int>(),
            w.job_offsets.data_ptr<int>(),
            w.job_heavy_rows.data_ptr<int>(),
            posterior->alpha_partial.data_ptr<float>()
        );
      } else
        dingo_joint_rows<8><<<(w.c + 15) / 16, 128, 0, stream>>>(d, v, p);
    }
    dingo_trace<<<1, 256, 0, stream>>>(d);
    dingo_validate_map_queries<<<(w.h + 127) / 128, 128, 0, stream>>>(v);
    for (int p = w.h - 1; p >= 0; --p)
      dingo_beta<<<(w.c + 31) / 32, 256, 0, stream>>>(v, d.raw, d.allowed, del, p);
    posterior_partition<<<1, 256, 0, stream>>>(v);
    posterior->dispatch_queries<true>(v, stream, current, other, d.raw, d.allowed, del);
    dingo_publish<<<1, 1, 0, stream>>>(v.status, w.valid.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w.out;
  }
};
