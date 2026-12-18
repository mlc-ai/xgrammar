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
  float* final_score;
  int* end;
  int64_t* counters;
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
__global__ void dingo_dp(DingoView v, int p) {
  dingo_row<Width>(v, p, (blockIdx.x * blockDim.x + threadIdx.x) / Width);
}
__global__ void dingo_small_map(DingoView v) {
  // Keep the same eight-lane row reducer and prefix tie rule. Only the
  // inter-layer boundary changes to a block barrier for admitted small graphs.
  for (int p = 0; p < v.h; ++p) {
    for (int base = 0; base < v.c; base += blockDim.x / 8)
      dingo_row<8>(v, p, base + threadIdx.x / 8);
    __syncthreads();
  }
}
// Reuse MAP's bound CSR jobs and last-producer reduction. A job contains at
// most EdgeTile incoming edges; DELETE is added once, after the row is merged.
// Keep DINGO's full-prefix comparator, rather than MAP's edge-ordinal tie.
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
template <int Width>
__global__ void dingo_edge_tiles(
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
  ++v.counters[0];
  v.final_score[0] = best;
  v.end[0] = state;
  if (v.status[0] != 1 || state < 0) {
    if (v.status[0] == 1) v.status[0] = -1;
    for (int p = 0; p < v.h; ++p) v.output[p] = v.meta[6];
    return;
  }
  int deleted = 0;
  for (int p = v.h - 1; p >= 0; --p) {
    v.output[p] = v.bt[int64_t(p) * v.c + state];
    deleted += v.output[p] == v.del;
    state = v.bs[int64_t(p) * v.c + state];
  }
  v.counters[1] += deleted > 0;
  v.counters[2] += deleted;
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
__global__ void dingo_terminal_tiles(DingoView v, float* values, int* states) {
  float best = -INFINITY;
  int state = -1;
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < v.meta[1]; c += gridDim.x * blockDim.x)
    if (v.terminal[c]) {
      float score = v.costs[int64_t(v.h) * v.c + c];
      if (isfinite(score) &&
          (score > best || (score == best && dingo_prefix_less(v, v.h, c, state)))) {
        best = score;
        state = c;
      }
    }
  dingo_terminal_reduce(v, best, state);
  if (!threadIdx.x) {
    values[blockIdx.x] = best;
    states[blockIdx.x] = state;
  }
}
__global__ void dingo_terminal_merge(
    DingoView v, const float* values, const int* states, int count
) {
  int i = threadIdx.x, state = i < count ? states[i] : -1;
  float best = i < count ? values[i] : -INFINITY;
  dingo_terminal_reduce(v, best, state);
  if (!threadIdx.x) dingo_finish(v, best, state);
}
__global__ void dingo_partition_beta(PosteriorView v) {
  if (threadIdx.x) return;
  // Alpha starts at one state with log mass zero, and beta's terminal values
  // are zero. The completed backward pass already contains log Z here.
  float z = v.beta[v.meta[0]];
  v.logz[0] = z;
  if (z == -INFINITY)
    atomicCAS(v.status, 1, -1);
  else if (!isfinite(z))
    atomicExch(v.status, -3);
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
template <bool Backward, bool Prune>
__device__ __forceinline__ void dingo_sum_row(
    PosteriorView v, const float* raw, const bool* allowed, int del, int p, int cell
) {
  int lane = threadIdx.x % 8;
  if (cell >= v.c) return;
  bool active = cell < v.meta[1];
  if constexpr (Backward && Prune) active = active && v.alpha[int64_t(p) * v.c + cell] != -INFINITY;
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
template <bool Backward, bool Prune = false>
__global__ void dingo_sum_dp(
    PosteriorView v, const float* raw, const bool* allowed, int del, int p
) {
  dingo_sum_row<Backward, Prune>(
      v, raw, allowed, del, p, (blockIdx.x * blockDim.x + threadIdx.x) / 8
  );
}
template <bool Prune>
__global__ void dingo_small_sum(PosteriorView v, const float* raw, const bool* allowed, int del) {
  for (int p = 0; p < v.h; ++p) {
    for (int base = 0; base < v.c; base += blockDim.x / 8)
      dingo_sum_row<false, false>(v, raw, allowed, del, p, base + threadIdx.x / 8);
    __syncthreads();
  }
  for (int p = v.h - 1; p >= 0; --p) {
    for (int base = 0; base < v.c; base += blockDim.x / 8)
      dingo_sum_row<true, Prune>(v, raw, allowed, del, p, base + threadIdx.x / 8);
    __syncthreads();
  }
}
// Ordinary incoming edges use the existing segmented alpha implementation.
// This independent identity edge must be added once per destination, after
// the heavy-row merge, not once per incoming-edge tile.
__global__ void dingo_alpha_delete(
    PosteriorView v, const float* raw, const bool* allowed, int del, int p
) {
  int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (!allowed[p] || cell >= v.meta[1]) return;
  float value = v.alpha[int64_t(p + 1) * v.c + cell];
  float other = v.alpha[int64_t(p) * v.c + cell] + raw[int64_t(p) * v.v + del] - v.norm[p];
  float m = fmaxf(value, other);
  v.alpha[int64_t(p + 1) * v.c + cell] =
      isfinite(m) ? m + logf(expf(value - m) + expf(other - m)) : -INFINITY;
}
// The extra cells are virtual identity edges; no expanded CSR is materialized.
__global__ void dingo_query_support(PosteriorView v, const int64_t* extra, int del, int* support) {
  int g = blockIdx.x * blockDim.x + threadIdx.x, p = blockIdx.y;
  if (g >= v.g) return;
  int token = int(v.queries[p]), other = int(extra[p]);
  int a = 0, b = 0;
  if (g < v.meta[3]) {
    if (token >= 0 && token < v.v && token != del) a = posterior_membership(v, token, g);
    if (other == token)
      b = a;
    else if (other >= 0 && other < v.v && other != del)
      b = posterior_membership(v, other, g);
  }
  int64_t k = (int64_t(p) * v.g + g) * 2;
  support[k] = a;
  support[k + 1] = b;
}
template <bool Cached = false, bool Deduplicate = false>
__global__ void dingo_queries(
    PosteriorView v,
    const float* raw,
    const bool* allowed,
    int del,
    const int64_t* extra,
    int tiles,
    float* partial,
    const int* support
) {
  int p = blockIdx.y, tile = blockIdx.x, A = v.meta[2], N = A + v.meta[1];
  int begin = tile * PosteriorQueryTile, end = min(N, begin + PosteriorQueryTile);
  int tokens[2] = {int(v.queries[p]), int(extra[p])};
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float maximum;
  float m = -INFINITY, den = 0, num[2] = {0, 0};
  for (int e = begin + threadIdx.x; e < end; e += 256) {
    bool eps = e >= A;
    int s = eps ? e - A : v.src[e], t = eps ? s : v.dst[e];
    float weight = eps ? (allowed[p] ? raw[int64_t(p) * v.v + del] - v.norm[p] : -INFINITY)
                       : v.group_mass[int64_t(p) * v.g + v.label[e]];
    m = fmaxf(m, v.alpha[int64_t(p) * v.c + s] + v.beta[int64_t(p + 1) * v.c + t] + weight);
  }
  float r = Reduce(temp).Reduce(m, ScoreMaximum{});
  if (!threadIdx.x) maximum = r;
  __syncthreads();
  if (isfinite(maximum))
    for (int e = begin + threadIdx.x; e < end; e += 256) {
      bool eps = e >= A;
      int s = eps ? e - A : v.src[e], t = eps ? s : v.dst[e], g = eps ? 0 : v.label[e];
      float weight = eps ? (allowed[p] ? raw[int64_t(p) * v.v + del] - v.norm[p] : -INFINITY)
                         : v.group_mass[int64_t(p) * v.g + g];
      float base = v.alpha[int64_t(p) * v.c + s] + v.beta[int64_t(p + 1) * v.c + t] + weight;
      if (!isfinite(base)) continue;
      float mass = expf(base - maximum);
      den += mass;
// Fixed trip count keeps the two accumulators scalar in generated code.
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        if constexpr (Deduplicate) {
          if (q == 1 && tokens[0] == tokens[1]) continue;
        }
        int token = tokens[q];
        if (eps) {
          if (token == del) num[q] += mass;
        } else if (token >= 0 && token < v.v && token != del) {
          int count =
              Cached ? support[(int64_t(p) * v.g + g) * 2 + q] : posterior_membership(v, token, g);
          if (count)
            num[q] += mass * count * expf(posterior_score(v, p, token) - v.norm[p] - weight);
        }
      }
    }
  if constexpr (Deduplicate) {
    if (tokens[0] == tokens[1]) num[1] = num[0];
  }
  int64_t offset = (int64_t(p) * tiles + tile) * 4;
  r = Reduce(temp).Sum(den);
  if (!threadIdx.x) {
    partial[offset] = maximum;
    partial[offset + 1] = r;
  }
  __syncthreads();
  r = Reduce(temp).Sum(num[0]);
  if (!threadIdx.x) partial[offset + 2] = r;
  __syncthreads();
  r = Reduce(temp).Sum(num[1]);
  if (!threadIdx.x) partial[offset + 3] = r;
}
__global__ void dingo_query_z_tiles(
    PosteriorView v,
    const float* raw,
    const bool* allowed,
    int del,
    const int64_t* extra,
    int tiles,
    float* partial,
    const int* support
) {
  int p = blockIdx.y, tile = blockIdx.x, A = v.meta[2], N = A + (allowed[p] ? v.meta[1] : 0);
  int begin = tile * PosteriorQueryTile, end = min(N, begin + PosteriorQueryTile);
  int tokens[2] = {int(v.queries[p]), int(extra[p])};
  float score[2], num[2] = {0, 0}, z = v.logz[0];
  for (int q = 0; q < 2; ++q)
    score[q] =
        tokens[q] >= 0 && tokens[q] < v.v
            ? (tokens[q] == del ? raw[int64_t(p) * v.v + del] : posterior_score(v, p, tokens[q])) -
                  v.norm[p]
            : -INFINITY;
  // Normalize by the already-computed partition. Unsupported groups do not
  // load alpha/beta or evaluate exponentials. Duplicate memberships count.
  if (isfinite(z))
    for (int e = begin + threadIdx.x; e < end; e += 256) {
      bool eps = e >= A;
      int count[2];
      if (eps) {
        count[0] = tokens[0] == del;
        count[1] = tokens[1] == del;
      } else {
        int64_t k = (int64_t(p) * v.g + v.label[e]) * 2;
        count[0] = support[k];
        count[1] = support[k + 1];
      }
      if (!count[0] && !count[1]) continue;
      int s = eps ? e - A : v.src[e], t = eps ? s : v.dst[e];
      float base = v.alpha[int64_t(p) * v.c + s] + v.beta[int64_t(p + 1) * v.c + t];
      if (!isfinite(base)) continue;
      for (int q = 0; q < 2; ++q)
        if (count[q] && isfinite(score[q])) num[q] += float(count[q]) * expf((base + score[q]) - z);
    }
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage temp;
  int64_t offset = (int64_t(p) * tiles + tile) * 4;
  float r = Reduce(temp).Sum(num[0]);
  if (!threadIdx.x) partial[offset + 2] = r;
  __syncthreads();
  r = Reduce(temp).Sum(num[1]);
  if (!threadIdx.x) partial[offset + 3] = r;
}
__global__ void dingo_query_z_merge(
    PosteriorView v, int tiles, const float* partial, float* extra_values
) {
  int p = blockIdx.x;
  float num[2] = {0, 0};
  for (int t = threadIdx.x; t < tiles; t += blockDim.x) {
    int64_t k = (int64_t(p) * tiles + t) * 4;
    num[0] += partial[k + 2];
    num[1] += partial[k + 3];
  }
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage temp;
  for (int q = 0; q < 2; ++q) {
    float value = Reduce(temp).Sum(num[q]);
    if (!threadIdx.x) {
      if (!isfinite(value) || value < 0 || value > 1.001f) atomicExch(v.status, -3);
      (q ? extra_values : v.values)[p] = fminf(1.f, fmaxf(0.f, value));
    }
    __syncthreads();
  }
}
__global__ void dingo_local_pair(
    PosteriorView v, const float* raw, int del, const int64_t* current, float* other
) {
  int p = threadIdx.x;
  if (p >= v.h) return;
  int selected = int(v.queries[p]), old = int(current[p]);
  float score = selected == del ? raw[int64_t(p) * v.v + del] : posterior_score(v, p, selected);
  v.values[p] = expf(score - v.norm[p]);
  other[p] = old >= 0 && old < v.v ? expf(posterior_score(v, p, old) - v.norm[p]) : 0.f;
  if (old < 0 || old >= v.v) atomicExch(v.status, -3);
}
__global__ void dingo_publish(const int* posterior_status, int* status) {
  if (!threadIdx.x && posterior_status[0] < 0) status[0] = posterior_status[0];
}
__global__ void dingo_stage_current(
    const int64_t* tokens, const int64_t* kinds, int64_t* current, bool* allowed, int h
) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < h) {
    current[p] = tokens[p];
    allowed[p] = kinds[p] == 1 || kinds[p] == 2;
  }
}
#include "dingo_joint.cuh"
class DingoContext {
 public:
  std::shared_ptr<Workspace> owner;
  std::shared_ptr<PosteriorContext> posterior;
  Tensor allowed, current, other, partial, counters;
  bool global, edge_dp, segmented_alpha;
  int del, query_tiles;
  uint64_t epoch;
  Tensor terminal_values, terminal_states, query_support;
  bool parallel_terminal = false, beta_partition = false, small_fused = false, prune_beta = false;
  int terminal_blocks = 0, query_mode = 0;
  bool joint_scores = false, joint_alpha = false, query_dedup = false;
  DingoContext(std::shared_ptr<LeaseOwner> lease, int delete_id, bool global_confidence)
      : owner(lease->owner), global(global_confidence), del(delete_id), epoch(lease->epoch) {
    lease->check();
    auto& w = *owner;
    TORCH_CHECK(del >= 0 && del < w.vocab, "DINGO requires grouped native CSR and a DELETE token");
    posterior = std::make_shared<PosteriorContext>(lease, false);
    const char* schedule = std::getenv("DCONSTRAIN_DINGO_EDGE_SCHEDULE");
    edge_dp = w.edge_mode() && !(schedule && std::string(schedule) == "0");
    segmented_alpha = global && edge_dp && posterior->segmented;
    auto option = [](const char* key, bool fallback = false) {
      const char* value = std::getenv(key);
      return value ? std::string(value) == "1" : fallback;
    };
    parallel_terminal = option("DCONSTRAIN_DINGO_PARALLEL_TERMINAL") && w.c >= 4096;
    beta_partition = global && option("DCONSTRAIN_DINGO_BETA_PARTITION");
    // Fusion is for short, low-edge-count graphs. A small state count alone
    // can hide a heavy incoming row and make one CTA substantially slower.
    small_fused = global && option("DCONSTRAIN_DINGO_SMALL_FUSED") && w.c <= 64 && w.a <= 4 * w.c;
    prune_beta = global && option("DCONSTRAIN_DINGO_PRUNE_BETA");
    joint_scores = global && option("DCONSTRAIN_DINGO_JOINT_SCORES");
    // When segmented alpha is disabled, keep the old edge-balanced MAP route
    // rather than silently replacing it with a different row partition.
    joint_alpha = global && !small_fused && (!edge_dp || segmented_alpha) &&
                  option("DCONSTRAIN_DINGO_JOINT_ALPHA", true);
    query_dedup = global && option("DCONSTRAIN_DINGO_QUERY_DEDUP", true);
    const char* query_setting = std::getenv("DCONSTRAIN_DINGO_QUERY_MODE");
    // Shared-Z remains an explicit numerical trial; the layer-normalized
    // query retains better FP32 accuracy on long, high-multiplicity paths.
    std::string queries = query_setting ? query_setting : "reference";
    TORCH_CHECK(
        queries == "reference" || queries == "support" || queries == "z", "unknown DINGO query mode"
    );
    if (global) query_mode = queries == "z" ? 2 : queries == "support" ? 1 : 0;
    if (parallel_terminal) {
      terminal_blocks = std::min(256, (w.c + 1023) / 1024);
      terminal_values = w.empty({terminal_blocks}, torch::kFloat32);
      terminal_states = w.empty({terminal_blocks}, torch::kInt32);
    }
    if (query_mode) query_support = w.empty({w.h, w.g, 2}, torch::kInt32);
    allowed = w.empty({w.h}, torch::kBool);
    current = w.empty({w.h}, torch::kInt64);
    other = w.empty({w.h}, torch::kFloat32);
    query_tiles = (w.a + w.c + PosteriorQueryTile - 1) / PosteriorQueryTile;
    partial = w.empty({w.h, query_tiles, 4}, torch::kFloat32);
    counters = torch::zeros({3}, w.input.options().dtype(torch::kInt64));
  }
  void bind(std::shared_ptr<LeaseOwner> lease) {
    lease->check();
    TORCH_CHECK(lease->owner == owner, "DINGO owner changed");
    posterior->bind(lease);
    epoch = lease->epoch;
  }
  void stage_current(std::shared_ptr<LeaseOwner> lease, Tensor tokens, Tensor kinds) {
    lease->check();
    auto& w = *owner;
    TORCH_CHECK(lease->owner == owner && epoch == lease->epoch, "DINGO stale BLOCK");
    for (const auto& t : {tokens, kinds})
      TORCH_CHECK(
          t.device() == w.input.device() && t.scalar_type() == torch::kInt64 && t.dim() == 1 &&
              t.numel() == w.h && t.is_contiguous(),
          "DINGO input geometry changed"
      );
    c10::cuda::CUDAGuard guard(w.input.device());
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    TORCH_CHECK(stream == w.last_stream, "DINGO input stream changed");
    dingo_stage_current<<<(w.h + 127) / 128, 128, 0, stream>>>(
        tokens.data_ptr<int64_t>(),
        kinds.data_ptr<int64_t>(),
        current.data_ptr<int64_t>(),
        allowed.data_ptr<bool>(),
        w.h
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    if (joint_scores)
      w.launch_score_inputs(stream, true);
    else
      w.launch_scores(stream, true);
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
        w.out.data_ptr<int64_t>(),
        w.final_score.data_ptr<float>(),
        w.end.data_ptr<int>(),
        counters.data_ptr<int64_t>()
    };
    auto v = posterior->view(w.input);
    v.queries = w.out.data_ptr<int64_t>();
    v.map_query = true;
    bool early = joint_scores || joint_alpha;
    auto prepare_posterior = [&](bool validate_queries) {
      posterior_initialize<<<(w.c + 255) / 256, 256, 0, stream>>>(v);
      if (validate_queries)
        posterior_norm_tiles<<<dim3(v.norm_tiles, w.h), 256, 0, stream>>>(v);
      else
        posterior_norm_tiles<false><<<dim3(v.norm_tiles, w.h), 256, 0, stream>>>(v);
      dingo_norm<<<w.h, 32, 0, stream>>>(v, raw.data_ptr<float>(), del);
      if (global) {
        if (joint_scores) {
          dingo_joint_class_tiles<<<dim3((w.tiles + 7) / 8, w.h), 256, 0, stream>>>(
              v,
              w.tile_values.data_ptr<float>(),
              w.tile_tokens.data_ptr<int>(),
              w.valid.data_ptr<int>()
          );
          dingo_joint_class_merge<<<dim3((w.k + 7) / 8, w.h), 256, 0, stream>>>(
              v,
              w.tile_values.data_ptr<float>(),
              w.tile_tokens.data_ptr<int>(),
              w.class_values.data_ptr<float>(),
              w.class_tokens.data_ptr<int>()
          );
          dingo_joint_groups<<<dim3((w.g + 7) / 8, w.h), 256, 0, stream>>>(
              v,
              w.class_values.data_ptr<float>(),
              w.class_tokens.data_ptr<int>(),
              w.group_values.data_ptr<float>(),
              w.group_tokens.data_ptr<int>()
          );
        } else {
          posterior_class_tiles<<<dim3((w.tiles + 7) / 8, w.h), 256, 0, stream>>>(v);
          posterior_class_merge<<<dim3((w.k + 7) / 8, w.h), 256, 0, stream>>>(v);
          posterior_groups<<<dim3((w.g + 7) / 8, w.h), 256, 0, stream>>>(v);
        }
      }
    };
    // Selected tokens only exist after MAP traceback. Validate them then;
    // the score/ID/NaN checks and exact LSE itself may run before MAP.
    if (early) prepare_posterior(false);
    if (edge_dp && !small_fused)
      C10_CUDA_CHECK(
          cudaMemsetAsync(w.job_completion.data_ptr(), 0, w.job_completion.nbytes(), stream)
      );
    if (joint_alpha) {
      for (int p = 0; p < w.h; ++p) {
        if (segmented_alpha) {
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
          dingo_joint_alpha_merge<8>
              <<<std::min(256, (w.heavy_capacity + 31) / 32), 256, 0, stream>>>(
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
    } else if (small_fused)
      dingo_small_map<<<1, 256, 0, stream>>>(d);
    else
      for (int p = 0; p < w.h; ++p) {
        if (edge_dp)
          dingo_edge_tiles<8><<<(w.job_capacity + 15) / 16, 128, 0, stream>>>(
              d,
              p,
              w.job_meta.data_ptr<int>(),
              w.job_offsets.data_ptr<int>(),
              w.job_targets.data_ptr<int>(),
              w.job_begins.data_ptr<int>(),
              w.job_ends.data_ptr<int>(),
              w.job_heavy.data_ptr<int>(),
              w.job_values.data_ptr<float>(),
              w.job_ids.data_ptr<int>(),
              w.job_completion.data_ptr<int>()
          );
        else
          dingo_dp<8><<<(w.c + 15) / 16, 128, 0, stream>>>(d, p);
      }
    if (parallel_terminal) {
      dingo_terminal_tiles<<<terminal_blocks, 256, 0, stream>>>(
          d, terminal_values.data_ptr<float>(), terminal_states.data_ptr<int>()
      );
      dingo_terminal_merge<<<1, 256, 0, stream>>>(
          d, terminal_values.data_ptr<float>(), terminal_states.data_ptr<int>(), terminal_blocks
      );
    } else
      dingo_trace<<<1, 256, 0, stream>>>(d);
    if (!early)
      prepare_posterior(true);
    else
      dingo_validate_map_queries<<<(w.h + 127) / 128, 128, 0, stream>>>(v);
    if (global) {
      if (small_fused) {
        if (prune_beta)
          dingo_small_sum<true>
              <<<1, 256, 0, stream>>>(v, raw.data_ptr<float>(), allowed.data_ptr<bool>(), del);
        else
          dingo_small_sum<false>
              <<<1, 256, 0, stream>>>(v, raw.data_ptr<float>(), allowed.data_ptr<bool>(), del);
      } else {
        if (!joint_alpha)
          for (int p = 0; p < w.h; ++p) {
            if (segmented_alpha) {
              posterior_alpha_tiles<8><<<(w.job_capacity + 31) / 32, 256, 0, stream>>>(
                  v,
                  p,
                  w.job_meta.data_ptr<int>(),
                  w.job_offsets.data_ptr<int>(),
                  w.job_targets.data_ptr<int>(),
                  w.job_begins.data_ptr<int>(),
                  w.job_ends.data_ptr<int>(),
                  posterior->alpha_partial.data_ptr<float>()
              );
              posterior_alpha_merge<8>
                  <<<std::min(256, (w.heavy_capacity + 31) / 32), 256, 0, stream>>>(
                      v,
                      p,
                      w.job_meta.data_ptr<int>(),
                      w.job_offsets.data_ptr<int>(),
                      w.job_heavy_rows.data_ptr<int>(),
                      posterior->alpha_partial.data_ptr<float>()
                  );
              dingo_alpha_delete<<<(w.c + 255) / 256, 256, 0, stream>>>(
                  v, raw.data_ptr<float>(), allowed.data_ptr<bool>(), del, p
              );
            } else
              dingo_sum_dp<false><<<(w.c + 31) / 32, 256, 0, stream>>>(
                  v, raw.data_ptr<float>(), allowed.data_ptr<bool>(), del, p
              );
          }
        for (int p = w.h - 1; p >= 0; --p) {
          if (prune_beta)
            dingo_sum_dp<true, true><<<(w.c + 31) / 32, 256, 0, stream>>>(
                v, raw.data_ptr<float>(), allowed.data_ptr<bool>(), del, p
            );
          else
            dingo_sum_dp<true><<<(w.c + 31) / 32, 256, 0, stream>>>(
                v, raw.data_ptr<float>(), allowed.data_ptr<bool>(), del, p
            );
        }
      }
      if (beta_partition)
        dingo_partition_beta<<<1, 1, 0, stream>>>(v);
      else
        posterior_partition<<<1, 256, 0, stream>>>(v);
      if (query_mode)
        dingo_query_support<<<dim3((w.g + 255) / 256, w.h), 256, 0, stream>>>(
            v, current.data_ptr<int64_t>(), del, query_support.data_ptr<int>()
        );
      if (query_mode == 2) {
        dingo_query_z_tiles<<<dim3(query_tiles, w.h), 256, 0, stream>>>(
            v,
            raw.data_ptr<float>(),
            allowed.data_ptr<bool>(),
            del,
            current.data_ptr<int64_t>(),
            query_tiles,
            partial.data_ptr<float>(),
            query_support.data_ptr<int>()
        );
        dingo_query_z_merge<<<w.h, 256, 0, stream>>>(
            v, query_tiles, partial.data_ptr<float>(), other.data_ptr<float>()
        );
      } else {
        if (query_mode == 1) {
          if (query_dedup)
            dingo_queries<true, true><<<dim3(query_tiles, w.h), 256, 0, stream>>>(
                v,
                raw.data_ptr<float>(),
                allowed.data_ptr<bool>(),
                del,
                current.data_ptr<int64_t>(),
                query_tiles,
                partial.data_ptr<float>(),
                query_support.data_ptr<int>()
            );
          else
            dingo_queries<true><<<dim3(query_tiles, w.h), 256, 0, stream>>>(
                v,
                raw.data_ptr<float>(),
                allowed.data_ptr<bool>(),
                del,
                current.data_ptr<int64_t>(),
                query_tiles,
                partial.data_ptr<float>(),
                query_support.data_ptr<int>()
            );
        } else {
          if (query_dedup)
            dingo_queries<false, true><<<dim3(query_tiles, w.h), 256, 0, stream>>>(
                v,
                raw.data_ptr<float>(),
                allowed.data_ptr<bool>(),
                del,
                current.data_ptr<int64_t>(),
                query_tiles,
                partial.data_ptr<float>(),
                nullptr
            );
          else
            dingo_queries<false><<<dim3(query_tiles, w.h), 256, 0, stream>>>(
                v,
                raw.data_ptr<float>(),
                allowed.data_ptr<bool>(),
                del,
                current.data_ptr<int64_t>(),
                query_tiles,
                partial.data_ptr<float>(),
                nullptr
            );
        }
        posterior_query_merge<2><<<w.h, 256, 0, stream>>>(
            v, query_tiles, partial.data_ptr<float>(), other.data_ptr<float>()
        );
      }
    } else
      dingo_local_pair<<<1, 128, 0, stream>>>(
          v, raw.data_ptr<float>(), del, current.data_ptr<int64_t>(), other.data_ptr<float>()
      );
    dingo_publish<<<1, 1, 0, stream>>>(v.status, w.valid.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w.out;
  }
};
