#pragma once
#include <cstdlib>
// Optional sum-product operator over the SAME bound MAP workspace. Log-domain
// FP32 avoids probability-product underflow on long canvases. Original edge
// occurrences (including duplicates) and the owner's terminal set are retained.
struct PosteriorView {
  int h, c, a, g, k, v, tiles, norm_tiles, row_bytes;
  const int *meta, *src, *dst, *label, *target_off, *target_perm, *source_off, *source_perm;
  const int *tile_off, *tile_begin, *tile_end;
  const int *lookup, *support_off, *support_id;
  const int* token_ids;
  const uint32_t* support_bits;
  const uint8_t* rows;
  const bool *terminal, *fixed_mask;
  const int64_t* fixed;
  const float* input;
  const int64_t* queries;
  float *norm_parts, *norm, *tile_mass, *class_mass, *group_mass, *alpha, *beta, *values, *logz;
  int* status;
  const int* prepared;
  const int* map_status;
  bool frozen_fast;
};
__device__ float posterior_score(PosteriorView v, int p, int t) {
  if (t == v.meta[6] || t == v.meta[7] || t == v.meta[8]) return -INFINITY;
  return v.fixed_mask[p] ? (t == v.fixed[p] ? 0.f : -INFINITY) : v.input[int64_t(p) * v.v + t];
}
__device__ bool posterior_known(PosteriorView v, int p) {
  int64_t t = v.fixed[p];
  return t >= 0 && t < v.v && t != v.meta[6] && t != v.meta[7] && t != v.meta[8];
}
// An extreme score outside this position's viable paths can dominate the
// full-vocabulary normalizer. Such a constant cancels in every token marginal;
// restore it only when publishing the normalized partition scalar.
__device__ float posterior_work_norm(float norm) {
  return fabsf(norm) > CommonScoreLimit ? 0.f : norm;
}
__device__ int posterior_membership(PosteriorView v, int token, int group) {
  int cl = v.lookup[token];
  return cl >= 0 && (v.rows[int64_t(cl) * v.row_bytes + group / 8] & (1u << (group % 8)));
}
template <int Width>
__device__ float posterior_max(float x, unsigned members = 0xffffffffu) {
  for (int d = Width / 2; d; d /= 2) x = fmaxf(x, __shfl_xor_sync(members, x, d, Width));
  return x;
}
template <int Width>
__device__ float posterior_sum(float x, unsigned members = 0xffffffffu) {
  for (int d = Width / 2; d; d /= 2) x += __shfl_xor_sync(members, x, d, Width);
  return x;
}
__global__ void posterior_initialize(PosteriorView v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < v.c) {
    v.alpha[i] = i == v.meta[0] ? 0.f : -INFINITY;
    v.beta[int64_t(v.h) * v.c + i] = i < v.meta[1] && v.terminal[i] ? 0.f : -INFINITY;
  }
  if (!i) v.status[0] = v.prepared[0] == 1 ? 1 : -3;
}
// Full-vocabulary validation + tiled LSE, without an HxV probability tensor.
template <bool ValidateQueries = true>
__global__ void posterior_norm_tiles(PosteriorView v) {
  int p = blockIdx.y, tile = blockIdx.x, begin = tile * 4096, end = min(v.v, begin + 4096);
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float maximum;
  float m = -INFINITY;
  if (!threadIdx.x &&
      ((v.fixed_mask[p] && (v.fixed[p] < 0 || v.fixed[p] >= v.v)) ||
       (ValidateQueries && v.map_status[0] == 1 && (v.queries[p] < 0 || v.queries[p] >= v.v))))
    atomicExch(v.status, -3);
  if (v.frozen_fast && v.fixed_mask[p]) {
    if (!threadIdx.x)
      v.norm_parts[int64_t(p) * v.norm_tiles + tile] =
          tile == 0 && posterior_known(v, p) ? 0.f : -INFINITY;
    return;
  }
  for (int t = begin + threadIdx.x; t < end; t += 256) {
    float s = posterior_score(v, p, t);
    if (isnan(s) || s == INFINITY) atomicExch(v.status, -3);
    m = fmaxf(m, s);
  }
  float r = Reduce(temp).Reduce(m, ScoreMaximum{});
  if (!threadIdx.x) maximum = r;
  __syncthreads();
  float sum = 0;
  if (isfinite(maximum))
    for (int t = begin + threadIdx.x; t < end; t += 256)
      sum += expf(posterior_score(v, p, t) - maximum);
  r = Reduce(temp).Sum(sum);
  if (!threadIdx.x)
    v.norm_parts[int64_t(p) * v.norm_tiles + tile] = r > 0 ? maximum + logf(r) : -INFINITY;
}
__global__ void posterior_norm_merge(PosteriorView v) {
  int p = blockIdx.x;
  float m = -INFINITY, sum = 0;
  for (int t = threadIdx.x; t < v.norm_tiles; t += 32)
    m = fmaxf(m, v.norm_parts[int64_t(p) * v.norm_tiles + t]);
  m = posterior_max<32>(m);
  if (isfinite(m))
    for (int t = threadIdx.x; t < v.norm_tiles; t += 32)
      sum += expf(v.norm_parts[int64_t(p) * v.norm_tiles + t] - m);
  sum = posterior_sum<32>(sum);
  if (!threadIdx.x) {
    v.norm[p] = sum > 0 ? m + logf(sum) : 0;
    if (!(sum > 0)) atomicCAS(v.status, 1, -1);
  }
}
__global__ void posterior_class_tiles(PosteriorView v) {
  int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = blockIdx.y, lane = threadIdx.x % 32;
  if (tile >= v.tiles || (v.frozen_fast && v.fixed_mask[p])) return;
  float m = -INFINITY, sum = 0;
  for (int j = v.tile_begin[tile] + lane; j < v.tile_end[tile]; j += 32)
    m = fmaxf(m, posterior_score(v, p, v.token_ids[j]));
  m = posterior_max<32>(m);
  if (isfinite(m))
    for (int j = v.tile_begin[tile] + lane; j < v.tile_end[tile]; j += 32)
      sum += expf(posterior_score(v, p, v.token_ids[j]) - m);
  sum = posterior_sum<32>(sum);
  if (!lane) v.tile_mass[int64_t(p) * v.tiles + tile] = sum > 0 ? m + logf(sum) : -INFINITY;
}
__global__ void posterior_class_merge(PosteriorView v) {
  int cl = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = blockIdx.y, lane = threadIdx.x % 32;
  if (cl >= v.k) return;
  float m = -INFINITY, sum = 0;
  // Frozen rows are handled directly by posterior_groups.
  if (v.frozen_fast && v.fixed_mask[p]) return;
  for (int j = v.tile_off[cl] + lane; j < v.tile_off[cl + 1]; j += 32)
    m = fmaxf(m, v.tile_mass[int64_t(p) * v.tiles + j]);
  m = posterior_max<32>(m);
  if (isfinite(m))
    for (int j = v.tile_off[cl] + lane; j < v.tile_off[cl + 1]; j += 32)
      sum += expf(v.tile_mass[int64_t(p) * v.tiles + j] - m);
  sum = posterior_sum<32>(sum);
  if (!lane)
    v.class_mass[int64_t(p) * v.k + cl] =
        sum > 0 ? m + logf(sum) - posterior_work_norm(v.norm[p]) : -INFINITY;
}
__global__ void posterior_groups(PosteriorView v) {
  int g = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = blockIdx.y, lane = threadIdx.x % 32;
  if (g >= v.g) return;
  float m = -INFINITY, sum = 0;
  if (v.frozen_fast && v.fixed_mask[p]) {
    if (!lane) {
      int count =
          g < v.meta[3] && posterior_known(v, p) ? posterior_membership(v, int(v.fixed[p]), g) : 0;
      v.group_mass[int64_t(p) * v.g + g] = count ? logf(float(count)) : -INFINITY;
    }
    return;
  }
  for (int j = v.support_off[g]; j < v.support_off[g + 1]; ++j)
    if (v.support_bits[j] & (1u << lane))
      m = fmaxf(m, v.class_mass[int64_t(p) * v.k + 32 * v.support_id[j] + lane]);
  m = posterior_max<32>(m);
  if (isfinite(m))
    for (int j = v.support_off[g]; j < v.support_off[g + 1]; ++j)
      if (v.support_bits[j] & (1u << lane))
        sum += expf(v.class_mass[int64_t(p) * v.k + 32 * v.support_id[j] + lane] - m);
  sum = posterior_sum<32>(sum);
  if (!lane) v.group_mass[int64_t(p) * v.g + g] = sum > 0 ? m + logf(sum) : -INFINITY;
}
template <bool Backward, int Width>
__device__ float posterior_row(
    PosteriorView v, int p, int cell, int lane, unsigned members = 0xffffffffu
) {
  const int* off = Backward ? v.source_off : v.target_off;
  const int* perm = Backward ? v.source_perm : v.target_perm;
  const float* prev = Backward ? v.beta + int64_t(p + 1) * v.c : v.alpha + int64_t(p) * v.c;
  float m = -INFINITY, sum = 0;
  for (int j = off[cell] + lane; j < off[cell + 1]; j += Width) {
    int e = perm[j], s = Backward ? v.dst[e] : v.src[e];
    m = fmaxf(m, prev[s] + v.group_mass[int64_t(p) * v.g + v.label[e]]);
  }
  if constexpr (Width > 1) m = posterior_max<Width>(m, members);
  if (isfinite(m))
    for (int j = off[cell] + lane; j < off[cell + 1]; j += Width) {
      int e = perm[j], s = Backward ? v.dst[e] : v.src[e];
      sum += expf(prev[s] + v.group_mass[int64_t(p) * v.g + v.label[e]] - m);
    }
  if constexpr (Width > 1) sum = posterior_sum<Width>(sum, members);
  return sum > 0 ? m + logf(sum) : -INFINITY;
}
template <bool Backward, int Width>
__global__ void posterior_dp(PosteriorView v, int p) {
  int cell = (blockIdx.x * blockDim.x + threadIdx.x) / Width, lane = threadIdx.x % Width;
  if (cell >= v.c) return;
  float value = cell < v.meta[1] ? posterior_row<Backward, Width>(v, p, cell, lane) : -INFINITY;
  if (!lane) (Backward ? v.beta + int64_t(p) * v.c : v.alpha + int64_t(p + 1) * v.c)[cell] = value;
}
// Reuse MAP's incoming CSR jobs. Only long rows materialize tile masses;
// ordinary short rows publish alpha directly. Each merge has a fixed tile
// order, with no floating-point atomics or per-layer allocations.
template <int Width>
__device__ float posterior_segment_reduce(float x, bool sum) {
  constexpr unsigned low = 0xffffffffu >> (32 - Width);
  unsigned members = low << ((threadIdx.x % 32) / Width * Width);
  for (int d = Width / 2; d; d /= 2) {
    float y = __shfl_xor_sync(members, x, d, Width);
    x = sum ? x + y : fmaxf(x, y);
  }
  return x;
}
template <int Width>
__device__ __forceinline__ void posterior_alpha_tile(
    PosteriorView v,
    int p,
    const int* jobs_meta,
    const int* job_offsets,
    const int* targets,
    const int* begins,
    const int* ends,
    float* partial
) {
  int job = (blockIdx.x * blockDim.x + threadIdx.x) / Width, lane = threadIdx.x % Width;
  if (job >= jobs_meta[1]) return;
  int row = targets[job];
  float m = -INFINITY, sum = 0;
  const float* prev = v.alpha + int64_t(p) * v.c;
  for (int j = begins[job] + lane; j < ends[job]; j += Width) {
    int e = v.target_perm[j];
    m = fmaxf(m, prev[v.src[e]] + v.group_mass[int64_t(p) * v.g + v.label[e]]);
  }
  m = posterior_segment_reduce<Width>(m, false);
  if (isfinite(m))
    for (int j = begins[job] + lane; j < ends[job]; j += Width) {
      int e = v.target_perm[j];
      sum += expf(prev[v.src[e]] + v.group_mass[int64_t(p) * v.g + v.label[e]] - m);
    }
  sum = posterior_segment_reduce<Width>(sum, true);
  if (!lane) {
    float value = sum > 0 ? m + logf(sum) : -INFINITY;
    if (job_offsets[row + 1] - job_offsets[row] == 1)
      v.alpha[int64_t(p + 1) * v.c + row] = value;
    else
      partial[job] = value;
  }
}
template <int Width>
__global__ void posterior_alpha_tiles(
    PosteriorView v,
    int p,
    const int* jobs_meta,
    const int* job_offsets,
    const int* targets,
    const int* begins,
    const int* ends,
    float* partial
) {
  posterior_alpha_tile<Width>(v, p, jobs_meta, job_offsets, targets, begins, ends, partial);
}
template <int Width>
__device__ __forceinline__ void posterior_alpha_merge_row(
    PosteriorView v, int p, int row, const int* job_offsets, const float* partial
) {
  int lane = threadIdx.x % Width;
  float m = -INFINITY, sum = 0;
  for (int j = job_offsets[row] + lane; j < job_offsets[row + 1]; j += Width)
    m = fmaxf(m, partial[j]);
  m = posterior_segment_reduce<Width>(m, false);
  if (isfinite(m))
    for (int j = job_offsets[row] + lane; j < job_offsets[row + 1]; j += Width)
      sum += expf(partial[j] - m);
  sum = posterior_segment_reduce<Width>(sum, true);
  if (!lane) v.alpha[int64_t(p + 1) * v.c + row] = sum > 0 ? m + logf(sum) : -INFINITY;
}
template <int Width>
__global__ void posterior_alpha_merge(
    PosteriorView v,
    int p,
    const int* jobs_meta,
    const int* job_offsets,
    const int* heavy_rows,
    const float* partial
) {
  int lane = threadIdx.x % Width, stride = gridDim.x * blockDim.x / Width;
  for (int slot = (blockIdx.x * blockDim.x + threadIdx.x) / Width; slot < jobs_meta[0];
       slot += stride) {
    posterior_alpha_merge_row<Width>(v, p, heavy_rows[slot], job_offsets, partial);
  }
}
__global__ void posterior_small_dp(PosteriorView v) {
  // One CTA only for admitted small graphs. No inter-CTA barrier or spin loop.
  int c = threadIdx.x;
  for (int p = 0; p < v.h; ++p) {
    if (c < v.c)
      v.alpha[int64_t(p + 1) * v.c + c] =
          c < v.meta[1] ? posterior_row<false, 1>(v, p, c, 0) : -INFINITY;
    __syncthreads();
  }
  for (int p = v.h - 1; p >= 0; --p) {
    if (c < v.c)
      v.beta[int64_t(p) * v.c + c] = c < v.meta[1] ? posterior_row<true, 1>(v, p, c, 0) : -INFINITY;
    __syncthreads();
  }
}
__global__ void posterior_partition(PosteriorView v) {
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float maximum;
  float m = -INFINITY, sum = 0;
  for (int c = threadIdx.x; c < v.meta[1]; c += 256)
    if (v.terminal[c]) m = fmaxf(m, v.alpha[int64_t(v.h) * v.c + c]);
  float r = Reduce(temp).Reduce(m, ScoreMaximum{});
  if (!threadIdx.x) maximum = r;
  __syncthreads();
  if (isfinite(maximum))
    for (int c = threadIdx.x; c < v.meta[1]; c += 256)
      if (v.terminal[c]) sum += expf(v.alpha[int64_t(v.h) * v.c + c] - maximum);
  r = Reduce(temp).Sum(sum);
  if (!threadIdx.x) {
    double z = r > 0 ? maximum + logf(r) : -INFINITY;
    for (int p = 0; p < v.h; ++p)
      if (fabsf(v.norm[p]) > CommonScoreLimit) z -= double(v.norm[p]);
    v.logz[0] = float(z);
    if (!(r > 0)) atomicCAS(v.status, 1, -1);
  }
}
constexpr int PosteriorQueryTile = 4096;

__device__ void store_marginal(float numerator, float denominator, float* dst, int p, int* status) {
  float q = denominator > 0 ? numerator / denominator : 0;
  if (!isfinite(q) || q < 0 || q > 1.001f) atomicExch(status, -3);
  dst[p] = fminf(1.f, fmaxf(0.f, q));
}

// Both queried tapes traverse the same edges and have the same denominator.
// A DELETE adds one epsilon self-loop per cell, after all ordinary edges.
template <bool Weighted, bool Tiled>
__global__ void posterior_queries(
    PosteriorView v,
    const int64_t* extra,
    float* output,
    int tiles,
    float* partial,
    const float* raw,
    const bool* allowed,
    int del
) {
  int p = blockIdx.y, count = v.meta[2], size = count + (Weighted ? v.meta[1] : 0);
  int begin = blockIdx.x * PosteriorQueryTile;
  int end = Tiled ? min(size, begin + PosteriorQueryTile) : size;
  int tokens[2] = {int(v.queries[p]), int(extra[p])};
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float maximum, denominator;
  float m = -INFINITY, den = 0, num[2] = {0, 0};
  float deletion = -INFINITY;
  if constexpr (Weighted) {
    if (allowed[p]) deletion = raw[int64_t(p) * v.v + del] - v.norm[p];
  }
  for (int e = begin + threadIdx.x; e < end; e += 256) {
    bool eps = Weighted && e >= count;
    int s = eps ? e - count : v.src[e], t = eps ? s : v.dst[e];
    float weight = eps ? deletion : v.group_mass[int64_t(p) * v.g + v.label[e]];
    m = fmaxf(m, v.alpha[int64_t(p) * v.c + s] + v.beta[int64_t(p + 1) * v.c + t] + weight);
  }
  float value = Reduce(temp).Reduce(m, ScoreMaximum{});
  if (!threadIdx.x) maximum = value;
  __syncthreads();
  float scores[2];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    int token = tokens[q];
    scores[q] =
        token >= 0 && token < v.v && (!Weighted || token != del)
            ? posterior_score(v, p, token) - (Weighted ? v.norm[p] : posterior_work_norm(v.norm[p]))
            : -INFINITY;
  }
  if (isfinite(maximum)) {
    for (int e = begin + threadIdx.x; e < end; e += 256) {
      bool eps = Weighted && e >= count;
      int s = eps ? e - count : v.src[e], t = eps ? s : v.dst[e], g = eps ? 0 : v.label[e];
      float weight = eps ? deletion : v.group_mass[int64_t(p) * v.g + g];
      float base = v.alpha[int64_t(p) * v.c + s] + v.beta[int64_t(p + 1) * v.c + t] + weight;
      if (!isfinite(base)) continue;
      float mass = expf(base - maximum);
      den += mass;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        if (q == 1 && tokens[0] == tokens[1]) continue;
        if (eps) {
          if (tokens[q] == del) num[q] += mass;
        } else if (isfinite(scores[q])) {
          int n = posterior_membership(v, tokens[q], g);
          if (n) {
            float x = expf(scores[q] - weight);
            // The tiled MAP marginal reuses one rounded contribution for
            // both tapes on a tie. Do not fuse its product with the sum.
            if constexpr (Weighted)
              num[q] += mass * n * x;
            else if (Tiled && q == 0)
              num[q] += __fmul_rn(mass, n * x);
            else
              num[q] += mass * (n * x);
          }
        }
      }
    }
  }
  if (tokens[0] == tokens[1]) num[1] = num[0];
  int64_t offset = (int64_t(p) * tiles + blockIdx.x) * 4;
  value = Reduce(temp).Sum(den);
  if (!threadIdx.x) {
    if constexpr (Tiled) {
      partial[offset] = maximum;
      partial[offset + 1] = value;
    } else
      denominator = value;
  }
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    __syncthreads();
    value = Reduce(temp).Sum(num[q]);
    if (!threadIdx.x) {
      if constexpr (Tiled)
        partial[offset + 2 + q] = value;
      else
        store_marginal(value, denominator, q ? output : v.values, p, v.status);
    }
  }
}

__global__ void posterior_query_merge(
    PosteriorView v, int tiles, const float* partial, float* extra
) {
  int p = blockIdx.x;
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float maximum, denominator;
  float m = -INFINITY, den = 0, num[2] = {0, 0};
  for (int t = threadIdx.x; t < tiles; t += 256)
    m = fmaxf(m, partial[(int64_t(p) * tiles + t) * 4]);
  float value = Reduce(temp).Reduce(m, ScoreMaximum{});
  if (!threadIdx.x) maximum = value;
  __syncthreads();
  if (isfinite(maximum)) {
    for (int t = threadIdx.x; t < tiles; t += 256) {
      int64_t offset = (int64_t(p) * tiles + t) * 4;
      float x = partial[offset];
      if (!isfinite(x)) continue;
      float scale = expf(x - maximum);
      den += partial[offset + 1] * scale;
      num[0] += partial[offset + 2] * scale;
      num[1] += partial[offset + 3] * scale;
    }
  }
  value = Reduce(temp).Sum(den);
  if (!threadIdx.x) denominator = value;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    __syncthreads();
    value = Reduce(temp).Sum(num[q]);
    if (!threadIdx.x) store_marginal(value, denominator, q ? extra : v.values, p, v.status);
  }
}

__global__ void posterior_publish_joint(PosteriorView v, const int* invalid) {
  bool bad = false;
  for (int p = threadIdx.x; p < v.h; p += 256) bad |= invalid[p] != 0;
  bool any = __syncthreads_or(bad);
  if (!threadIdx.x) {
    if (any || v.map_status[0] < 0)
      v.status[0] = -3;
    else if (v.status[0] == 1 && v.map_status[0] != 1)
      v.status[0] = -1;
  }
}

class PosteriorContext {
 public:
  std::shared_ptr<Workspace> owner;
  uint64_t bound_epoch = 0;
  Tensor values, log_partition, status;
  Tensor norm_parts, norm, tile_mass, class_mass, group_mass, alpha, beta, alpha_partial,
      query_partial;
  bool small = false, frozen_fast = true, segmented = false, tiled_query = false;
  int query_tiles = 0;
  explicit PosteriorContext(std::shared_ptr<LeaseOwner> lease, bool frozen = true)
      : owner(lease->owner), frozen_fast(frozen) {
    lease->check();
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    values = w.empty({w.h}, torch::kFloat32);
    log_partition = w.empty({}, torch::kFloat32);
    status = w.empty({}, torch::kInt32);
    norm_parts = w.empty({w.h, (w.vocab + 4095) / 4096}, torch::kFloat32);
    norm = w.empty({w.h}, torch::kFloat32);
    tile_mass = w.empty({w.h, w.tiles}, torch::kFloat32);
    class_mass = w.empty({w.h, w.k}, torch::kFloat32);
    group_mass = w.empty({w.h, w.g}, torch::kFloat32);
    alpha = w.empty({int64_t(w.h) + 1, w.c}, torch::kFloat32);
    beta = w.empty({int64_t(w.h) + 1, w.c}, torch::kFloat32);
    w.certificate();
    bound_epoch = lease->epoch;
    small = w.c <= 128 && w.a <= 8192;
    const char* setting = std::getenv("DCONSTRAIN_POSTERIOR_SEGMENTED");
    segmented = w.edge_mode() && !(setting && std::string(setting) == "0");
    if (segmented) alpha_partial = w.empty({w.job_capacity}, torch::kFloat32);
    const char* query_setting = std::getenv("DCONSTRAIN_POSTERIOR_TILED_QUERY");
    // A weighted edit graph includes one DELETE self-loop for each cell.
    tiled_query =
        !frozen || (w.a >= 65536 && !(query_setting && std::string(query_setting) == "0"));
    query_tiles = (w.a + (frozen ? 0 : w.c) + PosteriorQueryTile - 1) / PosteriorQueryTile;
    if (tiled_query) query_partial = w.empty({w.h, query_tiles, 4}, torch::kFloat32);
  }
  PosteriorView view(Tensor input) {
    auto& w = *owner;
    return {
        w.h,
        w.c,
        w.a,
        w.g,
        w.k,
        w.vocab,
        w.tiles,
        (w.vocab + 4095) / 4096,
        w.row_bytes,
        w.meta.data_ptr<int>(),
        w.sources,
        w.owned_targets.data_ptr<int>(),
        w.labels,
        w.offsets.data_ptr<int>(),
        w.permutation.data_ptr<int>(),
        w.source_offsets.data_ptr<int>(),
        w.source_permutation.data_ptr<int>(),
        w.members.tile_offsets,
        w.members.begin,
        w.members.end,
        w.token_class.data_ptr<int>(),
        w.members.offsets,
        w.members.ids,
        w.token_ids,
        w.members.bits,
        w.rows,
        w.terminal,
        w.fixed_mask.data_ptr<bool>(),
        w.fixed.data_ptr<int64_t>(),
        input.data_ptr<float>(),
        w.out.data_ptr<int64_t>(),
        norm_parts.data_ptr<float>(),
        norm.data_ptr<float>(),
        tile_mass.data_ptr<float>(),
        class_mass.data_ptr<float>(),
        group_mass.data_ptr<float>(),
        alpha.data_ptr<float>(),
        beta.data_ptr<float>(),
        values.data_ptr<float>(),
        log_partition.data_ptr<float>(),
        status.data_ptr<int>(),
        w.prepared.data_ptr<int>(),
        w.valid.data_ptr<int>(),
        frozen_fast
    };
  }
  void aggregate(PosteriorView v, cudaStream_t stream) {
    posterior_class_tiles<<<dim3((v.tiles + 7) / 8, v.h), 256, 0, stream>>>(v);
    posterior_class_merge<<<dim3((v.k + 7) / 8, v.h), 256, 0, stream>>>(v);
    posterior_groups<<<dim3((v.g + 7) / 8, v.h), 256, 0, stream>>>(v);
  }
  template <bool Weighted>
  void dispatch_queries(
      PosteriorView v,
      cudaStream_t stream,
      const Tensor& extra,
      const Tensor& output,
      const float* raw = nullptr,
      const bool* allowed = nullptr,
      int del = -1
  ) {
    auto ids = extra.data_ptr<int64_t>();
    auto dst = output.data_ptr<float>();
    if (tiled_query) {
      auto scratch = query_partial.data_ptr<float>();
      posterior_queries<Weighted, true><<<dim3(query_tiles, v.h), 256, 0, stream>>>(
          v, ids, dst, query_tiles, scratch, raw, allowed, del
      );
      posterior_query_merge<<<v.h, 256, 0, stream>>>(v, query_tiles, scratch, dst);
    } else {
      posterior_queries<false, false>
          <<<dim3(1, v.h), 256, 0, stream>>>(v, ids, dst, 1, nullptr, nullptr, nullptr, -1);
    }
  }
  void launch_paired(
      std::shared_ptr<LeaseOwner> lease,
      Tensor input,
      Tensor extra,
      Tensor extra_output,
      Tensor invalid
  ) {
    TORCH_CHECK(
        extra.device() == input.device() && extra.scalar_type() == torch::kInt64 &&
            extra.is_contiguous() && extra.numel() == owner->h &&
            extra_output.device() == input.device() &&
            extra_output.scalar_type() == torch::kFloat32 && extra_output.is_contiguous() &&
            extra_output.numel() == owner->h,
        "paired posterior query vectors changed"
    );
    lease->check();
    TORCH_CHECK(
        lease->owner == owner && lease->epoch == bound_epoch, "posterior lost current bound epoch"
    );
    auto& w = *owner;
    TORCH_CHECK(
        input.device() == w.input.device() && input.scalar_type() == torch::kFloat32 &&
            input.is_contiguous() && input.sizes() == w.input.sizes(),
        "posterior input geometry changed"
    );
    c10::cuda::CUDAGuard guard(w.input.device());
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(
        capture == cudaStreamCaptureStatusActive || stream == w.last_stream,
        "posterior launch stream changed"
    );
    auto v = view(input);
    TORCH_CHECK(
        invalid.device() == w.input.device() && invalid.scalar_type() == torch::kInt32 &&
            invalid.is_contiguous() && invalid.numel() == w.h,
        "joint posterior invalid rows changed"
    );
    posterior_initialize<<<(w.c + 255) / 256, 256, 0, stream>>>(v);
    posterior_norm_tiles<<<dim3(v.norm_tiles, w.h), 256, 0, stream>>>(v);
    posterior_norm_merge<<<w.h, 32, 0, stream>>>(v);
    aggregate(v, stream);
    if (small)
      posterior_small_dp<<<1, 256, 0, stream>>>(v);
    else {
      for (int p = 0; p < w.h; ++p) {
        if (segmented) {
          posterior_alpha_tiles<8><<<(w.job_capacity + 31) / 32, 256, 0, stream>>>(
              v,
              p,
              w.job_meta.data_ptr<int>(),
              w.job_offsets.data_ptr<int>(),
              w.job_targets.data_ptr<int>(),
              w.job_begins.data_ptr<int>(),
              w.job_ends.data_ptr<int>(),
              alpha_partial.data_ptr<float>()
          );
          posterior_alpha_merge<8><<<std::min(256, (w.heavy_capacity + 31) / 32), 256, 0, stream>>>(
              v,
              p,
              w.job_meta.data_ptr<int>(),
              w.job_offsets.data_ptr<int>(),
              w.job_heavy_rows.data_ptr<int>(),
              alpha_partial.data_ptr<float>()
          );
        } else
          posterior_dp<false, 8><<<(w.c + 31) / 32, 256, 0, stream>>>(v, p);
      }
      for (int p = w.h - 1; p >= 0; --p)
        posterior_dp<true, 8><<<(w.c + 31) / 32, 256, 0, stream>>>(v, p);
    }
    posterior_partition<<<1, 256, 0, stream>>>(v);
    dispatch_queries<false>(v, stream, extra, extra_output);
    posterior_publish_joint<<<1, 256, 0, stream>>>(v, invalid.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
};
