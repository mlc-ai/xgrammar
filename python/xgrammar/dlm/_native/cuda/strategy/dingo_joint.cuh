#pragma once
// Joint max/sum-product operators borrow the maintained workspace. They keep
// the FP32 LSE reduction tree and the deterministic MAP token/prefix ties.
// No dense edge matrix, second graph, or new per-round allocation is needed.
__global__ void dingo_joint_class_tiles(PosteriorView v, float* maxima, int* tokens, int* status) {
  int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = blockIdx.y, lane = threadIdx.x % 32;
  if (tile >= v.tiles) return;
  float best = -INFINITY, m = -INFINITY, sum = 0;
  int token = INT_MAX;
  for (int j = v.tile_begin[tile] + lane; j < v.tile_end[tile]; j += 32) {
    int t = v.token_ids[v.class_perm[j]];
    if (t < 0 || t >= v.v) {
      atomicExch(status, -3);
      continue;
    }
    float value = posterior_score(v, p, t);
    if (isnan(value) || value == INFINITY) {
      atomicExch(status, -3);
      continue;
    }
    better(value, t, best, token);
    m = fmaxf(m, value);
  }
  warp_best(best, token);
  m = posterior_max<32>(m);
  if (isfinite(m))
    for (int j = v.tile_begin[tile] + lane; j < v.tile_end[tile]; j += 32) {
      int t = v.token_ids[v.class_perm[j]];
      if (t >= 0 && t < v.v) sum += expf(posterior_score(v, p, t) - m);
    }
  sum = posterior_sum<32>(sum);
  if (!lane) {
    int64_t i = int64_t(p) * v.tiles + tile;
    maxima[i] = best;
    tokens[i] = token;
    v.tile_mass[i] = sum > 0 ? m + logf(sum) : -INFINITY;
  }
}
__global__ void dingo_joint_class_merge(
    PosteriorView v, const float* maxima, const int* tokens, float* class_values, int* class_tokens
) {
  int cl = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = blockIdx.y, lane = threadIdx.x % 32;
  if (cl >= v.k) return;
  float best = -INFINITY, m = -INFINITY, sum = 0;
  int token = INT_MAX;
  for (int j = v.tile_off[cl] + lane; j < v.tile_off[cl + 1]; j += 32) {
    int64_t i = int64_t(p) * v.tiles + j;
    better(maxima[i], tokens[i], best, token);
    m = fmaxf(m, v.tile_mass[i]);
  }
  warp_best(best, token);
  m = posterior_max<32>(m);
  if (isfinite(m))
    for (int j = v.tile_off[cl] + lane; j < v.tile_off[cl + 1]; j += 32)
      sum += expf(v.tile_mass[int64_t(p) * v.tiles + j] - m);
  sum = posterior_sum<32>(sum);
  if (!lane) {
    int64_t i = int64_t(p) * v.k + cl;
    class_values[i] = best;
    class_tokens[i] = token;
    v.class_mass[i] = sum > 0 ? m + logf(sum) - v.norm[p] : -INFINITY;
  }
}
__global__ void dingo_joint_groups(
    PosteriorView v, const float* maxima, const int* tokens, float* group_values, int* group_tokens
) {
  int g = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = blockIdx.y, lane = threadIdx.x % 32;
  if (g >= v.g) return;
  float best = -INFINITY, m = -INFINITY, sum = 0;
  int token = INT_MAX;
  for (int j = v.support_off[g]; j < v.support_off[g + 1]; ++j)
    if (v.support_bits[j] & (1u << lane)) {
      int64_t i = int64_t(p) * v.k + 32 * v.support_id[j] + lane;
      better(maxima[i], tokens[i], best, token);
      m = fmaxf(m, v.class_mass[i]);
    }
  warp_best(best, token);
  m = posterior_max<32>(m);
  if (isfinite(m))
    for (int j = v.support_off[g]; j < v.support_off[g + 1]; ++j)
      if (v.support_bits[j] & (1u << lane))
        sum += expf(v.class_mass[int64_t(p) * v.k + 32 * v.support_id[j] + lane] - m);
  sum = posterior_sum<32>(sum);
  if (!lane) {
    int64_t i = int64_t(p) * v.g + g;
    group_values[i] = best;
    group_tokens[i] = token;
    v.group_mass[i] = sum > 0 ? m + logf(sum) : -INFINITY;
  }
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
  dingo_sum_row<false, false>(v, d.raw, d.allowed, d.del, p, row);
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
