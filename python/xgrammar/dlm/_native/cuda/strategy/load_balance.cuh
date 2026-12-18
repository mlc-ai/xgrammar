#pragma once
// Included inside workspace_detail. New scheduling paths; inherited kernels
// remain unchanged and are available as explicit fallbacks.
template <int Width>
__device__ __forceinline__ void subgroup_best(float& score, int& id) {
  constexpr unsigned all = 0xffffffffu >> (32 - Width);
  unsigned members = all << ((threadIdx.x % 32) / Width * Width);
  for (int delta = Width / 2; delta; delta /= 2) {
    float other = __shfl_down_sync(members, score, delta, Width);
    int candidate = __shfl_down_sync(members, id, delta, Width);
    better(other, candidate, score, id);
  }
}

template <int Width>
__device__ __forceinline__ void subgroup_row(
    const int* source,
    const int* labels,
    const int* offsets,
    const int* permutation,
    const float* weights,
    const int* group_tokens,
    float* costs,
    int* back_src,
    int* back_tok,
    int* valid,
    int cells,
    int width,
    int position,
    const int* meta,
    int target
) {
  int lane = threadIdx.x % Width;
  if (target >= meta[1]) return;
  float best = -INFINITY;
  int winner = INT_MAX;
  for (int j = offsets[target] + lane; j < offsets[target + 1]; j += Width) {
    int original = permutation[j], src = source[original], g = labels[original];
    float w = weights[int64_t(position) * width + g];
    float score = __fadd_rn(costs[int64_t(position) * cells + src], w);
    if (isnan(score) || score == INFINITY) {
      atomicExch(valid, -3);
      continue;
    }
    better(score, original, best, winner);
  }
  subgroup_best<Width>(best, winner);
  if (!lane) {
    int64_t slot = int64_t(position) * cells + target;
    bool okay = isfinite(best) && winner != INT_MAX;
    costs[int64_t(position + 1) * cells + target] = best;
    back_src[slot] = okay ? source[winner] : -1;
    back_tok[slot] = okay ? group_tokens[int64_t(position) * width + labels[winner]] : -1;
  }
}

template <int Width>
__global__ void dp_subgroup(
    const int* source,
    const int* labels,
    const int* offsets,
    const int* permutation,
    const float* weights,
    const int* group_tokens,
    float* costs,
    int* back_src,
    int* back_tok,
    int* valid,
    int cells,
    int width,
    int position,
    const int* meta
) {
  subgroup_row<Width>(
      source,
      labels,
      offsets,
      permutation,
      weights,
      group_tokens,
      costs,
      back_src,
      back_tok,
      valid,
      cells,
      width,
      position,
      meta,
      (blockIdx.x * blockDim.x + threadIdx.x) / Width
  );
}

constexpr int EdgeTile = 128;
__global__ void count_row_jobs(
    const int* csr, int* counts, int* heavy_slot, int* jobs_meta, int capacity, const int* meta
) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row > capacity) return;
  int n = row < meta[1] ? max(1, (csr[row + 1] - csr[row] + EdgeTile - 1) / EdgeTile) : 0;
  counts[row] = n;
  if (row < capacity) heavy_slot[row] = n > 1 ? atomicAdd(jobs_meta, 1) : -1;
}
__global__ void scatter_row_jobs(
    const int* csr,
    const int* job_offsets,
    int* targets,
    int* begins,
    int* ends,
    int* jobs_meta,
    const int* meta,
    const int* heavy_slot,
    int* heavy_rows
) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= meta[1]) return;
  if (!row) jobs_meta[1] = job_offsets[meta[1]];
  if (heavy_slot[row] >= 0) heavy_rows[heavy_slot[row]] = row;
  for (int j = job_offsets[row]; j < job_offsets[row + 1]; ++j) {
    int begin = csr[row] + (j - job_offsets[row]) * EdgeTile;
    targets[j] = row;
    begins[j] = begin;
    ends[j] = min(begin + EdgeTile, csr[row + 1]);
  }
}

template <int Width>
__global__ void dp_edge_tiles(
    const int* source,
    const int* labels,
    const int* csr,
    const int* permutation,
    const float* weights,
    const int* group_tokens,
    float* costs,
    int* back_src,
    int* back_tok,
    int* valid,
    int cells,
    int width,
    int position,
    const int* meta,
    const int* jobs_meta,
    const int* job_offsets,
    const int* targets,
    const int* begins,
    const int* ends,
    const int* heavy_slot,
    volatile float* partial_values,
    volatile int* partial_ids,
    int* completion
) {
  int job = (blockIdx.x * blockDim.x + threadIdx.x) / Width, lane = threadIdx.x % Width;
  if (!jobs_meta[0]) {
    subgroup_row<Width>(
        source,
        labels,
        csr,
        permutation,
        weights,
        group_tokens,
        costs,
        back_src,
        back_tok,
        valid,
        cells,
        width,
        position,
        meta,
        job
    );
    return;
  }
  if (job >= jobs_meta[1]) return;
  int row = targets[job];
  float best = -INFINITY;
  int winner = INT_MAX;
  for (int j = begins[job] + lane; j < ends[job]; j += Width) {
    int original = permutation[j], src = source[original], g = labels[original];
    float w = weights[int64_t(position) * width + g];
    float score = __fadd_rn(costs[int64_t(position) * cells + src], w);
    if (isnan(score) || score == INFINITY) {
      atomicExch(valid, -3);
      continue;
    }
    better(score, original, best, winner);
  }
  subgroup_best<Width>(best, winner);
  int tiles = job_offsets[row + 1] - job_offsets[row], last = tiles == 1;
  if (tiles > 1) {
    // Device publication follows NVIDIA's last-producer reduction pattern:
    // volatile payload -> device fence -> completion counter -> final reducer.
    // No worker spins or waits for a CTA that has not been scheduled.
    // https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
    if (!lane) {
      partial_values[job] = best;
      partial_ids[job] = winner;
      __threadfence();
      last = atomicAdd(completion + heavy_slot[row], 1) == tiles - 1;
    }
    constexpr unsigned all = 0xffffffffu >> (32 - Width);
    unsigned members = all << ((threadIdx.x % 32) / Width * Width);
    last = __shfl_sync(members, last, 0, Width);
    if (last) {
      best = -INFINITY;
      winner = INT_MAX;
      for (int j = job_offsets[row] + lane; j < job_offsets[row + 1]; j += Width)
        better(partial_values[j], partial_ids[j], best, winner);
      subgroup_best<Width>(best, winner);
    }
  }
  if (last && !lane) {
    int64_t slot = int64_t(position) * cells + row;
    bool okay = isfinite(best) && winner != INT_MAX;
    costs[int64_t(position + 1) * cells + row] = best;
    back_src[slot] = okay ? source[winner] : -1;
    back_tok[slot] = okay ? group_tokens[int64_t(position) * width + labels[winner]] : -1;
    if (tiles > 1) completion[heavy_slot[row]] = 0;
  }
}

__device__ __forceinline__ void emit_trace(
    float best,
    int state,
    const int* back_src,
    const int* back_tok,
    int64_t* output,
    int* valid,
    int* end_out,
    float* score_out,
    int horizon,
    int cells,
    int mask
) {
  bool invalid = valid[0] < 0, okay = valid[0] == 1 && isfinite(best) && state != INT_MAX;
  score_out[0] = best;
  end_out[0] = okay ? state : -1;
  for (int p = horizon - 1; p >= 0; --p) {
    int64_t slot = int64_t(p) * cells + (okay ? state : 0);
    int token = okay ? back_tok[slot] : -1, next = okay ? back_src[slot] : -1;
    if (token < 0 || next < 0) {
      okay = false;
      token = mask;
    }
    output[p] = token;
    state = next;
  }
  valid[0] = invalid ? -3 : int(okay);
}

// These three terminal kernels all launch one or more eight-warp CTAs.
__device__ __forceinline__ void block_best_256(float& best, int& state) {
  warp_best(best, state);
  __shared__ float values[8];
  __shared__ int states[8];
  if (threadIdx.x % 32 == 0) {
    values[threadIdx.x / 32] = best;
    states[threadIdx.x / 32] = state;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    best = threadIdx.x < 8 ? values[threadIdx.x] : -INFINITY;
    state = threadIdx.x < 8 ? states[threadIdx.x] : INT_MAX;
    warp_best(best, state);
  }
}
__global__ void trace_parallel(
    const float* costs,
    const bool* terminal,
    const int* back_src,
    const int* back_tok,
    int64_t* output,
    int* valid,
    int* end_out,
    float* score_out,
    int horizon,
    int cells,
    int mask,
    const int* meta
) {
  float best = -INFINITY;
  int state = INT_MAX;
  for (int i = threadIdx.x; i < meta[1]; i += blockDim.x)
    if (terminal[i]) better(costs[int64_t(horizon) * cells + i], i, best, state);
  block_best_256(best, state);
  if (!threadIdx.x)
    emit_trace(
        best, state, back_src, back_tok, output, valid, end_out, score_out, horizon, cells, mask
    );
}

__global__ void terminal_tiles(
    const float* costs,
    const bool* terminal,
    float* partial,
    int* ids,
    int horizon,
    int cells,
    const int* meta
) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x * blockDim.x >= meta[1]) return;
  float best = -INFINITY;
  int state = INT_MAX;
  if (i < meta[1] && terminal[i]) better(costs[int64_t(horizon) * cells + i], i, best, state);
  block_best_256(best, state);
  if (!threadIdx.x) {
    partial[blockIdx.x] = best;
    ids[blockIdx.x] = state;
  }
}

// Parallel checkpoint construction shortens the serial traceback dependency
// chain. DP, edge ordinals and backpointers are unchanged.
__global__ void trace_from_partials(
    const float* partial,
    const int* ids,
    const int* back_src,
    const int* back_tok,
    int64_t* output,
    int* valid,
    int* end_out,
    float* score_out,
    int horizon,
    int cells,
    int mask,
    const int* meta
) {
  float best = -INFINITY;
  int state = INT_MAX;
  for (int j = threadIdx.x; j < (meta[1] + 255) / 256; j += blockDim.x)
    better(partial[j], ids[j], best, state);
  block_best_256(best, state);
  if (!threadIdx.x)
    emit_trace(
        best, state, back_src, back_tok, output, valid, end_out, score_out, horizon, cells, mask
    );
}
