#pragma once
__device__ void better(float score, int id, float& best, int& winner) {
  if (score > best || (score == best && id < winner)) {
    best = score;
    winner = id;
  }
}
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

// Every MAP schedule uses the same scores, tie order and backpointers.
// Only the assignment of incoming edges to warps and the cost storage vary.
struct MapView {
  const int *source, *labels, *csr, *permutation;
  const float* weights;
  const int* group_tokens;
  float* costs;
  int *back_src, *back_tok, *valid;
  const int* meta;
  const bool* terminal;
  int64_t* output;
  int cells, groups, horizon, mask;

  template <int Width>
  __device__ __forceinline__ void reduce(
      int position, const float* previous, int begin, int end, float& best, int& winner
  ) const {
    for (int j = begin + threadIdx.x % Width; j < end; j += Width) {
      int original = permutation[j], src = source[original], group = labels[original];
      float w = weights[int64_t(position) * groups + group];
      float score = __fadd_rn(previous[src], w);
      if (isnan(score) || score == INFINITY) {
        atomicExch(valid, -3);
        continue;
      }
      better(score, original, best, winner);
    }
    subgroup_best<Width>(best, winner);
  }

  __device__ __forceinline__ void store(int position, int row, float* next, float best, int winner)
      const {
    int64_t slot = int64_t(position) * cells + row;
    bool okay = isfinite(best) && winner != INT_MAX;
    next[row] = best;
    back_src[slot] = okay ? source[winner] : -1;
    back_tok[slot] = okay ? group_tokens[int64_t(position) * groups + labels[winner]] : -1;
  }

  template <int Width>
  __device__ __forceinline__ void row(int position, int target, const float* previous, float* next)
      const {
    if (target >= meta[1]) return;
    float best = -INFINITY;
    int winner = INT_MAX;
    reduce<Width>(position, previous, csr[target], csr[target + 1], best, winner);
    if (!(threadIdx.x % Width)) store(position, target, next, best, winner);
  }

  __device__ __forceinline__ void trace(float best, int state) const {
    bool invalid = valid[0] < 0, okay = valid[0] == 1 && isfinite(best) && state != INT_MAX;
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
};

__global__ void dp_warp(MapView v, int position) {
  float* previous = v.costs + int64_t(position) * v.cells;
  v.row<32>(position, (blockIdx.x * blockDim.x + threadIdx.x) / 32, previous, previous + v.cells);
}

__global__ void fused_grouped_dp(MapView v) {
  extern __shared__ float previous_next[];
  float* previous = previous_next;
  float* next = previous + v.cells;
  int active = v.meta[1];
  for (int i = threadIdx.x; i < v.cells; i += blockDim.x)
    previous[i] = i == v.meta[0] ? 0.f : -INFINITY;
  __syncthreads();
  for (int p = 0; p < v.horizon; ++p) {
    for (int row = threadIdx.x / 32; row < active; row += blockDim.x / 32)
      v.row<32>(p, row, previous, next);
    __syncthreads();
    float* swap = previous;
    previous = next;
    next = swap;
  }
  if (!threadIdx.x) {
    float best = -INFINITY;
    int state = INT_MAX;
    for (int i = 0; i < active; ++i)
      if (v.terminal[i]) better(previous[i], i, best, state);
    v.trace(best, state);
  }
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
    MapView v,
    int position,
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
  float* previous = v.costs + int64_t(position) * v.cells;
  if (!jobs_meta[0]) {
    v.row<Width>(position, job, previous, previous + v.cells);
    return;
  }
  if (job >= jobs_meta[1]) return;
  int row = targets[job];
  float best = -INFINITY;
  int winner = INT_MAX;
  v.reduce<Width>(position, previous, begins[job], ends[job], best, winner);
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
    v.store(position, row, previous + v.cells, best, winner);
    if (tiles > 1) completion[heavy_slot[row]] = 0;
  }
}

// Terminal reductions use eight warps per CTA.
__device__ __forceinline__ void block_best_256(float& best, int& state) {
  subgroup_best<32>(best, state);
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
    subgroup_best<32>(best, state);
  }
}
__global__ void terminal_tiles(MapView v, float* partial, int* ids) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x * blockDim.x >= v.meta[1]) return;
  float best = -INFINITY;
  int state = INT_MAX;
  if (i < v.meta[1] && v.terminal[i])
    better(v.costs[int64_t(v.horizon) * v.cells + i], i, best, state);
  block_best_256(best, state);
  if (!threadIdx.x) {
    partial[blockIdx.x] = best;
    ids[blockIdx.x] = state;
  }
}

__global__ void trace_best(MapView v, const float* partial, const int* ids) {
  float best = -INFINITY;
  int state = INT_MAX;
  if (partial) {
    for (int j = threadIdx.x; j < (v.meta[1] + 255) / 256; j += blockDim.x)
      better(partial[j], ids[j], best, state);
  } else {
    for (int i = threadIdx.x; i < v.meta[1]; i += blockDim.x)
      if (v.terminal[i]) better(v.costs[int64_t(v.horizon) * v.cells + i], i, best, state);
  }
  block_best_256(best, state);
  if (!threadIdx.x) v.trace(best, state);
}
