#pragma once
// Boolean feasibility over the CURRENT MAP CSR. No score, BP, path, or HxG tape.
struct CertificateView {
  const int *meta, *offsets, *permutation, *source, *label, *lookup, *prepared;
  const uint8_t* rows;
  const bool* terminal;
  const int *class_offsets, *token_ids;
  int *class_legal, *group_legal, *known, *tile_invalid, *verdict;
  uint8_t* frontiers;
  const int* out_offsets;
  int* frontier_ids;
  const int64_t* native_packet;
  int cells, groups, classes, row_bytes, horizon, vocab, tiles, mask;
  const int *jobs_meta, *job_offsets, *job_targets, *job_begins, *job_ends, *heavy_rows;
  uint8_t* tile_reachable;
  int* layer_counts;
  const int *out_perm, *target;
  int* prefix_resume;
};
__global__ void certificate_class_legal(CertificateView v) {
  int cl = blockIdx.x * blockDim.x + threadIdx.x;
  if (cl >= v.meta[4]) return;
  bool live = false;
  for (int j = v.class_offsets[cl]; j < v.class_offsets[cl + 1] && !live; ++j) {
    int t = v.token_ids[j];
    live = t >= 0 && t < v.vocab && t != v.meta[6] && t != v.meta[7] && t != v.meta[8];
  }
  v.class_legal[cl] = live;
}
__global__ void certificate_group_legal(
    CertificateView v, const int* offsets, const int* ids, const uint32_t* bits
) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= v.meta[3]) return;
  bool live = false;
  for (int j = offsets[g]; j < offsets[g + 1] && !live; ++j) {
    unsigned word = bits[j];
    while (word && !live) {
      int bit = __ffs(word) - 1;
      live = v.class_legal[32 * ids[j] + bit];
      word &= word - 1;
    }
  }
  v.group_legal[g] = live;
}
// This tiled pass preserves the ordinary MAP invalid-score checks. Token
// classification is done only once/position, alongside the first vocab tile.
__global__ void certificate_classify_validate(
    CertificateView v,
    const float* logits,
    const int64_t* tokens,
    const bool* holes,
    const int64_t* packet
) {
  int p = blockIdx.y, tile = blockIdx.x;
  bool bad = false;
  for (int t = tile * 4096 + threadIdx.x; t < min(v.vocab, (tile + 1) * 4096); t += blockDim.x) {
    float x = logits[int64_t(p) * v.vocab + t];
    bad |= isnan(x) || x == INFINITY;
  }
  int invalid = __syncthreads_or(bad);
  if (!threadIdx.x) {
    if (!tile) {
      int64_t t = tokens[p];
      bool reserved = t == v.mask || t == v.meta[6] || t == v.meta[7] || t == v.meta[8];
      v.known[p] = holes[p] ? -1 : (t < 0 || t >= v.vocab || reserved ? -3 : v.lookup[t]);
      invalid |= v.known[p] == -3 || (!holes[p] && v.known[p] < 0);
      invalid |= packet[0] != 0 || packet[1] <= 0 || packet[1] > v.horizon || packet[2] < 0 ||
                 packet[2] > v.horizon;
      invalid |= v.prepared[0] != 1;
    }
    v.tile_invalid[p * v.tiles + tile] = invalid;
  }
}
__device__ __forceinline__ bool certificate_edge(CertificateView v, int known, int group) {
  if (known == -1) return v.group_legal[group];
  unsigned p = group;
  return v.rows[int64_t(known) * v.row_bytes + p / 8] & (1u << (p % 8));
}
__device__ __forceinline__ bool certificate_valid(CertificateView v) {
  bool bad = false;
  for (int i = threadIdx.x; i < v.horizon * v.tiles; i += blockDim.x) bad |= v.tile_invalid[i] != 0;
  return !__syncthreads_or(bad);
}
__device__ __forceinline__ void certificate_finish(
    CertificateView v, cudaGraphConditionalHandle handle, bool pass
) {
  v.verdict[0] = pass;
  if (handle) cudaGraphSetConditional(handle, pass ? 0 : 1);
}
__global__ void certificate_fused_small(CertificateView v, cudaGraphConditionalHandle handle) {
  extern __shared__ uint8_t memory[];
  uint8_t* previous = memory;
  uint8_t* next = memory + v.cells;
  if (v.native_packet && v.native_packet[0] == 0 && v.native_packet[1] == 0) {
    if (!blockIdx.x && !threadIdx.x) certificate_finish(v, handle, true);
    return;
  }
  if (!certificate_valid(v)) {
    if (!threadIdx.x) certificate_finish(v, handle, false);
    return;
  }
  for (int s = threadIdx.x; s < v.meta[1]; s += blockDim.x) previous[s] = s == v.meta[0];
  __syncthreads();
  for (int p = 0; p < v.horizon; ++p) {
    bool live = false;
    int known = v.known[p];
    for (int dst = threadIdx.x; dst < v.meta[1]; dst += blockDim.x) {
      bool hit = false;
      for (int j = v.offsets[dst]; j < v.offsets[dst + 1] && !hit; ++j) {
        int edge = v.permutation[j];
        hit = previous[v.source[edge]] && certificate_edge(v, known, v.label[edge]);
      }
      next[dst] = hit;
      live |= hit;
    }
    if (!__syncthreads_or(live)) {
      if (!threadIdx.x) certificate_finish(v, handle, false);
      return;
    }
    auto swap = previous;
    previous = next;
    next = swap;
  }
  bool hit = false;
  for (int s = threadIdx.x; s < v.meta[1]; s += blockDim.x) hit |= previous[s] && v.terminal[s];
  int pass = __syncthreads_or(hit);
  if (!threadIdx.x) certificate_finish(v, handle, pass);
}
__global__ void certificate_fused_frontier(CertificateView v, cudaGraphConditionalHandle handle) {
  extern __shared__ uint32_t memory32[];
  int words = (v.cells + 31) / 32;
  uint32_t* previous = memory32;
  uint32_t* next = previous + words;
  uint8_t* supported = reinterpret_cast<uint8_t*>(next + words);
  if (v.native_packet && v.native_packet[0] == 0 && v.native_packet[1] == 0) {
    if (!blockIdx.x && !threadIdx.x) certificate_finish(v, handle, true);
    return;
  }
  if (!certificate_valid(v)) {
    if (!threadIdx.x) certificate_finish(v, handle, false);
    return;
  }
  for (int w = threadIdx.x; w < words; w += blockDim.x) previous[w] = 0;
  __syncthreads();
  if (!threadIdx.x) previous[v.meta[0] / 32] = 1u << (v.meta[0] % 32);
  __syncthreads();
  for (int p = 0; p < v.horizon; ++p) {
    int known = v.known[p];
    int count = v.meta[3];
    for (int w = threadIdx.x; w < words; w += blockDim.x) next[w] = 0;
    for (int g = threadIdx.x; g < count; g += blockDim.x)
      supported[g] = certificate_edge(v, known, g);
    __syncthreads();
    for (int src = threadIdx.x / 8; src < v.meta[1]; src += blockDim.x / 8)
      if (previous[src / 32] & (1u << (src % 32))) {
        for (int j = v.out_offsets[src] + threadIdx.x % 8; j < v.out_offsets[src + 1]; j += 8)
          if (supported[v.label[v.out_perm[j]]]) {
            int dst = v.target[v.out_perm[j]];
            atomicOr(next + dst / 32, 1u << (dst % 32));
          }
      }
    __syncthreads();
    bool live = false;
    for (int w = threadIdx.x; w < words; w += blockDim.x) live |= next[w] != 0;
    if (!__syncthreads_or(live)) {
      if (!threadIdx.x) certificate_finish(v, handle, false);
      return;
    }
    auto swap = previous;
    previous = next;
    next = swap;
  }
  bool hit = false;
  for (int s = threadIdx.x; s < v.meta[1]; s += blockDim.x)
    hit |= bool(previous[s / 32] & (1u << (s % 32))) && v.terminal[s];
  int pass = __syncthreads_or(hit);
  if (!threadIdx.x) certificate_finish(v, handle, pass);
}
// Same exact H-layer reachability, sharing MAP's bounded incoming-edge jobs.
// Short rows publish directly; only heavy rows need a second, Boolean merge.
constexpr int CertificateFrontierCapacity = 1024;
constexpr int CertificateFrontierHash = 4096;
constexpr int CertificateFrontierSharedBytes =
    (2 * CertificateFrontierCapacity + CertificateFrontierHash) * sizeof(int);
// A bounded, exact breadth-first frontier. Overflow resumes the existing dense
// propagation from the LAST complete frontier, never from a truncated set.
__device__ void certificate_sparse_prefix(CertificateView v, cudaGraphConditionalHandle handle) {
  extern __shared__ int certificate_prefix_memory[];
  int* previous = certificate_prefix_memory;
  int* next = previous + CertificateFrontierCapacity;
  int* seen = next + CertificateFrontierCapacity;
  __shared__ int count, next_count, overflow;
  if (!threadIdx.x) {
    count = 1;
    previous[0] = v.meta[0];
  }
  __syncthreads();
  for (int p = 0; p < v.horizon; ++p) {
    for (int i = threadIdx.x; i < CertificateFrontierHash; i += blockDim.x) seen[i] = -1;
    if (!threadIdx.x) {
      next_count = 0;
      overflow = 0;
    }
    __syncthreads();
    int known = v.known[p];
    for (int i = threadIdx.x / 8; i < count; i += blockDim.x / 8) {
      int src = previous[i];
      for (int j = v.out_offsets[src] + threadIdx.x % 8;
           j < v.out_offsets[src + 1] && !atomicAdd(&overflow, 0);
           j += 8) {
        int e = v.out_perm[j];
        if (!certificate_edge(v, known, v.label[e])) continue;
        int dst = v.target[e];
        unsigned slot = (unsigned(dst) * 0x9e3779b9u) & (CertificateFrontierHash - 1);
        while (!atomicAdd(&overflow, 0)) {
          int old = atomicCAS(seen + slot, -1, dst);
          if (old == dst) break;
          if (old == -1) {
            int index = atomicAdd(&next_count, 1);
            if (index < CertificateFrontierCapacity)
              next[index] = dst;
            else
              atomicExch(&overflow, 1);
            break;
          }
          slot = (slot + 1) & (CertificateFrontierHash - 1);
        }
      }
    }
    __syncthreads();
    if (overflow) {
      for (int i = threadIdx.x; i < count; i += blockDim.x) v.frontier_ids[i] = previous[i];
      if (!threadIdx.x) {
        v.prefix_resume[0] = p;
        v.prefix_resume[1] = count;
      }
      return;
    }
    if (!next_count) {
      if (!threadIdx.x) {
        v.prefix_resume[0] = -1;
        certificate_finish(v, handle, false);
      }
      return;
    }
    if (!threadIdx.x) count = next_count;
    auto swap = previous;
    previous = next;
    next = swap;
    __syncthreads();
  }
  bool hit = false;
  for (int i = threadIdx.x; i < count; i += blockDim.x) hit |= v.terminal[previous[i]];
  int pass = __syncthreads_or(hit);
  if (!threadIdx.x) {
    v.prefix_resume[0] = -1;
    certificate_finish(v, handle, pass);
  }
}
// One recurrence for whole rows and segmented high-degree rows.
template <int Width, bool Segmented, bool StopEmpty = false, bool SparsePrefix = false>
__global__ void certificate_walk(CertificateView v, cudaGraphConditionalHandle handle) {
  auto grid = cooperative_groups::this_grid();
  int tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  static_assert(Width == 8 || Width == 32, "invalid reachability lane count");
  int lane = threadIdx.x % Width;
  unsigned lanes = (0xffffffffu >> (32 - Width)) << ((threadIdx.x % 32) / Width * Width);
  if constexpr (StopEmpty)
    for (int p = tid; p <= v.horizon; p += stride) v.layer_counts[p] = 0;
  if (v.native_packet && v.native_packet[0] == 0 && v.native_packet[1] == 0) {
    if (!tid) certificate_finish(v, handle, true);
    return;
  }
  if (!certificate_valid(v)) {
    if (!tid) certificate_finish(v, handle, false);
    return;
  }
  int begin = 0;
  if constexpr (SparsePrefix) {
    grid.sync();
    if (!blockIdx.x) certificate_sparse_prefix(v, handle);
    grid.sync();
    if (v.prefix_resume[0] < 0) return;
    begin = v.prefix_resume[0];
  }
  uint8_t* previous = v.frontiers;
  uint8_t* next = previous + v.cells;
  for (int s = tid; s < v.meta[1]; s += stride) previous[s] = SparsePrefix ? 0 : s == v.meta[0];
  if constexpr (SparsePrefix) {
    grid.sync();
    for (int i = tid; i < v.prefix_resume[1]; i += stride) previous[v.frontier_ids[i]] = 1;
  }
  if (!tid) {
    v.verdict[0] = 0;
    if constexpr (StopEmpty) v.layer_counts[0] = 1;
  }
  grid.sync();
  for (int p = begin; p < v.horizon; ++p) {
    int known = v.known[p];
    int live = 0;
    int count = Segmented ? v.jobs_meta[1] : v.meta[1];
    for (int job = tid / Width; job < count; job += stride / Width) {
      int dst = Segmented ? v.job_targets[job] : job;
      int start = Segmented ? v.job_begins[job] : v.offsets[dst];
      int end = Segmented ? v.job_ends[job] : v.offsets[dst + 1];
      bool hit = false;
      for (int j = start + lane; j < end && !hit; j += Width) {
        int edge = v.permutation[j];
        hit = previous[v.source[edge]] && certificate_edge(v, known, v.label[edge]);
      }
      bool any = (__ballot_sync(lanes, hit) & lanes) != 0;
      if (!lane) {
        if (!Segmented || v.job_offsets[dst + 1] - v.job_offsets[dst] == 1) {
          next[dst] = any;
          live += any;
        } else
          v.tile_reachable[job] = any;
      }
    }
    if constexpr (Segmented) {
      grid.sync();
      for (int slot = tid / Width; slot < v.jobs_meta[0]; slot += stride / Width) {
        int dst = v.heavy_rows[slot];
        bool hit = false;
        for (int j = v.job_offsets[dst] + lane; j < v.job_offsets[dst + 1] && !hit; j += Width)
          hit = v.tile_reachable[j] != 0;
        bool any = (__ballot_sync(lanes, hit) & lanes) != 0;
        if (!lane) {
          next[dst] = any;
          live += any;
        }
      }
    }
    if constexpr (StopEmpty) {
      int any = __syncthreads_or(live != 0);
      if (!threadIdx.x && any) atomicExch(v.layer_counts + p + 1, 1);
    }
    grid.sync();
    auto swap = previous;
    previous = next;
    next = swap;
    if constexpr (StopEmpty)
      if (v.layer_counts[p + 1] == 0) {
        if (!tid) certificate_finish(v, handle, false);
        return;
      }
  }
  bool hit = false;
  for (int s = tid; s < v.meta[1]; s += stride) hit |= previous[s] && v.terminal[s];
  if (hit) atomicExch(v.verdict, 1);
  grid.sync();
  if (!tid) certificate_finish(v, handle, v.verdict[0] != 0);
}

__global__ void publish_native_round(
    CertificateView v,
    const int64_t* packet,
    const int64_t* canvas,
    const bool* frozen,
    const int64_t* proposals,
    const bool* candidates,
    const int64_t* selected,
    const int* map_status,
    const int* invalid,
    int64_t* output,
    bool* accepted,
    int64_t* receipt,
    const float* confidence,
    const int* stage_status,
    bool structural_receipt = false
) {
  __shared__ int code;
  bool pass = v.verdict[0] != 0;
  int p = threadIdx.x;
  __shared__ float ranks[256];
  if (!p) {
    code = 1;
    if (packet[0] != 0)
      code = -4;
    else if (packet[1] > 0 && !pass) {
      // Both MAP kernels expose an empty accepting frontier. The ordinary
      // solver returns 0 and the weighted edit solver returns -1.
      const int map_code = map_status[0];
      code = map_code == 1 ? 1 : (map_code == 0 || map_code == -1) ? -1 : -3;
      for (int i = 0; i < v.horizon; ++i)
        if (invalid[i]) code = -3;
      if (code == 1) code = stage_status[0];
    }
    receipt[0] = code;
    receipt[1] = packet[1] > 0 && !pass;
    receipt[2] = packet[1];
    receipt[3] = packet[1] > 0 && pass;
  }
  if (p < v.horizon) ranks[p] = !frozen[p] && packet[1] > 0 && !pass ? confidence[p] : -INFINITY;
  __syncthreads();
  // Match the native InDel controller. A weighted witness with any DELETE
  // proposes exactly its deletions as one transaction. Ordinary replacements
  // are considered on a subsequent model canvas after the joint edit proof.
  bool weighted_deletions = false;
  if (structural_receipt) {
    const bool remove = code == 1 && !pass && packet[1] > 0 && p < v.horizon && !frozen[p] &&
                        selected[p] == v.meta[7];
    weighted_deletions = __syncthreads_or(remove);
    if (!p) receipt[4] = weighted_deletions;
  }
  if (p < v.horizon) {
    bool take = candidates[p] && !frozen[p];
    if (!pass) {
      int rank = 0;
      for (int i = 0; i < v.horizon; ++i)
        rank += ranks[i] > ranks[p] || (ranks[i] == ranks[p] && i < p);
      take = !frozen[p] && rank < packet[1];
    }
    // A deferred error must never enqueue an invalid embedding index in the
    // next model forward. The first failure is raised at the block boundary.
    if (weighted_deletions) take = !frozen[p] && selected[p] == v.meta[7];
    accepted[p] = take && code == 1;
    output[p] = code == 1 ? (frozen[p]       ? canvas[p]
                             : take && !pass ? selected[p]
                                             : proposals[p])
                          : v.mask;
  }
}
