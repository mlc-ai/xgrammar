#pragma once
// Reduce token classes to grammar groups with deterministic tie breaking.
template <int Width>
__device__ __forceinline__ void group_best_width(
    const int* off,
    const int* ids,
    const uint32_t* bits,
    const float* values,
    const int* tokens,
    int classes,
    int group,
    int position,
    float& best,
    int& token
) {
  int lane = threadIdx.x % Width;
  for (int j = off[group]; j < off[group + 1]; ++j) {
    unsigned word = bits[j];
    int base = 32 * ids[j];
    for (int bit = lane; bit < 32; bit += Width)
      if (word & (1u << bit)) {
        int64_t slot = int64_t(position) * classes + base + bit;
        better(values[slot], tokens[slot], best, token);
      }
  }
  subgroup_best<Width>(best, token);
}
__device__ __forceinline__ int fixed_class(
    int64_t token, const int* token_class, int vocab, const int* meta
) {
  if (token < 0 || token >= vocab || token == meta[6] || token == meta[7] || token == meta[8])
    return -1;
  return token_class[token];
}
__global__ void partition_tiny_groups(
    const int* off,
    const int* support_ids,
    const uint32_t* bits,
    int* tiny_ids,
    int* regular_ids,
    int* counts,
    int* tiny_size,
    int* tiny_classes,
    const int* meta
) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= meta[3]) return;
  int selected[4], n = 0;
  bool tiny = true;
  for (int j = off[g]; j < off[g + 1]; ++j) {
    unsigned word = bits[j];
    if (n + __popc(word) > 4) {
      tiny = false;
      break;
    }
    while (word) {
      int bit = __ffs(word) - 1;
      selected[n++] = 32 * support_ids[j] + bit;
      word &= word - 1;
    }
  }
  if (tiny) {
    tiny_size[g] = n;
    for (int i = 0; i < n; ++i) tiny_classes[4 * g + i] = selected[i];
    tiny_ids[atomicAdd(counts, 1)] = g;
  } else
    regular_ids[atomicAdd(counts + 1, 1)] = g;
}
// All schedulers use the same membership layout and frozen-token rule.
// Only the work assignment changes: one lane for up to four classes,
// eight lanes for the general sparse reduction.
struct GroupScores {
  const int *offsets, *ids;
  const uint32_t* bits;
  const float* values;
  const int* tokens;
  float* maxima;
  int* output;
  int classes, groups;
  const int* meta;
  const int64_t* fixed;
  const bool* observed;
  const int *lookup, *min_tokens;
  const uint8_t* rows;
  int row_bytes, vocab;
};

template <int Width>
__global__ void reduce_groups(
    GroupScores v, const int* selection, const int* counts, const int* sizes, const int* small
) {
  const int p = blockIdx.y, lane = threadIdx.x % Width;
  const int count = selection ? counts[Width == 1 ? 0 : 1] : v.meta[3];
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / Width; i < count;
       i += gridDim.x * blockDim.x / Width) {
    const int group = selection ? selection[i] : i;
    const int64_t out = int64_t(p) * v.groups + group;
    if (v.observed[p]) {
      if (!lane) {
        int cl = fixed_class(v.fixed[p], v.lookup, v.vocab, v.meta);
        bool accepted =
            cl >= 0 && (v.rows[int64_t(cl) * v.row_bytes + group / 8] & (1u << (group % 8)));
        v.maxima[out] = accepted ? 0.f : -INFINITY;
        v.output[out] = accepted ? int(v.fixed[p]) : v.min_tokens[group];
      }
      continue;
    }
    float best = -INFINITY;
    int token = INT_MAX;
    if constexpr (Width == 1) {
      for (int j = 0; j < sizes[group]; ++j) {
        int64_t slot = int64_t(p) * v.classes + small[4 * group + j];
        better(v.values[slot], v.tokens[slot], best, token);
      }
    } else {
      group_best_width<Width>(
          v.offsets, v.ids, v.bits, v.values, v.tokens, v.classes, group, p, best, token
      );
    }
    if (!lane) {
      v.maxima[out] = best;
      v.output[out] = token;
    }
  }
}

// Each physical token has one class. The class carries every group
// membership, even if several grammar edges can consume the same token.
__global__ void scatter_token_classes(Membership m, int* lookup, int tiles) {
  int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (tile >= tiles) return;
  for (int j = m.begin[tile] + threadIdx.x % 32; j < m.end[tile]; j += 32)
    lookup[m.tokens[j]] = m.tile_class[tile];
}
// Direct solves receive preconditioned rows. Reject NaN/+inf only after masking controls.
__global__ void mask_and_validate(float* scores, const int* meta, int* valid, int vocab) {
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < vocab; t += gridDim.x * blockDim.x) {
    float& value = scores[int64_t(blockIdx.y) * vocab + t];
    if (t == meta[6] || t == meta[7] || t == meta[8])
      value = -INFINITY;
    else if (isnan(value) || value == INFINITY)
      atomicExch(valid, -3);
  }
}
__global__ void class_tiles_frozen(
    const float* scores,
    const bool* observed,
    const int* token_ids,
    const int* begin,
    const int* end,
    float* maxima,
    int* output_tokens,
    int* valid,
    int vocab,
    int tiles
) {
  int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = blockIdx.y, lane = threadIdx.x % 32;
  if (tile >= tiles || observed[p]) return;
  float best = -INFINITY;
  int token = INT_MAX;
  for (int j = begin[tile] + lane; j < end[tile]; j += 32) {
    int t = token_ids[j];
    if (t < 0 || t >= vocab) {
      atomicExch(valid, -3);
      continue;
    }
    float value = scores[int64_t(p) * vocab + t];
    if (isnan(value) || value == INFINITY) {
      atomicExch(valid, -3);
      continue;
    }
    better(value, t, best, token);
  }
  subgroup_best<32>(best, token);
  if (!lane) {
    maxima[int64_t(p) * tiles + tile] = best;
    output_tokens[int64_t(p) * tiles + tile] = token;
  }
}
__global__ void merge_classes(
    const int* off,
    const float* partial,
    const int* partial_tokens,
    float* maxima,
    int* output_tokens,
    int classes,
    int tiles,
    const bool* observed
) {
  int cl = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = blockIdx.y, lane = threadIdx.x % 32;
  if (cl >= classes || observed[p]) return;
  float best = -INFINITY;
  int token = INT_MAX;
  for (int j = off[cl] + lane; j < off[cl + 1]; j += 32)
    better(partial[int64_t(p) * tiles + j], partial_tokens[int64_t(p) * tiles + j], best, token);
  subgroup_best<32>(best, token);
  if (!lane) {
    maxima[int64_t(p) * classes + cl] = best;
    output_tokens[int64_t(p) * classes + cl] = token;
  }
}
