#pragma once
// Exact support cardinality <=4 gets a scalar gather/max, with no subwarp
// reduction or word-mask walk at solve time. Larger groups retain old g8.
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
__global__ void group_tiny_direct(
    const int* ids,
    const int* counts,
    const int* sizes,
    const int* classes4,
    const float* values,
    const int* tokens,
    float* maxima,
    int* output_tokens,
    int classes,
    int groups,
    const int* meta,
    const bool* holes,
    const int64_t* fixed,
    const bool* observed,
    const int* token_class,
    const int* min_tokens,
    const uint8_t* rows,
    const uint32_t* predicates,
    int row_bytes,
    int vocab,
    const int* ambiguous
) {
  int p = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < counts[0]; i += gridDim.x * blockDim.x) {
    int g = ids[i];
    if (observed[p] && !holes[p] && !ambiguous[0]) {
      store_fixed_group(
          fixed[p],
          g,
          int64_t(p) * groups + g,
          token_class,
          min_tokens,
          rows,
          predicates,
          row_bytes,
          vocab,
          meta,
          maxima,
          output_tokens
      );
      continue;
    }
    float best = -INFINITY;
    int token = INT_MAX;
    for (int j = 0; j < sizes[g]; ++j) {
      int64_t slot = int64_t(p) * classes + classes4[4 * g + j];
      better(values[slot], tokens[slot], best, token);
    }
    maxima[int64_t(p) * groups + g] = best;
    output_tokens[int64_t(p) * groups + g] = token;
  }
}
__global__ void group_tiny_regular(
    const int* ids,
    const int* counts,
    const int* off,
    const int* support_ids,
    const uint32_t* bits,
    const float* values,
    const int* tokens,
    float* maxima,
    int* output_tokens,
    int classes,
    int groups,
    const int* meta,
    const bool* holes,
    const int64_t* fixed,
    const bool* observed,
    const int* token_class,
    const int* min_tokens,
    const uint8_t* rows,
    const uint32_t* predicates,
    int row_bytes,
    int vocab,
    const int* ambiguous
) {
  int p = blockIdx.y, lane = threadIdx.x % 8;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 8; i < counts[1];
       i += gridDim.x * (blockDim.x / 8)) {
    int g = ids[i];
    float best = -INFINITY;
    int token = INT_MAX;
    if (observed[p] && !holes[p] && !ambiguous[0]) {
      if (!lane)
        store_fixed_group(
            fixed[p],
            g,
            int64_t(p) * groups + g,
            token_class,
            min_tokens,
            rows,
            predicates,
            row_bytes,
            vocab,
            meta,
            maxima,
            output_tokens
        );
      continue;
    }
    group_best_width<8>(off, support_ids, bits, values, tokens, classes, g, p, best, token);
    if (!lane) {
      maxima[int64_t(p) * groups + g] = best;
      output_tokens[int64_t(p) * groups + g] = token;
    }
  }
}
