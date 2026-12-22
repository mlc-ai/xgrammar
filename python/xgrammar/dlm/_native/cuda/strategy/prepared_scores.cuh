#pragma once
#include <cfloat>
// An additive constant in one score row is common to every complete tape.
// Keep ordinary FP32 arithmetic and its historical ties. Large same-sign
// rows are centered before either max-plus or log-sum-exp loses smaller terms.
constexpr float CommonScoreLimit = 4096.f;
__global__ void numeric_row_offsets(
    const float* scores,
    const int* tokens,
    float* offsets,
    int count,
    int vocab,
    int r0,
    int r1,
    int r2
) {
  int row = blockIdx.x, lane = threadIdx.x;
  const float* values = scores + int64_t(row) * vocab;
  bool ordinary = false;
  if (lane < count) {
    int t = tokens[lane];
    float x = values[t];
    ordinary = t != r0 && t != r1 && t != r2 && isfinite(x) && fabsf(x) <= CommonScoreLimit;
  }
  if (__syncthreads_or(ordinary)) {
    if (!lane) offsets[row] = 0.f;
    return;
  }
  float maximum = -INFINITY;
  bool low = false;
  for (int j = lane; j < count; j += blockDim.x) {
    int t = tokens[j];
    float x = values[t];
    if (t != r0 && t != r1 && t != r2 && isfinite(x)) {
      maximum = fmaxf(maximum, x);
      low |= x <= CommonScoreLimit;
    }
  }
  int has_low = __syncthreads_or(low);
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage storage;
  float peak = Reduce(storage).Reduce(maximum, ScoreMaximum{});
  if (!lane) offsets[row] = isfinite(peak) && (peak < -CommonScoreLimit || !has_low) ? peak : 0.f;
}

__global__ void center_numeric_values(float* scores, const float* offsets, int vocab) {
  int row = blockIdx.y, begin = blockIdx.x * 4096, end = min(begin + 4096, vocab);
  float shift = offsets[row];
  float* values = scores + int64_t(row) * vocab;
  if (shift == 0.f) return;
  for (int t = begin + threadIdx.x; t < end; t += blockDim.x) {
    float x = values[t];
    if (!isfinite(x)) continue;  // preserve raw NaN/+Inf for the existing error receipt
    // The peak covers every admitted finite token. Only a nonparticipating
    // column can overflow upward; keep its originally finite validity.
    values[t] = fminf(x - shift, FLT_MAX);
  }
}

__global__ void reset_prepared_invalid(int* invalid, int h) {
  for (int i = threadIdx.x; i < h; i += blockDim.x) invalid[i] = 0;
}
__global__ void prepare_fixed_score_pair(
    const float* logits,
    float* numeric,
    int* invalid,
    const int64_t* fixed,
    const bool* observed,
    int vocab,
    int r0,
    int r1,
    int r2
) {
  int p = blockIdx.y, begin = blockIdx.x * 4096, end = min(begin + 4096, vocab);
  bool frozen = observed[p], bad = frozen && (fixed[p] < 0 || fixed[p] >= vocab);
  for (int t = begin + threadIdx.x; t < end; t += blockDim.x) {
    const int64_t i = int64_t(p) * vocab + t;
    const float raw = logits[i];
    const bool invalid_score = isnan(raw) || raw == INFINITY;
    bad |= invalid_score;
    if (!frozen) {
      bool reserved = t == r0 || t == r1 || t == r2;
      numeric[i] = reserved || invalid_score ? -INFINITY : raw;
    }
  }
  if (__syncthreads_or(bad) && !threadIdx.x) atomicExch(invalid + p, 1);
}

// H <= 256: one CTA stages every native tape, validates all token IDs and
// forms the existing certificate packet without scalar readback or nonzero.
__global__ void stage_native_round(
    const int64_t* canvas,
    const bool* frozen,
    const int64_t* proposals,
    const bool* candidates,
    int64_t* fixed,
    bool* fixed_mask,
    int64_t* known,
    bool* holes,
    int64_t* packet,
    int h,
    int vocab
) {
  int p = threadIdx.x;
  bool accepted = false, bad = false, hole = false;
  if (p < h) {
    accepted = candidates[p] && !frozen[p];
    bad = canvas[p] < 0 || canvas[p] >= vocab || proposals[p] < 0 || proposals[p] >= vocab;
    fixed[p] = canvas[p];
    fixed_mask[p] = frozen[p];
    known[p] = frozen[p] ? canvas[p] : proposals[p];
    holes[p] = hole = !(frozen[p] || accepted);
  }
  int count = __syncthreads_count(accepted), invalid = __syncthreads_or(bad),
      empty = __syncthreads_count(hole);
  if (!p) {
    packet[0] = invalid;
    packet[1] = count;
    packet[2] = empty;
  }
}
