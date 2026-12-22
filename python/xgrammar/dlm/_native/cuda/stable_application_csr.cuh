#ifndef FA_DECODE_STABLE_APPLICATION_CSR_CUH
#define FA_DECODE_STABLE_APPLICATION_CSR_CUH

// BLOCK preparation shared by MAP, mass/alpha-beta and ordered sampling.
// No Python/Tensor types, host allocation, RNG, or numerical reduction here.
// Equal keys retain the original application order (including duplicates).
// Workspace and outputs belong to the caller until stream completion.
// clang-format off
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace fa_decode::solver {

struct StableCsrWorkspace {
  int32_t* keys = nullptr;
  int32_t* sorted_keys = nullptr;
  int32_t* ordinals = nullptr;
  void* temporary = nullptr;
  size_t temporary_bytes = 0;
  int32_t capacity = 0;
};

inline cudaError_t StableCsrTemporaryBytes(int32_t count, size_t* bytes) {
  if (count < 0 || !bytes) return cudaErrorInvalidValue;
  *bytes = 0;
  if (!count) return cudaSuccess;
  return cub::DeviceRadixSort::SortPairs(
      nullptr,
      *bytes,
      static_cast<const int32_t*>(nullptr),
      static_cast<int32_t*>(nullptr),
      static_cast<const int32_t*>(nullptr),
      static_cast<int32_t*>(nullptr),
      count
  );
}

static __global__ void StableCsrKeys(
    const int32_t* keys,
    int32_t count,
    int32_t cells,
    int32_t* safe_keys,
    int32_t* ordinals,
    int32_t* valid
) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int32_t key = keys[i];
  const bool okay = key >= 0 && key < cells;
  if (!okay) atomicExch(valid, 0);
  safe_keys[i] = okay ? key : 0;
  ordinals[i] = static_cast<int32_t>(i);
}

template <typename Offset>
static __global__ void StableCsrBoundaries(
    const int32_t* sorted_keys, int32_t count, int32_t cells, Offset* offsets
) {
  const int64_t cell = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cell > cells) return;
  int32_t lo = 0, hi = count;
  while (lo < hi) {
    const int32_t mid = lo + (hi - lo) / 2;
    if (sorted_keys[mid] < cell)
      lo = mid + 1;
    else
      hi = mid;
  }
  offsets[cell] = static_cast<Offset>(lo);
}

template <typename Offset>
inline cudaError_t BuildStableApplicationCsr(
    const int32_t* keys,
    int32_t count,
    int32_t cells,
    Offset* offsets,
    int32_t* permutation,
    int32_t* valid,
    StableCsrWorkspace workspace,
    cudaStream_t stream
) {
  if (count < 0 || cells < 0 || !offsets || !valid || workspace.capacity < count ||
      (count && (!cells || !keys || !permutation || !workspace.keys || !workspace.sorted_keys ||
                 !workspace.ordinals || !workspace.temporary)))
    return cudaErrorInvalidValue;
  if (!count) return cudaMemsetAsync(offsets, 0, (size_t(cells) + 1) * sizeof(Offset), stream);
  StableCsrKeys<<<(int64_t(count) + 255) / 256, 256, 0, stream>>>(
      keys, count, cells, workspace.keys, workspace.ordinals, valid
  );
  auto error = cudaGetLastError();
  if (error != cudaSuccess) return error;
  error = cub::DeviceRadixSort::SortPairs(
      workspace.temporary,
      workspace.temporary_bytes,
      workspace.keys,
      workspace.sorted_keys,
      workspace.ordinals,
      permutation,
      count,
      0,
      32,
      stream
  );
  if (error != cudaSuccess) return error;
  StableCsrBoundaries<<<(int64_t(cells) + 256) / 256, 256, 0, stream>>>(
      workspace.sorted_keys, count, cells, offsets
  );
  return cudaGetLastError();
}

}  // namespace fa_decode::solver

#endif
