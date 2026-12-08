// Tiled FP32 max-plus over DConstrain's native BLOCK view.
// No host topology export, per-position Python loop, prefix ranks, or FP64 DP.
#ifndef CUB_WRAPPED_NAMESPACE
#define CUB_WRAPPED_NAMESPACE at_cuda_detail
#endif
// clang-format off
#include <ATen/cuda/cub.cuh>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
// clang-format on
#if CUB_MAJOR_VERSION >= 3
#include <cuda/functional>
#endif
// clang-format off
#include <cooperative_groups.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <chrono>
#include <exception>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>
// clang-format on
namespace cub = at_cuda_detail::cub;
#if CUB_MAJOR_VERSION >= 3
using ScoreMaximum = ::cuda::maximum<>;
#else
using ScoreMaximum = cub::Max;
#endif
// CUDA 13 made the optional edge metadata an explicit argument.
static cudaError_t add_graph_node(
    cudaGraphNode_t* node,
    cudaGraph_t graph,
    const cudaGraphNode_t* dependencies,
    size_t count,
    cudaGraphNodeParams* params
) {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(node, graph, dependencies, nullptr, count, params);
#else
  return cudaGraphAddNode(node, graph, dependencies, count, params);
#endif
}
// clang-format off
#include "planner_dma_bridge.h"
#include <cstring>
#include "stable_application_csr.cuh"
// clang-format on
namespace py = pybind11;
using Tensor = torch::Tensor;
namespace {
bool applications_within(const FaDecodePlannerDeviceViewV1& v) {
  const uint64_t limit = v.application_range_count ? v.logical_bytes : v.input_bytes;
  for (auto o :
       {v.application_sources_offset, v.application_targets_offset, v.application_groups_offset})
    if (o % 4 || o > limit || uint64_t(v.application_count) * 4 > limit - o) return false;
  return true;
}
__global__ void expand_ranges(
    const FaDecodeApplicationRangeV1* ranges, unsigned n, int* src, int* dst, int* grp
) {
  for (unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < n;
       i += gridDim.x * (blockDim.x / 32)) {
    auto r = ranges[i];
    for (unsigned j = threadIdx.x % 32; j < r.count; j += 32) {
      src[r.first + j] = r.source + j;
      dst[r.first + j] = r.target + j;
      grp[r.first + j] = r.group;
    }
  }
}
int bind_ranges(const FaDecodePlannerDeviceViewV1* v, uintptr_t stream) {
  if (!v || !v->device_address || !applications_within(*v) ||
      v->application_ranges_offset % alignof(FaDecodeApplicationRangeV1) ||
      v->application_ranges_offset > v->input_bytes ||
      uint64_t(v->application_range_count) * sizeof(FaDecodeApplicationRangeV1) >
          v->input_bytes - v->application_ranges_offset)
    return int(cudaErrorInvalidValue);
  if (!v->application_range_count) return 0;
  auto b = reinterpret_cast<uint8_t*>(v->device_address);
  expand_ranges<<<
      std::min<unsigned>(32768, (v->application_range_count + 7) / 8),
      256,
      0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const FaDecodeApplicationRangeV1*>(b + v->application_ranges_offset),
      v->application_range_count,
      reinterpret_cast<int*>(b + v->application_sources_offset),
      reinterpret_cast<int*>(b + v->application_targets_offset),
      reinterpret_cast<int*>(b + v->application_groups_offset)
  );
  return int(cudaGetLastError());
}
struct Lease {
  FaDecodePlannerDmaBridgeV1* bridge;
  cudaStream_t stream;
  bool active = true;
  Lease(FaDecodePlannerDmaBridgeV1* b, cudaStream_t s) : bridge(b), stream(s) {}
  Lease(const Lease&) = delete;
  ~Lease() {
    if (active &&
        bridge->record_consumption(bridge->context, reinterpret_cast<uintptr_t>(stream)) != 5)
      bridge->abort_consumption(bridge->context, reinterpret_cast<uintptr_t>(stream));
  }
  void finish() {
    active = false;
    int s = bridge->record_consumption(bridge->context, reinterpret_cast<uintptr_t>(stream));
    if (s != 5) bridge->abort_consumption(bridge->context, reinterpret_cast<uintptr_t>(stream));
    TORCH_CHECK(s == 5, "native DINGO consumption failed: ", s);
  }
};

__device__ void better(float score, int id, float& best, int& winner) {
  if (score > best || (score == best && id < winner)) {
    best = score;
    winner = id;
  }
}
__device__ void warp_best(float& score, int& id) {
  for (int offset = 16; offset; offset >>= 1) {
    float s = __shfl_down_sync(0xffffffff, score, offset);
    int j = __shfl_down_sync(0xffffffff, id, offset);
    better(s, j, score, id);
  }
}
}  // namespace

#include "workspace.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { bind_workspace(m); }
