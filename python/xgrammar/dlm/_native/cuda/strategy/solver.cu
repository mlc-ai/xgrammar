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
#include <pybind11/numpy.h>
#include "token_partition.hpp"
#include <cstring>
#include "stable_application_csr.cuh"
// clang-format on
namespace py = pybind11;
using Tensor = torch::Tensor;
#include "canvas.cuh"
#include "workspace.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { bind_workspace(m); }
