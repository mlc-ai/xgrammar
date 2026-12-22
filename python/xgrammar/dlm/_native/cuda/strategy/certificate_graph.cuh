#pragma once
// CUDA conditional nodes share an owner. A sequence keeps its own last
// node, so nested DELETE queries can return to their parent without
// mutating or saving global graph-building state.
struct GraphSequence {
  cudaGraph_t graph;
  cudaGraphNode_t tail = nullptr;
  cudaGraphConditionalHandle condition(bool initial = false) {
    cudaGraphConditionalHandle handle;
    C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &handle, graph, initial, initial ? cudaGraphCondAssignDefault : 0
    ));
    return handle;
  }
  void add(
      void* fn, int blocks, int threads, void** args, bool cooperative = false, int bytes = 0
  ) {
    cudaKernelNodeParams params{};
    params.func = fn;
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(threads);
    params.kernelParams = args;
    params.sharedMemBytes = bytes;
    cudaGraphNode_t node;
    C10_CUDA_CHECK(
        cudaGraphAddKernelNode(&node, graph, tail ? &tail : nullptr, tail ? 1 : 0, &params)
    );
    tail = node;
    if (cooperative) {
      cudaKernelNodeAttrValue attr{};
      attr.cooperative = 1;
      C10_CUDA_CHECK(
          cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeCooperative, &attr)
      );
    }
  }
  GraphSequence branch(cudaGraphConditionalHandle handle) {
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeIf;
    params.conditional.size = 1;
    cudaGraphNode_t node;
    C10_CUDA_CHECK(add_graph_node(&node, graph, tail ? &tail : nullptr, tail ? 1 : 0, &params));
    tail = node;
    return {params.conditional.phGraph_out[0]};
  }
};

class ConditionalGraph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  int device = -1;

 public:
  ConditionalGraph() = default;
  ConditionalGraph(const ConditionalGraph&) = delete;
  ConditionalGraph& operator=(const ConditionalGraph&) = delete;
  GraphSequence start() {
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaGraphCreate(&graph, 0));
    return {graph};
  }
  void compile() { C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable, graph, 0)); }
  void launch(cudaStream_t stream) { C10_CUDA_CHECK(cudaGraphLaunch(executable, stream)); }
  ~ConditionalGraph() {
    if (!graph) return;
    try {
      c10::cuda::CUDAGuard guard(device);
      if (executable) cudaGraphExecDestroy(executable);
      cudaGraphDestroy(graph);
    } catch (...) {
    }
  }
};

// Both a proposal certificate and a single-deletion trial traverse the same
// graph. Only the width of the probes and their input validation differ.
struct Reachability {
  CertificateView view{};
  Tensor verdict;
  std::vector<Tensor> buffers;
  void* kernel = nullptr;
  int blocks = 1, shared = 0;
  bool cooperative = false;
  int64_t bytes = 0;

  void prepare(Workspace& w, bool deletion) {
    view = w.certificate();
    auto allocate = [&](int64_t n, torch::ScalarType type) {
      buffers.push_back(w.empty({n}, type));
      bytes += buffers.back().nbytes();
      return buffers.back();
    };
    view.tiles = deletion ? 1 : (w.vocab + 4095) / 4096;
    view.known = allocate(w.h, torch::kInt32).data_ptr<int>();
    view.tile_invalid = allocate(int64_t(w.h) * view.tiles, torch::kInt32).data_ptr<int>();
    verdict = allocate(1, torch::kInt32);
    view.verdict = verdict.data_ptr<int>();
    const char* segmented_setting = std::getenv("DCONSTRAIN_CERTIFICATE_SEGMENTED");
    bool segmented =
        w.edge_mode() && (deletion || !segmented_setting || std::strcmp(segmented_setting, "0"));
    if (!deletion && !segmented && w.c <= 64) {
      kernel = (void*)certificate_fused_small;
      shared = 2 * w.c;
      return;
    }
    int frontier_bytes = 8 * ((w.c + 31) / 32) + w.g;
    if (!deletion && !segmented && w.c <= 512 && frontier_bytes <= 48000) {
      kernel = (void*)certificate_fused_frontier;
      shared = frontier_bytes;
      return;
    }
    cooperative = true;
    view.frontiers = allocate(2LL * w.c, torch::kUInt8).data_ptr<uint8_t>();
    int tiles;
    if (segmented) {
      tiles = (w.job_capacity + 31) / 32;
      const char* flag = std::getenv(
          deletion ? "DCONSTRAIN_DELETE_SPARSE_PREFIX" : "DCONSTRAIN_CERTIFICATE_SPARSE_PREFIX"
      );
      bool sparse = deletion ? !flag || std::strcmp(flag, "0") : flag && !std::strcmp(flag, "1");
      const char* early = std::getenv("DCONSTRAIN_CERTIFICATE_EARLY_EXIT");
      bool stop = !deletion && early && !std::strcmp(early, "1");
      if (stop) view.layer_counts = allocate(w.h + 1, torch::kInt32).data_ptr<int>();
      view.tile_reachable = allocate(w.job_capacity, torch::kUInt8).data_ptr<uint8_t>();
      if (sparse) {
        view.prefix_resume = allocate(2, torch::kInt32).data_ptr<int>();
        view.frontier_ids = allocate(CertificateFrontierCapacity, torch::kInt32).data_ptr<int>();
        shared = CertificateFrontierSharedBytes;
        kernel = stop ? (void*)certificate_walk<8, true, true, true>
                      : (void*)certificate_walk<8, true, false, true>;
      } else {
        kernel = stop ? (void*)certificate_walk<8, true, true> : (void*)certificate_walk<8, true>;
      }
    } else {
      tiles = deletion ? (w.c + 31) / 32 : (w.c + 7) / 8;
      kernel = deletion ? (void*)certificate_walk<8, false> : (void*)certificate_walk<32, false>;
    }
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 256, shared));
    auto props = at::cuda::getDeviceProperties(w.input.get_device());
    TORCH_CHECK(props->cooperativeLaunch && active > 0, "cooperative certificate unavailable");
    blocks = std::max(1, std::min({256, tiles, std::min(2, active) * props->multiProcessorCount}));
  }
  void append(GraphSequence& sequence, cudaGraphConditionalHandle handle) {
    void* args[] = {&view, &handle};
    sequence.add(kernel, blocks, 256, args, cooperative, shared);
  }
};

class CertificateGraph {
 public:
  std::shared_ptr<Workspace> owner;
  Reachability proof;
  Tensor native_packet;
  ConditionalGraph graph;
  CertificateGraph(std::shared_ptr<LeaseOwner> lease, uintptr_t map_graph) : owner(lease->owner) {
    lease->check();
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    proof.prepare(w, false);
    native_packet = w.empty({3}, torch::kInt64);
    proof.view.native_packet = w.prepared_fixed ? native_packet.data_ptr<int64_t>() : nullptr;
    auto root = graph.start();
    auto needed = map_graph ? root.condition(true) : cudaGraphConditionalHandle{};
    proof.append(root, needed);
    if (map_graph) {
      auto branch = root.branch(needed);
      cudaGraphNode_t child;
      C10_CUDA_CHECK(cudaGraphAddChildGraphNode(
          &child, branch.graph, nullptr, 0, reinterpret_cast<cudaGraph_t>(map_graph)
      ));
    }
    graph.compile();
  }
  void replay_into(
      std::shared_ptr<LeaseOwner> lease, Tensor logits, Tensor tokens, Tensor holes, Tensor packet
  ) {
    lease->check();
    TORCH_CHECK(lease->owner == owner, "certificate workspace changed");
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    TORCH_CHECK(stream == w.last_stream, "certificate stream changed");
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "certificate replay inside model capture");
    TORCH_CHECK(
        logits.device() == w.input.device() && logits.scalar_type() == torch::kFloat32 &&
            logits.is_contiguous() && logits.sizes() == w.input.sizes(),
        "certificate logits geometry changed"
    );
    for (const auto& t : {tokens, holes, packet})
      TORCH_CHECK(
          t.device() == w.input.device() && t.is_contiguous(),
          "certificate tape device/layout changed"
      );
    TORCH_CHECK(
        tokens.scalar_type() == torch::kInt64 && tokens.dim() == 1 && tokens.numel() == w.h &&
            holes.scalar_type() == torch::kBool && holes.dim() == 1 && holes.numel() == w.h &&
            packet.scalar_type() == torch::kInt64 && packet.numel() == 3,
        "certificate tape dtype/geometry changed"
    );
    auto& view = proof.view;
    if (w.prepared_fixed && packet.data_ptr() != native_packet.data_ptr())
      native_packet.copy_(packet);
    certificate_classify_validate<<<dim3(view.tiles, w.h), 256, 0, stream>>>(
        view,
        logits.data_ptr<float>(),
        tokens.data_ptr<int64_t>(),
        holes.data_ptr<bool>(),
        packet.data_ptr<int64_t>()
    );
    graph.launch(stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  void run_native(
      std::shared_ptr<LeaseOwner> lease,
      Tensor logits,
      Tensor known,
      Tensor holes,
      Tensor packet,
      Tensor canvas,
      Tensor frozen,
      Tensor proposals,
      Tensor candidates,
      Tensor invalid,
      Tensor output,
      Tensor accepted,
      Tensor receipt,
      Tensor confidence,
      Tensor stage_status
  ) {
    lease->check();
    auto& w = *owner;
    auto& view = proof.view;
    TORCH_CHECK(
        w.prepared_fixed && view.native_packet == native_packet.data_ptr<int64_t>(),
        "native round requires the frozen-aware MAP graph"
    );
    auto vector = [&](const Tensor& t, torch::ScalarType type, int n) {
      TORCH_CHECK(
          t.device() == w.input.device() && t.is_contiguous() && t.dim() == 1 && t.numel() == n &&
              t.scalar_type() == type,
          "native publication dtype/device/shape mismatch"
      );
    };
    vector(canvas, torch::kInt64, w.h);
    vector(frozen, torch::kBool, w.h);
    vector(proposals, torch::kInt64, w.h);
    vector(candidates, torch::kBool, w.h);
    vector(invalid, torch::kInt32, w.h);
    vector(output, torch::kInt64, w.h);
    vector(accepted, torch::kBool, w.h);
    TORCH_CHECK(receipt.numel() == 4 || receipt.numel() == 5, "native receipt size");
    vector(receipt, torch::kInt64, receipt.numel());
    vector(confidence, torch::kFloat32, w.h);
    TORCH_CHECK(
        stage_status.device() == w.input.device() && stage_status.scalar_type() == torch::kInt32 &&
            stage_status.numel() == 1,
        "stage status geometry changed"
    );
    replay_into(lease, logits, known, holes, packet);
    publish_native_round<<<1, 256, 0, w.last_stream>>>(
        view,
        packet.data_ptr<int64_t>(),
        canvas.data_ptr<int64_t>(),
        frozen.data_ptr<bool>(),
        proposals.data_ptr<int64_t>(),
        candidates.data_ptr<bool>(),
        w.out.data_ptr<int64_t>(),
        w.valid.data_ptr<int>(),
        invalid.data_ptr<int>(),
        output.data_ptr<int64_t>(),
        accepted.data_ptr<bool>(),
        receipt.data_ptr<int64_t>(),
        confidence.data_ptr<float>(),
        stage_status.data_ptr<int>(),
        receipt.numel() == 5
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaEventRecord(w.done, w.last_stream));
  }
};
