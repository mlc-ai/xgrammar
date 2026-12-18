#pragma once
// The IF body is a clone of the maintained ordinary MAP Graph. A safe branch
// does NOT launch its preparation/LSE/Class/Group/DP nodes at all.
class CertificateGraph {
 public:
  std::shared_ptr<Workspace> owner;
  CertificateView view{};
  uint64_t bound_epoch = 0;
  Tensor native_packet, policy_counters, round_eligible, layer_counts, prefix_resume;
  bool stop_empty = false, profile_layers = false, sparse_prefix = false;
  std::shared_ptr<PosteriorContext> shared_csr;
  Tensor legal_classes, legal_groups, known, bad, control, verdict, frontiers, out_offsets,
      out_permutation, out_columns, out_temp, out_target, out_label, frontier_ids, tile_reachable;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaGraphConditionalHandle handle{};
  std::string mode;
  int blocks = 1;
  uint64_t replays = 0, binds = 0;
  CertificateGraph(
      std::shared_ptr<LeaseOwner> lease, uintptr_t map_graph, std::shared_ptr<PosteriorContext> csr
  )
      : owner(lease->owner), shared_csr(std::move(csr)) {
    TORCH_CHECK(
        shared_csr && shared_csr->owner == owner,
        "certificate and posterior require the same workspace"
    );
    lease->check();
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    auto ints = w.input.options().dtype(torch::kInt32);
    legal_classes = torch::empty({w.k}, ints);
    legal_groups = torch::empty({w.g}, ints);
    known = torch::empty({w.h}, ints);
    bad = torch::empty({w.h, (w.vocab + 4095) / 4096}, ints);
    verdict = torch::empty({}, ints);
    control = torch::empty({2}, ints.dtype(torch::kInt64));
    native_packet = torch::empty({3}, ints.dtype(torch::kInt64));
    frontiers = torch::empty({2, w.c}, ints.dtype(torch::kUInt8));
    view.meta = w.meta.data_ptr<int>();
    view.prepared = w.prepared.data_ptr<int>();
    view.offsets = w.offsets.data_ptr<int>();
    view.permutation = w.permutation.data_ptr<int>();
    view.source = w.sources;
    view.label = w.labels;
    view.terminal = w.terminal;
    view.cells = w.c;
    view.groups = w.g;
    view.classes = w.k;
    view.row_bytes = w.row_bytes;
    view.observed = w.prepared_fixed ? w.fixed_mask.data_ptr<bool>() : nullptr;
    view.strict_native = w.prepared_strict_native;
    view.native_packet = w.prepared_fixed ? native_packet.data_ptr<int64_t>() : nullptr;
    view.horizon = w.h;
    view.mask = w.mask;
    view.vocab = w.vocab;
    view.tiles = (w.vocab + 4095) / 4096;
    view.lookup = w.token_class.data_ptr<int>();
    view.ambiguous = w.frozen_safe.data_ptr<int>();
    view.rows = w.rows;
    view.predicates = w.predicates;
    view.class_offsets = w.classes_offsets.data_ptr<int>();
    view.class_permutation = w.classes_perm.data_ptr<int>();
    view.token_ids = w.owned_tokens.data_ptr<int>();
    view.class_legal = legal_classes.data_ptr<int>();
    view.group_legal = legal_groups.data_ptr<int>();
    view.known = known.data_ptr<int>();
    view.tile_invalid = bad.data_ptr<int>();
    view.verdict = verdict.data_ptr<int>();
    view.control = control.data_ptr<int64_t>();
    view.frontiers = frontiers.data_ptr<uint8_t>();
    const int support_slots = w.g;
    mode = w.c <= 64                                                             ? "single"
           : w.c <= 512 && 8 * int64_t((w.c + 31) / 32) + support_slots <= 48000 ? "frontier"
                                                                                 : "multi32";
    const char* segmented_setting = std::getenv("DCONSTRAIN_CERTIFICATE_SEGMENTED");
    const char* early_setting = std::getenv("DCONSTRAIN_CERTIFICATE_EARLY_EXIT");
    stop_empty = early_setting && std::string(early_setting) == "1";
    const char* prefix_setting = std::getenv("DCONSTRAIN_CERTIFICATE_SPARSE_PREFIX");
    sparse_prefix = (prefix_setting && std::string(prefix_setting) == "1");
    auto segmented_kernel =
        sparse_prefix
            ? (stop_empty ? (profile_layers ? certificate_fused_segmented<true, true, true>
                                            : certificate_fused_segmented<true, false, true>)
                          : (profile_layers ? certificate_fused_segmented<false, true, true>
                                            : certificate_fused_segmented<false, false, true>))
            : (stop_empty ? (profile_layers ? certificate_fused_segmented<true, true, false>
                                            : certificate_fused_segmented<true, false, false>)
                          : (profile_layers ? certificate_fused_segmented<false, true, false>
                                            : certificate_fused_segmented<false, false, false>));
    if (w.edge_mode() && !(segmented_setting && std::string(segmented_setting) == "0")) {
      mode = "segmented";
      tile_reachable = torch::empty({w.job_capacity}, ints.dtype(torch::kUInt8));
      view.jobs_meta = w.job_meta.data_ptr<int>();
      view.job_offsets = w.job_offsets.data_ptr<int>();
      view.job_targets = w.job_targets.data_ptr<int>();
      view.job_begins = w.job_begins.data_ptr<int>();
      view.job_ends = w.job_ends.data_ptr<int>();
      view.heavy_rows = w.job_heavy_rows.data_ptr<int>();
      view.tile_reachable = tile_reachable.data_ptr<uint8_t>();
      if (stop_empty || profile_layers) {
        layer_counts = torch::empty({w.h + 1}, ints);
        view.layer_counts = layer_counts.data_ptr<int>();
      }
      if (sparse_prefix) {
        prefix_resume = torch::empty({2}, ints);
        frontier_ids = torch::empty({CertificateFrontierCapacity}, ints);
        view.prefix_resume = prefix_resume.data_ptr<int>();
        view.frontier_ids = frontier_ids.data_ptr<int>();
        view.target = w.owned_targets.data_ptr<int>();
        view.out_offsets = shared_csr->source_off.data_ptr<int>();
        view.out_perm = shared_csr->source_perm.data_ptr<int>();
      }
      int active = 0;
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active, segmented_kernel, 256, sparse_prefix ? CertificateFrontierSharedBytes : 0
      ));
      auto props = at::cuda::getDeviceProperties(w.input.get_device());
      TORCH_CHECK(props->cooperativeLaunch, "segmented certificate unavailable");
      blocks = std::max(
          1,
          std::min(
              {256,
               (w.job_capacity + 31) / 32,
               2 * props->multiProcessorCount,
               active * props->multiProcessorCount}
          )
      );
    }
    if (mode == "multi32") {
      int active = 0;
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active, certificate_fused_multi_warp<32>, 256, 0
      ));
      auto props = at::cuda::getDeviceProperties(w.input.get_device());
      TORCH_CHECK(props->cooperativeLaunch, "cooperative certificate unavailable");
      blocks = std::max(
          1,
          std::min(
              {256,
               (w.c + 8 - 1) / 8,
               2 * props->multiProcessorCount,
               active * props->multiProcessorCount}
          )
      );
    }
    if (mode == "frontier") {
      w.reserve_csr(w.a, w.c, out_offsets, out_permutation, out_columns, out_temp);
      out_target = torch::empty({w.a}, ints);
      out_label = torch::empty({w.a}, ints);
      view.out_offsets = out_offsets.data_ptr<int>();
      view.out_target = out_target.data_ptr<int>();
      view.out_label = out_label.data_ptr<int>();
    }
    try {
      C10_CUDA_CHECK(cudaGraphCreate(&graph, 0));
      C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault)
      );
      cudaGraphNode_t probe, branch;
      cudaKernelNodeParams params{};
      void* args[] = {&view, &handle};
      if (mode == "segmented")
        params.func = reinterpret_cast<void*>(segmented_kernel);
      else if (mode == "single")
        params.func = reinterpret_cast<void*>(certificate_fused_small);
      else if (mode == "frontier")
        params.func = reinterpret_cast<void*>(certificate_fused_frontier);
      else
        params.func = reinterpret_cast<void*>(certificate_fused_multi_warp<32>);
      params.gridDim = dim3(blocks);
      params.blockDim = dim3(256);
      params.kernelParams = args;
      if (mode == "single") params.sharedMemBytes = 2 * w.c;
      if (mode == "frontier") params.sharedMemBytes = 8 * ((w.c + 31) / 32) + support_slots;
      if (mode == "segmented" && sparse_prefix)
        params.sharedMemBytes = CertificateFrontierSharedBytes;
      C10_CUDA_CHECK(cudaGraphAddKernelNode(&probe, graph, nullptr, 0, &params));
      if (mode == "multi32" || mode == "segmented") {
        cudaKernelNodeAttrValue attr{};
        attr.cooperative = 1;
        C10_CUDA_CHECK(
            cudaGraphKernelNodeSetAttribute(probe, cudaKernelNodeAttributeCooperative, &attr)
        );
      }
      cudaGraphNodeParams conditional{};
      conditional.type = cudaGraphNodeTypeConditional;
      conditional.conditional.handle = handle;
      conditional.conditional.type = cudaGraphCondTypeIf;
      conditional.conditional.size = 1;
      C10_CUDA_CHECK(add_graph_node(&branch, graph, &probe, 1, &conditional));
      if (map_graph) {
        cudaGraphNode_t child;
        C10_CUDA_CHECK(cudaGraphAddChildGraphNode(
            &child,
            conditional.conditional.phGraph_out[0],
            nullptr,
            0,
            reinterpret_cast<cudaGraph_t>(map_graph)
        ));
      }
      C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable, graph, 0));
    } catch (...) {
      if (executable) cudaGraphExecDestroy(executable);
      if (graph) cudaGraphDestroy(graph);
      throw;
    }
  }
  ~CertificateGraph() {
    try {
      c10::cuda::CUDAGuard guard(owner->input.device());
      if (executable) cudaGraphExecDestroy(executable);
      if (graph) cudaGraphDestroy(graph);
    } catch (...) {
    }
  }
  void bind(std::shared_ptr<LeaseOwner> lease) {
    lease->check();
    TORCH_CHECK(lease->owner == owner, "certificate bind owner changed");
    auto& w = *owner;
    c10::cuda::CUDAGuard guard(w.input.device());
    auto stream = at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    TORCH_CHECK(stream == w.last_stream, "certificate bind stream changed");
    if (bound_epoch != lease->epoch) {
      if (mode == "segmented" && sparse_prefix) shared_csr->bind(lease);
      if (mode == "frontier") {
        w.build_csr(
            w.sources,
            w.actual_a,
            w.actual_c,
            w.c,
            out_offsets,
            out_permutation,
            out_columns,
            out_temp,
            stream
        );
        if (w.actual_a)
          reorder_payload<<<(w.actual_a + 255) / 256, 256, 0, stream>>>(
              out_permutation.data_ptr<int>(),
              w.owned_targets.data_ptr<int>(),
              w.labels,
              out_target.data_ptr<int>(),
              out_label.data_ptr<int>(),
              w.actual_a
          );
      }
      certificate_class_legal<<<(w.actual_k + 255) / 256, 256, 0, stream>>>(view);
      certificate_group_legal<<<(w.actual_g + 255) / 256, 256, 0, stream>>>(
          view,
          w.support_offset.data_ptr<int>(),
          w.support_id.data_ptr<int>(),
          reinterpret_cast<uint32_t*>(w.support_bits.data_ptr<int>())
      );
      bound_epoch = lease->epoch;
      ++binds;
    }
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
    bind(lease);
    if (w.prepared_fixed && packet.data_ptr() != native_packet.data_ptr())
      native_packet.copy_(packet);
    certificate_classify_validate<<<dim3(view.tiles, w.h), 256, 0, stream>>>(
        view,
        logits.data_ptr<float>(),
        tokens.data_ptr<int64_t>(),
        holes.data_ptr<bool>(),
        packet.data_ptr<int64_t>()
    );
    C10_CUDA_CHECK(cudaGraphLaunch(executable, stream));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    ++replays;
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
      Tensor counters,
      c10::optional<Tensor> confidence = c10::nullopt,
      c10::optional<Tensor> stage_status = c10::nullopt
  ) {
    lease->check();
    auto& w = *owner;
    TORCH_CHECK(
        w.prepared_fixed && view.observed == w.fixed_mask.data_ptr<bool>(),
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
    TORCH_CHECK(
        counters.numel() == 0 || counters.numel() == 6 || counters.numel() == 7,
        "invalid execution latch geometry"
    );
    vector(counters, torch::kInt64, counters.numel());
    if (confidence) vector(*confidence, torch::kFloat32, w.h);
    if (stage_status)
      TORCH_CHECK(
          stage_status->device() == w.input.device() &&
              stage_status->scalar_type() == torch::kInt32 && stage_status->numel() == 1,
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
        counters.data_ptr<int64_t>(),
        confidence ? confidence->data_ptr<float>() : nullptr,
        stage_status ? stage_status->data_ptr<int>() : nullptr,
        counters.numel() == 7 ? counters.data_ptr<int64_t>() + 6 : nullptr,
        false,
        receipt.numel() == 5
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaEventRecord(w.done, w.last_stream));
  }
};
