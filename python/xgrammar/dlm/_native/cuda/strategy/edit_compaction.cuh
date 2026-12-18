// Transform speculative native actions only. The existing certificate and TP
// commit remain the authority; neither source canvas nor history is written.
__global__ void compact_kernel(
    const int64_t* source,
    const int64_t* source_kind,
    const bool* source_origin,
    int64_t* candidate,
    int64_t* kinds,
    bool* holes,
    bool* candidate_origin,
    int64_t* packet,
    int64_t* summary,
    int count,
    int tail,
    int64_t mask,
    int64_t del,
    int64_t split,
    int64_t editable,
    int64_t active
) {
  __shared__ int64_t tape[128], old_kind[128];
  int i = threadIdx.x;
  if (i < count) {
    tape[i] = candidate[i];
    old_kind[i] = kinds[i];
  }
  __syncthreads();
  if (i) return;
  int deleted = 0, inserted = 0;
  bool protected_move = false;
  int out = 0;
  for (int p = 0; p < count; ++p) {
    int64_t action = tape[p];
    bool writable = source_kind[p] == editable || source_kind[p] == active;
    if (p < tail) {
      candidate[p] = source[p];
      kinds[p] = source_kind[p];
      candidate_origin[p] = source_origin[p];
      ++out;
      continue;
    }
    if ((action == del || action == split) && !writable) protected_move = true;
    if (action == del) {
      ++deleted;
      continue;
    }
    if (action == split) {
      ++inserted;
      if (out < count) {
        candidate[out] = mask;
        kinds[out] = active;
        candidate_origin[out] = false;
      }
      ++out;
      action = source[p];
    }
    if (!writable && out != p) protected_move = true;
    if (out < count) {
      candidate[out] = action;
      kinds[out] = tape[p] == split ? source_kind[p] : old_kind[p];
      candidate_origin[out] = source_origin[p];
    }
    ++out;
  }
  for (int p = out; p < count; ++p) {
    candidate[p] = mask;
    kinds[p] = active;
    candidate_origin[p] = false;
  }
  int remaining = 0;
  for (int p = tail; p < count; ++p) {
    holes[p - tail] = kinds[p] == active;
    remaining += holes[p - tail];
  }
  // Bit 1 meant an unprocessed structural tape. It is now a canonical canvas.
  // Preserve top-k/finite, anti-loop, terminal and capacity fallback reasons.
  packet[0] = (packet[0] & ~int64_t(2)) | (protected_move ? 1 : 0);
  packet[2] = remaining;
  summary[0] = deleted;
  summary[1] = inserted;
  summary[2] = protected_move;
}

// A physical span excludes prompt and out-of-budget positions. All of its
// positions belong to this request. Pass the previous origin tape to the next
// native denoising round only after the Boolean certificate succeeds.
inline void compact_edit(
    Tensor source,
    Tensor source_kind,
    Tensor source_origin,
    Tensor candidate,
    Tensor kinds,
    Tensor holes,
    Tensor next_origin,
    Tensor packet,
    Tensor summary,
    int64_t mask,
    int64_t del,
    int64_t split
) {
  const int h = source.numel();
  TORCH_CHECK(
      h > 0 && h <= 128 && source.is_cuda(),
      "structural edit requires a CUDA window of 1..128 positions"
  );
  for (const auto& t :
       {source, source_kind, source_origin, candidate, kinds, holes, next_origin, packet, summary})
    TORCH_CHECK(
        t.device() == source.device() && t.is_contiguous() && t.dim() == 1,
        "edit workspace geometry"
    );
  for (const auto& t : {source, source_kind, candidate, kinds})
    TORCH_CHECK(t.numel() == h && t.scalar_type() == torch::kInt64, "edit token/kind tape");
  for (const auto& t : {source_origin, holes, next_origin})
    TORCH_CHECK(t.numel() == h && t.scalar_type() == torch::kBool, "edit mask/origin tape");
  TORCH_CHECK(
      packet.numel() == 3 && summary.numel() == 3 && packet.scalar_type() == torch::kInt64 &&
          summary.scalar_type() == torch::kInt64,
      "edit control receipt"
  );
  c10::cuda::CUDAGuard guard(source.device());
  compact_kernel<<<1, 128, 0, at::cuda::getCurrentCUDAStream(source.get_device()).stream()>>>(
      source.data_ptr<int64_t>(),
      source_kind.data_ptr<int64_t>(),
      source_origin.data_ptr<bool>(),
      candidate.data_ptr<int64_t>(),
      kinds.data_ptr<int64_t>(),
      holes.data_ptr<bool>(),
      next_origin.data_ptr<bool>(),
      packet.data_ptr<int64_t>(),
      summary.data_ptr<int64_t>(),
      h,
      0,
      mask,
      del,
      split,
      1,
      2
  );
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
