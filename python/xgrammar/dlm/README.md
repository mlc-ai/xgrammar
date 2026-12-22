# Windowed Constrained Decoding for Diffusion LLMs

This directory implements an **opt-in** module that brings exact grammar-constrained decoding (JSON Schema, tool calls, and EBNF) to block- and canvas-based diffusion language models (dLLMs), where multiple positions in a token window are denoised, edited (insert/delete/split), or renoised jointly rather than emitted left-to-right one token at a time.

---

## 1. Packaging & Zero-Impact AR Isolation

This module is strictly opt-in so standard autoregressive (AR) installations pay **zero build, wheel-size, or runtime cost**:

| Build / Install Mode | `XGRAMMAR_BUILD_DLM` | Behavior |
|---|---|---|
| Official PyPI wheels / default `pip install .` | `OFF` (default) | Neither DLM C++ targets (`_stack_native`, `_parameters`) nor `python/xgrammar/dlm/**` are built or copied into the wheel (`pyproject.toml` `[[tool.scikit-build.overrides]]`). `import xgrammar` is 100% unchanged. |
| Source distribution (`sdist`) | N/A | Full `python/xgrammar/dlm/**` sources are included in the `.tar.gz` so downstream users can build with DLM enabled. |
| Opt-in source/wheel/editable build | `ON` / `1` | CMake builds `_stack_native` and `_parameters` and installs `xgrammar/dlm` alongside its CUDA runtime sources. Even when installed, `import xgrammar` does **not** import `xgrammar.dlm`. |

---

## 2. Building from Source & Prewarming the CUDA Extension

### Build & Install with DLM Enabled

```bash
# Recommended: pass the CMake option via pip config-settings (works for wheel, install, and editable -e)
python -m pip install --no-build-isolation -Ccmake.define.XGRAMMAR_BUILD_DLM=ON .

# Editable development install (native libraries are discovered via importlib.metadata;
# note that plain `pip install -e .` without XGRAMMAR_BUILD_DLM=ON exposes the Python tree
# without building native extensions, so `window_backends.resolve` returns None until built)
python -m pip install --no-build-isolation -Ccmake.define.XGRAMMAR_BUILD_DLM=ON -e .

# Or via environment variable (also set XGRAMMAR_BUILD_DLM=ON in CI test jobs
# to guarantee pytest fails rather than skips if a DLM=ON editable build omits binaries)
XGRAMMAR_BUILD_DLM=1 python -m pip install --no-build-isolation .
XGRAMMAR_BUILD_DLM=1 python -m pytest tests/python/test_dlm_window_backends.py tests/python/test_dlm_prefill.py
```

### Prewarming CUDA Kernels for Production Containers

The CPU grammar compiler and window automaton (`_parameters` + `_stack_native`) are compiled ahead of time by CMake. The CUDA window sampler builds one Torch CUDA extension (`solver.cu`) on first GPU use and caches it under `XGRAMMAR_DLM_CACHE_DIR` (default `~/.cache/xgrammar-dlm/<abi_key>`, guarded by an OS file lock and SHA-256 manifest verification).

Rebuild the opt-in wheel when updating the native sources. Remove any `NS_NATIVE_LIBRARY` override pointing to an older stack ABI. The CUDA cache key includes the source files and target architectures.

For production runtime containers that omit `nvcc`, a C++ compiler, or `ninja` (including GPU-less CI build stages), prewarm the cache in the matching `devel` image and copy the cache directory into the runtime image:

```bash
# In the build (devel) image — e.g. SM 9.0 for H100/H20:
XGRAMMAR_DLM_CACHE_DIR=/opt/xgrammar-dlm-cache \
TORCH_CUDA_ARCH_LIST="9.0" \
  python -m xgrammar.dlm.build_cuda

# In the runtime image (no nvcc / compiler required):
export XGRAMMAR_DLM_CACHE_DIR=/opt/xgrammar-dlm-cache
```

---

## 3. Direct Python API

### One complete block without an inference engine

This runnable CPU example constrains an integer and its end marker. The model proposes `2` when only `1` is legal. The host chooses the positions to update and keeps the rest masked. Use `decoder.solve(scores)` for a one-shot full-block MAP query.

```python
import torch
from xgrammar import TokenizerInfo
from xgrammar.dlm import GrammarCompiler, ModelOutput

pieces = [bytes([i]) for i in range(128)] + [b"<eos>", b"<mask>"]
eos, mask = 128, 129
info = TokenizerInfo(pieces, stop_token_ids=[eos])
compiler = GrammarCompiler(info, horizon=2, control_token_ids=[mask])
try:
    job = compiler.prepare_schema({"enum": [1]})
    # Run prompt prefill here. Only the first constrained step needs the result.
    decoder = job.result().new_decoder(stop_at_eos=True)
    try:
        decoder.prepare_block(2, remaining_tokens=2)
        canvas = torch.full((2,), mask, dtype=torch.long)
        scores = torch.zeros(2, len(pieces))
        scores[0, ord("2")] = scores[1, eos] = 5
        proposal = ModelOutput(scores, scores.argmax(-1), torch.tensor([True, False]))
        step = decoder.step(proposal, canvas, canvas != mask, reserved_token_ids=(mask,))
        draft = step.apply_to(canvas)
        tokens, tape, ticket = decoder.seal(scores, draft, (mask,), mask_token_id=mask)
        assert tape == [ord("1"), eos]
        # Publish tokens and update the host KV cache before applying the ticket.
        ticket.apply()
    finally:
        decoder.close()
finally:
    compiler.close()
```

### Overlap CPU compilation with prefill

Keep one compiler per tokenizer and grammar configuration. Call `prepare_schema` at admission. The explicit `submit_json_schema`, `submit_grammar`, `submit_schema` and `submit_tool_calls` methods always request background work on a miss. The corresponding `compile_*` methods are synchronous.

Identical keys share a build, even with `cache_size=0`. Each request needs its own decoder. Dropping a handle leaves other waiters intact. A failed build propagates its error through `result()` and remains retryable. `clear_cache()` prevents an old in-flight build from repopulating the cache. `close()` drains outstanding CPU work before releasing resources.

| Setting | Default | Scope |
| --- | --- | --- |
| `XGRAMMAR_DLM_PREFILL_OVERLAP` | `1` | Set to `0` to make host admission via `prepare_schema` synchronous. |
| `XGRAMMAR_DLM_COMPILE_THREADS` | `8` | Maximum concurrent background builds per pool. Explicit `max_threads` takes precedence. The native planner has its own shared team. |
| `XGRAMMAR_DLM_TOOL_FRONTEND` | `thread` | With overlap enabled, `process` moves Python tool grammar construction to a CPU-only child on POSIX. Token projection stays in the host. |

Use the optional process only after measuring interpreter contention. It shares one worker across the pool, costs extra startup time and memory, and falls back to local compilation if the worker is unavailable. Warm up representative tool schemas before measuring steady-state latency.

---

## 4. Inference Engine Host Integration (`SGLang` & `vLLM`)

Serving engines discover DLM support through a single lightweight entry point that avoids importing compiler or CUDA modules when a model does not use windowed decoding:

```python
from xgrammar.dlm.window_backends import resolve

provider = resolve(engine, model_type)  # Returns adapter module, or None if unsupported
```

If an engine runs on a default XGrammar wheel built without DLM (`ModuleNotFoundError` for `xgrammar.dlm`), unconstrained diffusion requests continue normally and constrained requests report the exact `-Ccmake.define.XGRAMMAR_BUILD_DLM=ON` build command.

### 4.1 SGLang Host Contract (`engine="sglang"`, `model_type="llada2_moe"`)

`resolve("sglang", "llada2_moe")` returns `xgrammar.dlm.adapters.sglang.window`. Upstream SGLang (`JointThresholdInDel` + `GrammarManager`) integrates via four narrow hooks:

1. **Backend creation (`base_grammar_backend.py` / `grammar_manager.py`)**:
   When `uses_llada_window_backend` matches (`grammar_backend == "xgrammar"`, `algorithm == "JointThresholdInDel"`, `model_type == "llada2_moe"`), `create_grammar_backend(..., scheduler=scheduler)` calls:
   ```python
   provider.create_grammar_manager_backend(scheduler, native_factory)
   ```
   which returns a `BaseGrammarBackend` (`JsonBackend`) wrapping XGrammar's `GrammarCompiler` for JSON Schema requests and delegating strict-thinking initialization when configured, while preloading the CUDA extension on CUDA workers.
2. **Queue & request binding (`dllm/mixin/scheduler.py`)**:
   - The backend returns a request handle immediately. Prompt-only blocks advance without resolving it. The first generation window opens a private decoder. The release adapter resolves on the tensor-parallel leader in the host preparation pool.
   - `manager.grammar_backend.resume_dllm_requests(scheduler)` drains ready grammar requests onto the scheduler queue (aborting non-JSON grammar keys with a clear message).
   - `req.grammar.bind_dllm_request(req)` binds each scheduled request weakly to its `JsonWindow` cursor.
3. **Per-step projection (`dllm/algorithm/joint_threshold_indel.py`)**:
   After native token/edit selection in `JointThresholdInDel.step`, if `req.grammar` defines `project_dllm_step`, the algorithm calls:
   ```python
   x, write_positions = grammar.project_dllm_step(
       self, state, curr_input_ids, curr_logits, x, transfer_index
   )
   ```
   Fast-path native proposals (including `DELETE`/`SPLIT` compactions) are certified directly via `decoder.admits_native_claims(...)`; rejected proposals fall back to `decoder.step(...)` projection.
4. **Block sealing (`dllm/algorithm/joint_threshold_indel.py`)**:
   Once a block finishes denoising, `done[i] = grammar.seal_dllm_block(self, states[i], forward_batch, full_logits, i, done[i])` previews/maximizes the final block against the grammar, triggers one extra forward pass if physical tokens were corrected so KV cache stays exact, and commits the cursor.

For the standalone LLaDA release scheduler, `provider.create_release_backend(scheduler, native_factory)` provides the full-window `CanvasPublication` adapter. Pass the effective `max_new_tokens` keyword to the release backend when admitting a JSON request. Numbered tool calls need this budget to compile the correct counter during prefill. Older hosts can still defer the budget check to the first decode window.

### 4.2 vLLM Host Contract (`engine="vllm"`, `model_type="diffusion_gemma"`)

`resolve("vllm", "diffusion_gemma")` returns `xgrammar.dlm.adapters.vllm.window`. Upstream vLLM (`DiffusionGemma` + Model Runner V2) integrates via:

1. **Worker selection & config check (`vllm/model_executor/models/config.py`)**:
   Users opt in per server launch with:
   - `--worker-cls xgrammar.dlm.adapters.vllm.DiffusionGemmaWorker` (standard `fast_map` window solver), or
   - `--worker-cls xgrammar.dlm.adapters.vllm.DiffusionGemmaMaxLegalCommitWorker` (maximum-retention tool-call solver).
   `DiffusionGemmaModelForBlockDiffusionConfig.verify_and_update_config` validates that `xgrammar.dlm` is installed before worker startup (including headless engines).
2. **Input processor lowering (`vllm/v1/engine/input_processor.py`)**:
   `provider.bind_request_processor(input_processor)` wraps `process_inputs` so standard `SamplingParams(structured_outputs=StructuredOutputsParams(json=...))` requests are validated and lowered into `SamplingParams.extra_args["xgrammar_dlm"]` (rejecting incompatible pinned/read-only canvas flags up front with `VLLMValidationError`).
3. **Request lifecycle (`DiffusionGemmaModelState`)**:
   When the worker loads the model, it attaches `state.window_backend = provider.create_window_backend(sampler, model_config)`:
   - `add_request` routes constrained requests through `window_backend.admit(slot, new_req_data, self._add_request)`.
   - The first decode tile resolves only its selected slots. Preempted requests replay their emitted tokens before publishing a cursor. Removing a pending slot leaves shared builds intact.
   - `remove_request` calls `window_backend.release(req_id)` in a `finally` block.
4. **Tile planning & native observation publishing (`DiffusionSampler`)**:
   `DiffusionGemmaWindow.from_sampler(...)` automatically adapts to both vLLM `0.28` (`_pending_logprobs` / proposal-return tuple) and latest `vllm-main` (`discard_window_logprobs` + native Triton `_sample_step_kernel` observations):
   - `window.before_prepare_inputs()` runs in `apply_staged_writes()`.
   - `plan = window.plan(slots, input_batch, wants_logprobs)` prepares the active tile before top-k/top-p mutation.
   - `window.publish(plan, grammar_logits, temp, proposed, (noise, accepted), ...)` projects constrained updates using the host's sampled tokens, random renoise draw, and entropy-bound acceptance mask, while keeping reported top-k/wide logprobs aligned with `states.argmax_canvas`.

### 4.3 Adding another model

| What changes | Adapter responsibility | Shared implementation |
| --- | --- | --- |
| Tokenizer or control IDs | Supply model vocabulary size, physical stops, optional mask and edit IDs to `GrammarCompiler.from_huggingface`. | Byte projection, compilation pool and cache |
| Denoising schedule | Pass scores, proposals and selected positions as `ModelOutput`. Use `step.apply_to(canvas)` for masks or `step.apply_to(noise)` for renoising. | `BlockDecoder.step`, `SamplingRound` for mixed requests and `BatchDecoder` for dense batches |
| Block publication | Pass the actual remaining token budget. After `seal`, forward corrected tokens if needed. Apply the ticket once the matching KV update succeeds. | Grammar checks, MAP repair and cursor updates |
| Resumption | Replay each already emitted block on a fresh decoder with `decoder.replay(ids)`. | Cursor reconstruction without planning historical windows |
| Tool syntax | Register a `ToolFormat` under `_formats/` with its wire builder, optional marker encoding and numbering requirements. | Thread and process frontends, token grouping, CPU and CUDA solvers |

For a masked draft, `seal(..., mask_token_id=mask)` fixes visible positions. Omit the mask argument for a complete, replaceable proposal. Indexed tool calls also require an in-budget stop. Register an engine/model pair in `window_backends.py` only after checking its scheduling and publication hooks. A new host can use the direct API without either engine.

---

## 5. Contributors & Citation

This module is jointly developed by:

- **LLaDA Infra Team**: [Shidong Cao](https://shidongcao.com/), [Yuchen Tian](https://scholar.google.com/citations?user=yfcxbMcAAAAJ), [Kun Chen](https://scholar.google.com/citations?user=K3qrRIgAAAAJ), [Lun Du](https://scholar.google.com/citations?user=3XUANDAAAAAJ), and [Da Zheng](https://zheng-da.github.io/)
- **XGrammar Team**: [Yixin Dong](https://scholar.google.com/citations?user=GcJAM44AAAAJ)
- **Princeton University**: [Wenhao Chai](https://wenhaochai.com/)

### Citation

The context-parameterized transition compilation and window automaton algorithm implemented here is based on **DConstrain** ([arXiv:2610.30920](https://arxiv.org/abs/2610.30920)):

```bibtex
@misc{cao2026dconstraincompilingcontextparameterizedtransitions,
      title={DConstrain: Compiling Context-Parameterized Transitions for Diffusion Language Model Constrained Decoding},
      author={Shidong Cao and Jing Ma and Wenhao Chai and Yuchen Tian and Lun Du and Da Zheng},
      year={2026},
      eprint={2610.30920},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2610.30920},
}
```
