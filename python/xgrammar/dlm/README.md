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

## 2. Building from Source & Prewarming CUDA Extensions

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
XGRAMMAR_BUILD_DLM=1 pytest tests/python/test_dlm_window_backends.py
```

### Prewarming CUDA Kernels for Production Containers

The CPU grammar compiler and window automaton (`_parameters` + `_stack_native`) are compiled ahead of time by CMake. The CUDA window sampler builds two Torch C++/CUDA extensions (`stack_bridge.cpp` and `solver.cu`) on first GPU use and caches them under `XGRAMMAR_DLM_CACHE_DIR` (default `~/.cache/xgrammar-dlm/<abi_key>`, guarded by an OS file lock and SHA-256 manifest verification).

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

Custom diffusion samplers and research hosts can use the Python API directly without engine adapters:

```python
import torch
import xgrammar as xgr
from xgrammar.dlm import GrammarCompiler, ModelOutput

tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer)
compiler = GrammarCompiler(tokenizer_info, horizon=32)

try:
    grammar = compiler.compile_json_schema(schema)  # or compiler.compile_grammar(ebnf_grammar)
    decoder = grammar.new_decoder(stop_at_eos=True)
    try:
        decoder.prepare_block(horizon=32, require_complete=False)
        # Option A: solve an entire block from token scores [width, vocab_size]
        tokens = decoder.solve(scores)
        decoder.commit(tokens.tolist())

        # Option B: project an iterative denoise step (scores, proposed_tokens, candidate_mask)
        # step_result = decoder.step(ModelOutput(logits, proposed, selected), canvas, frozen_mask)
    finally:
        decoder.close()
finally:
    compiler.close()
```

---

## 4. Inference Engine Host Integration (`SGLang` & `vLLM`)

Serving engines discover DLM support through a single lightweight entry point that avoids importing compiler or CUDA modules when a model does not use windowed decoding:

```python
from xgrammar.dlm.window_backends import resolve

provider = resolve(engine, model_type)  # Returns adapter module, or None if unsupported
```

Why keep the window adapters alongside the decoder while keeping engine hooks minimal?
Diffusion window projection—certifying native insert/delete shifts, reusing conditional CUDA graphs across denoising steps, and coordinating speculative block commits—is tightly coupled to `BlockDecoder` state and device buffers, whereas inference engines frequently evolve internal scheduler classes. Exposing narrow step/block hooks in the engines and resolving the provider through `xgrammar.dlm.window_backends.resolve` minimizes engine-side surface area while keeping AR and unconstrained dLLM paths completely decoupled.

If an engine runs on a default XGrammar wheel built without DLM (`ModuleNotFoundError` for `xgrammar.dlm`), unconstrained diffusion requests continue normally and constrained requests report the exact `-Ccmake.define.XGRAMMAR_BUILD_DLM=ON` build command.

### 4.1 SGLang Host Contract (`engine="sglang"`, `model_type="llada2_moe"`)

`resolve("sglang", "llada2_moe")` returns `xgrammar.dlm.adapters.sglang.window`. Upstream SGLang (`JointThresholdInDel` + `GrammarManager`) integrates via four narrow hooks:

1. **Backend creation (`base_grammar_backend.py` / `grammar_manager.py`)**:
   When `uses_llada_window_backend` matches (`grammar_backend == "xgrammar"`, `algorithm == "JointThresholdInDel"`, `model_type == "llada2_moe"`), `create_grammar_backend(..., scheduler=scheduler)` calls:
   ```python
   provider.create_grammar_manager_backend(scheduler, native_factory)
   ```
   which returns a `BaseGrammarBackend` (`JsonBackend`) wrapping XGrammar's `GrammarCompiler` for JSON Schema requests and delegating strict-thinking initialization when configured, while preloading the CUDA extensions on CUDA workers.
2. **Queue & request binding (`dllm/mixin/scheduler.py`)**:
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

*(For the standalone LLaDA release scheduler, `provider.create_release_backend(scheduler, native_factory)` provides the corresponding full-window `CanvasPublication` adapter.)*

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
   - `remove_request` calls `window_backend.release(req_id)` in a `finally` block.
4. **Tile planning & native observation publishing (`DiffusionSampler`)**:
   `DiffusionGemmaWindow.from_sampler(...)` automatically adapts to both vLLM `0.28` (`_pending_logprobs` / proposal-return tuple) and latest `vllm-main` (`discard_window_logprobs` + native Triton `_sample_step_kernel` observations):
   - `window.before_prepare_inputs()` runs in `apply_staged_writes()`.
   - `plan = window.plan(slots, input_batch, wants_logprobs)` prepares the active tile before top-k/top-p mutation.
   - `window.publish(plan, grammar_logits, temp, proposed, (noise, accepted), ...)` projects constrained updates using the host's sampled tokens, random renoise draw, and entropy-bound acceptance mask, while keeping reported top-k/wide logprobs aligned with `states.argmax_canvas`.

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
