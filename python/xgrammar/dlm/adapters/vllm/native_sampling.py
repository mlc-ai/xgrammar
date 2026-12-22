"""Expose the proposal tape inside the pinned, compiled vLLM Gemma sampler."""

import ast
import hashlib
import inspect
import linecache
import textwrap

import torch

SAMPLER_SHA256 = "01230adb501dfcea1e46cefc082cd19d3e5dc606ce7a4b152c5ace58fbe0e6c5"
DISPATCH_SHA256 = "fb387ca7e084d7888e1e6e47bf9593c71cbf1ebb8362e724d5a13b694c88cbdd"


def observed_step(step, compile_fn=None):
    """Retain the native random draws, tensor updates and order within one compiled function."""
    original = inspect.unwrap(step)
    source = textwrap.dedent(inspect.getsource(original))
    if hashlib.sha256(source.encode()).hexdigest() != SAMPLER_SHA256:
        raise RuntimeError("unsupported DiffusionGemma sampler source, expected vLLM 0.28.0+cu129")
    module = ast.parse(source)
    func = module.body[0]
    func.decorator_list = []
    func.name = "_xgrammar_gemma_observed_step"
    # All of these tensors were produced by the original native statements.
    # In particular, moving rand_like/randint out of Inductor changes the seeded RNG stream.
    func.body[-1] = ast.parse(
        "return scaled, log_probs, new_tokens, random_tokens, eb_mask, is_denoise, newly_converged"
    ).body[0]
    source = ast.unparse(ast.fix_missing_locations(module)) + "\n"
    filename = "<xgrammar-diffusion-gemma-sample-step>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(original.__globals__)
    exec(compile(source, filename, "exec"), namespace)
    fn = namespace[func.name]
    return torch.compile(fn, dynamic=True) if compile_fn is None else compile_fn(fn)


def sampler_call(sampler, step):
    """Keep vLLM's tiled dispatch and gather native logprobs for the IDs actually committed."""
    original = type(sampler).__call__
    source = textwrap.dedent(inspect.getsource(original))
    if hashlib.sha256(source.encode()).hexdigest() != DISPATCH_SHA256:
        raise RuntimeError("unsupported DiffusionGemma dispatch, expected vLLM 0.28.0+cu129")
    source = source.replace(
        "argmax_tokens = scaled.argmax(dim=-1)", "argmax_tokens = states.argmax_canvas[tile_slots]"
    )
    # These slot IDs already exist on the CPU in the native tiled dispatcher.
    source = source.replace(
        "max_denoising_steps=float(states.max_denoising_steps),",
        "cpu_slots=decode_slots_np[tile], cpu_lengths=valid_canvas_len_np[tile], cpu_indices=decode_indices_np[tile], "
        "can_defer_thought=(num_reqs == 1 and max_num_logprobs < 0 and not input_batch.has_structured_output_reqs), "
        "max_denoising_steps=float(states.max_denoising_steps),",
    )
    namespace = dict(original.__globals__, _compiled_sample_step=step)
    exec(compile(source, "<xgrammar-diffusion-gemma-dispatch>", "exec"), namespace)
    return namespace[original.__name__].__get__(sampler)
