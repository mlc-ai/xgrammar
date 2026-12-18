"""Lazy request admission for the explicitly selected DiffusionGemma worker."""


class DiffusionGemmaWindowBackend:
    def __init__(self, sampler, model_config, algorithm):
        self.sampler = sampler
        self.model_config = model_config
        self.algorithm = algorithm

    def admit(self, slot, data, add_native):
        if self.model_config is None:
            raise RuntimeError("This diffusion worker has been closed")
        sampler = self.sampler
        if sampler is None:
            return add_native(slot, data)
        if sampler.window is None:
            from vllm.tokenizers import cached_tokenizer_from_config

            from .diffusion_gemma import DiffusionGemmaWindow

            sampler.window = DiffusionGemmaWindow.from_sampler(
                cached_tokenizer_from_config(self.model_config), sampler, self.algorithm
            )
        return sampler.window.admit(slot, data, sampler.req_states.max_model_len, add_native)

    def release(self, rid):
        if self.sampler is not None and self.sampler.window is not None:
            self.sampler.window.release(rid)

    def close(self):
        self.model_config = None
        sampler, self.sampler = self.sampler, None
        if sampler is not None and sampler.window is not None:
            window, sampler.window = sampler.window, None
            window.close()
