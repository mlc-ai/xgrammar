"""Opt-in windowed grammar decoding. Importing this namespace starts no DLM runtime."""

from importlib import import_module

_EXPORTS = {
    "AlgorithmInfo": "algorithm",
    "FastMapSampler": "algorithm",
    "Sampler": "algorithm",
    "SamplerSelection": "algorithm",
    "StepSampler": "algorithm",
    "ModelOutput": "contracts",
    "NativeStepResult": "contracts",
    "BatchStepResult": "contracts",
    "GrammarCompiler": "compiler",
    "Compilation": "_compilation",
    "CompiledGrammar": "compiler",
    "BlockDecoder": "decoder",
    "BatchDecoder": "decoder",
    "BlockCommit": "decoder",
    "NoAcceptingPathError": "contracts",
    "SamplingRound": "runtime",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
