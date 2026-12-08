"""Compatibility imports for SGLang window helpers."""

if __name__ == "__main__":
    raise SystemExit(
        "Start LLaDA with python -m sglang.launch_server and --dllm-algorithm JointThresholdInDel."
    )


def __getattr__(name):
    if name == "build_llada_algorithm":
        name = "build_algorithm"
    if name in {"build_algorithm", "SGLangWindow", "_Row", "_canvas_positions", "_prompt_tails"}:
        from . import _sglang_window

        return getattr(_sglang_window, name)
    raise AttributeError(name)
