"""Prewarm the same CUDA extensions used by XGrammar DLM inference."""

import argparse


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set XGRAMMAR_DLM_CACHE_DIR in both images and TORCH_CUDA_ARCH_LIST for GPU-less builds.",
    )
    parser.parse_args()
    from ._cuda_build import _cache_key, _cache_root, load_extensions

    load_extensions()
    print("XGrammar DLM CUDA cache ready:", _cache_root() / _cache_key(), flush=True)


if __name__ == "__main__":
    main()
