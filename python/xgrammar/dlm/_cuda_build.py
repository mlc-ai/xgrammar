"""Build or open the two Torch extensions used by the DLM CUDA sampler."""

import hashlib
import importlib.util
import json
import logging
import os
import platform
import shlex
import shutil
import sys
import sysconfig
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

_NATIVE = Path(__file__).with_name("_native")
_SOURCES = {"bridge": "bridge/stack_bridge.cpp", "map": "cuda/strategy/solver.cu"}
_LOG = logging.getLogger("xgrammar.dlm.cuda")


def _cache_root():
    configured = os.environ.get("XGRAMMAR_DLM_CACHE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    torch_cache = os.environ.get("TORCH_EXTENSIONS_DIR")
    if torch_cache:
        return Path(torch_cache).expanduser().resolve() / "xgrammar-dlm"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "xgrammar-dlm"


def _cache_key():
    if not torch.version.cuda:
        raise RuntimeError("XGrammar DLM CUDA kernels require a CUDA-enabled PyTorch installation.")
    arches = os.environ.get("TORCH_CUDA_ARCH_LIST", "").replace(";", " ").split()
    if not arches:
        arches = [
            "%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())
        ]
    if not arches:
        raise RuntimeError(
            "Set TORCH_CUDA_ARCH_LIST to the deployment GPU architecture "
            "when prewarming without a visible GPU (for example 9.0 for H20)."
        )
    # The runtime image may have neither a compiler nor CUDA_HOME. The Python,
    # Torch and target GPU ABIs, source and build recipe determine this lookup.
    abi = [
        sysconfig.get_config_var("SOABI"),
        sys.platform,
        platform.machine(),
        str(torch.__version__),
        torch.version.git_version,
        torch.version.cuda,
        torch._C._GLIBCXX_USE_CXX11_ABI,
        sorted(set(arches)),
        os.getenv("NVCC_PREPEND_FLAGS"),
        os.getenv("NVCC_APPEND_FLAGS"),
    ]
    h = hashlib.sha256(json.dumps(abi, separators=(",", ":")).encode())
    h.update(Path(__file__).read_bytes())
    for path in sorted(_NATIVE.rglob("*")):
        if path.suffix in (".h", ".hpp", ".cpp", ".cu", ".cuh", ".cc"):
            h.update(path.relative_to(_NATIVE).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()[:32]


def _read_modules(entry):
    if not entry.exists():
        return None
    try:
        manifest = json.loads((entry / "modules.json").read_text())
        if manifest["key"] != entry.name:
            raise ValueError("incompatible key")
        specs = []
        for role in _SOURCES:
            name, filename, digest = manifest["modules"][role]
            prefix = f"xgr_dlm_{role}_{entry.name}"
            suffix = name[len(prefix) :]
            if (
                not name.startswith(prefix)
                or (suffix and not (suffix.startswith("_v") and suffix[2:].isdigit()))
                or Path(filename).name != filename
                or not filename.startswith(name + ".")
            ):
                raise ValueError("invalid extension name")
            path = entry / filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("extension checksum mismatch")
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(filename)
            specs.append(spec)
        modules = []
        for spec in specs:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
        return tuple(modules)
    except (OSError, ImportError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"Cannot load the prewarmed DLM CUDA cache at {entry}: {exc}. "
            "Use a complete cache from a matching build image, or prewarm a fresh directory."
        ) from exc


def _check_toolchain(cuda_home):
    cxx = os.environ.get("CXX") or ("cl" if os.name == "nt" else "c++")
    nvcc = os.environ.get("PYTORCH_NVCC") or str(
        Path(cuda_home or "") / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    )
    missing = []

    def executable(command):
        if shutil.which(command):
            return True
        parts = shlex.split(command, posix=os.name != "nt")
        return bool(parts and shutil.which(parts[0]))

    if not cuda_home or not executable(nvcc):
        missing.append("nvcc (CUDA Toolkit)")
    if not executable(cxx):
        missing.append(f"C++ compiler (CXX={cxx})")
    if not shutil.which("ninja"):
        missing.append("Ninja")
    if missing:
        raise RuntimeError(
            "XGrammar DLM CUDA cache miss; missing "
            + ", ".join(missing)
            + ". Install the CUDA Toolkit, a compatible C++ compiler and Ninja in a devel image, "
            "run python -m xgrammar.dlm.build_cuda there, and copy XGRAMMAR_DLM_CACHE_DIR "
            "to the matching runtime image."
        )


@lru_cache(maxsize=1)
def load_extensions():
    entry = _cache_root() / _cache_key()
    cached = _read_modules(entry)
    if cached is not None:
        return cached
    from filelock import FileLock

    # Torch locks individual builds. This OS lock also serializes publishing
    # the pair, and releases on process exit even if a builder is killed.
    try:
        entry.parent.mkdir(parents=True, exist_ok=True)
        guard = FileLock(str(entry) + ".lock").acquire()
    except OSError as exc:
        raise RuntimeError(
            f"No matching DLM CUDA kernels at {entry}; the cache is not writable. "
            "Prewarm it in a matching devel image with python -m xgrammar.dlm.build_cuda "
            "or select a writable XGRAMMAR_DLM_CACHE_DIR."
        ) from exc
    with guard:
        cached = _read_modules(entry)
        if cached is not None:
            return cached
        from torch.utils.cpp_extension import CUDA_HOME, load

        _check_toolchain(CUDA_HOME)
        _LOG.warning(
            "Compiling xgrammar-dlm CUDA kernels for the first use of this configuration. Cache: %s",
            entry,
        )
        cuda_flags = ["-O3", "--expt-relaxed-constexpr"]
        if torch.version.cuda.startswith("12."):
            header = Path(torch.__file__).parent / "include/torch/csrc/api/include/torch/all.h"
            if header.is_file() and "__cplusplus < 201703L" in header.read_text():
                cuda_flags.append("-std=c++17")
        includes = [str(_NATIVE / d) for d in ("frontier", "bridge", "cuda")]
        with tempfile.TemporaryDirectory(prefix=".building-", dir=entry.parent) as tmp:
            stage = Path(tmp) / "ready"
            stage.mkdir()
            manifest = {}
            for role, source in _SOURCES.items():
                build = Path(tmp) / role
                build.mkdir()
                name = f"xgr_dlm_{role}_{entry.name}"
                # Delay PyInit until both binaries exist. A failed second
                # compile can then be retried in this same Python process.
                load(
                    name=name,
                    sources=[str(_NATIVE / source)],
                    build_directory=str(build),
                    extra_include_paths=includes,
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=cuda_flags if role == "map" else None,
                    with_cuda=True,
                    is_python_module=False,
                )
                (binary,) = [
                    p for p in build.glob(name + "*") if p.suffix in (".so", ".pyd", ".dll")
                ]
                shutil.copyfile(binary, stage / binary.name)
                manifest[role] = [
                    binary.stem,
                    binary.name,
                    hashlib.sha256(binary.read_bytes()).hexdigest(),
                ]
            (stage / "modules.json").write_text(
                json.dumps({"key": entry.name, "modules": manifest}) + "\n"
            )
            stage.rename(entry)
        return _read_modules(entry)
