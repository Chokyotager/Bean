"""High-Throughput In-Process NVRTC Compilation & CUDA Driver API Runtime for Bean (100% Python stdlib).

Provides zero-dependency (`ctypes` only; never imports `torch` or `numpy`) in-process CUDA
compilation via `libnvrtc.so` optimized for sustained evolutionary search across thousands of
distinct candidate kernels:
  - Process-wide cached `libnvrtc.so` / `libcuda.so` handles and persistent per-device
    primary CUDA contexts (`CudaContextPool`).
  - Two-level content-addressed compilation caching: bounded thread-safe in-memory LRU cache
    + atomic persistent disk cache (`~/.cache/bean/nvrtc`) with single-flight deduplication.
  - Zero-header fast path and in-memory virtual headers for common C/math headers to minimize
    repeated filesystem header parsing and avoid unnecessary `nvcc` subprocess creation.
  - Parallel multi-threaded batch compilation (`compile_batch`) and shared-preamble multi-kernel
    fused compilation (`compile_fused_batch`) with automatic per-candidate fault isolation.
  - Bounded GPU module LRU pool (`CudaModulePool`) with deterministic `cuModuleUnload`
    eviction, direct `cuFuncGetAttribute` resource inspection (registers, SMEM, local spills),
    and failure recovery.
  - Stable public `compile`, `load`, `execute`, `inspect`, and `release` APIs on `NvrtcEngine`
    and at module scope, completely independent of PyTorch's C++ extension build process.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union


# CUDA Driver API function attribute constants (`CUfunction_attribute`)
CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4
CU_FUNC_ATTRIBUTE_PTX_VERSION = 5
CU_FUNC_ATTRIBUTE_BINARY_VERSION = 6
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8

# NVRTC status codes
NVRTC_SUCCESS = 0
NVRTC_ERROR_INVALID_OPTION = 5
NVRTC_ERROR_COMPILATION = 6

# Header markers used to detect genuine CUDA include directories
_CUDA_HEADER_MARKERS: Tuple[str, ...] = (
    "cuda_fp16.h",
    "cuda_bf16.h",
    "cuda_fp8.h",
    "mma.h",
)

# Error substrings indicating missing headers or unsupported NVRTC options where nvcc fallback helps
_NVRTC_FALLBACK_PATTERNS: Tuple[str, ...] = (
    "cannot open source file",
    "no such file or directory",
    "could not open source file",
    "invalid option",
    "unrecognized option",
    "unsupported gpu architecture",
    "not defined for architecture",
    "cuda_runtime.h",
    "cudastream_t",
)

# Lightweight in-memory virtual headers for common C/C++ std headers absent from bare NVRTC
_VIRTUAL_STDINT_H = """#pragma once
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t;
typedef long long ptrdiff_t;
typedef unsigned long long uintptr_t;
typedef long long intptr_t;
"""

_VIRTUAL_STDDEF_H = """#pragma once
typedef unsigned long long size_t;
typedef long long ptrdiff_t;
#ifndef NULL
#define NULL 0
#endif
"""

_VIRTUAL_FLOAT_H = """#pragma once
#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38F
#endif
#ifndef FLT_MIN
#define FLT_MIN 1.175494351e-38F
#endif
#ifndef FLT_EPSILON
#define FLT_EPSILON 1.192092896e-07F
#endif
"""

_VIRTUAL_LIMITS_H = """#pragma once
#ifndef INT_MAX
#define INT_MAX 2147483647
#endif
#ifndef INT_MIN
#define INT_MIN (-2147483647 - 1)
#endif
#ifndef UINT_MAX
#define UINT_MAX 0xffffffffU
#endif
"""

_VIRTUAL_MATH_H = """#pragma once
// NVRTC provides CUDA device math builtins (expf, logf, sqrtf, rsqrtf, fmaxf, fminf, etc.) directly.
"""

_VIRTUAL_HEADERS: Dict[str, str] = {
    "stdint.h": _VIRTUAL_STDINT_H,
    "cstdint": _VIRTUAL_STDINT_H,
    "stddef.h": _VIRTUAL_STDDEF_H,
    "cstddef": _VIRTUAL_STDDEF_H,
    "float.h": _VIRTUAL_FLOAT_H,
    "cfloat": _VIRTUAL_FLOAT_H,
    "limits.h": _VIRTUAL_LIMITS_H,
    "climits": _VIRTUAL_LIMITS_H,
    "math.h": _VIRTUAL_MATH_H,
    "cmath": _VIRTUAL_MATH_H,
}

_INCLUDE_DIRECTIVE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_EXTERN_C_GLOBAL_RE = re.compile(
    r'^\s*extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\(',
    re.MULTILINE,
)

# Process-wide cached library & include discovery handles
_LIB_LOCK = threading.Lock()
_CACHED_NVRTC_INFO: Optional[Tuple[Optional[ctypes.CDLL], Optional[str], Optional[Tuple[int, int]]]] = None
_CACHED_CUDA_INFO: Optional[Tuple[Optional[ctypes.CDLL], Optional[str]]] = None
_CACHED_INCLUDE_DIRS: Optional[Tuple[str, ...]] = None


class NvrtcCompileError(RuntimeError):
    """Raised when CUDA compilation via NVRTC (and optional nvcc fallback) fails."""

    def __init__(self, message: str, *, compile_log: str = "", arch: str = "") -> None:
        super().__init__(message)
        self.compile_log = compile_log
        self.arch = arch


class CudaDriverError(RuntimeError):
    """Raised when a CUDA Driver API (`libcuda`) call returns a non-zero CUresult."""

    def __init__(self, func_name: str, code: int, err_name: str = "", err_desc: str = "") -> None:
        detail = f"{func_name} failed with CUresult={code}"
        if err_name:
            detail += f" ({err_name})"
        if err_desc:
            detail += f": {err_desc}"
        super().__init__(detail)
        self.func_name = func_name
        self.code = int(code)
        self.err_name = err_name
        self.err_desc = err_desc


# ============================================================================
# 1. Dynamic Library & Include Path Discovery (Pure stdlib, Zero pip imports)
# ============================================================================

def _site_packages_roots() -> List[Path]:
    """Enumerate Python site-packages directories from stdlib metadata without importing packages."""
    roots: List[Path] = []
    seen: set[str] = set()

    def _add(p: Optional[str]) -> None:
        if not p:
            return
        try:
            rp = str(Path(p).resolve())
        except OSError:
            rp = str(p)
        if rp not in seen and os.path.isdir(rp):
            seen.add(rp)
            roots.append(Path(rp))

    try:
        paths = sysconfig.get_paths()
        _add(paths.get("purelib"))
        _add(paths.get("platlib"))
    except Exception:
        pass
    for entry in sys.path:
        if entry and ("site-packages" in entry or "dist-packages" in entry):
            _add(entry)
    return roots


def _candidate_nvrtc_paths() -> List[str]:
    """Build prioritized list of candidate `libnvrtc` sonames and absolute library paths."""
    candidates: List[str] = []
    seen: set[str] = set()

    def _add(path_or_name: str) -> None:
        if path_or_name and path_or_name not in seen:
            seen.add(path_or_name)
            candidates.append(path_or_name)

    for soname in ("libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"):
        _add(soname)

    cuda_roots: List[Path] = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            cuda_roots.append(Path(val))
    cuda_roots.append(Path("/usr/local/cuda"))

    for root in cuda_roots:
        for sub in ("lib64", "lib", "targets/x86_64-linux/lib"):
            libdir = root / sub
            if not libdir.is_dir():
                continue
            for fn in ("libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"):
                p = libdir / fn
                if p.exists():
                    _add(str(p))
            for m in sorted(glob.glob(str(libdir / "libnvrtc.so.*")), reverse=True):
                if ".alt." not in os.path.basename(m):
                    _add(m)

    for prefix_str in (os.environ.get("CONDA_PREFIX"), sys.prefix):
        if not prefix_str:
            continue
        for sub in ("lib", "targets/x86_64-linux/lib"):
            libdir = Path(prefix_str) / sub
            if not libdir.is_dir():
                continue
            for fn in ("libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"):
                p = libdir / fn
                if p.exists():
                    _add(str(p))
            for m in sorted(glob.glob(str(libdir / "libnvrtc.so.*")), reverse=True):
                if ".alt." not in os.path.basename(m):
                    _add(m)

    for sp in _site_packages_roots():
        nvrtc_dir = sp / "nvidia" / "cuda_nvrtc" / "lib"
        if not nvrtc_dir.is_dir():
            continue
        matches = sorted(glob.glob(str(nvrtc_dir / "libnvrtc.so.*")), reverse=True)
        primary = [m for m in matches if ".alt." not in os.path.basename(m)]
        alt = [m for m in matches if ".alt." in os.path.basename(m)]
        for m in primary + alt:
            _add(m)
        plain = nvrtc_dir / "libnvrtc.so"
        if plain.exists():
            _add(str(plain))

    return candidates


def _configure_nvrtc_cdll(lib: ctypes.CDLL) -> None:
    """Attach exact ctypes signatures to a real `ctypes.CDLL` libnvrtc handle."""
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_size_t = ctypes.c_size_t

    if hasattr(lib, "nvrtcVersion"):
        lib.nvrtcVersion.argtypes = [ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
        lib.nvrtcVersion.restype = c_int
    if hasattr(lib, "nvrtcGetErrorString"):
        lib.nvrtcGetErrorString.argtypes = [c_int]
        lib.nvrtcGetErrorString.restype = c_char_p
    if hasattr(lib, "nvrtcCreateProgram"):
        lib.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_void_p),
            c_char_p,
            c_char_p,
            c_int,
            ctypes.POINTER(c_char_p),
            ctypes.POINTER(c_char_p),
        ]
        lib.nvrtcCreateProgram.restype = c_int
    if hasattr(lib, "nvrtcCompileProgram"):
        lib.nvrtcCompileProgram.argtypes = [c_void_p, c_int, ctypes.POINTER(c_char_p)]
        lib.nvrtcCompileProgram.restype = c_int
    if hasattr(lib, "nvrtcGetProgramLogSize"):
        lib.nvrtcGetProgramLogSize.argtypes = [c_void_p, ctypes.POINTER(c_size_t)]
        lib.nvrtcGetProgramLogSize.restype = c_int
    if hasattr(lib, "nvrtcGetProgramLog"):
        lib.nvrtcGetProgramLog.argtypes = [c_void_p, c_char_p]
        lib.nvrtcGetProgramLog.restype = c_int
    if hasattr(lib, "nvrtcGetCUBINSize"):
        lib.nvrtcGetCUBINSize.argtypes = [c_void_p, ctypes.POINTER(c_size_t)]
        lib.nvrtcGetCUBINSize.restype = c_int
    if hasattr(lib, "nvrtcGetCUBIN"):
        lib.nvrtcGetCUBIN.argtypes = [c_void_p, c_char_p]
        lib.nvrtcGetCUBIN.restype = c_int
    if hasattr(lib, "nvrtcGetPTXSize"):
        lib.nvrtcGetPTXSize.argtypes = [c_void_p, ctypes.POINTER(c_size_t)]
        lib.nvrtcGetPTXSize.restype = c_int
    if hasattr(lib, "nvrtcGetPTX"):
        lib.nvrtcGetPTX.argtypes = [c_void_p, c_char_p]
        lib.nvrtcGetPTX.restype = c_int
    if hasattr(lib, "nvrtcDestroyProgram"):
        lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_void_p)]
        lib.nvrtcDestroyProgram.restype = c_int


def _query_nvrtc_version(lib: Any) -> Optional[Tuple[int, int]]:
    if lib is None or not hasattr(lib, "nvrtcVersion"):
        return None
    try:
        maj = ctypes.c_int(0)
        mn = ctypes.c_int(0)
        rc = int(lib.nvrtcVersion(ctypes.byref(maj), ctypes.byref(mn)))
        if rc == NVRTC_SUCCESS:
            return (int(maj.value), int(mn.value))
    except Exception:
        pass
    return None


def _load_nvrtc_library() -> Tuple[Optional[ctypes.CDLL], Optional[str], Optional[Tuple[int, int]]]:
    global _CACHED_NVRTC_INFO
    with _LIB_LOCK:
        if _CACHED_NVRTC_INFO is not None:
            return _CACHED_NVRTC_INFO
    for cand in _candidate_nvrtc_paths():
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        if not hasattr(lib, "nvrtcCreateProgram") or not hasattr(lib, "nvrtcCompileProgram"):
            continue
        _configure_nvrtc_cdll(lib)
        ver = _query_nvrtc_version(lib)
        info = (lib, cand, ver)
        with _LIB_LOCK:
            _CACHED_NVRTC_INFO = info
        return info
    with _LIB_LOCK:
        _CACHED_NVRTC_INFO = (None, None, None)
    return None, None, None


def _configure_cuda_driver_cdll(lib: ctypes.CDLL) -> None:
    """Attach exact ctypes signatures to a real `ctypes.CDLL` libcuda handle."""
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_uint = ctypes.c_uint

    if hasattr(lib, "cuInit"):
        lib.cuInit.argtypes = [c_uint]
        lib.cuInit.restype = c_int
    if hasattr(lib, "cuDeviceGetCount"):
        lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(c_int)]
        lib.cuDeviceGetCount.restype = c_int
    if hasattr(lib, "cuDeviceGet"):
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
        lib.cuDeviceGet.restype = c_int
    if hasattr(lib, "cuDevicePrimaryCtxRetain"):
        lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(c_void_p), c_int]
        lib.cuDevicePrimaryCtxRetain.restype = c_int
    if hasattr(lib, "cuDevicePrimaryCtxRelease"):
        lib.cuDevicePrimaryCtxRelease.argtypes = [c_int]
        lib.cuDevicePrimaryCtxRelease.restype = c_int
    if hasattr(lib, "cuCtxGetCurrent"):
        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(c_void_p)]
        lib.cuCtxGetCurrent.restype = c_int
    if hasattr(lib, "cuCtxSetCurrent"):
        lib.cuCtxSetCurrent.argtypes = [c_void_p]
        lib.cuCtxSetCurrent.restype = c_int
    if hasattr(lib, "cuCtxGetDevice"):
        lib.cuCtxGetDevice.argtypes = [ctypes.POINTER(c_int)]
        lib.cuCtxGetDevice.restype = c_int
    if hasattr(lib, "cuModuleLoadDataEx"):
        lib.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(c_void_p),
            c_void_p,
            c_uint,
            c_void_p,
            c_void_p,
        ]
        lib.cuModuleLoadDataEx.restype = c_int
    if hasattr(lib, "cuModuleGetFunction"):
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_void_p), c_void_p, c_char_p]
        lib.cuModuleGetFunction.restype = c_int
    if hasattr(lib, "cuFuncSetAttribute"):
        lib.cuFuncSetAttribute.argtypes = [c_void_p, c_int, c_int]
        lib.cuFuncSetAttribute.restype = c_int
    if hasattr(lib, "cuFuncGetAttribute"):
        lib.cuFuncGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, c_void_p]
        lib.cuFuncGetAttribute.restype = c_int
    if hasattr(lib, "cuLaunchKernel"):
        lib.cuLaunchKernel.argtypes = [
            c_void_p,   # f
            c_uint,     # gridDimX
            c_uint,     # gridDimY
            c_uint,     # gridDimZ
            c_uint,     # blockDimX
            c_uint,     # blockDimY
            c_uint,     # blockDimZ
            c_uint,     # sharedMemBytes
            c_void_p,   # hStream
            c_void_p,   # kernelParams
            c_void_p,   # extra
        ]
        lib.cuLaunchKernel.restype = c_int
    if hasattr(lib, "cuStreamSynchronize"):
        lib.cuStreamSynchronize.argtypes = [c_void_p]
        lib.cuStreamSynchronize.restype = c_int
    if hasattr(lib, "cuModuleUnload"):
        lib.cuModuleUnload.argtypes = [c_void_p]
        lib.cuModuleUnload.restype = c_int
    if hasattr(lib, "cuGetErrorName"):
        lib.cuGetErrorName.argtypes = [c_int, ctypes.POINTER(c_char_p)]
        lib.cuGetErrorName.restype = c_int
    if hasattr(lib, "cuGetErrorString"):
        lib.cuGetErrorString.argtypes = [c_int, ctypes.POINTER(c_char_p)]
        lib.cuGetErrorString.restype = c_int


def _load_cuda_driver_library() -> Tuple[Optional[ctypes.CDLL], Optional[str]]:
    global _CACHED_CUDA_INFO
    with _LIB_LOCK:
        if _CACHED_CUDA_INFO is not None:
            return _CACHED_CUDA_INFO
    candidates = [
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    ]
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        if not hasattr(lib, "cuInit") or not hasattr(lib, "cuModuleLoadDataEx"):
            continue
        _configure_cuda_driver_cdll(lib)
        info = (lib, cand)
        with _LIB_LOCK:
            _CACHED_CUDA_INFO = info
        return info
    with _LIB_LOCK:
        _CACHED_CUDA_INFO = (None, None)
    return None, None


def discover_cuda_include_dirs(extra: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    """Auto-discover CUDA include directories containing `cuda_fp16.h`/`cuda_bf16.h`/`cuda_fp8.h`/`mma.h`."""
    global _CACHED_INCLUDE_DIRS
    if extra is None:
        with _LIB_LOCK:
            if _CACHED_INCLUDE_DIRS is not None:
                return _CACHED_INCLUDE_DIRS

    found: List[str] = []
    seen: set[str] = set()

    def _has_cuda_headers(d: Path) -> bool:
        return any((d / hdr).is_file() for hdr in _CUDA_HEADER_MARKERS)

    def _add(p: Path, *, require_marker: bool = True) -> None:
        if not p.is_dir():
            return
        try:
            rp = str(p.resolve())
        except OSError:
            rp = str(p)
        if rp in seen:
            return
        if require_marker and not _has_cuda_headers(p):
            return
        seen.add(rp)
        found.append(rp)

    if extra:
        for e in extra:
            if e:
                _add(Path(e), require_marker=False)

    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            _add(Path(val) / "include")
            _add(Path(val) / "targets" / "x86_64-linux" / "include")

    _add(Path("/usr/local/cuda/include"))
    _add(Path("/usr/local/cuda/targets/x86_64-linux/include"))

    for prefix_str in (os.environ.get("CONDA_PREFIX"), sys.prefix):
        if prefix_str:
            _add(Path(prefix_str) / "targets" / "x86_64-linux" / "include")
            _add(Path(prefix_str) / "include")

    for sp in _site_packages_roots():
        _add(sp / "nvidia" / "cuda_runtime" / "include")
        _add(sp / "nvidia" / "cuda_nvrtc" / "include")

    _add(Path("/usr/include"), require_marker=True)

    result = tuple(found)
    if extra is None:
        with _LIB_LOCK:
            _CACHED_INCLUDE_DIRS = result
    return result


@dataclass(frozen=True)
class NvrtcAvailability:
    """Host availability summary for in-process NVRTC, CUDA Driver API, and `nvcc` fallback."""

    nvrtc_available: bool
    cuda_driver_available: bool
    nvcc_fallback_available: bool
    nvrtc_lib_path: Optional[str]
    cuda_lib_path: Optional[str]
    include_dirs: Tuple[str, ...]
    nvrtc_version: Optional[Tuple[int, int]]


def probe_nvrtc_environment() -> NvrtcAvailability:
    """Probe the local host for `libnvrtc.so`, `libcuda.so`, `nvcc`, and CUDA include paths."""
    nvrtc_lib, nvrtc_path, nvrtc_ver = _load_nvrtc_library()
    cuda_lib, cuda_path = _load_cuda_driver_library()
    nvcc_path = shutil.which("nvcc")
    inc_dirs = discover_cuda_include_dirs()
    return NvrtcAvailability(
        nvrtc_available=(nvrtc_lib is not None),
        cuda_driver_available=(cuda_lib is not None),
        nvcc_fallback_available=(nvcc_path is not None),
        nvrtc_lib_path=nvrtc_path,
        cuda_lib_path=cuda_path,
        include_dirs=inc_dirs,
        nvrtc_version=nvrtc_ver,
    )


# ============================================================================
# 2. Bounded In-Memory LRU Cache & Shared Preamble Batching Helpers
# ============================================================================

@dataclass(frozen=True)
class CacheStats:
    """Snapshot of NVRTC in-memory + disk cache telemetry."""

    memory_entries: int
    memory_bytes: int
    max_memory_entries: int
    max_memory_bytes: int
    memory_hits: int
    disk_hits: int
    misses: int
    evictions: int
    compiles_nvrtc: int
    compiles_nvcc_fallback: int
    fused_batches: int
    fused_candidates: int
    failed_compiles: int


class _BoundedArtifactCache:
    """Thread-safe bounded LRU cache mapping `(cache_key)` -> `(artifact_bytes, artifact_kind, cache_path, compiler_used)`."""

    def __init__(self, max_entries: int = 2048, max_bytes: int = 128 * 1024 * 1024) -> None:
        self.max_entries = max(0, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._store: "OrderedDict[str, Tuple[bytes, Literal['cubin', 'ptx'], str, Literal['nvrtc', 'nvcc_fallback']]]" = OrderedDict()
        self._cur_bytes: int = 0
        self.hits: int = 0
        self.evictions: int = 0

    def get(
        self, key: str
    ) -> Optional[Tuple[bytes, Literal["cubin", "ptx"], str, Literal["nvrtc", "nvcc_fallback"]]]:
        if self.max_entries == 0 or self.max_bytes == 0:
            return None
        with self._lock:
            val = self._store.get(key)
            if val is None:
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return val

    def put(
        self,
        key: str,
        artifact_bytes: bytes,
        artifact_kind: Literal["cubin", "ptx"],
        cache_path: str,
        compiler_used: Literal["nvrtc", "nvcc_fallback"],
    ) -> None:
        if self.max_entries == 0 or self.max_bytes == 0:
            return
        sz = len(artifact_bytes)
        if sz > self.max_bytes:
            return
        with self._lock:
            old = self._store.pop(key, None)
            if old is not None:
                self._cur_bytes -= len(old[0])
            while self._store and (
                len(self._store) >= self.max_entries or self._cur_bytes + sz > self.max_bytes
            ):
                _, ev = self._store.popitem(last=False)
                self._cur_bytes -= len(ev[0])
                self.evictions += 1
            self._store[key] = (artifact_bytes, artifact_kind, cache_path, compiler_used)
            self._cur_bytes += sz

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._cur_bytes = 0

    def snapshot(self) -> Tuple[int, int, int, int]:
        with self._lock:
            return len(self._store), self._cur_bytes, self.hits, self.evictions


def _split_shared_preamble(cu_src: str) -> Optional[Tuple[str, str, str]]:
    """If `cu_src` has a clean `extern \"C\" __global__ void <sym>(...)` entrypoint,
    return `(canonical_preamble, kernel_body, kernel_symbol)` for multi-kernel fused batching.

    Strips per-program comment lines (e.g. `// Program: ... | KernelIR fingerprint: ...`)
    from the preamble key so distinct evolutionary candidates generated by Bean's backend
    share ONE preamble parse per NVRTC batch.
    """
    matches = list(_EXTERN_C_GLOBAL_RE.finditer(cu_src))
    if len(matches) != 1:
        return None
    m = matches[0]
    sym = m.group(1)
    idx = m.start()
    raw_pre = cu_src[:idx]
    body = cu_src[idx:]
    # Reject if body contains `#define` or `#include` that could leak across fused kernels
    if "#define" in body or "#include" in body:
        return None
    # Canonicalize comment-only lines in preamble so fingerprint comments don't prevent fusion
    pre_lines = [
        ln for ln in raw_pre.splitlines()
        if not ln.lstrip().startswith("//")
    ]
    canon_pre = "\n".join(pre_lines).strip()
    return canon_pre, body.strip(), sym


def _select_virtual_headers(cu_src: str) -> Tuple[List[bytes], List[bytes]]:
    """Return `(header_contents, header_names)` for any requested lightweight virtual headers."""
    needed: List[str] = []
    seen: set[str] = set()
    for m in _INCLUDE_DIRECTIVE_RE.finditer(cu_src):
        hdr = m.group(1).strip()
        if hdr in _VIRTUAL_HEADERS and hdr not in seen:
            seen.add(hdr)
            needed.append(hdr)
    if not needed:
        return [], []
    return (
        [_VIRTUAL_HEADERS[h].encode("utf-8") for h in needed],
        [h.encode("utf-8") for h in needed],
    )


# ============================================================================
# 3. NvrtcCompiler: Two-Level Cached, Parallel & Fused-Batch In-Process NVRTC
# ============================================================================

def _normalize_arch_pair(arch: str) -> Tuple[str, str]:
    """Normalize an architecture string into `(sm_arch, compute_arch)` e.g. `('sm_86', 'compute_86')`."""
    raw = (arch or "sm_86").strip().lower()
    if raw.startswith("sm_"):
        suffix = raw[3:]
        return f"sm_{suffix}", f"compute_{suffix}"
    if raw.startswith("compute_"):
        suffix = raw[8:]
        return f"sm_{suffix}", f"compute_{suffix}"
    m = re.match(r"^(\d+[a-z]?)$", raw)
    if m:
        suffix = m.group(1)
        return f"sm_{suffix}", f"compute_{suffix}"
    return raw, raw


@dataclass(frozen=True)
class NvrtcCompileResult:
    """Compiled CUDA artifact (CUBIN or PTX) with cache and provenance metadata."""

    artifact_bytes: bytes
    artifact_kind: Literal["cubin", "ptx"]
    arch: str
    cache_key: str
    cache_path: str
    from_cache: bool
    compiler_used: Literal["nvrtc", "nvcc_fallback"]
    compile_log: str
    compile_time_ms: float
    cache_level: Literal["none", "memory", "disk"] = "none"
    fused_batch_size: int = 1
    kernel_symbol: str = ""


class NvrtcCompiler:
    """High-throughput in-process CUDA compiler via `libnvrtc.so`.

    Features:
      - Two-level content-addressed caching: bounded in-memory LRU + atomic disk cache.
      - Single-flight deduplication under concurrent threads.
      - Zero-header fast path + optional virtual C/math headers to avoid filesystem scanning.
      - Parallel `compile_batch` and shared-preamble `compile_fused_batch` with automatic
        per-candidate fault isolation.
      - Transparent `nvcc` fallback when `libnvrtc` is unavailable or host headers are required.
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        include_dirs: Optional[Sequence[str]] = None,
        nvrtc_lib: Optional[Any] = None,
        allow_nvcc_fallback: bool = True,
        *,
        max_memory_entries: int = 2048,
        max_memory_bytes: int = 128 * 1024 * 1024,
        max_disk_entries: Optional[int] = None,
        use_virtual_headers: bool = True,
        max_workers: Optional[int] = None,
    ) -> None:
        self.cache_dir = Path(
            os.path.expanduser(cache_dir if cache_dir is not None else "~/.cache/bean/nvrtc")
        )
        if include_dirs is None:
            self.include_dirs: Tuple[str, ...] = discover_cuda_include_dirs()
        else:
            self.include_dirs = tuple(str(d) for d in include_dirs if d)
        self.allow_nvcc_fallback = bool(allow_nvcc_fallback)
        self.max_disk_entries = max_disk_entries
        self.use_virtual_headers = bool(use_virtual_headers)
        self._default_workers = (
            max(1, int(max_workers))
            if max_workers is not None
            else max(2, min(8, (os.cpu_count() or 4) // 2 or 2))
        )

        self._mem_cache = _BoundedArtifactCache(
            max_entries=max_memory_entries,
            max_bytes=max_memory_bytes,
        )
        self._stats_lock = threading.Lock()
        self._disk_hits: int = 0
        self._misses: int = 0
        self._compiles_nvrtc: int = 0
        self._compiles_nvcc: int = 0
        self._fused_batches: int = 0
        self._fused_candidates: int = 0
        self._failed_compiles: int = 0

        # Single-flight coordination for identical concurrent keys
        self._inflight_lock = threading.Lock()
        self._inflight: Dict[str, threading.Event] = {}

        # Lazy persistent thread pool for parallel compilation
        self._pool_lock = threading.Lock()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pool_workers: int = 0

        if nvrtc_lib is not None:
            self._nvrtc_lib: Any = nvrtc_lib
            if isinstance(nvrtc_lib, ctypes.CDLL):
                _configure_nvrtc_cdll(nvrtc_lib)
            self._nvrtc_lib_path: Optional[str] = getattr(nvrtc_lib, "_name", "<injected>")
            self._nvrtc_version: Optional[Tuple[int, int]] = _query_nvrtc_version(nvrtc_lib)
        else:
            lib, path, ver = _load_nvrtc_library()
            self._nvrtc_lib = lib
            self._nvrtc_lib_path = path
            self._nvrtc_version = ver

    @property
    def nvrtc_available(self) -> bool:
        return self._nvrtc_lib is not None

    @property
    def nvrtc_version(self) -> Optional[Tuple[int, int]]:
        return self._nvrtc_version

    def _get_pool(self, workers: int) -> ThreadPoolExecutor:
        w = max(1, int(workers))
        with self._pool_lock:
            if self._pool is None or self._pool_workers < w:
                if self._pool is not None:
                    self._pool.shutdown(wait=False)
                self._pool = ThreadPoolExecutor(max_workers=w, thread_name_prefix="bean_nvrtc")
                self._pool_workers = w
            return self._pool

    def shutdown_workers(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
                self._pool_workers = 0

    def clear_memory_cache(self) -> None:
        """Clear the bounded in-memory artifact LRU cache."""
        self._mem_cache.clear()

    def cache_stats(self) -> CacheStats:
        """Return a thread-safe snapshot of compilation & caching telemetry."""
        mem_entries, mem_bytes, mem_hits, evictions = self._mem_cache.snapshot()
        with self._stats_lock:
            return CacheStats(
                memory_entries=mem_entries,
                memory_bytes=mem_bytes,
                max_memory_entries=self._mem_cache.max_entries,
                max_memory_bytes=self._mem_cache.max_bytes,
                memory_hits=mem_hits,
                disk_hits=self._disk_hits,
                misses=self._misses,
                evictions=evictions,
                compiles_nvrtc=self._compiles_nvrtc,
                compiles_nvcc_fallback=self._compiles_nvcc,
                fused_batches=self._fused_batches,
                fused_candidates=self._fused_candidates,
                failed_compiles=self._failed_compiles,
            )

    def compute_cache_key(
        self,
        cu_src: str,
        arch: str,
        extra_flags: Sequence[str] = (),
        target_format: str = "cubin",
    ) -> str:
        """Compute deterministic SHA-256 cache key over `(cu_src, arch, sorted_flags, include_dirs, target_format)`."""
        sm_arch, _ = _normalize_arch_pair(arch)
        sorted_flags = sorted(str(f) for f in extra_flags)
        payload = {
            "cu_src": cu_src,
            "arch": sm_arch,
            "extra_flags": sorted_flags,
            "include_dirs": list(self.include_dirs),
            "target_format": str(target_format).lower(),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _cache_file_path(self, cache_key: str, artifact_kind: Literal["cubin", "ptx"]) -> Path:
        return self.cache_dir / f"{cache_key}.{artifact_kind}"

    def _atomic_write_cache(self, target_path: Path, data: bytes) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_name = f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_path = target_path.parent / tmp_name
        try:
            with open(tmp_path, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        if self.max_disk_entries is not None and self.max_disk_entries > 0:
            self.prune_disk_cache(self.max_disk_entries)

    def prune_disk_cache(self, max_entries: int) -> int:
        """Prune oldest cached `.cubin`/`.ptx` files on disk down to `max_entries`."""
        if max_entries < 0 or not self.cache_dir.is_dir():
            return 0
        files: List[Tuple[float, Path]] = []
        for p in self.cache_dir.iterdir():
            if p.is_file() and p.suffix in (".cubin", ".ptx") and not p.name.startswith("."):
                try:
                    files.append((p.stat().st_mtime, p))
                except OSError:
                    pass
        if len(files) <= max_entries:
            return 0
        files.sort(key=lambda t: t[0])
        removed = 0
        for _, p in files[: len(files) - max_entries]:
            try:
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
        return removed

    def _nvrtc_error_str(self, rc: int) -> str:
        lib = self._nvrtc_lib
        if lib is not None and hasattr(lib, "nvrtcGetErrorString"):
            try:
                raw = lib.nvrtcGetErrorString(ctypes.c_int(int(rc)))
                if isinstance(raw, bytes):
                    return raw.decode("utf-8", errors="replace")
                if isinstance(raw, str):
                    return raw
            except Exception:
                pass
        return f"NVRTC_ERROR_{rc}"

    def _compile_with_nvrtc(
        self,
        cu_src: str,
        *,
        arch: str,
        name: str,
        extra_flags: Sequence[str],
        prefer_cubin: bool,
    ) -> Tuple[bytes, Literal["cubin", "ptx"], str]:
        lib = self._nvrtc_lib
        if lib is None:
            raise NvrtcCompileError("libnvrtc is not loaded", arch=arch)

        sm_arch, compute_arch = _normalize_arch_pair(arch)
        src_bytes = cu_src.encode("utf-8")
        name_bytes = (name or "bean_kernel.cu").encode("utf-8")

        has_includes = bool(_INCLUDE_DIRECTIVE_RE.search(cu_src))
        vhdr_contents: List[bytes] = []
        vhdr_names: List[bytes] = []
        if has_includes and self.use_virtual_headers:
            vhdr_contents, vhdr_names = _select_virtual_headers(cu_src)

        has_std = any(
            str(f).startswith("--std=") or str(f).startswith("-std=")
            for f in extra_flags
        )
        base_flags: List[str] = []
        if not has_std:
            base_flags.append("--std=c++17")
        # Zero-header fast path: omit -I directories when source has no #include directives
        if has_includes:
            for inc in self.include_dirs:
                base_flags.append(f"-I{inc}")
        base_flags.extend(str(f) for f in extra_flags)

        def _run_once(arch_flag: str, want_cubin: bool) -> Tuple[int, bytes, Literal["cubin", "ptx"], str]:
            prog = ctypes.c_void_p(0)
            n_hdrs = len(vhdr_contents)
            if n_hdrs > 0:
                hdr_arr = (ctypes.c_char_p * n_hdrs)(*vhdr_contents)
                nm_arr = (ctypes.c_char_p * n_hdrs)(*vhdr_names)
            else:
                hdr_arr = None
                nm_arr = None
            rc_create = int(
                lib.nvrtcCreateProgram(
                    ctypes.byref(prog),
                    ctypes.c_char_p(src_bytes),
                    ctypes.c_char_p(name_bytes),
                    ctypes.c_int(n_hdrs),
                    hdr_arr,
                    nm_arr,
                )
            )
            if rc_create != NVRTC_SUCCESS:
                raise NvrtcCompileError(
                    f"nvrtcCreateProgram failed ({self._nvrtc_error_str(rc_create)})",
                    arch=arch,
                )
            try:
                all_opts = [f"--gpu-architecture={arch_flag}", *base_flags]
                opt_bytes = [o.encode("utf-8") for o in all_opts]
                opts_arr = (ctypes.c_char_p * len(opt_bytes))(*opt_bytes)
                rc_comp = int(
                    lib.nvrtcCompileProgram(
                        prog,
                        ctypes.c_int(len(opt_bytes)),
                        opts_arr,
                    )
                )

                log_text = ""
                if hasattr(lib, "nvrtcGetProgramLogSize") and hasattr(lib, "nvrtcGetProgramLog"):
                    log_size = ctypes.c_size_t(0)
                    if int(lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))) == NVRTC_SUCCESS:
                        n_log = int(log_size.value)
                        if n_log > 1:
                            log_buf = ctypes.create_string_buffer(n_log)
                            if int(lib.nvrtcGetProgramLog(prog, log_buf)) == NVRTC_SUCCESS:
                                log_text = log_buf.value.decode("utf-8", errors="replace").strip()

                if rc_comp != NVRTC_SUCCESS:
                    return rc_comp, b"", ("cubin" if want_cubin else "ptx"), log_text

                if want_cubin and hasattr(lib, "nvrtcGetCUBINSize") and hasattr(lib, "nvrtcGetCUBIN"):
                    cubin_size = ctypes.c_size_t(0)
                    rc_cs = int(lib.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_size)))
                    if rc_cs == NVRTC_SUCCESS and int(cubin_size.value) > 0:
                        cubin_buf = ctypes.create_string_buffer(int(cubin_size.value))
                        rc_cb = int(lib.nvrtcGetCUBIN(prog, cubin_buf))
                        if rc_cb == NVRTC_SUCCESS:
                            return NVRTC_SUCCESS, bytes(cubin_buf.raw), "cubin", log_text

                ptx_size = ctypes.c_size_t(0)
                rc_ps = int(lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)))
                if rc_ps != NVRTC_SUCCESS or int(ptx_size.value) <= 0:
                    raise NvrtcCompileError(
                        f"nvrtcGetPTXSize failed ({self._nvrtc_error_str(rc_ps)})",
                        compile_log=log_text,
                        arch=arch,
                    )
                ptx_buf = ctypes.create_string_buffer(int(ptx_size.value))
                rc_ptx = int(lib.nvrtcGetPTX(prog, ptx_buf))
                if rc_ptx != NVRTC_SUCCESS:
                    raise NvrtcCompileError(
                        f"nvrtcGetPTX failed ({self._nvrtc_error_str(rc_ptx)})",
                        compile_log=log_text,
                        arch=arch,
                    )
                return NVRTC_SUCCESS, bytes(ptx_buf.raw), "ptx", log_text
            finally:
                try:
                    lib.nvrtcDestroyProgram(ctypes.byref(prog))
                except Exception:
                    pass

        if prefer_cubin:
            rc, artifact, kind, log_text = _run_once(sm_arch, True)
            if rc == NVRTC_SUCCESS:
                return artifact, kind, log_text
            if rc == NVRTC_ERROR_INVALID_OPTION and sm_arch != compute_arch:
                rc2, artifact2, kind2, log_text2 = _run_once(compute_arch, False)
                if rc2 == NVRTC_SUCCESS:
                    return artifact2, kind2, log_text2
                log_text = log_text2 or log_text
                rc = rc2
            raise NvrtcCompileError(
                f"nvrtcCompileProgram failed for {sm_arch} ({self._nvrtc_error_str(rc)}): {log_text}",
                compile_log=log_text,
                arch=sm_arch,
            )

        rc, artifact, kind, log_text = _run_once(compute_arch, False)
        if rc == NVRTC_SUCCESS:
            return artifact, kind, log_text
        raise NvrtcCompileError(
            f"nvrtcCompileProgram failed for {compute_arch} ({self._nvrtc_error_str(rc)}): {log_text}",
            compile_log=log_text,
            arch=compute_arch,
        )

    def _compile_via_nvcc(
        self,
        cu_src: str,
        *,
        arch: str,
        name: str,
        extra_flags: Sequence[str],
        prefer_cubin: bool,
    ) -> Tuple[bytes, Literal["cubin", "ptx"], str]:
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            raise NvrtcCompileError("nvcc fallback requested, but `nvcc` was not found in PATH", arch=arch)

        sm_arch, compute_arch = _normalize_arch_pair(arch)
        kind: Literal["cubin", "ptx"] = "cubin" if prefer_cubin else "ptx"
        arch_flag = sm_arch if prefer_cubin else compute_arch
        has_std = any(
            str(f).startswith("--std=") or str(f).startswith("-std=")
            for f in extra_flags
        )
        safe_name = os.path.basename(name or "bean_kernel.cu")
        if not safe_name.endswith(".cu"):
            safe_name += ".cu"

        with tempfile.TemporaryDirectory(prefix="bean_nvcc_") as td:
            src_path = Path(td) / safe_name
            out_path = Path(td) / f"kernel.{kind}"
            src_path.write_text(cu_src, encoding="utf-8")

            cmd: List[str] = [nvcc, f"--{kind}", f"-arch={arch_flag}"]
            if not has_std:
                cmd.append("--std=c++17")
            for inc in self.include_dirs:
                cmd.append(f"-I{inc}")
            cmd.extend(str(f) for f in extra_flags)
            cmd.extend(["-o", str(out_path), str(src_path)])

            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            log_text = "\n".join(
                s for s in (proc.stdout.strip(), proc.stderr.strip()) if s
            )
            if proc.returncode != 0 or not out_path.exists():
                raise NvrtcCompileError(
                    f"nvcc fallback failed (rc={proc.returncode}) for {arch_flag}: {log_text}",
                    compile_log=log_text,
                    arch=arch_flag,
                )
            return out_path.read_bytes(), kind, log_text

    @staticmethod
    def _should_fallback_to_nvcc(compile_log: str, err_msg: str) -> bool:
        combined = f"{err_msg}\n{compile_log}".lower()
        return any(pat in combined for pat in _NVRTC_FALLBACK_PATTERNS)

    def _lookup_caches(
        self,
        cu_src: str,
        sm_arch: str,
        extra_flags: Sequence[str],
        prefer_cubin: bool,
        t0: float,
    ) -> Optional[NvrtcCompileResult]:
        req_kind: Literal["cubin", "ptx"] = "cubin" if prefer_cubin else "ptx"
        req_key = self.compute_cache_key(cu_src, sm_arch, extra_flags=extra_flags, target_format=req_kind)

        # Level 1: bounded in-memory LRU cache (microsecond hit)
        mem = self._mem_cache.get(req_key)
        if mem is not None:
            art_bytes, art_kind, cpath, comp_used = mem
            return NvrtcCompileResult(
                artifact_bytes=art_bytes,
                artifact_kind=art_kind,
                arch=sm_arch,
                cache_key=req_key,
                cache_path=cpath,
                from_cache=True,
                compiler_used=comp_used,
                compile_log="",
                compile_time_ms=(time.perf_counter() - t0) * 1000.0,
                cache_level="memory",
            )

        if prefer_cubin:
            ptx_key = self.compute_cache_key(cu_src, sm_arch, extra_flags=extra_flags, target_format="ptx")
            mem_ptx = self._mem_cache.get(ptx_key)
            if mem_ptx is not None:
                art_bytes, art_kind, cpath, comp_used = mem_ptx
                return NvrtcCompileResult(
                    artifact_bytes=art_bytes,
                    artifact_kind=art_kind,
                    arch=sm_arch,
                    cache_key=ptx_key,
                    cache_path=cpath,
                    from_cache=True,
                    compiler_used=comp_used,
                    compile_log="",
                    compile_time_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_level="memory",
                )
        else:
            ptx_key = req_key

        # Level 2: atomic persistent disk cache (promotes into L1 memory cache on hit)
        req_path = self._cache_file_path(req_key, req_kind)
        if req_path.is_file() and req_path.stat().st_size > 0:
            data = req_path.read_bytes()
            comp_used_d: Literal["nvrtc", "nvcc_fallback"] = (
                "nvrtc" if self._nvrtc_lib is not None else "nvcc_fallback"
            )
            self._mem_cache.put(req_key, data, req_kind, str(req_path), comp_used_d)
            with self._stats_lock:
                self._disk_hits += 1
            return NvrtcCompileResult(
                artifact_bytes=data,
                artifact_kind=req_kind,
                arch=sm_arch,
                cache_key=req_key,
                cache_path=str(req_path),
                from_cache=True,
                compiler_used=comp_used_d,
                compile_log="",
                compile_time_ms=(time.perf_counter() - t0) * 1000.0,
                cache_level="disk",
            )
        if prefer_cubin:
            ptx_path = self._cache_file_path(ptx_key, "ptx")
            if ptx_path.is_file() and ptx_path.stat().st_size > 0:
                data = ptx_path.read_bytes()
                comp_used_d = "nvrtc" if self._nvrtc_lib is not None else "nvcc_fallback"
                self._mem_cache.put(ptx_key, data, "ptx", str(ptx_path), comp_used_d)
                with self._stats_lock:
                    self._disk_hits += 1
                return NvrtcCompileResult(
                    artifact_bytes=data,
                    artifact_kind="ptx",
                    arch=sm_arch,
                    cache_key=ptx_key,
                    cache_path=str(ptx_path),
                    from_cache=True,
                    compiler_used=comp_used_d,
                    compile_log="",
                    compile_time_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_level="disk",
                )
        return None

    def _compile_uncached_impl(
        self,
        cu_src: str,
        *,
        sm_arch: str,
        name: str,
        extra_flags: Sequence[str],
        prefer_cubin: bool,
    ) -> Tuple[bytes, Literal["cubin", "ptx"], Literal["nvrtc", "nvcc_fallback"], str]:
        if self._nvrtc_lib is not None:
            try:
                art, kind, log = self._compile_with_nvrtc(
                    cu_src,
                    arch=sm_arch,
                    name=name,
                    extra_flags=extra_flags,
                    prefer_cubin=prefer_cubin,
                )
                with self._stats_lock:
                    self._compiles_nvrtc += 1
                return art, kind, "nvrtc", log
            except NvrtcCompileError as exc:
                if (
                    self.allow_nvcc_fallback
                    and shutil.which("nvcc") is not None
                    and self._should_fallback_to_nvcc(exc.compile_log, str(exc))
                ):
                    art, kind, nvcc_log = self._compile_via_nvcc(
                        cu_src,
                        arch=sm_arch,
                        name=name,
                        extra_flags=extra_flags,
                        prefer_cubin=prefer_cubin,
                    )
                    log = (
                        f"[nvrtc fallback triggered: {exc.compile_log or exc}]\n{nvcc_log}"
                        if nvcc_log
                        else f"[nvrtc fallback triggered: {exc.compile_log or exc}]"
                    )
                    with self._stats_lock:
                        self._compiles_nvcc += 1
                    return art, kind, "nvcc_fallback", log
                with self._stats_lock:
                    self._failed_compiles += 1
                raise

        if not self.allow_nvcc_fallback:
            with self._stats_lock:
                self._failed_compiles += 1
            raise NvrtcCompileError(
                "libnvrtc is unavailable and allow_nvcc_fallback=False",
                arch=sm_arch,
            )
        try:
            art, kind, log = self._compile_via_nvcc(
                cu_src,
                arch=sm_arch,
                name=name,
                extra_flags=extra_flags,
                prefer_cubin=prefer_cubin,
            )
        except Exception:
            with self._stats_lock:
                self._failed_compiles += 1
            raise
        with self._stats_lock:
            self._compiles_nvcc += 1
        return art, kind, "nvcc_fallback", log

    def compile(
        self,
        cu_src: str,
        *,
        arch: str = "sm_86",
        name: str = "bean_kernel.cu",
        extra_flags: Sequence[str] = (),
        prefer_cubin: bool = True,
        use_cache: bool = True,
    ) -> NvrtcCompileResult:
        """Compile CUDA source to CUBIN (or PTX) in-process via NVRTC with L1/L2 caching & nvcc fallback."""
        t0 = time.perf_counter()
        sm_arch, _ = _normalize_arch_pair(arch)
        req_kind: Literal["cubin", "ptx"] = "cubin" if prefer_cubin else "ptx"
        req_key = self.compute_cache_key(cu_src, sm_arch, extra_flags=extra_flags, target_format=req_kind)

        # 1. Two-level cache lookup (with single-flight deduplication on concurrent misses)
        if use_cache:
            hit = self._lookup_caches(cu_src, sm_arch, extra_flags, prefer_cubin, t0)
            if hit is not None:
                return hit

            wait_ev: Optional[threading.Event] = None
            own_ev: Optional[threading.Event] = None
            with self._inflight_lock:
                existing = self._inflight.get(req_key)
                if existing is not None:
                    wait_ev = existing
                else:
                    own_ev = threading.Event()
                    self._inflight[req_key] = own_ev

            if wait_ev is not None:
                wait_ev.wait(timeout=120.0)
                hit2 = self._lookup_caches(cu_src, sm_arch, extra_flags, prefer_cubin, t0)
                if hit2 is not None:
                    return hit2
                # Prior waiter failed; fall through and try compiling ourselves
                return self.compile(
                    cu_src,
                    arch=arch,
                    name=name,
                    extra_flags=extra_flags,
                    prefer_cubin=prefer_cubin,
                    use_cache=False,
                )

            try:
                with self._stats_lock:
                    self._misses += 1
                artifact_bytes, artifact_kind, compiler_used, compile_log = self._compile_uncached_impl(
                    cu_src,
                    sm_arch=sm_arch,
                    name=name,
                    extra_flags=extra_flags,
                    prefer_cubin=prefer_cubin,
                )
                final_key = (
                    req_key
                    if artifact_kind == req_kind
                    else self.compute_cache_key(cu_src, sm_arch, extra_flags=extra_flags, target_format=artifact_kind)
                )
                final_path = self._cache_file_path(final_key, artifact_kind)
                self._atomic_write_cache(final_path, artifact_bytes)
                self._mem_cache.put(final_key, artifact_bytes, artifact_kind, str(final_path), compiler_used)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return NvrtcCompileResult(
                    artifact_bytes=artifact_bytes,
                    artifact_kind=artifact_kind,
                    arch=sm_arch,
                    cache_key=final_key,
                    cache_path=str(final_path),
                    from_cache=False,
                    compiler_used=compiler_used,
                    compile_log=compile_log,
                    compile_time_ms=elapsed_ms,
                    cache_level="none",
                )
            finally:
                with self._inflight_lock:
                    self._inflight.pop(req_key, None)
                if own_ev is not None:
                    own_ev.set()

        # Uncached compile path
        with self._stats_lock:
            self._misses += 1
        artifact_bytes, artifact_kind, compiler_used, compile_log = self._compile_uncached_impl(
            cu_src,
            sm_arch=sm_arch,
            name=name,
            extra_flags=extra_flags,
            prefer_cubin=prefer_cubin,
        )
        final_key = (
            req_key
            if artifact_kind == req_kind
            else self.compute_cache_key(cu_src, sm_arch, extra_flags=extra_flags, target_format=artifact_kind)
        )
        final_path = self._cache_file_path(final_key, artifact_kind)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return NvrtcCompileResult(
            artifact_bytes=artifact_bytes,
            artifact_kind=artifact_kind,
            arch=sm_arch,
            cache_key=final_key,
            cache_path=str(final_path),
            from_cache=False,
            compiler_used=compiler_used,
            compile_log=compile_log,
            compile_time_ms=elapsed_ms,
            cache_level="none",
        )

    def compile_batch(
        self,
        items: Sequence[Union[str, Tuple[str, str]]],
        *,
        arch: str = "sm_86",
        extra_flags: Sequence[str] = (),
        prefer_cubin: bool = True,
        use_cache: bool = True,
        max_workers: Optional[int] = None,
        return_exceptions: bool = False,
    ) -> List[Union[NvrtcCompileResult, Exception]]:
        """Compile a batch of CUDA kernel sources concurrently using a persistent thread pool.

        Each item is either a `cu_src: str` or a `(name, cu_src)` tuple. Preserves input order.
        When `return_exceptions=True`, per-candidate compile errors are returned inline as
        `Exception` instances without aborting healthy candidates in the batch.
        """
        norm_items: List[Tuple[str, str]] = [
            (it[0], it[1]) if isinstance(it, tuple) else (f"bean_cand_{i}.cu", str(it))
            for i, it in enumerate(items)
        ]
        if not norm_items:
            return []

        def _do_one(pair: Tuple[str, str]) -> Union[NvrtcCompileResult, Exception]:
            nm, src = pair
            try:
                return self.compile(
                    src,
                    arch=arch,
                    name=nm,
                    extra_flags=extra_flags,
                    prefer_cubin=prefer_cubin,
                    use_cache=use_cache,
                )
            except Exception as exc:
                if return_exceptions:
                    return exc
                raise

        workers = min(len(norm_items), max_workers if max_workers is not None else self._default_workers)
        if workers <= 1:
            return [_do_one(p) for p in norm_items]
        pool = self._get_pool(workers)
        return list(pool.map(_do_one, norm_items))

    def compile_fused_batch(
        self,
        items: Sequence[Union[str, Tuple[str, str]]],
        *,
        arch: str = "sm_86",
        batch_size: int = 16,
        extra_flags: Sequence[str] = (),
        prefer_cubin: bool = True,
        use_cache: bool = True,
        max_workers: Optional[int] = None,
        return_exceptions: bool = False,
    ) -> List[Union[NvrtcCompileResult, Exception]]:
        """Compile multiple evolutionary CUDA candidates by fusing shared-preamble kernels into
        batched NVRTC translation units, amortizing preamble parsing & NVRTC initialization.

        Candidates that share an identical helper preamble and have distinct `extern "C" __global__`
        symbol names are compiled together in chunks of `batch_size` (and chunks run in parallel).
        If any fused chunk fails to compile, automatic fault isolation re-compiles each candidate
        in that chunk individually so one broken candidate never poisons healthy siblings.
        """
        norm_items: List[Tuple[str, str]] = [
            (it[0], it[1]) if isinstance(it, tuple) else (f"bean_cand_{i}.cu", str(it))
            for i, it in enumerate(items)
        ]
        n = len(norm_items)
        if n == 0:
            return []
        eff_bs = max(1, int(batch_size))
        sm_arch, _ = _normalize_arch_pair(arch)
        req_kind: Literal["cubin", "ptx"] = "cubin" if prefer_cubin else "ptx"

        results: List[Optional[Union[NvrtcCompileResult, Exception]]] = [None] * n
        pending_indices: List[int] = []

        # 1. Serve cache hits immediately without triggering any fused compile
        if use_cache:
            for i, (_, src) in enumerate(norm_items):
                t0 = time.perf_counter()
                hit = self._lookup_caches(src, sm_arch, extra_flags, prefer_cubin, t0)
                if hit is not None:
                    results[i] = hit
                else:
                    pending_indices.append(i)
        else:
            pending_indices = list(range(n))

        if not pending_indices:
            return [r for r in results if r is not None]

        # 2. Group uncached candidates by identical canonical preamble, ensuring unique symbols per chunk
        preamble_groups: Dict[str, List[Tuple[int, str, str, str]]] = {}
        fallback_singles: List[int] = []
        for idx in pending_indices:
            _, src = norm_items[idx]
            sp = _split_shared_preamble(src)
            if sp is None or eff_bs == 1:
                fallback_singles.append(idx)
            else:
                canon_pre, body, sym = sp
                preamble_groups.setdefault(canon_pre, []).append((idx, src, body, sym))

        fused_chunks: List[Tuple[str, List[Tuple[int, str, str, str]]]] = []
        for canon_pre, entries in preamble_groups.items():
            cur_chunk: List[Tuple[int, str, str, str]] = []
            cur_syms: set[str] = set()
            for entry in entries:
                _, _, _, sym = entry
                if len(cur_chunk) >= eff_bs or sym in cur_syms:
                    if len(cur_chunk) == 1:
                        fallback_singles.append(cur_chunk[0][0])
                    elif cur_chunk:
                        fused_chunks.append((canon_pre, cur_chunk))
                    cur_chunk = []
                    cur_syms = set()
                cur_chunk.append(entry)
                cur_syms.add(sym)
            if len(cur_chunk) == 1:
                fallback_singles.append(cur_chunk[0][0])
            elif cur_chunk:
                fused_chunks.append((canon_pre, cur_chunk))

        def _compile_single_idx(idx: int) -> Tuple[int, Union[NvrtcCompileResult, Exception]]:
            nm, src = norm_items[idx]
            try:
                return idx, self.compile(
                    src,
                    arch=sm_arch,
                    name=nm,
                    extra_flags=extra_flags,
                    prefer_cubin=prefer_cubin,
                    use_cache=use_cache,
                )
            except Exception as exc:
                if return_exceptions:
                    return idx, exc
                raise

        def _compile_chunk(
            chunk_spec: Tuple[str, List[Tuple[int, str, str, str]]]
        ) -> List[Tuple[int, Union[NvrtcCompileResult, Exception]]]:
            canon_pre, chunk_entries = chunk_spec
            t0 = time.perf_counter()
            fused_src = canon_pre + "\n\n" + "\n\n".join(e[2] for e in chunk_entries) + "\n"
            batch_name = f"bean_fused_{len(chunk_entries)}.cu"
            try:
                art_bytes, art_kind, comp_used, comp_log = self._compile_uncached_impl(
                    fused_src,
                    sm_arch=sm_arch,
                    name=batch_name,
                    extra_flags=extra_flags,
                    prefer_cubin=prefer_cubin,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_cand_ms = elapsed_ms / max(1, len(chunk_entries))
                fused_key = self.compute_cache_key(
                    fused_src, sm_arch, extra_flags=extra_flags, target_format=art_kind
                )
                fused_path = self._cache_file_path(fused_key, art_kind)
                if use_cache:
                    self._atomic_write_cache(fused_path, art_bytes)
                with self._stats_lock:
                    self._fused_batches += 1
                    self._fused_candidates += len(chunk_entries)
                    self._misses += len(chunk_entries)

                out_pairs: List[Tuple[int, Union[NvrtcCompileResult, Exception]]] = []
                for idx, orig_src, _, sym in chunk_entries:
                    cand_key = self.compute_cache_key(
                        orig_src, sm_arch, extra_flags=extra_flags, target_format=art_kind
                    )
                    if use_cache:
                        # Store shared super-module in L1 memory cache under both candidate key and fused key
                        self._mem_cache.put(cand_key, art_bytes, art_kind, str(fused_path), comp_used)
                    out_pairs.append((
                        idx,
                        NvrtcCompileResult(
                            artifact_bytes=art_bytes,
                            artifact_kind=art_kind,
                            arch=sm_arch,
                            cache_key=fused_key,
                            cache_path=str(fused_path),
                            from_cache=False,
                            compiler_used=comp_used,
                            compile_log=comp_log,
                            compile_time_ms=per_cand_ms,
                            cache_level="none",
                            fused_batch_size=len(chunk_entries),
                            kernel_symbol=sym,
                        ),
                    ))
                return out_pairs
            except Exception:
                # Fault isolation: compile each candidate in the failed fused chunk individually
                isolated: List[Tuple[int, Union[NvrtcCompileResult, Exception]]] = []
                for idx, _, _, _ in chunk_entries:
                    isolated.append(_compile_single_idx(idx))
                return isolated

        # 3. Execute chunks and singletons concurrently on the persistent thread pool
        total_jobs = len(fused_chunks) + len(fallback_singles)
        workers = min(total_jobs, max_workers if max_workers is not None else self._default_workers)
        if workers <= 1:
            for ch in fused_chunks:
                for idx, res in _compile_chunk(ch):
                    results[idx] = res
            for idx in fallback_singles:
                _, res = _compile_single_idx(idx)
                results[idx] = res
        else:
            pool = self._get_pool(workers)
            futs = [pool.submit(_compile_chunk, ch) for ch in fused_chunks]
            single_futs = [pool.submit(_compile_single_idx, idx) for idx in fallback_singles]
            for f in futs:
                for idx, res in f.result():
                    results[idx] = res
            for f in single_futs:
                idx, res = f.result()
                results[idx] = res

        return [r for r in results if r is not None]


# ============================================================================
# 4. Shared CUDA Context Pool, Direct Driver Module & Bounded Module LRU Pool
# ============================================================================

@dataclass(frozen=True)
class KernelResourceInfo:
    """Hardware resource attributes queried directly via `cuFuncGetAttribute`."""

    func_name: str
    num_regs: int
    shared_size_bytes: int
    const_size_bytes: int
    local_size_bytes: int
    max_threads_per_block: int
    ptx_version: int
    binary_version: int
    max_dynamic_shared_size_bytes: int

    @property
    def has_spills(self) -> bool:
        return self.local_size_bytes > 0


class CudaContextPool:
    """Process-wide per-device primary CUDA context pool eliminating retain/release thrashing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inited_libs: set[int] = set()
        self._contexts: Dict[Tuple[int, int], Tuple[Any, int, ctypes.c_void_p]] = {}

    @staticmethod
    def _check(lib: Any, rc: int, func_name: str) -> None:
        code = int(rc)
        if code == 0:
            return
        err_name = ""
        err_desc = ""
        if hasattr(lib, "cuGetErrorName"):
            try:
                p = ctypes.c_char_p(None)
                if int(lib.cuGetErrorName(ctypes.c_int(code), ctypes.byref(p))) == 0 and p.value:
                    err_name = p.value.decode("utf-8", errors="replace")
            except Exception:
                pass
        if hasattr(lib, "cuGetErrorString"):
            try:
                p = ctypes.c_char_p(None)
                if int(lib.cuGetErrorString(ctypes.c_int(code), ctypes.byref(p))) == 0 and p.value:
                    err_desc = p.value.decode("utf-8", errors="replace")
            except Exception:
                pass
        raise CudaDriverError(func_name, code, err_name=err_name, err_desc=err_desc)

    def ensure_current(self, lib: Any, device_index: int = 0) -> None:
        dev_i = int(device_index)
        lib_id = id(lib)
        with self._lock:
            if lib_id not in self._inited_libs:
                self._check(lib, lib.cuInit(ctypes.c_uint(0)), "cuInit")
                self._inited_libs.add(lib_id)

            # Fast path: if calling thread already has an active context on the target device, reuse it!
            cur_ctx = ctypes.c_void_p(0)
            if hasattr(lib, "cuCtxGetCurrent"):
                self._check(lib, lib.cuCtxGetCurrent(ctypes.byref(cur_ctx)), "cuCtxGetCurrent")
            if cur_ctx.value:
                if hasattr(lib, "cuCtxGetDevice"):
                    cur_dev = ctypes.c_int(-1)
                    if int(lib.cuCtxGetDevice(ctypes.byref(cur_dev))) == 0 and int(cur_dev.value) == dev_i:
                        return
                else:
                    return

            key = (lib_id, dev_i)
            entry = self._contexts.get(key)
            if entry is None:
                dev = ctypes.c_int(dev_i)
                if hasattr(lib, "cuDeviceGet"):
                    self._check(lib, lib.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(dev_i)), "cuDeviceGet")
                ctx = ctypes.c_void_p(0)
                self._check(lib, lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
                entry = (lib, int(dev.value), ctx)
                self._contexts[key] = entry
            if hasattr(lib, "cuCtxSetCurrent"):
                self._check(lib, lib.cuCtxSetCurrent(entry[2]), "cuCtxSetCurrent")

    def active_devices(self) -> List[int]:
        with self._lock:
            return sorted({dev_i for (_, dev_i) in self._contexts})

    def release_all(self) -> None:
        with self._lock:
            items = list(self._contexts.values())
            self._contexts.clear()
        for lib, dev_val, _ in items:
            if hasattr(lib, "cuDevicePrimaryCtxRelease"):
                try:
                    lib.cuDevicePrimaryCtxRelease(ctypes.c_int(dev_val))
                except Exception:
                    pass


_GLOBAL_CTX_POOL = CudaContextPool()


class _DualLoadDescriptor:
    """Allows `CudaDriverModule.load(...)` to be called both on the class and on an instance."""

    def __init__(self, func: Any) -> None:
        self._func = func

    def __get__(self, instance: Optional["CudaDriverModule"], owner: type) -> Any:
        if instance is None:
            def _class_load(
                artifact_bytes: bytes,
                *,
                device_index: int = 0,
                cuda_lib: Optional[Any] = None,
            ) -> "CudaDriverModule":
                mod = owner(cuda_lib=cuda_lib)
                return self._func(mod, artifact_bytes, device_index=device_index)

            return _class_load

        def _inst_load(
            artifact_bytes: bytes,
            *,
            device_index: int = 0,
        ) -> "CudaDriverModule":
            return self._func(instance, artifact_bytes, device_index=device_index)

        return _inst_load


def _marshal_kernel_arg(arg: Any) -> Any:
    """Convert a Python/ctypes kernel argument into a concrete ctypes storage object."""
    if isinstance(arg, (ctypes._SimpleCData, ctypes.Structure, ctypes.Array)):
        return arg
    if arg is None:
        return ctypes.c_void_p(0)
    data_ptr = getattr(arg, "data_ptr", None)
    if callable(data_ptr):
        return ctypes.c_void_p(int(data_ptr()))
    if isinstance(arg, bool):
        return ctypes.c_int(1 if arg else 0)
    if isinstance(arg, int):
        if -0x80000000 <= arg <= 0x7FFFFFFF:
            return ctypes.c_int(arg)
        return ctypes.c_void_p(arg)
    if isinstance(arg, float):
        return ctypes.c_float(arg)
    raise TypeError(
        f"Unsupported CUDA kernel argument type {type(arg).__name__!r}; "
        "pass a ctypes scalar/c_void_p, int, float, or tensor with .data_ptr()"
    )


def _coerce_stream_void_p(stream: Any) -> ctypes.c_void_p:
    if isinstance(stream, ctypes.c_void_p):
        return stream
    if stream is None:
        return ctypes.c_void_p(0)
    raw_stream = getattr(stream, "cuda_stream", None)
    if raw_stream is not None:
        return ctypes.c_void_p(int(raw_stream))
    return ctypes.c_void_p(int(stream))


class CudaDriverModule:
    """Direct CUDA Driver API (`libcuda.so`) module wrapper supporting context pooling & mocks."""

    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES

    def __init__(
        self,
        cuda_lib: Optional[Any] = None,
        *,
        use_context_pool: Optional[bool] = None,
    ) -> None:
        if cuda_lib is not None:
            self._lib: Any = cuda_lib
            if isinstance(cuda_lib, ctypes.CDLL):
                _configure_cuda_driver_cdll(cuda_lib)
            # Injected mocks default to direct per-instance context calls to preserve exact mock call logs
            self._use_context_pool = bool(use_context_pool) if use_context_pool is not None else isinstance(cuda_lib, ctypes.CDLL)
        else:
            lib, _ = _load_cuda_driver_library()
            if lib is None:
                raise CudaDriverError("dlopen(libcuda)", -1, "CUDA_DRIVER_NOT_FOUND", "libcuda.so not found")
            self._lib = lib
            self._use_context_pool = True if use_context_pool is None else bool(use_context_pool)

        self._module: Optional[ctypes.c_void_p] = None
        self._func_cache: Dict[str, ctypes.c_void_p] = {}
        self._smem_attr_cache: Dict[int, int] = {}
        self._device_index: int = 0
        self._retained_device: Optional[int] = None
        self._unloaded: bool = False
        self._artifact_size_bytes: int = 0

    def _check(self, rc: int, func_name: str) -> None:
        CudaContextPool._check(self._lib, rc, func_name)

    def _ensure_context(self, device_index: int) -> None:
        if self._use_context_pool:
            _GLOBAL_CTX_POOL.ensure_current(self._lib, device_index)
            return

        self._check(self._lib.cuInit(ctypes.c_uint(0)), "cuInit")

        cur_ctx = ctypes.c_void_p(0)
        if hasattr(self._lib, "cuCtxGetCurrent"):
            self._check(self._lib.cuCtxGetCurrent(ctypes.byref(cur_ctx)), "cuCtxGetCurrent")

        need_retain = not bool(cur_ctx.value)
        if not need_retain and hasattr(self._lib, "cuCtxGetDevice"):
            cur_dev = ctypes.c_int(-1)
            rc_dev = int(self._lib.cuCtxGetDevice(ctypes.byref(cur_dev)))
            if rc_dev == 0 and int(cur_dev.value) != int(device_index):
                need_retain = True

        if need_retain:
            dev = ctypes.c_int(int(device_index))
            if hasattr(self._lib, "cuDeviceGet"):
                self._check(self._lib.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(int(device_index))), "cuDeviceGet")
            ctx = ctypes.c_void_p(0)
            self._check(
                self._lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev),
                "cuDevicePrimaryCtxRetain",
            )
            if hasattr(self._lib, "cuCtxSetCurrent"):
                self._check(self._lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            self._retained_device = int(dev.value)

    def _load_impl(self, artifact_bytes: bytes, *, device_index: int = 0) -> "CudaDriverModule":
        if not artifact_bytes:
            raise ValueError("artifact_bytes must be non-empty CUBIN or PTX bytes")
        if self._module is not None:
            self.unload()

        self._unloaded = False
        self._device_index = int(device_index)
        self._ensure_context(self._device_index)

        payload = artifact_bytes
        if not payload.startswith(b"\x7fELF") and not payload.endswith(b"\x00"):
            payload = payload + b"\x00"
        image_buf = ctypes.create_string_buffer(payload, len(payload))

        mod_handle = ctypes.c_void_p(0)
        self._check(
            self._lib.cuModuleLoadDataEx(
                ctypes.byref(mod_handle),
                ctypes.cast(image_buf, ctypes.c_void_p),
                ctypes.c_uint(0),
                None,
                None,
            ),
            "cuModuleLoadDataEx",
        )
        self._module = mod_handle
        self._artifact_size_bytes = len(artifact_bytes)
        self._func_cache.clear()
        self._smem_attr_cache.clear()
        return self

    load = _DualLoadDescriptor(_load_impl)

    @property
    def is_loaded(self) -> bool:
        return self._module is not None and not self._unloaded

    @property
    def artifact_size_bytes(self) -> int:
        return self._artifact_size_bytes

    def get_function(self, func_name: str) -> ctypes.c_void_p:
        """Resolve and cache a `CUfunction` handle by symbol name from the loaded module."""
        if not self.is_loaded or self._module is None:
            raise CudaDriverError("cuModuleGetFunction", -1, "MODULE_NOT_LOADED", "Module is not loaded")
        cached = self._func_cache.get(func_name)
        if cached is not None:
            return cached

        self._ensure_context(self._device_index)
        fn = ctypes.c_void_p(0)
        self._check(
            self._lib.cuModuleGetFunction(
                ctypes.byref(fn),
                self._module,
                ctypes.c_char_p(func_name.encode("utf-8")),
            ),
            f"cuModuleGetFunction({func_name})",
        )
        self._func_cache[func_name] = fn
        return fn

    def inspect(self, func_name: str) -> KernelResourceInfo:
        """Query exact hardware resource attributes for `func_name` via `cuFuncGetAttribute`."""
        fn = self.get_function(func_name)
        if not hasattr(self._lib, "cuFuncGetAttribute"):
            raise CudaDriverError(
                "cuFuncGetAttribute", -1, "SYMBOL_NOT_FOUND", "cuFuncGetAttribute unavailable on cuda_lib"
            )

        def _get_attr(attr_id: int) -> int:
            val = ctypes.c_int(0)
            self._check(
                self._lib.cuFuncGetAttribute(ctypes.byref(val), ctypes.c_int(attr_id), fn),
                f"cuFuncGetAttribute({attr_id})",
            )
            return int(val.value)

        return KernelResourceInfo(
            func_name=func_name,
            num_regs=_get_attr(CU_FUNC_ATTRIBUTE_NUM_REGS),
            shared_size_bytes=_get_attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
            const_size_bytes=_get_attr(CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES),
            local_size_bytes=_get_attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            max_threads_per_block=_get_attr(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
            ptx_version=_get_attr(CU_FUNC_ATTRIBUTE_PTX_VERSION),
            binary_version=_get_attr(CU_FUNC_ATTRIBUTE_BINARY_VERSION),
            max_dynamic_shared_size_bytes=_get_attr(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES),
        )

    def set_max_dynamic_smem(self, func_handle: Any, smem_bytes: int) -> None:
        """Configure `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` (= 8) for a kernel function."""
        fn = self.get_function(func_handle) if isinstance(func_handle, str) else func_handle
        n_bytes = int(smem_bytes)
        if n_bytes < 0:
            raise ValueError(f"smem_bytes must be >= 0, got {n_bytes}")
        self._check(
            self._lib.cuFuncSetAttribute(
                fn,
                ctypes.c_int(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES),
                ctypes.c_int(n_bytes),
            ),
            "cuFuncSetAttribute",
        )
        fn_key = int(fn.value) if isinstance(fn, ctypes.c_void_p) and fn.value is not None else id(fn)
        self._smem_attr_cache[fn_key] = n_bytes

    def launch(
        self,
        func_name: str,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: Sequence[Any],
        *,
        smem_bytes: int = 0,
        stream: Any = 0,
        sync: bool = False,
    ) -> None:
        """Marshal arguments and launch `func_name` directly on `stream` via `cuLaunchKernel`."""
        if len(grid) != 3 or len(block) != 3:
            raise ValueError(f"grid and block must be 3-tuples, got grid={grid!r}, block={block!r}")
        gx, gy, gz = (int(grid[0]), int(grid[1]), int(grid[2]))
        bx, by, bz = (int(block[0]), int(block[1]), int(block[2]))
        if min(gx, gy, gz, bx, by, bz) <= 0:
            raise ValueError(f"grid and block dimensions must be > 0, got grid={grid}, block={block}")

        fn = self.get_function(func_name)
        smem = int(smem_bytes)
        if smem > 49152:
            fn_key = int(fn.value) if isinstance(fn, ctypes.c_void_p) and fn.value is not None else id(fn)
            if self._smem_attr_cache.get(fn_key, 0) < smem:
                self.set_max_dynamic_smem(fn, smem)

        packed = [_marshal_kernel_arg(a) for a in args]
        if packed:
            kernel_params = (ctypes.c_void_p * len(packed))(
                *(ctypes.addressof(item) for item in packed)
            )
            params_ptr: Any = ctypes.cast(kernel_params, ctypes.c_void_p)
        else:
            kernel_params = None
            params_ptr = None

        stream_vp = _coerce_stream_void_p(stream)
        self._check(
            self._lib.cuLaunchKernel(
                fn,
                ctypes.c_uint(gx),
                ctypes.c_uint(gy),
                ctypes.c_uint(gz),
                ctypes.c_uint(bx),
                ctypes.c_uint(by),
                ctypes.c_uint(bz),
                ctypes.c_uint(smem),
                stream_vp,
                params_ptr,
                None,
            ),
            f"cuLaunchKernel({func_name})",
        )
        if sync:
            self._check(self._lib.cuStreamSynchronize(stream_vp), "cuStreamSynchronize")

    def unload(self) -> None:
        """Unload the CUDA module and release any privately retained primary context."""
        if self._unloaded:
            return
        self._unloaded = True
        mod = self._module
        self._module = None
        self._func_cache.clear()
        self._smem_attr_cache.clear()
        self._artifact_size_bytes = 0
        if mod is not None and hasattr(self._lib, "cuModuleUnload"):
            try:
                if self._use_context_pool:
                    _GLOBAL_CTX_POOL.ensure_current(self._lib, self._device_index)
                self._lib.cuModuleUnload(mod)
            except Exception:
                pass
        if self._retained_device is not None and hasattr(self._lib, "cuDevicePrimaryCtxRelease"):
            dev = self._retained_device
            self._retained_device = None
            try:
                self._lib.cuDevicePrimaryCtxRelease(ctypes.c_int(dev))
            except Exception:
                pass

    def release(self) -> None:
        """Alias for `unload()`."""
        self.unload()

    def __enter__(self) -> "CudaDriverModule":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unload()

    def __del__(self) -> None:
        try:
            self.unload()
        except Exception:
            pass


class CudaModulePool:
    """Thread-safe bounded LRU pool of loaded `CudaDriverModule` instances with automatic unloading."""

    def __init__(self, max_modules: int = 256, cuda_lib: Optional[Any] = None) -> None:
        self.max_modules = max(1, int(max_modules))
        self._cuda_lib = cuda_lib
        self._lock = threading.Lock()
        self._pool: "OrderedDict[Tuple[str, int], CudaDriverModule]" = OrderedDict()
        self.hits: int = 0
        self.loads: int = 0
        self.evictions: int = 0
        self.unloads: int = 0

    def get_or_load(
        self,
        artifact_bytes: bytes,
        *,
        cache_key: Optional[str] = None,
        device_index: int = 0,
    ) -> CudaDriverModule:
        key = cache_key or hashlib.sha256(artifact_bytes).hexdigest()
        pool_key = (key, int(device_index))
        with self._lock:
            existing = self._pool.get(pool_key)
            if existing is not None and existing.is_loaded:
                self._pool.move_to_end(pool_key)
                self.hits += 1
                return existing

        # Load outside pool lock (module loading itself only touches CUDA driver)
        mod = CudaDriverModule(cuda_lib=self._cuda_lib)
        try:
            mod.load(artifact_bytes, device_index=device_index)
        except Exception:
            mod.unload()
            raise

        evicted_mods: List[CudaDriverModule] = []
        with self._lock:
            # Re-check in case another thread raced to load the same key
            existing2 = self._pool.get(pool_key)
            if existing2 is not None and existing2.is_loaded:
                self._pool.move_to_end(pool_key)
                evicted_mods.append(mod)
                chosen = existing2
            else:
                while len(self._pool) >= self.max_modules:
                    _, old_mod = self._pool.popitem(last=False)
                    evicted_mods.append(old_mod)
                    self.evictions += 1
                self._pool[pool_key] = mod
                self.loads += 1
                chosen = mod

        for em in evicted_mods:
            em.unload()
            with self._lock:
                self.unloads += 1
        return chosen

    def release(self, cache_key: Optional[str] = None, *, device_index: Optional[int] = None) -> int:
        """Unload a specific cached module (by `cache_key`) or all loaded modules when `None`."""
        to_unload: List[CudaDriverModule] = []
        with self._lock:
            if cache_key is None:
                to_unload = list(self._pool.values())
                self._pool.clear()
            else:
                keys = [
                    k for k in list(self._pool.keys())
                    if k[0] == cache_key and (device_index is None or k[1] == int(device_index))
                ]
                for k in keys:
                    to_unload.append(self._pool.pop(k))
        for m in to_unload:
            m.unload()
        with self._lock:
            self.unloads += len(to_unload)
        return len(to_unload)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            total_bytes = sum(m.artifact_size_bytes for m in self._pool.values() if m.is_loaded)
            return {
                "active_modules": len(self._pool),
                "max_modules": self.max_modules,
                "loaded_artifact_bytes": total_bytes,
                "hits": self.hits,
                "loads": self.loads,
                "evictions": self.evictions,
                "unloads": self.unloads,
            }


# ============================================================================
# 5. Stable High-Level Public Runtime (`NvrtcEngine` + module-level API)
# ============================================================================

class NvrtcEngine:
    """High-throughput evolutionary NVRTC compilation, module management, execution, and inspection engine.

    Exposes stable public methods:
      - `compile(...)`, `compile_batch(...)`, `compile_fused_batch(...)`
      - `load(...)`
      - `execute(...)`
      - `inspect(...)`
      - `release(...)`
    """

    def __init__(
        self,
        *,
        cache_dir: Optional[str] = None,
        include_dirs: Optional[Sequence[str]] = None,
        nvrtc_lib: Optional[Any] = None,
        cuda_lib: Optional[Any] = None,
        allow_nvcc_fallback: bool = True,
        max_memory_entries: int = 2048,
        max_memory_bytes: int = 128 * 1024 * 1024,
        max_disk_entries: Optional[int] = None,
        max_loaded_modules: int = 256,
        use_virtual_headers: bool = True,
        max_workers: Optional[int] = None,
    ) -> None:
        self.compiler = NvrtcCompiler(
            cache_dir=cache_dir,
            include_dirs=include_dirs,
            nvrtc_lib=nvrtc_lib,
            allow_nvcc_fallback=allow_nvcc_fallback,
            max_memory_entries=max_memory_entries,
            max_memory_bytes=max_memory_bytes,
            max_disk_entries=max_disk_entries,
            use_virtual_headers=use_virtual_headers,
            max_workers=max_workers,
        )
        self.module_pool = CudaModulePool(max_modules=max_loaded_modules, cuda_lib=cuda_lib)

    def compile(
        self,
        cu_src: str,
        *,
        arch: str = "sm_86",
        name: str = "bean_kernel.cu",
        extra_flags: Sequence[str] = (),
        prefer_cubin: bool = True,
        use_cache: bool = True,
    ) -> NvrtcCompileResult:
        return self.compiler.compile(
            cu_src,
            arch=arch,
            name=name,
            extra_flags=extra_flags,
            prefer_cubin=prefer_cubin,
            use_cache=use_cache,
        )

    def compile_batch(
        self,
        items: Sequence[Union[str, Tuple[str, str]]],
        *,
        arch: str = "sm_86",
        extra_flags: Sequence[str] = (),
        prefer_cubin: bool = True,
        use_cache: bool = True,
        max_workers: Optional[int] = None,
        return_exceptions: bool = False,
    ) -> List[Union[NvrtcCompileResult, Exception]]:
        return self.compiler.compile_batch(
            items,
            arch=arch,
            extra_flags=extra_flags,
            prefer_cubin=prefer_cubin,
            use_cache=use_cache,
            max_workers=max_workers,
            return_exceptions=return_exceptions,
        )

    def compile_fused_batch(
        self,
        items: Sequence[Union[str, Tuple[str, str]]],
        *,
        arch: str = "sm_86",
        batch_size: int = 16,
        extra_flags: Sequence[str] = (),
        prefer_cubin: bool = True,
        use_cache: bool = True,
        max_workers: Optional[int] = None,
        return_exceptions: bool = False,
    ) -> List[Union[NvrtcCompileResult, Exception]]:
        return self.compiler.compile_fused_batch(
            items,
            arch=arch,
            batch_size=batch_size,
            extra_flags=extra_flags,
            prefer_cubin=prefer_cubin,
            use_cache=use_cache,
            max_workers=max_workers,
            return_exceptions=return_exceptions,
        )

    def load(
        self,
        artifact: Union[NvrtcCompileResult, bytes],
        *,
        device_index: int = 0,
        cache_key: Optional[str] = None,
    ) -> CudaDriverModule:
        if isinstance(artifact, NvrtcCompileResult):
            raw = artifact.artifact_bytes
            key = cache_key or artifact.cache_key
        else:
            raw = bytes(artifact)
            key = cache_key
        return self.module_pool.get_or_load(raw, cache_key=key, device_index=device_index)

    def execute(
        self,
        target: Union[CudaDriverModule, NvrtcCompileResult, bytes],
        func_name: str,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: Sequence[Any],
        *,
        smem_bytes: int = 0,
        stream: Any = 0,
        sync: bool = False,
        device_index: int = 0,
    ) -> None:
        mod = target if isinstance(target, CudaDriverModule) else self.load(target, device_index=device_index)
        mod.launch(
            func_name,
            grid,
            block,
            args,
            smem_bytes=smem_bytes,
            stream=stream,
            sync=sync,
        )

    def inspect(
        self,
        target: Optional[Union[CudaDriverModule, NvrtcCompileResult, bytes]] = None,
        func_name: Optional[str] = None,
        *,
        device_index: int = 0,
    ) -> Dict[str, Any]:
        """Inspect engine telemetry and (when `target` + `func_name` are given) exact kernel GPU attributes."""
        cstats = self.compiler.cache_stats()
        report: Dict[str, Any] = {
            "nvrtc_available": self.compiler.nvrtc_available,
            "nvrtc_version": self.compiler.nvrtc_version,
            "cache": {
                "memory_entries": cstats.memory_entries,
                "memory_bytes": cstats.memory_bytes,
                "max_memory_entries": cstats.max_memory_entries,
                "max_memory_bytes": cstats.max_memory_bytes,
                "memory_hits": cstats.memory_hits,
                "disk_hits": cstats.disk_hits,
                "misses": cstats.misses,
                "evictions": cstats.evictions,
                "compiles_nvrtc": cstats.compiles_nvrtc,
                "compiles_nvcc_fallback": cstats.compiles_nvcc_fallback,
                "fused_batches": cstats.fused_batches,
                "fused_candidates": cstats.fused_candidates,
                "failed_compiles": cstats.failed_compiles,
            },
            "module_pool": self.module_pool.stats(),
            "active_context_devices": _GLOBAL_CTX_POOL.active_devices(),
        }
        if target is not None and func_name is not None:
            mod = target if isinstance(target, CudaDriverModule) else self.load(target, device_index=device_index)
            kinfo = mod.inspect(func_name)
            report["kernel"] = {
                "func_name": kinfo.func_name,
                "num_regs": kinfo.num_regs,
                "shared_size_bytes": kinfo.shared_size_bytes,
                "const_size_bytes": kinfo.const_size_bytes,
                "local_size_bytes": kinfo.local_size_bytes,
                "has_spills": kinfo.has_spills,
                "max_threads_per_block": kinfo.max_threads_per_block,
                "ptx_version": kinfo.ptx_version,
                "binary_version": kinfo.binary_version,
                "max_dynamic_shared_size_bytes": kinfo.max_dynamic_shared_size_bytes,
                "artifact_size_bytes": mod.artifact_size_bytes,
            }
        return report

    def release(
        self,
        *,
        cache_key: Optional[str] = None,
        device_index: Optional[int] = None,
        clear_memory_cache: bool = False,
        release_contexts: bool = False,
        shutdown_workers: bool = False,
    ) -> int:
        """Unload GPU module(s) and optionally release memory caches, worker threads, or CUDA contexts."""
        unloaded = self.module_pool.release(cache_key=cache_key, device_index=device_index)
        if clear_memory_cache:
            self.compiler.clear_memory_cache()
        if shutdown_workers:
            self.compiler.shutdown_workers()
        if release_contexts:
            _GLOBAL_CTX_POOL.release_all()
        return unloaded

    def __enter__(self) -> "NvrtcEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release(clear_memory_cache=True, shutdown_workers=True)


_DEFAULT_ENGINE_LOCK = threading.Lock()
_DEFAULT_ENGINE: Optional[NvrtcEngine] = None


def get_default_engine() -> NvrtcEngine:
    """Return the process-wide reusable `NvrtcEngine` instance."""
    global _DEFAULT_ENGINE
    with _DEFAULT_ENGINE_LOCK:
        if _DEFAULT_ENGINE is None:
            _DEFAULT_ENGINE = NvrtcEngine()
        return _DEFAULT_ENGINE


def compile(
    cu_src: str,
    *,
    arch: str = "sm_86",
    name: str = "bean_kernel.cu",
    extra_flags: Sequence[str] = (),
    prefer_cubin: bool = True,
    use_cache: bool = True,
) -> NvrtcCompileResult:
    """Compile CUDA source using the shared process-wide `NvrtcEngine`."""
    return get_default_engine().compile(
        cu_src,
        arch=arch,
        name=name,
        extra_flags=extra_flags,
        prefer_cubin=prefer_cubin,
        use_cache=use_cache,
    )


def compile_batch(
    items: Sequence[Union[str, Tuple[str, str]]],
    *,
    arch: str = "sm_86",
    extra_flags: Sequence[str] = (),
    prefer_cubin: bool = True,
    use_cache: bool = True,
    max_workers: Optional[int] = None,
    return_exceptions: bool = False,
) -> List[Union[NvrtcCompileResult, Exception]]:
    """Compile a batch of CUDA sources concurrently using the shared `NvrtcEngine`."""
    return get_default_engine().compile_batch(
        items,
        arch=arch,
        extra_flags=extra_flags,
        prefer_cubin=prefer_cubin,
        use_cache=use_cache,
        max_workers=max_workers,
        return_exceptions=return_exceptions,
    )


def compile_fused_batch(
    items: Sequence[Union[str, Tuple[str, str]]],
    *,
    arch: str = "sm_86",
    batch_size: int = 16,
    extra_flags: Sequence[str] = (),
    prefer_cubin: bool = True,
    use_cache: bool = True,
    max_workers: Optional[int] = None,
    return_exceptions: bool = False,
) -> List[Union[NvrtcCompileResult, Exception]]:
    """Compile a batch of shared-preamble CUDA sources using fused translation units."""
    return get_default_engine().compile_fused_batch(
        items,
        arch=arch,
        batch_size=batch_size,
        extra_flags=extra_flags,
        prefer_cubin=prefer_cubin,
        use_cache=use_cache,
        max_workers=max_workers,
        return_exceptions=return_exceptions,
    )


def load(
    artifact: Union[NvrtcCompileResult, bytes],
    *,
    device_index: int = 0,
    cache_key: Optional[str] = None,
) -> CudaDriverModule:
    """Load a compiled artifact into the shared bounded `CudaModulePool`."""
    return get_default_engine().load(artifact, device_index=device_index, cache_key=cache_key)


def execute(
    target: Union[CudaDriverModule, NvrtcCompileResult, bytes],
    func_name: str,
    grid: Tuple[int, int, int],
    block: Tuple[int, int, int],
    args: Sequence[Any],
    *,
    smem_bytes: int = 0,
    stream: Any = 0,
    sync: bool = False,
    device_index: int = 0,
) -> None:
    """Launch a kernel through the shared `NvrtcEngine`."""
    get_default_engine().execute(
        target,
        func_name,
        grid,
        block,
        args,
        smem_bytes=smem_bytes,
        stream=stream,
        sync=sync,
        device_index=device_index,
    )


def inspect(
    target: Optional[Union[CudaDriverModule, NvrtcCompileResult, bytes]] = None,
    func_name: Optional[str] = None,
    *,
    device_index: int = 0,
) -> Dict[str, Any]:
    """Inspect shared `NvrtcEngine` cache/pool state and optional kernel GPU resource attributes."""
    return get_default_engine().inspect(target, func_name, device_index=device_index)


def release(
    *,
    cache_key: Optional[str] = None,
    device_index: Optional[int] = None,
    clear_memory_cache: bool = False,
    release_contexts: bool = False,
    shutdown_workers: bool = False,
) -> int:
    """Release loaded modules and optional caches/workers/contexts from the shared `NvrtcEngine`."""
    return get_default_engine().release(
        cache_key=cache_key,
        device_index=device_index,
        clear_memory_cache=clear_memory_cache,
        release_contexts=release_contexts,
        shutdown_workers=shutdown_workers,
    )


# ============================================================================
# 6. Backward-Compatible Convenience Compile-and-Load Helper
# ============================================================================

def compile_and_load_cuda(
    cu_src: str,
    *,
    arch: str = "sm_86",
    cache_dir: Optional[str] = None,
    device_index: int = 0,
    name: str = "bean_kernel.cu",
    extra_flags: Sequence[str] = (),
    prefer_cubin: bool = True,
    use_cache: bool = True,
    include_dirs: Optional[Sequence[str]] = None,
    allow_nvcc_fallback: bool = True,
) -> Tuple[NvrtcCompileResult, CudaDriverModule]:
    """Compile CUDA source in-process via `NvrtcCompiler` and load it into `CudaDriverModule`."""
    compiler = NvrtcCompiler(
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        allow_nvcc_fallback=allow_nvcc_fallback,
    )
    res = compiler.compile(
        cu_src,
        arch=arch,
        name=name,
        extra_flags=extra_flags,
        prefer_cubin=prefer_cubin,
        use_cache=use_cache,
    )
    mod = CudaDriverModule.load(res.artifact_bytes, device_index=device_index)
    return res, mod


__all__ = [
    "CU_FUNC_ATTRIBUTE_BINARY_VERSION",
    "CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK",
    "CU_FUNC_ATTRIBUTE_NUM_REGS",
    "CU_FUNC_ATTRIBUTE_PTX_VERSION",
    "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES",
    "CacheStats",
    "CudaContextPool",
    "CudaDriverError",
    "CudaDriverModule",
    "CudaModulePool",
    "KernelResourceInfo",
    "NvrtcAvailability",
    "NvrtcCompileError",
    "NvrtcCompileResult",
    "NvrtcCompiler",
    "NvrtcEngine",
    "compile",
    "compile_and_load_cuda",
    "compile_batch",
    "compile_fused_batch",
    "discover_cuda_include_dirs",
    "execute",
    "get_default_engine",
    "inspect",
    "load",
    "probe_nvrtc_environment",
    "release",
]
