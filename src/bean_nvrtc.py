"""In-Process NVRTC Compilation & CUDA Driver API Kernel Loading for Bean (100% Python stdlib).

Provides zero-dependency (`ctypes` only; never imports `torch` or `numpy`) in-process CUDA
compilation via `libnvrtc.so` with persistent atomic disk caching (`~/.cache/bean/nvrtc`),
transparent `nvcc --cubin`/`--ptx` subprocess fallback when `libnvrtc` is unavailable or
cannot resolve host headers, and direct CUDA Driver API (`libcuda.so`) module loading and
kernel launch compatible with raw CUDA streams (including `torch.cuda.current_stream().cuda_stream`).
"""

from __future__ import annotations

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
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple


# CUDA Driver API constants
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

    # 1. Standard dynamic linker names
    for soname in ("libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"):
        _add(soname)

    # 2. Explicit CUDA_HOME / CUDA_PATH and /usr/local/cuda installations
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

    # 3. Conda environment lib directories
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

    # 4. PyTorch / NVIDIA pip wheel bundled libnvrtc (probed purely on disk without importing torch!)
    for sp in _site_packages_roots():
        nvrtc_dir = sp / "nvidia" / "cuda_nvrtc" / "lib"
        if not nvrtc_dir.is_dir():
            continue
        matches = sorted(glob.glob(str(nvrtc_dir / "libnvrtc.so.*")), reverse=True)
        # Prefer primary libnvrtc over `.alt.` variants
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
    for cand in _candidate_nvrtc_paths():
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        if not hasattr(lib, "nvrtcCreateProgram") or not hasattr(lib, "nvrtcCompileProgram"):
            continue
        _configure_nvrtc_cdll(lib)
        ver = _query_nvrtc_version(lib)
        return lib, cand, ver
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
        return lib, cand
    return None, None


def discover_cuda_include_dirs(extra: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    """Auto-discover CUDA include directories containing `cuda_fp16.h`/`cuda_bf16.h`/`cuda_fp8.h`/`mma.h`."""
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

    # Only include /usr/include if CUDA headers are genuinely installed there (e.g. Debian toolkit)
    _add(Path("/usr/include"), require_marker=True)

    return tuple(found)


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
# 2. NvrtcCompiler: In-Process Compilation + Atomic Disk Cache + nvcc Fallback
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


class NvrtcCompiler:
    """In-process CUDA compiler via `libnvrtc.so` with atomic disk caching and `nvcc` fallback."""

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        include_dirs: Optional[Sequence[str]] = None,
        nvrtc_lib: Optional[Any] = None,
        allow_nvcc_fallback: bool = True,
    ) -> None:
        self.cache_dir = Path(
            os.path.expanduser(cache_dir if cache_dir is not None else "~/.cache/bean/nvrtc")
        )
        if include_dirs is None:
            self.include_dirs: Tuple[str, ...] = discover_cuda_include_dirs()
        else:
            self.include_dirs = tuple(str(d) for d in include_dirs if d)
        self.allow_nvcc_fallback = bool(allow_nvcc_fallback)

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

        has_std = any(
            str(f).startswith("--std=") or str(f).startswith("-std=")
            for f in extra_flags
        )
        base_flags: List[str] = []
        if not has_std:
            base_flags.append("--std=c++17")
        for inc in self.include_dirs:
            base_flags.append(f"-I{inc}")
        base_flags.extend(str(f) for f in extra_flags)

        def _run_once(arch_flag: str, want_cubin: bool) -> Tuple[int, bytes, Literal["cubin", "ptx"], str]:
            prog = ctypes.c_void_p(0)
            rc_create = int(
                lib.nvrtcCreateProgram(
                    ctypes.byref(prog),
                    ctypes.c_char_p(src_bytes),
                    ctypes.c_char_p(name_bytes),
                    ctypes.c_int(0),
                    None,
                    None,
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

                # Always extract program log (useful for both warnings and error diagnostics)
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

                # Extract CUBIN if requested and supported; otherwise fall back to PTX
                if want_cubin and hasattr(lib, "nvrtcGetCUBINSize") and hasattr(lib, "nvrtcGetCUBIN"):
                    cubin_size = ctypes.c_size_t(0)
                    rc_cs = int(lib.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_size)))
                    if rc_cs == NVRTC_SUCCESS and int(cubin_size.value) > 0:
                        cubin_buf = ctypes.create_string_buffer(int(cubin_size.value))
                        rc_cb = int(lib.nvrtcGetCUBIN(prog, cubin_buf))
                        if rc_cb == NVRTC_SUCCESS:
                            return NVRTC_SUCCESS, bytes(cubin_buf.raw), "cubin", log_text

                # Fallback or explicit PTX extraction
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
            # Some older NVRTC builds reject `--gpu-architecture=sm_XX` and require `compute_XX` (PTX)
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
        """Compile CUDA source to CUBIN (or PTX) in-process via NVRTC with disk caching & nvcc fallback."""
        t0 = time.perf_counter()
        sm_arch, _ = _normalize_arch_pair(arch)
        req_kind: Literal["cubin", "ptx"] = "cubin" if prefer_cubin else "ptx"
        req_key = self.compute_cache_key(cu_src, sm_arch, extra_flags=extra_flags, target_format=req_kind)
        req_path = self._cache_file_path(req_key, req_kind)

        # 1. Disk cache lookup
        if use_cache:
            if req_path.is_file() and req_path.stat().st_size > 0:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return NvrtcCompileResult(
                    artifact_bytes=req_path.read_bytes(),
                    artifact_kind=req_kind,
                    arch=sm_arch,
                    cache_key=req_key,
                    cache_path=str(req_path),
                    from_cache=True,
                    compiler_used="nvrtc" if self._nvrtc_lib is not None else "nvcc_fallback",
                    compile_log="",
                    compile_time_ms=elapsed_ms,
                )
            if prefer_cubin:
                # Also check PTX cache in case prior run fell back from CUBIN -> PTX
                ptx_key = self.compute_cache_key(cu_src, sm_arch, extra_flags=extra_flags, target_format="ptx")
                ptx_path = self._cache_file_path(ptx_key, "ptx")
                if ptx_path.is_file() and ptx_path.stat().st_size > 0:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return NvrtcCompileResult(
                        artifact_bytes=ptx_path.read_bytes(),
                        artifact_kind="ptx",
                        arch=sm_arch,
                        cache_key=ptx_key,
                        cache_path=str(ptx_path),
                        from_cache=True,
                        compiler_used="nvrtc" if self._nvrtc_lib is not None else "nvcc_fallback",
                        compile_log="",
                        compile_time_ms=elapsed_ms,
                    )

        # 2. In-process NVRTC compile or transparent nvcc fallback
        compiler_used: Literal["nvrtc", "nvcc_fallback"]
        artifact_bytes: bytes
        artifact_kind: Literal["cubin", "ptx"]
        compile_log: str

        if self._nvrtc_lib is not None:
            try:
                artifact_bytes, artifact_kind, compile_log = self._compile_with_nvrtc(
                    cu_src,
                    arch=sm_arch,
                    name=name,
                    extra_flags=extra_flags,
                    prefer_cubin=prefer_cubin,
                )
                compiler_used = "nvrtc"
            except NvrtcCompileError as exc:
                if (
                    self.allow_nvcc_fallback
                    and shutil.which("nvcc") is not None
                    and self._should_fallback_to_nvcc(exc.compile_log, str(exc))
                ):
                    artifact_bytes, artifact_kind, nvcc_log = self._compile_via_nvcc(
                        cu_src,
                        arch=sm_arch,
                        name=name,
                        extra_flags=extra_flags,
                        prefer_cubin=prefer_cubin,
                    )
                    compiler_used = "nvcc_fallback"
                    compile_log = (
                        f"[nvrtc fallback triggered: {exc.compile_log or exc}]\n{nvcc_log}"
                        if nvcc_log
                        else f"[nvrtc fallback triggered: {exc.compile_log or exc}]"
                    )
                else:
                    raise
        else:
            if not self.allow_nvcc_fallback:
                raise NvrtcCompileError(
                    "libnvrtc is unavailable and allow_nvcc_fallback=False",
                    arch=sm_arch,
                )
            artifact_bytes, artifact_kind, compile_log = self._compile_via_nvcc(
                cu_src,
                arch=sm_arch,
                name=name,
                extra_flags=extra_flags,
                prefer_cubin=prefer_cubin,
            )
            compiler_used = "nvcc_fallback"

        # 3. Atomic disk cache write (matching actual artifact_kind)
        final_key = (
            req_key
            if artifact_kind == req_kind
            else self.compute_cache_key(cu_src, sm_arch, extra_flags=extra_flags, target_format=artifact_kind)
        )
        final_path = self._cache_file_path(final_key, artifact_kind)
        if use_cache:
            self._atomic_write_cache(final_path, artifact_bytes)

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
        )


# ============================================================================
# 3. CudaDriverModule: Direct `libcuda.so` Module Loading & Kernel Launch
# ============================================================================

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
    # PyTorch / DLPack-like tensor objects expose `.data_ptr()` without importing torch
    data_ptr = getattr(arg, "data_ptr", None)
    if callable(data_ptr):
        return ctypes.c_void_p(int(data_ptr()))
    if isinstance(arg, bool):
        return ctypes.c_int(1 if arg else 0)
    if isinstance(arg, int):
        if -0x80000000 <= arg <= 0x7FFFFFFF:
            return ctypes.c_int(arg)
        # Values outside 32-bit signed int range (e.g. 64-bit GPU device pointers) marshal as c_void_p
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
    """Direct CUDA Driver API (`libcuda.so`) module wrapper supporting injectable mocks."""

    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES

    def __init__(self, cuda_lib: Optional[Any] = None) -> None:
        if cuda_lib is not None:
            self._lib: Any = cuda_lib
            if isinstance(cuda_lib, ctypes.CDLL):
                _configure_cuda_driver_cdll(cuda_lib)
        else:
            lib, _ = _load_cuda_driver_library()
            if lib is None:
                raise CudaDriverError("dlopen(libcuda)", -1, "CUDA_DRIVER_NOT_FOUND", "libcuda.so not found")
            self._lib = lib

        self._module: Optional[ctypes.c_void_p] = None
        self._func_cache: Dict[str, ctypes.c_void_p] = {}
        self._smem_attr_cache: Dict[int, int] = {}
        self._device_index: int = 0
        self._retained_device: Optional[int] = None
        self._unloaded: bool = False

    def _check(self, rc: int, func_name: str) -> None:
        code = int(rc)
        if code == 0:
            return
        err_name = ""
        err_desc = ""
        if hasattr(self._lib, "cuGetErrorName"):
            try:
                p = ctypes.c_char_p(None)
                if int(self._lib.cuGetErrorName(ctypes.c_int(code), ctypes.byref(p))) == 0 and p.value:
                    err_name = p.value.decode("utf-8", errors="replace")
            except Exception:
                pass
        if hasattr(self._lib, "cuGetErrorString"):
            try:
                p = ctypes.c_char_p(None)
                if int(self._lib.cuGetErrorString(ctypes.c_int(code), ctypes.byref(p))) == 0 and p.value:
                    err_desc = p.value.decode("utf-8", errors="replace")
            except Exception:
                pass
        raise CudaDriverError(func_name, code, err_name=err_name, err_desc=err_desc)

    def _ensure_context(self, device_index: int) -> None:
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

        # Ensure PTX text is NUL-terminated for cuModuleLoadDataEx; keep ELF CUBIN exact.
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
        self._func_cache.clear()
        self._smem_attr_cache.clear()
        return self

    load = _DualLoadDescriptor(_load_impl)

    @property
    def is_loaded(self) -> bool:
        return self._module is not None and not self._unloaded

    def get_function(self, func_name: str) -> ctypes.c_void_p:
        """Resolve and cache a `CUfunction` handle by symbol name from the loaded module."""
        if not self.is_loaded or self._module is None:
            raise CudaDriverError("cuModuleGetFunction", -1, "MODULE_NOT_LOADED", "Module is not loaded")
        cached = self._func_cache.get(func_name)
        if cached is not None:
            return cached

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

        # Keep storage objects alive across the cuLaunchKernel FFI boundary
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
        """Unload the CUDA module and release any primary context retained by this wrapper."""
        if self._unloaded:
            return
        self._unloaded = True
        mod = self._module
        self._module = None
        self._func_cache.clear()
        self._smem_attr_cache.clear()
        if mod is not None and hasattr(self._lib, "cuModuleUnload"):
            try:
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

    def __enter__(self) -> "CudaDriverModule":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unload()

    def __del__(self) -> None:
        try:
            self.unload()
        except Exception:
            pass


# ============================================================================
# 4. Convenience Compile-and-Load Helper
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
    "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES",
    "CudaDriverError",
    "CudaDriverModule",
    "NvrtcAvailability",
    "NvrtcCompileError",
    "NvrtcCompileResult",
    "NvrtcCompiler",
    "compile_and_load_cuda",
    "discover_cuda_include_dirs",
    "probe_nvrtc_environment",
]
