"""First-Class Stdlib-Only Native CPU Execution Engine for Bean v0.7 (`bean_cpu_runner.py`).

Mirrors the lightweight lifecycle of `bean_nvrtc.py` for native CPU execution without
requiring PyTorch, NumPy, or manual C++ compilation boilerplate:
  - Deterministic content-addressed compilation caching (memory + atomic disk cache)
  - Cross-process concurrent compilation safety (`fcntl.flock` + atomic `os.replace`)
  - Optional OpenMP parallelism with automatic toolchain probing & graceful fallback
  - Strict ABI & symbolic-shape validation before every native invocation
  - Persistent state management across repeated invocations
  - Deterministic handle release, resource inspection, and failure recovery

Public API:
  - `CpuCompileError`, `CpuExecutionError`
  - `CpuEnvironmentInfo`, `probe_cpu_environment`
  - `CpuCompileOptions`, `CpuCompileResult`, `CpuResourceInfo`, `CpuExecuteResult`
  - `CpuKernelHandle`, `CpuRunnerEngine`
  - `get_default_cpu_engine`, `compile_cpu`, `load_cpu`, `execute_cpu`, `inspect_cpu`, `release_cpu`
"""

from __future__ import annotations

import array
from collections import OrderedDict
import ctypes
from dataclasses import dataclass, field
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from bean_ast import BeanCompileError, BeanProgram, Param, parse_bean_source
from bean_emit import emit_cpu
from bean_kir import KernelModule, LaunchMeta
from bean_launch import ArgABIMeta, LaunchResolutionError, TensorLayoutMeta, eval_sym_expr, parse_sym_expr
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import TypedProgram, typecheck_program


class CpuCompileError(BeanCompileError):
    """Raised when native C++ compilation for CPU execution fails."""


class CpuExecutionError(BeanCompileError):
    """Raised on ABI mismatch, invalid state, use-after-release, or runtime invocation error."""


class _CCpuAlgBudget(ctypes.Structure):
    _fields_ = [
        ("steps_used", ctypes.c_int64),
        ("max_steps", ctypes.c_int64),
        ("evals_used", ctypes.c_int64),
        ("max_evals", ctypes.c_int64),
        ("start_ns", ctypes.c_int64),
        ("max_wall_ns", ctypes.c_int64),
        ("fault_code", ctypes.c_int32),
    ]


# ============================================================================
# 1. Dtype & ABI Mapping (Stdlib-Only ctypes)
# ============================================================================

_DTYPE_TO_CTYPE: Dict[str, Any] = {
    "f32": ctypes.c_float,
    "i32": ctypes.c_int32,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "i8": ctypes.c_int8,
    "u8": ctypes.c_uint8,
    "f16": ctypes.c_uint16,
    "bf16": ctypes.c_uint16,
    "f8e4m3": ctypes.c_uint8,
    "f8e5m2": ctypes.c_uint8,
    "i4x2": ctypes.c_uint8,
    "f4e2m1x2": ctypes.c_uint8,
    "bool": ctypes.c_bool,
}

_DTYPE_ITEMSIZE: Dict[str, int] = {
    "f32": 4,
    "i32": 4,
    "u32": 4,
    "u64": 8,
    "i8": 1,
    "u8": 1,
    "f16": 2,
    "bf16": 2,
    "f8e4m3": 1,
    "f8e5m2": 1,
    "i4x2": 1,
    "f4e2m1x2": 1,
    "bool": 1,
}

_INT_DTYPES = frozenset({"i32", "u32", "u64", "i8", "u8", "f16", "bf16", "f8e4m3", "f8e5m2", "i4x2", "f4e2m1x2"})


def _build_arg_abi(km: KernelModule, fn_name: str) -> ArgABIMeta:
    tensors: List[TensorLayoutMeta] = []
    scalars: List[Tuple[str, str]] = []
    for p in km.params:
        if not p.shape:
            scalars.append((p.name, p.dtype))
        else:
            role = "output" if p.is_output else ("state" if p.is_state else "input")
            tensors.append(
                TensorLayoutMeta(
                    name=p.name,
                    dtype=p.dtype,
                    shape=tuple(p.shape),
                    contiguous=True,
                    alignment_bytes=max(4, _DTYPE_ITEMSIZE.get(p.dtype, 4)),
                    role=role,
                )
            )
    ws_expr = (
        parse_sym_expr(km.splitk_workspace_elems_expr)
        if getattr(km, "splitk_workspace_elems_expr", None)
        else None
    )
    return ArgABIMeta(
        kernel_name=fn_name,
        target="cpu",
        tensors=tuple(tensors),
        scalars=tuple(scalars),
        dim_args=tuple(km.dim_args),
        uses_atomic=bool(km.launch.uses_atomic),
        atomic_outputs=tuple(km.launch.atomic_outputs),
        workspace_bytes_expr=ws_expr,
        assumptions=tuple(getattr(km, "assumptions", ())),
    )


def _flatten_to_seq(data: Any) -> Sequence[Any]:
    """Convert nested lists/tuples, array.array, memoryview, or optional NumPy/PyTorch tensor to flat seq."""
    if isinstance(data, (list, tuple)):
        if data and isinstance(data[0], (list, tuple)):
            out: List[Any] = []
            def _walk(x: Any) -> None:
                if isinstance(x, (list, tuple)):
                    for item in x:
                        _walk(item)
                else:
                    out.append(x)
            _walk(data)
            return out
        return data
    if isinstance(data, (array.array, bytes, bytearray)):
        return data
    if isinstance(data, memoryview):
        return data.tolist() if data.ndim <= 1 else _flatten_to_seq(data.tolist())
    # Duck-typed support for optional NumPy / PyTorch tensors without importing them
    if hasattr(data, "detach") and hasattr(data, "cpu") and hasattr(data, "reshape"):
        return data.detach().cpu().reshape(-1).tolist()
    if hasattr(data, "ravel") and hasattr(data, "tolist"):
        return data.ravel().tolist()
    raise CpuExecutionError(f"Unsupported tensor buffer type {type(data).__name__}")


def _to_c_array(data: Any, dtype: str, expected_len: int, param_name: str) -> Any:
    ctype = _DTYPE_TO_CTYPE.get(dtype)
    if ctype is None:
        raise CpuExecutionError(f"Unsupported CPU dtype {dtype!r} for parameter {param_name!r}")
    seq = _flatten_to_seq(data)
    if len(seq) != expected_len:
        raise CpuExecutionError(
            f"ABI size mismatch for parameter {param_name!r}: expected {expected_len} elements "
            f"(dtype={dtype}), got {len(seq)}"
        )
    arr_t = ctype * max(expected_len, 1)
    if expected_len == 0:
        return arr_t()
    if dtype == "bool":
        return arr_t(*(bool(v) for v in seq))
    if dtype in _INT_DTYPES:
        return arr_t(*(int(v) for v in seq))
    return arr_t(*(float(v) for v in seq))


def _from_c_array(arr: Any, dtype: str, length: int, output_as: str = "list") -> Any:
    if length == 0:
        vals: List[Any] = []
    elif dtype == "bool":
        vals = [bool(arr[i]) for i in range(length)]
    elif dtype in _INT_DTYPES:
        vals = [int(arr[i]) for i in range(length)]
    else:
        vals = [float(arr[i]) for i in range(length)]
    if output_as == "list":
        return vals
    if output_as == "tuple":
        return tuple(vals)
    if output_as == "array":
        code = "f" if dtype == "f32" else ("i" if dtype == "i32" else "I")
        return array.array(code, vals)
    raise CpuExecutionError(f"Unsupported output_as={output_as!r}; expected 'list', 'tuple', or 'array'")


# ============================================================================
# 2. Environment Probing & Compile Options
# ============================================================================

@dataclass(frozen=True)
class CpuEnvironmentInfo:
    available: bool
    compiler: str
    compiler_version: str
    openmp_supported: bool
    arch: str
    detail: str


_ENV_PROBE_CACHE: Dict[str, CpuEnvironmentInfo] = {}


def probe_cpu_environment(cxx: Optional[str] = None) -> CpuEnvironmentInfo:
    """Probe the local C++ toolchain and OpenMP support (cached per compiler)."""
    compiler = cxx or os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "g++"
    if compiler in _ENV_PROBE_CACHE:
        return _ENV_PROBE_CACHE[compiler]

    resolved = shutil.which(compiler)
    arch = platform.machine()
    if resolved is None:
        info = CpuEnvironmentInfo(
            available=False,
            compiler=compiler,
            compiler_version="",
            openmp_supported=False,
            arch=arch,
            detail=f"C++ compiler {compiler!r} not found on PATH",
        )
        _ENV_PROBE_CACHE[compiler] = info
        return info

    vr = subprocess.run([resolved, "--version"], capture_output=True, text=True)
    ver_line = (vr.stdout or vr.stderr or "").splitlines()[0].strip() if (vr.stdout or vr.stderr) else "unknown"

    # Probe OpenMP compilation support in an isolated temp dir
    omp_ok = False
    with tempfile.TemporaryDirectory(prefix="bean_omp_probe_") as td:
        src = Path(td) / "probe.cpp"
        out = Path(td) / "probe.so"
        src.write_text("#include <omp.h>\nextern \"C\" int f() { return omp_get_max_threads(); }\n", encoding="utf-8")
        pr = subprocess.run(
            [resolved, "-O1", "-std=c++17", "-shared", "-fPIC", "-fopenmp", str(src), "-o", str(out)],
            capture_output=True,
            text=True,
        )
        omp_ok = pr.returncode == 0 and out.is_file()

    info = CpuEnvironmentInfo(
        available=True,
        compiler=resolved,
        compiler_version=ver_line,
        openmp_supported=omp_ok,
        arch=arch,
        detail=f"{ver_line} (openmp={'yes' if omp_ok else 'no'}, arch={arch})",
    )
    _ENV_PROBE_CACHE[compiler] = info
    return info


@dataclass(frozen=True)
class CpuCompileOptions:
    cxx: Optional[str] = None
    opt_level: str = "-O3"
    openmp: bool = True
    fast_math: bool = False
    march_native: bool = False
    std: str = "c++17"
    extra_flags: Tuple[str, ...] = ()
    cache_dir: Optional[str] = None
    timeout_s: float = 60.0

    def validate(self) -> None:
        if self.opt_level not in ("-O0", "-O1", "-O2", "-O3", "-Os"):
            raise CpuCompileError(f"Unsupported opt_level {self.opt_level!r}")
        if self.std not in ("c++17", "c++20", "c++23"):
            raise CpuCompileError(f"Unsupported C++ standard {self.std!r}")


# ============================================================================
# 3. Artifacts, Handles & Resource Inspection
# ============================================================================

@dataclass(frozen=True)
class CpuCompileResult:
    artifact_key: str
    fn_name: str
    so_path: str
    cpp_source: str
    km: KernelModule
    abi: ArgABIMeta
    launch: LaunchMeta
    from_cache: bool
    compile_ms: float
    compiler_id: str
    openmp_enabled: bool


@dataclass(frozen=True)
class CpuResourceInfo:
    artifact_key: str
    fn_name: str
    so_path: str
    compiler_id: str
    openmp_enabled: bool
    invocation_count: int
    released: bool
    abi: ArgABIMeta
    launch: LaunchMeta
    persistent_state_bytes: int
    total_exec_ms: float


@dataclass
class CpuExecuteResult:
    outputs: Dict[str, Any]
    states: Dict[str, Any]
    elapsed_ms: float
    dims: Dict[str, int]


class CpuKernelHandle:
    """Loaded native CPU shared-library handle with ABI checks, persistent state, and deterministic release."""

    def __init__(self, compile_result: CpuCompileResult, engine: "CpuRunnerEngine") -> None:
        self._cr = compile_result
        self._engine = engine
        self._lib: Optional[ctypes.CDLL] = ctypes.CDLL(compile_result.so_path)
        self._dispatch = getattr(self._lib, f"{compile_result.fn_name}_dispatch")
        self._dispatch.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._dispatch.restype = None
        self._released = False
        self._invocations = 0
        self._total_exec_ms = 0.0
        self._lock = threading.Lock()
        # Persistent state buffers: {param_name: (c_array, dtype, length)}
        self._state_bufs: Dict[str, Tuple[Any, str, int]] = {}
        self._state_dims: Optional[Dict[str, int]] = None

    @property
    def compile_result(self) -> CpuCompileResult:
        return self._cr

    @property
    def launch(self) -> LaunchMeta:
        return self._cr.launch

    @property
    def abi(self) -> ArgABIMeta:
        return self._cr.abi

    @property
    def released(self) -> bool:
        return self._released

    def _ensure_alive(self) -> None:
        if self._released or self._lib is None:
            raise CpuExecutionError(f"CPU kernel handle {self._cr.fn_name!r} has been released")

    def init_state(
        self,
        dims: Mapping[str, int],
        initial_states: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Allocate and optionally initialize persistent state buffers for repeated invocations."""
        self._ensure_alive()
        norm_dims = {k: int(v) for k, v in dims.items()}
        self._cr.abi.validate_assumptions(norm_dims)
        bufs: Dict[str, Tuple[Any, str, int]] = {}
        for p in self._cr.km.params:
            if not p.is_state:
                continue
            length = self._resolve_param_len(p, norm_dims)
            if initial_states is not None and p.name in initial_states:
                arr = _to_c_array(initial_states[p.name], p.dtype, length, p.name)
            else:
                ctype = _DTYPE_TO_CTYPE[p.dtype]
                arr = (ctype * max(length, 1))()
            bufs[p.name] = (arr, p.dtype, length)
        with self._lock:
            self._state_bufs = bufs
            self._state_dims = norm_dims

    def reset_state(self) -> None:
        """Zero all persistent state buffers in place without reallocating."""
        self._ensure_alive()
        with self._lock:
            for name, (arr, dtype, length) in list(self._state_bufs.items()):
                ctypes.memset(ctypes.addressof(arr), 0, ctypes.sizeof(arr))

    def get_state(self, output_as: str = "list") -> Dict[str, Any]:
        """Read back current persistent state buffers."""
        self._ensure_alive()
        with self._lock:
            return {
                name: _from_c_array(arr, dtype, length, output_as=output_as)
                for name, (arr, dtype, length) in self._state_bufs.items()
            }

    def _resolve_param_len(self, p: Param, dims: Mapping[str, int]) -> int:
        if not p.shape:
            return 1
        acc = 1
        for d in p.shape:
            v = eval_sym_expr(d, dims, min_val=0)
            acc *= v
        return acc

    def execute(
        self,
        inputs: Mapping[str, Any],
        dims: Mapping[str, int],
        *,
        states: Optional[Mapping[str, Any]] = None,
        use_persistent_state: bool = False,
        output_as: str = "list",
    ) -> CpuExecuteResult:
        """Validate ABI & symbolic dimensions and invoke the native CPU kernel."""
        self._ensure_alive()
        if self._cr.km.program.is_algorithmic and self._cr.km.program.oracles:
            raise CpuExecutionError(
                f"Program {self._cr.fn_name!r} declares external oracles; use CompiledBeanAlgorithm or ComputationalMachine"
            )

        norm_dims: Dict[str, int] = {}
        for d in self._cr.km.dim_args:
            if d not in dims:
                raise CpuExecutionError(
                    f"Missing required symbolic dimension {d!r} for {self._cr.fn_name!r}; provided={sorted(dims.keys())}"
                )
            raw = dims[d]
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
                raise CpuExecutionError(f"Dimension {d!r} must be a non-negative int, got {raw!r}")
            norm_dims[d] = raw
        # Include any extra dims referenced by launch/shape expressions
        for k, v in dims.items():
            if k not in norm_dims and not isinstance(v, bool) and isinstance(v, int):
                norm_dims[k] = v

        self._cr.abi.validate_assumptions(norm_dims)

        keepalive: List[Any] = []
        arg_ptrs: List[int] = []
        out_arrays: Dict[str, Tuple[Any, str, int]] = {}
        state_arrays: Dict[str, Tuple[Any, str, int]] = {}

        if use_persistent_state and (not self._state_bufs or self._state_dims != norm_dims):
            self.init_state(norm_dims, initial_states=states)

        for p in self._cr.km.params:
            ctype = _DTYPE_TO_CTYPE.get(p.dtype)
            if ctype is None:
                raise CpuExecutionError(f"Unsupported dtype {p.dtype!r} for param {p.name!r}")
            if not p.shape:
                if p.name not in inputs:
                    raise CpuExecutionError(f"Missing required scalar input {p.name!r} for {self._cr.fn_name!r}")
                val = inputs[p.name]
                if isinstance(val, (list, tuple)):
                    raise CpuExecutionError(f"Scalar parameter {p.name!r} received sequence instead of scalar")
                cval = ctype(bool(val) if p.dtype == "bool" else (int(val) if p.dtype in _INT_DTYPES else float(val)))
                keepalive.append(cval)
                arg_ptrs.append(ctypes.addressof(cval))
            else:
                length = self._resolve_param_len(p, norm_dims)
                if p.is_output:
                    arr = (ctype * max(length, 1))()
                    out_arrays[p.name] = (arr, p.dtype, length)
                    keepalive.append(arr)
                    arg_ptrs.append(ctypes.addressof(arr))
                elif p.is_state:
                    if use_persistent_state and p.name in self._state_bufs:
                        arr, dt, ln = self._state_bufs[p.name]
                        if ln != length:
                            raise CpuExecutionError(
                                f"Persistent state {p.name!r} length {ln} != resolved length {length}"
                            )
                        state_arrays[p.name] = (arr, dt, ln)
                        arg_ptrs.append(ctypes.addressof(arr))
                    else:
                        if states is not None and p.name in states:
                            arr = _to_c_array(states[p.name], p.dtype, length, p.name)
                        else:
                            arr = (ctype * max(length, 1))()
                        state_arrays[p.name] = (arr, p.dtype, length)
                        keepalive.append(arr)
                        arg_ptrs.append(ctypes.addressof(arr))
                else:
                    if p.name not in inputs:
                        raise CpuExecutionError(f"Missing required tensor input {p.name!r} for {self._cr.fn_name!r}")
                    arr = _to_c_array(inputs[p.name], p.dtype, length, p.name)
                    keepalive.append(arr)
                    arg_ptrs.append(ctypes.addressof(arr))

        for d in self._cr.km.dim_args:
            dc = ctypes.c_int32(norm_dims[d])
            keepalive.append(dc)
            arg_ptrs.append(ctypes.addressof(dc))

        c_budget: Optional[_CCpuAlgBudget] = None
        if self._cr.km.program.is_algorithmic:
            c_budget = _CCpuAlgBudget(
                steps_used=0,
                max_steps=10_000_000,
                evals_used=0,
                max_evals=1_000_000,
                start_ns=0,
                max_wall_ns=60_000_000_000,
                fault_code=0,
            )
            keepalive.append(c_budget)
            arg_ptrs.append(ctypes.addressof(c_budget))

        c_args = (ctypes.c_void_p * len(arg_ptrs))(*arg_ptrs)
        t0 = time.perf_counter()
        self._dispatch(c_args)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if c_budget is not None and c_budget.fault_code != 0:
            raise CpuExecutionError(
                f"CPU algorithmic execution faulted with fault_code={c_budget.fault_code} "
                f"(steps_used={c_budget.steps_used})"
            )

        with self._lock:
            self._invocations += 1
            self._total_exec_ms += elapsed_ms

        outputs = {
            name: _from_c_array(arr, dt, ln, output_as=output_as)
            for name, (arr, dt, ln) in out_arrays.items()
        }
        out_states = {
            name: _from_c_array(arr, dt, ln, output_as=output_as)
            for name, (arr, dt, ln) in state_arrays.items()
        }
        return CpuExecuteResult(
            outputs=outputs,
            states=out_states,
            elapsed_ms=elapsed_ms,
            dims=norm_dims,
        )

    def synchronize(self) -> None:
        """No-op synchronous barrier for API uniformity with async GPU handles."""
        self._ensure_alive()

    def inspect(self) -> CpuResourceInfo:
        state_bytes = sum(ctypes.sizeof(arr) for arr, _, _ in self._state_bufs.values())
        return CpuResourceInfo(
            artifact_key=self._cr.artifact_key,
            fn_name=self._cr.fn_name,
            so_path=self._cr.so_path,
            compiler_id=self._cr.compiler_id,
            openmp_enabled=self._cr.openmp_enabled,
            invocation_count=self._invocations,
            released=self._released,
            abi=self._cr.abi,
            launch=self._cr.launch,
            persistent_state_bytes=state_bytes,
            total_exec_ms=self._total_exec_ms,
        )

    def release(self) -> None:
        """Deterministically release the handle and clear persistent state buffers."""
        with self._lock:
            if self._released:
                return
            self._released = True
            self._state_bufs.clear()
            self._state_dims = None
            self._dispatch = None
            self._lib = None

    def __enter__(self) -> "CpuKernelHandle":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


# ============================================================================
# 4. Content-Addressed Engine with Concurrent Locking & Cache Management
# ============================================================================

class CpuRunnerEngine:
    """High-throughput native CPU compiler & cache manager mirroring `NvrtcEngine`."""

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        max_memory_entries: int = 256,
    ) -> None:
        if cache_dir is None:
            base = Path(tempfile.gettempdir()) / f"bean_cpu_cache_{os.getuid()}"
        else:
            base = Path(cache_dir)
        self.cache_dir = base
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._max_mem = max(1, int(max_memory_entries))
        self._mem_cache: "OrderedDict[str, CpuCompileResult]" = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _lower_input(
        self,
        program: Union[str, BeanProgram, TypedProgram, KernelModule],
        schedule: Optional[Dict[str, Any]] = None,
        fn_name: Optional[str] = None,
    ) -> Tuple[KernelModule, str]:
        if isinstance(program, KernelModule):
            km = program
            name = fn_name or f"bean_cpu_{km.name}"
            return km, name
        if isinstance(program, str):
            bp = parse_bean_source(program)
            tp = typecheck_program(bp)
        elif isinstance(program, BeanProgram):
            tp = typecheck_program(program)
        elif isinstance(program, TypedProgram):
            tp = program
        else:
            raise CpuCompileError(f"Unsupported program input type: {type(program).__name__}")
        schema = derive_schedule_schema(tp, "cpu")
        q_vec = schema.default_vector()
        sdict = schema.unpack(q_vec)
        if schedule:
            sdict.update(schedule)
        km = lower_typed_program(tp, "cpu", sdict, q_vec)
        name = fn_name or f"bean_cpu_{km.name}"
        return km, name

    def compile(
        self,
        program: Union[str, BeanProgram, TypedProgram, KernelModule],
        *,
        options: Optional[CpuCompileOptions] = None,
        schedule: Optional[Dict[str, Any]] = None,
        fn_name: Optional[str] = None,
    ) -> CpuCompileResult:
        opts = options or CpuCompileOptions()
        opts.validate()
        env = probe_cpu_environment(opts.cxx)
        if not env.available:
            raise CpuCompileError(f"Native CPU compiler unavailable: {env.detail}")

        km, resolved_fn = self._lower_input(program, schedule=schedule, fn_name=fn_name)
        cpp_src = emit_cpu(km, resolved_fn)
        abi = _build_arg_abi(km, resolved_fn)
        km.launch.arg_abi = abi

        use_omp = bool(opts.openmp and env.openmp_supported)
        flags: List[str] = [opts.opt_level, f"-std={opts.std}", "-shared", "-fPIC"]
        if use_omp:
            flags.append("-fopenmp")
        if opts.fast_math:
            flags.append("-ffast-math")
        if opts.march_native:
            flags.append("-march=native")
        flags.extend(opts.extra_flags)

        key_payload = json.dumps(
            {
                "v": "bean_cpu_v07_1",
                "compiler": env.compiler_version,
                "arch": env.arch,
                "flags": flags,
                "fn_name": resolved_fn,
                "cpp_sha256": hashlib.sha256(cpp_src.encode("utf-8")).hexdigest(),
            },
            sort_keys=True,
        ).encode("utf-8")
        artifact_key = hashlib.sha256(key_payload).hexdigest()[:32]

        with self._lock:
            cached = self._mem_cache.get(artifact_key)
            if cached is not None and Path(cached.so_path).is_file():
                self._mem_cache.move_to_end(artifact_key)
                self._hits += 1
                return CpuCompileResult(
                    artifact_key=cached.artifact_key,
                    fn_name=cached.fn_name,
                    so_path=cached.so_path,
                    cpp_source=cached.cpp_source,
                    km=km,
                    abi=abi,
                    launch=km.launch,
                    from_cache=True,
                    compile_ms=0.0,
                    compiler_id=cached.compiler_id,
                    openmp_enabled=cached.openmp_enabled,
                )

        cdir = Path(opts.cache_dir) if opts.cache_dir else self.cache_dir
        cdir.mkdir(parents=True, exist_ok=True)
        so_path = cdir / f"{resolved_fn}_{artifact_key}.so"
        lock_path = cdir / f"{artifact_key}.lock"

        t0 = time.perf_counter()
        from_disk_cache = False

        with open(lock_path, "wb") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                if so_path.is_file() and so_path.stat().st_size > 0:
                    from_disk_cache = True
                else:
                    # Atomic compile into unique temporary files, then atomic os.replace
                    with tempfile.TemporaryDirectory(dir=str(cdir), prefix="bean_build_") as td:
                        tmp_cpp = Path(td) / f"{resolved_fn}.cpp"
                        tmp_so = Path(td) / f"{resolved_fn}.so"
                        tmp_cpp.write_text(cpp_src, encoding="utf-8")
                        cmd = [env.compiler, *flags, str(tmp_cpp), "-o", str(tmp_so), "-lm"]
                        try:
                            proc = subprocess.run(
                                cmd,
                                capture_output=True,
                                text=True,
                                timeout=opts.timeout_s,
                            )
                        except subprocess.TimeoutExpired as exc:
                            raise CpuCompileError(
                                f"CPU compilation timed out after {opts.timeout_s}s for {resolved_fn}"
                            ) from exc
                        if proc.returncode != 0 or not tmp_so.is_file():
                            raise CpuCompileError(
                                f"Native CPU compilation failed (rc={proc.returncode}) for {resolved_fn}:\n"
                                f"cmd: {' '.join(cmd)}\nstderr:\n{proc.stderr}"
                            )
                        os.replace(str(tmp_so), str(so_path))
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)

        compile_ms = (time.perf_counter() - t0) * 1000.0
        result = CpuCompileResult(
            artifact_key=artifact_key,
            fn_name=resolved_fn,
            so_path=str(so_path),
            cpp_source=cpp_src,
            km=km,
            abi=abi,
            launch=km.launch,
            from_cache=from_disk_cache,
            compile_ms=0.0 if from_disk_cache else compile_ms,
            compiler_id=env.compiler_version,
            openmp_enabled=use_omp,
        )
        with self._lock:
            if from_disk_cache:
                self._hits += 1
            else:
                self._misses += 1
            self._mem_cache[artifact_key] = result
            while len(self._mem_cache) > self._max_mem:
                self._mem_cache.popitem(last=False)
        return result

    def load(self, compile_result: CpuCompileResult) -> CpuKernelHandle:
        return CpuKernelHandle(compile_result, self)

    def cache_stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "memory_entries": len(self._mem_cache),
            }

    def clear_cache(self, clear_disk: bool = False) -> None:
        with self._lock:
            self._mem_cache.clear()
        if clear_disk and self.cache_dir.is_dir():
            for p in self.cache_dir.glob("*.so"):
                try:
                    p.unlink()
                except OSError:
                    pass


_DEFAULT_ENGINE: Optional[CpuRunnerEngine] = None
_DEFAULT_ENGINE_LOCK = threading.Lock()


def get_default_cpu_engine() -> CpuRunnerEngine:
    global _DEFAULT_ENGINE
    with _DEFAULT_ENGINE_LOCK:
        if _DEFAULT_ENGINE is None:
            _DEFAULT_ENGINE = CpuRunnerEngine()
        return _DEFAULT_ENGINE


def compile_cpu(
    program: Union[str, BeanProgram, TypedProgram, KernelModule],
    *,
    options: Optional[CpuCompileOptions] = None,
    schedule: Optional[Dict[str, Any]] = None,
    fn_name: Optional[str] = None,
) -> CpuCompileResult:
    return get_default_cpu_engine().compile(program, options=options, schedule=schedule, fn_name=fn_name)


def load_cpu(compile_result: CpuCompileResult) -> CpuKernelHandle:
    return get_default_cpu_engine().load(compile_result)


def execute_cpu(
    handle: CpuKernelHandle,
    inputs: Mapping[str, Any],
    dims: Mapping[str, int],
    *,
    states: Optional[Mapping[str, Any]] = None,
    use_persistent_state: bool = False,
    output_as: str = "list",
) -> CpuExecuteResult:
    return handle.execute(
        inputs,
        dims,
        states=states,
        use_persistent_state=use_persistent_state,
        output_as=output_as,
    )


def inspect_cpu(handle: CpuKernelHandle) -> CpuResourceInfo:
    return handle.inspect()


def release_cpu(handle: CpuKernelHandle) -> None:
    handle.release()
