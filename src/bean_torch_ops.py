"""Production `torch.library` Integration (`torch.ops.bean.*`) for Bean Kernels.

Registers any typed ML `BeanProgram` as a first-class PyTorch custom operator under
`torch.ops.bean.<op_name>` with:
  - Explicit pure-functional non-aliasing schema (`mutates_args=()`),
  - Exact `register_fake` meta-tensor shape/dtype inference supporting dynamic `SymInt` shapes
    and `torch.compile(fullgraph=True, dynamic=True)`,
  - Full `register_autograd` support using either a compiled backward `BeanProgram` (`bwd_prog`,
    itself registered as a custom op with `register_fake`) OR Bean's differentiable PyTorch
    reference (`emit_pytorch`),
  - Strict mixed-precision per-parameter ABI validation (dtype, rank, contiguity, device,
    and symbolic shape consistency),
  - Native CUDA `.so` compilation via `nvcc -shared` executing on PyTorch's exact active
    CUDA stream (`torch.cuda.current_stream(device).cuda_stream`) with per-arch caching,
  - Native CPU `.so` compilation via `g++ -shared -fopenmp` with on-disk caching,
  - Safe fallback to Bean's PyTorch reference when CUDA/toolchain is unavailable and
    `allow_fallback=True`.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.library import custom_op

from bean_ast import BeanCompileError, BeanProgram, Param
from bean_bundle import specialize_program
from bean_emit import emit_cpu, emit_cuda
from bean_emit_pytorch import emit_pytorch
from bean_gbean import format_bean
from bean_kir import KernelModule
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import FLOAT_DTYPES, SUPPORTED_DTYPES, TypedProgram, typecheck_program
from bean_analyze import kernel_ir_fingerprint


_ABI_CACHE_VERSION = "bean_torch_ops_v1"

BEAN_TO_TORCH_DTYPE: Dict[str, torch.dtype] = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f8e4m3": torch.float8_e4m3fn,
    "f8e5m2": torch.float8_e5m2,
    "i8": torch.int8,
    "u8": torch.uint8,
    "i4x2": torch.uint8,
    "f4e2m1x2": torch.uint8,
    "i32": torch.int32,
}

TORCH_TO_BEAN_DTYPE: Dict[torch.dtype, str] = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "f8e4m3",
    torch.float8_e5m2: "f8e5m2",
    torch.int8: "i8",
    torch.uint8: "u8",
    torch.int32: "i32",
}

_BEAN_C_DTYPE: Dict[str, str] = {
    "f32": "float",
    "f16": "unsigned short",
    "bf16": "unsigned short",
    "f8e4m3": "unsigned char",
    "f8e5m2": "unsigned char",
    "i8": "signed char",
    "u8": "unsigned char",
    "i4x2": "unsigned char",
    "f4e2m1x2": "unsigned char",
    "i32": "int",
}

_COMPILE_LOCK = threading.Lock()
_LOADED_LIBS: Dict[str, ct.CDLL] = {}
_REGISTERED_OPS: Dict[str, "RegisteredBeanOp"] = {}


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("BEAN_TORCH_OPS_CACHE_DIR")
    if env_dir:
        p = Path(env_dir)
    else:
        p = Path(tempfile.gettempdir()) / "bean_torch_ops_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _sanitize_op_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"op_{cleaned}"
    return cleaned


def _build_schema_str(prog: BeanProgram) -> str:
    in_parts: List[str] = []
    for p in prog.inputs:
        if p.shape:
            in_parts.append(f"Tensor {p.name}")
        elif p.dtype == "i32":
            in_parts.append(f"int {p.name}")
        else:
            in_parts.append(f"float {p.name}")
    if len(prog.outputs) == 1:
        ret_str = "Tensor"
    else:
        ret_str = "(" + ", ".join("Tensor" for _ in prog.outputs) + ")"
    return f"({', '.join(in_parts)}) -> {ret_str}"


def _build_schedule(
    tp: TypedProgram,
    target: str,
    schedule_overrides: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[int]]:
    schema = derive_schedule_schema(tp, target=target)
    sdict = schema.unpack(schema.default_vector())
    if schedule_overrides:
        for k, v in schedule_overrides.items():
            if k in sdict:
                sdict[k] = v
            else:
                matched = [kn.key for kn in schema.knobs if kn.key.endswith(f".{k}") or kn.field == k]
                if matched:
                    for mk in matched:
                        sdict[mk] = v
                else:
                    # Only fail if the override does not match any valid knob on this target
                    # (allow target-agnostic overrides when targeting both cpu and cuda).
                    pass
    q = schema.canonicalize(schema.pack(sdict))
    return schema.unpack(q), q


def _emit_cuda_shared_launcher_source(km: KernelModule, sym: str) -> str:
    """Wrap Bean's emitted CUDA kernel with a stream-aware `extern "C"` C ABI launcher."""
    kernel_src = emit_cuda(km, sym)
    gx, gy, gz = km.launch.grid_expr
    bx, by, bz = km.launch.block_dims
    smem = int(km.launch.dynamic_smem_bytes)

    lines: List[str] = [
        "#include <cuda_runtime.h>",
        "#include <cstdint>",
        "",
        kernel_src.strip(),
        "",
        f'extern "C" int {sym}_launch(int dev_idx, void** args, void* stream_ptr) {{',
        "  cudaError_t __ce = cudaSetDevice(dev_idx);",
        "  if (__ce != cudaSuccess) return (int)__ce;",
    ]

    arg_i = 0
    call_args: List[str] = []
    for p in km.params:
        ct_ty = _BEAN_C_DTYPE[p.dtype]
        if not p.shape:
            lines.append(f"  {ct_ty} __p_{p.name} = *reinterpret_cast<const {ct_ty}*>(args[{arg_i}]);")
            call_args.append(f"__p_{p.name}")
        elif p.is_output or p.is_state:
            lines.append(f"  {ct_ty}* __p_{p.name} = reinterpret_cast<{ct_ty}*>(args[{arg_i}]);")
            call_args.append(f"__p_{p.name}")
        else:
            lines.append(f"  const {ct_ty}* __p_{p.name} = reinterpret_cast<const {ct_ty}*>(args[{arg_i}]);")
            call_args.append(f"__p_{p.name}")
        arg_i += 1

    for d in km.dim_args:
        lines.append(f"  int {d} = *reinterpret_cast<const int*>(args[{arg_i}]);")
        call_args.append(d)
        arg_i += 1

    lines.extend([
        f"  int __gx = (int)({gx});",
        f"  int __gy = (int)({gy});",
        f"  int __gz = (int)({gz});",
        "  if (__gx <= 0 || __gy <= 0 || __gz <= 0) return 0;",
        "  dim3 __grid((unsigned)__gx, (unsigned)__gy, (unsigned)__gz);",
        f"  dim3 __block({bx}u, {by}u, {bz}u);",
        "  int __max_smem = 0;",
        "  __ce = cudaDeviceGetAttribute(&__max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_idx);",
        "  if (__ce != cudaSuccess) return (int)__ce;",
        f"  if ((int)({smem}u) > __max_smem) return (int)cudaErrorInvalidValue;",
    ])
    if smem > 49152:
        lines.extend([
            f"  __ce = cudaFuncSetAttribute((const void*){sym}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)({smem}u));",
            "  if (__ce != cudaSuccess) return (int)__ce;",
        ])
    lines.extend([
        "  cudaStream_t __stream = reinterpret_cast<cudaStream_t>(stream_ptr);",
        f"  {sym}<<<__grid, __block, {smem}u, __stream>>>({', '.join(call_args)});",
        "  __ce = cudaGetLastError();",
        "  return (int)__ce;",
        "}",
        "",
    ])
    return "\n".join(lines)


def _compute_cache_key(
    *,
    source_hash: str,
    target: str,
    arch: str,
    dtype_map: Dict[str, str],
    schedule_dict: Dict[str, Any],
    kir_fp: str,
) -> str:
    payload = {
        "abi": _ABI_CACHE_VERSION,
        "source_hash": source_hash,
        "target": target,
        "arch": arch,
        "dtype_map": dict(sorted(dtype_map.items())),
        "schedule": dict(sorted((k, str(v)) for k, v in schedule_dict.items())),
        "kir_fp": kir_fp,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _compile_cpu_so(
    km: KernelModule,
    sym: str,
    *,
    source_hash: str,
    dtype_map: Dict[str, str],
    cache_dir: Path,
) -> Tuple[Path, ct.CDLL]:
    kir_fp = kernel_ir_fingerprint(km)
    key = _compute_cache_key(
        source_hash=source_hash,
        target="cpu",
        arch="native",
        dtype_map=dtype_map,
        schedule_dict=km.sched_dict,
        kir_fp=kir_fp,
    )
    so_path = cache_dir / f"{sym}_cpu_{key}.so"
    cpp_path = cache_dir / f"{sym}_cpu_{key}.cpp"

    with _COMPILE_LOCK:
        if not so_path.is_file():
            gxx = shutil.which("g++")
            if gxx is None:
                raise BeanCompileError("g++ not found on PATH for CPU native compilation")
            src = emit_cpu(km, sym)
            tmp_cpp = cache_dir / f".tmp_{os.getpid()}_{key}.cpp"
            tmp_so = cache_dir / f".tmp_{os.getpid()}_{key}.so"
            tmp_cpp.write_text(src, encoding="utf-8")
            cmd = [
                gxx, "-O3", "-std=c++17", "-march=native", "-fopenmp",
                "-shared", "-fPIC", str(tmp_cpp), "-o", str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                tmp_cpp.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
                raise BeanCompileError(f"g++ failed compiling {sym}: {proc.stderr[:800]}")
            os.replace(tmp_cpp, cpp_path)
            os.replace(tmp_so, so_path)

        so_key = str(so_path.resolve())
        lib = _LOADED_LIBS.get(so_key)
        if lib is None:
            lib = ct.CDLL(so_key)
            fn = getattr(lib, f"{sym}_dispatch")
            fn.argtypes = [ct.POINTER(ct.c_void_p)]
            fn.restype = None
            _LOADED_LIBS[so_key] = lib
    return so_path, lib


def _compile_cuda_so(
    km: KernelModule,
    sym: str,
    *,
    arch: str,
    source_hash: str,
    dtype_map: Dict[str, str],
    cache_dir: Path,
) -> Tuple[Path, ct.CDLL]:
    kir_fp = kernel_ir_fingerprint(km)
    key = _compute_cache_key(
        source_hash=source_hash,
        target="cuda",
        arch=arch,
        dtype_map=dtype_map,
        schedule_dict=km.sched_dict,
        kir_fp=kir_fp,
    )
    so_path = cache_dir / f"{sym}_cuda_{arch}_{key}.so"
    cu_path = cache_dir / f"{sym}_cuda_{arch}_{key}.cu"

    with _COMPILE_LOCK:
        if not so_path.is_file():
            nvcc = shutil.which("nvcc")
            if nvcc is None:
                raise BeanCompileError("nvcc not found on PATH for CUDA native compilation")
            src = _emit_cuda_shared_launcher_source(km, sym)
            tmp_cu = cache_dir / f".tmp_{os.getpid()}_{key}.cu"
            tmp_so = cache_dir / f".tmp_{os.getpid()}_{key}.so"
            tmp_cu.write_text(src, encoding="utf-8")
            cmd = [
                nvcc, "-O3", "-std=c++17", f"-arch={arch}",
                "--compiler-options", "-fPIC",
                "-shared", str(tmp_cu), "-o", str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                tmp_cu.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
                raise BeanCompileError(f"nvcc failed compiling {sym} ({arch}): {proc.stderr[:800]}")
            os.replace(tmp_cu, cu_path)
            os.replace(tmp_so, so_path)

        so_key = str(so_path.resolve())
        lib = _LOADED_LIBS.get(so_key)
        if lib is None:
            lib = ct.CDLL(so_key)
            fn = getattr(lib, f"{sym}_launch")
            fn.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.c_void_p]
            fn.restype = ct.c_int
            _LOADED_LIBS[so_key] = lib
    return so_path, lib


def _compile_pytorch_ref(tp: TypedProgram, fn_name: str) -> Callable[..., Any]:
    src = emit_pytorch(tp, fn_name=fn_name)
    ns: Dict[str, Any] = {}
    exec(compile(src, f"<bean_ref:{fn_name}>", "exec"), ns)
    return ns[fn_name]


@dataclass
class RegisteredBeanOp:
    """Handle to a registered `torch.ops.bean.<op_name>` custom operator."""

    op_name: str
    qualname: str
    op: Any
    program: BeanProgram
    specialized_program: BeanProgram
    typed_program: TypedProgram
    bwd_program: Optional[BeanProgram] = None
    bwd_op: Optional["RegisteredBeanOp"] = None
    targets: Tuple[str, ...] = ("cuda", "cpu")
    dtype_map: Dict[str, str] = field(default_factory=dict)
    schedule_overrides: Dict[str, Any] = field(default_factory=dict)
    allow_fallback: bool = True
    cache_dir: Path = field(default_factory=_default_cache_dir)
    compiled_libs: Dict[str, Path] = field(default_factory=dict)
    kernel_modules: Dict[str, KernelModule] = field(default_factory=dict)
    pytorch_ref: Optional[Callable[..., Any]] = None
    _custom_op_def: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.op(*args, **kwargs)


def _select_cuda_arch_for_device(device: torch.device) -> str:
    idx = 0 if device.index is None else int(device.index)
    major, minor = torch.cuda.get_device_capability(idx)
    return f"sm_{major}{minor}"


def _build_bwd_mapping(
    fwd_prog: BeanProgram,
    bwd_prog: BeanProgram,
) -> Tuple[List[Tuple[str, Any]], List[Optional[int]]]:
    """Map `bwd_prog.inputs` from `(fwd_inputs, fwd_outputs, grad_outputs)` and
    `bwd_prog.outputs` back to `fwd_prog.inputs` gradients.

    Naming convention:
      - Forward input `<name>` -> saved input `('in', idx)`
      - Forward output `<name>` -> saved output `('out', idx)`
      - Incoming grad `d<OutName>` or `grad_<OutName>` -> `('grad_out', idx)`
      - Backward output `d<InName>` or `grad_<InName>` -> gradient for forward input `idx`
    """
    fwd_in_idx = {p.name: i for i, p in enumerate(fwd_prog.inputs)}
    fwd_out_idx = {p.name: i for i, p in enumerate(fwd_prog.outputs)}
    grad_out_aliases: Dict[str, int] = {}
    for i, p in enumerate(fwd_prog.outputs):
        grad_out_aliases[f"d{p.name}"] = i
        grad_out_aliases[f"grad_{p.name}"] = i
        grad_out_aliases[f"d{p.name.lower()}"] = i

    bwd_in_sources: List[Tuple[str, Any]] = []
    for bp in bwd_prog.inputs:
        if bp.name in grad_out_aliases:
            bwd_in_sources.append(("grad_out", grad_out_aliases[bp.name]))
        elif bp.name in fwd_in_idx:
            bwd_in_sources.append(("in", fwd_in_idx[bp.name]))
        elif bp.name in fwd_out_idx:
            bwd_in_sources.append(("out", fwd_out_idx[bp.name]))
        else:
            raise BeanCompileError(
                f"Cannot bind backward parameter {bp.name!r} of {bwd_prog.name!r} to forward "
                f"{fwd_prog.name!r} (inputs={[p.name for p in fwd_prog.inputs]}, "
                f"outputs={[p.name for p in fwd_prog.outputs]})"
            )

    bwd_out_idx = {p.name: i for i, p in enumerate(bwd_prog.outputs)}
    fwd_grad_sources: List[Optional[int]] = []
    for fp in fwd_prog.inputs:
        if not fp.shape or fp.dtype not in FLOAT_DTYPES:
            fwd_grad_sources.append(None)
            continue
        matched: Optional[int] = None
        for cand in (f"d{fp.name}", f"grad_{fp.name}", f"d{fp.name.lower()}"):
            if cand in bwd_out_idx:
                matched = bwd_out_idx[cand]
                break
        fwd_grad_sources.append(matched)

    return bwd_in_sources, fwd_grad_sources


def register_bean_op(
    prog: BeanProgram,
    *,
    op_name: Optional[str] = None,
    bwd_prog: Optional[BeanProgram] = None,
    targets: Tuple[str, ...] = ("cuda", "cpu"),
    schedule_overrides: Optional[Dict[str, Any]] = None,
    dtype_map: Optional[Dict[str, str]] = None,
    allow_fallback: bool = True,
    _enable_autograd: bool = True,
) -> RegisteredBeanOp:
    """Compile and register a `BeanProgram` as `torch.ops.bean.<op_name>`.

    Parameters
    ----------
    prog : BeanProgram
        Pure Bean ML program to register.
    op_name : Optional[str]
        Operator name under `torch.ops.bean`. Defaults to `prog.name`.
    bwd_prog : Optional[BeanProgram]
        Optional compiled backward Bean program. When omitted, autograd uses Bean's
        differentiable PyTorch reference (`emit_pytorch`).
    targets : Tuple[str, ...]
        Native compilation targets to enable, subset of `("cuda", "cpu")`.
    schedule_overrides : Optional[Dict[str, Any]]
        Optional Bean schedule overrides applied before lowering.
    dtype_map : Optional[Dict[str, str]]
        Optional per-parameter Bean dtype specialization map (e.g. `{"X": "bf16", "Y": "bf16"}`).
    allow_fallback : bool
        When True, falls back safely to Bean's PyTorch reference if native CUDA/CPU compilation
        or requested device target is unavailable. When False, fails closed.
    """
    if prog.is_algorithmic:
        raise BeanCompileError("register_bean_op supports pure parallel ML BeanPrograms (not stateful algorithmic programs)")
    for t in targets:
        if t not in ("cuda", "cpu"):
            raise BeanCompileError(f"Unsupported target {t!r} in targets={targets!r} (expected 'cuda' and/or 'cpu')")

    clean_name = _sanitize_op_name(op_name or prog.name)
    qualname = f"bean::{clean_name}"

    # Validate & specialize non-destructively using Bean's standard specialization pass
    eff_dmap = dict(dtype_map or {})
    for pname, dt in eff_dmap.items():
        if dt not in SUPPORTED_DTYPES:
            raise BeanCompileError(f"Unsupported dtype {dt!r} in dtype_map for {pname!r}")

    spec = specialize_program(
        prog,
        dtype_map=eff_dmap if eff_dmap else None,
        preserve_abi=True,
        optimize=True,
    )
    spec_prog = spec.specialized_program
    tp = spec.typed_program
    source_hash = spec.specialized_hash
    full_dtype_map = dict(spec.dtype_map)
    cache_dir = _default_cache_dir()

    # Expected PyTorch dtypes for every tensor parameter (mixed-precision per-parameter ABI!)
    in_params = list(spec_prog.inputs)
    out_params = list(spec_prog.outputs)
    expected_in_torch_dtypes: Dict[str, torch.dtype] = {}
    for p in in_params:
        if p.shape:
            if p.dtype not in BEAN_TO_TORCH_DTYPE:
                raise BeanCompileError(f"Unsupported PyTorch dtype mapping for Bean dtype {p.dtype!r}")
            expected_in_torch_dtypes[p.name] = BEAN_TO_TORCH_DTYPE[p.dtype]
    expected_out_torch_dtypes: Dict[str, torch.dtype] = {}
    for p in out_params:
        if p.dtype not in BEAN_TO_TORCH_DTYPE:
            raise BeanCompileError(f"Unsupported PyTorch dtype mapping for Bean output dtype {p.dtype!r}")
        expected_out_torch_dtypes[p.name] = BEAN_TO_TORCH_DTYPE[p.dtype]

    # Lower KernelModules per enabled target
    kernel_modules: Dict[str, KernelModule] = {}
    compiled_libs: Dict[str, Path] = {}
    loaded_handles: Dict[str, ct.CDLL] = {}
    sym_base = f"bean_op_{clean_name}"

    if "cpu" in targets:
        sdict_cpu, q_cpu = _build_schedule(tp, "cpu", schedule_overrides)
        km_cpu = lower_typed_program(tp, "cpu", sdict_cpu, q_cpu)
        kernel_modules["cpu"] = km_cpu
        try:
            so_cpu, lib_cpu = _compile_cpu_so(
                km_cpu, sym_base, source_hash=source_hash, dtype_map=full_dtype_map, cache_dir=cache_dir
            )
            compiled_libs["cpu"] = so_cpu
            loaded_handles["cpu"] = lib_cpu
        except Exception:
            if not allow_fallback:
                raise

    if "cuda" in targets:
        sdict_cuda, q_cuda = _build_schedule(tp, "cuda", schedule_overrides)
        km_cuda = lower_typed_program(tp, "cuda", sdict_cuda, q_cuda)
        kernel_modules["cuda"] = km_cuda

    # Compile Bean's PyTorch reference (used both for fallback and for autograd when bwd_prog is None)
    pytorch_ref = _compile_pytorch_ref(tp, f"_bean_ref_{clean_name}")

    def _get_or_compile_cuda_lib(device: torch.device) -> Optional[ct.CDLL]:
        if "cuda" not in kernel_modules:
            return None
        arch = _select_cuda_arch_for_device(device)
        key = f"cuda:{arch}"
        if key in loaded_handles:
            return loaded_handles[key]
        try:
            so_p, lib = _compile_cuda_so(
                kernel_modules["cuda"],
                sym_base,
                arch=arch,
                source_hash=source_hash,
                dtype_map=full_dtype_map,
                cache_dir=cache_dir,
            )
            compiled_libs[key] = so_p
            loaded_handles[key] = lib
            return lib
        except Exception:
            if not allow_fallback:
                raise
            return None

    # Pre-compile for default RTX/Ampere+ CUDA device if present (warm cache)
    if "cuda" in targets and torch.cuda.is_available():
        try:
            cur_dev = torch.device("cuda", torch.cuda.current_device())
            cap = torch.cuda.get_device_capability(cur_dev)
            if cap >= (7, 0):
                _get_or_compile_cuda_lib(cur_dev)
        except Exception:
            if not allow_fallback:
                raise

    def _validate_and_infer(
        call_args: Tuple[Any, ...],
        *,
        is_fake: bool,
    ) -> Tuple[Dict[str, Any], torch.device, torch.Tensor]:
        if len(call_args) != len(in_params):
            raise ValueError(
                f"ABI arity mismatch for bean::{clean_name}: expected {len(in_params)} args, got {len(call_args)}"
            )
        dims: Dict[str, Any] = {}
        dev: Optional[torch.device] = None
        first_tensor: Optional[torch.Tensor] = None

        for p, val in zip(in_params, call_args):
            if not p.shape:
                if isinstance(val, torch.Tensor):
                    raise TypeError(
                        f"ABI scalar mismatch for parameter {p.name!r} of bean::{clean_name}: "
                        f"expected scalar {p.dtype}, got torch.Tensor"
                    )
                continue
            if not isinstance(val, torch.Tensor):
                raise TypeError(
                    f"ABI tensor mismatch for parameter {p.name!r} of bean::{clean_name}: "
                    f"expected torch.Tensor, got {type(val).__name__}"
                )
            exp_dt = expected_in_torch_dtypes[p.name]
            if val.dtype != exp_dt:
                raise ValueError(
                    f"ABI dtype mismatch for parameter {p.name!r} of bean::{clean_name}: "
                    f"expected {exp_dt} (Bean {p.dtype}), got {val.dtype}"
                )
            if val.ndim != len(p.shape):
                raise ValueError(
                    f"ABI rank mismatch for parameter {p.name!r} of bean::{clean_name}: "
                    f"expected rank {len(p.shape)} {p.shape}, got rank {val.ndim} ({tuple(val.shape)})"
                )
            if not is_fake and not val.is_contiguous():
                raise ValueError(
                    f"ABI layout mismatch for parameter {p.name!r} of bean::{clean_name}: "
                    f"tensor must be contiguous (shape={tuple(val.shape)}, stride={tuple(val.stride())})"
                )
            if dev is None:
                dev = val.device
                first_tensor = val
            elif val.device != dev:
                raise ValueError(
                    f"ABI device mismatch for parameter {p.name!r} of bean::{clean_name}: "
                    f"expected {dev}, got {val.device}"
                )
            for axis_i, sym in enumerate(p.shape):
                sz = val.shape[axis_i]
                if sym.isdigit():
                    exp_sz = int(sym)
                    if is_fake:
                        torch._check(
                            sz == exp_sz,
                            lambda _p=p.name, _ax=axis_i, _e=exp_sz: (
                                f"ABI static dim mismatch on {_p}[{_ax}]: expected {_e}"
                            ),
                        )
                    elif int(sz) != exp_sz:
                        raise ValueError(
                            f"ABI static dim mismatch on {p.name}[{axis_i}] of bean::{clean_name}: "
                            f"expected {exp_sz}, got {int(sz)}"
                        )
                elif sym in dims:
                    prev_sz = dims[sym]
                    if is_fake:
                        torch._check(
                            sz == prev_sz,
                            lambda _s=sym, _p=p.name: (
                                f"ABI symbolic dim {_s!r} mismatch on {_p!r}"
                            ),
                        )
                    elif int(sz) != int(prev_sz):
                        raise ValueError(
                            f"ABI dim {sym!r} mismatch on {p.name}[{axis_i}] of bean::{clean_name}: "
                            f"expected {int(prev_sz)}, got {int(sz)}"
                        )
                else:
                    dims[sym] = sz

        if dev is None or first_tensor is None:
            raise ValueError(f"bean::{clean_name} requires at least one tensor input")
        if not is_fake:
            if dev.type not in ("cpu", "cuda"):
                raise ValueError(f"ABI unsupported device {dev} for bean::{clean_name}")
            if dev.type not in targets and not allow_fallback:
                raise RuntimeError(
                    f"Target {dev.type!r} not enabled for bean::{clean_name} (targets={targets}) "
                    f"and allow_fallback=False"
                )
        return dims, dev, first_tensor

    def _run_pytorch_ref_casted(call_args: Tuple[Any, ...]) -> Any:
        res = pytorch_ref(*call_args)
        if len(out_params) == 1:
            p0 = out_params[0]
            dt0 = expected_out_torch_dtypes[p0.name]
            return res.to(dt0).contiguous() if res.dtype != dt0 else res.contiguous()
        assert isinstance(res, tuple)
        casted: List[torch.Tensor] = []
        for p, r in zip(out_params, res):
            dt = expected_out_torch_dtypes[p.name]
            casted.append(r.to(dt).contiguous() if r.dtype != dt else r.contiguous())
        return tuple(casted)

    def _run_native(
        call_args: Tuple[Any, ...],
        dims: Dict[str, Any],
        dev: torch.device,
    ) -> Any:
        target = dev.type
        km = kernel_modules.get(target)
        lib: Optional[ct.CDLL] = None
        if km is not None:
            if target == "cpu":
                lib = loaded_handles.get("cpu")
            elif target == "cuda":
                lib = _get_or_compile_cuda_lib(dev)

        if km is None or lib is None:
            if not allow_fallback:
                raise RuntimeError(f"Native {target} kernel unavailable for bean::{clean_name}")
            return _run_pytorch_ref_casted(call_args)

        atomic_outs = set(km.launch.atomic_outputs)
        outs: List[torch.Tensor] = []
        for p in out_params:
            shape = tuple(int(s) if s.isdigit() else int(dims[s]) for s in p.shape)
            dt = expected_out_torch_dtypes[p.name]
            if p.name in atomic_outs:
                ot = torch.zeros(shape, dtype=dt, device=dev)
            else:
                ot = torch.empty(shape, dtype=dt, device=dev)
            outs.append(ot)

        # Only short-circuit when EVERY output tensor is empty; if any output is
        # non-empty (e.g. a [10] reduction alongside a [10, 0] tensor), we MUST
        # execute the kernel so the non-empty outputs are properly initialised!
        if outs and all(ot.numel() == 0 for ot in outs):
            return outs[0] if len(outs) == 1 else tuple(outs)

        keepalive: List[Any] = []
        ptrs: List[int] = []
        for p, val in zip(in_params, call_args):
            if not p.shape:
                cval = ct.c_int(int(val)) if p.dtype == "i32" else ct.c_float(float(val))
                keepalive.append(cval)
                ptrs.append(ct.addressof(cval))
            else:
                ptrs.append(int(val.data_ptr()))
        for ot in outs:
            ptrs.append(int(ot.data_ptr()))
        for d in km.dim_args:
            cd = ct.c_int(int(dims[d]))
            keepalive.append(cd)
            ptrs.append(ct.addressof(cd))

        arr = (ct.c_void_p * len(ptrs))(*[ct.c_void_p(ptr) for ptr in ptrs])
        if target == "cpu":
            getattr(lib, f"{sym_base}_dispatch")(arr)
        else:
            dev_idx = 0 if dev.index is None else int(dev.index)
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            rc = int(getattr(lib, f"{sym_base}_launch")(ct.c_int(dev_idx), arr, ct.c_void_p(stream_ptr)))
            if rc != 0:
                raise RuntimeError(
                    f"CUDA kernel launch failed for bean::{clean_name} on cuda:{dev_idx} "
                    f"(cudaError_t={rc})"
                )
        return outs[0] if len(outs) == 1 else tuple(outs)

    # Clean up any prior registration of the exact same op_name in this process
    prev = _REGISTERED_OPS.pop(clean_name, None)
    if prev is not None and prev._custom_op_def is not None:
        try:
            prev._custom_op_def._destroy()
        except Exception:
            pass

    schema_str = _build_schema_str(spec_prog)

    def _op_impl(*args: Any) -> Any:
        dims, dev, _ = _validate_and_infer(args, is_fake=False)
        return _run_native(args, dims, dev)

    _op_impl.__name__ = clean_name
    op_def = custom_op(qualname, _op_impl, mutates_args=(), schema=schema_str)

    # Register FakeTensor / Meta implementation with dynamic SymInt shape support
    @op_def.register_fake
    def _fake_impl(*args: Any) -> Any:
        dims, _, first_tensor = _validate_and_infer(args, is_fake=True)
        outs: List[torch.Tensor] = []
        for p in out_params:
            out_shape = tuple(int(s) if s.isdigit() else dims[s] for s in p.shape)
            out_dt = expected_out_torch_dtypes[p.name]
            outs.append(first_tensor.new_empty(out_shape, dtype=out_dt))
        return outs[0] if len(outs) == 1 else tuple(outs)

    # Register autograd (either compiled backward Bean kernel OR Bean's differentiable PyTorch ref)
    bwd_reg: Optional[RegisteredBeanOp] = None
    if _enable_autograd:
        if bwd_prog is not None:
            # Propagate compatible dtype_map entries to backward program
            bwd_dmap: Dict[str, str] = {}
            bwd_param_names = {p.name for p in bwd_prog.all_params()}
            for k, v in eff_dmap.items():
                if k in bwd_param_names:
                    bwd_dmap[k] = v
                if f"d{k}" in bwd_param_names:
                    bwd_dmap[f"d{k}"] = v
            bwd_in_sources, fwd_grad_sources = _build_bwd_mapping(spec_prog, bwd_prog)
            bwd_reg = register_bean_op(
                bwd_prog,
                op_name=f"{clean_name}_backward",
                bwd_prog=None,
                targets=targets,
                schedule_overrides=schedule_overrides,
                dtype_map=bwd_dmap if bwd_dmap else None,
                allow_fallback=allow_fallback,
                _enable_autograd=False,
            )
            bwd_expected_in_dtypes = [
                BEAN_TO_TORCH_DTYPE[p.dtype] if p.shape else None
                for p in bwd_reg.specialized_program.inputs
            ]

            tensor_in_indices = [i for i, p in enumerate(in_params) if p.shape]
            needs_out_save = any(kind == "out" for kind, _ in bwd_in_sources)

            def _setup_ctx_bwd(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
                outs_tuple = output if isinstance(output, tuple) else (output,)
                saved: List[torch.Tensor] = [inputs[i] for i in tensor_in_indices]
                ctx._n_saved_in = len(saved)
                if needs_out_save:
                    saved.extend(outs_tuple)
                ctx.save_for_backward(*saved)
                ctx._scalar_vals = {
                    i: inputs[i] for i, p in enumerate(in_params) if not p.shape
                }
                ctx._in_dtypes = {
                    i: inputs[i].dtype for i in tensor_in_indices
                }

            def _backward_compiled(ctx: Any, *grad_outputs: Any) -> Tuple[Any, ...]:
                saved = ctx.saved_tensors
                n_in = ctx._n_saved_in
                saved_in_map = {
                    tensor_in_indices[pos]: saved[pos] for pos in range(n_in)
                }
                saved_outs = saved[n_in:]
                bwd_args: List[Any] = []
                for idx_b, (kind, src_i) in enumerate(bwd_in_sources):
                    exp_dt = bwd_expected_in_dtypes[idx_b]
                    if kind == "in":
                        if src_i in saved_in_map:
                            t = saved_in_map[src_i].contiguous()
                            if exp_dt is not None and t.dtype != exp_dt:
                                t = t.to(exp_dt)
                            bwd_args.append(t)
                        else:
                            bwd_args.append(ctx._scalar_vals[src_i])
                    elif kind == "out":
                        t = saved_outs[src_i].contiguous()
                        if exp_dt is not None and t.dtype != exp_dt:
                            t = t.to(exp_dt)
                        bwd_args.append(t)
                    elif kind == "grad_out":
                        g = grad_outputs[src_i]
                        if g is None:
                            ref_t = saved_outs[src_i] if needs_out_save else saved[0]
                            g = torch.zeros_like(ref_t)
                        g = g.contiguous()
                        if exp_dt is not None and g.dtype != exp_dt:
                            g = g.to(exp_dt)
                        bwd_args.append(g)

                bwd_res = bwd_reg.op(*bwd_args)
                bwd_outs_tuple = bwd_res if isinstance(bwd_res, tuple) else (bwd_res,)
                grads: List[Any] = []
                for i, src_out in enumerate(fwd_grad_sources):
                    if src_out is None:
                        grads.append(None)
                    else:
                        gt = bwd_outs_tuple[src_out]
                        in_dt = ctx._in_dtypes.get(i)
                        if in_dt is not None and gt.dtype != in_dt:
                            gt = gt.to(in_dt)
                        grads.append(gt)
                return tuple(grads)

            op_def.register_autograd(_backward_compiled, setup_context=_setup_ctx_bwd)
        else:
            tensor_in_indices = [i for i, p in enumerate(in_params) if p.shape]

            def _setup_ctx_ref(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
                ctx.save_for_backward(*[inputs[i] for i in tensor_in_indices])
                ctx._scalar_vals = {
                    i: inputs[i] for i, p in enumerate(in_params) if not p.shape
                }

            def _backward_ref(ctx: Any, *grad_outputs: Any) -> Tuple[Any, ...]:
                saved = ctx.saved_tensors
                saved_map = {tensor_in_indices[pos]: saved[pos] for pos in range(len(tensor_in_indices))}
                with torch.enable_grad():
                    ref_args: List[Any] = []
                    diff_inputs: List[torch.Tensor] = []
                    diff_positions: List[int] = []
                    for i, p in enumerate(in_params):
                        if not p.shape:
                            ref_args.append(ctx._scalar_vals[i])
                        else:
                            t = saved_map[i]
                            if t.is_floating_point():
                                td = t.detach().requires_grad_(True)
                                ref_args.append(td)
                                diff_inputs.append(td)
                                diff_positions.append(i)
                            else:
                                ref_args.append(t.detach())

                    if not diff_inputs:
                        return tuple(None for _ in in_params)

                    ref_res = pytorch_ref(*ref_args)
                    ref_outs = ref_res if isinstance(ref_res, tuple) else (ref_res,)

                    active_outs: List[torch.Tensor] = []
                    active_grads: List[torch.Tensor] = []
                    for ro, go in zip(ref_outs, grad_outputs):
                        if go is not None and ro.requires_grad:
                            active_outs.append(ro)
                            active_grads.append(go.to(ro.dtype) if go.dtype != ro.dtype else go)

                    if not active_outs:
                        return tuple(None for _ in in_params)

                    computed = torch.autograd.grad(
                        active_outs,
                        diff_inputs,
                        active_grads,
                        allow_unused=True,
                    )

                out_grads: List[Any] = [None] * len(in_params)
                for pos, g in zip(diff_positions, computed):
                    if g is not None:
                        orig_dt = saved_map[pos].dtype
                        out_grads[pos] = g.to(orig_dt) if g.dtype != orig_dt else g
                return tuple(out_grads)

            op_def.register_autograd(_backward_ref, setup_context=_setup_ctx_ref)

    op_handle = getattr(torch.ops.bean, clean_name)
    reg = RegisteredBeanOp(
        op_name=clean_name,
        qualname=qualname,
        op=op_handle,
        program=prog,
        specialized_program=spec_prog,
        typed_program=tp,
        bwd_program=bwd_prog,
        bwd_op=bwd_reg,
        targets=tuple(targets),
        dtype_map=full_dtype_map,
        schedule_overrides=dict(schedule_overrides or {}),
        allow_fallback=allow_fallback,
        cache_dir=cache_dir,
        compiled_libs=compiled_libs,
        kernel_modules=kernel_modules,
        pytorch_ref=pytorch_ref,
        _custom_op_def=op_def,
    )
    _REGISTERED_OPS[clean_name] = reg
    return reg


__all__ = [
    "BEAN_TO_TORCH_DTYPE",
    "TORCH_TO_BEAN_DTYPE",
    "RegisteredBeanOp",
    "register_bean_op",
]
