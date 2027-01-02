"""Target-Neutral Capability Contracts & Cross-Backend Conformance for Bean v0.7 (`bean_targets.py`).

Separates computational semantics from execution strategy and physical hardware:
  - Versioned `TargetCapabilityContract` registry covering existing targets (`cpu`, `cuda`,
    `rocm`, `triton`, `cute`, `pallas`, `pytorch`) and extensible foundations (`metal`,
    `vulkan_spirv`, `webgpu`, `llvm`).
  - Explicit support for WGSL (`emit_webgpu_wgsl`) and MSL (`emit_metal_msl`) code emission
    for the supported core elementwise fragment, clearly distinguishing emission from physical
    hardware execution.
  - Strict lowering legality verification (`check_target_lowering_legality`) preventing silent
    semantic changes when a target lacks required operations or dtypes.
  - Cross-backend differential conformance harness (`run_cross_backend_conformance`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from bean_ast import (
    BeanCompileError,
    BeanProgram,
    BinOp,
    Expr,
    IndexExpr,
    LetStmt,
    NumLit,
    ParStmt,
    StoreStmt,
    UnaryOp,
    VarRef,
    parse_bean_source,
)
import bean_exec
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program


TARGET_API_VERSION = "bean_target_v1"


class TargetExecutionTier(str, Enum):
    NATIVE_EXECUTION = "NATIVE_EXECUTION"
    EMIT_AND_CROSS_COMPILE = "EMIT_AND_CROSS_COMPILE"
    EMIT_FOUNDATION = "EMIT_FOUNDATION"
    DESCRIPTOR_ONLY = "DESCRIPTOR_ONLY"


@dataclass(frozen=True)
class TargetCapabilityContract:
    name: str
    api_version: str = TARGET_API_VERSION
    tier: TargetExecutionTier = TargetExecutionTier.EMIT_FOUNDATION
    supported_dtypes: Tuple[str, ...] = ("f32", "i32")
    subgroup_widths: Tuple[int, ...] = (1,)
    address_spaces: Tuple[str, ...] = ("global",)
    supports_atomics_f32: bool = False
    supports_tensor_cores: bool = False
    supports_cuda_graphs: bool = False
    supports_shared_memory: bool = False
    memory_model: str = "sequential_consistent_host"
    numerical_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "api_version": self.api_version,
            "tier": self.tier.value,
            "supported_dtypes": list(self.supported_dtypes),
            "subgroup_widths": list(self.subgroup_widths),
            "address_spaces": list(self.address_spaces),
            "supports_atomics_f32": self.supports_atomics_f32,
            "supports_tensor_cores": self.supports_tensor_cores,
            "supports_cuda_graphs": self.supports_cuda_graphs,
            "supports_shared_memory": self.supports_shared_memory,
            "memory_model": self.memory_model,
            "numerical_notes": self.numerical_notes,
        }


BUILTIN_TARGET_CONTRACTS: Dict[str, TargetCapabilityContract] = {
    "cpu": TargetCapabilityContract(
        name="cpu",
        tier=TargetExecutionTier.NATIVE_EXECUTION,
        supported_dtypes=("f32", "f16", "bf16", "i32", "u32", "u64", "i8", "u8", "f8e4m3", "f8e5m2", "bool"),
        subgroup_widths=(1, 4, 8, 16),
        address_spaces=("host",),
        supports_atomics_f32=True,
        supports_shared_memory=False,
        memory_model="c++17_openmp",
        numerical_notes="IEEE-754 f32 with OpenMP parallel loops",
    ),
    "cuda": TargetCapabilityContract(
        name="cuda",
        tier=TargetExecutionTier.NATIVE_EXECUTION,
        supported_dtypes=("f32", "f16", "bf16", "i32", "u32", "u64", "i8", "u8", "f8e4m3", "f8e5m2", "f4e2m1x2", "i4x2", "bool"),
        subgroup_widths=(32,),
        address_spaces=("global", "shared", "local", "constant"),
        supports_atomics_f32=True,
        supports_tensor_cores=True,
        supports_cuda_graphs=True,
        supports_shared_memory=True,
        memory_model="ptx_weak_scoped",
        numerical_notes="IEEE-754 f32/f16/bf16; atomicAdd nondeterminism under parallel reduction",
    ),
    "rocm": TargetCapabilityContract(
        name="rocm",
        tier=TargetExecutionTier.EMIT_AND_CROSS_COMPILE,
        supported_dtypes=("f32", "f16", "bf16", "i32", "u32", "u64", "i8", "u8", "f8e4m3", "f8e5m2", "bool"),
        subgroup_widths=(32, 64),
        address_spaces=("global", "lds", "private"),
        supports_atomics_f32=True,
        supports_tensor_cores=True,
        supports_shared_memory=True,
        memory_model="amdgpu_hip_scoped",
        numerical_notes="PTX-free HIP source with wave32 (RDNA) and wave64 (CDNA) support",
    ),
    "triton": TargetCapabilityContract(
        name="triton",
        tier=TargetExecutionTier.EMIT_AND_CROSS_COMPILE,
        supported_dtypes=("f32", "f16", "bf16", "i32"),
        subgroup_widths=(32, 64),
        address_spaces=("global", "sram_implicit"),
        supports_atomics_f32=True,
        supports_tensor_cores=True,
        supports_shared_memory=True,
        memory_model="triton_block_synchronous",
    ),
    "cute": TargetCapabilityContract(
        name="cute",
        tier=TargetExecutionTier.EMIT_AND_CROSS_COMPILE,
        supported_dtypes=("f32", "f16", "bf16", "f8e4m3", "f8e5m2"),
        subgroup_widths=(32,),
        address_spaces=("global", "shared", "rmem"),
        supports_tensor_cores=True,
        supports_shared_memory=True,
        memory_model="cutlass_cute_dsl",
    ),
    "pallas": TargetCapabilityContract(
        name="pallas",
        tier=TargetExecutionTier.EMIT_AND_CROSS_COMPILE,
        supported_dtypes=("f32", "f16", "bf16", "i32"),
        subgroup_widths=(32, 128),
        address_spaces=("hbm", "sram"),
        supports_tensor_cores=True,
        supports_shared_memory=True,
        memory_model="jax_pallas_block",
    ),
    "pytorch": TargetCapabilityContract(
        name="pytorch",
        tier=TargetExecutionTier.NATIVE_EXECUTION,
        supported_dtypes=("f32", "f16", "bf16", "i32"),
        subgroup_widths=(1,),
        address_spaces=("device_agnostic",),
        memory_model="torch_eager_or_cpp_ext",
    ),
    "metal": TargetCapabilityContract(
        name="metal",
        tier=TargetExecutionTier.EMIT_FOUNDATION,
        supported_dtypes=("f32", "f16", "i32", "u32"),
        subgroup_widths=(32,),
        address_spaces=("device", "threadgroup", "thread", "constant"),
        supports_atomics_f32=False,
        supports_shared_memory=True,
        memory_model="metal_msl_3",
        numerical_notes="Metal MSL emission foundation; physical Apple Silicon execution not validated in Linux CI",
    ),
    "webgpu": TargetCapabilityContract(
        name="webgpu",
        tier=TargetExecutionTier.EMIT_FOUNDATION,
        supported_dtypes=("f32", "i32", "u32"),
        subgroup_widths=(16, 32),
        address_spaces=("storage", "workgroup", "function", "uniform"),
        supports_atomics_f32=False,
        supports_shared_memory=True,
        memory_model="wgsl_relaxed",
        numerical_notes="WGSL compute shader emission foundation; browser/wgpu hardware execution unverified in CI",
    ),
    "vulkan_spirv": TargetCapabilityContract(
        name="vulkan_spirv",
        tier=TargetExecutionTier.DESCRIPTOR_ONLY,
        supported_dtypes=("f32", "f16", "i32", "u32"),
        subgroup_widths=(32, 64),
        address_spaces=("StorageBuffer", "Workgroup", "Function"),
        supports_shared_memory=True,
        memory_model="vulkan_memory_model",
    ),
    "llvm": TargetCapabilityContract(
        name="llvm",
        tier=TargetExecutionTier.DESCRIPTOR_ONLY,
        supported_dtypes=("f32", "f64", "f16", "bf16", "i32", "u32", "i64"),
        subgroup_widths=(1, 4, 8, 16),
        address_spaces=("default",),
        supports_atomics_f32=True,
        memory_model="llvm_ir_atomic",
    ),
}


class TargetRegistry:
    """Extensible versioned backend capability registry."""

    def __init__(self) -> None:
        self._targets: Dict[str, TargetCapabilityContract] = dict(BUILTIN_TARGET_CONTRACTS)

    def register(self, contract: TargetCapabilityContract) -> None:
        if contract.api_version != TARGET_API_VERSION:
            raise BeanCompileError(f"Unsupported target api_version {contract.api_version!r}")
        self._targets[contract.name] = contract

    def get(self, name: str) -> TargetCapabilityContract:
        if name not in self._targets:
            raise BeanCompileError(f"Unknown target {name!r}; registered={sorted(self._targets.keys())}")
        return self._targets[name]

    def list_targets(self) -> Tuple[str, ...]:
        return tuple(sorted(self._targets.keys()))

    def check_lowering_legality(self, program: Union[str, BeanProgram], target: str) -> Tuple[bool, List[str]]:
        """Explicitly check whether `program` can legally lower to `target` without silent semantic loss."""
        prog = parse_bean_source(program) if isinstance(program, str) else program
        typecheck_program(prog)
        cap = self.get(target)
        issues: List[str] = []
        for p in list(prog.inputs) + list(prog.outputs) + list(prog.states):
            if p.dtype not in cap.supported_dtypes:
                issues.append(f"Parameter {p.name!r} dtype {p.dtype!r} unsupported on target {target!r}")
        # Check for f32 atomic scatter_add on targets without native f32 atomics
        def _has_atomic(stmts: Sequence[Any]) -> bool:
            for s in stmts:
                if isinstance(s, StoreStmt) and s.is_atomic:
                    return True
                if isinstance(s, ParStmt) and _has_atomic(s.body):
                    return True
            return False

        if _has_atomic(prog.body) and not cap.supports_atomics_f32:
            issues.append(f"Atomic f32 scatter_add unsupported on target {target!r} (no silent fallback)")
        return (len(issues) == 0), issues


def _emit_shader_expr(e: Expr) -> str:
    if isinstance(e, NumLit):
        return f"{float(e.value)}"
    if isinstance(e, VarRef):
        return e.name
    if isinstance(e, IndexExpr):
        if len(e.indices) != 1 or e.indices[0] is None:
            raise BeanCompileError("Foundation shader emitter currently supports 1D elementwise indexing")
        return f"{e.tensor}[{_emit_shader_expr(e.indices[0])}]"
    if isinstance(e, UnaryOp):
        a = _emit_shader_expr(e.arg)
        return f"(-({a}))" if e.op == "-" else f"{e.op}({a})"
    if isinstance(e, BinOp):
        l, r = _emit_shader_expr(e.lhs), _emit_shader_expr(e.rhs)
        if e.op in ("max", "min"):
            return f"{e.op}({l}, {r})"
        return f"({l} {e.op} {r})"
    raise BeanCompileError(f"Unsupported expr {type(e).__name__} in foundation shader emitter")


def emit_webgpu_wgsl(program: Union[str, BeanProgram]) -> str:
    """Emit a portable WebGPU WGSL compute shader for 1D elementwise Bean programs (emission foundation)."""
    prog = parse_bean_source(program) if isinstance(program, str) else program
    typecheck_program(prog)
    ok, issues = TargetRegistry().check_lowering_legality(prog, "webgpu")
    if not ok:
        raise BeanCompileError(f"WebGPU lowering rejected: {issues}")
    if len(prog.body) != 1 or not isinstance(prog.body[0], ParStmt):
        raise BeanCompileError("emit_webgpu_wgsl supports single outer 1D ParStmt elementwise programs")
    par = prog.body[0]
    lines: List[str] = [f"// Bean v0.7 WebGPU WGSL emission foundation for {prog.name}"]
    bind_i = 0
    for p in prog.inputs:
        lines.append(f"@group(0) @binding({bind_i}) var<storage, read> {p.name}: array<f32>;")
        bind_i += 1
    for p in prog.outputs:
        lines.append(f"@group(0) @binding({bind_i}) var<storage, read_write> {p.name}: array<f32>;")
        bind_i += 1
    lines.append(f"@group(0) @binding({bind_i}) var<uniform> {par.bound}: u32;")
    lines.append("@compute @workgroup_size(64)")
    lines.append(f"fn {prog.name}(@builtin(global_invocation_id) gid: vec3<u32>) {{")
    lines.append(f"  let {par.var}: u32 = gid.x;")
    lines.append(f"  if ({par.var} >= {par.bound}) {{ return; }}")
    for st in par.body:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            lines.append(f"  let {st.targets[0]}: f32 = {_emit_shader_expr(st.rhs)};")
        elif isinstance(st, StoreStmt):
            lines.append(f"  {st.target}[{par.var}] = {_emit_shader_expr(st.rhs)};")
        else:
            raise BeanCompileError(f"Unsupported stmt {type(st).__name__} in emit_webgpu_wgsl")
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_metal_msl(program: Union[str, BeanProgram]) -> str:
    """Emit an Apple Metal MSL compute kernel for 1D elementwise Bean programs (emission foundation)."""
    prog = parse_bean_source(program) if isinstance(program, str) else program
    typecheck_program(prog)
    ok, issues = TargetRegistry().check_lowering_legality(prog, "metal")
    if not ok:
        raise BeanCompileError(f"Metal lowering rejected: {issues}")
    if len(prog.body) != 1 or not isinstance(prog.body[0], ParStmt):
        raise BeanCompileError("emit_metal_msl supports single outer 1D ParStmt elementwise programs")
    par = prog.body[0]
    lines: List[str] = ["#include <metal_stdlib>", "using namespace metal;", f"kernel void {prog.name}("]
    bi = 0
    for p in prog.inputs:
        lines.append(f"    device const float* {p.name} [[buffer({bi})]],")
        bi += 1
    for p in prog.outputs:
        lines.append(f"    device float* {p.name} [[buffer({bi})]],")
        bi += 1
    lines.append(f"    constant uint& {par.bound} [[buffer({bi})]],")
    lines.append("    uint __gid [[thread_position_in_grid]]) {")
    lines.append(f"  if (__gid >= {par.bound}) return;")
    lines.append(f"  uint {par.var} = __gid;")
    for st in par.body:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            lines.append(f"  float {st.targets[0]} = {_emit_shader_expr(st.rhs)};")
        elif isinstance(st, StoreStmt):
            lines.append(f"  {st.target}[{par.var}] = {_emit_shader_expr(st.rhs)};")
        else:
            raise BeanCompileError(f"Unsupported stmt {type(st).__name__} in emit_metal_msl")
    lines.append("}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ConformanceReport:
    program_name: str
    targets_executed: Tuple[str, ...]
    targets_skipped: Tuple[Tuple[str, str], ...]
    max_abs_diff_vs_interp: Tuple[Tuple[str, float], ...]
    all_passed: bool


def run_cross_backend_conformance(
    program: Union[str, BeanProgram],
    inputs: Mapping[str, Any],
    dims: Mapping[str, int],
    *,
    targets: Sequence[str] = ("cpu", "cuda"),
    atol: float = 1e-4,
) -> ConformanceReport:
    """Differential semantic conformance test across portable FP64 interpreter, CPU, and physical CUDA."""
    prog = parse_bean_source(program) if isinstance(program, str) else program
    tp = typecheck_program(prog)
    ref = interpret_bean(tp, dict(inputs), dict(dims))

    executed: List[str] = ["interp"]
    skipped: List[Tuple[str, str]] = []
    diffs: List[Tuple[str, float]] = []
    all_ok = True

    for tgt in targets:
        if tgt == "cuda":
            try:
                import bean_nvrtc, torch
                avail = bean_nvrtc.probe_nvrtc_environment()
                if not (avail.nvrtc_available and avail.cuda_driver_available and torch.cuda.is_available()):
                    skipped.append(("cuda", "CUDA GPU or NVRTC unavailable on host"))
                    continue
            except Exception as exc:
                skipped.append(("cuda", str(exc)))
                continue
        art = bean_exec.compile(prog, target=tgt)
        with art.load() as h:
            res = h.execute(inputs, dims=dims)
        max_d = 0.0
        for o in prog.outputs:
            r_vals = ref[o.name]
            t_vals = res.outputs[o.name]
            for a, b in zip(r_vals, t_vals):
                max_d = max(max_d, abs(float(a) - float(b)))
        executed.append(tgt)
        diffs.append((tgt, max_d))
        if max_d > atol:
            all_ok = False

    return ConformanceReport(
        program_name=prog.name,
        targets_executed=tuple(executed),
        targets_skipped=tuple(skipped),
        max_abs_diff_vs_interp=tuple(diffs),
        all_passed=all_ok,
    )
