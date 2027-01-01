"""Compile-Time Dtype/Mode Specialisation, Multi-Schedule Pareto Archive Export (`.cuh` / `.so`),
Verified Workload-Aware & Per-Parameter ABI Dispatch, and PyTorch Integration for Bean.

Design invariants:
  - Strictly non-destructive: original `.bean` ASTs, `.gbean` byte genomes, and schedules are
    NEVER mutated.
  - Zero operator-specific hardcoding: works for ANY typed ML `BeanProgram` across all
    supported tensor dtypes (`f32`, `f16`, `bf16`, `f8e4m3`, `f8e5m2`, `i8`, `u8`, `i4x2`,
    `i32`) and arbitrary `i32`/scalar compile-time mode constants.
  - Fail-closed dispatch & verification: rejects unknown dtypes, invalid rules, duplicate or
    ambiguous dispatch rules, missing default fallbacks, undersized tensor buffers (`rc == -4`),
    and (under `require_strict=True`) any variant failing Lean 4 `strict_v1` checks or holding
    a stale certificate after post-verification mutation.
"""

from __future__ import annotations
import copy
import ctypes as ct
from dataclasses import dataclass, field
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    BeanCompileError, BeanProgram, BinOp, ContractExpr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr,
    Param, ParStmt, PopOpExpr, RandExpr, SafeIdxExpr, Stmt, StoreStmt,
    TileFoldExpr, TupleExpr, UnaryOp, VarRef,
)
from bean_typecheck import DTYPE_SPECS, FLOAT_DTYPES, SUPPORTED_DTYPES, TypedProgram, typecheck_program
from bean_opt import OptConfig, optimize_program
from bean_sched import ScheduleSchema, derive_schedule_schema
from bean_lower import lower_typed_program
from bean_analyze import kernel_ir_fingerprint
from bean_kir import KernelModule
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_emit_pytorch import emit_pytorch
from bean_interval import FoldSkipPlan, collect_program_skip_plans
from bean_gbean import format_bean
from bean_verify_strict import (
    verify_dispatch_implies_strict,
    verify_interval_skip_strict,
    verify_ml_strict,
)


DTYPE_CODE: Dict[str, int] = {
    "f32": 0, "f16": 1, "bf16": 2,
    "f8e4m3": 3, "f8e5m2": 4, "i8": 5, "u8": 6, "i4x2": 7, "i32": 8, "u32": 9,
}
CODE_TO_DTYPE: Dict[int, str] = {v: k for k, v in DTYPE_CODE.items()}
DTYPE_ITEMSIZE: Dict[str, int] = {
    k: int(DTYPE_SPECS[k].byte_size) for k in DTYPE_CODE
}


def canonical_abi_signature_key(
    param_dtypes: Union[Dict[str, str], Sequence[Tuple[str, str]]],
) -> str:
    """Return a canonical, order-preserving ABI signature string for a parameter dtype mapping."""
    items = list(param_dtypes.items()) if isinstance(param_dtypes, dict) else list(param_dtypes)
    return ",".join(f"{name}:{dt}" for name, dt in items)


def ordered_param_dtypes_for_program(
    prog: BeanProgram,
    dtype_map: Dict[str, str],
) -> Dict[str, str]:
    """Return an ordered `{param_name: dtype}` dict covering EVERY input/output/state of `prog`."""
    return {p.name: dtype_map[p.name] for p in prog.all_params()}


# ============================================================================
# 1. Non-Destructive Compile-Time Dtype & Mode Specialisation
# ============================================================================

def _subst_consts_expr(e: Expr, env: Dict[str, float], shadowed: Set[str]) -> Expr:
    if isinstance(e, NumLit):
        return e
    if isinstance(e, VarRef):
        if e.name in env and e.name not in shadowed:
            return NumLit(float(env[e.name]))
        return e
    if isinstance(e, IndexExpr):
        return IndexExpr(
            e.tensor,
            [None if ix is None else _subst_consts_expr(ix, env, shadowed) for ix in e.indices],
            e.transposed,
        )
    if isinstance(e, GatherExpr):
        return GatherExpr(e.tensor, [_subst_consts_expr(ix, env, shadowed) for ix in e.indices])
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _subst_consts_expr(e.arg, env, shadowed))
    if isinstance(e, BinOp):
        return BinOp(e.op, _subst_consts_expr(e.lhs, env, shadowed), _subst_consts_expr(e.rhs, env, shadowed))
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _subst_consts_expr(e.cond, env, shadowed),
            _subst_consts_expr(e.true_val, env, shadowed),
            _subst_consts_expr(e.false_val, env, shadowed),
        )
    if isinstance(e, LetExpr):
        nb, sh2 = _subst_consts_stmts(e.stmts, env, shadowed)
        return LetExpr([s for s in nb if isinstance(s, LetStmt)], _subst_consts_expr(e.result, env, sh2))
    if isinstance(e, ContractExpr):
        return ContractExpr(
            e.node_id,
            _subst_consts_expr(e.lhs, env, shadowed),
            _subst_consts_expr(e.rhs, env, shadowed),
        )
    if isinstance(e, TupleExpr):
        return TupleExpr([_subst_consts_expr(el, env, shadowed) for el in e.elems])
    if isinstance(e, TileFoldExpr):
        sh = set(shadowed) | {e.var}
        nb, sh2 = _subst_consts_stmts(e.body_stmts, env, sh)
        return TileFoldExpr(e.node_id, e.var, e.bound, e.monoid, nb, _subst_consts_expr(e.result, env, sh2))
    if isinstance(e, RandExpr):
        return RandExpr(
            e.op,
            _subst_consts_expr(e.seed, env, shadowed),
            _subst_consts_expr(e.stream, env, shadowed),
            _subst_consts_expr(e.step, env, shadowed),
            e.bound_dim,
        )
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _subst_consts_expr(e.expr, env, shadowed), e.bound_dim)
    if isinstance(e, PopOpExpr):
        return PopOpExpr(e.op, e.tensor, None if e.arg is None else _subst_consts_expr(e.arg, env, shadowed))
    if isinstance(e, OracleCallExpr):
        return OracleCallExpr(e.oracle, _subst_consts_expr(e.arg, env, shadowed))
    return e


def _subst_consts_stmts(stmts: Sequence[Stmt], env: Dict[str, float], shadowed: Set[str]) -> Tuple[List[Stmt], Set[str]]:
    sh = set(shadowed)
    out: List[Stmt] = []
    for st in stmts:
        if isinstance(st, LetStmt):
            nrhs = _subst_consts_expr(st.rhs, env, sh)
            out.append(LetStmt(list(st.targets), nrhs))
            sh.update(st.targets)
        elif isinstance(st, StoreStmt):
            out.append(StoreStmt(
                st.node_id, st.target,
                [_subst_consts_expr(ix, env, sh) for ix in st.indices],
                _subst_consts_expr(st.rhs, env, sh),
                st.is_atomic,
            ))
        elif isinstance(st, ParStmt):
            nb, _ = _subst_consts_stmts(st.body, env, sh | {st.var})
            out.append(ParStmt(st.node_id, st.var, st.bound, nb))
        elif isinstance(st, ForStmt):
            nb, _ = _subst_consts_stmts(st.body, env, sh | {st.var})
            out.append(ForStmt(st.node_id, st.var, st.bound, nb))
        elif isinstance(st, IfStmt):
            tb, _ = _subst_consts_stmts(st.then_body, env, set(sh))
            eb, _ = _subst_consts_stmts(st.else_body, env, set(sh))
            out.append(IfStmt(st.node_id, _subst_consts_expr(st.cond, env, sh), tb, eb))
        else:
            out.append(st)
    return out, sh


@dataclass(frozen=True)
class SpecializedProgram:
    """Non-destructive compile-time dtype & mode specialization of a `BeanProgram`."""

    original_program: BeanProgram
    specialized_program: BeanProgram
    typed_program: TypedProgram
    float_dtype: str
    dtype_map: Dict[str, str]
    mode_consts: Dict[str, Union[int, float]]
    preserve_abi: bool
    skip_plans: Tuple[FoldSkipPlan, ...]
    source_hash: str
    specialized_hash: str

    @property
    def abi_signature_key(self) -> str:
        return canonical_abi_signature_key(self.dtype_map)


def specialize_program(
    prog: BeanProgram,
    *,
    uniform_float_dtype: Optional[str] = None,
    dtype_map: Optional[Dict[str, str]] = None,
    mode_consts: Optional[Dict[str, Union[int, float]]] = None,
    preserve_abi: bool = True,
    optimize: bool = True,
    variant_suffix: str = "",
) -> SpecializedProgram:
    """Specialize `prog` for concrete tensor dtypes (`f32`/`f16`/`bf16`/etc.) and compile-time scalar modes.

    Strictly non-destructive: `prog` is never mutated. When `optimize=True`, folds constant
    mode guards (e.g., `causal=1` folds `causal == 0 || kv <= q` -> `kv <= q`, unlocking
    Lean-verified inactive-tile skipping; `causal=0` eliminates the mask completely!).
    """
    src_hash = hashlib.sha256(format_bean(prog).encode("utf-8")).hexdigest()[:16]
    dmap = dict(dtype_map or {})
    mconsts = dict(mode_consts or {})

    if uniform_float_dtype is not None and uniform_float_dtype not in FLOAT_DTYPES:
        raise BeanCompileError(f"Unsupported float specialization dtype {uniform_float_dtype!r}")
    all_param_names = {p.name for p in prog.all_params()}
    for pname, dt in dmap.items():
        if pname not in all_param_names:
            raise BeanCompileError(f"dtype_map references unknown parameter {pname!r} (valid: {sorted(all_param_names)})")
        if dt not in SUPPORTED_DTYPES:
            raise BeanCompileError(f"Unsupported specialization dtype {dt!r} for parameter {pname!r}")

    # Validate mode_consts refer to existing scalar inputs
    scalar_in_map = {p.name: p for p in prog.inputs if not p.shape}
    for mname, mval in mconsts.items():
        if mname not in scalar_in_map:
            raise BeanCompileError(f"Cannot specialize unknown or non-scalar parameter {mname!r}")
        if scalar_in_map[mname].dtype == "i32" and int(mval) != mval:
            raise BeanCompileError(f"i32 scalar specialization {mname}={mval!r} must be an integer")

    def _spec_param(p: Param) -> Param:
        new_dt = p.dtype
        if p.name in dmap:
            new_dt = dmap[p.name]
            if (p.dtype in FLOAT_DTYPES) != (new_dt in FLOAT_DTYPES):
                raise BeanCompileError(
                    f"Cannot change parameter {p.name!r} kind from {p.dtype!r} to {new_dt!r}"
                )
        elif uniform_float_dtype is not None and p.shape and p.dtype in FLOAT_DTYPES:
            new_dt = uniform_float_dtype
        return Param(p.name, new_dt, list(p.shape), is_output=p.is_output, is_state=p.is_state)

    new_inputs = [
        _spec_param(p) for p in prog.inputs
        if preserve_abi or (p.name not in mconsts)
    ]
    new_outputs = [_spec_param(p) for p in prog.outputs]
    new_states = [_spec_param(p) for p in prog.states]

    const_env = {k: float(v) for k, v in mconsts.items()}
    new_body, _ = _subst_consts_stmts(copy.deepcopy(prog.body), const_env, set())
    new_name = f"{prog.name}_{variant_suffix}" if variant_suffix else prog.name

    spec_prog = BeanProgram(
        name=new_name,
        inputs=new_inputs,
        outputs=new_outputs,
        body=new_body,
        states=new_states,
        oracles=copy.deepcopy(prog.oracles),
    )

    if optimize:
        opt_res = optimize_program(spec_prog, OptConfig())
        spec_prog = opt_res.optimized_program

    tp = typecheck_program(spec_prog)
    plans = tuple(collect_program_skip_plans(tp))
    eff_fdt = uniform_float_dtype or next((p.dtype for p in new_inputs if p.shape and p.dtype in FLOAT_DTYPES), "f32")
    spec_hash = hashlib.sha256(format_bean(spec_prog).encode("utf-8")).hexdigest()[:16]
    ordered_dmap = {p.name: p.dtype for p in new_inputs + new_outputs + new_states}
    return SpecializedProgram(
        original_program=prog,
        specialized_program=spec_prog,
        typed_program=tp,
        float_dtype=eff_fdt,
        dtype_map=ordered_dmap,
        mode_consts=mconsts,
        preserve_abi=preserve_abi,
        skip_plans=plans,
        source_hash=src_hash,
        specialized_hash=spec_hash,
    )


# ============================================================================
# 2. Workload-Aware & Per-Parameter ABI Dispatch Rules + Pareto Archive
# ============================================================================

@dataclass(frozen=True)
class WorkloadRule:
    """Declarative workload dispatch predicate over tensor dtype, complete ordered per-parameter
    ABI dtypes, `i32` scalars, and dim ranges."""

    dtype: str = "f32"
    mode_eq: Dict[str, int] = field(default_factory=dict)
    dim_bounds: Dict[str, Tuple[Optional[int], Optional[int]]] = field(default_factory=dict)
    is_default: bool = False
    param_dtypes: Dict[str, str] = field(default_factory=dict)
    explicit_param_dtypes: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.explicit_param_dtypes is None:
            object.__setattr__(self, "explicit_param_dtypes", bool(self.param_dtypes))

    @property
    def abi_signature_key(self) -> str:
        return canonical_abi_signature_key(self.param_dtypes)

    def validate(
        self,
        valid_dims: Set[str],
        valid_i32_scalars: Set[str],
        valid_params: Optional[Set[str]] = None,
    ) -> None:
        if self.dtype not in DTYPE_CODE:
            raise BeanCompileError(f"Unsupported dispatch dtype {self.dtype!r} (expected one of {sorted(DTYPE_CODE)})")
        for pname, pdt in self.param_dtypes.items():
            if valid_params is not None and pname not in valid_params:
                raise BeanCompileError(f"WorkloadRule param_dtypes references unknown parameter {pname!r}")
            if pdt not in SUPPORTED_DTYPES:
                raise BeanCompileError(f"WorkloadRule param_dtypes unsupported dtype {pdt!r} for {pname!r}")
        for sname in self.mode_eq:
            if sname not in valid_i32_scalars:
                raise BeanCompileError(f"WorkloadRule references unknown i32 scalar {sname!r}")
        for dname, (lo, hi) in self.dim_bounds.items():
            if dname not in valid_dims:
                raise BeanCompileError(f"WorkloadRule references unknown dimension {dname!r}")
            if lo is not None and lo < 0:
                raise BeanCompileError(f"WorkloadRule negative lower bound {lo} on {dname!r}")
            if lo is not None and hi is not None and lo > hi:
                raise BeanCompileError(f"WorkloadRule empty range [{lo}, {hi}] on {dname!r}")
        if self.is_default and (self.mode_eq or self.dim_bounds):
            raise BeanCompileError("Default fallback WorkloadRule must not restrict mode_eq or dim_bounds")

    def implies_mode_consts(self, mode_consts: Dict[str, Any]) -> Tuple[bool, str]:
        """Return `(True, 'ok')` iff this dispatch rule logically implies EVERY compile-time mode constant."""
        for k, val in sorted(mode_consts.items()):
            if k not in self.mode_eq:
                return False, (
                    f"Dispatch rule {self.to_dict()} does not imply specialization assumption "
                    f"{k} == {val!r} (missing {k!r} in rule.mode_eq)"
                )
            if int(self.mode_eq[k]) != int(val):
                return False, (
                    f"Dispatch rule requires {k} == {self.mode_eq[k]} which contradicts "
                    f"specialization assumption {k} == {val!r}"
                )
        return True, "ok"

    @property
    def specificity(self) -> int:
        if self.is_default:
            return -1
        return len(self.mode_eq) * 100 + len(self.dim_bounds) * 10 + sum(
            (1 if lo is not None else 0) + (1 if hi is not None else 0)
            for lo, hi in self.dim_bounds.values()
        )

    def matches(
        self,
        dims: Dict[str, int],
        scalars: Optional[Dict[str, Any]] = None,
        dtype: Optional[str] = "f32",
        param_dtypes: Optional[Union[Dict[str, str], Sequence[str]]] = None,
    ) -> bool:
        if dtype is not None and dtype != self.dtype:
            return False
        if param_dtypes is not None and self.param_dtypes:
            if isinstance(param_dtypes, dict):
                for pk, pdt in param_dtypes.items():
                    if pk not in self.param_dtypes or self.param_dtypes[pk] != pdt:
                        return False
            else:
                expected_seq = list(self.param_dtypes.values())
                if len(param_dtypes) != len(expected_seq):
                    return False
                if any(a != b for a, b in zip(param_dtypes, expected_seq)):
                    return False
        sc = scalars or {}
        for k, v in self.mode_eq.items():
            if k not in sc or int(sc[k]) != int(v):
                return False
        for d, (lo, hi) in self.dim_bounds.items():
            if d not in dims:
                return False
            dv = int(dims[d])
            if lo is not None and dv < lo:
                return False
            if hi is not None and dv > hi:
                return False
        return True

    def to_c_cond(self) -> str:
        parts = [f"(dtype_code == {DTYPE_CODE[self.dtype]})"]
        for k, v in sorted(self.mode_eq.items()):
            parts.append(f"({k} == {int(v)})")
        for d, (lo, hi) in sorted(self.dim_bounds.items()):
            if lo is not None:
                parts.append(f"({d} >= {int(lo)})")
            if hi is not None:
                parts.append(f"({d} <= {int(hi)})")
        return " && ".join(parts)

    def to_c_abi_cond(self, param_order: Sequence[str]) -> str:
        parts = [
            f"(param_dtypes[{idx}] == {DTYPE_CODE[self.param_dtypes[pname]]})"
            for idx, pname in enumerate(param_order)
        ]
        for k, v in sorted(self.mode_eq.items()):
            parts.append(f"({k} == {int(v)})")
        for d, (lo, hi) in sorted(self.dim_bounds.items()):
            if lo is not None:
                parts.append(f"({d} >= {int(lo)})")
            if hi is not None:
                parts.append(f"({d} <= {int(hi)})")
        return " && ".join(parts) if parts else "true"

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "dtype": self.dtype,
            "mode_eq": dict(self.mode_eq),
            "dim_bounds": {k: [lo, hi] for k, (lo, hi) in self.dim_bounds.items()},
            "is_default": self.is_default,
        }
        if self.param_dtypes:
            d["param_dtypes"] = dict(self.param_dtypes)
            d["abi_signature_key"] = self.abi_signature_key
        return d


def _rules_can_overlap(
    r1: WorkloadRule,
    r2: WorkloadRule,
    *,
    check_param_dtypes: bool = True,
) -> bool:
    """Return True iff there exists a runtime `(param_dtypes/dtype, scalars, dims)` matching BOTH `r1` and `r2`."""
    if check_param_dtypes:
        if r1.param_dtypes != r2.param_dtypes:
            return False
    else:
        if r1.dtype != r2.dtype:
            return False

    for k in (r1.mode_eq.keys() & r2.mode_eq.keys()):
        if int(r1.mode_eq[k]) != int(r2.mode_eq[k]):
            return False

    for d in (r1.dim_bounds.keys() & r2.dim_bounds.keys()):
        lo1, hi1 = r1.dim_bounds[d]
        lo2, hi2 = r2.dim_bounds[d]
        lo_vals = [x for x in (lo1, lo2) if x is not None]
        hi_vals = [x for x in (hi1, hi2) if x is not None]
        eff_lo = max(lo_vals) if lo_vals else 0
        eff_hi = min(hi_vals) if hi_vals else None
        if eff_hi is not None and eff_lo > eff_hi:
            return False

    return True


@dataclass
class ParetoVariant:
    """One compiled, workload-routed schedule/dtype/mode variant in a `ParetoArchive`."""

    variant_id: str
    target: str
    dtype: str
    mode_consts: Dict[str, int]
    schedule_q: List[int]
    schedule_dict: Dict[str, Any]
    rule: WorkloadRule
    specialized: SpecializedProgram
    kernel_module: KernelModule
    emitted_code: str
    metrics: Dict[str, float] = field(default_factory=dict)
    strict_verified: bool = False
    interval_skip_verified: bool = False
    strict_error: str = ""
    strict_binding_digest: str = ""
    strict_fp_contract: str = ""
    strict_hw_contract: str = ""
    dtype_map: Dict[str, str] = field(default_factory=dict)
    param_dtypes: Dict[str, str] = field(default_factory=dict)
    abi_signature_key: str = ""

    def __post_init__(self) -> None:
        if not self.param_dtypes and self.specialized is not None:
            self.param_dtypes = dict(self.specialized.dtype_map)
        if not self.abi_signature_key and self.param_dtypes:
            self.abi_signature_key = canonical_abi_signature_key(self.param_dtypes)

    def to_manifest_entry(self, idx: int, base_name: str) -> Dict[str, Any]:
        km = self.kernel_module
        ordered_pdt = dict(self.param_dtypes or self.specialized.dtype_map)
        return {
            "index": idx,
            "variant_id": self.variant_id,
            "symbol": f"bean_{base_name}__{self.variant_id}",
            "target": self.target,
            "dtype": self.dtype,
            "dtype_map": dict(sorted(self.dtype_map.items())),
            "param_dtypes": ordered_pdt,
            "param_itemsize_bytes": {k: DTYPE_ITEMSIZE[v] for k, v in ordered_pdt.items()},
            "abi_signature_key": self.abi_signature_key or canonical_abi_signature_key(ordered_pdt),
            "atomic_outputs": list(km.launch.atomic_outputs),
            "mode_consts": dict(self.mode_consts),
            "schedule_q": list(self.schedule_q),
            "schedule_dict": dict(self.schedule_dict),
            "rule": self.rule.to_dict(),
            "metrics": dict(self.metrics),
            "grid_expr": list(km.launch.grid_expr),
            "block_dims": list(km.launch.block_dims),
            "smem_bytes": int(km.launch.dynamic_smem_bytes),
            "warp_size": int(km.launch.warp_size),
            "skip_plans": len(self.specialized.skip_plans),
            "strict_verified": bool(self.strict_verified),
            "interval_skip_verified": bool(self.interval_skip_verified),
            "strict_error": self.strict_error,
            "strict_binding_digest": self.strict_binding_digest,
            "strict_fp_contract": self.strict_fp_contract,
            "strict_hw_contract": self.strict_hw_contract,
        }


def _variant_strict_binding_digest(
    base_prog: BeanProgram,
    v: ParetoVariant,
    fp_contract: str,
    hw_contract: str,
) -> str:
    """Compute a tamper-evident SHA-256 digest binding a strict certificate to the EXACT
    base program, specialized AST, complete ordered per-parameter ABI dtype map, KIR
    fingerprint & launch geometry, emitted target source, schedule, hardware/FP contracts,
    and dispatch rule."""
    km = v.kernel_module
    payload = {
        "base_program": format_bean(base_prog),
        "variant_id": v.variant_id,
        "target": v.target,
        "dtype": v.dtype,
        "dtype_map": dict(sorted(v.dtype_map.items())),
        "param_dtypes": list(v.param_dtypes.items()),
        "abi_signature_key": v.abi_signature_key,
        "spec_dtype_map": list(v.specialized.dtype_map.items()),
        "mode_consts": dict(sorted(v.mode_consts.items())),
        "schedule_q": list(v.schedule_q),
        "schedule_dict": dict(sorted((k, str(val)) for k, val in v.schedule_dict.items())),
        "rule": v.rule.to_dict(),
        "rule_explicit_param_dtypes": bool(v.rule.explicit_param_dtypes),
        "spec_program": format_bean(v.specialized.specialized_program),
        "spec_float_dtype": v.specialized.float_dtype,
        "spec_mode_consts": dict(sorted(v.specialized.mode_consts.items())),
        "kir_fingerprint": kernel_ir_fingerprint(km),
        "launch": {
            "target": km.launch.target,
            "grid_expr": list(km.launch.grid_expr),
            "block_dims": list(km.launch.block_dims),
            "dynamic_smem_bytes": int(km.launch.dynamic_smem_bytes),
            "warp_size": int(km.launch.warp_size),
            "dim_args": list(km.dim_args),
            "atomic_outputs": list(km.launch.atomic_outputs),
        },
        "emitted_code": v.emitted_code,
        "fp_contract": fp_contract,
        "hw_contract": hw_contract,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _archive_strict_binding_digest(archive: "ParetoArchive") -> str:
    """Bind archive-level dispatch totality and variant set against post-verification tampering."""
    entries = []
    for v in archive.ordered_variants():
        entries.append({
            "variant_id": v.variant_id,
            "binding": v.strict_binding_digest,
            "rule": v.rule.to_dict(),
            "dtype": v.dtype,
            "dtype_map": dict(sorted(v.dtype_map.items())),
            "param_dtypes": list(v.param_dtypes.items()),
            "spec_param_dtypes": list(v.specialized.dtype_map.items()),
            "abi_signature_key": v.abi_signature_key,
            "mode_consts": dict(sorted(v.mode_consts.items())),
        })
    payload = {
        "base_program": format_bean(archive.base_program),
        "target": archive.target,
        "variants": entries,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sanitize_ident(s: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_]", "_", s)
    return out if out and not out[0].isdigit() else f"v_{out}"


def build_pareto_variant(
    prog: BeanProgram,
    *,
    variant_id: str,
    target: str,
    dtype: str = "f32",
    dtype_map: Optional[Dict[str, str]] = None,
    mode_consts: Optional[Dict[str, int]] = None,
    schedule_overrides: Optional[Dict[str, Any]] = None,
    schedule_q: Optional[List[int]] = None,
    rule: Optional[WorkloadRule] = None,
    metrics: Optional[Dict[str, float]] = None,
    optimize: bool = True,
) -> ParetoVariant:
    """Compile a single specialized variant without mutating `prog`.

    Optional `dtype_map` overrides individual parameter dtypes on top of the uniform `dtype`
    default (e.g., `dtype='bf16', dtype_map={'Rstd': 'f32', 'dW': 'f32'}` for mixed-precision
    backward kernels with FP32 saved stats and FP32 atomic gradients). Every built variant and
    its `WorkloadRule` record the COMPLETE ordered per-parameter ABI dtype signature.
    """
    if target not in ("cpu", "cuda", "rocm"):
        raise BeanCompileError(f"Unsupported bundle target {target!r}")
    vid = _sanitize_ident(variant_id)
    mc = {k: int(v) for k, v in (mode_consts or {}).items()}
    dmap = dict(dtype_map or {})
    spec = specialize_program(
        prog,
        uniform_float_dtype=dtype,
        dtype_map=dmap,
        mode_consts=mc,
        preserve_abi=True,
        optimize=optimize,
    )
    tp = spec.typed_program
    schema = derive_schedule_schema(tp, target=target)
    if schedule_q is not None:
        q = schema.canonicalize(list(schedule_q))
        sdict = schema.unpack(q)
    else:
        sdict = schema.unpack(schema.default_vector())
        if schedule_overrides:
            for k, v in schedule_overrides.items():
                if k in sdict:
                    sdict[k] = v
                else:
                    matched = [kn.key for kn in schema.knobs if kn.key.endswith(f".{k}") or kn.field == k]
                    if not matched:
                        raise BeanCompileError(f"Unknown schedule override {k!r} for variant {vid!r}")
                    for mk in matched:
                        sdict[mk] = v
        q = schema.canonicalize(schema.pack(sdict))
        sdict = schema.unpack(q)

    km = lower_typed_program(tp, target, sdict, q)
    sym = f"bean_{prog.name}__{vid}"
    if target == "cpu":
        code = emit_cpu(km, sym)
    elif target == "cuda":
        code = emit_cuda(km, sym)
    else:
        code = emit_rocm(km, sym)

    full_param_dtypes = ordered_param_dtypes_for_program(prog, spec.dtype_map)
    abi_key = canonical_abi_signature_key(full_param_dtypes)

    if rule is None:
        eff_rule = WorkloadRule(
            dtype=dtype,
            mode_eq=mc,
            is_default=(not mc),
            param_dtypes=dict(full_param_dtypes),
            explicit_param_dtypes=False,
        )
    else:
        # Validate any user-supplied param_dtypes against specialized dtype_map before normalizing
        valid_pnames = set(full_param_dtypes.keys())
        for pk, pdt in rule.param_dtypes.items():
            if pk not in valid_pnames:
                raise BeanCompileError(
                    f"Variant {vid!r}: rule param_dtypes references unknown parameter {pk!r}"
                )
            if full_param_dtypes[pk] != pdt:
                raise BeanCompileError(
                    f"Variant {vid!r}: rule param_dtypes[{pk!r}]={pdt!r} contradicts specialized dtype {full_param_dtypes[pk]!r}"
                )
        eff_rule = WorkloadRule(
            dtype=rule.dtype,
            mode_eq=dict(rule.mode_eq),
            dim_bounds=dict(rule.dim_bounds),
            is_default=rule.is_default,
            param_dtypes=dict(full_param_dtypes),
            explicit_param_dtypes=bool(rule.explicit_param_dtypes),
        )

    ok_imp, imp_err = eff_rule.implies_mode_consts(mc)
    if not ok_imp:
        raise BeanCompileError(f"Variant {vid!r}: {imp_err}")

    return ParetoVariant(
        variant_id=vid,
        target=target,
        dtype=dtype,
        mode_consts=mc,
        schedule_q=q,
        schedule_dict=sdict,
        rule=eff_rule,
        specialized=spec,
        kernel_module=km,
        emitted_code=code,
        metrics=dict(metrics or {}),
        dtype_map=dmap,
        param_dtypes=dict(full_param_dtypes),
        abi_signature_key=abi_key,
    )


@dataclass
class ParetoArchive:
    """Multi-schedule, multi-dtype, workload-routed Pareto archive for a Bean program."""

    base_program: BeanProgram
    target: str
    variants: List[ParetoVariant]
    original_genome: Optional[Tuple[int, ...]] = None
    _strict_archive_digest: str = ""

    def ordered_variants(self) -> List[ParetoVariant]:
        """Deterministic dispatch priority: most specific rules first, default fallbacks last."""
        return sorted(self.variants, key=lambda v: (-v.rule.specificity, v.variant_id))

    def prune_dominated(
        self,
        objectives: Sequence[str] = ("latency_ms", "max_abs_err"),
    ) -> ParetoArchive:
        """Non-destructively prune strictly Pareto-dominated variants within identical `(param_dtypes, rule)` regimes.

        A variant `A` strictly dominates `B` iff `A.metrics[obj] <= B.metrics[obj]` for all
        objectives and strictly `<` for at least one objective (lower is better).
        Never removes a variant when metrics are missing for comparison.
        """
        by_regime: Dict[str, List[ParetoVariant]] = {}
        for v in self.variants:
            rkey = json.dumps(v.rule.to_dict(), sort_keys=True)
            by_regime.setdefault(rkey, []).append(v)

        kept: List[ParetoVariant] = []
        for group in by_regime.values():
            if len(group) <= 1:
                kept.extend(group)
                continue
            for i, cand in enumerate(group):
                if not all(obj in cand.metrics for obj in objectives):
                    kept.append(cand)
                    continue
                dominated = False
                for j, other in enumerate(group):
                    if i == j or not all(obj in other.metrics for obj in objectives):
                        continue
                    le_all = all(other.metrics[o] <= cand.metrics[o] for o in objectives)
                    lt_any = any(other.metrics[o] < cand.metrics[o] for o in objectives)
                    if le_all and lt_any:
                        dominated = True
                        break
                if not dominated:
                    kept.append(cand)
        return ParetoArchive(
            base_program=self.base_program,
            target=self.target,
            variants=kept,
            original_genome=self.original_genome,
        )

    def verify_dispatch_totality(
        self,
        required_dtypes: Optional[Sequence[str]] = None,
    ) -> Tuple[bool, str]:
        """Verify dispatch table soundness, non-ambiguity & totality (fail-closed on any gap,
        per-parameter ABI mismatch, duplicate/overlapping equal-specificity rule, or un-disambiguated
        legacy single-`dtype_code` conflict across incompatible `param_dtypes`)."""
        if not self.variants:
            return False, "ParetoArchive is empty"
        base_tp = typecheck_program(self.base_program)
        valid_dims = set(base_tp.dims)
        valid_i32 = {p.name for p in self.base_program.inputs if not p.shape and p.dtype == "i32"}
        expected_param_order = [p.name for p in self.base_program.all_params()]
        valid_params = set(expected_param_order)
        seen_ids: Set[str] = set()
        present_dtypes: Set[str] = set()
        present_abis_by_dtype: Dict[str, Set[str]] = {}
        defaults_by_abi: Dict[Tuple[str, str], int] = {}

        for v in self.variants:
            if v.target != self.target:
                return False, f"Variant {v.variant_id!r} target {v.target!r} != archive target {self.target!r}"
            if v.variant_id in seen_ids:
                return False, f"Duplicate variant_id {v.variant_id!r}"
            seen_ids.add(v.variant_id)
            try:
                v.rule.validate(valid_dims, valid_i32, valid_params=valid_params)
            except BeanCompileError as exc:
                return False, f"Invalid rule on {v.variant_id!r}: {exc}"
            if v.rule.dtype != v.dtype:
                return False, f"Variant {v.variant_id!r} dtype {v.dtype!r} != rule dtype {v.rule.dtype!r}"
            if v.specialized.float_dtype != v.rule.dtype:
                return False, (
                    f"Variant {v.variant_id!r} specialized float dtype {v.specialized.float_dtype!r} "
                    f"!= rule dtype {v.rule.dtype!r}"
                )

            # Complete per-parameter ABI consistency: rule.param_dtypes & v.param_dtypes MUST match
            # variant.specialized.dtype_map on EVERY parameter of the program!
            spec_dmap = v.specialized.dtype_map
            if set(spec_dmap.keys()) != valid_params:
                return False, (
                    f"Variant {v.variant_id!r} specialized.dtype_map keys {sorted(spec_dmap.keys())} "
                    f"!= program params {sorted(valid_params)}"
                )
            if set(v.rule.param_dtypes.keys()) != valid_params:
                missing = sorted(valid_params - set(v.rule.param_dtypes.keys()))
                extra = sorted(set(v.rule.param_dtypes.keys()) - valid_params)
                return False, (
                    f"Variant {v.variant_id!r} rule.param_dtypes must cover every parameter "
                    f"(missing={missing}, extra={extra})"
                )
            for pname in expected_param_order:
                if v.rule.param_dtypes[pname] != spec_dmap[pname]:
                    return False, (
                        f"Variant {v.variant_id!r} rule.param_dtypes[{pname!r}]={v.rule.param_dtypes[pname]!r} "
                        f"!= specialized.dtype_map[{pname!r}]={spec_dmap[pname]!r}"
                    )
                if pname in v.param_dtypes and v.param_dtypes[pname] != spec_dmap[pname]:
                    return False, (
                        f"Variant {v.variant_id!r} param_dtypes[{pname!r}]={v.param_dtypes[pname]!r} "
                        f"!= specialized.dtype_map[{pname!r}]={spec_dmap[pname]!r}"
                    )
                if pname in v.dtype_map and spec_dmap[pname] != v.dtype_map[pname]:
                    return False, (
                        f"Variant {v.variant_id!r} dtype_map[{pname!r}]={v.dtype_map[pname]!r} "
                        f"!= specialized.dtype_map[{pname!r}]={spec_dmap[pname]!r}"
                    )
            expected_abi_key = canonical_abi_signature_key([(p, spec_dmap[p]) for p in expected_param_order])
            if v.abi_signature_key and v.abi_signature_key != expected_abi_key:
                return False, (
                    f"Variant {v.variant_id!r} abi_signature_key {v.abi_signature_key!r} "
                    f"!= expected {expected_abi_key!r}"
                )

            for mc_src, mc_label in ((v.mode_consts, "mode_consts"), (v.specialized.mode_consts, "specialized.mode_consts")):
                ok_imp, imp_err = v.rule.implies_mode_consts(mc_src)
                if not ok_imp:
                    return False, f"Variant {v.variant_id!r} ({mc_label}): {imp_err}"
            if v.kernel_module.dim_args != base_tp.dims:
                return False, f"Variant {v.variant_id!r} dim_args {v.kernel_module.dim_args} != base {base_tp.dims}"
            if len(v.kernel_module.params) != len(expected_param_order):
                return False, f"Variant {v.variant_id!r} ABI param count mismatch (preserve_abi must be True)"

            present_dtypes.add(v.dtype)
            present_abis_by_dtype.setdefault(v.dtype, set()).add(expected_abi_key)
            if v.rule.is_default:
                key = (v.dtype, expected_abi_key)
                defaults_by_abi[key] = defaults_by_abi.get(key, 0) + 1

        # Pairwise duplicate & ambiguity checks
        n_vars = len(self.variants)
        for i in range(n_vars):
            vi = self.variants[i]
            for j in range(i + 1, n_vars):
                vj = self.variants[j]
                if vi.rule.param_dtypes == vj.rule.param_dtypes:
                    if vi.rule.specificity == vj.rule.specificity and _rules_can_overlap(
                        vi.rule, vj.rule, check_param_dtypes=True
                    ):
                        return False, (
                            f"Ambiguous/duplicate dispatch rules at equal specificity ({vi.rule.specificity}): "
                            f"variants {vi.variant_id!r} and {vj.variant_id!r} can both match the same "
                            f"runtime (param_dtypes, mode_eq, dims)"
                        )
                elif vi.dtype == vj.dtype and _rules_can_overlap(
                    vi.rule, vj.rule, check_param_dtypes=False
                ):
                    if not (bool(vi.rule.explicit_param_dtypes) and bool(vj.rule.explicit_param_dtypes)):
                        return False, (
                            f"Ambiguous legacy single-dtype_code dispatch for dtype {vi.dtype!r}: "
                            f"variants {vi.variant_id!r} ({vi.abi_signature_key}) and "
                            f"{vj.variant_id!r} ({vj.abi_signature_key}) have incompatible param_dtypes "
                            f"without disjoint mode/dim predicates or explicit param_dtypes disambiguation"
                        )

        check_dtypes = set(required_dtypes) if required_dtypes is not None else present_dtypes
        for dt in sorted(check_dtypes):
            abis = sorted(present_abis_by_dtype.get(dt, set()))
            if not abis:
                return False, (
                    f"Dispatch totality violation for dtype {dt!r}: expected exactly 1 default fallback "
                    f"rule (is_default=True), found 0"
                )
            for abi_k in abis:
                cnt = defaults_by_abi.get((dt, abi_k), 0)
                if cnt != 1:
                    return False, (
                        f"Dispatch totality violation for dtype {dt!r} (ABI {abi_k!r}): "
                        f"expected exactly 1 default fallback rule (is_default=True), found {cnt}"
                    )
        return True, "ok"

    def select_variant(
        self,
        dims: Dict[str, int],
        scalars: Optional[Dict[str, Any]] = None,
        dtype: str = "f32",
        param_dtypes: Optional[Union[Dict[str, str], Sequence[str]]] = None,
    ) -> ParetoVariant:
        """Select the highest-priority matching variant or fail closed with `BeanCompileError`.

        When `param_dtypes` is omitted (legacy single-`dtype` dispatch), fails closed if
        multiple incompatible `param_dtypes` ABIs match the runtime `(dtype, scalars, dims)`.
        """
        if dtype not in DTYPE_CODE:
            raise BeanCompileError(f"Unsupported dispatch dtype {dtype!r}")
        if param_dtypes is not None:
            return self.select_variant_abi(dims, scalars=scalars, param_dtypes=param_dtypes, dtype=dtype)
        matched: List[ParetoVariant] = [
            v for v in self.ordered_variants()
            if v.rule.matches(dims, scalars, dtype, param_dtypes=None)
        ]
        if not matched:
            raise BeanCompileError(
                f"No matching variant in archive for dtype={dtype!r}, dims={dims}, scalars={scalars}"
            )
        distinct_abis = {v.abi_signature_key for v in matched}
        if len(distinct_abis) > 1:
            raise BeanCompileError(
                f"Ambiguous legacy single-dtype dispatch for dtype={dtype!r} across mixed param_dtypes "
                f"{sorted(distinct_abis)}; use select_variant_abi() with explicit param_dtypes"
            )
        return matched[0]

    def select_variant_abi(
        self,
        dims: Dict[str, int],
        scalars: Optional[Dict[str, Any]] = None,
        *,
        param_dtypes: Union[Dict[str, str], Sequence[str]],
        dtype: Optional[str] = None,
    ) -> ParetoVariant:
        """Select a unique variant matching the COMPLETE per-parameter ABI `param_dtypes`."""
        expected_order = [p.name for p in self.base_program.all_params()]
        if isinstance(param_dtypes, dict):
            if set(param_dtypes.keys()) != set(expected_order):
                raise BeanCompileError(
                    f"param_dtypes keys {sorted(param_dtypes.keys())} != expected program params {expected_order}"
                )
            pdt_map = {k: param_dtypes[k] for k in expected_order}
        else:
            if len(param_dtypes) != len(expected_order):
                raise BeanCompileError(
                    f"param_dtypes length {len(param_dtypes)} != expected n_params {len(expected_order)}"
                )
            pdt_map = dict(zip(expected_order, param_dtypes))

        for pk, pdt in pdt_map.items():
            if pdt not in DTYPE_CODE:
                raise BeanCompileError(f"Unsupported dispatch dtype {pdt!r} for parameter {pk!r}")

        for v in self.ordered_variants():
            if v.rule.matches(dims, scalars, dtype=dtype, param_dtypes=pdt_map):
                return v
        raise BeanCompileError(
            f"No matching variant in archive for param_dtypes={pdt_map}, dims={dims}, scalars={scalars}"
        )

    def verify_all_strict(
        self,
        *,
        fp_contract: str = "auto",
        hw_contract: str = "auto",
        timeout_s: int = 90,
        lean_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Run Lean 4 `strict_v1` verification across EVERY variant in the archive (fail-closed)."""
        ok_tot, tot_err = self.verify_dispatch_totality()
        if not ok_tot:
            self._strict_archive_digest = ""
            for v in self.variants:
                v.strict_verified = False
                v.strict_binding_digest = ""
                v.strict_fp_contract = ""
                v.strict_hw_contract = ""
                v.strict_error = f"Dispatch soundness/totality failed: {tot_err}"
            return {
                "all_strict_verified": False,
                "dispatch_error": tot_err,
                "variants": {v.variant_id: {"strict_verified": False, "error": v.strict_error} for v in self.variants},
            }
        all_ok = True
        reports: Dict[str, Dict[str, Any]] = {}
        for v in self.variants:
            sym = f"bean_{self.base_program.name}__{v.variant_id}"
            eff_spec_modes = dict(v.specialized.mode_consts)
            eff_spec_modes.update(v.mode_consts)
            disp_res = verify_dispatch_implies_strict(
                rule_dtype=v.rule.dtype,
                spec_dtype=v.specialized.float_dtype,
                is_default=v.rule.is_default,
                rule_mode_eq=dict(v.rule.mode_eq),
                spec_mode_consts=eff_spec_modes,
                timeout_s=timeout_s,
                lean_dir=lean_dir,
            )
            skip_ok = True
            skip_err = ""
            if v.specialized.skip_plans:
                bc = int(next((val for k, val in v.schedule_dict.items() if k.endswith(".tile_chunk")), 1))
                certs = [pl.to_lean_cert(tile_size=bc) for pl in v.specialized.skip_plans]
                sr = verify_interval_skip_strict(certs, timeout_s=timeout_s, lean_dir=lean_dir)
                skip_ok = sr.ok
                skip_err = sr.error
            v.interval_skip_verified = skip_ok

            ml_res = verify_ml_strict(
                v.specialized.specialized_program,
                v.kernel_module,
                v.emitted_code,
                kernel_name=sym,
                fp_contract=fp_contract,
                hw_contract=hw_contract,
                timeout_s=timeout_s,
                lean_dir=lean_dir,
            )
            v.strict_verified = bool(disp_res.ok and ml_res.ok and skip_ok)
            v.strict_error = "" if v.strict_verified else (disp_res.error or skip_err or ml_res.error)
            if v.strict_verified:
                v.strict_fp_contract = str(ml_res.fp_contract or fp_contract)
                v.strict_hw_contract = str(ml_res.hw_contract or hw_contract)
                v.strict_binding_digest = _variant_strict_binding_digest(
                    self.base_program, v, v.strict_fp_contract, v.strict_hw_contract
                )
            else:
                v.strict_binding_digest = ""
                v.strict_fp_contract = ""
                v.strict_hw_contract = ""
                all_ok = False
            reports[v.variant_id] = {
                "strict_verified": v.strict_verified,
                "dispatch_ok": disp_res.ok,
                "ml_ok": ml_res.ok,
                "interval_skip_ok": skip_ok,
                "axioms": ml_res.axioms,
                "binding_digest": v.strict_binding_digest,
                "fp_contract": v.strict_fp_contract,
                "hw_contract": v.strict_hw_contract,
                "error": v.strict_error,
            }
        self._strict_archive_digest = _archive_strict_binding_digest(self) if all_ok else ""
        return {
            "all_strict_verified": all_ok,
            "archive_binding_digest": self._strict_archive_digest,
            "variants": reports,
        }

    def check_strict_certificates_fresh(self) -> Tuple[bool, str]:
        """Fail-closed freshness check verifying that NO variant source, KIR, schedule, rule,
        `dtype_map`, `param_dtypes`, mode constant, contract, or archive membership was mutated
        after `verify_all_strict()`."""
        if not self._strict_archive_digest:
            return False, "Archive has no active strict_v1 certificate (run archive.verify_all_strict() first)"
        for v in self.variants:
            if not v.strict_verified or not v.strict_binding_digest:
                return False, (
                    f"Variant {v.variant_id!r} is not strict_v1 verified "
                    f"({v.strict_error or 'run archive.verify_all_strict() first'})"
                )
            cur = _variant_strict_binding_digest(
                self.base_program, v, v.strict_fp_contract, v.strict_hw_contract
            )
            if cur != v.strict_binding_digest:
                return False, (
                    f"Stale strict_v1 certificate on variant {v.variant_id!r}: emitted source, KIR, "
                    f"schedule, dispatch rule, dtype_map, or contract was mutated after verify_all_strict()"
                )
        cur_arch = _archive_strict_binding_digest(self)
        if cur_arch != self._strict_archive_digest:
            return False, (
                "Stale strict_v1 archive certificate: variant set, dispatch rules, dtype_map, or base program "
                "changed after verify_all_strict()"
            )
        return True, "ok"


# ============================================================================
# 3. Code Deduplication & ABI Emission Helpers for Multi-Variant Bundles
# ============================================================================

_BEAN_DTYPE_ITEMSIZE_CPP = """#ifndef BEAN_DTYPE_ITEMSIZE_DEFINED
#define BEAN_DTYPE_ITEMSIZE_DEFINED
static inline size_t bean_dtype_itemsize(int dtype_code) {
  switch (dtype_code) {
    case 0: return 4u; // f32
    case 1: return 2u; // f16
    case 2: return 2u; // bf16
    case 3: return 1u; // f8e4m3
    case 4: return 1u; // f8e5m2
    case 5: return 1u; // i8
    case 6: return 1u; // u8
    case 7: return 1u; // i4x2
    case 8: return 4u; // i32
    case 9: return 4u; // u32
    default: return 0u;
  }
}
#endif"""


def _extract_gpu_kernel_body(code: str) -> Tuple[str, str]:
    """Split a generated CUDA/HIP source into `(header_helpers, kernel_definition)`."""
    idx = code.find('extern "C" __global__')
    if idx < 0:
        raise BeanCompileError("Malformed GPU kernel source: missing `extern \"C\" __global__`")
    return code[:idx], code[idx:]


def _select_merged_gpu_headers(ordered: Sequence[ParetoVariant]) -> str:
    """Select the superset GPU helper preamble across all variants (e.g. including sm_80+
    `cp.async` and `ldmatrix` helpers whenever ANY variant in the archive uses them)."""
    headers = [_extract_gpu_kernel_body(v.emitted_code)[0].strip() for v in ordered]
    best = max(headers, key=len)
    for h in headers:
        if "bean_cp_async_cg_16" in h and "bean_cp_async_cg_16" not in best:
            best = h
    return best


def _extract_cpu_kernel_body(code: str) -> Tuple[str, str]:
    """Split a generated CPU source into `(header_helpers, fn_and_dispatch_definition)`."""
    idx = code.find('extern "C" void ')
    if idx < 0:
        raise BeanCompileError("Malformed CPU kernel source: missing `extern \"C\" void`")
    return code[:idx], code[idx:]


def _c_param_type_for_variant(p: Param, float_dtype: str, param_dtypes: Optional[Dict[str, str]] = None) -> str:
    dt = (param_dtypes or {}).get(p.name, p.dtype if (not p.shape or p.dtype not in FLOAT_DTYPES) else float_dtype)
    if not p.shape:
        if dt == "u32":
            return "unsigned int"
        return "int" if dt == "i32" else "float"
    return {
        "f32": "float",
        "f16": "unsigned short",
        "bf16": "unsigned short",
        "f8e4m3": "unsigned char",
        "f8e5m2": "unsigned char",
        "i8": "signed char",
        "u8": "unsigned char",
        "i4x2": "unsigned char",
        "i32": "int",
        "u32": "unsigned int",
    }[dt]


def _c_void_sig_params(prog: BeanProgram, dim_args: List[str]) -> List[str]:
    """Unified dtype-erased C/CUDA dispatch signature (`const void*` / `void*` for float tensors)."""
    args: List[str] = ["int dtype_code"]
    for p in prog.inputs:
        if not p.shape:
            args.append(f"{'int' if p.dtype == 'i32' else 'float'} {p.name}")
        elif p.dtype == "i32":
            args.append(f"const int* {p.name}")
        else:
            args.append(f"const void* {p.name}")
    for p in prog.outputs:
        if p.dtype == "i32":
            args.append(f"int* {p.name}")
        else:
            args.append(f"void* {p.name}")
    for d in dim_args:
        args.append(f"int {d}")
    return args


def _c_select_sig_params(prog: BeanProgram, dim_args: List[str]) -> List[str]:
    args = ["int dtype_code"]
    for p in prog.inputs:
        if not p.shape and p.dtype == "i32":
            args.append(f"int {p.name}")
    for d in dim_args:
        args.append(f"int {d}")
    return args


def _c_select_abi_sig_params(prog: BeanProgram, dim_args: List[str]) -> List[str]:
    args = ["const int* param_dtypes", "int n_params"]
    for p in prog.inputs:
        if not p.shape and p.dtype == "i32":
            args.append(f"int {p.name}")
    for d in dim_args:
        args.append(f"int {d}")
    return args


def _emit_legacy_selector_body(ordered: Sequence[ParetoVariant]) -> List[str]:
    """Emit legacy single-`dtype_code` selector body that returns `-3` whenever multiple
    distinct per-parameter `abi_signature_key`s match the same runtime `(dtype_code, scalars, dims)`."""
    abi_to_id: Dict[str, int] = {}
    for v in ordered:
        k = v.abi_signature_key or canonical_abi_signature_key(v.specialized.dtype_map)
        if k not in abi_to_id:
            abi_to_id[k] = len(abi_to_id)

    lines: List[str] = [
        "  int __matched_vid = -1;",
        "  int __matched_abi = -1;",
    ]
    for idx, v in enumerate(ordered):
        k = v.abi_signature_key or canonical_abi_signature_key(v.specialized.dtype_map)
        aid = abi_to_id[k]
        lines.append(f"  if ({v.rule.to_c_cond()}) {{")
        lines.append(f"    if (__matched_vid < 0) {{ __matched_vid = {idx}; __matched_abi = {aid}; }}")
        lines.append(f"    else if (__matched_abi != {aid}) return -3; // Ambiguous across mixed dtype_maps")
        lines.append("  }")
    lines.append("  return __matched_vid; // -1 if no match, -3 if ambiguous across mixed dtype_maps")
    return lines


def _emit_abi_selector_body(ordered: Sequence[ParetoVariant], param_order: Sequence[str]) -> List[str]:
    """Emit exact per-parameter ABI selector body checking EVERY parameter's `DTYPE_CODE`."""
    n_params = len(param_order)
    lines: List[str] = [
        f"  if (!param_dtypes || n_params != {n_params}) return -2;",
        f"  for (int __pi = 0; __pi < {n_params}; ++__pi) {{",
        "    if (bean_dtype_itemsize(param_dtypes[__pi]) == 0u) return -1;",
        "  }",
    ]
    for idx, v in enumerate(ordered):
        lines.append(f"  if ({v.rule.to_c_abi_cond(param_order)}) return {idx};")
    lines.append("  return -1; // Fail-closed: unsupported per-parameter ABI or workload")
    return lines


def _emit_bundle_assume_checks(prog: BeanProgram, dim_args: Sequence[str], indent: str = "  ") -> List[str]:
    """Emit fail-closed C/C++ runtime `assume` checks returning `-22` BEFORE kernel launch."""
    dim_set = set(dim_args)
    out: List[str] = []
    for cl in getattr(prog, "assumptions", ()):
        if cl.dim not in dim_set:
            continue
        if cl.op == "mod":
            out.append(f"{indent}if (({cl.dim} % {int(cl.value)}) != 0) return -22;")
        elif cl.op == "ge":
            out.append(f"{indent}if (({cl.dim}) < {int(cl.value)}) return -22;")
    return out


def _emit_buffer_size_checks(all_params: Sequence[Param]) -> List[str]:
    """Emit overflow-safe per-tensor byte-size checks returning `-4` BEFORE kernel launch
    if any tensor's `param_nbytes[k]` is smaller than `expected_numel_k * itemsize`."""
    lines: List[str] = []
    for k, p in enumerate(all_params):
        if not p.shape:
            lines.append(f"  if (args[{k}] == nullptr) return -2;")
            continue
        lines.append(f"  {{ // Buffer bounds check for tensor param[{k}] `{p.name}`")
        lines.append(f"    size_t __es = bean_dtype_itemsize(param_dtypes[{k}]);")
        lines.append("    if (__es == 0u) return -1;")
        lines.append("    size_t __req = __es;")
        for s in p.shape:
            s_str = str(s)
            if isinstance(s, int) or s_str.isdigit():
                dim_expr = f"(size_t)({int(s_str)}u)"
                lines.append(f"    if ({dim_expr} > 0u && __req > (SIZE_MAX / {dim_expr})) return -4;")
                lines.append(f"    __req *= {dim_expr};")
            else:
                lines.append(f"    if ({s_str} < 0) return -2;")
                lines.append(f"    if ((size_t){s_str} > 0u && __req > (SIZE_MAX / (size_t){s_str})) return -4;")
                lines.append(f"    __req *= (size_t){s_str};")
        lines.append(f"    if (param_nbytes[{k}] < __req || (__req > 0u && args[{k}] == nullptr)) return -4;")
        lines.append("  }")
    return lines


def build_bundle_manifest(
    archive: ParetoArchive,
    *,
    binary_name: str = "",
    source_name: str = "",
) -> Dict[str, Any]:
    """Build the authoritative bundle manifest dict recording complete per-parameter ABI
    signatures (`param_dtypes`, `param_itemsize_bytes`, `abi_signature_key`) and strict digests."""
    ordered = archive.ordered_variants()
    base_prog = archive.base_program
    base_tp = typecheck_program(base_prog)
    all_params = base_prog.all_params()
    return {
        "bundle_version": "bean_bundle_v2",
        "kernel_name": base_prog.name,
        "target": archive.target,
        "binary": binary_name,
        "source": source_name,
        "select_symbol": f"bean_select_variant_{base_prog.name}",
        "select_alias_symbol": f"bean_select_{base_prog.name}",
        "select_abi_symbol": f"bean_select_abi_{base_prog.name}",
        "dispatch_symbol": f"bean_dispatch_{base_prog.name}",
        "dispatch_abi_symbol": f"bean_dispatch_abi_{base_prog.name}",
        "expected_n_params": len(all_params),
        "param_order": [p.name for p in all_params],
        "inputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in base_prog.inputs],
        "outputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in base_prog.outputs],
        "dims": list(base_tp.dims),
        "all_strict_verified": all(v.strict_verified for v in ordered),
        "archive_binding_digest": archive._strict_archive_digest,
        "variants": [v.to_manifest_entry(i, base_prog.name) for i, v in enumerate(ordered)],
    }


# ============================================================================
# 4. Self-Contained `.cuh` Header Bundle Export (CUDA / ROCm)
# ============================================================================

def export_cuh_bundle(
    archive: ParetoArchive,
    out_path: Union[str, Path],
    *,
    require_strict: bool = False,
    required_dtypes: Optional[Sequence[str]] = None,
    manifest_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Export a verified multi-schedule `.cuh` single-header bundle for CUDA or ROCm.

    Emits both backward-compatible `bean_select_variant_<name>` / `bean_select_<name>` /
    `bean_dispatch_<name>` (returning `-3` if ambiguous across mixed `dtype_map`s) AND
    full parameter-level ABI dispatchers `bean_select_abi_<name>` and `bean_dispatch_abi_<name>`
    with pre-launch per-tensor byte-size verification (returning `-4` on undersized buffers).
    """
    if archive.target not in ("cuda", "rocm"):
        raise BeanCompileError(f"export_cuh_bundle requires target 'cuda' or 'rocm', got {archive.target!r}")
    ok_tot, tot_err = archive.verify_dispatch_totality(required_dtypes=required_dtypes)
    if not ok_tot:
        raise BeanCompileError(f"Bundle dispatch totality check failed: {tot_err}")
    if require_strict:
        ok_fresh, fresh_err = archive.check_strict_certificates_fresh()
        if not ok_fresh:
            raise BeanCompileError(f"Fail-closed strict bundle export: {fresh_err}")

    ordered = archive.ordered_variants()
    base_prog = archive.base_program
    base_tp = typecheck_program(base_prog)
    dim_args = base_tp.dims
    all_params = base_prog.all_params()
    param_order = [p.name for p in all_params]
    is_rocm = (archive.target == "rocm")
    stream_ty = "hipStream_t" if is_rocm else "cudaStream_t"

    header_helpers = _select_merged_gpu_headers(ordered)
    lines: List[str] = [
        "#pragma once",
        f"// Auto-generated Bean Multi-Schedule Pareto Bundle ({archive.target.upper()})",
        f"// Kernel: {base_prog.name} | Variants: {len(ordered)} | Params: {param_order} | Strict-verified: {all(v.strict_verified for v in ordered)}",
        "#if !defined(__HIPCC_RTC__) && !defined(__CUDACC_RTC__)",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <hip/hip_runtime.h>" if is_rocm else "#include <cuda_runtime.h>",
        "#endif",
        "",
        "#ifndef BEAN_CUDA_DEVICE_HELPERS_DEFINED",
        "#define BEAN_CUDA_DEVICE_HELPERS_DEFINED",
        header_helpers.strip(),
        "#endif // BEAN_CUDA_DEVICE_HELPERS_DEFINED",
        "",
        _BEAN_DTYPE_ITEMSIZE_CPP,
        "",
    ]

    for idx, v in enumerate(ordered):
        _, kdef = _extract_gpu_kernel_body(v.emitted_code)
        pdt_str = v.abi_signature_key or canonical_abi_signature_key(v.specialized.dtype_map)
        itemsize_str = ",".join(f"{k}:{DTYPE_ITEMSIZE[dt]}B" for k, dt in v.specialized.dtype_map.items())
        lines.append(
            f"// Variant [{idx}]: {v.variant_id} | dtype={v.dtype} | abi={pdt_str} | "
            f"itemsize={itemsize_str} | modes={v.mode_consts} | rule={v.rule.to_c_cond()}"
        )
        lines.append(kdef.strip())
        lines.append("")

    # 1. Backward-compatible legacy selector (`bean_select_variant_<name>` + alias `bean_select_<name>`)
    sel_sig = ", ".join(_c_select_sig_params(base_prog, dim_args))
    sel_call_args = ["dtype_code"] + [
        p.name for p in base_prog.inputs if not p.shape and p.dtype == "i32"
    ] + list(dim_args)
    lines.append(f"static inline int bean_select_variant_{base_prog.name}({sel_sig}) {{")
    lines.extend(_emit_legacy_selector_body(ordered))
    lines.append("}")
    lines.append("")
    lines.append(f"static inline int bean_select_{base_prog.name}({sel_sig}) {{")
    lines.append(f"  return bean_select_variant_{base_prog.name}({', '.join(sel_call_args)});")
    lines.append("}")
    lines.append("")

    # 2. Full parameter-level ABI selector (`bean_select_abi_<name>`)
    sel_abi_sig = ", ".join(_c_select_abi_sig_params(base_prog, dim_args))
    lines.append(f"static inline int bean_select_abi_{base_prog.name}({sel_abi_sig}) {{")
    lines.extend(_emit_abi_selector_body(ordered, param_order))
    lines.append("}")
    lines.append("")

    def _emit_gpu_launch_case(idx: int, v: ParetoVariant, call_args: List[str]) -> List[str]:
        km = v.kernel_module
        sym = f"bean_{base_prog.name}__{v.variant_id}"
        gx, gy, gz = km.launch.grid_expr
        bx, by, bz = km.launch.block_dims
        smem = km.launch.dynamic_smem_bytes
        clines: List[str] = [
            f"    case {idx}: {{ // {v.variant_id} ({v.abi_signature_key})",
            f"      dim3 __grid((unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}));",
            f"      dim3 __block({bx}u, {by}u, {bz}u);",
        ]
        if is_rocm:
            clines.extend([
                "      int __dev = 0;",
                "      hipError_t __he = hipGetDevice(&__dev);",
                "      if (__he != hipSuccess) return (int)__he;",
                "      int __max_lds = 0;",
                "      __he = hipDeviceGetAttribute(&__max_lds, hipDeviceAttributeMaxSharedMemoryPerBlock, __dev);",
                "      if (__he != hipSuccess) return (int)__he;",
                f"      if ((int)({smem}u) > __max_lds) return (int)hipErrorInvalidValue;",
                f"      hipLaunchKernelGGL({sym}, __grid, __block, {smem}u, stream, {', '.join(call_args)});",
                "      __he = hipGetLastError();",
                "      if (__he != hipSuccess) return (int)__he;",
            ])
        else:
            clines.extend([
                "      int __dev = 0;",
                "      cudaError_t __ce = cudaGetDevice(&__dev);",
                "      if (__ce != cudaSuccess) return (int)__ce;",
                "      int __max_smem = 0;",
                "      __ce = cudaDeviceGetAttribute(&__max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, __dev);",
                "      if (__ce != cudaSuccess) return (int)__ce;",
                f"      if ((int)({smem}u) > __max_smem) return (int)cudaErrorInvalidValue;",
            ])
            if smem > 49152:
                clines.extend([
                    f"      __ce = cudaFuncSetAttribute((const void*){sym}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)({smem}u));",
                    "      if (__ce != cudaSuccess) return (int)__ce;",
                ])
            clines.extend([
                "      cudaFuncAttributes __fa;",
                f"      __ce = cudaFuncGetAttributes(&__fa, (const void*){sym});",
                "      if (__ce != cudaSuccess) return (int)__ce;",
                "      if ((int)(__block.x * __block.y * __block.z) > __fa.maxThreadsPerBlock) return (int)cudaErrorInvalidConfiguration;",
                f"      {sym}<<<__grid, __block, {smem}u, stream>>>({', '.join(call_args)});",
                "      __ce = cudaGetLastError();",
                "      if (__ce != cudaSuccess) return (int)__ce;",
            ])
        clines.append("      return 0;")
        clines.append("    }")
        return clines

    # 3. Backward-compatible unified host dispatcher (`bean_dispatch_<name>`)
    disp_params = _c_void_sig_params(base_prog, dim_args) + [f"{stream_ty} stream = 0"]
    lines.append(f"static inline int bean_dispatch_{base_prog.name}(")
    lines.append("    " + ",\n    ".join(disp_params) + ") {")
    lines.extend(_emit_bundle_assume_checks(base_prog, dim_args))
    lines.append(f"  int __vid = bean_select_variant_{base_prog.name}({', '.join(sel_call_args)});")
    lines.append("  if (__vid < 0) return __vid;")
    lines.append("  switch (__vid) {")
    for idx, v in enumerate(ordered):
        call_args: List[str] = []
        v_pdt = v.specialized.dtype_map
        for p in base_prog.inputs:
            if not p.shape or p.dtype == "i32":
                call_args.append(p.name)
            else:
                ct_ty = _c_param_type_for_variant(p, v.dtype, v_pdt)
                call_args.append(f"reinterpret_cast<const {ct_ty}*>({p.name})")
        for p in base_prog.outputs:
            if p.dtype == "i32":
                call_args.append(p.name)
            else:
                ct_ty = _c_param_type_for_variant(p, v.dtype, v_pdt)
                call_args.append(f"reinterpret_cast<{ct_ty}*>({p.name})")
        call_args.extend(dim_args)
        lines.extend(_emit_gpu_launch_case(idx, v, call_args))
    lines.append("    default: return -1;")
    lines.append("  }")
    lines.append("}")
    lines.append("")

    # 4. Full parameter-level ABI dispatcher (`bean_dispatch_abi_<name>`) with pre-launch buffer bounds check
    abi_disp_params = [
        "const int* param_dtypes",
        "int n_params",
        "const size_t* param_nbytes",
        "void* const* args",
    ] + [f"int {d}" for d in dim_args] + [f"{stream_ty} stream = 0"]
    lines.append(f"static inline int bean_dispatch_abi_{base_prog.name}(")
    lines.append("    " + ",\n    ".join(abi_disp_params) + ") {")
    lines.append(f"  if (!param_dtypes || !param_nbytes || !args || n_params != {len(all_params)}) return -2;")
    for d in dim_args:
        lines.append(f"  if ({d} < 0) return -2;")
    lines.extend(_emit_bundle_assume_checks(base_prog, dim_args))
    # Extract scalar inputs from args[k]
    for k, p in enumerate(all_params):
        if not p.shape:
            ct_sc = "int" if p.dtype == "i32" else "float"
            lines.append(f"  if (args[{k}] == nullptr) return -2;")
            lines.append(f"  {ct_sc} {p.name} = *reinterpret_cast<const {ct_sc}*>(args[{k}]);")
    abi_sel_call = ["param_dtypes", "n_params"] + [
        p.name for p in base_prog.inputs if not p.shape and p.dtype == "i32"
    ] + list(dim_args)
    lines.append(f"  int __vid = bean_select_abi_{base_prog.name}({', '.join(abi_sel_call)});")
    lines.append("  if (__vid < 0) return __vid;")
    # Pre-launch per-tensor buffer size check (returns -4 BEFORE kernel launch!)
    lines.extend(_emit_buffer_size_checks(all_params))
    lines.append("  switch (__vid) {")
    for idx, v in enumerate(ordered):
        call_args_abi: List[str] = []
        v_pdt = v.specialized.dtype_map
        for k, p in enumerate(all_params):
            if not p.shape:
                call_args_abi.append(p.name)
            elif p.is_output or p.is_state:
                ct_ty = _c_param_type_for_variant(p, v.dtype, v_pdt)
                call_args_abi.append(f"reinterpret_cast<{ct_ty}*>(args[{k}])")
            else:
                ct_ty = _c_param_type_for_variant(p, v.dtype, v_pdt)
                call_args_abi.append(f"reinterpret_cast<const {ct_ty}*>(args[{k}])")
        call_args_abi.extend(dim_args)
        lines.extend(_emit_gpu_launch_case(idx, v, call_args_abi))
    lines.append("    default: return -1;")
    lines.append("  }")
    lines.append("}")
    lines.append("")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines), encoding="utf-8")

    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        manifest = build_bundle_manifest(archive, binary_name="", source_name=out_p.name)
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return out_p


# ============================================================================
# 5. Self-Contained `.so` Shared Library Bundle Export (CPU C++17+OpenMP+AVX2)
# ============================================================================

@dataclass(frozen=True)
class BundleArtifacts:
    target: str
    out_dir: Path
    manifest_path: Path
    source_path: Path
    binary_path: Optional[Path]
    pytorch_path: Optional[Path]
    variant_ids: Tuple[str, ...]


def export_so_bundle(
    archive: ParetoArchive,
    out_dir: Union[str, Path],
    *,
    require_strict: bool = False,
    required_dtypes: Optional[Sequence[str]] = None,
    emit_pytorch_wrapper: bool = True,
) -> BundleArtifacts:
    """Compile a verified multi-schedule CPU Pareto archive into a shared `.so` bundle + manifest."""
    if archive.target != "cpu":
        raise BeanCompileError(f"export_so_bundle requires target 'cpu', got {archive.target!r}")
    ok_tot, tot_err = archive.verify_dispatch_totality(required_dtypes=required_dtypes)
    if not ok_tot:
        raise BeanCompileError(f"Bundle dispatch totality check failed: {tot_err}")
    if require_strict:
        ok_fresh, fresh_err = archive.check_strict_certificates_fresh()
        if not ok_fresh:
            raise BeanCompileError(f"Fail-closed strict bundle export: {fresh_err}")

    ordered = archive.ordered_variants()
    base_prog = archive.base_program
    base_tp = typecheck_program(base_prog)
    dim_args = base_tp.dims
    all_params = base_prog.all_params()
    param_order = [p.name for p in all_params]
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    header_helpers = max((_extract_cpu_kernel_body(v.emitted_code)[0].strip() for v in ordered), key=len)
    lines: List[str] = [
        f"// Auto-generated Bean Multi-Schedule Pareto CPU Bundle ({base_prog.name})",
        f"// Variants: {len(ordered)} | Params: {param_order} | Strict-verified: {all(v.strict_verified for v in ordered)}",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "#ifndef BEAN_CUDA_DEVICE_HELPERS_DEFINED",
        "#define BEAN_CUDA_DEVICE_HELPERS_DEFINED",
        header_helpers.strip(),
        "#endif // BEAN_CUDA_DEVICE_HELPERS_DEFINED",
        "",
        _BEAN_DTYPE_ITEMSIZE_CPP,
        "",
    ]

    for idx, v in enumerate(ordered):
        _, fn_def = _extract_cpu_kernel_body(v.emitted_code)
        pdt_str = v.abi_signature_key or canonical_abi_signature_key(v.specialized.dtype_map)
        lines.append(
            f"// Variant [{idx}]: {v.variant_id} | dtype={v.dtype} | abi={pdt_str} | "
            f"modes={v.mode_consts} | rule={v.rule.to_c_cond()}"
        )
        lines.append(fn_def.strip())
        lines.append("")

    # 1. Backward-compatible legacy selector (`bean_select_variant_<name>` + alias `bean_select_<name>`)
    sel_sig = ", ".join(_c_select_sig_params(base_prog, dim_args))
    sel_call = ["dtype_code"] + [
        p.name for p in base_prog.inputs if not p.shape and p.dtype == "i32"
    ] + list(dim_args)
    lines.append(f'extern "C" int bean_select_variant_{base_prog.name}({sel_sig}) {{')
    lines.extend(_emit_legacy_selector_body(ordered))
    lines.append("}")
    lines.append("")
    lines.append(f'extern "C" int bean_select_{base_prog.name}({sel_sig}) {{')
    lines.append(f"  return bean_select_variant_{base_prog.name}({', '.join(sel_call)});")
    lines.append("}")
    lines.append("")

    # 2. Full parameter-level ABI selector (`bean_select_abi_<name>`)
    sel_abi_sig = ", ".join(_c_select_abi_sig_params(base_prog, dim_args))
    lines.append(f'extern "C" int bean_select_abi_{base_prog.name}({sel_abi_sig}) {{')
    lines.extend(_emit_abi_selector_body(ordered, param_order))
    lines.append("}")
    lines.append("")

    lines.append(f'extern "C" int bean_dispatch_variant_{base_prog.name}(int vid, void** args) {{')
    lines.append("  switch (vid) {")
    for idx, v in enumerate(ordered):
        sym = f"bean_{base_prog.name}__{v.variant_id}_dispatch"
        lines.append(f"    case {idx}: {sym}(args); return 0;")
    lines.append("    default: return -1;")
    lines.append("  }")
    lines.append("}")
    lines.append("")

    # 3. Backward-compatible legacy dispatcher (`bean_dispatch_<name>`)
    lines.append(f'extern "C" int bean_dispatch_{base_prog.name}(int dtype_code, void** args) {{')
    lines.append("  if (!args) return -2;")
    arg_idx = 0
    for p in base_prog.inputs:
        if not p.shape and p.dtype == "i32":
            lines.append(f"  int {p.name} = *reinterpret_cast<const int*>(args[{arg_idx}]);")
        arg_idx += 1
    arg_idx += len(base_prog.outputs) + len(base_prog.states)
    for d in dim_args:
        lines.append(f"  int {d} = *reinterpret_cast<const int*>(args[{arg_idx}]);")
        arg_idx += 1
    lines.extend(_emit_bundle_assume_checks(base_prog, dim_args))
    lines.append(f"  int __vid = bean_select_variant_{base_prog.name}({', '.join(sel_call)});")
    lines.append("  if (__vid < 0) return __vid;")
    lines.append(f"  return bean_dispatch_variant_{base_prog.name}(__vid, args);")
    lines.append("}")
    lines.append("")

    # 4. Full parameter-level ABI dispatcher (`bean_dispatch_abi_<name>`) with pre-launch buffer bounds check
    lines.append(
        f'extern "C" int bean_dispatch_abi_{base_prog.name}('
        "const int* param_dtypes, int n_params, const size_t* param_nbytes, void* const* args) {"
    )
    lines.append(f"  if (!param_dtypes || !param_nbytes || !args || n_params != {len(all_params)}) return -2;")
    for k, p in enumerate(all_params):
        if not p.shape and p.dtype == "i32":
            lines.append(f"  if (args[{k}] == nullptr) return -2;")
            lines.append(f"  int {p.name} = *reinterpret_cast<const int*>(args[{k}]);")
    dim_base_idx = len(all_params)
    for di, d in enumerate(dim_args):
        lines.append(f"  if (args[{dim_base_idx + di}] == nullptr) return -2;")
        lines.append(f"  int {d} = *reinterpret_cast<const int*>(args[{dim_base_idx + di}]);")
        lines.append(f"  if ({d} < 0) return -2;")
    lines.extend(_emit_bundle_assume_checks(base_prog, dim_args))
    abi_sel_call = ["param_dtypes", "n_params"] + [
        p.name for p in base_prog.inputs if not p.shape and p.dtype == "i32"
    ] + list(dim_args)
    lines.append(f"  int __vid = bean_select_abi_{base_prog.name}({', '.join(abi_sel_call)});")
    lines.append("  if (__vid < 0) return __vid;")
    lines.extend(_emit_buffer_size_checks(all_params))
    lines.append(f"  return bean_dispatch_variant_{base_prog.name}(__vid, const_cast<void**>(args));")
    lines.append("}")
    lines.append("")

    cpp_path = out_root / f"{base_prog.name}_bundle.cpp"
    so_path = out_root / f"{base_prog.name}_bundle.so"
    cpp_path.write_text("\n".join(lines), encoding="utf-8")

    cmd = ["g++", "-O3", "-std=c++17", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise BeanCompileError(f"Failed to compile CPU bundle {cpp_path}: {proc.stderr[:600]}")

    manifest = build_bundle_manifest(archive, binary_name=so_path.name, source_name=cpp_path.name)
    manifest_path = out_root / f"{base_prog.name}_bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    py_path: Optional[Path] = None
    if emit_pytorch_wrapper:
        py_path = export_pytorch_bundle(archive, out_root, so_path=so_path, manifest_path=manifest_path)

    return BundleArtifacts(
        target="cpu",
        out_dir=out_root,
        manifest_path=manifest_path,
        source_path=cpp_path,
        binary_path=so_path,
        pytorch_path=py_path,
        variant_ids=tuple(v.variant_id for v in ordered),
    )


# ============================================================================
# 6. PyTorch Bundle Integration (Zero-Copy ABI `.so` Dispatch + PyTorch Fallback)
# ============================================================================

def export_pytorch_bundle(
    archive: ParetoArchive,
    out_dir: Union[str, Path],
    *,
    so_path: Optional[Path] = None,
    cuh_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Path:
    """Emit a standalone PyTorch integration module `<name>_torch_bundle.py`.

    - Validates EVERY input tensor's exact dtype, shape, and `i32` scalars (fail-closed on
      unsupported dtypes, shape mismatches, or ambiguous mixed-precision output ABIs!).
    - On CPU when `.so` is present: dispatches zero-copy via `ctypes` (`tensor.data_ptr()`)
      into `bean_dispatch_abi_<name>` with full `param_dtypes` and `param_nbytes` verification!
    - On CUDA / autograd fallback: dispatches through the specialized variant's PyTorch
      implementation with verified per-parameter output casting.
    """
    ordered = archive.ordered_variants()
    base_prog = archive.base_program
    base_tp = typecheck_program(base_prog)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    base_py = emit_pytorch(base_tp, fn_name=f"_torch_fallback_{base_prog.name}")
    base_py_body = "\n".join(ln for ln in base_py.splitlines() if ln.strip() != "import torch")

    variant_meta_json = json.dumps(
        [v.to_manifest_entry(i, base_prog.name) for i, v in enumerate(ordered)],
        indent=2,
    )
    inputs_meta_json = json.dumps(
        [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in base_prog.inputs]
    )
    outputs_meta_json = json.dumps(
        [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in base_prog.outputs]
    )
    dims_json = json.dumps(list(base_tp.dims))
    so_name = so_path.name if so_path is not None else ""
    cuh_name = cuh_path.name if cuh_path is not None else ""

    arg_names = ", ".join(p.name for p in base_prog.inputs)
    src = f'''"""Auto-generated Bean Multi-Schedule PyTorch Integration Bundle for `{base_prog.name}`."""

from __future__ import annotations
import ctypes as ct
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch

_BUNDLE_DIR = Path(__file__).resolve().parent
_SO_FILE = _BUNDLE_DIR / {so_name!r} if {so_name!r} else None
_CUH_FILE = _BUNDLE_DIR / {cuh_name!r} if {cuh_name!r} else None
_INPUTS_META = json.loads({inputs_meta_json!r})
_OUTPUTS_META = json.loads({outputs_meta_json!r})
_DIMS = json.loads({dims_json!r})
_VARIANTS = json.loads({variant_meta_json!r})

_DTYPE_CODE = {{
    "f32": 0, "f16": 1, "bf16": 2,
    "f8e4m3": 3, "f8e5m2": 4, "i8": 5, "u8": 6, "i4x2": 7, "i32": 8,
}}
_TORCH_TO_DTYPE = {{
    torch.float32: ("f32", 0),
    torch.float16: ("f16", 1),
    torch.bfloat16: ("bf16", 2),
    torch.float8_e4m3fn: ("f8e4m3", 3),
    torch.float8_e5m2: ("f8e5m2", 4),
    torch.int8: ("i8", 5),
    torch.uint8: ("u8", 6),
    torch.int32: ("i32", 8),
}}
_DTYPE_TO_TORCH = {{
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f8e4m3": torch.float8_e4m3fn,
    "f8e5m2": torch.float8_e5m2,
    "i8": torch.int8,
    "u8": torch.uint8,
    "i4x2": torch.uint8,
    "i32": torch.int32,
}}

{base_py_body}

_LIB = None
if _SO_FILE is not None and _SO_FILE.is_file():
    _LIB = ct.CDLL(str(_SO_FILE))
    _LIB.bean_dispatch_{base_prog.name}.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_{base_prog.name}.restype = ct.c_int
    _LIB.bean_dispatch_variant_{base_prog.name}.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_variant_{base_prog.name}.restype = ct.c_int
    _LIB.bean_dispatch_abi_{base_prog.name}.argtypes = [
        ct.POINTER(ct.c_int), ct.c_int, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_void_p),
    ]
    _LIB.bean_dispatch_abi_{base_prog.name}.restype = ct.c_int


def _infer_dims_and_dtypes(arg_map: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, str], torch.device]:
    dims: Dict[str, int] = {{}}
    in_dtypes: Dict[str, str] = {{}}
    dev: Optional[torch.device] = None
    for pm in _INPUTS_META:
        val = arg_map[pm["name"]]
        if not pm["shape"]:
            in_dtypes[pm["name"]] = pm["dtype"]
            continue
        if not isinstance(val, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for {{pm['name']!r}}, got {{type(val).__name__}}")
        if dev is None:
            dev = val.device
        elif val.device != dev:
            raise ValueError(f"Device mismatch on {{pm['name']!r}}: {{val.device}} vs {{dev}}")
        if val.ndim != len(pm["shape"]):
            raise ValueError(f"Rank mismatch on {{pm['name']!r}}: expected {{len(pm['shape'])}}, got {{val.ndim}}")
        for axis_i, sym in enumerate(pm["shape"]):
            sz = int(val.shape[axis_i])
            if sym.isdigit():
                if sz != int(sym):
                    raise ValueError(f"Static dim mismatch on {{pm['name']}}[{{axis_i}}]: {{sz}} != {{sym}}")
            elif sym in dims:
                if dims[sym] != sz:
                    raise ValueError(f"Dim {{sym!r}} mismatch: {{sz}} != {{dims[sym]}}")
            else:
                dims[sym] = sz
        if val.dtype not in _TORCH_TO_DTYPE:
            raise TypeError(f"Unsupported tensor dtype {{val.dtype}} on {{pm['name']!r}} (fail-closed)")
        dt_s, _ = _TORCH_TO_DTYPE[val.dtype]
        if pm["dtype"] == "i4x2" and dt_s == "u8":
            dt_s = "i4x2"
        in_dtypes[pm["name"]] = dt_s
    if not in_dtypes or dev is None:
        raise ValueError("Bundle call requires at least one tensor input")
    return dims, in_dtypes, dev


def select_variant({arg_names}, *, output_dtypes: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Return the manifest entry of the workload-dispatched variant (fail-closed if none match or ambiguous)."""
    arg_map = {{{", ".join(f"{p.name!r}: {p.name}" for p in base_prog.inputs)}}}
    dims, in_dtypes, _ = _infer_dims_and_dtypes(arg_map)
    matched: List[Dict[str, Any]] = []
    for vm in _VARIANTS:
        rule = vm["rule"]
        pdt = vm.get("param_dtypes") or {{}}
        if any(pdt.get(k, rule["dtype"]) != dt_s for k, dt_s in in_dtypes.items()):
            continue
        if output_dtypes is not None:
            if any(pdt.get(k) != dt_s for k, dt_s in output_dtypes.items()):
                continue
        if any(int(arg_map[k]) != int(v) for k, v in rule["mode_eq"].items()):
            continue
        ok = True
        for d, (lo, hi) in rule["dim_bounds"].items():
            dv = dims[d]
            if (lo is not None and dv < lo) or (hi is not None and dv > hi):
                ok = False
                break
        if ok:
            matched.append(vm)
    if not matched:
        raise RuntimeError(f"No matching variant in bundle for input dtypes={{in_dtypes}}, output_dtypes={{output_dtypes}}, dims={{dims}}")
    distinct_abis = {{vm.get("abi_signature_key", "") for vm in matched}}
    if len(distinct_abis) > 1:
        raise RuntimeError(
            f"Ambiguous bundle dispatch across multiple output ABIs {{sorted(distinct_abis)}}; pass explicit output_dtypes"
        )
    return matched[0]


def run_{base_prog.name}({arg_names}, *, prefer_native: bool = True, output_dtypes: Optional[Dict[str, str]] = None):
    """Execute `{base_prog.name}` using the verified multi-schedule bundle (zero-copy CPU ABI `.so` or PyTorch)."""
    arg_map = {{{", ".join(f"{p.name!r}: {p.name}" for p in base_prog.inputs)}}}
    dims, in_dtypes, dev = _infer_dims_and_dtypes(arg_map)
    for _adim, _aop, _aval in {repr([(c.dim, c.op, int(c.value)) for c in getattr(base_prog, "assumptions", ())])}:
        if _adim in dims:
            _dv = int(dims[_adim])
            if _aop == "mod" and (_dv % _aval) != 0:
                raise ValueError(f"Runtime assumption violated: {{_adim}} % {{_aval}} == 0 (got {{_adim}}={{_dv}})")
            if _aop == "ge" and _dv < _aval:
                raise ValueError(f"Runtime assumption violated: {{_adim}} >= {{_aval}} (got {{_adim}}={{_dv}})")
    vm = select_variant({arg_names}, output_dtypes=output_dtypes)
    pdt = vm.get("param_dtypes") or {{}}
    atomic_outs = set(vm.get("atomic_outputs") or [])

    use_native = (
        prefer_native
        and _LIB is not None
        and dev.type == "cpu"
        and not any(isinstance(arg_map[p["name"]], torch.Tensor) and arg_map[p["name"]].requires_grad for p in _INPUTS_META)
    )
    if use_native:
        keepalive = []
        ptrs: List[int] = []
        param_dt_codes: List[int] = []
        param_nbytes: List[int] = []
        for pm in _INPUTS_META:
            val = arg_map[pm["name"]]
            dt_s = in_dtypes[pm["name"]]
            param_dt_codes.append(_DTYPE_CODE[dt_s])
            if not pm["shape"]:
                cval = ct.c_int(int(val)) if pm["dtype"] == "i32" else ct.c_float(float(val))
                keepalive.append(cval)
                ptrs.append(ct.addressof(cval))
                param_nbytes.append(ct.sizeof(cval))
            else:
                t_c = val.contiguous()
                keepalive.append(t_c)
                ptrs.append(int(t_c.data_ptr()))
                param_nbytes.append(int(t_c.numel() * t_c.element_size()))
        outs: List[torch.Tensor] = []
        for pm in _OUTPUTS_META:
            shape = tuple(int(s) if s.isdigit() else dims[s] for s in pm["shape"])
            out_dt_s = pdt.get(pm["name"], pm["dtype"] if pm["dtype"] == "i32" else vm["dtype"])
            out_dt = _DTYPE_TO_TORCH[out_dt_s]
            ot = torch.zeros(shape, dtype=out_dt, device=dev) if pm["name"] in atomic_outs else torch.empty(shape, dtype=out_dt, device=dev)
            outs.append(ot)
            ptrs.append(int(ot.data_ptr()))
            param_dt_codes.append(_DTYPE_CODE[out_dt_s])
            param_nbytes.append(int(ot.numel() * ot.element_size()))
        for d in _DIMS:
            cd = ct.c_int(int(dims[d]))
            keepalive.append(cd)
            ptrs.append(ct.addressof(cd))
        dt_arr = (ct.c_int * len(param_dt_codes))(*param_dt_codes)
        nb_arr = (ct.c_size_t * len(param_nbytes))(*param_nbytes)
        arr = (ct.c_void_p * len(ptrs))(*[ct.c_void_p(p) for p in ptrs])
        rc = _LIB.bean_dispatch_abi_{base_prog.name}(dt_arr, ct.c_int(len(param_dt_codes)), nb_arr, arr)
        if rc != 0:
            raise RuntimeError(f"Native ABI bundle dispatch failed (rc={{rc}}) for variant {{vm['variant_id']!r}}")
        return outs[0] if len(outs) == 1 else tuple(outs)

    res = _torch_fallback_{base_prog.name}({arg_names})
    if isinstance(res, tuple):
        casted = []
        for pm, r in zip(_OUTPUTS_META, res):
            out_dt_s = pdt.get(pm["name"], pm["dtype"] if pm["dtype"] == "i32" else vm["dtype"])
            casted.append(r.to(_DTYPE_TO_TORCH[out_dt_s]) if r.is_floating_point() else r)
        return tuple(casted)
    pm0 = _OUTPUTS_META[0]
    out_dt_s = pdt.get(pm0["name"], pm0["dtype"] if pm0["dtype"] == "i32" else vm["dtype"])
    return res.to(_DTYPE_TO_TORCH[out_dt_s]) if res.is_floating_point() else res
'''
    py_path = out_root / f"{base_prog.name}_torch_bundle.py"
    py_path.write_text(src, encoding="utf-8")
    return py_path


# ============================================================================
# 7. Convenience Multi-Dtype / Multi-Mode Archive Builder (CLI & API)
# ============================================================================

def build_default_pareto_archive(
    prog: BeanProgram,
    *,
    target: str = "cpu",
    dtypes: Sequence[str] = ("f32", "f16", "bf16"),
    mode_specs: Optional[Sequence[Dict[str, int]]] = None,
    dtype_map: Optional[Dict[str, str]] = None,
    dtype_maps: Optional[Dict[str, Dict[str, str]]] = None,
    original_genome: Optional[Tuple[int, ...]] = None,
) -> ParetoArchive:
    """Build a total, workload-routed `ParetoArchive` over `dtypes`, optional per-parameter
    `dtype_map` / `dtype_maps` overrides, and optional compile-time `mode_specs`."""
    variants: List[ParetoVariant] = []
    for dt in dtypes:
        eff_dmap = dict(dtype_map or {})
        if dtype_maps and dt in dtype_maps:
            eff_dmap.update(dtype_maps[dt])
        if mode_specs:
            for ms in mode_specs:
                m_tag = "_".join(f"{k}{v}" for k, v in sorted(ms.items()))
                vid = f"{dt}_{m_tag}" if m_tag else f"{dt}_default"
                variants.append(build_pareto_variant(
                    prog, variant_id=vid, target=target, dtype=dt,
                    dtype_map=eff_dmap,
                    mode_consts=ms,
                    rule=WorkloadRule(dtype=dt, mode_eq=dict(ms), is_default=False, param_dtypes=dict(eff_dmap)),
                ))
        variants.append(build_pareto_variant(
            prog, variant_id=f"{dt}_default", target=target, dtype=dt,
            dtype_map=eff_dmap,
            mode_consts={},
            rule=WorkloadRule(dtype=dt, is_default=True, param_dtypes=dict(eff_dmap)),
        ))
    return ParetoArchive(
        base_program=prog,
        target=target,
        variants=variants,
        original_genome=original_genome,
    )


# ============================================================================
# 8. P3-11: Zero-Python-Overhead C++ `TORCH_LIBRARY` & Pure C ABI Exporter
# ============================================================================

_PYTORCH_CPP20_MIN_VERSION: Tuple[int, int] = (2, 13)


@dataclass(frozen=True)
class CppStandardSelection:
    """Resolved C++ language standard for exported PyTorch / CUDA extensions."""

    standard: str                  # "c++17" | "c++20"
    numeric: int                   # 17 | 20
    source: str                    # "explicit_arg" | "env_override" | "torch_header_probe" | "torch_version" | "default"
    reason: str
    torch_version: Optional[str] = None
    torch_header_path: Optional[str] = None
    compiler_warnings: Tuple[str, ...] = ()


def _normalize_cpp_std_token(raw: str) -> str:
    tok = (raw or "auto").strip().lower()
    if tok in ("auto", ""):
        return "auto"
    if tok in ("c++17", "17", "cxx17", "gnu++17"):
        return "c++17"
    if tok in ("c++20", "20", "cxx20", "gnu++20"):
        return "c++20"
    raise BeanCompileError(
        f"Unsupported C++ standard {raw!r} for export_cpp_torch_extension; "
        "expected 'auto', 'c++17' (or '17'), or 'c++20' (or '20')."
    )


def _parse_torch_major_minor(version_str: Optional[str]) -> Optional[Tuple[int, int]]:
    if not version_str:
        return None
    m = re.match(r"^\s*(\d+)\.(\d+)", str(version_str))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def _probe_aten_header_cpp_std(include_dir: Optional[Union[str, Path]]) -> Tuple[Optional[str], Optional[str]]:
    """Inspect `ATen/ATen.h` (and `c10/macros/Macros.h`) for C++20/C++17 preprocessor guards."""
    if include_dir is None:
        return None, None
    inc = Path(include_dir)
    for rel in ("ATen/ATen.h", "c10/macros/Macros.h"):
        hdr = inc / rel
        if not hdr.is_file():
            continue
        try:
            head = hdr.read_text(encoding="utf-8", errors="replace")[:4096]
        except OSError:
            continue
        if re.search(r"(?:__cplusplus|_MSVC_LANG)\s*<\s*202002L|C\+\+20\s+or\s+later", head):
            return "c++20", str(hdr)
        if re.search(r"(?:__cplusplus|_MSVC_LANG)\s*<\s*201703L|C\+\+17\s+or\s+later", head):
            return "c++17", str(hdr)
    return None, None


def _detect_installed_torch_info() -> Tuple[Optional[str], Optional[Path]]:
    """Discover installed PyTorch version and include directory without requiring torch."""
    ver: Optional[str] = None
    inc: Optional[Path] = None
    try:
        import torch  # type: ignore

        ver = str(getattr(torch, "__version__", "")) or None
        cand_inc = Path(torch.__file__).resolve().parent / "include"
        if cand_inc.is_dir():
            inc = cand_inc
        else:
            try:
                from torch.utils.cpp_extension import include_paths  # type: ignore

                for p in include_paths():
                    pp = Path(p)
                    if (pp / "ATen" / "ATen.h").is_file():
                        inc = pp
                        break
            except Exception:
                pass
    except Exception:
        try:
            ver = importlib.metadata.version("torch")
        except Exception:
            ver = None
    return ver, inc


def _check_cpp20_compiler_warnings() -> Tuple[str, ...]:
    warnings: List[str] = []
    gxx = shutil.which("g++")
    if gxx:
        try:
            pr = subprocess.run([gxx, "-dumpfullversion", "-dumpversion"], capture_output=True, text=True, timeout=5)
            m = re.match(r"^\s*(\d+)", pr.stdout.strip())
            if m and int(m.group(1)) < 10:
                warnings.append(
                    f"Detected g++ {pr.stdout.strip()} (< 10) which lacks full -std=c++20 support; "
                    "upgrade GCC to >= 11 or override with cpp_std='c++17' / BEAN_TORCH_CPP_STANDARD=c++17."
                )
        except Exception:
            pass
    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            pr = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=5)
            m = re.search(r"release\s+(\d+)\.(\d+)", pr.stdout)
            if m and int(m.group(1)) < 12:
                warnings.append(
                    f"Detected nvcc CUDA {m.group(1)}.{m.group(2)} (< 12.0) which may not support -std=c++20; "
                    "upgrade CUDA toolkit to >= 12.0 or override with cpp_std='c++17' / BEAN_TORCH_CPP_STANDARD=c++17."
                )
        except Exception:
            pass
    return tuple(warnings)


def resolve_torch_cpp_standard(
    cpp_std: str = "auto",
    *,
    torch_version: Optional[str] = None,
    torch_include_dir: Optional[Union[str, Path]] = None,
    check_compilers: bool = True,
) -> CppStandardSelection:
    """Select C++17 or C++20 for PyTorch `TORCH_LIBRARY` / CUDA extensions.

    Precedence:
      1. Explicit `cpp_std` argument (`"c++17"` / `"c++20"` / `"17"` / `"20"`),
      2. `BEAN_TORCH_CPP_STANDARD` environment variable,
      3. Direct probe of PyTorch `ATen/ATen.h` preprocessor guard (`202002L` vs `201703L`),
      4. PyTorch version heuristic (`>= 2.13` -> C++20; older -> C++17),
      5. Default `"c++17"` when PyTorch is absent.
    """
    norm = _normalize_cpp_std_token(cpp_std)
    env_raw = os.environ.get("BEAN_TORCH_CPP_STANDARD", "").strip()

    det_ver = torch_version
    det_inc: Optional[Path] = Path(torch_include_dir) if torch_include_dir is not None else None
    if det_ver is None and det_inc is None:
        det_ver, det_inc = _detect_installed_torch_info()

    def _finish(std: str, source: str, reason: str, hdr: Optional[str] = None) -> CppStandardSelection:
        num = 20 if std == "c++20" else 17
        warns = _check_cpp20_compiler_warnings() if (check_compilers and num >= 20) else ()
        return CppStandardSelection(
            standard=std,
            numeric=num,
            source=source,
            reason=reason,
            torch_version=det_ver,
            torch_header_path=hdr,
            compiler_warnings=warns,
        )

    if norm != "auto":
        return _finish(norm, "explicit_arg", f"Explicit cpp_std={cpp_std!r} override requested by caller.")

    if env_raw:
        env_norm = _normalize_cpp_std_token(env_raw)
        if env_norm != "auto":
            return _finish(
                env_norm,
                "env_override",
                f"Selected from BEAN_TORCH_CPP_STANDARD={env_raw!r} environment override.",
            )

    # Probe headers when an include directory is available (explicitly or discovered locally)
    if det_inc is not None:
        hdr_std, hdr_path = _probe_aten_header_cpp_std(det_inc)
        if hdr_std is not None:
            return _finish(
                hdr_std,
                "torch_header_probe",
                f"Detected {hdr_std.upper()} requirement directly from PyTorch header {hdr_path}.",
                hdr=hdr_path,
            )

    parsed_ver = _parse_torch_major_minor(det_ver)
    if parsed_ver is not None:
        if parsed_ver >= _PYTORCH_CPP20_MIN_VERSION:
            return _finish(
                "c++20",
                "torch_version",
                f"PyTorch {det_ver} >= {_PYTORCH_CPP20_MIN_VERSION[0]}.{_PYTORCH_CPP20_MIN_VERSION[1]} requires C++20 for ATen.h.",
            )
        return _finish(
            "c++17",
            "torch_version",
            f"PyTorch {det_ver} < {_PYTORCH_CPP20_MIN_VERSION[0]}.{_PYTORCH_CPP20_MIN_VERSION[1]}; using C++17 for broad compatibility.",
        )

    return _finish(
        "c++17",
        "default",
        "PyTorch not detected in current environment; defaulting to C++17 (setup.py/CMakeLists.txt also auto-detect at build time).",
    )


@dataclass
class CppTorchExtensionArtifact:
    """Self-contained C++ / CUDA source tree with pure C ABI + `TORCH_LIBRARY` (CUDA + Meta)."""

    output_dir: Path
    bundle_name: str
    header_path: Path
    cuda_source_path: Path
    setup_py_path: Path
    cmake_path: Path
    manifest_path: Path
    c_dispatch_symbol: str
    torch_namespace: str
    variant_ids: Tuple[str, ...]
    has_hybrid_plan: bool = False
    cpp_standard: str = "c++17"
    cpp_standard_source: str = "default"
    cpp_standard_reason: str = ""
    cpp_standard_warnings: Tuple[str, ...] = ()


def _torch_schema_dtype_comment(dt: str) -> str:
    return {
        "f32": "at::kFloat",
        "f16": "at::kHalf",
        "bf16": "at::kBFloat16",
        "f8e4m3": "at::kFloat8_e4m3fn",
        "f8e5m2": "at::kFloat8_e5m2",
        "i8": "at::kChar",
        "u8": "at::kByte",
        "i4x2": "at::kByte",
        "f4e2m1x2": "at::kByte",
        "i32": "at::kInt",
        "u32": "at::kUInt32",
    }.get(dt, "at::kFloat")


def _emit_cpp_bucket_selector_body(ordered: Sequence[ParetoVariant]) -> List[str]:
    """Emit compiled C++ `if / else if` WorkloadRule shape-bucket dispatch decision tree."""
    lines: List[str] = []
    for idx, v in enumerate(ordered):
        kw = "if" if idx == 0 else "else if"
        cond = v.rule.to_c_cond()
        lines.append(f"  {kw} ({cond}) {{")
        lines.append(f"    return {idx}; // {v.variant_id}")
        lines.append("  }")
    lines.append("  return -1;")
    return lines


def export_cpp_torch_extension(
    bundle: ParetoArchive,
    output_dir: Union[str, Path],
    *,
    bundle_name: Optional[str] = None,
    require_strict: bool = False,
    required_dtypes: Optional[Sequence[str]] = None,
    hybrid_plan: Optional[Any] = None,
    hybrid_emit: Optional[Any] = None,
    cpp_std: str = "auto",
    torch_version: Optional[str] = None,
    torch_include_dir: Optional[Union[str, Path]] = None,
) -> CppTorchExtensionArtifact:
    """Export a self-contained C++17/C++20 + CUDA extension (`bean_ext.cu`, `bean_abi.h`,
    `setup.py`, `CMakeLists.txt`) exposing:

      1. Pure C ABI entrypoints (`extern "C" int bean_<bundle>_dispatch(...)`) usable
         from PyTorch AOTInductor / C++ inference engines with zero Python dependency.
      2. Native `TORCH_LIBRARY(bean_<bundle>, m)` + `TORCH_LIBRARY_IMPL(..., CUDA, m)`
         + `TORCH_LIBRARY_IMPL(..., Meta, m)` registrations for `torch.compile(fullgraph=True)`
         and CUDA Graphs with zero Python dispatch overhead.
      3. Compiled C++ `WorkloadRule` `if / else if` shape-bucket dispatch + one-time
         per-device `cudaFuncSetAttribute` dynamic SMEM initialisation.
      4. Optional `MegaHybridExecutionPlan` (`P3-10`) bundling inside the same extension.
      5. Automatic C++ standard selection (`c++17` vs `c++20`) matching installed PyTorch
         headers (`ATen/ATen.h`) and version (with explicit `cpp_std` & `BEAN_TORCH_CPP_STANDARD`
         overrides applied consistently across `setup.py`, `CMakeLists.txt`, `nvcc`, and host CXX).
    """
    std_sel = resolve_torch_cpp_standard(
        cpp_std=cpp_std,
        torch_version=torch_version,
        torch_include_dir=torch_include_dir,
    )
    ok_tot, tot_err = bundle.verify_dispatch_totality(required_dtypes=required_dtypes)
    if not ok_tot:
        raise BeanCompileError(f"C++ Torch extension dispatch totality check failed: {tot_err}")
    if require_strict:
        ok_fresh, fresh_err = bundle.check_strict_certificates_fresh()
        if not ok_fresh:
            raise BeanCompileError(f"Fail-closed strict C++ Torch extension export: {fresh_err}")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ordered = bundle.ordered_variants()
    base_prog = bundle.base_program
    base_tp = typecheck_program(base_prog)
    dim_args = base_tp.dims
    bname = _sanitize_ident(bundle_name or base_prog.name)
    op_name = _sanitize_ident(base_prog.name)
    torch_ns = f"bean_{bname}"
    c_dispatch_sym = f"bean_{bname}_dispatch"
    c_select_sym = f"bean_{bname}_select_variant"
    c_abi_dispatch_sym = f"bean_{bname}_dispatch_abi"
    has_hybrid = (hybrid_plan is not None) or (hybrid_emit is not None)
    if hybrid_plan is not None and hybrid_emit is None:
        raise BeanCompileError(
            "export_cpp_torch_extension requires `hybrid_emit` (from emit_mega_hybrid_cuda) "
            "whenever `hybrid_plan` is supplied; refusing to emit a no-op hybrid launcher stub."
        )
    if hybrid_plan is None and hybrid_emit is not None:
        hybrid_plan = getattr(hybrid_emit, "plan", None)

    # ---- 1. Pure C/C++17 Header `bean_abi.h` (ZERO Python/Torch dependency; g++ -std=c++17 clean!) ----
    sel_sig_params = _c_select_sig_params(base_prog, dim_args)
    sel_call_args = ["dtype_code"] + [
        p.name for p in base_prog.inputs if not p.shape and p.dtype == "i32"
    ] + list(dim_args)
    void_params = _c_void_sig_params(base_prog, dim_args) + ["void* stream_ptr"]

    abi_lines: List[str] = [
        "#pragma once",
        f"// Auto-generated Bean v0.5 C++17 / Pure C ABI Header for bundle '{bname}'",
        "// Zero Python or libtorch dependency — directly consumable by AOTInductor & C++ engines.",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "#ifdef __cplusplus",
        "extern \"C\" {",
        "#endif",
        "",
        f"#define BEAN_{bname.upper()}_NUM_VARIANTS {len(ordered)}",
    ]
    if has_hybrid and hybrid_plan is not None:
        arena_b = int(getattr(hybrid_plan, "total_arena_bytes", 0))
        align_b = int(getattr(hybrid_plan, "alignment_bytes", 256))
        abi_lines.extend([
            f"#define BEAN_{bname.upper()}_HAS_HYBRID_PLAN 1",
            f"#define BEAN_{bname.upper()}_HYBRID_ARENA_BYTES {arena_b}ULL",
            f"#define BEAN_{bname.upper()}_HYBRID_ALIGN_BYTES {align_b}ULL",
        ])
    else:
        abi_lines.append(f"#define BEAN_{bname.upper()}_HAS_HYBRID_PLAN 0")

    abi_lines.extend([
        "",
        f"static inline int {c_select_sym}({', '.join(sel_sig_params)}) {{",
        *_emit_cpp_bucket_selector_body(ordered),
        "}",
        "",
        f"int {c_dispatch_sym}(",
        "    " + ",\n    ".join(void_params) + ");",
        "",
        f"int {c_abi_dispatch_sym}(",
        "    const int* param_dtypes,",
        "    int num_params,",
        "    const size_t* param_nbytes,",
        "    void** args,",
        "    const int* dims,",
        "    int num_dims,",
        "    void* stream_ptr);",
    ])

    if has_hybrid:
        h_name = _sanitize_ident(getattr(hybrid_plan, "graph_name", f"{bname}_hybrid"))
        abi_lines.extend([
            "",
            f"// Hybrid MegaGraph ({h_name}) CUDA-Graph capture & replay entrypoint",
            f"int bean_{bname}_hybrid_capture_and_launch(",
            "    void* arena_ptr,",
            "    size_t arena_bytes,",
            "    void** io_ptrs,",
            "    int num_io,",
            "    const int* dims,",
            "    int num_dims,",
            "    void* stream_ptr);",
        ])

    abi_lines.extend([
        "",
        "#ifdef __cplusplus",
        "} // extern \"C\"",
        "#endif",
        "",
    ])
    header_path = out_root / "bean_abi.h"
    header_path.write_text("\n".join(abi_lines), encoding="utf-8")

    # ---- 2. Emitted `bean_ext.cu` (C++17 + CUDA kernels + one-time SMEM init + TORCH_LIBRARY CUDA & Meta) ----
    cuh_embedded = ""
    if bundle.target in ("cuda", "rocm"):
        cuh_tmp = out_root / f"{bname}_kernels.cuh"
        export_cuh_bundle(
            bundle, cuh_tmp, require_strict=require_strict, required_dtypes=required_dtypes
        )
        cuh_embedded = f'#include "{cuh_tmp.name}"'
    else:
        # Emit compiled CPU kernels + ABI dispatcher header so CPU target has zero no-op stubs
        cpu_hpp_tmp = out_root / f"{bname}_kernels.hpp"
        all_params_cpu = base_prog.all_params()
        param_order_cpu = [p.name for p in all_params_cpu]
        cpu_hdr_helpers = max((_extract_cpu_kernel_body(v.emitted_code)[0].strip() for v in ordered), key=len)
        cpu_lines: List[str] = [
            "#pragma once",
            "#include <cstddef>",
            "#include <cstdint>",
            cpu_hdr_helpers,
            "",
            _BEAN_DTYPE_ITEMSIZE_CPP,
            "",
        ]
        for v in ordered:
            _, fn_def = _extract_cpu_kernel_body(v.emitted_code)
            cpu_lines.append(fn_def.strip())
            cpu_lines.append("")
        sel_abi_sig_cpu = ", ".join(_c_select_abi_sig_params(base_prog, dim_args))
        cpu_lines.append(f"static inline int bean_select_abi_{base_prog.name}({sel_abi_sig_cpu}) {{")
        cpu_lines.extend(_emit_abi_selector_body(ordered, param_order_cpu))
        cpu_lines.append("}")
        cpu_lines.append("")
        cpu_lines.append(f"static inline int bean_dispatch_variant_{base_prog.name}(int vid, void** args) {{")
        cpu_lines.append("  switch (vid) {")
        for idx, v in enumerate(ordered):
            sym_cpu = f"bean_{base_prog.name}__{v.variant_id}_dispatch"
            cpu_lines.append(f"    case {idx}: {sym_cpu}(args); return 0;")
        cpu_lines.append("    default: return -1;")
        cpu_lines.append("  }")
        cpu_lines.append("}")
        cpu_lines.append("")
        abi_disp_params_cpu = [
            "const int* param_dtypes",
            "int n_params",
            "const size_t* param_nbytes",
            "void* const* args",
        ] + [f"int {d}" for d in dim_args]
        cpu_lines.append(
            f"static inline int bean_dispatch_abi_{base_prog.name}("
            + ", ".join(abi_disp_params_cpu)
            + ") {"
        )
        cpu_lines.append(f"  if (!param_dtypes || !param_nbytes || !args || n_params != {len(all_params_cpu)}) return -2;")
        for d in dim_args:
            cpu_lines.append(f"  if ({d} < 0) return -2;")
        cpu_lines.extend(_emit_bundle_assume_checks(base_prog, dim_args))
        for k, p in enumerate(all_params_cpu):
            if not p.shape and p.dtype == "i32":
                cpu_lines.append(f"  if (args[{k}] == nullptr) return -2;")
                cpu_lines.append(f"  int {p.name} = *reinterpret_cast<const int*>(args[{k}]);")
        abi_sel_call_cpu = ["param_dtypes", "n_params"] + [
            p.name for p in base_prog.inputs if not p.shape and p.dtype == "i32"
        ] + list(dim_args)
        cpu_lines.append(f"  int __vid = bean_select_abi_{base_prog.name}({', '.join(abi_sel_call_cpu)});")
        cpu_lines.append("  if (__vid < 0) return __vid;")
        cpu_lines.extend(_emit_buffer_size_checks(all_params_cpu))
        cpu_lines.append(f"  std::vector<void*> __full_args({len(all_params_cpu) + len(dim_args)});")
        cpu_lines.append(f"  for (int __k = 0; __k < {len(all_params_cpu)}; ++__k) __full_args[__k] = args[__k];")
        for di, d in enumerate(dim_args):
            cpu_lines.append(f"  int __dim_{di} = {d}; __full_args[{len(all_params_cpu) + di}] = &__dim_{di};")
        cpu_lines.append(f"  return bean_dispatch_variant_{base_prog.name}(__vid, __full_args.data());")
        cpu_lines.append("}")
        cpu_hpp_tmp.write_text("\n".join(cpu_lines), encoding="utf-8")
        cuh_embedded = f'#include "{cpu_hpp_tmp.name}"'

    ext_lines: List[str] = [
        f"// Auto-generated Bean v0.5 C++17 / CUDA Extension for '{bname}'",
        '#include "bean_abi.h"',
        "#include <atomic>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cstring>",
        "#include <mutex>",
        "#include <vector>",
        "",
    ]

    # Include `<bname>_hybrid.cuh` BEFORE `<bname>_kernels.cuh` so the superset
    # `BEAN_CUDA_DEVICE_HELPERS_DEFINED` preamble is defined once without redefinitions.
    if has_hybrid and hybrid_emit is not None:
        h_cu_name = f"{bname}_hybrid.cuh"
        (out_root / h_cu_name).write_text(str(getattr(hybrid_emit, "combined_cu_source", "")), encoding="utf-8")
        ext_lines.append(f'#include "{h_cu_name}"')
        ext_lines.append("")

    ext_lines.extend([
        cuh_embedded,
        "",
    ])

    # Per-device one-time dynamic SMEM attribute initialisation cache
    ext_lines.extend([
        "namespace {",
        "constexpr int kBeanMaxDevices = 64;",
        f"static std::atomic<bool> g_smem_init_{bname}[kBeanMaxDevices][BEAN_{bname.upper()}_NUM_VARIANTS];",
        "} // namespace",
        "",
        "extern \"C\" int " + c_dispatch_sym + "(",
        "    " + ",\n    ".join(void_params) + ") {",
        *_emit_bundle_assume_checks(base_prog, dim_args),
        f"  const int __vid = {c_select_sym}({', '.join(sel_call_args)});",
        "  if (__vid < 0) return __vid;",
    ])

    if bundle.target == "cuda":
        ext_lines.extend([
            "  cudaStream_t __stream = reinterpret_cast<cudaStream_t>(stream_ptr);",
            "  int __dev = 0;",
            "  cudaError_t __ce = cudaGetDevice(&__dev);",
            "  if (__ce != cudaSuccess) return (int)__ce;",
            "  switch (__vid) {",
        ])
        for idx, v in enumerate(ordered):
            km = v.kernel_module
            sym = f"bean_{base_prog.name}__{v.variant_id}"
            gx, gy, gz = km.launch.grid_expr
            bx, by, bz = km.launch.block_dims
            smem = int(km.launch.dynamic_smem_bytes)
            v_pdt = v.specialized.dtype_map
            call_args: List[str] = []
            for p in base_prog.inputs:
                if not p.shape or p.dtype == "i32":
                    call_args.append(p.name)
                else:
                    ct_ty = _c_param_type_for_variant(p, v.dtype, v_pdt)
                    call_args.append(f"reinterpret_cast<const {ct_ty}*>({p.name})")
            for p in base_prog.outputs:
                if p.dtype == "i32":
                    call_args.append(f"reinterpret_cast<int*>({p.name})")
                else:
                    ct_ty = _c_param_type_for_variant(p, v.dtype, v_pdt)
                    call_args.append(f"reinterpret_cast<{ct_ty}*>({p.name})")
            call_args.extend(dim_args)
            ext_lines.extend([
                f"    case {idx}: {{ // {v.variant_id}",
                f"      dim3 __grid((unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}));",
                f"      dim3 __block({bx}u, {by}u, {bz}u);",
            ])
            if smem > 49152:
                ext_lines.extend([
                    f"      if (__dev >= 0 && __dev < kBeanMaxDevices && !g_smem_init_{bname}[__dev][{idx}].load(std::memory_order_acquire)) {{",
                    f"        __ce = cudaFuncSetAttribute((const void*){sym}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)({smem}u));",
                    "        if (__ce != cudaSuccess) return (int)__ce;",
                    f"        g_smem_init_{bname}[__dev][{idx}].store(true, std::memory_order_release);",
                    "      }",
                ])
            ext_lines.extend([
                "      if (__grid.x == 0u || __grid.y == 0u || __grid.z == 0u) return 0;",
                f"      {sym}<<<__grid, __block, {smem}u, __stream>>>({', '.join(call_args)});",
                "      __ce = cudaGetLastError();",
                "      return (int)__ce;",
                "    }",
            ])
        ext_lines.extend([
            "    default: return -1;",
            "  }",
        ])
    else:
        # CPU target: pack arguments and forward directly to compiled CPU variant kernels
        all_params_cpu = base_prog.all_params()
        ext_lines.append("  (void)stream_ptr;")
        ext_lines.append(f"  void* __cpu_args[{len(all_params_cpu) + len(dim_args)}];")
        for k, p in enumerate(all_params_cpu):
            if not p.shape:
                ext_lines.append(f"  __cpu_args[{k}] = const_cast<void*>(reinterpret_cast<const void*>(&{p.name}));")
            else:
                ext_lines.append(f"  __cpu_args[{k}] = const_cast<void*>({p.name});")
        for di, d in enumerate(dim_args):
            ext_lines.append(f"  __cpu_args[{len(all_params_cpu) + di}] = const_cast<void*>(reinterpret_cast<const void*>(&{d}));")
        ext_lines.append(f"  return bean_dispatch_variant_{base_prog.name}(__vid, __cpu_args);")
    ext_lines.append("}")
    ext_lines.append("")

    # C ABI generic dispatcher forwarding directly to bean_dispatch_abi_<name>
    dim_fwd_args = [f"dims[{di}]" for di in range(len(dim_args))]
    ext_lines.extend([
        f"extern \"C\" int {c_abi_dispatch_sym}(",
        "    const int* param_dtypes,",
        "    int num_params,",
        "    const size_t* param_nbytes,",
        "    void** args,",
        "    const int* dims,",
        "    int num_dims,",
        "    void* stream_ptr) {",
        "  if (!param_dtypes || !param_nbytes || !args || num_params <= 0) return -4;",
        f"  if ((!dims && num_dims > 0) || num_dims != {len(dim_args)}) return -4;",
    ])
    if bundle.target == "cuda":
        fwd_parts = ["param_dtypes", "num_params", "param_nbytes", "args"] + dim_fwd_args + [
            "reinterpret_cast<cudaStream_t>(stream_ptr)"
        ]
        ext_lines.append(f"  return bean_dispatch_abi_{base_prog.name}({', '.join(fwd_parts)});")
    elif bundle.target == "rocm":
        fwd_parts = ["param_dtypes", "num_params", "param_nbytes", "args"] + dim_fwd_args + [
            "reinterpret_cast<hipStream_t>(stream_ptr)"
        ]
        ext_lines.append(f"  return bean_dispatch_abi_{base_prog.name}({', '.join(fwd_parts)});")
    else:
        fwd_parts = ["param_dtypes", "num_params", "param_nbytes", "args"] + dim_fwd_args
        ext_lines.append("  (void)stream_ptr;")
        ext_lines.append(f"  return bean_dispatch_abi_{base_prog.name}({', '.join(fwd_parts)});")
    ext_lines.append("}")
    ext_lines.append("")

    if has_hybrid and hybrid_emit is not None:
        h_graph_name = str(getattr(hybrid_emit, "graph_name", getattr(hybrid_plan, "graph_name", f"{bname}_hybrid")))
        h_caller_bufs = tuple(getattr(hybrid_emit, "caller_buffers", ()))
        h_dim_args = tuple(getattr(hybrid_emit, "dim_args", ()))
        h_has_cublaslt = bool(getattr(hybrid_emit, "has_cublaslt", False))
        h_has_cusparselt = bool(getattr(hybrid_emit, "has_cusparselt", False))
        if h_has_cublaslt:
            ext_lines.extend([
                f"static int bean_{bname}_get_cublaslt_handle(cublasLtHandle_t* out_handle) {{",
                "  static std::once_flag init_flag;",
                "  static cublasLtHandle_t g_handle = nullptr;",
                "  static cublasStatus_t g_init_st = CUBLAS_STATUS_SUCCESS;",
                "  std::call_once(init_flag, []() { g_init_st = cublasLtCreate(&g_handle); });",
                "  if (g_init_st != CUBLAS_STATUS_SUCCESS || g_handle == nullptr) return -200 - static_cast<int>(g_init_st);",
                "  *out_handle = g_handle;",
                "  return 0;",
                "}",
                "",
            ])
        if h_has_cusparselt:
            ext_lines.extend([
                f"static int bean_{bname}_get_cusparselt_handle(cusparseLtHandle_t* out_handle) {{",
                "  static std::once_flag init_flag;",
                "  static cusparseLtHandle_t g_sp_handle{};",
                "  static cusparseStatus_t g_sp_init_st = CUSPARSE_STATUS_SUCCESS;",
                "  std::call_once(init_flag, []() { g_sp_init_st = cusparseLtInit(&g_sp_handle); });",
                "  if (g_sp_init_st != CUSPARSE_STATUS_SUCCESS) return -300 - static_cast<int>(g_sp_init_st);",
                "  *out_handle = g_sp_handle;",
                "  return 0;",
                "}",
                "",
            ])
        ext_lines.extend([
            f"extern \"C\" int bean_{bname}_hybrid_capture_and_launch(",
            "    void* arena_ptr,",
            "    size_t arena_bytes,",
            "    void** io_ptrs,",
            "    int num_io,",
            "    const int* dims,",
            "    int num_dims,",
            "    void* stream_ptr) {",
            f"  if (!arena_ptr && BEAN_{bname.upper()}_HYBRID_ARENA_BYTES > 0ULL) return -4;",
            f"  if ((uintptr_t)arena_ptr % BEAN_{bname.upper()}_HYBRID_ALIGN_BYTES != 0ULL) return -5;",
            f"  if (arena_bytes < (size_t)BEAN_{bname.upper()}_HYBRID_ARENA_BYTES) return -4;",
            f"  if ((!io_ptrs && num_io > 0) || num_io != {len(h_caller_bufs)}) return -4;",
            f"  if ((!dims && num_dims > 0) || num_dims != {len(h_dim_args)}) return -4;",
        ])
        if h_has_cublaslt:
            ext_lines.extend([
                "  cublasLtHandle_t __lt_handle = nullptr;",
                f"  int __lt_rc = bean_{bname}_get_cublaslt_handle(&__lt_handle);",
                "  if (__lt_rc != 0) return __lt_rc;",
            ])
        if h_has_cusparselt:
            ext_lines.extend([
                "  cusparseLtHandle_t __sp_handle{};",
                f"  int __sp_rc = bean_{bname}_get_cusparselt_handle(&__sp_handle);",
                "  if (__sp_rc != 0) return __sp_rc;",
            ])
        h_call_args: List[str] = []
        for idx_io, (_bn, c_dt, is_ro, is_ptr_arr) in enumerate(h_caller_bufs):
            if is_ptr_arr:
                cast_t = f"const {c_dt}* const*" if is_ro else f"{c_dt}* const*"
            else:
                cast_t = f"const {c_dt}*" if is_ro else f"{c_dt}*"
            h_call_args.append(f"reinterpret_cast<{cast_t}>(io_ptrs[{idx_io}])")
        h_call_args.extend(["arena_ptr", "arena_bytes"])
        for di in range(len(h_dim_args)):
            h_call_args.append(f"dims[{di}]")
        if h_has_cublaslt:
            h_call_args.append("__lt_handle")
        if h_has_cusparselt:
            h_call_args.append("__sp_handle")
        h_call_args.extend([
            "nullptr",
            "nullptr",
            "nullptr",
            "0",
            "0",
            "reinterpret_cast<cudaStream_t>(stream_ptr)",
        ])
        ext_lines.extend([
            f"  return {h_graph_name}_capture_and_launch(",
            "      " + ",\n      ".join(h_call_args) + ");",
            "}",
            "",
        ])

    # ---- Native PyTorch `TORCH_LIBRARY` + `CUDA` + `Meta` Registration (Zero Python Dispatch Overhead!) ----
    schema_in_parts: List[str] = []
    cpp_in_parts: List[str] = []
    for p in base_prog.inputs:
        if not p.shape:
            if p.dtype == "i32":
                schema_in_parts.append(f"int {p.name}")
                cpp_in_parts.append(f"int64_t {p.name}")
            else:
                schema_in_parts.append(f"float {p.name}")
                cpp_in_parts.append(f"double {p.name}")
        else:
            schema_in_parts.append(f"Tensor {p.name}")
            cpp_in_parts.append(f"const at::Tensor& {p.name}")

    n_outs = len(base_prog.outputs)
    if n_outs == 1:
        schema_ret = "Tensor"
        cpp_ret = "at::Tensor"
    else:
        schema_ret = "(" + ", ".join(["Tensor"] * n_outs) + ")"
        cpp_ret = "std::tuple<" + ", ".join(["at::Tensor"] * n_outs) + ">"

    # Derive dim extraction expressions from input tensors
    dim_src_map: Dict[str, Tuple[str, int]] = {}
    first_tensor_in = next((p.name for p in base_prog.inputs if p.shape), "")
    for p in base_prog.inputs:
        if p.shape:
            for ax, d in enumerate(p.shape):
                if not d.isdigit() and d not in dim_src_map:
                    dim_src_map[d] = (p.name, ax)

    def _emit_dim_extract(use_symint: bool) -> List[str]:
        dl: List[str] = []
        for d in dim_args:
            if d in dim_src_map:
                tn, ax = dim_src_map[d]
                if use_symint:
                    dl.append(f"  auto {d} = {tn}.sym_size({ax});")
                else:
                    dl.append(f"  const int {d} = static_cast<int>({tn}.size({ax}));")
            else:
                dl.append(f"  const int64_t {d} = 1;" if use_symint else f"  const int {d} = 1;")
        return dl

    def _emit_out_scalar_type_helper() -> List[str]:
        hl: List[str] = [
            f"static inline at::ScalarType bean_{bname}_out_scalar_type(int vid, int out_idx, at::ScalarType default_st) {{",
            "  switch (vid) {",
        ]
        for idx, v in enumerate(ordered):
            v_pdt = v.specialized.dtype_map
            hl.append(f"    case {idx}: {{ // {v.variant_id}")
            hl.append("      switch (out_idx) {")
            for oi, p in enumerate(base_prog.outputs):
                dt_s = v_pdt.get(p.name, p.dtype)
                hl.append(f"        case {oi}: return {_torch_schema_dtype_comment(dt_s)};")
            hl.append("        default: return default_st;")
            hl.append("      }")
            hl.append("    }")
        hl.extend([
            "    default: return default_st;",
            "  }",
            "}",
            "",
        ])
        return hl

    def _emit_out_allocs(is_meta: bool) -> List[str]:
        al: List[str] = []
        ref_t = first_tensor_in if is_meta else f"{first_tensor_in}_c"
        for oi, p in enumerate(base_prog.outputs):
            def_st = _torch_schema_dtype_comment(p.dtype)
            st_expr = f"bean_{bname}_out_scalar_type(__vid, {oi}, {def_st})"
            opts = f"{ref_t}.options().dtype({st_expr})"
            if is_meta:
                shp_exprs = [f"c10::SymInt({s})" if s.isdigit() else s for s in p.shape]
                al.append(f"  at::Tensor {p.name} = at::empty_symint({{{', '.join(shp_exprs)}}}, {opts});")
            else:
                shp_exprs = [f"static_cast<int64_t>({s})" for s in p.shape]
                al.append(f"  at::Tensor {p.name} = at::empty({{{', '.join(shp_exprs)}}}, {opts});")
        return al

    meta_sel_args: List[str] = ["__dtype_code"]
    for p in base_prog.inputs:
        if not p.shape and p.dtype == "i32":
            meta_sel_args.append(f"static_cast<int>({p.name})")
    for d in dim_args:
        if d in dim_src_map:
            meta_sel_args.append(f"static_cast<int>({d}.maybe_as_int().value_or(1))")
        else:
            meta_sel_args.append(f"static_cast<int>({d})")

    cuda_sel_args: List[str] = ["__dtype_code"]
    for p in base_prog.inputs:
        if not p.shape and p.dtype == "i32":
            cuda_sel_args.append(f"static_cast<int>({p.name})")
    cuda_sel_args.extend(dim_args)

    cuda_call_args: List[str] = ["__dtype_code"]
    for p in base_prog.inputs:
        if not p.shape:
            cuda_call_args.append(f"static_cast<int>({p.name})" if p.dtype == "i32" else f"static_cast<float>({p.name})")
        else:
            cuda_call_args.append(f"{p.name}_c.data_ptr()")
    for p in base_prog.outputs:
        cuda_call_args.append(f"{p.name}.data_ptr()")
    cuda_call_args.extend(dim_args)
    cuda_call_args.append("reinterpret_cast<void*>(__stream)")

    ret_stmt = (
        f"  return {base_prog.outputs[0].name};"
        if n_outs == 1
        else f"  return std::make_tuple({', '.join(p.name for p in base_prog.outputs)});"
    )

    ext_lines.extend([
        "#if defined(BEAN_BUILD_TORCH_EXT)",
        "#include <ATen/ATen.h>",
        "#include <ATen/cuda/CUDAContext.h>",
        "#include <torch/library.h>",
        "#include <tuple>",
        "",
        "static inline int bean_scalar_type_to_code(at::ScalarType st) {",
        "  switch (st) {",
        "    case at::kFloat: return 0;",
        "    case at::kHalf: return 1;",
        "    case at::kBFloat16: return 2;",
        "    case at::kFloat8_e4m3fn: return 3;",
        "    case at::kFloat8_e5m2: return 4;",
        "    case at::kChar: return 5;",
        "    case at::kByte: return 6;",
        "    case at::kInt: return 8;",
        "    case at::kUInt32: return 9;",
        "    default: TORCH_CHECK(false, \"Unsupported tensor dtype for Bean C++ extension\");",
        "  }",
        "}",
        "",
        *_emit_out_scalar_type_helper(),
        f"static {cpp_ret} bean_{bname}_cuda_impl({', '.join(cpp_in_parts)}) {{",
    ])
    for p in base_prog.inputs:
        if p.shape:
            ext_lines.append(f"  auto {p.name}_c = {p.name}.contiguous();")
            ext_lines.append(f"  TORCH_CHECK({p.name}_c.is_cuda(), \"Expected CUDA tensor for {p.name}\");")
    ext_lines.extend(_emit_dim_extract(use_symint=False))
    ext_lines.append(f"  const int __dtype_code = bean_scalar_type_to_code({first_tensor_in}_c.scalar_type());")
    ext_lines.append(f"  const int __vid = {c_select_sym}({', '.join(cuda_sel_args)});")
    ext_lines.append("  TORCH_CHECK(__vid >= 0, \"No matching Bean variant for dtype/shape (rc=\", __vid, \")\");")
    ext_lines.extend(_emit_out_allocs(is_meta=False))
    ext_lines.extend([
        "  cudaStream_t __stream = at::cuda::getCurrentCUDAStream().stream();",
        f"  const int __rc = {c_dispatch_sym}({', '.join(cuda_call_args)});",
        "  TORCH_CHECK(__rc == 0, \"Bean CUDA dispatch failed with code \", __rc);",
        ret_stmt,
        "}",
        "",
        f"static {cpp_ret} bean_{bname}_meta_impl({', '.join(cpp_in_parts)}) {{",
        *_emit_dim_extract(use_symint=True),
        f"  const int __dtype_code = bean_scalar_type_to_code({first_tensor_in}.scalar_type());",
        f"  const int __vid = {c_select_sym}({', '.join(meta_sel_args)});",
        *_emit_out_allocs(is_meta=True),
        ret_stmt,
        "}",
        "",
        f"TORCH_LIBRARY({torch_ns}, m) {{",
        f'  m.def("{op_name}({", ".join(schema_in_parts)}) -> {schema_ret}");',
        "}",
        "",
        f"TORCH_LIBRARY_IMPL({torch_ns}, CUDA, m) {{",
        f'  m.impl("{op_name}", &bean_{bname}_cuda_impl);',
        "}",
        "",
        f"TORCH_LIBRARY_IMPL({torch_ns}, Meta, m) {{",
        f'  m.impl("{op_name}", &bean_{bname}_meta_impl);',
        "}",
        "#endif // BEAN_BUILD_TORCH_EXT",
        "",
    ])
    cuda_source_path = out_root / "bean_ext.cu"
    cuda_source_path.write_text("\n".join(ext_lines), encoding="utf-8")

    # ---- 3. `setup.py` (PyTorch CUDAExtension with auto/overridable C++17/C++20) ----
    explicit_std_flag = "True" if _normalize_cpp_std_token(cpp_std) != "auto" else "False"
    setup_src = f'''"""Auto-generated setuptools build script for Bean {std_sel.standard.upper()} TORCH_LIBRARY extension '{torch_ns}'."""
import os
from pathlib import Path
import re
import sys
from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

_EXPORTED_CPP_STD = "{std_sel.standard}"
_EXPLICIT_CPP_STD = {explicit_std_flag}


def _select_cpp_standard() -> str:
    env_override = os.environ.get("BEAN_TORCH_CPP_STANDARD", "").strip().lower()
    if env_override in ("c++17", "17", "cxx17"):
        return "c++17"
    if env_override in ("c++20", "20", "cxx20"):
        return "c++20"
    if env_override and env_override != "auto":
        raise ValueError(
            f"Unsupported BEAN_TORCH_CPP_STANDARD={{env_override!r}}; expected 'auto', 'c++17', or 'c++20'."
        )
    if _EXPLICIT_CPP_STD:
        return _EXPORTED_CPP_STD
    # Auto-detect from active PyTorch ATen.h header and version
    inc_root = Path(torch.__file__).resolve().parent / "include"
    for rel in ("ATen/ATen.h", "c10/macros/Macros.h"):
        hdr = inc_root / rel
        if hdr.is_file():
            head = hdr.read_text(encoding="utf-8", errors="replace")[:4096]
            if re.search(r"(?:__cplusplus|_MSVC_LANG)\\s*<\\s*202002L|C\\+\\+20\\s+or\\s+later", head):
                return "c++20"
            if re.search(r"(?:__cplusplus|_MSVC_LANG)\\s*<\\s*201703L|C\\+\\+17\\s+or\\s+later", head):
                return "c++17"
    m = re.match(r"^\\s*(\\d+)\\.(\\d+)", str(getattr(torch, "__version__", "")))
    if m and (int(m.group(1)), int(m.group(2))) >= (2, 13):
        return "c++20"
    return _EXPORTED_CPP_STD


_CPP_STD = _select_cpp_standard()
if sys.platform == "win32":
    _CXX_FLAGS = ["/O2", f"/std:{{_CPP_STD}}", "/Zc:__cplusplus", "-DBEAN_BUILD_TORCH_EXT=1"]
    _NVCC_FLAGS = ["-O3", f"-std={{_CPP_STD}}", "-Xcompiler=/Zc:__cplusplus", "-DBEAN_BUILD_TORCH_EXT=1"]
else:
    _CXX_FLAGS = ["-O3", f"-std={{_CPP_STD}}", "-DBEAN_BUILD_TORCH_EXT=1"]
    _NVCC_FLAGS = ["-O3", f"-std={{_CPP_STD}}", "-DBEAN_BUILD_TORCH_EXT=1"]

setup(
    name="{torch_ns}",
    ext_modules=[
        CUDAExtension(
            name="{torch_ns}_ext",
            sources=["bean_ext.cu"],
            extra_compile_args={{
                "cxx": _CXX_FLAGS,
                "nvcc": _NVCC_FLAGS,
            }},
        )
    ],
    cmdclass={{"build_ext": BuildExtension}},
)
'''
    setup_py_path = out_root / "setup.py"
    setup_py_path.write_text(setup_src, encoding="utf-8")

    # ---- 4. `CMakeLists.txt` (Pure C ABI + optional Torch target, consistent C++17/C++20) ----
    cmake_force_default = "ON" if _normalize_cpp_std_token(cpp_std) != "auto" else "OFF"
    cmake_src = f"""cmake_minimum_required(VERSION 3.18)
project({torch_ns} LANGUAGES CXX CUDA)

set(BEAN_CXX_STANDARD "{std_sel.numeric}" CACHE STRING "C++ / CUDA standard (17 or 20)")
option(BEAN_FORCE_CXX_STANDARD "Disable automatic C++20 upgrade when Torch ATen.h requires C++20" {cmake_force_default})

if(NOT BEAN_CXX_STANDARD STREQUAL "17" AND NOT BEAN_CXX_STANDARD STREQUAL "20")
  message(FATAL_ERROR "Unsupported BEAN_CXX_STANDARD='${{BEAN_CXX_STANDARD}}'; expected 17 or 20.")
endif()

# Optional PyTorch TORCH_LIBRARY extension
option(BEAN_WITH_TORCH "Build PyTorch TORCH_LIBRARY CUDA+Meta extension" OFF)
if(BEAN_WITH_TORCH)
  find_package(Torch REQUIRED)
  if(NOT BEAN_FORCE_CXX_STANDARD AND BEAN_CXX_STANDARD LESS 20)
    set(_BEAN_NEEDS_CPP20 OFF)
    foreach(_inc IN LISTS TORCH_INCLUDE_DIRS)
      if(EXISTS "${{_inc}}/ATen/ATen.h")
        file(READ "${{_inc}}/ATen/ATen.h" _aten_head LIMIT 4096)
        if(_aten_head MATCHES "202002L|C\\+\\+20 or later")
          set(_BEAN_NEEDS_CPP20 ON)
        endif()
      endif()
    endforeach()
    if(DEFINED Torch_VERSION AND Torch_VERSION VERSION_GREATER_EQUAL "2.13")
      set(_BEAN_NEEDS_CPP20 ON)
    endif()
    if(_BEAN_NEEDS_CPP20)
      message(STATUS "[Bean] PyTorch Torch/ATen requires C++20; upgrading BEAN_CXX_STANDARD to 20 for CXX and CUDA")
      set(BEAN_CXX_STANDARD "20")
    endif()
  endif()
endif()

set(CMAKE_CXX_STANDARD ${{BEAN_CXX_STANDARD}})
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD ${{BEAN_CXX_STANDARD}})
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
message(STATUS "[Bean] Building {torch_ns} with C++${{CMAKE_CXX_STANDARD}} / CUDA C++${{CMAKE_CUDA_STANDARD}}")

# Pure C ABI library (zero Python / libtorch dependency, consumable by AOTInductor / C++ engines)
add_library({torch_ns}_abi SHARED bean_ext.cu)
target_include_directories({torch_ns}_abi PUBLIC ${{CMAKE_CURRENT_SOURCE_DIR}})
set_target_properties({torch_ns}_abi PROPERTIES
  CXX_STANDARD ${{CMAKE_CXX_STANDARD}}
  CXX_STANDARD_REQUIRED ON
  CUDA_STANDARD ${{CMAKE_CUDA_STANDARD}}
  CUDA_STANDARD_REQUIRED ON
)

if(BEAN_WITH_TORCH)
  add_library({torch_ns}_torch SHARED bean_ext.cu)
  target_compile_definitions({torch_ns}_torch PRIVATE BEAN_BUILD_TORCH_EXT=1)
  target_link_libraries({torch_ns}_torch PRIVATE "${{TORCH_LIBRARIES}}")
  target_include_directories({torch_ns}_torch PUBLIC ${{CMAKE_CURRENT_SOURCE_DIR}})
  set_target_properties({torch_ns}_torch PROPERTIES
    CXX_STANDARD ${{CMAKE_CXX_STANDARD}}
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD ${{CMAKE_CUDA_STANDARD}}
    CUDA_STANDARD_REQUIRED ON
  )
endif()
"""
    cmake_path = out_root / "CMakeLists.txt"
    cmake_path.write_text(cmake_src, encoding="utf-8")

    # ---- 5. `bundle_manifest.json` ----
    manifest = build_bundle_manifest(bundle)
    manifest["cpp_torch_extension"] = {
        "bundle_name": bname,
        "torch_namespace": torch_ns,
        "torch_op": f"torch.ops.{torch_ns}.{op_name}",
        "c_dispatch_symbol": c_dispatch_sym,
        "c_select_symbol": c_select_sym,
        "c_abi_dispatch_symbol": c_abi_dispatch_sym,
        "has_hybrid_plan": has_hybrid,
        "cpp_standard": std_sel.standard,
        "cpp_standard_numeric": std_sel.numeric,
        "cpp_standard_source": std_sel.source,
        "cpp_standard_reason": std_sel.reason,
        "cpp_standard_torch_version": std_sel.torch_version,
        "cpp_standard_warnings": list(std_sel.compiler_warnings),
        "files": [header_path.name, cuda_source_path.name, setup_py_path.name, cmake_path.name],
    }
    manifest_path = out_root / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return CppTorchExtensionArtifact(
        output_dir=out_root,
        bundle_name=bname,
        header_path=header_path,
        cuda_source_path=cuda_source_path,
        setup_py_path=setup_py_path,
        cmake_path=cmake_path,
        manifest_path=manifest_path,
        c_dispatch_symbol=c_dispatch_sym,
        torch_namespace=torch_ns,
        variant_ids=tuple(v.variant_id for v in ordered),
        has_hybrid_plan=has_hybrid,
        cpp_standard=std_sel.standard,
        cpp_standard_source=std_sel.source,
        cpp_standard_reason=std_sel.reason,
        cpp_standard_warnings=std_sel.compiler_warnings,
    )
