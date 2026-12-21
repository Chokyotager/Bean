"""Compile-Time Dtype/Mode Specialisation, Multi-Schedule Pareto Archive Export (`.cuh` / `.so`),
Verified Workload-Aware Dispatch, and PyTorch Integration for Bean.

Design invariants:
  - Strictly non-destructive: original `.bean` ASTs, `.gbean` byte genomes, and schedules are
    NEVER mutated.
  - Zero operator-specific hardcoding: works for ANY typed ML `BeanProgram` across `f32`,
    `f16`, and `bf16` tensor dtypes and arbitrary `i32`/scalar compile-time mode constants.
  - Fail-closed dispatch & verification: rejects unknown dtypes, invalid rules, missing default
    fallbacks, and (under `require_strict=True`) any variant failing Lean 4 `strict_v1` checks.
"""

from __future__ import annotations
import copy
import ctypes as ct
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    BeanCompileError, BeanProgram, BinOp, ContractExpr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr,
    Param, ParStmt, PopOpExpr, RandExpr, SafeIdxExpr, Stmt, StoreStmt,
    TileFoldExpr, TupleExpr, UnaryOp, VarRef,
)
from bean_typecheck import FLOAT_DTYPES, SUPPORTED_DTYPES, TypedProgram, typecheck_program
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
    "f8e4m3": 3, "f8e5m2": 4, "i8": 5, "u8": 6, "i4x2": 7, "i32": 8,
}
CODE_TO_DTYPE: Dict[int, str] = {v: k for k, v in DTYPE_CODE.items()}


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
    """Specialize `prog` for concrete tensor dtypes (`f32`/`f16`/`bf16`) and compile-time scalar modes.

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
    return SpecializedProgram(
        original_program=prog,
        specialized_program=spec_prog,
        typed_program=tp,
        float_dtype=eff_fdt,
        dtype_map={p.name: p.dtype for p in new_inputs + new_outputs},
        mode_consts=mconsts,
        preserve_abi=preserve_abi,
        skip_plans=plans,
        source_hash=src_hash,
        specialized_hash=spec_hash,
    )


# ============================================================================
# 2. Workload-Aware Dispatch Rules & Multi-Schedule Pareto Archive
# ============================================================================

@dataclass(frozen=True)
class WorkloadRule:
    """Declarative workload dispatch predicate over tensor dtype, optional per-parameter dtypes,
    `i32` scalars, and dim ranges."""

    dtype: str = "f32"
    mode_eq: Dict[str, int] = field(default_factory=dict)
    dim_bounds: Dict[str, Tuple[Optional[int], Optional[int]]] = field(default_factory=dict)
    is_default: bool = False
    param_dtypes: Dict[str, str] = field(default_factory=dict)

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
        dtype: str = "f32",
        param_dtypes: Optional[Dict[str, str]] = None,
    ) -> bool:
        if dtype != self.dtype:
            return False
        if param_dtypes is not None and self.param_dtypes:
            for pk, pdt in self.param_dtypes.items():
                if pk in param_dtypes and param_dtypes[pk] != pdt:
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

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "dtype": self.dtype,
            "mode_eq": dict(self.mode_eq),
            "dim_bounds": {k: [lo, hi] for k, (lo, hi) in self.dim_bounds.items()},
            "is_default": self.is_default,
        }
        if self.param_dtypes:
            d["param_dtypes"] = dict(sorted(self.param_dtypes.items()))
        return d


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

    def to_manifest_entry(self, idx: int, base_name: str) -> Dict[str, Any]:
        km = self.kernel_module
        return {
            "index": idx,
            "variant_id": self.variant_id,
            "symbol": f"bean_{base_name}__{self.variant_id}",
            "target": self.target,
            "dtype": self.dtype,
            "dtype_map": dict(sorted(self.dtype_map.items())),
            "param_dtypes": dict(sorted(self.specialized.dtype_map.items())),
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
    base program, specialized AST, per-parameter dtype map, KIR fingerprint & launch geometry,
    emitted target source, configuration, hardware/FP contracts, and dispatch rule."""
    km = v.kernel_module
    payload = {
        "base_program": format_bean(base_prog),
        "variant_id": v.variant_id,
        "target": v.target,
        "dtype": v.dtype,
        "dtype_map": dict(sorted(v.dtype_map.items())),
        "spec_dtype_map": dict(sorted(v.specialized.dtype_map.items())),
        "mode_consts": dict(sorted(v.mode_consts.items())),
        "schedule_q": list(v.schedule_q),
        "schedule_dict": dict(sorted((k, str(val)) for k, val in v.schedule_dict.items())),
        "rule": v.rule.to_dict(),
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
            "param_dtypes": dict(sorted(v.specialized.dtype_map.items())),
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
    backward kernels with FP32 saved stats and FP32 atomic gradients).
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
                    # Match by suffix `.field` across schema knobs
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

    eff_rule = (
        rule if rule is not None
        else WorkloadRule(dtype=dtype, mode_eq=mc, is_default=(not mc), param_dtypes=dict(dmap))
    )
    ok_imp, imp_err = eff_rule.implies_mode_consts(mc)
    if not ok_imp:
        raise BeanCompileError(f"Variant {vid!r}: {imp_err}")
    for pk, pdt in eff_rule.param_dtypes.items():
        if pk in spec.dtype_map and spec.dtype_map[pk] != pdt:
            raise BeanCompileError(
                f"Variant {vid!r}: rule param_dtypes[{pk!r}]={pdt!r} contradicts specialized dtype {spec.dtype_map[pk]!r}"
            )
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
        """Non-destructively prune strictly Pareto-dominated variants within identical `(dtype, rule)` regimes.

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
        """Verify dispatch table soundness & totality (fail-closed on any gap or invalid rule)."""
        if not self.variants:
            return False, "ParetoArchive is empty"
        base_tp = typecheck_program(self.base_program)
        valid_dims = set(base_tp.dims)
        valid_i32 = {p.name for p in self.base_program.inputs if not p.shape and p.dtype == "i32"}
        valid_params = {p.name for p in self.base_program.all_params()}
        seen_ids: Set[str] = set()
        present_dtypes: Set[str] = set()
        defaults_by_dtype: Dict[str, int] = {}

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
            for pk, pdt in v.rule.param_dtypes.items():
                if pk in v.specialized.dtype_map and v.specialized.dtype_map[pk] != pdt:
                    return False, (
                        f"Variant {v.variant_id!r} rule param_dtypes[{pk!r}]={pdt!r} "
                        f"!= specialized dtype {v.specialized.dtype_map[pk]!r}"
                    )
            for p_base in self.base_program.all_params():
                if p_base.name in v.dtype_map and v.specialized.dtype_map.get(p_base.name) != v.dtype_map[p_base.name]:
                    return False, (
                        f"Variant {v.variant_id!r} dtype_map[{p_base.name!r}]={v.dtype_map[p_base.name]!r} "
                        f"!= specialized dtype {v.specialized.dtype_map.get(p_base.name)!r}"
                    )
            for mc_src, mc_label in ((v.mode_consts, "mode_consts"), (v.specialized.mode_consts, "specialized.mode_consts")):
                ok_imp, imp_err = v.rule.implies_mode_consts(mc_src)
                if not ok_imp:
                    return False, f"Variant {v.variant_id!r} ({mc_label}): {imp_err}"
            if v.kernel_module.dim_args != base_tp.dims:
                return False, f"Variant {v.variant_id!r} dim_args {v.kernel_module.dim_args} != base {base_tp.dims}"
            if len(v.kernel_module.params) != len(self.base_program.all_params()):
                return False, f"Variant {v.variant_id!r} ABI param count mismatch (preserve_abi must be True)"
            present_dtypes.add(v.dtype)
            if v.rule.is_default:
                defaults_by_dtype[v.dtype] = defaults_by_dtype.get(v.dtype, 0) + 1

        check_dtypes = set(required_dtypes) if required_dtypes is not None else present_dtypes
        for dt in sorted(check_dtypes):
            if defaults_by_dtype.get(dt, 0) != 1:
                return False, (
                    f"Dispatch totality violation for dtype {dt!r}: expected exactly 1 default fallback "
                    f"rule (is_default=True), found {defaults_by_dtype.get(dt, 0)}"
                )
        return True, "ok"

    def select_variant(
        self,
        dims: Dict[str, int],
        scalars: Optional[Dict[str, Any]] = None,
        dtype: str = "f32",
        param_dtypes: Optional[Dict[str, str]] = None,
    ) -> ParetoVariant:
        """Select the highest-priority matching variant or fail closed with `BeanCompileError`."""
        if dtype not in DTYPE_CODE:
            raise BeanCompileError(f"Unsupported dispatch dtype {dtype!r}")
        for v in self.ordered_variants():
            if v.rule.matches(dims, scalars, dtype, param_dtypes=param_dtypes):
                return v
        raise BeanCompileError(
            f"No matching variant in archive for dtype={dtype!r}, dims={dims}, scalars={scalars}, param_dtypes={param_dtypes}"
        )

    def verify_all_strict(
        self,
        *,
        fp_contract: str = "auto",
        hw_contract: str = "auto",
        timeout_s: int = 90,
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
            )
            skip_ok = True
            skip_err = ""
            if v.specialized.skip_plans:
                bc = int(next((val for k, val in v.schedule_dict.items() if k.endswith(".tile_chunk")), 1))
                certs = [pl.to_lean_cert(tile_size=bc) for pl in v.specialized.skip_plans]
                sr = verify_interval_skip_strict(certs, timeout_s=timeout_s)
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
        mode constant, contract, or archive membership was mutated after `verify_all_strict()`."""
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
                    f"schedule, dispatch rule, or contract was mutated after verify_all_strict()"
                )
        cur_arch = _archive_strict_binding_digest(self)
        if cur_arch != self._strict_archive_digest:
            return False, (
                "Stale strict_v1 archive certificate: variant set, dispatch rules, or base program "
                "changed after verify_all_strict()"
            )
        return True, "ok"


# ============================================================================
# 3. Code Deduplication Helpers for Multi-Variant Bundles
# ============================================================================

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
    # Bean emits a canonical preamble plus an optional `#if defined(__CUDA_ARCH__) >= 800`
    # async/ldmatrix extension block; picking the richest superset avoids duplicate definitions
    # while guaranteeing every helper required by any variant is defined.
    best = max(headers, key=len)
    # Verify any extra helper blocks present in other headers are included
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


# ============================================================================
# 4. Self-Contained `.cuh` Header Bundle Export (CUDA / ROCm)
# ============================================================================

def export_cuh_bundle(
    archive: ParetoArchive,
    out_path: Union[str, Path],
    *,
    require_strict: bool = False,
    required_dtypes: Optional[Sequence[str]] = None,
) -> Path:
    """Export a verified multi-schedule `.cuh` single-header bundle for CUDA or ROCm."""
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
    is_rocm = (archive.target == "rocm")
    stream_ty = "hipStream_t" if is_rocm else "cudaStream_t"

    header_helpers = _select_merged_gpu_headers(ordered)
    lines: List[str] = [
        "#pragma once",
        f"// Auto-generated Bean Multi-Schedule Pareto Bundle ({archive.target.upper()})",
        f"// Kernel: {base_prog.name} | Variants: {len(ordered)} | Strict-verified: {all(v.strict_verified for v in ordered)}",
        "#if !defined(__HIPCC_RTC__) && !defined(__CUDACC_RTC__)",
        "#include <hip/hip_runtime.h>" if is_rocm else "#include <cuda_runtime.h>",
        "#endif",
        "",
        header_helpers.strip(),
        "",
    ]

    for idx, v in enumerate(ordered):
        _, kdef = _extract_gpu_kernel_body(v.emitted_code)
        lines.append(f"// Variant [{idx}]: {v.variant_id} | dtype={v.dtype} | modes={v.mode_consts} | rule={v.rule.to_c_cond()}")
        lines.append(kdef.strip())
        lines.append("")

    # Deterministic selector function
    sel_sig = ", ".join(_c_select_sig_params(base_prog, dim_args))
    lines.append(f"static inline int bean_select_variant_{base_prog.name}({sel_sig}) {{")
    for idx, v in enumerate(ordered):
        lines.append(f"  if ({v.rule.to_c_cond()}) return {idx};")
    lines.append("  return -1; // Fail-closed: unsupported dtype or workload")
    lines.append("}")
    lines.append("")

    # Unified host dispatcher launcher
    disp_params = _c_void_sig_params(base_prog, dim_args) + [f"{stream_ty} stream = 0"]
    sel_call_args = ["dtype_code"] + [
        p.name for p in base_prog.inputs if not p.shape and p.dtype == "i32"
    ] + list(dim_args)
    lines.append(f"static inline int bean_dispatch_{base_prog.name}(")
    lines.append("    " + ",\n    ".join(disp_params) + ") {")
    lines.append(f"  int __vid = bean_select_variant_{base_prog.name}({', '.join(sel_call_args)});")
    lines.append("  switch (__vid) {")
    for idx, v in enumerate(ordered):
        km = v.kernel_module
        sym = f"bean_{base_prog.name}__{v.variant_id}"
        gx, gy, gz = km.launch.grid_expr
        bx, by, bz = km.launch.block_dims
        smem = km.launch.dynamic_smem_bytes
        call_args: List[str] = []
        v_pdt = v.specialized.dtype_map
        for p in base_prog.inputs:
            if not p.shape:
                call_args.append(p.name)
            elif p.dtype == "i32":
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
        lines.append(f"    case {idx}: {{ // {v.variant_id}")
        lines.append(f"      dim3 __grid((unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}));")
        lines.append(f"      dim3 __block({bx}u, {by}u, {bz}u);")
        if is_rocm:
            lines.append("      int __dev = 0;")
            lines.append("      hipError_t __he = hipGetDevice(&__dev);")
            lines.append("      if (__he != hipSuccess) return (int)__he;")
            lines.append("      int __max_lds = 0;")
            lines.append("      __he = hipDeviceGetAttribute(&__max_lds, hipDeviceAttributeMaxSharedMemoryPerBlock, __dev);")
            lines.append("      if (__he != hipSuccess) return (int)__he;")
            lines.append(f"      if ((int)({smem}u) > __max_lds) return (int)hipErrorInvalidValue;")
            lines.append(f"      hipLaunchKernelGGL({sym}, __grid, __block, {smem}u, stream, {', '.join(call_args)});")
            lines.append("      __he = hipGetLastError();")
            lines.append("      if (__he != hipSuccess) return (int)__he;")
        else:
            lines.append("      int __dev = 0;")
            lines.append("      cudaError_t __ce = cudaGetDevice(&__dev);")
            lines.append("      if (__ce != cudaSuccess) return (int)__ce;")
            lines.append("      int __max_smem = 0;")
            lines.append("      __ce = cudaDeviceGetAttribute(&__max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, __dev);")
            lines.append("      if (__ce != cudaSuccess) return (int)__ce;")
            lines.append(f"      if ((int)({smem}u) > __max_smem) return (int)cudaErrorInvalidValue;")
            if smem > 49152:
                lines.append(f"      __ce = cudaFuncSetAttribute((const void*){sym}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)({smem}u));")
                lines.append("      if (__ce != cudaSuccess) return (int)__ce;")
            lines.append("      cudaFuncAttributes __fa;")
            lines.append(f"      __ce = cudaFuncGetAttributes(&__fa, (const void*){sym});")
            lines.append("      if (__ce != cudaSuccess) return (int)__ce;")
            lines.append("      if ((int)(__block.x * __block.y * __block.z) > __fa.maxThreadsPerBlock) return (int)cudaErrorInvalidConfiguration;")
            lines.append(f"      {sym}<<<__grid, __block, {smem}u, stream>>>({', '.join(call_args)});")
            lines.append("      __ce = cudaGetLastError();")
            lines.append("      if (__ce != cudaSuccess) return (int)__ce;")
        lines.append("      return 0;")
        lines.append("    }")
    lines.append("    default: return -1;")
    lines.append("  }")
    lines.append("}")
    lines.append("")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines), encoding="utf-8")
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
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    header_helpers = max((_extract_cpu_kernel_body(v.emitted_code)[0].strip() for v in ordered), key=len)
    lines: List[str] = [
        f"// Auto-generated Bean Multi-Schedule Pareto CPU Bundle ({base_prog.name})",
        f"// Variants: {len(ordered)} | Strict-verified: {all(v.strict_verified for v in ordered)}",
        "",
        header_helpers.strip(),
        "",
    ]

    for idx, v in enumerate(ordered):
        _, fn_def = _extract_cpu_kernel_body(v.emitted_code)
        lines.append(f"// Variant [{idx}]: {v.variant_id} | dtype={v.dtype} | modes={v.mode_consts} | rule={v.rule.to_c_cond()}")
        lines.append(fn_def.strip())
        lines.append("")

    # Selector C ABI: `int bean_select_variant_<name>(int dtype_code, <i32 scalars...>, <dims...>)`
    sel_sig = ", ".join(_c_select_sig_params(base_prog, dim_args))
    lines.append(f'extern "C" int bean_select_variant_{base_prog.name}({sel_sig}) {{')
    for idx, v in enumerate(ordered):
        lines.append(f"  if ({v.rule.to_c_cond()}) return {idx};")
    lines.append("  return -1;")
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

    # Unified dispatcher C ABI: `int bean_dispatch_<name>(int dtype_code, void** args)`
    # `args` matches Bean's standard `_dispatch` order: [inputs..., outputs..., dims...]
    lines.append(f'extern "C" int bean_dispatch_{base_prog.name}(int dtype_code, void** args) {{')
    # Extract i32 scalars and dims from `args`
    arg_idx = 0
    for p in base_prog.inputs:
        if not p.shape and p.dtype == "i32":
            lines.append(f"  int {p.name} = *reinterpret_cast<const int*>(args[{arg_idx}]);")
        arg_idx += 1
    arg_idx += len(base_prog.outputs)
    for d in dim_args:
        lines.append(f"  int {d} = *reinterpret_cast<const int*>(args[{arg_idx}]);")
        arg_idx += 1
    sel_call = ["dtype_code"] + [
        p.name for p in base_prog.inputs if not p.shape and p.dtype == "i32"
    ] + list(dim_args)
    lines.append(f"  int __vid = bean_select_variant_{base_prog.name}({', '.join(sel_call)});")
    lines.append(f"  return bean_dispatch_variant_{base_prog.name}(__vid, args);")
    lines.append("}")
    lines.append("")

    cpp_path = out_root / f"{base_prog.name}_bundle.cpp"
    so_path = out_root / f"{base_prog.name}_bundle.so"
    cpp_path.write_text("\n".join(lines), encoding="utf-8")

    cmd = ["g++", "-O3", "-std=c++17", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise BeanCompileError(f"Failed to compile CPU bundle {cpp_path}: {proc.stderr[:600]}")

    manifest = {
        "bundle_version": "bean_bundle_v1",
        "kernel_name": base_prog.name,
        "target": "cpu",
        "binary": so_path.name,
        "source": cpp_path.name,
        "select_symbol": f"bean_select_variant_{base_prog.name}",
        "dispatch_symbol": f"bean_dispatch_{base_prog.name}",
        "inputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in base_prog.inputs],
        "outputs": [{"name": p.name, "dtype": p.dtype, "shape": list(p.shape)} for p in base_prog.outputs],
        "dims": list(dim_args),
        "all_strict_verified": all(v.strict_verified for v in ordered),
        "variants": [v.to_manifest_entry(i, base_prog.name) for i, v in enumerate(ordered)],
    }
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
# 6. PyTorch Bundle Integration (Zero-Copy `.so` Dispatch + PyTorch Fallback)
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

    - Validates input dtypes (`torch.float32`, `torch.float16`, `torch.bfloat16`), shapes,
      and `i32` scalars (fail-closed on unsupported dtypes or shape mismatches!).
    - On CPU when `.so` is present: dispatches zero-copy via `ctypes` (`tensor.data_ptr()`)
      into `bean_dispatch_<name>`, returning the exact selected variant's outputs!
    - On CUDA / autograd fallback: dispatches through the specialized variant's PyTorch
      implementation with verified workload-aware variant selection.
    """
    ordered = archive.ordered_variants()
    base_prog = archive.base_program
    base_tp = typecheck_program(base_prog)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Emit standalone PyTorch fallback for the base program
    base_py = emit_pytorch(base_tp, fn_name=f"_torch_fallback_{base_prog.name}")
    # Strip top `import torch` duplicate cleanly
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


def _infer_dims_and_dtypes(arg_map: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, str], torch.device]:
    dims: Dict[str, int] = {{}}
    in_dtypes: Dict[str, str] = {{}}
    dev: Optional[torch.device] = None
    for pm in _INPUTS_META:
        val = arg_map[pm["name"]]
        if not pm["shape"]:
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


def select_variant({arg_names}) -> Dict[str, Any]:
    """Return the manifest entry of the workload-dispatched variant (fail-closed if none match)."""
    arg_map = {{{", ".join(f"{p.name!r}: {p.name}" for p in base_prog.inputs)}}}
    dims, in_dtypes, _ = _infer_dims_and_dtypes(arg_map)
    for vm in _VARIANTS:
        rule = vm["rule"]
        pdt = vm.get("param_dtypes") or {{}}
        if any(pdt.get(k, rule["dtype"]) != dt_s for k, dt_s in in_dtypes.items()):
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
            return vm
    raise RuntimeError(f"No matching variant in bundle for input dtypes={{in_dtypes}}, dims={{dims}}")


def run_{base_prog.name}({arg_names}, *, prefer_native: bool = True):
    """Execute `{base_prog.name}` using the verified multi-schedule bundle (zero-copy CPU `.so` or PyTorch)."""
    arg_map = {{{", ".join(f"{p.name!r}: {p.name}" for p in base_prog.inputs)}}}
    dims, in_dtypes, dev = _infer_dims_and_dtypes(arg_map)
    vm = select_variant({arg_names})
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
        for pm in _INPUTS_META:
            val = arg_map[pm["name"]]
            if not pm["shape"]:
                cval = ct.c_int(int(val)) if pm["dtype"] == "i32" else ct.c_float(float(val))
                keepalive.append(cval)
                ptrs.append(ct.addressof(cval))
            else:
                t_c = val.contiguous()
                keepalive.append(t_c)
                ptrs.append(int(t_c.data_ptr()))
        outs: List[torch.Tensor] = []
        for pm in _OUTPUTS_META:
            shape = tuple(int(s) if s.isdigit() else dims[s] for s in pm["shape"])
            out_dt_s = pdt.get(pm["name"], pm["dtype"] if pm["dtype"] == "i32" else vm["dtype"])
            out_dt = _DTYPE_TO_TORCH[out_dt_s]
            ot = torch.zeros(shape, dtype=out_dt, device=dev) if pm["name"] in atomic_outs else torch.empty(shape, dtype=out_dt, device=dev)
            outs.append(ot)
            ptrs.append(int(ot.data_ptr()))
        for d in _DIMS:
            cd = ct.c_int(int(dims[d]))
            keepalive.append(cd)
            ptrs.append(ct.addressof(cd))
        arr = (ct.c_void_p * len(ptrs))(*[ct.c_void_p(p) for p in ptrs])
        rc = _LIB.bean_dispatch_variant_{base_prog.name}(ct.c_int(int(vm["index"])), arr)
        if rc != 0:
            raise RuntimeError(f"Native bundle dispatch failed (rc={{rc}}) for variant {{vm['variant_id']!r}}")
        return outs[0] if len(outs) == 1 else tuple(outs)

    # PyTorch / GPU / autograd path (casts each output to its exact per-parameter specialized dtype!)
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
        # Always add a guaranteed total fallback variant for each dtype!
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
