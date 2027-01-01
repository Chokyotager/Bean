"""First-Class Evolution Interface for Bean (Algorithm-Agnostic).

Separates and makes independently serializable, mutable, and searchable:
  1. Mathematical AST (`BeanProgram` <-> JSON / `.bean` / `.gbean`)
  2. Algebraic Transformation Sequences (`TransformSeq` + dynamic `TransformSchema`)
  3. Execution Schedules (`ScheduleSchema` + dynamic `q[D]` + explicit `ValidityConstraint`s)

Mathematical immutability is strictly scoped to a single `CompilationCampaign` (pinning
`spec_hash` + `NumericalContract`), while higher-level evolutionary processes remain free
to mutate or synthesize arbitrary new `BeanProgram` ASTs and launch new campaigns.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from bean_ast import (
    AbsentExpr, BeanCompileError, BeanProgram, BinOp, BlockScaleExpr, ClampExpr, ContractExpr,
    ContractSp24Expr, Expr, ForStmt, GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt, MaskExpr,
    NumLit, OracleCallExpr, OracleDecl, OuterExpr, Param, ParStmt, PermuteExpr, PopOpExpr,
    RandExpr, SafeIdxExpr, ScanFoldExpr, SliceRange, SortExpr, Stmt, StoreStmt, TileFoldExpr,
    TupleExpr, UnaryOp, VarRef,
)
from bean_gbean import GBeanFile, format_bean, format_gbean_file
from bean_typecheck import TypedProgram, check_signature_match, typecheck_program
from bean_interp import IntDomain, generate_inputs, interpret_bean_safe
from bean_sched import KnobSpec, ScheduleSchema, derive_schedule_schema
from bean_lower import lower_typed_program
from bean_analyze import kernel_ir_fingerprint
from bean_hw import (
    GpuHardwareInfo, ResourceEstimate, detect_gpu_hardware,
    estimate_kernel_resources, validate_wave_size_compat,
)
from bean_kir import KernelModule
from bean_opt import (
    OptConfig, OptimizationStats, OptimizedGBean, OptimizedProgram,
    canonical_program_hash, canonicalize_program, optimize_gbean, optimize_program,
)
from bean_interval import FoldSkipPlan, collect_program_skip_plans, extract_fold_active_interval
from bean_bundle import (
    BundleArtifacts, ParetoArchive, ParetoVariant, SpecializedProgram, WorkloadRule,
    build_default_pareto_archive, build_pareto_variant, export_cuh_bundle,
    export_pytorch_bundle, export_so_bundle, specialize_program,
)


# ============================================================================
# 1. Independent JSON Serialization of Mathematical ASTs
# ============================================================================

def expr_to_dict(e: Expr) -> Dict[str, Any]:
    if isinstance(e, AbsentExpr):
        return {"k": "AbsentExpr"}
    if isinstance(e, NumLit):
        return {"k": "NumLit", "v": e.value}
    if isinstance(e, VarRef):
        return {"k": "VarRef", "n": e.name}
    if isinstance(e, IndexExpr):
        return {
            "k": "IndexExpr", "t": e.tensor,
            "idx": [None if ix is None else expr_to_dict(ix) for ix in e.indices],
            "T": e.transposed,
        }
    if isinstance(e, UnaryOp):
        return {"k": "UnaryOp", "op": e.op, "a": expr_to_dict(e.arg)}
    if isinstance(e, BinOp):
        return {"k": "BinOp", "op": e.op, "l": expr_to_dict(e.lhs), "r": expr_to_dict(e.rhs)}
    if isinstance(e, MaskExpr):
        return {"k": "MaskExpr", "c": expr_to_dict(e.cond), "t": expr_to_dict(e.true_val), "f": expr_to_dict(e.false_val)}
    if isinstance(e, LetExpr):
        return {"k": "LetExpr", "st": [stmt_to_dict(s) for s in e.stmts], "res": expr_to_dict(e.result)}
    if isinstance(e, ContractExpr):
        return {"k": "ContractExpr", "id": e.node_id, "l": expr_to_dict(e.lhs), "r": expr_to_dict(e.rhs)}
    if isinstance(e, ContractSp24Expr):
        return {
            "k": "ContractSp24Expr",
            "id": e.node_id,
            "nz": expr_to_dict(e.a_nz),
            "m": expr_to_dict(e.a_meta),
            "b": expr_to_dict(e.b),
        }
    if isinstance(e, BlockScaleExpr):
        return {
            "k": "BlockScaleExpr",
            "e": expr_to_dict(e.expr),
            "s": expr_to_dict(e.scale),
            "bs": int(e.block_size),
        }
    if isinstance(e, SliceRange):
        return {
            "k": "SliceRange",
            "a": None if e.start is None else expr_to_dict(e.start),
            "b": None if e.stop is None else expr_to_dict(e.stop),
            "st": None if e.step is None else expr_to_dict(e.step),
        }
    if isinstance(e, TupleExpr):
        return {"k": "TupleExpr", "el": [expr_to_dict(x) for x in e.elems]}
    if isinstance(e, TileFoldExpr):
        return {
            "k": "TileFoldExpr", "id": e.node_id, "v": e.var, "b": e.bound, "m": e.monoid,
            "st": [stmt_to_dict(s) for s in e.body_stmts], "res": expr_to_dict(e.result),
        }
    if isinstance(e, RandExpr):
        return {
            "k": "RandExpr", "op": e.op,
            "s": expr_to_dict(e.seed), "st": expr_to_dict(e.stream), "k2": expr_to_dict(e.step),
            "d": e.bound_dim,
        }
    if isinstance(e, SafeIdxExpr):
        return {"k": "SafeIdxExpr", "op": e.op, "e": expr_to_dict(e.expr), "d": e.bound_dim}
    if isinstance(e, GatherExpr):
        return {"k": "GatherExpr", "t": e.tensor, "idx": [expr_to_dict(x) for x in e.indices]}
    if isinstance(e, PopOpExpr):
        return {"k": "PopOpExpr", "op": e.op, "t": e.tensor, "a": None if e.arg is None else expr_to_dict(e.arg)}
    if isinstance(e, ClampExpr):
        return {"k": "ClampExpr", "e": expr_to_dict(e.expr), "lo": expr_to_dict(e.lo), "hi": expr_to_dict(e.hi)}
    if isinstance(e, OuterExpr):
        return {"k": "OuterExpr", "l": expr_to_dict(e.lhs), "r": expr_to_dict(e.rhs)}
    if isinstance(e, PermuteExpr):
        return {"k": "PermuteExpr", "t": e.tensor, "p": list(e.perm)}
    if isinstance(e, SortExpr):
        return {"k": "SortExpr", "op": e.op, "e": expr_to_dict(e.expr)}
    if isinstance(e, ScanFoldExpr):
        return {
            "k": "ScanFoldExpr", "id": e.node_id, "v": e.var, "b": e.bound, "m": e.monoid,
            "st": [stmt_to_dict(s) for s in e.body_stmts], "res": expr_to_dict(e.result),
            "rst": None if e.reset_cond is None else expr_to_dict(e.reset_cond),
            "inc": bool(e.inclusive), "rev": bool(e.reverse),
        }
    if isinstance(e, OracleCallExpr):
        return {"k": "OracleCallExpr", "o": e.oracle, "a": expr_to_dict(e.arg)}
    raise TypeError(f"Unknown Expr {type(e)}")


def expr_from_dict(d: Dict[str, Any]) -> Expr:
    k = d["k"]
    if k == "AbsentExpr":
        return AbsentExpr()
    if k == "NumLit":
        return NumLit(float(d["v"]))
    if k == "VarRef":
        return VarRef(d["n"])
    if k == "IndexExpr":
        return IndexExpr(d["t"], [None if ix is None else expr_from_dict(ix) for ix in d["idx"]], bool(d["T"]))
    if k == "UnaryOp":
        return UnaryOp(d["op"], expr_from_dict(d["a"]))
    if k == "BinOp":
        return BinOp(d["op"], expr_from_dict(d["l"]), expr_from_dict(d["r"]))
    if k == "MaskExpr":
        return MaskExpr(expr_from_dict(d["c"]), expr_from_dict(d["t"]), expr_from_dict(d["f"]))
    if k == "LetExpr":
        return LetExpr([stmt_from_dict(s) for s in d["st"]], expr_from_dict(d["res"]))
    if k == "ContractExpr":
        return ContractExpr(d["id"], expr_from_dict(d["l"]), expr_from_dict(d["r"]))
    if k == "ContractSp24Expr":
        return ContractSp24Expr(
            d["id"],
            expr_from_dict(d["nz"]),
            expr_from_dict(d["m"]),
            expr_from_dict(d["b"]),
        )
    if k == "BlockScaleExpr":
        return BlockScaleExpr(
            expr_from_dict(d["e"]),
            expr_from_dict(d["s"]),
            int(d["bs"]),
        )
    if k == "SliceRange":
        return SliceRange(
            start=None if d.get("a") is None else expr_from_dict(d["a"]),
            stop=None if d.get("b") is None else expr_from_dict(d["b"]),
            step=None if d.get("st") is None else expr_from_dict(d["st"]),
        )
    if k == "TupleExpr":
        return TupleExpr([expr_from_dict(x) for x in d["el"]])
    if k == "TileFoldExpr":
        return TileFoldExpr(d["id"], d["v"], d["b"], d["m"], [stmt_from_dict(s) for s in d["st"]], expr_from_dict(d["res"]))
    if k == "RandExpr":
        return RandExpr(d["op"], expr_from_dict(d["s"]), expr_from_dict(d["st"]), expr_from_dict(d["k2"]), d.get("d"))
    if k == "SafeIdxExpr":
        return SafeIdxExpr(d["op"], expr_from_dict(d["e"]), d["d"])
    if k == "GatherExpr":
        return GatherExpr(d["t"], [expr_from_dict(x) for x in d["idx"]])
    if k == "PopOpExpr":
        return PopOpExpr(d["op"], d["t"], None if d.get("a") is None else expr_from_dict(d["a"]))
    if k == "ClampExpr":
        return ClampExpr(expr_from_dict(d["e"]), expr_from_dict(d["lo"]), expr_from_dict(d["hi"]))
    if k == "OuterExpr":
        return OuterExpr(expr_from_dict(d["l"]), expr_from_dict(d["r"]))
    if k == "PermuteExpr":
        return PermuteExpr(d["t"], [int(x) for x in d["p"]])
    if k == "SortExpr":
        return SortExpr(d["op"], expr_from_dict(d["e"]))
    if k == "ScanFoldExpr":
        return ScanFoldExpr(
            d["id"], d["v"], d["b"], d["m"],
            [stmt_from_dict(s) for s in d["st"]], expr_from_dict(d["res"]),
            None if d.get("rst") is None else expr_from_dict(d["rst"]),
            inclusive=bool(d.get("inc", True)),
            reverse=bool(d.get("rev", False)),
        )
    if k == "OracleCallExpr":
        return OracleCallExpr(d["o"], expr_from_dict(d["a"]))
    raise ValueError(f"Unknown Expr kind {k!r}")


def stmt_to_dict(s: Stmt) -> Dict[str, Any]:
    if isinstance(s, ParStmt):
        return {"k": "ParStmt", "id": s.node_id, "v": s.var, "b": s.bound, "body": [stmt_to_dict(x) for x in s.body]}
    if isinstance(s, ForStmt):
        return {"k": "ForStmt", "id": s.node_id, "v": s.var, "b": s.bound, "body": [stmt_to_dict(x) for x in s.body]}
    if isinstance(s, IfStmt):
        return {
            "k": "IfStmt", "id": s.node_id, "c": expr_to_dict(s.cond),
            "t": [stmt_to_dict(x) for x in s.then_body], "e": [stmt_to_dict(x) for x in s.else_body],
        }
    if isinstance(s, LetStmt):
        return {"k": "LetStmt", "tgts": list(s.targets), "rhs": expr_to_dict(s.rhs)}
    if isinstance(s, StoreStmt):
        return {
            "k": "StoreStmt", "id": s.node_id, "t": s.target,
            "idx": [expr_to_dict(x) for x in s.indices], "rhs": expr_to_dict(s.rhs), "atom": s.is_atomic,
        }
    raise TypeError(f"Unknown Stmt {type(s)}")


def stmt_from_dict(d: Dict[str, Any]) -> Stmt:
    k = d["k"]
    if k == "ParStmt":
        return ParStmt(d["id"], d["v"], d["b"], [stmt_from_dict(x) for x in d["body"]])
    if k == "ForStmt":
        return ForStmt(d["id"], d["v"], d["b"], [stmt_from_dict(x) for x in d["body"]])
    if k == "IfStmt":
        return IfStmt(d["id"], expr_from_dict(d["c"]), [stmt_from_dict(x) for x in d["t"]], [stmt_from_dict(x) for x in d["e"]])
    if k == "LetStmt":
        return LetStmt(list(d["tgts"]), expr_from_dict(d["rhs"]))
    if k == "StoreStmt":
        return StoreStmt(d["id"], d["t"], [expr_from_dict(x) for x in d["idx"]], expr_from_dict(d["rhs"]), bool(d["atom"]))
    raise ValueError(f"Unknown Stmt kind {k!r}")


def program_to_dict(prog: BeanProgram) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "name": prog.name,
        "inputs": [{"n": p.name, "dt": p.dtype, "sh": list(p.shape)} for p in prog.inputs],
        "outputs": [{"n": p.name, "dt": p.dtype, "sh": list(p.shape)} for p in prog.outputs],
        "body": [stmt_to_dict(s) for s in prog.body],
    }
    if prog.states:
        d["states"] = [{"n": p.name, "dt": p.dtype, "sh": list(p.shape)} for p in prog.states]
    if prog.oracles:
        d["oracles"] = [
            {"n": o.name, "adt": o.arg_dtype, "adim": o.arg_dim, "rdt": o.ret_dtype}
            for o in prog.oracles
        ]
    return d


def program_from_dict(d: Dict[str, Any]) -> BeanProgram:
    ins = [Param(p["n"], p["dt"], list(p["sh"]), is_output=False, is_state=False) for p in d["inputs"]]
    sts = [Param(p["n"], p["dt"], list(p["sh"]), is_output=False, is_state=True) for p in d.get("states", [])]
    ors = [OracleDecl(o["n"], o["adt"], o["adim"], o.get("rdt", "f32")) for o in d.get("oracles", [])]
    outs = [Param(p["n"], p["dt"], list(p["sh"]), is_output=True, is_state=False) for p in d["outputs"]]
    return BeanProgram(d["name"], ins, outs, [stmt_from_dict(s) for s in d["body"]], states=sts, oracles=ors)


def math_spec_hash(prog: BeanProgram) -> str:
    payload = json.dumps(program_to_dict(prog), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ============================================================================
# 2. Independently Serializable & Searchable Algebraic Transform Sequences
# ============================================================================

@dataclass(frozen=True)
class TransformStep:
    rule: str                   # 'commute_binop' | 'rsqrt_to_inv_sqrt' | 'inv_sqrt_to_rsqrt'
    site_idx: int               # 0-based index of matching AST site in preorder traversal
    preserves_exact_real: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {"rule": self.rule, "site_idx": self.site_idx, "exact": self.preserves_exact_real}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> TransformStep:
        return TransformStep(d["rule"], int(d["site_idx"]), bool(d.get("exact", True)))


@dataclass
class TransformSeq:
    steps: List[TransformStep] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"steps": [s.to_dict() for s in self.steps]}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> TransformSeq:
        return TransformSeq([TransformStep.from_dict(s) for s in d.get("steps", [])])


def _map_expr_tree(prog: BeanProgram, fn: Callable[[Expr], Expr]) -> BeanProgram:
    def me(e: Expr) -> Expr:
        if isinstance(e, UnaryOp):
            return fn(UnaryOp(e.op, me(e.arg)))
        if isinstance(e, BinOp):
            return fn(BinOp(e.op, me(e.lhs), me(e.rhs)))
        if isinstance(e, MaskExpr):
            return fn(MaskExpr(me(e.cond), me(e.true_val), me(e.false_val)))
        if isinstance(e, LetExpr):
            return fn(LetExpr([ms(s) for s in e.stmts], me(e.result)))
        if isinstance(e, TupleExpr):
            return fn(TupleExpr([me(x) for x in e.elems]))
        if isinstance(e, TileFoldExpr):
            return fn(TileFoldExpr(e.node_id, e.var, e.bound, e.monoid, [ms(s) for s in e.body_stmts], me(e.result)))
        return fn(e)

    def ms(s: Stmt) -> Stmt:
        if isinstance(s, ParStmt):
            return ParStmt(s.node_id, s.var, s.bound, [ms(x) for x in s.body])
        if isinstance(s, ForStmt):
            return ForStmt(s.node_id, s.var, s.bound, [ms(x) for x in s.body])
        if isinstance(s, IfStmt):
            return IfStmt(s.node_id, me(s.cond), [ms(x) for x in s.then_body], [ms(x) for x in s.else_body])
        if isinstance(s, LetStmt):
            return LetStmt(list(s.targets), me(s.rhs))
        if isinstance(s, StoreStmt):
            return StoreStmt(s.node_id, s.target, [me(ix) for ix in s.indices], me(s.rhs), s.is_atomic)
        return s

    return BeanProgram(
        prog.name, list(prog.inputs), list(prog.outputs), [ms(s) for s in prog.body],
        states=list(prog.states), oracles=list(prog.oracles),
    )


def apply_transform_seq(prog: BeanProgram, seq: TransformSeq) -> BeanProgram:
    """Apply an ordered sequence of algebraic rewrite steps to a BeanProgram."""
    cur = prog
    for step in seq.steps:
        seen = [0]
        if step.rule == "commute_binop":
            def rw(e: Expr) -> Expr:
                if isinstance(e, BinOp) and e.op in ("+", "*") and e.lhs != e.rhs:
                    idx = seen[0]; seen[0] += 1
                    if idx == step.site_idx:
                        return BinOp(e.op, e.rhs, e.lhs)
                return e
            cur = _map_expr_tree(cur, rw)
        elif step.rule == "rsqrt_to_inv_sqrt":
            def rw2(e: Expr) -> Expr:
                if isinstance(e, UnaryOp) and e.op == "rsqrt":
                    idx = seen[0]; seen[0] += 1
                    if idx == step.site_idx:
                        return BinOp("/", NumLit(1.0), UnaryOp("sqrt", e.arg))
                return e
            cur = _map_expr_tree(cur, rw2)
        elif step.rule == "inv_sqrt_to_rsqrt":
            def rw3(e: Expr) -> Expr:
                if isinstance(e, BinOp) and e.op == "/" and isinstance(e.lhs, NumLit) and e.lhs.value == 1.0 and isinstance(e.rhs, UnaryOp) and e.rhs.op == "sqrt":
                    idx = seen[0]; seen[0] += 1
                    if idx == step.site_idx:
                        return UnaryOp("rsqrt", e.rhs.arg)
                return e
            cur = _map_expr_tree(cur, rw3)
        else:
            raise BeanCompileError(f"Unknown algebraic transform rule {step.rule!r}")
    return cur


def discover_transform_schema(prog: BeanProgram) -> List[TransformStep]:
    """Dynamically enumerate all valid single-step algebraic rewrites for any BeanProgram."""
    avail: List[TransformStep] = []
    counts = {"commute": 0, "rsqrt": 0, "inv_sqrt": 0}

    def scan(e: Expr) -> Expr:
        if isinstance(e, BinOp) and e.op in ("+", "*") and e.lhs != e.rhs:
            avail.append(TransformStep("commute_binop", counts["commute"], True))
            counts["commute"] += 1
        if isinstance(e, UnaryOp) and e.op == "rsqrt":
            avail.append(TransformStep("rsqrt_to_inv_sqrt", counts["rsqrt"], True))
            counts["rsqrt"] += 1
        if isinstance(e, BinOp) and e.op == "/" and isinstance(e.lhs, NumLit) and e.lhs.value == 1.0 and isinstance(e.rhs, UnaryOp) and e.rhs.op == "sqrt":
            avail.append(TransformStep("inv_sqrt_to_rsqrt", counts["inv_sqrt"], True))
            counts["inv_sqrt"] += 1
        return e

    _map_expr_tree(prog, scan)
    return avail


# ============================================================================
# 3. Explicit Schedule Validity Constraints & Hardware Limits
# ============================================================================

@dataclass(frozen=True)
class HardwareLimits:
    max_smem_bytes: int = 49152         # 48 KB default (64 KB on ROCm LDS, 96 KB opt-in on Ampere+)
    max_threads_per_cta: int = 1024
    max_spill_bytes: int = 0
    supported_wave_sizes: Optional[Tuple[int, ...]] = None
    hw: Optional[GpuHardwareInfo] = None

    @staticmethod
    def for_target(target: str, hw: Optional[GpuHardwareInfo] = None) -> HardwareLimits:
        if target == "rocm":
            info = hw or detect_gpu_hardware("rocm")
            return HardwareLimits(
                max_smem_bytes=info.max_smem_bytes,
                max_threads_per_cta=info.max_threads_per_cta,
                max_spill_bytes=0,
                supported_wave_sizes=info.supported_wave_sizes if info.available else (64, 32),
                hw=hw,
            )
        if target == "cuda":
            info = hw or detect_gpu_hardware("cuda")
            return HardwareLimits(
                max_smem_bytes=info.max_smem_per_block_optin if (hw is not None or info.available) else 49152,
                max_threads_per_cta=info.max_threads_per_cta,
                max_spill_bytes=0,
                supported_wave_sizes=(32,),
                hw=hw,
            )
        return HardwareLimits(hw=hw)


@dataclass
class ValidityResult:
    valid: bool
    violations: List[str]
    smem_bytes: int
    threads_per_cta: int
    canonical_q: List[int]
    kir_fingerprint: str = ""
    resource_estimate: Optional[ResourceEstimate] = None


def check_schedule_validity(
    tp: TypedProgram,
    schema: ScheduleSchema,
    q: List[int],
    limits: HardwareLimits = HardwareLimits(),
    hw: Optional[GpuHardwareInfo] = None,
) -> ValidityResult:
    """Explicitly validate any schedule vector `q` against structural and hardware constraints."""
    violations: List[str] = []
    valid_dims = {schema.dim}
    if schema.legacy_v02_dim is not None:
        valid_dims.add(schema.legacy_v02_dim)
    if len(q) not in valid_dims:
        return ValidityResult(False, [f"len(q)={len(q)} != schema.dim={schema.dim}"], 0, 0, [])
    for d, (val, knob) in enumerate(zip(q, schema.knobs)):
        if val < 0 or val >= knob.limit:
            violations.append(f"q[{d}] ({knob.key})={val} out of [0, {knob.limit})")
    if violations:
        return ValidityResult(False, violations, 0, 0, [])

    q_canon = schema.canonicalize(q)
    sched = schema.unpack(q_canon)
    km = lower_typed_program(tp, schema.target, sched, q_canon)
    fp = kernel_ir_fingerprint(km)
    res_est: Optional[ResourceEstimate] = None

    if schema.target in ("cuda", "rocm"):
        ws = km.launch.warp_size
        ws_err = validate_wave_size_compat(schema.target, ws, limits.supported_wave_sizes)
        if ws_err is not None:
            violations.append(ws_err)
        if km.launch.threads_per_cta > limits.max_threads_per_cta:
            violations.append(f"threads_per_cta={km.launch.threads_per_cta} > {limits.max_threads_per_cta}")
        if schema.target == "rocm" and ws > 0 and (km.launch.threads_per_cta % ws) != 0:
            violations.append(
                f"threads_per_cta={km.launch.threads_per_cta} is not a multiple of ROCm wave_size={ws}"
            )
        if "p0.block_size" in sched and ws > 0 and (int(sched["p0.block_size"]) % ws) != 0:
            violations.append(
                f"block_size={sched['p0.block_size']} is not a multiple of wave_size={ws}"
            )
        if km.launch.dynamic_smem_bytes > limits.max_smem_bytes:
            violations.append(f"dynamic_smem_bytes={km.launch.dynamic_smem_bytes} > {limits.max_smem_bytes}")
        if "p0.tile_m" in sched and "p0.warps" in sched:
            if int(sched["p0.tile_m"]) < int(sched["p0.warps"]):
                violations.append(f"tile_m={sched['p0.tile_m']} < warps={sched['p0.warps']} (idle warps)")
        # Multi-warp TC geometry & pre-NVRTC resource check
        mma_modes = [v for kk, v in sched.items() if kk.endswith(".mma_mode")]
        if mma_modes and any(m == "tc_mma" for m in mma_modes):
            tm_vals = [int(v) for kk, v in sched.items() if kk.endswith(".tile_m")]
            tn_vals = [int(v) for kk, v in sched.items() if kk.endswith(".tile_n")]
            wm_vals = [int(v) for kk, v in sched.items() if kk.endswith(".warps_m")]
            wn_vals = [int(v) for kk, v in sched.items() if kk.endswith(".warps_n")]
            if tm_vals and wm_vals and (tm_vals[0] // 16 < wm_vals[0] or (tm_vals[0] // 16) % wm_vals[0] != 0):
                violations.append(f"tile_m={tm_vals[0]} not divisible by warps_m={wm_vals[0]}*16")
            if tn_vals and wn_vals and (tn_vals[0] // 8 < wn_vals[0] or (tn_vals[0] // 8) % wn_vals[0] != 0):
                violations.append(f"tile_n={tn_vals[0]} not divisible by warps_n={wn_vals[0]}*8")
        eff_hw = hw if hw is not None else limits.hw
        if eff_hw is not None:
            res_est = estimate_kernel_resources(km, eff_hw)
            if not res_est.fits_hardware:
                for vmsg in res_est.violations:
                    if vmsg not in violations:
                        violations.append(vmsg)

    return ValidityResult(
        valid=(len(violations) == 0),
        violations=violations,
        smem_bytes=km.launch.dynamic_smem_bytes,
        threads_per_cta=km.launch.threads_per_cta,
        canonical_q=q_canon,
        kir_fingerprint=fp,
        resource_estimate=res_est,
    )


class ScheduleDedupCache:
    """Deduplicates equivalent schedules by canonical vector and executable KernelIR fingerprint."""

    def __init__(self) -> None:
        self._by_canon: Dict[Tuple[int, ...], str] = {}
        self._by_fp: Dict[str, Any] = {}
        self.hits_canon: int = 0
        self.hits_fp: int = 0
        self.misses: int = 0

    def lookup_or_eval(
        self,
        tp: TypedProgram,
        schema: ScheduleSchema,
        q: List[int],
        eval_fn: Callable[[KernelModule, List[int], str], Any],
    ) -> Tuple[Any, bool]:
        """Return `(result, was_cached)`. Avoids re-evaluating identical executable KernelIR."""
        q_c = schema.canonicalize(q)
        ck = tuple(q_c)
        if ck in self._by_canon:
            self.hits_canon += 1
            return self._by_fp[self._by_canon[ck]], True
        sched = schema.unpack(q_c)
        km = lower_typed_program(tp, schema.target, sched, q_c)
        fp = kernel_ir_fingerprint(km)
        self._by_canon[ck] = fp
        if fp in self._by_fp:
            self.hits_fp += 1
            return self._by_fp[fp], True
        self.misses += 1
        res = eval_fn(km, q_c, fp)
        self._by_fp[fp] = res
        return res, False


def mutate_schedule_local(
    q: List[int],
    schema: ScheduleSchema,
    rng: Any,
    tp: Optional[TypedProgram] = None,
    limits: Optional[HardwareLimits] = None,
    max_attempts: int = 16,
) -> List[int]:
    """Locality-preserving schedule mutation: perturbs 1-2 active coordinates by +-1 ordinal step,
    retaining hardware validity when `tp` and `limits` are supplied."""
    base = schema.canonicalize(q)
    if schema.dim == 0:
        return base
    for _ in range(max_attempts):
        cand = list(base)
        n_steps = 1 if rng.random() < 0.75 else min(2, schema.dim)
        idxs = rng.sample(range(schema.dim), n_steps)
        for idx in idxs:
            lim = schema.knobs[idx].limit
            if lim <= 1:
                continue
            delta = rng.choice((-1, 1))
            nv = cand[idx] + delta
            if nv < 0 or nv >= lim:
                nv = cand[idx] - delta
            cand[idx] = max(0, min(lim - 1, nv))
        cand_c = schema.canonicalize(cand)
        if cand_c == base:
            continue
        if tp is not None and limits is not None:
            vr = check_schedule_validity(tp, schema, cand_c, limits)
            if not vr.valid:
                continue
        return cand_c
    return base


def audit_schedule_diversity(
    tp: TypedProgram,
    schema: ScheduleSchema,
    n_samples: int = 200,
    seed: int = 42,
    limits: Optional[HardwareLimits] = None,
    hw: Optional[GpuHardwareInfo] = None,
) -> Dict[str, Any]:
    """Audit actual schedule-space diversity: distinct canonical vectors, executable KernelIR
    fingerprints, and emitted target source hashes across `n_samples` sampled schedules."""
    import random as _rnd
    from bean_emit import emit_cpu, emit_cuda, emit_rocm

    rng = _rnd.Random(seed)
    lim = limits or HardwareLimits.for_target(schema.target, hw)
    emitter = {"cuda": emit_cuda, "rocm": emit_rocm, "cpu": emit_cpu}[schema.target]

    valid_cnt = 0
    canon_set: set[Tuple[int, ...]] = set()
    fp_set: set[str] = set()
    code_hash_set: set[str] = set()
    invalid_reasons: Dict[str, int] = {}

    for i in range(n_samples):
        if i == 0:
            q = schema.default_vector()
        elif i == 1:
            q = schema.recommended_high_perf_vector(hw)
        else:
            q = [rng.randrange(k.limit) for k in schema.knobs]
        vr = check_schedule_validity(tp, schema, q, lim, hw=hw)
        if not vr.valid:
            key = vr.violations[0].split("=")[0] if vr.violations else "invalid"
            invalid_reasons[key] = invalid_reasons.get(key, 0) + 1
            continue
        valid_cnt += 1
        canon_set.add(tuple(vr.canonical_q))
        fp_set.add(vr.kir_fingerprint)
        km = lower_typed_program(tp, schema.target, schema.unpack(vr.canonical_q), vr.canonical_q)
        code = emitter(km, f"bean_{tp.program.name}_{schema.target}")
        code_hash_set.add(hashlib.sha256(code.encode("utf-8")).hexdigest()[:16])

    return {
        "program": tp.program.name,
        "target": schema.target,
        "schema_dim": schema.dim,
        "pruned_knobs": list(schema.pruned_knobs),
        "n_samples": n_samples,
        "valid_samples": valid_cnt,
        "distinct_canonical_q": len(canon_set),
        "distinct_kir_fingerprints": len(fp_set),
        "distinct_emitted_kernels": len(code_hash_set),
        "dedup_ratio": (float(valid_cnt) / float(len(fp_set))) if fp_set else 0.0,
        "invalid_reasons": invalid_reasons,
    }


def schema_to_dict(schema: ScheduleSchema) -> Dict[str, Any]:
    return {
        "program": schema.program_name,
        "target": schema.target,
        "dim": schema.dim,
        "knobs": [
            {"key": k.key, "values": k.values, "default_idx": k.default_idx, "scope": k.scope}
            for k in schema.knobs
        ],
        "pruned_knobs": list(schema.pruned_knobs),
    }


# ============================================================================
# 4. Campaign-Scoped Mathematical Immutability (`CompilationCampaign`)
# ============================================================================

@dataclass(frozen=True)
class NumericalContract:
    max_abs_err: float = 1e-3
    require_zero_spill: bool = True
    require_exact_transforms: bool = True


@dataclass
class CandidateEvalResult:
    """Structured result from independent campaign evaluation against frozen `typed_spec`."""

    passed: bool
    status: str  # 'PASS' | 'SPEC_MISMATCH' | 'DOMAIN_VIOLATION' | 'SIGNATURE_MISMATCH' | 'INVALID_SCHEDULE' | 'COMPILE_FAIL' | 'HARDWARE_GATE_FAIL'
    spec_hash: str
    candidate_hash: str
    max_abs_err: float
    per_output_err: Dict[str, float] = field(default_factory=dict)
    domain_fault: Optional[str] = None
    fitness_penalty: float = 0.0
    detail: str = ""
    target_reports: Dict[str, Any] = field(default_factory=dict)


class CompilationCampaign:
    """Pins a mathematical AST (`spec_hash`), numerical contract, and input domains for ONE campaign.

    Inside this campaign, the pinned spec and domains are stored as hash-verified frozen JSON
    and reconstructed fresh on every access/evaluation — mutating returned `spec` or `typed_spec`
    objects cannot corrupt the campaign, and tampering with the frozen serialization fails SHA-256
    integrity verification before use. Higher-level meta-evolution remains free to mutate or
    synthesize arbitrary new `BeanProgram` ASTs and instantiate a fresh `CompilationCampaign`.
    """

    _IMMUTABLE_ATTRS = frozenset({
        "_frozen_spec_json",
        "_frozen_spec_sha256",
        "_spec_hash",
        "_frozen_domains_json",
        "_frozen_domains_sha256",
        "_target",
        "_contract",
        "_hw_limits",
        "spec",
        "typed_spec",
        "spec_hash",
        "input_domains",
        "target",
        "contract",
        "hw_limits",
    })

    def __init__(
        self,
        spec: BeanProgram,
        target: str = "cuda",
        contract: NumericalContract = NumericalContract(),
        hw_limits: HardwareLimits = HardwareLimits(),
        input_domains: Optional[Dict[str, IntDomain]] = None,
    ):
        object.__setattr__(self, "_frozen_ready", False)
        spec_json = json.dumps(program_to_dict(spec), sort_keys=True)
        spec_sha256 = hashlib.sha256(spec_json.encode("utf-8")).hexdigest()
        spec_copy = program_from_dict(json.loads(spec_json))
        typed_copy = typecheck_program(spec_copy)

        dom_dict = {k: v.to_dict() for k, v in (input_domains or {}).items()}
        dom_json = json.dumps(dom_dict, sort_keys=True)
        dom_sha256 = hashlib.sha256(dom_json.encode("utf-8")).hexdigest()

        object.__setattr__(self, "_frozen_spec_json", spec_json)
        object.__setattr__(self, "_frozen_spec_sha256", spec_sha256)
        object.__setattr__(self, "_spec_hash", spec_sha256[:16])
        object.__setattr__(self, "_frozen_domains_json", dom_json)
        object.__setattr__(self, "_frozen_domains_sha256", dom_sha256)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_contract", contract)
        object.__setattr__(self, "_hw_limits", hw_limits)
        object.__setattr__(self, "schedule_schema", derive_schedule_schema(typed_copy, target=target, prune_inactive=True))
        object.__setattr__(self, "transform_schema", discover_transform_schema(spec_copy))
        object.__setattr__(self, "_frozen_ready", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen_ready", False) and name in self._IMMUTABLE_ATTRS:
            raise AttributeError(f"CompilationCampaign attribute {name!r} is immutable")
        object.__setattr__(self, name, value)

    def _reconstruct_verified_spec(self) -> Tuple[BeanProgram, TypedProgram]:
        """Reconstruct fresh (BeanProgram, TypedProgram) from frozen JSON after SHA-256 verification."""
        actual_sha = hashlib.sha256(self._frozen_spec_json.encode("utf-8")).hexdigest()
        if actual_sha != self._frozen_spec_sha256 or actual_sha[:16] != self._spec_hash:
            raise BeanCompileError(
                f"Campaign spec integrity failure: frozen JSON SHA-256 {actual_sha[:16]} != expected {self._spec_hash}"
            )
        prog = program_from_dict(json.loads(self._frozen_spec_json))
        if math_spec_hash(prog) != self._spec_hash:
            raise BeanCompileError("Campaign reconstructed spec hash mismatch")
        return prog, typecheck_program(prog)

    def _reconstruct_verified_domains(self) -> Dict[str, IntDomain]:
        actual_sha = hashlib.sha256(self._frozen_domains_json.encode("utf-8")).hexdigest()
        if actual_sha != self._frozen_domains_sha256:
            raise BeanCompileError("Campaign input_domains integrity failure: frozen JSON SHA-256 mismatch")
        raw = json.loads(self._frozen_domains_json)
        return {k: IntDomain.from_dict(v) for k, v in raw.items()}

    @property
    def spec_hash(self) -> str:
        return self._spec_hash

    @property
    def canonical_spec_hash(self) -> str:
        """Semantic canonical hash of the frozen spec (invariant to dead code / renaming / folding)."""
        prog, _ = self._reconstruct_verified_spec()
        return canonical_program_hash(prog)

    @property
    def target(self) -> str:
        return self._target

    @property
    def contract(self) -> NumericalContract:
        return self._contract

    @property
    def hw_limits(self) -> HardwareLimits:
        return self._hw_limits

    @property
    def spec(self) -> BeanProgram:
        prog, _ = self._reconstruct_verified_spec()
        return prog

    @property
    def typed_spec(self) -> TypedProgram:
        _, tp = self._reconstruct_verified_spec()
        return tp

    @property
    def input_domains(self) -> Dict[str, IntDomain]:
        return self._reconstruct_verified_domains()

    def materialize(
        self,
        q_vec: List[int],
        transforms: Optional[TransformSeq] = None,
    ) -> Tuple[KernelModule, ValidityResult, str]:
        """Validate transforms + schedule under campaign constraints and lower to KernelModule."""
        spec_prog, _ = self._reconstruct_verified_spec()
        tseq = transforms or TransformSeq()
        if self.contract.require_exact_transforms:
            for st in tseq.steps:
                if not st.preserves_exact_real:
                    raise BeanCompileError(f"Campaign forbids non-exact transform {st.rule!r}")
        prog_t = apply_transform_seq(spec_prog, tseq)
        tp_t = typecheck_program(prog_t)
        schema_t = derive_schedule_schema(tp_t, target=self.target, prune_inactive=True)
        val = check_schedule_validity(tp_t, schema_t, q_vec, self.hw_limits)
        if not val.valid:
            raise BeanCompileError(f"Invalid schedule for campaign {self.spec_hash}: {val.violations}")
        km = lower_typed_program(tp_t, self.target, schema_t.unpack(val.canonical_q), val.canonical_q)
        return km, val, kernel_ir_fingerprint(km)

    def evaluate_candidate(
        self,
        candidate: Union[BeanProgram, GBeanFile],
        dim_cases: List[Tuple[str, Dict[str, int], bool]],
        q_vec: Optional[List[int]] = None,
        targets: Optional[Tuple[str, ...]] = None,
        check_lean: bool = True,
        ast_only: bool = False,
        verify_mode: str = "standard",
        fp_contract: str = "auto",
        hw_contract: str = "auto",
    ) -> CandidateEvalResult:
        """Independently verify and score ANY candidate against this campaign's frozen spec.

        Reconstructs and hash-verifies `typed_spec` and `input_domains` from frozen JSON
        before use, rejects empty `dim_cases`, empty hardware `targets`, and unspecified
        integer tensor domains, catches all numerical domain faults via `interpret_bean_safe()`,
        and returns a finite fitness penalty on failure.
        """
        # 1. Reconstruct and SHA-256 verify frozen task spec and integer domains
        if verify_mode not in ("standard", "strict_v1"):
            raise BeanCompileError(f"Unsupported verify_mode {verify_mode!r}; expected 'standard' or 'strict_v1'")
        if verify_mode == "strict_v1" and ast_only:
            raise BeanCompileError(
                "Strict Lean 4 verification (verify_mode='strict_v1') cannot run with ast_only=True (fail-closed)"
            )
        _, spec_tp = self._reconstruct_verified_spec()
        domains = self._reconstruct_verified_domains()

        # 2. Reject empty verification cases and empty/invalid hardware target lists
        if not dim_cases:
            raise BeanCompileError("Campaign evaluation requires at least one non-empty dimension case")
        for label, dims, _spike in dim_cases:
            if not dims or any(int(v) <= 0 for v in dims.values()):
                raise BeanCompileError(f"Campaign evaluation case {label!r} must have positive dimensions, got {dims}")

        eval_targets: Tuple[str, ...] = ()
        if not ast_only:
            eval_targets = (self.target,) if targets is None else tuple(targets)
            if not eval_targets:
                raise BeanCompileError("Hardware evaluation mode requires at least one target ('cuda', 'rocm', or 'cpu')")
            for t in eval_targets:
                if t not in ("cuda", "rocm", "cpu"):
                    raise BeanCompileError(f"Unsupported hardware target {t!r}")

        # 3. Require explicit task-defined IntDomain for every i32 tensor input
        for p in spec_tp.program.inputs:
            if p.shape and p.dtype == "i32" and p.name not in domains:
                raise BeanCompileError(
                    f"Campaign evaluation requires an explicit IntDomain for integer input tensor {p.name!r}"
                )

        try:
            cand_prog = candidate.program if isinstance(candidate, GBeanFile) else candidate
            cand_tp = typecheck_program(cand_prog)
        except BeanCompileError as err:
            return CandidateEvalResult(
                passed=False,
                status="COMPILE_FAIL",
                spec_hash=self.spec_hash,
                candidate_hash="",
                max_abs_err=float("inf"),
                fitness_penalty=1e7,
                detail=str(err),
            )

        cand_hash = math_spec_hash(cand_prog)
        sig_err = check_signature_match(cand_tp, spec_tp)
        if sig_err is not None:
            return CandidateEvalResult(
                passed=False,
                status="SIGNATURE_MISMATCH",
                spec_hash=self.spec_hash,
                candidate_hash=cand_hash,
                max_abs_err=float("inf"),
                fitness_penalty=1e7,
                detail=sig_err,
            )

        # 4. Evaluate numerical totality and per-output error against frozen `spec_tp`
        worst_per_out: Dict[str, float] = {p.name: 0.0 for p in spec_tp.program.outputs}
        for idx, (label, dims, spike) in enumerate(dim_cases):
            inputs = generate_inputs(
                spec_tp,
                dims,
                seed=101 + idx * 97,
                spike=spike,
                input_domains=domains,
                require_int_domains=True,
            )
            spec_out = interpret_bean_safe(spec_tp, inputs, dims)
            if not spec_out.ok:
                return CandidateEvalResult(
                    passed=False,
                    status="DOMAIN_VIOLATION",
                    spec_hash=self.spec_hash,
                    candidate_hash=cand_hash,
                    max_abs_err=float("inf"),
                    domain_fault=spec_out.domain_fault,
                    fitness_penalty=spec_out.fitness_penalty,
                    detail=f"Campaign spec domain violation on case {label}: {spec_out.detail}",
                )
            cand_out = interpret_bean_safe(cand_tp, inputs, dims)
            if not cand_out.ok:
                return CandidateEvalResult(
                    passed=False,
                    status="DOMAIN_VIOLATION",
                    spec_hash=self.spec_hash,
                    candidate_hash=cand_hash,
                    max_abs_err=float("inf"),
                    domain_fault=cand_out.domain_fault,
                    fitness_penalty=cand_out.fitness_penalty,
                    detail=f"Candidate domain violation on case {label}: {cand_out.detail}",
                )
            for out_name, svals in spec_out.outputs.items():
                cvals = cand_out.outputs[out_name]
                err = max((abs(a - b) for a, b in zip(cvals, svals)), default=0.0)
                if err > worst_per_out[out_name]:
                    worst_per_out[out_name] = err

        ast_max_err = max(worst_per_out.values(), default=0.0)
        if ast_only:
            if ast_max_err > self.contract.max_abs_err:
                return CandidateEvalResult(
                    passed=False,
                    status="SPEC_MISMATCH",
                    spec_hash=self.spec_hash,
                    candidate_hash=cand_hash,
                    max_abs_err=ast_max_err,
                    per_output_err=worst_per_out,
                    fitness_penalty=1e4 + min(ast_max_err, 1e6),
                    detail=f"AST max_abs_err={ast_max_err:.6e} > tol={self.contract.max_abs_err:.6e}",
                )
            return CandidateEvalResult(
                passed=True,
                status="PASS",
                spec_hash=self.spec_hash,
                candidate_hash=cand_hash,
                max_abs_err=ast_max_err,
                per_output_err=worst_per_out,
                fitness_penalty=0.0,
            )

        sched_str = ""
        if q_vec is not None:
            cand_schema = derive_schedule_schema(cand_tp, target=self.target, prune_inactive=True)
            vr = check_schedule_validity(cand_tp, cand_schema, q_vec, self.hw_limits)
            if not vr.valid:
                return CandidateEvalResult(
                    passed=False,
                    status="INVALID_SCHEDULE",
                    spec_hash=self.spec_hash,
                    candidate_hash=cand_hash,
                    max_abs_err=ast_max_err,
                    per_output_err=worst_per_out,
                    fitness_penalty=1e5,
                    detail="; ".join(vr.violations),
                )
            sched_dict = cand_schema.unpack(vr.canonical_q)
            sched_str = ",".join(f"{k}={v}" for k, v in sched_dict.items())

        from bean_resources import find_runtime_dir

        runtime_dir = str(find_runtime_dir(anchor=__file__))
        if runtime_dir not in sys.path:
            sys.path.insert(0, runtime_dir)
        from bean_verify import verify_against_spec

        with tempfile.TemporaryDirectory(prefix="bean_camp_eval_") as td:
            if isinstance(candidate, GBeanFile):
                cand_path = Path(td) / f"{cand_prog.name}.gbean"
                cand_path.write_text(format_gbean_file(candidate), encoding="utf-8")
            else:
                cand_path = Path(td) / f"{cand_prog.name}.bean"
                cand_path.write_text(format_bean(cand_prog), encoding="utf-8")

            rep = verify_against_spec(
                candidate_path=str(cand_path),
                frozen_spec_tp=spec_tp,
                dim_cases=dim_cases,
                targets=eval_targets,
                tol=self.contract.max_abs_err,
                sched=sched_str,
                check_lean=check_lean,
                input_domains=domains,
                verify_mode=verify_mode,
                fp_contract=fp_contract,
                hw_contract=hw_contract,
            )

        hw_err = float(rep.get("max_abs_err", ast_max_err))
        status = str(rep.get("status", "PASS" if rep.get("passed") else "HARDWARE_GATE_FAIL"))
        if status == "COMPILE_OR_LEAN_FAIL":
            status = "COMPILE_FAIL"
        return CandidateEvalResult(
            passed=bool(rep.get("passed", False)),
            status=status,
            spec_hash=self.spec_hash,
            candidate_hash=cand_hash,
            max_abs_err=max(hw_err, ast_max_err) if status == "SPEC_MISMATCH" else hw_err,
            per_output_err=worst_per_out,
            domain_fault=rep.get("domain_fault"),
            fitness_penalty=float(rep.get("fitness_penalty", 0.0)),
            detail=str(rep.get("detail", "")),
            target_reports=rep.get("cases", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec_hash": self.spec_hash,
            "spec_sha256": self._frozen_spec_sha256,
            "spec": json.loads(self._frozen_spec_json),
            "input_domains": json.loads(self._frozen_domains_json),
            "target": self.target,
            "schedule_schema": schema_to_dict(self.schedule_schema),
            "transform_schema": [t.to_dict() for t in self.transform_schema],
            "contract": {
                "max_abs_err": self.contract.max_abs_err,
                "require_zero_spill": self.contract.require_zero_spill,
                "require_exact_transforms": self.contract.require_exact_transforms,
            },
        }
