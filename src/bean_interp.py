"""Generic IEEE-FP64 AST Interpreter — Independent Numerical Reference Oracle.

Executes ANY type-checked BeanProgram directly from its AST in float64 with zero
operator-specific logic. Preserves ordinary mathematical semantics (never silently
clamps log/sqrt/rsqrt/div), while `interpret_bean_safe()` catches all numerical
domain faults (`div_by_zero`, `log_domain`, `sqrt_domain`, `rsqrt_domain`,
`exp_overflow`, `nonfinite_intermediate`, `nonfinite_output`, `oob_index`) and
returns a structured `EvalOutcome` with a finite evolutionary fitness penalty.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import random
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from bean_ast import (
    BeanCompileError, BinOp, ContractExpr, Expr, ForStmt, GatherExpr, IfStmt,
    IndexExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr, ParStmt, PopOpExpr,
    RandExpr, SafeIdxExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp,
    VarRef,
)
from bean_typecheck import MonoidInfo, TypedProgram


# Finite deterministic fitness penalties for numerical domain and budget violations
DOMAIN_FAULT_PENALTIES: Dict[str, float] = {
    "div_by_zero": 1e6,
    "log_domain": 1e6,
    "sqrt_domain": 1e6,
    "rsqrt_domain": 1e6,
    "exp_overflow": 1e6,
    "nonfinite_intermediate": 1e6,
    "nonfinite_output": 1e6,
    "oob_index": 2e6,
    "step_budget_exceeded": 1.5e6,
    "oracle_budget_exceeded": 1.5e6,
    "state_budget_exceeded": 1.5e6,
    "wall_budget_exceeded": 1.5e6,
    "invalid_pc": 2.0e6,
}


@dataclass(frozen=True)
class ResourceBudget:
    """Enforced execution resource budget for stateful/algorithmic Bean programs."""

    max_steps: int = 200_000
    max_oracle_evals: int = 2_000
    max_state_bytes: int = 16 * 1024 * 1024
    max_wall_ms: float = 5_000.0

    def validate(self) -> None:
        if self.max_steps <= 0 or self.max_oracle_evals < 0 or self.max_state_bytes <= 0 or self.max_wall_ms <= 0:
            raise BeanCompileError(f"Invalid non-positive ResourceBudget: {self}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "max_oracle_evals": self.max_oracle_evals,
            "max_state_bytes": self.max_state_bytes,
            "max_wall_ms": self.max_wall_ms,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> ResourceBudget:
        return ResourceBudget(
            max_steps=int(d.get("max_steps", 200_000)),
            max_oracle_evals=int(d.get("max_oracle_evals", 2_000)),
            max_state_bytes=int(d.get("max_state_bytes", 16 * 1024 * 1024)),
            max_wall_ms=float(d.get("max_wall_ms", 5_000.0)),
        )


def prng_mix32(seed: int, stream: int, step: int) -> int:
    """Bit-exact counter-based PRNG matching Lean `Bean.prngMix32` and C++/CUDA."""
    z = (
        (int(seed) & 0xFFFFFFFF)
        ^ (((int(stream) & 0xFFFFFFFF) * 0x9E3779B9) & 0xFFFFFFFF)
        ^ (((int(step) & 0xFFFFFFFF) * 0x85EBCA6B) & 0xFFFFFFFF)
    )
    z = (z + 0x9E3779B9) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    z = (z ^ (z >> 16)) & 0xFFFFFFFF
    return z


def prng_u01(seed: int, stream: int, step: int) -> float:
    """Strictly open (0, 1) reproducible uniform draw."""
    h = prng_mix32(seed, stream, step)
    return ((h >> 8) + 0.5) / 16777216.0


def prng_norm(seed: int, stream: int, step: int) -> float:
    """Reproducible standard normal N(0, 1) via Box-Muller on counter-based uniforms."""
    s2 = (int(step) * 2) & 0xFFFFFFFF
    u1 = prng_u01(seed, stream, s2)
    u2 = prng_u01(seed, stream, (s2 + 1) & 0xFFFFFFFF)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(6.283185307179586 * u2)


def prng_idx(seed: int, stream: int, step: int, bound: int) -> int:
    if bound <= 0:
        raise BeanNumericalDomainError("oob_index", f"rand_idx bound must be > 0, got {bound}")
    return prng_mix32(seed, stream, step) % bound


class BeanNumericalDomainError(Exception):
    """Raised by strict `interpret_bean()` on mathematical domain or non-finite faults."""

    def __init__(self, fault: str, detail: str):
        super().__init__(f"[{fault}] {detail}")
        self.fault = fault
        self.detail = detail


@dataclass
class EvalOutcome:
    """Total, exception-free result from `interpret_bean_safe()`."""

    ok: bool
    outputs: Dict[str, List[float]] = field(default_factory=dict)
    domain_fault: Optional[str] = None
    detail: str = ""
    nonfinite_count: int = 0
    fitness_penalty: float = 0.0
    steps_used: int = 0
    oracle_evals_used: int = 0
    final_states: Dict[str, List[float]] = field(default_factory=dict)


def domain_fault_penalty(fault: Optional[str]) -> float:
    if fault is None:
        return 0.0
    return DOMAIN_FAULT_PENALTIES.get(fault, 1e6)


def tensor_size(shape: List[str], dims: Dict[str, int]) -> int:
    sz = 1
    for s in shape:
        sz *= int(s) if s.isdigit() else dims[s]
    return sz


def f32_to_bf16_u16(x: float) -> int:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 uint16."""
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_f32(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(h) & 0xFFFF) << 16))[0]


def f32_to_f16_u16(x: float) -> int:
    """Exact IEEE-754 round-to-nearest-even float32 -> binary16 uint16."""
    try:
        return struct.unpack("<H", struct.pack("<e", float(x)))[0]
    except OverflowError as exc:
        raise BeanNumericalDomainError("nonfinite_overflow", f"f16 overflow on {x}") from exc


def f16_u16_to_f32(h: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", int(h) & 0xFFFF))[0])


def quantize_f16(x: float) -> float:
    return _check_finite(f16_u16_to_f32(f32_to_f16_u16(x)), f"f16({x})", fault="nonfinite_overflow")


def quantize_bf16(x: float) -> float:
    return _check_finite(bf16_u16_to_f32(f32_to_bf16_u16(x)), f"bf16({x})", fault="nonfinite_overflow")


@dataclass(frozen=True)
class IntDomain:
    """Explicit task-defined domain [low, high) for an `i32` input tensor."""

    low: int = 0
    high_dim: Optional[str] = None
    high_val: Optional[int] = None
    include_boundaries: bool = True

    def resolve_bounds(self, dims: Dict[str, int]) -> Tuple[int, int]:
        if self.high_dim is not None and self.high_val is not None:
            raise BeanCompileError("IntDomain cannot specify both high_dim and high_val")
        if self.high_dim is not None:
            if self.high_dim not in dims:
                raise BeanCompileError(f"IntDomain high_dim {self.high_dim!r} not in dims {sorted(dims.keys())}")
            hi = int(dims[self.high_dim])
        elif self.high_val is not None:
            hi = int(self.high_val)
        else:
            raise BeanCompileError("IntDomain must specify either high_dim or high_val")
        lo = int(self.low)
        if hi <= lo:
            raise BeanCompileError(f"Empty IntDomain [{lo}, {hi})")
        return lo, hi

    def to_dict(self) -> Dict[str, Any]:
        return {
            "low": self.low,
            "high_dim": self.high_dim,
            "high_val": self.high_val,
            "include_boundaries": self.include_boundaries,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> IntDomain:
        return IntDomain(
            low=int(d.get("low", 0)),
            high_dim=d.get("high_dim"),
            high_val=None if d.get("high_val") is None else int(d["high_val"]),
            include_boundaries=bool(d.get("include_boundaries", True)),
        )


def _infer_i32_compare_dim(tp: TypedProgram, tensor_name: str) -> Optional[str]:
    """Best-effort AST inference for non-campaign compiler tests: find loop dim compared with `tensor[...]`."""
    found: List[str] = []

    def walk_expr(e: Expr, loop_dims: Dict[str, str]) -> None:
        if isinstance(e, BinOp):
            if e.op in ("==", "!=", "<", "<=", ">", ">="):
                if isinstance(e.lhs, VarRef) and e.lhs.name in loop_dims and isinstance(e.rhs, IndexExpr) and e.rhs.tensor == tensor_name:
                    found.append(loop_dims[e.lhs.name])
                elif isinstance(e.rhs, VarRef) and e.rhs.name in loop_dims and isinstance(e.lhs, IndexExpr) and e.lhs.tensor == tensor_name:
                    found.append(loop_dims[e.rhs.name])
            walk_expr(e.lhs, loop_dims)
            walk_expr(e.rhs, loop_dims)
        elif isinstance(e, UnaryOp):
            walk_expr(e.arg, loop_dims)
        elif isinstance(e, MaskExpr):
            walk_expr(e.cond, loop_dims)
            walk_expr(e.true_val, loop_dims)
            walk_expr(e.false_val, loop_dims)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                walk_expr(el, loop_dims)
        elif isinstance(e, TileFoldExpr):
            ld = dict(loop_dims)
            ld[e.var] = e.bound
            for bs in e.body_stmts:
                walk_stmt(bs, ld)
            walk_expr(e.result, ld)

    def walk_stmt(s: Stmt, loop_dims: Dict[str, str]) -> None:
        if isinstance(s, ParStmt):
            ld = dict(loop_dims)
            ld[s.var] = s.bound
            for sub in s.body:
                walk_stmt(sub, ld)
        elif isinstance(s, LetStmt):
            walk_expr(s.rhs, loop_dims)
        elif isinstance(s, StoreStmt):
            walk_expr(s.rhs, loop_dims)

    for st in tp.program.body:
        walk_stmt(st, {})
    return found[0] if found else None


def generate_inputs(
    tp: TypedProgram,
    dims: Dict[str, int],
    seed: int,
    spike: bool = False,
    input_domains: Optional[Dict[str, IntDomain]] = None,
    require_int_domains: bool = False,
) -> Dict[str, Any]:
    """Deterministic generic input generator with explicit integer-tensor domain enforcement."""
    rng = random.Random(seed)
    inputs: Dict[str, Any] = {}
    domains = input_domains or {}
    for p in tp.program.inputs:
        if not p.shape:
            if p.dtype == "i32":
                if p.name in domains:
                    lo, hi = domains[p.name].resolve_bounds(dims)
                    inputs[p.name] = int(rng.randrange(lo, hi))
                elif "causal" in p.name or "flag" in p.name or "mode" in p.name:
                    inputs[p.name] = int(rng.randrange(0, 2))
                elif "group" in p.name or "div" in p.name:
                    inputs[p.name] = 2
                else:
                    inputs[p.name] = 1
            else:
                inputs[p.name] = 1e-5 if "eps" in p.name else 0.75
            continue
        sz = tensor_size(p.shape, dims)
        if p.dtype == "i32":
            if p.name in domains:
                dom = domains[p.name]
                lo, hi = dom.resolve_bounds(dims)
                inc_bounds = dom.include_boundaries
            elif require_int_domains:
                raise BeanCompileError(
                    f"Missing explicit task-defined IntDomain for integer input tensor {p.name!r}"
                )
            else:
                inferred = _infer_i32_compare_dim(tp, p.name)
                if inferred is not None and inferred in dims:
                    lo, hi = 0, int(dims[inferred])
                else:
                    non_shape = [dims[d] for d in tp.dims if d not in p.shape]
                    lo, hi = 0, (max(non_shape) if non_shape else 16)
                inc_bounds = True
            vals_i = [rng.randrange(lo, hi) for _ in range(sz)]
            if inc_bounds and sz > 0:
                span = hi - lo
                mandatory = [
                    lo,
                    hi - 1,
                    lo + span // 2,
                    min(lo + 1, hi - 1),
                    max(lo, hi - 2),
                ]
                for idx_b, bval in enumerate(mandatory[:sz]):
                    vals_i[idx_b] = bval
            inputs[p.name] = vals_i
        else:
            scale = 0.25 if tp.contracts else 1.0
            vals = [rng.gauss(0.0, scale) for _ in range(sz)]
            if spike and sz > 0:
                stride = dims[p.shape[-1]] if not p.shape[-1].isdigit() else int(p.shape[-1])
                rows = sz // max(stride, 1)
                for r in range(rows):
                    vals[r * stride + ((r * 29 + 13) % stride)] = (12.0 if (r & 1) else -12.0) * scale
            if p.dtype == "f16":
                vals = [quantize_f16(v) for v in vals]
            elif p.dtype == "bf16":
                vals = [quantize_bf16(v) for v in vals]
            inputs[p.name] = vals
    return inputs


def _flat_index(shape: List[str], dims: Dict[str, int], idxs: List[int]) -> int:
    off = 0
    for s, idx in zip(shape, idxs):
        d = int(s) if s.isdigit() else dims[s]
        if idx < 0 or idx >= d:
            raise BeanNumericalDomainError("oob_index", f"AST interpreter OOB: idx={idx} not in [0, {d})")
        off = off * d + idx
    return off


def _check_finite(val: float, ctx: str, fault: str = "nonfinite_intermediate") -> float:
    if not math.isfinite(val):
        raise BeanNumericalDomainError(fault, f"Non-finite value ({val}) produced by {ctx}")
    return val


def _lse_combine(
    s1: Optional[Tuple[float, float]], s2: Optional[Tuple[float, float]]
) -> Optional[Tuple[float, float]]:
    if s2 is None:
        return s1
    if s1 is None:
        return s2
    m1, l1 = s1
    m2, l2 = s2
    _check_finite(m1, "OnlineLSE.m1")
    _check_finite(l1, "OnlineLSE.l1")
    _check_finite(m2, "OnlineLSE.m2")
    _check_finite(l2, "OnlineLSE.l2")
    mn = m1 if m1 >= m2 else m2
    try:
        ln = l1 * math.exp(m1 - mn) + l2 * math.exp(m2 - mn)
    except OverflowError as exc:
        raise BeanNumericalDomainError("exp_overflow", f"OnlineLSE exp overflow: {exc}") from exc
    _check_finite(ln, "OnlineLSE.l")
    return (mn, ln)


def _online_softmax_combine(
    s1: Optional[Tuple[float, float, List[float]]],
    s2: Optional[Tuple[float, float, List[float]]],
) -> Optional[Tuple[float, float, List[float]]]:
    if s2 is None:
        return s1
    if s1 is None:
        return s2
    m1, l1, o1 = s1
    m2, l2, o2 = s2
    _check_finite(m1, "OnlineSoftmax.m1")
    _check_finite(l1, "OnlineSoftmax.l1")
    _check_finite(m2, "OnlineSoftmax.m2")
    _check_finite(l2, "OnlineSoftmax.l2")
    mn = m1 if m1 >= m2 else m2
    try:
        a1 = math.exp(m1 - mn)
        a2 = math.exp(m2 - mn)
    except OverflowError as exc:
        raise BeanNumericalDomainError("exp_overflow", f"OnlineSoftmax exp overflow: {exc}") from exc
    ln = _check_finite(l1 * a1 + l2 * a2, "OnlineSoftmax.l")
    on = [_check_finite(v1 * a1 + v2 * a2, "OnlineSoftmax.o") for v1, v2 in zip(o1, o2)]
    return (mn, ln, on)


def _monoid_init(minfo: MonoidInfo, dims: Dict[str, int]) -> List[Any]:
    st: List[Any] = []
    for c in minfo.components:
        if c == "Sum":
            st.append(0.0)
        elif c == "Max":
            st.append(-math.inf)
        elif c == "OnlineLSE":
            st.append(None)  # Option (m, l)
        elif c == "OnlineSoftmax":
            st.append(None)  # Option (m, l, vec[D])
        elif c == "SumVec":
            assert minfo.vec_dim is not None
            st.append([0.0] * dims[minfo.vec_dim])
        else:
            raise BeanCompileError(f"Interpreter unsupported monoid component {c}")
    return st


def _monoid_step(minfo: MonoidInfo, state: List[Any], vals: List[Any]) -> List[Any]:
    if minfo.components == ("OnlineSoftmax",):
        score = _check_finite(float(vals[0]), "OnlineSoftmax score")
        vec = [_check_finite(float(x), "OnlineSoftmax vec") for x in vals[1]]
        return [_online_softmax_combine(state[0], (score, 1.0, vec))]
    if minfo.components == ("SumVec",):
        vec = [_check_finite(float(x), "SumVec input") for x in vals[0]]
        return [[_check_finite(a + b, "SumVec combine") for a, b in zip(state[0], vec)]]
    out: List[Any] = []
    for c, st, v in zip(minfo.components, state, vals):
        fv = _check_finite(float(v), f"monoid({c}) input")
        if c == "Sum":
            out.append(_check_finite(st + fv, "Sum monoid combine"))
        elif c == "Max":
            out.append(fv if fv > st else st)
        elif c == "OnlineLSE":
            out.append(_lse_combine(st, (fv, 1.0)))
    return out


def _monoid_unpack(minfo: MonoidInfo, state: List[Any], dims: Dict[str, int]) -> List[Any]:
    if minfo.components == ("OnlineSoftmax",):
        st = state[0]
        assert minfo.vec_dim is not None
        if st is None:
            return [-1e300, 0.0, [0.0] * dims[minfo.vec_dim]]
        return [float(st[0]), float(st[1]), [float(x) for x in st[2]]]
    if minfo.components == ("SumVec",):
        return [[float(x) for x in state[0]]]
    out: List[Any] = []
    for c, st in zip(minfo.components, state):
        if c in ("Sum", "Max"):
            out.append(float(st))
        elif c == "OnlineLSE":
            if st is None:
                out.extend([-1e300, 0.0])
            else:
                out.extend([float(st[0]), float(st[1])])
    return out


def _interpret_core(
    tp: TypedProgram,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
    states: Optional[Dict[str, List[Any]]] = None,
    oracles: Optional[Dict[str, Callable[[Tuple[float, ...]], float]]] = None,
    budget: Optional[ResourceBudget] = None,
    counters: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, List[float]], Dict[str, List[Any]]]:
    prog = tp.program
    t_start = time.perf_counter()
    if budget is not None:
        budget.validate()

    # Allocate isolated mutable state buffers (enforcing max_state_bytes)
    state_bufs: Dict[str, List[Any]] = {}
    total_state_bytes = 0
    for p in prog.states:
        sz = tensor_size(p.shape, dims)
        elem_b = 2 if p.dtype in ("f16", "bf16") else 4
        total_state_bytes += sz * elem_b
        if states is not None and p.name in states:
            src = states[p.name]
            if len(src) != sz:
                raise BeanCompileError(f"Initial state {p.name!r} length {len(src)} != expected {sz}")
            state_bufs[p.name] = [int(v) if p.dtype == "i32" else float(v) for v in src]
        else:
            state_bufs[p.name] = [0 if p.dtype == "i32" else 0.0] * sz
    if budget is not None and total_state_bytes > budget.max_state_bytes:
        raise BeanNumericalDomainError(
            "state_budget_exceeded",
            f"State footprint {total_state_bytes}B exceeds budget {budget.max_state_bytes}B",
        )

    oracle_fns = oracles or {}
    for o in prog.oracles:
        if o.name not in oracle_fns:
            raise BeanCompileError(f"Missing external oracle callback for {o.name!r}")

    read_bufs: Dict[str, Any] = {}
    for p in prog.inputs:
        if p.shape:
            read_bufs[p.name] = inputs[p.name]
    for p in prog.states:
        read_bufs[p.name] = state_bufs[p.name]

    read_params = {**tp.input_map, **tp.state_map}
    write_params = {**tp.output_map, **tp.state_map}

    outputs: Dict[str, List[float]] = {
        p.name: [0.0] * tensor_size(p.shape, dims) for p in prog.outputs
    }
    write_bufs: Dict[str, List[Any]] = {**outputs, **state_bufs}

    base_env: Dict[str, Any] = {}
    for d, v in dims.items():
        base_env[d] = int(v)
    for p in prog.inputs:
        if not p.shape:
            base_env[p.name] = int(inputs[p.name]) if p.dtype == "i32" else float(inputs[p.name])

    cnt = counters if counters is not None else {"steps": 0, "oracles": 0}

    def check_step_budget() -> None:
        if budget is not None:
            if cnt["steps"] >= budget.max_steps:
                raise BeanNumericalDomainError(
                    "step_budget_exceeded", f"Step budget exceeded ({cnt['steps']} >= {budget.max_steps})"
                )
            cnt["steps"] += 1
            if (cnt["steps"] & 63) == 0:
                if (time.perf_counter() - t_start) * 1000.0 > budget.max_wall_ms:
                    raise BeanNumericalDomainError(
                        "wall_budget_exceeded", f"Wall time exceeded {budget.max_wall_ms} ms"
                    )
        else:
            cnt["steps"] += 1

    def resolve_bound(bound: str, env: Dict[str, Any]) -> int:
        if bound.isdigit():
            return int(bound)
        if bound in dims:
            return int(dims[bound])
        return int(env[bound])

    def eval_expr(e: Expr, env: Dict[str, Any]) -> Any:
        if isinstance(e, NumLit):
            return float(e.value)
        if isinstance(e, VarRef):
            if e.name in read_params and len(read_params[e.name].shape) == 1 and e.name not in env:
                return [float(x) for x in read_bufs[e.name]]
            return env[e.name]
        if isinstance(e, IndexExpr):
            if e.tensor in env and isinstance(env[e.tensor], list):
                vec = env[e.tensor]
                idx = int(eval_expr(e.indices[0], env))  # type: ignore[arg-type]
                if idx < 0 or idx >= len(vec):
                    raise BeanNumericalDomainError("oob_index", f"Vector OOB: {e.tensor}[{idx}] len={len(vec)}")
                return float(vec[idx])
            param = read_params[e.tensor]
            if e.indices[-1] is None:
                prefix_idxs = [int(eval_expr(x, env)) for x in e.indices[:-1]]  # type: ignore[arg-type]
                last_dim = int(param.shape[-1]) if param.shape[-1].isdigit() else dims[param.shape[-1]]
                base = _flat_index(param.shape, dims, prefix_idxs + [0]) if last_dim > 0 else 0
                arr = read_bufs[e.tensor]
                return [float(arr[base + d]) for d in range(last_dim)]
            idxs = [int(eval_expr(x, env)) for x in e.indices]  # type: ignore[arg-type]
            flat = _flat_index(param.shape, dims, idxs)
            v = read_bufs[e.tensor][flat]
            return int(v) if param.dtype == "i32" else float(v)
        if isinstance(e, GatherExpr):
            param = read_params[e.tensor]
            idxs = [int(eval_expr(x, env)) for x in e.indices]
            flat = _flat_index(param.shape, dims, idxs)
            v = read_bufs[e.tensor][flat]
            return int(v) if param.dtype == "i32" else float(v)
        if isinstance(e, RandExpr):
            sd = int(eval_expr(e.seed, env))
            st_id = int(eval_expr(e.stream, env))
            sp = int(eval_expr(e.step, env))
            if e.op == "rand_u01":
                return prng_u01(sd, st_id, sp)
            if e.op == "rand_norm":
                return _check_finite(prng_norm(sd, st_id, sp), "rand_norm")
            if e.op == "rand_idx":
                assert e.bound_dim is not None
                return prng_idx(sd, st_id, sp, resolve_bound(e.bound_dim, env))
            raise BeanCompileError(f"Unsupported RandExpr {e.op!r}")
        if isinstance(e, SafeIdxExpr):
            raw = int(eval_expr(e.expr, env))
            b = resolve_bound(e.bound_dim, env)
            if b <= 0:
                raise BeanNumericalDomainError("oob_index", f"{e.op} bound {b} <= 0")
            if e.op == "clamp_idx":
                return 0 if raw < 0 else (raw if raw < b else b - 1)
            if e.op == "wrap_idx":
                return raw % b
            raise BeanCompileError(f"Unsupported SafeIdxExpr {e.op!r}")
        if isinstance(e, PopOpExpr):
            arr = [float(x) for x in read_bufs[e.tensor]]
            if not arr:
                raise BeanNumericalDomainError("oob_index", f"{e.op} on empty tensor {e.tensor!r}")
            for x in arr:
                _check_finite(x, f"{e.op}({e.tensor})")
            if e.op == "argmin":
                best_i, best_v = 0, arr[0]
                for i_a in range(1, len(arr)):
                    if arr[i_a] < best_v:
                        best_v = arr[i_a]; best_i = i_a
                return best_i
            if e.op == "argmax":
                best_i, best_v = 0, arr[0]
                for i_a in range(1, len(arr)):
                    if arr[i_a] > best_v:
                        best_v = arr[i_a]; best_i = i_a
                return best_i
            if e.op == "reduce_min":
                return min(arr)
            if e.op == "reduce_max":
                return max(arr)
            if e.op == "reduce_sum":
                return _check_finite(sum(arr), f"reduce_sum({e.tensor})")
            if e.op == "reduce_mean":
                return _check_finite(sum(arr) / float(len(arr)), f"reduce_mean({e.tensor})")
            if e.op == "rank_of":
                assert e.arg is not None
                idx = int(eval_expr(e.arg, env))
                if idx < 0 or idx >= len(arr):
                    raise BeanNumericalDomainError("oob_index", f"rank_of idx={idx} OOB len={len(arr)}")
                v_i = arr[idx]
                rank = 0
                for j_a, v_j in enumerate(arr):
                    if v_j < v_i or (v_j == v_i and j_a < idx):
                        rank += 1
                return rank
            raise BeanCompileError(f"Unsupported PopOpExpr {e.op!r}")
        if isinstance(e, OracleCallExpr):
            vec = eval_expr(e.arg, env)
            if not isinstance(vec, list):
                raise BeanCompileError(f"Oracle {e.oracle} expected vector arg")
            for xv in vec:
                _check_finite(float(xv), f"oracle({e.oracle}) arg")
            if budget is not None and cnt["oracles"] >= budget.max_oracle_evals:
                raise BeanNumericalDomainError(
                    "oracle_budget_exceeded",
                    f"Oracle eval budget exceeded ({cnt['oracles']} >= {budget.max_oracle_evals})",
                )
            cnt["oracles"] += 1
            # Strictly read-only isolated copy passed to external objective
            ro_vec = tuple(float(x) for x in vec)
            res = float(oracle_fns[e.oracle](ro_vec))
            return _check_finite(res, f"oracle({e.oracle}) return")
        if isinstance(e, UnaryOp):
            if e.op == "!":
                return not bool(eval_expr(e.arg, env))
            v = float(eval_expr(e.arg, env))
            _check_finite(v, f"unary({e.op}) arg")
            if e.op == "i32":
                return int(v)
            if e.op == "-":
                return -v
            if e.op == "exp":
                try:
                    res = math.exp(v)
                except OverflowError as exc:
                    raise BeanNumericalDomainError("exp_overflow", f"exp({v}) overflowed FP64") from exc
                return _check_finite(res, f"exp({v})", fault="exp_overflow")
            if e.op == "log":
                if v <= 0.0:
                    raise BeanNumericalDomainError("log_domain", f"log({v}) outside domain (0, +inf)")
                return _check_finite(math.log(v), f"log({v})", fault="log_domain")
            if e.op == "sqrt":
                if v < 0.0:
                    raise BeanNumericalDomainError("sqrt_domain", f"sqrt({v}) outside domain [0, +inf)")
                return _check_finite(math.sqrt(v), f"sqrt({v})", fault="sqrt_domain")
            if e.op == "rsqrt":
                if v <= 0.0:
                    raise BeanNumericalDomainError("rsqrt_domain", f"rsqrt({v}) outside domain (0, +inf)")
                return _check_finite(1.0 / math.sqrt(v), f"rsqrt({v})", fault="rsqrt_domain")
            if e.op == "tanh":
                return math.tanh(v)
            if e.op == "abs":
                return abs(v)
            if e.op == "erf":
                return math.erf(v)
            if e.op == "sin":
                return math.sin(v)
            if e.op == "cos":
                return math.cos(v)
            if e.op == "f16":
                return quantize_f16(v)
            if e.op == "bf16":
                return quantize_bf16(v)
            if e.op in ("f32", "lift_lse"):
                return v
            raise BeanCompileError(f"Interpreter unsupported unary op {e.op!r}")
        if isinstance(e, BinOp):
            if e.op == "&&":
                return bool(eval_expr(e.lhs, env)) and bool(eval_expr(e.rhs, env))
            if e.op == "||":
                return bool(eval_expr(e.lhs, env)) or bool(eval_expr(e.rhs, env))
            l = eval_expr(e.lhs, env)
            r = eval_expr(e.rhs, env)
            # Vector arithmetic
            if isinstance(l, list) or isinstance(r, list):
                if e.op == "*" and isinstance(l, list) and not isinstance(r, list):
                    rf = _check_finite(float(r), "vec_scale rhs")
                    return [_check_finite(float(x) * rf, "vec_scale") for x in l]
                if e.op == "*" and not isinstance(l, list) and isinstance(r, list):
                    lf = _check_finite(float(l), "vec_scale lhs")
                    return [_check_finite(lf * float(x), "vec_scale") for x in r]
                if e.op == "/" and isinstance(l, list) and not isinstance(r, list):
                    rf = float(r)
                    if rf == 0.0:
                        raise BeanNumericalDomainError("div_by_zero", "vector division by zero")
                    return [_check_finite(float(x) / rf, "vec_div") for x in l]
                if e.op == "+" and isinstance(l, list) and isinstance(r, list):
                    return [_check_finite(float(a) + float(b), "vec_add") for a, b in zip(l, r)]
                if e.op == "-" and isinstance(l, list) and isinstance(r, list):
                    return [_check_finite(float(a) - float(b), "vec_sub") for a, b in zip(l, r)]
                raise BeanCompileError(f"Interpreter unsupported vector binop {e.op!r}")
            if e.op == "+":
                return _check_finite(float(l) + float(r), "binop(+)")
            if e.op == "-":
                return _check_finite(float(l) - float(r), "binop(-)")
            if e.op == "*":
                return _check_finite(float(l) * float(r), "binop(*)")
            if e.op == "/":
                rf = float(r)
                if rf == 0.0:
                    raise BeanNumericalDomainError("div_by_zero", f"division by zero ({l} / 0.0)")
                return _check_finite(float(l) / rf, "binop(/)")
            if e.op == "floordiv":
                ri = int(r)
                if ri == 0:
                    raise BeanNumericalDomainError("div_by_zero", f"integer floor division by zero ({l} floordiv 0)")
                return int(int(l) // ri)
            if e.op == "mod":
                ri = int(r)
                if ri == 0:
                    raise BeanNumericalDomainError("div_by_zero", f"integer modulo by zero ({l} mod 0)")
                return int(int(l) % ri)
            if e.op == "max":
                lf, rf = float(l), float(r)
                _check_finite(lf, "max lhs")
                _check_finite(rf, "max rhs")
                return lf if lf >= rf else rf
            if e.op == "min":
                lf, rf = float(l), float(r)
                _check_finite(lf, "min lhs")
                _check_finite(rf, "min rhs")
                return lf if lf <= rf else rf
            if e.op == "==":
                return l == r
            if e.op == "!=":
                return l != r
            if e.op == "<":
                return l < r
            if e.op == "<=":
                return l <= r
            if e.op == ">":
                return l > r
            if e.op == ">=":
                return l >= r
            raise BeanCompileError(f"Interpreter unsupported binary op {e.op!r}")
        if isinstance(e, MaskExpr):
            c = bool(eval_expr(e.cond, env))
            return eval_expr(e.true_val if c else e.false_val, env)
        if isinstance(e, ContractExpr):
            ci = tp.contracts[e.node_id]
            k_len = dims[ci.k_dim]
            lhs_pref = [int(eval_expr(ix, env)) for ix in ci.lhs_prefix_exprs]
            rhs_pref = [int(eval_expr(ix, env)) for ix in ci.rhs_prefix_exprs]
            lhs_p = read_params[ci.lhs_tensor]
            rhs_p = read_params[ci.rhs_tensor]
            off_a = _flat_index(lhs_p.shape, dims, lhs_pref + [0]) if k_len > 0 else 0
            off_b = _flat_index(rhs_p.shape, dims, rhs_pref + [0]) if k_len > 0 else 0
            arr_a = read_bufs[ci.lhs_tensor]
            arr_b = read_bufs[ci.rhs_tensor]
            acc = 0.0
            for k in range(k_len):
                acc += float(arr_a[off_a + k]) * float(arr_b[off_b + k])
            return _check_finite(acc, f"contract({ci.lhs_tensor}, {ci.rhs_tensor})")
        if isinstance(e, TupleExpr):
            return [eval_expr(el, env) for el in e.elems]
        if isinstance(e, TileFoldExpr):
            minfo = tp.monoids[e.node_id]
            bound = dims[e.bound]
            st = _monoid_init(minfo, dims)
            fenv = dict(env)
            for it in range(bound):
                fenv[e.var] = it
                for bst in e.body_stmts:
                    exec_stmt(bst, fenv)
                rv = eval_expr(e.result, fenv)
                if minfo.components == ("OnlineSoftmax",):
                    vals: List[Any] = list(rv)
                elif minfo.components == ("SumVec",):
                    vals = [rv]
                else:
                    vals = [float(x) for x in rv] if isinstance(rv, list) else [float(rv)]
                st = _monoid_step(minfo, st, vals)
            unpacked = _monoid_unpack(minfo, st, dims)
            for u in unpacked:
                if isinstance(u, list):
                    for uv in u:
                        _check_finite(uv, f"tile_fold({minfo.name}) vec unpack")
                else:
                    _check_finite(u, f"tile_fold({minfo.name}) unpack")
            return unpacked
        raise BeanCompileError(f"Interpreter unsupported expr {type(e).__name__}")

    def exec_stmt(st: Stmt, env: Dict[str, Any]) -> None:
        check_step_budget()
        if isinstance(st, ParStmt):
            bound = resolve_bound(st.bound, env)
            penv = dict(env)
            for it in range(bound):
                check_step_budget()
                penv[st.var] = it
                for sub in st.body:
                    exec_stmt(sub, penv)
            return
        if isinstance(st, ForStmt):
            bound = resolve_bound(st.bound, env)
            if bound < 0:
                raise BeanNumericalDomainError("oob_index", f"Negative for bound {bound}")
            fenv = dict(env)
            for it in range(bound):
                check_step_budget()
                fenv[st.var] = it
                for sub in st.body:
                    exec_stmt(sub, fenv)
            return
        if isinstance(st, IfStmt):
            branch = st.then_body if bool(eval_expr(st.cond, env)) else st.else_body
            benv = dict(env)
            for sub in branch:
                exec_stmt(sub, benv)
            return
        if isinstance(st, LetStmt):
            val = eval_expr(st.rhs, env)
            if len(st.targets) == 1:
                if isinstance(st.rhs, TileFoldExpr):
                    env[st.targets[0]] = val[0]
                else:
                    env[st.targets[0]] = val
            else:
                for tgt, v in zip(st.targets, val):
                    env[tgt] = v
            return
        if isinstance(st, StoreStmt):
            param = write_params[st.target]
            idxs = [int(eval_expr(x, env)) for x in st.indices]
            flat = _flat_index(param.shape, dims, idxs)
            if param.dtype == "i32":
                ival = int(eval_expr(st.rhs, env))
                if st.is_atomic:
                    write_bufs[st.target][flat] = int(write_bufs[st.target][flat]) + ival
                else:
                    write_bufs[st.target][flat] = ival
                return
            val = float(eval_expr(st.rhs, env))
            _check_finite(val, f"store({st.target})", fault="nonfinite_output")
            if st.is_atomic:
                nv = _check_finite(
                    float(write_bufs[st.target][flat]) + val, f"atomic_store({st.target})", fault="nonfinite_output"
                )
            else:
                nv = val
            if param.dtype == "f16":
                nv = quantize_f16(nv)
            elif param.dtype == "bf16":
                nv = quantize_bf16(nv)
            write_bufs[st.target][flat] = nv
            return
        raise BeanCompileError(f"Interpreter unsupported stmt {type(st).__name__}")

    root_env = dict(base_env)
    for st in prog.body:
        exec_stmt(st, root_env)

    if budget is not None and (time.perf_counter() - t_start) * 1000.0 > budget.max_wall_ms:
        raise BeanNumericalDomainError(
            "wall_budget_exceeded", f"Wall time exceeded {budget.max_wall_ms} ms"
        )

    return outputs, state_bufs


def interpret_bean_safe(
    tp: TypedProgram,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
    states: Optional[Dict[str, List[Any]]] = None,
    oracles: Optional[Dict[str, Callable[[Tuple[float, ...]], float]]] = None,
    budget: Optional[ResourceBudget] = None,
) -> EvalOutcome:
    """Total FP64 interpreter: NEVER raises arithmetic/budget exceptions on numerical or resource faults."""
    counters = {"steps": 0, "oracles": 0}
    try:
        outs, final_states = _interpret_core(tp, inputs, dims, states=states, oracles=oracles, budget=budget, counters=counters)
    except BeanNumericalDomainError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault=err.fault,
            detail=err.detail,
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty(err.fault),
            steps_used=counters["steps"],
            oracle_evals_used=counters["oracles"],
        )
    except ZeroDivisionError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="div_by_zero",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("div_by_zero"),
            steps_used=counters["steps"],
            oracle_evals_used=counters["oracles"],
        )
    except ValueError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="log_domain",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("log_domain"),
            steps_used=counters["steps"],
            oracle_evals_used=counters["oracles"],
        )
    except OverflowError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="exp_overflow",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("exp_overflow"),
            steps_used=counters["steps"],
            oracle_evals_used=counters["oracles"],
        )
    return EvalOutcome(
        ok=True,
        outputs=outs,
        domain_fault=None,
        detail="",
        nonfinite_count=0,
        fitness_penalty=0.0,
        steps_used=counters["steps"],
        oracle_evals_used=counters["oracles"],
        final_states=final_states,
    )


def interpret_bean(
    tp: TypedProgram,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
) -> Dict[str, List[float]]:
    """Execute ANY TypedProgram in pure IEEE FP64 directly from its AST.

    Raises `BeanNumericalDomainError` on domain/non-finite faults; for total
    evolutionary evaluation, call `interpret_bean_safe()`.
    """
    outcome = interpret_bean_safe(tp, inputs, dims)
    if not outcome.ok:
        raise BeanNumericalDomainError(outcome.domain_fault or "domain_fault", outcome.detail)
    return outcome.outputs
