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
from typing import Any, Dict, List, Optional, Tuple
from bean_ast import (
    BeanCompileError, BinOp, ContractExpr, Expr, IndexExpr, LetStmt,
    MaskExpr, NumLit, ParStmt, Stmt, StoreStmt, TileFoldExpr, TupleExpr,
    UnaryOp, VarRef,
)
from bean_typecheck import MonoidInfo, TypedProgram


# Finite deterministic fitness penalties for numerical domain violations
DOMAIN_FAULT_PENALTIES: Dict[str, float] = {
    "div_by_zero": 1e6,
    "log_domain": 1e6,
    "sqrt_domain": 1e6,
    "rsqrt_domain": 1e6,
    "exp_overflow": 1e6,
    "nonfinite_intermediate": 1e6,
    "nonfinite_output": 1e6,
    "oob_index": 2e6,
}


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
) -> Dict[str, List[float]]:
    prog = tp.program
    outputs: Dict[str, List[float]] = {
        p.name: [0.0] * tensor_size(p.shape, dims) for p in prog.outputs
    }

    base_env: Dict[str, Any] = {}
    for d, v in dims.items():
        base_env[d] = int(v)
    for p in prog.inputs:
        if not p.shape:
            base_env[p.name] = float(inputs[p.name])

    def eval_expr(e: Expr, env: Dict[str, Any]) -> Any:
        if isinstance(e, NumLit):
            return float(e.value)
        if isinstance(e, VarRef):
            return env[e.name]
        if isinstance(e, IndexExpr):
            # Local vector accumulator indexing (e.g., O_vec[d])
            if e.tensor in env and isinstance(env[e.tensor], list):
                vec = env[e.tensor]
                idx = int(eval_expr(e.indices[0], env))  # type: ignore[arg-type]
                if idx < 0 or idx >= len(vec):
                    raise BeanNumericalDomainError("oob_index", f"Vector OOB: {e.tensor}[{idx}] len={len(vec)}")
                return float(vec[idx])
            param = tp.input_map[e.tensor]
            # Row slice `T[i0, ..., :]` -> vector list[float]
            if e.indices[-1] is None:
                prefix_idxs = [int(eval_expr(x, env)) for x in e.indices[:-1]]  # type: ignore[arg-type]
                last_dim = int(param.shape[-1]) if param.shape[-1].isdigit() else dims[param.shape[-1]]
                base = _flat_index(param.shape, dims, prefix_idxs + [0]) if last_dim > 0 else 0
                arr = inputs[e.tensor]
                return [float(arr[base + d]) for d in range(last_dim)]
            idxs = [int(eval_expr(x, env)) for x in e.indices]  # type: ignore[arg-type]
            flat = _flat_index(param.shape, dims, idxs)
            v = inputs[e.tensor][flat]
            return int(v) if param.dtype == "i32" else float(v)
        if isinstance(e, UnaryOp):
            v = float(eval_expr(e.arg, env))
            _check_finite(v, f"unary({e.op}) arg")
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
            r_lhs = int(eval_expr(ci.lhs_row_expr, env))
            r_rhs = int(eval_expr(ci.rhs_row_expr, env))
            lhs_p = tp.input_map[ci.lhs_tensor]
            rhs_p = tp.input_map[ci.rhs_tensor]
            off_a = _flat_index(lhs_p.shape, dims, [r_lhs, 0]) if k_len > 0 else 0
            off_b = _flat_index(rhs_p.shape, dims, [r_rhs, 0]) if k_len > 0 else 0
            arr_a = inputs[ci.lhs_tensor]
            arr_b = inputs[ci.rhs_tensor]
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
        if isinstance(st, ParStmt):
            bound = dims[st.bound]
            penv = dict(env)
            for it in range(bound):
                penv[st.var] = it
                for sub in st.body:
                    exec_stmt(sub, penv)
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
            param = tp.output_map[st.target]
            idxs = [int(eval_expr(x, env)) for x in st.indices]
            flat = _flat_index(param.shape, dims, idxs)
            val = float(eval_expr(st.rhs, env))
            _check_finite(val, f"store({st.target})", fault="nonfinite_output")
            if st.is_atomic:
                nv = _check_finite(
                    outputs[st.target][flat] + val, f"atomic_store({st.target})", fault="nonfinite_output"
                )
            else:
                nv = val
            if param.dtype == "f16":
                nv = quantize_f16(nv)
            elif param.dtype == "bf16":
                nv = quantize_bf16(nv)
            outputs[st.target][flat] = nv
            return
        raise BeanCompileError(f"Interpreter unsupported stmt {type(st).__name__}")

    for st in prog.body:
        exec_stmt(st, dict(base_env))

    return outputs


def interpret_bean_safe(
    tp: TypedProgram,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
) -> EvalOutcome:
    """Total FP64 interpreter: NEVER raises arithmetic exceptions on numerical domain faults.

    Preserves ordinary mathematical semantics while returning a structured `EvalOutcome`
    with `ok=False`, explicit `domain_fault`, and a finite `fitness_penalty` whenever
    division by zero, `log(<=0)`, `sqrt(<0)`, `rsqrt(<=0)`, `exp` overflow, or
    non-finite values occur.
    """
    try:
        outs = _interpret_core(tp, inputs, dims)
    except BeanNumericalDomainError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault=err.fault,
            detail=err.detail,
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty(err.fault),
        )
    except ZeroDivisionError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="div_by_zero",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("div_by_zero"),
        )
    except ValueError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="log_domain",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("log_domain"),
        )
    except OverflowError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="exp_overflow",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("exp_overflow"),
        )
    return EvalOutcome(ok=True, outputs=outs, domain_fault=None, detail="", nonfinite_count=0, fitness_penalty=0.0)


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
