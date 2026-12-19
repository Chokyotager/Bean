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


def generate_inputs(
    tp: TypedProgram, dims: Dict[str, int], seed: int, spike: bool = False
) -> Dict[str, Any]:
    """Deterministic generic input generator for any TypedProgram."""
    rng = random.Random(seed)
    inputs: Dict[str, Any] = {}
    for p in tp.program.inputs:
        if not p.shape:
            inputs[p.name] = 1e-5 if "eps" in p.name else 0.75
            continue
        sz = tensor_size(p.shape, dims)
        if p.dtype == "i32":
            non_first = [dims[d] for d in tp.dims if d not in p.shape]
            vmax = non_first[0] if non_first else 16
            inputs[p.name] = [rng.randrange(vmax) for _ in range(sz)]
        else:
            scale = 0.25 if tp.contracts else 1.0
            vals = [rng.gauss(0.0, scale) for _ in range(sz)]
            if spike and sz > 0:
                stride = dims[p.shape[-1]] if not p.shape[-1].isdigit() else int(p.shape[-1])
                rows = sz // max(stride, 1)
                for r in range(rows):
                    vals[r * stride + ((r * 29 + 13) % stride)] = (12.0 if (r & 1) else -12.0) * scale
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


def _monoid_init(minfo: MonoidInfo) -> List[Any]:
    st: List[Any] = []
    for c in minfo.components:
        if c == "Sum":
            st.append(0.0)
        elif c == "Max":
            st.append(-math.inf)
        elif c == "OnlineLSE":
            st.append(None)  # Option (m, l)
        else:
            raise BeanCompileError(f"Interpreter unsupported monoid component {c}")
    return st


def _monoid_step(minfo: MonoidInfo, state: List[Any], vals: List[float]) -> List[Any]:
    out: List[Any] = []
    for c, st, v in zip(minfo.components, state, vals):
        _check_finite(v, f"monoid({c}) input")
        if c == "Sum":
            out.append(_check_finite(st + v, "Sum monoid combine"))
        elif c == "Max":
            out.append(v if v > st else st)
        elif c == "OnlineLSE":
            out.append(_lse_combine(st, (v, 1.0)))
    return out


def _monoid_unpack(minfo: MonoidInfo, state: List[Any]) -> List[float]:
    out: List[float] = []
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
            param = tp.input_map[e.tensor]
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
            if e.op in ("f32", "lift_lse"):
                return v
            raise BeanCompileError(f"Interpreter unsupported unary op {e.op!r}")
        if isinstance(e, BinOp):
            l = eval_expr(e.lhs, env)
            r = eval_expr(e.rhs, env)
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
            st = _monoid_init(minfo)
            fenv = dict(env)
            for it in range(bound):
                fenv[e.var] = it
                for bst in e.body_stmts:
                    exec_stmt(bst, fenv)
                rv = eval_expr(e.result, fenv)
                vals = [float(x) for x in rv] if isinstance(rv, list) else [float(rv)]
                st = _monoid_step(minfo, st, vals)
            unpacked = _monoid_unpack(minfo, st)
            for u in unpacked:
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
                env[st.targets[0]] = val[0] if isinstance(val, list) else val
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
                outputs[st.target][flat] = _check_finite(
                    outputs[st.target][flat] + val, f"atomic_store({st.target})", fault="nonfinite_output"
                )
            else:
                outputs[st.target][flat] = val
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
