"""Generic IEEE-FP64 AST Interpreter — Independent Numerical Reference Oracle.

Executes ANY type-checked BeanProgram directly from its AST in float64 with zero
operator-specific logic. Used as the single authoritative reference oracle for
CUDA verification, CPU verification, mutation testing, and unseen operator tests.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
from bean_ast import (
    BeanCompileError, BinOp, ContractExpr, Expr, IndexExpr, LetStmt,
    MaskExpr, NumLit, ParStmt, Stmt, StoreStmt, TileFoldExpr, TupleExpr,
    UnaryOp, VarRef,
)
from bean_typecheck import MonoidInfo, TypedProgram


def _tensor_size(shape: List[str], dims: Dict[str, int]) -> int:
    sz = 1
    for s in shape:
        sz *= int(s) if s.isdigit() else dims[s]
    return sz


def _flat_index(shape: List[str], dims: Dict[str, int], idxs: List[int]) -> int:
    off = 0
    for s, idx in zip(shape, idxs):
        d = int(s) if s.isdigit() else dims[s]
        if idx < 0 or idx >= d:
            raise IndexError(f"AST interpreter OOB: idx={idx} not in [0, {d})")
        off = off * d + idx
    return off


def _lse_combine(s1: Optional[Tuple[float, float]], s2: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    if s2 is None:
        return s1
    if s1 is None:
        return s2
    m1, l1 = s1
    m2, l2 = s2
    mn = m1 if m1 >= m2 else m2
    return (mn, l1 * math.exp(m1 - mn) + l2 * math.exp(m2 - mn))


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
        if c == "Sum":
            out.append(st + v)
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


def interpret_bean(
    tp: TypedProgram,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
) -> Dict[str, List[float]]:
    """Execute ANY TypedProgram in pure IEEE FP64 directly from its AST."""
    prog = tp.program
    outputs: Dict[str, List[float]] = {
        p.name: [0.0] * _tensor_size(p.shape, dims) for p in prog.outputs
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
            if e.op == "-":
                return -v
            if e.op == "exp":
                return math.exp(v)
            if e.op == "log":
                return math.log(v)
            if e.op == "sqrt":
                return math.sqrt(v)
            if e.op == "rsqrt":
                return 1.0 / math.sqrt(v)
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
                return float(l) + float(r)
            if e.op == "-":
                return float(l) - float(r)
            if e.op == "*":
                return float(l) * float(r)
            if e.op == "/":
                return float(l) / float(r)
            if e.op == "max":
                return float(l) if float(l) >= float(r) else float(r)
            if e.op == "min":
                return float(l) if float(l) <= float(r) else float(r)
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
            arr_a = inputs[ci.lhs_tensor]
            arr_b = inputs[ci.rhs_tensor]
            off_a = r_lhs * k_len
            off_b = r_rhs * k_len
            acc = 0.0
            for k in range(k_len):
                acc += float(arr_a[off_a + k]) * float(arr_b[off_b + k])
            return acc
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
            return _monoid_unpack(minfo, st)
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
            if st.is_atomic:
                outputs[st.target][flat] += val
            else:
                outputs[st.target][flat] = val
            return
        raise BeanCompileError(f"Interpreter unsupported stmt {type(st).__name__}")

    for st in prog.body:
        exec_stmt(st, dict(base_env))

    return outputs
