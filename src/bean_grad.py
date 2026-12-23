"""First-Class Source-to-Source Reverse-Mode Automatic Differentiation for Bean.

Transforms any differentiable `BeanProgram` into an ordinary, inspectable,
parseable, typecheckable, and compilable `.bean` backward program (`GradResult`),
along with machine-checkable Lean 4 VJP correctness certificates verified against
`Bean.Verified.VJP`.

Public API:
  - `GradConfig`
  - `GradResult`
  - `bean_grad(prog, config=None) -> GradResult`
  - `generate_vjp_lean_proof(res, theorem_prefix="BeanVJP") -> str`
  - `verify_vjp_lean(res, timeout_s=60) -> Tuple[bool, List[str], str]`
"""

from __future__ import annotations
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from bean_ast import (
    AbsentExpr, BeanCompileError, BeanProgram, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr,
    ContractExpr, ContractSp24Expr, Expr, ForStmt, GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt,
    MaskExpr, NumLit, OracleCallExpr, OuterExpr, Param, ParStmt, PopOpExpr, RandExpr, SafeIdxExpr,
    ScanFoldExpr, SliceRange, SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef,
    WhileTileStmt, parse_bean_source,
)
from bean_gbean import format_bean
from bean_typecheck import (
    DTYPE_SPECS, FLOAT_DTYPES, MonoidInfo, TypedProgram, parse_monoid_info,
    typecheck_program,
)


# ============================================================================
# Public Data Structures
# ============================================================================

DEFAULT_STE_OPS: Tuple[str, ...] = (
    "round", "floor", "ceil", "trunc",
    "quant_f8e4m3", "quant_f8e5m2", "quant_i8",
)

VALID_TIE_CONVENTIONS: Set[str] = {
    "subgradient_half", "left", "right", "zero",
}

_TWO_OVER_SQRT_PI: float = 1.1283791670955126

_RESERVED_IDENTIFIERS: Set[str] = {
    "bean", "par", "for", "if", "else", "let", "in", "using", "reset",
    "tile_fold", "scan_fold", "scatter", "scatter_add", "contract", "mask",
    "clamp", "outer", "permute", "gather", "absent", "state", "oracle",
    "tid", "wid", "lane", "blockIdx", "threadIdx", "gridDim", "blockDim",
}


@dataclass(frozen=True)
class GradConfig:
    wrt: Optional[Sequence[str]] = None
    saved_intermediates: Optional[Sequence[str]] = None
    checkpoint: bool = False
    tie_convention: str = "subgradient_half"
    ste_ops: Tuple[str, ...] = DEFAULT_STE_OPS
    strict_zero_grad_masked: bool = True
    backward_name: Optional[str] = None

    def validate(self) -> None:
        if self.tie_convention not in VALID_TIE_CONVENTIONS:
            raise BeanCompileError(
                f"Unsupported tie_convention {self.tie_convention!r}; "
                f"expected one of {sorted(VALID_TIE_CONVENTIONS)}"
            )


@dataclass
class GradResult:
    forward_program: BeanProgram
    backward_program: BeanProgram
    backward_source: str
    wrt_inputs: Tuple[str, ...]
    cotangent_inputs: Tuple[str, ...]
    grad_outputs: Tuple[str, ...]
    saved_tensors: Tuple[str, ...]
    derivative_conventions: Dict[str, str]
    vjp_obligations: List[Dict[str, Any]]
    recompute_ops: int
    saved_bytes_estimate: str


# ============================================================================
# AST Utilities, Smart Algebraic Constructors & Simplifiers
# ============================================================================

class _NameGen:
    def __init__(self, used: Set[str]):
        self.used: Set[str] = set(used) | _RESERVED_IDENTIFIERS
        self._counts: Dict[str, int] = {}

    def fresh(self, base: str = "_v") -> str:
        clean = re.sub(r"[^A-Za-z0-9_]", "_", base)
        if not clean or clean[0].isdigit():
            clean = "_" + clean
        idx = self._counts.get(clean, 0)
        while True:
            cand = f"{clean}_{idx}" if idx > 0 or clean in self.used else clean
            idx += 1
            if cand not in self.used:
                self.used.add(cand)
                self._counts[clean] = idx
                return cand

    def fresh_node(self, prefix: str) -> str:
        idx = self._counts.get(f"__nid_{prefix}", 0)
        self._counts[f"__nid_{prefix}"] = idx + 1
        return f"{prefix}{idx}"


def _is_zero(e: Expr) -> bool:
    return isinstance(e, NumLit) and e.value == 0.0


def _is_one(e: Expr) -> bool:
    return isinstance(e, NumLit) and e.value == 1.0


def _is_neg_one(e: Expr) -> bool:
    return isinstance(e, NumLit) and e.value == -1.0


def _neg(e: Expr) -> Expr:
    if _is_zero(e):
        return NumLit(0.0)
    if isinstance(e, NumLit):
        return NumLit(-e.value)
    if isinstance(e, UnaryOp) and e.op == "-":
        return e.arg
    return UnaryOp("-", e)


def _add(a: Expr, b: Expr) -> Expr:
    if _is_zero(a):
        return b
    if _is_zero(b):
        return a
    if isinstance(a, NumLit) and isinstance(b, NumLit):
        return NumLit(a.value + b.value)
    return BinOp("+", a, b)


def _sub(a: Expr, b: Expr) -> Expr:
    if _is_zero(b):
        return a
    if _is_zero(a):
        return _neg(b)
    if isinstance(a, NumLit) and isinstance(b, NumLit):
        return NumLit(a.value - b.value)
    return BinOp("-", a, b)


def _mul(a: Expr, b: Expr) -> Expr:
    if _is_zero(a) or _is_zero(b):
        return NumLit(0.0)
    if _is_one(a):
        return b
    if _is_one(b):
        return a
    if _is_neg_one(a):
        return _neg(b)
    if _is_neg_one(b):
        return _neg(a)
    if isinstance(a, NumLit) and isinstance(b, NumLit):
        return NumLit(a.value * b.value)
    return BinOp("*", a, b)


def _div(a: Expr, b: Expr) -> Expr:
    if _is_zero(a):
        return NumLit(0.0)
    if _is_one(b):
        return a
    if _is_neg_one(b):
        return _neg(a)
    if isinstance(a, NumLit) and isinstance(b, NumLit) and b.value != 0.0:
        return NumLit(a.value / b.value)
    return BinOp("/", a, b)


def _mask(cond: Expr, t: Expr, f: Expr) -> Expr:
    if t == f:
        return t
    return MaskExpr(cond, t, f)


def _expr_key(e: Expr) -> str:
    """Canonical structural key for an expression (for index/access grouping)."""
    if isinstance(e, NumLit):
        return f"N({e.value!r})"
    if isinstance(e, VarRef):
        return f"V({e.name})"
    if isinstance(e, AbsentExpr):
        return "ABS"
    if isinstance(e, IndexExpr):
        ixs = ",".join(":" if x is None else _expr_key(x) for x in e.indices)
        return f"I({e.tensor}[{ixs}]{'^T' if e.transposed else ''})"
    if isinstance(e, GatherExpr):
        ixs = ",".join(_expr_key(x) for x in e.indices)
        return f"G({e.tensor}[{ixs}])"
    if isinstance(e, SafeIdxExpr):
        return f"S({e.op},{_expr_key(e.expr)},{e.bound_dim})"
    if isinstance(e, UnaryOp):
        return f"U({e.op},{_expr_key(e.arg)})"
    if isinstance(e, BinOp):
        return f"B({e.op},{_expr_key(e.lhs)},{_expr_key(e.rhs)})"
    if isinstance(e, MaskExpr):
        return f"M({_expr_key(e.cond)},{_expr_key(e.true_val)},{_expr_key(e.false_val)})"
    if isinstance(e, ClampExpr):
        return f"CL({_expr_key(e.expr)},{_expr_key(e.lo)},{_expr_key(e.hi)})"
    if isinstance(e, ContractExpr):
        return f"C({e.node_id},{_expr_key(e.lhs)},{_expr_key(e.rhs)})"
    if isinstance(e, TupleExpr):
        return "T(" + ",".join(_expr_key(x) for x in e.elems) + ")"
    return repr(e)


def _subst_expr(e: Expr, env: Dict[str, Expr]) -> Expr:
    if not env:
        return e
    if isinstance(e, VarRef):
        return env.get(e.name, e)
    if isinstance(e, (NumLit, AbsentExpr)):
        return e
    if isinstance(e, IndexExpr):
        new_idxs = [None if ix is None else _subst_expr(ix, env) for ix in e.indices]
        if e.tensor in env and isinstance(env[e.tensor], VarRef):
            return IndexExpr(env[e.tensor].name, new_idxs, transposed=e.transposed)  # type: ignore[union-attr]
        return IndexExpr(e.tensor, new_idxs, transposed=e.transposed)
    if isinstance(e, GatherExpr):
        return GatherExpr(e.tensor, [_subst_expr(ix, env) for ix in e.indices])
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _subst_expr(e.expr, env), e.bound_dim)
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _subst_expr(e.arg, env))
    if isinstance(e, BinOp):
        return BinOp(e.op, _subst_expr(e.lhs, env), _subst_expr(e.rhs, env))
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _subst_expr(e.cond, env),
            _subst_expr(e.true_val, env),
            _subst_expr(e.false_val, env),
        )
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _subst_expr(e.expr, env),
            _subst_expr(e.lo, env),
            _subst_expr(e.hi, env),
        )
    if isinstance(e, LetExpr):
        lenv = dict(env)
        new_sts: List[LetStmt] = []
        for st in e.stmts:
            new_sts.append(LetStmt(list(st.targets), _subst_expr(st.rhs, lenv)))
            for t in st.targets:
                lenv.pop(t, None)
        return LetExpr(new_sts, _subst_expr(e.result, lenv))
    if isinstance(e, ContractExpr):
        return ContractExpr(e.node_id, _subst_expr(e.lhs, env), _subst_expr(e.rhs, env))
    if isinstance(e, TupleExpr):
        return TupleExpr([_subst_expr(el, env) for el in e.elems])
    if isinstance(e, TileFoldExpr):
        fenv = dict(env)
        fenv.pop(e.var, None)
        new_b: List[Stmt] = []
        for st in e.body_stmts:
            new_b.append(_subst_stmt(st, fenv))
            if isinstance(st, LetStmt):
                for t in st.targets:
                    fenv.pop(t, None)
        return TileFoldExpr(e.node_id, e.var, e.bound, e.monoid, new_b, _subst_expr(e.result, fenv))
    if isinstance(e, ScanFoldExpr):
        fenv = dict(env)
        fenv.pop(e.var, None)
        new_rc = None if e.reset_cond is None else _subst_expr(e.reset_cond, fenv)
        new_b = []
        for st in e.body_stmts:
            new_b.append(_subst_stmt(st, fenv))
            if isinstance(st, LetStmt):
                for t in st.targets:
                    fenv.pop(t, None)
        return ScanFoldExpr(
            e.node_id, e.var, e.bound, e.monoid, new_b,
            _subst_expr(e.result, fenv), reset_cond=new_rc,
            inclusive=e.inclusive, reverse=e.reverse,
        )
    return e


def _subst_stmt(st: Stmt, env: Dict[str, Expr]) -> Stmt:
    if isinstance(st, LetStmt):
        return LetStmt(list(st.targets), _subst_expr(st.rhs, env))
    if isinstance(st, StoreStmt):
        return StoreStmt(
            st.node_id, st.target,
            [_subst_expr(ix, env) for ix in st.indices],
            _subst_expr(st.rhs, env),
            is_atomic=st.is_atomic,
        )
    if isinstance(st, ParStmt):
        penv = dict(env)
        penv.pop(st.var, None)
        return ParStmt(st.node_id, st.var, st.bound, [_subst_stmt(s, penv) for s in st.body])
    if isinstance(st, ForStmt):
        fenv = dict(env)
        fenv.pop(st.var, None)
        return ForStmt(st.node_id, st.var, st.bound, [_subst_stmt(s, fenv) for s in st.body])
    if isinstance(st, IfStmt):
        return IfStmt(
            st.node_id,
            _subst_expr(st.cond, env),
            [_subst_stmt(s, env) for s in st.then_body],
            [_subst_stmt(s, env) for s in st.else_body],
        )
    return st


def _free_vars_expr(e: Expr) -> Set[str]:
    if isinstance(e, VarRef):
        return {e.name}
    if isinstance(e, (NumLit, AbsentExpr)):
        return set()
    if isinstance(e, IndexExpr):
        out: Set[str] = {e.tensor}
        for ix in e.indices:
            if ix is not None:
                out |= _free_vars_expr(ix)
        return out
    if isinstance(e, GatherExpr):
        out = {e.tensor}
        for ix in e.indices:
            out |= _free_vars_expr(ix)
        return out
    if isinstance(e, SafeIdxExpr):
        return _free_vars_expr(e.expr)
    if isinstance(e, UnaryOp):
        return _free_vars_expr(e.arg)
    if isinstance(e, BinOp):
        return _free_vars_expr(e.lhs) | _free_vars_expr(e.rhs)
    if isinstance(e, MaskExpr):
        return _free_vars_expr(e.cond) | _free_vars_expr(e.true_val) | _free_vars_expr(e.false_val)
    if isinstance(e, ClampExpr):
        return _free_vars_expr(e.expr) | _free_vars_expr(e.lo) | _free_vars_expr(e.hi)
    if isinstance(e, LetExpr):
        bound: Set[str] = set()
        used: Set[str] = set()
        for st in e.stmts:
            used |= _free_vars_expr(st.rhs) - bound
            bound.update(st.targets)
        used |= _free_vars_expr(e.result) - bound
        return used
    if isinstance(e, ContractExpr):
        return _free_vars_expr(e.lhs) | _free_vars_expr(e.rhs)
    if isinstance(e, TupleExpr):
        out = set()
        for el in e.elems:
            out |= _free_vars_expr(el)
        return out
    if isinstance(e, (TileFoldExpr, ScanFoldExpr)):
        bound = {e.var}
        used = set()
        if isinstance(e, ScanFoldExpr) and e.reset_cond is not None:
            used |= _free_vars_expr(e.reset_cond) - bound
        for st in e.body_stmts:
            if isinstance(st, LetStmt):
                used |= _free_vars_expr(st.rhs) - bound
                bound.update(st.targets)
        used |= _free_vars_expr(e.result) - bound
        return used
    return set()


def _free_vars_stmt(st: Stmt) -> Set[str]:
    if isinstance(st, LetStmt):
        return _free_vars_expr(st.rhs)
    if isinstance(st, StoreStmt):
        out = _free_vars_expr(st.rhs)
        for ix in st.indices:
            out |= _free_vars_expr(ix)
        return out
    if isinstance(st, (ParStmt, ForStmt)):
        bound = {st.var}
        used: Set[str] = set()
        for s in st.body:
            used |= _free_vars_stmt(s) - bound
            if isinstance(s, LetStmt):
                bound.update(s.targets)
        return used
    if isinstance(st, IfStmt):
        used = _free_vars_expr(st.cond)
        for branch in (st.then_body, st.else_body):
            bound: Set[str] = set()
            for s in branch:
                used |= _free_vars_stmt(s) - bound
                if isinstance(s, LetStmt):
                    bound.update(s.targets)
        return used
    return set()


def _collect_all_names(prog: BeanProgram) -> Set[str]:
    names: Set[str] = set(prog.dim_symbols())
    for p in prog.all_params():
        names.add(p.name)

    def walk(stmts: List[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, (ParStmt, ForStmt)):
                names.add(st.var)
                walk(st.body)
            elif isinstance(st, IfStmt):
                walk(st.then_body)
                walk(st.else_body)
            elif isinstance(st, LetStmt):
                names.update(st.targets)
                if isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                    names.add(st.rhs.var)
                    walk(st.rhs.body_stmts)

    walk(prog.body)
    return names


def _subst_scalar_vars_only(e: Expr, env: Dict[str, Expr]) -> Expr:
    """Substitute only scalar `VarRef` occurrences (never renames tensor parameter names in `IndexExpr`)."""
    if not env:
        return e
    if isinstance(e, VarRef):
        return env.get(e.name, e)
    if isinstance(e, (NumLit, AbsentExpr)):
        return e
    if isinstance(e, IndexExpr):
        return IndexExpr(e.tensor, [None if ix is None else _subst_scalar_vars_only(ix, env) for ix in e.indices], transposed=e.transposed)
    if isinstance(e, GatherExpr):
        return GatherExpr(e.tensor, [_subst_scalar_vars_only(ix, env) for ix in e.indices])
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _subst_scalar_vars_only(e.expr, env), e.bound_dim)
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _subst_scalar_vars_only(e.arg, env))
    if isinstance(e, BinOp):
        return BinOp(e.op, _subst_scalar_vars_only(e.lhs, env), _subst_scalar_vars_only(e.rhs, env))
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _subst_scalar_vars_only(e.cond, env),
            _subst_scalar_vars_only(e.true_val, env),
            _subst_scalar_vars_only(e.false_val, env),
        )
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _subst_scalar_vars_only(e.expr, env),
            _subst_scalar_vars_only(e.lo, env),
            _subst_scalar_vars_only(e.hi, env),
        )
    if isinstance(e, LetExpr):
        lenv = dict(env)
        new_sts: List[LetStmt] = []
        for st in e.stmts:
            new_sts.append(LetStmt(list(st.targets), _subst_scalar_vars_only(st.rhs, lenv)))
            for t in st.targets:
                lenv.pop(t, None)
        return LetExpr(new_sts, _subst_scalar_vars_only(e.result, lenv))
    if isinstance(e, ContractExpr):
        return ContractExpr(e.node_id, _subst_scalar_vars_only(e.lhs, env), _subst_scalar_vars_only(e.rhs, env))
    if isinstance(e, TupleExpr):
        return TupleExpr([_subst_scalar_vars_only(el, env) for el in e.elems])
    if isinstance(e, TileFoldExpr):
        fenv = dict(env)
        fenv.pop(e.var, None)
        new_b: List[Stmt] = []
        for st in e.body_stmts:
            if isinstance(st, LetStmt):
                new_b.append(LetStmt(list(st.targets), _subst_scalar_vars_only(st.rhs, fenv)))
                for t in st.targets:
                    fenv.pop(t, None)
            else:
                new_b.append(st)
        return TileFoldExpr(e.node_id, e.var, e.bound, e.monoid, new_b, _subst_scalar_vars_only(e.result, fenv))
    if isinstance(e, ScanFoldExpr):
        fenv = dict(env)
        fenv.pop(e.var, None)
        new_rc = None if e.reset_cond is None else _subst_scalar_vars_only(e.reset_cond, fenv)
        new_b = []
        for st in e.body_stmts:
            if isinstance(st, LetStmt):
                new_b.append(LetStmt(list(st.targets), _subst_scalar_vars_only(st.rhs, fenv)))
                for t in st.targets:
                    fenv.pop(t, None)
            else:
                new_b.append(st)
        return ScanFoldExpr(
            e.node_id, e.var, e.bound, e.monoid, new_b,
            _subst_scalar_vars_only(e.result, fenv), reset_cond=new_rc,
            inclusive=e.inclusive, reverse=e.reverse,
        )
    return e


def _deshadow_local_lets(
    stmts: List[Stmt],
    param_names: Set[str],
    ngen: _NameGen,
    ren: Optional[Dict[str, Expr]] = None,
) -> List[Stmt]:
    """Ensure no local `let` target shadows a parameter name (prevents C++/CUDA variable shadowing)."""
    cur_ren: Dict[str, Expr] = dict(ren or {})
    out: List[Stmt] = []
    for st in stmts:
        if isinstance(st, LetStmt):
            rhs_new = _subst_scalar_vars_only(st.rhs, cur_ren)
            new_tgts: List[str] = []
            for t in st.targets:
                if t in param_names:
                    nt = ngen.fresh(f"_loc_{t}")
                    new_tgts.append(nt)
                    cur_ren[t] = VarRef(nt)
                else:
                    new_tgts.append(t)
                    cur_ren.pop(t, None)
            out.append(LetStmt(new_tgts, rhs_new))
        elif isinstance(st, StoreStmt):
            out.append(StoreStmt(
                st.node_id, st.target,
                [_subst_scalar_vars_only(ix, cur_ren) for ix in st.indices],
                _subst_scalar_vars_only(st.rhs, cur_ren),
                is_atomic=st.is_atomic,
            ))
        elif isinstance(st, ParStmt):
            sub_ren = dict(cur_ren)
            sub_ren.pop(st.var, None)
            out.append(ParStmt(st.node_id, st.var, st.bound, _deshadow_local_lets(st.body, param_names, ngen, sub_ren)))
        elif isinstance(st, ForStmt):
            sub_ren = dict(cur_ren)
            sub_ren.pop(st.var, None)
            out.append(ForStmt(st.node_id, st.var, st.bound, _deshadow_local_lets(st.body, param_names, ngen, sub_ren)))
        elif isinstance(st, IfStmt):
            out.append(IfStmt(
                st.node_id,
                _subst_scalar_vars_only(st.cond, cur_ren),
                _deshadow_local_lets(st.then_body, param_names, ngen, cur_ren),
                _deshadow_local_lets(st.else_body, param_names, ngen, cur_ren),
            ))
        else:
            out.append(st)
    return out


def _dce_stmts(stmts: List[Stmt]) -> List[Stmt]:
    """Remove unused `LetStmt`s while preserving all `StoreStmt`s and control flow."""
    live: Set[str] = set()
    out_rev: List[Stmt] = []
    for st in reversed(stmts):
        if isinstance(st, StoreStmt):
            live |= _free_vars_stmt(st)
            out_rev.append(st)
        elif isinstance(st, ParStmt):
            cleaned_body = _dce_stmts(st.body)
            if cleaned_body:
                cpar = ParStmt(st.node_id, st.var, st.bound, cleaned_body)
                live |= _free_vars_stmt(cpar)
                out_rev.append(cpar)
        elif isinstance(st, ForStmt):
            cleaned_body = _dce_stmts(st.body)
            if cleaned_body:
                cfor = ForStmt(st.node_id, st.var, st.bound, cleaned_body)
                live |= _free_vars_stmt(cfor)
                out_rev.append(cfor)
        elif isinstance(st, IfStmt):
            ct = _dce_stmts(st.then_body)
            ce = _dce_stmts(st.else_body)
            if ct or ce:
                cif = IfStmt(st.node_id, st.cond, ct, ce)
                live |= _free_vars_stmt(cif)
                out_rev.append(cif)
        elif isinstance(st, LetStmt):
            if any(t in live for t in st.targets):
                live -= set(st.targets)
                live |= _free_vars_expr(st.rhs)
                out_rev.append(st)
        else:
            out_rev.append(st)
    out_rev.reverse()
    return out_rev


def _count_ops_expr(e: Expr) -> int:
    if isinstance(e, (NumLit, VarRef, AbsentExpr, IndexExpr, GatherExpr, SafeIdxExpr)):
        return 0
    if isinstance(e, UnaryOp):
        return 1 + _count_ops_expr(e.arg)
    if isinstance(e, BinOp):
        return 1 + _count_ops_expr(e.lhs) + _count_ops_expr(e.rhs)
    if isinstance(e, MaskExpr):
        return 1 + _count_ops_expr(e.cond) + _count_ops_expr(e.true_val) + _count_ops_expr(e.false_val)
    if isinstance(e, ClampExpr):
        return 1 + _count_ops_expr(e.expr) + _count_ops_expr(e.lo) + _count_ops_expr(e.hi)
    if isinstance(e, LetExpr):
        return sum(_count_ops_expr(s.rhs) for s in e.stmts) + _count_ops_expr(e.result)
    if isinstance(e, ContractExpr):
        return 2
    if isinstance(e, TupleExpr):
        return sum(_count_ops_expr(el) for el in e.elems)
    if isinstance(e, (TileFoldExpr, ScanFoldExpr)):
        return 2 + sum(_count_ops_stmt(s) for s in e.body_stmts) + _count_ops_expr(e.result)
    return 0


def _count_ops_stmt(st: Stmt) -> int:
    if isinstance(st, LetStmt):
        return _count_ops_expr(st.rhs)
    if isinstance(st, StoreStmt):
        return _count_ops_expr(st.rhs)
    if isinstance(st, (ParStmt, ForStmt)):
        return sum(_count_ops_stmt(s) for s in st.body)
    if isinstance(st, IfStmt):
        return _count_ops_expr(st.cond) + sum(_count_ops_stmt(s) for s in st.then_body) + sum(_count_ops_stmt(s) for s in st.else_body)
    return 0


def _count_recompute_ops(stmts: List[Stmt], recompute_var_names: Set[str]) -> int:
    """Count forward recomputation ops that survived DCE in the backward program."""
    total = 0

    def walk(ss: List[Stmt]) -> None:
        nonlocal total
        for st in ss:
            if isinstance(st, LetStmt):
                if any(t in recompute_var_names for t in st.targets):
                    total += max(1, _count_ops_expr(st.rhs))
            elif isinstance(st, (ParStmt, ForStmt)):
                walk(st.body)
            elif isinstance(st, IfStmt):
                walk(st.then_body)
                walk(st.else_body)

    walk(stmts)
    return total


def _has_contract_expr(e: Expr) -> bool:
    if isinstance(e, ContractExpr):
        return True
    if isinstance(e, UnaryOp):
        return _has_contract_expr(e.arg)
    if isinstance(e, BinOp):
        return _has_contract_expr(e.lhs) or _has_contract_expr(e.rhs)
    if isinstance(e, MaskExpr):
        return _has_contract_expr(e.cond) or _has_contract_expr(e.true_val) or _has_contract_expr(e.false_val)
    if isinstance(e, ClampExpr):
        return _has_contract_expr(e.expr) or _has_contract_expr(e.lo) or _has_contract_expr(e.hi)
    if isinstance(e, LetExpr):
        return any(_has_contract_expr(s.rhs) for s in e.stmts) or _has_contract_expr(e.result)
    if isinstance(e, TupleExpr):
        return any(_has_contract_expr(el) for el in e.elems)
    if isinstance(e, (TileFoldExpr, ScanFoldExpr)):
        return any(_has_contract_stmt(s) for s in e.body_stmts) or _has_contract_expr(e.result)
    return False


def _has_contract_stmt(st: Stmt) -> bool:
    if isinstance(st, LetStmt):
        return _has_contract_expr(st.rhs)
    if isinstance(st, StoreStmt):
        return _has_contract_expr(st.rhs)
    if isinstance(st, (ParStmt, ForStmt)):
        return any(_has_contract_stmt(s) for s in st.body)
    if isinstance(st, IfStmt):
        return _has_contract_expr(st.cond) or any(_has_contract_stmt(s) for s in st.then_body) or any(_has_contract_stmt(s) for s in st.else_body)
    return False


def _unwrap_absent(e: Expr) -> Tuple[Optional[Expr], Expr]:
    """Extract optional active boolean guard from `mask(cond, val, absent)` / `mask(cond, absent, val)`."""
    if isinstance(e, MaskExpr):
        if isinstance(e.false_val, AbsentExpr):
            sub_c, inner = _unwrap_absent(e.true_val)
            return (e.cond if sub_c is None else BinOp("&&", e.cond, sub_c)), inner
        if isinstance(e.true_val, AbsentExpr):
            neg_c = UnaryOp("!", e.cond)
            sub_c, inner = _unwrap_absent(e.false_val)
            return (neg_c if sub_c is None else BinOp("&&", neg_c, sub_c)), inner
    return None, e


def _resolve_lse_arg(e: Expr, body_stmts: List[Stmt]) -> Expr:
    """Unwrap `lift_lse(z)` directly OR through a local `let v = lift_lse(z)` binding."""
    if isinstance(e, UnaryOp) and e.op == "lift_lse":
        return e.arg
    if isinstance(e, VarRef):
        for st in body_stmts:
            if isinstance(st, LetStmt) and len(st.targets) == 1 and st.targets[0] == e.name:
                if isinstance(st.rhs, UnaryOp) and st.rhs.op == "lift_lse":
                    return st.rhs.arg
                _, inner = _unwrap_absent(st.rhs)
                if isinstance(inner, UnaryOp) and inner.op == "lift_lse":
                    return inner.arg
    return e


def _expand_contract_to_sum_fold(
    c: ContractExpr, tp: TypedProgram, ngen: _NameGen,
) -> TileFoldExpr:
    """Rewrite `contract(A[a_pref, :], B[b_pref, :]^T)` into `tile_fold k in 0..K using Sum { A[a_pref, k] * B[b_pref, k] }`."""
    assert isinstance(c.lhs, IndexExpr) and isinstance(c.rhs, IndexExpr)
    ci = tp.contracts[c.node_id]
    k_var = ngen.fresh("_kd")
    a_ix = [ix for ix in c.lhs.indices[:-1]] + [VarRef(k_var)]
    b_ix = [ix for ix in c.rhs.indices[:-1]] + [VarRef(k_var)]
    return TileFoldExpr(
        ngen.fresh_node("f"),
        k_var,
        ci.k_dim,
        "Sum",
        [],
        BinOp("*", IndexExpr(c.lhs.tensor, a_ix), IndexExpr(c.rhs.tensor, b_ix)),
    )


# ============================================================================
# VJP Obligation Recorder & Derivative Engine
# ============================================================================

@dataclass
class _TensorContrib:
    tensor: str
    indices: List[Expr]
    val: Expr


@dataclass
class _ContractContrib:
    contract: ContractExpr
    cotangent: Expr


class _ADContext:
    def __init__(
        self,
        tp: TypedProgram,
        config: GradConfig,
        wrt_set: Set[str],
        cot_map: Dict[str, str],
        grad_map: Dict[str, str],
        ngen: _NameGen,
    ):
        self.tp = tp
        self.config = config
        self.wrt_set = wrt_set
        self.cot_map = cot_map
        self.grad_map = grad_map
        self.ngen = ngen
        self.obligations: List[Dict[str, Any]] = []
        self._seen_ob_keys: Set[Tuple[str, str, str, str]] = set()
        self.conventions: Dict[str, str] = {
            "abs_at_zero": "0.0",
            "max_min_ties": config.tie_convention,
            "clamp_boundary": "inclusive_le",
            "masked_inactive_branch": "zero" if config.strict_zero_grad_masked else "passthrough",
            "stop_grad": "zero",
            "straight_through": "pass_to_rhs",
            "ste_ops": ",".join(config.ste_ops),
            "float_casts": "identity_ste",
        }
        self.recompute_vars: Set[str] = set()
        self.saved_params: List[Param] = []
        self.saved_param_names: Set[str] = set()

    def record_ob(
        self,
        rule: str,
        wrt: str = "all",
        cot: str = "dY",
        convention: str = "exact",
        detail: str = "",
    ) -> None:
        key = (rule, wrt, cot, convention)
        if key in self._seen_ob_keys:
            return
        self._seen_ob_keys.add(key)
        self.obligations.append({
            "id": f"ob_{len(self.obligations)}",
            "rule": rule,
            "wrt": wrt,
            "cotangent": cot,
            "convention": convention,
            "detail": detail or rule,
        })

    def default_cot_name(self) -> str:
        return next(iter(self.cot_map.values()), "dY")

    def default_wrt_name(self) -> str:
        return next(iter(self.wrt_set), "X")

    def ensure_saved_param(self, name: str, dtype: str, shape: List[str]) -> str:
        if name not in self.saved_param_names:
            self.saved_param_names.add(name)
            self.saved_params.append(Param(name, dtype, list(shape), is_output=False))
        return name

    def expr_depends_on_diff(self, e: Expr, diff_locals: Set[str]) -> bool:
        if isinstance(e, (NumLit, AbsentExpr)):
            return False
        if isinstance(e, VarRef):
            return e.name in diff_locals or e.name in self.wrt_set
        if isinstance(e, (IndexExpr, GatherExpr)):
            return e.tensor in self.wrt_set or e.tensor in diff_locals
        if isinstance(e, SafeIdxExpr):
            return False
        if isinstance(e, UnaryOp):
            if e.op in ("stop_grad", "i32", "i8", "u8", "!", "isfinite", "isnan", "isinf", "bit_not", "e8m0_scale", "unpack_i4_lo", "unpack_i4_hi", "unpack_f4_lo", "unpack_f4_hi"):
                return False
            if e.op in ("round", "floor", "ceil", "trunc", "f4e2m1") and e.op not in self.config.ste_ops:
                return False
            return self.expr_depends_on_diff(e.arg, diff_locals)
        if isinstance(e, BinOp):
            if e.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||", "floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr", "pack_i4x2", "pack_f4e2m1x2"):
                return False
            if e.op == "straight_through":
                return self.expr_depends_on_diff(e.rhs, diff_locals)
            if e.op in ("quant_i8", "quant_f8e4m3", "quant_f8e5m2", "quant_f4e2m1"):
                return (e.op in self.config.ste_ops) and self.expr_depends_on_diff(e.lhs, diff_locals)
            if e.op == "dequant_mxfp4":
                return self.expr_depends_on_diff(e.lhs, diff_locals)
            return self.expr_depends_on_diff(e.lhs, diff_locals) or self.expr_depends_on_diff(e.rhs, diff_locals)
        if isinstance(e, MaskExpr):
            return self.expr_depends_on_diff(e.true_val, diff_locals) or self.expr_depends_on_diff(e.false_val, diff_locals)
        if isinstance(e, ClampExpr):
            return (
                self.expr_depends_on_diff(e.expr, diff_locals)
                or self.expr_depends_on_diff(e.lo, diff_locals)
                or self.expr_depends_on_diff(e.hi, diff_locals)
            )
        if isinstance(e, LetExpr):
            dl = set(diff_locals)
            for st in e.stmts:
                if self.expr_depends_on_diff(st.rhs, dl):
                    dl.update(st.targets)
            return self.expr_depends_on_diff(e.result, dl)
        if isinstance(e, ContractExpr):
            assert isinstance(e.lhs, IndexExpr) and isinstance(e.rhs, IndexExpr)
            return e.lhs.tensor in self.wrt_set or e.rhs.tensor in self.wrt_set
        if isinstance(e, TupleExpr):
            return any(self.expr_depends_on_diff(el, diff_locals) for el in e.elems)
        if isinstance(e, (TileFoldExpr, ScanFoldExpr)):
            dl = set(diff_locals)
            for st in e.body_stmts:
                if isinstance(st, LetStmt) and self.expr_depends_on_diff(st.rhs, dl):
                    dl.update(st.targets)
            return self.expr_depends_on_diff(e.result, dl)
        return False

    def backprop_expr(
        self,
        e: Expr,
        g: Expr,
        diff_locals: Set[str],
        local_adj: Dict[str, Expr],
        tensor_contribs: List[_TensorContrib],
        contract_contribs: List[_ContractContrib],
        emit_lets: List[Stmt],
        primal_hint: Optional[Expr] = None,
        vec_adj: Optional[Dict[str, List[Tuple[Expr, Expr]]]] = None,
        path_cond: Optional[Expr] = None,
    ) -> None:
        """Reverse-mode AD of a scalar expression `e` with upstream cotangent `g`.

        When `path_cond` is non-None (inside a `mask(cond, t, f)` branch), EVERY emitted
        intermediate binding and leaf adjoint contribution is lazily guarded by
        `MaskExpr(path_cond, val, 0.0)` so undefined inactive derivatives (e.g. `log(0)`,
        `1/0`, `sqrt(-2)`, `rsqrt(-1)`, `pow(0, -1)`, `0 * exp(1e30)`) are NEVER evaluated!
        """
        if _is_zero(g):
            return
        if isinstance(e, (NumLit, AbsentExpr, SafeIdxExpr)):
            return

        def _guard(expr_val: Expr) -> Expr:
            if path_cond is None or isinstance(expr_val, NumLit):
                return expr_val
            if isinstance(expr_val, MaskExpr) and expr_val.cond == path_cond and _is_zero(expr_val.false_val):
                return expr_val
            return MaskExpr(path_cond, expr_val, NumLit(0.0))

        if isinstance(e, VarRef):
            if e.name in diff_locals:
                local_adj[e.name] = _add(local_adj.get(e.name, NumLit(0.0)), _guard(g))
                self.record_ob("identity", e.name, self.default_cot_name(), "exact")
            return
        if isinstance(e, (IndexExpr, GatherExpr)):
            # Local vector variable indexing (e.g. `O_vec[d]` or `scan_s[t]`)
            if isinstance(e, IndexExpr) and e.tensor not in self.tp.input_map and e.tensor not in self.tp.state_map:
                if vec_adj is not None and e.tensor in diff_locals and len(e.indices) == 1 and e.indices[0] is not None:
                    vec_adj.setdefault(e.tensor, []).append((e.indices[0], _guard(g)))
                return
            if e.tensor in self.wrt_set:
                ixs = [ix for ix in e.indices if ix is not None]
                tensor_contribs.append(_TensorContrib(e.tensor, ixs, _guard(g)))
                has_indirect = any(not isinstance(ix, VarRef) for ix in ixs) or isinstance(e, GatherExpr)
                if has_indirect:
                    self.record_ob("gatherScatter", e.tensor, self.default_cot_name(), "exact", f"gather->{e.tensor}")
                else:
                    self.record_ob("identity", e.tensor, self.default_cot_name(), "exact", f"read->{e.tensor}")
            return
        if isinstance(e, ContractExpr):
            contract_contribs.append(_ContractContrib(e, _guard(g)))
            assert isinstance(e.lhs, IndexExpr) and isinstance(e.rhs, IndexExpr)
            if e.lhs.tensor in self.wrt_set:
                self.record_ob("contractLhs", e.lhs.tensor, self.default_cot_name(), "exact")
            if e.rhs.tensor in self.wrt_set:
                self.record_ob("contractRhs", e.rhs.tensor, self.default_cot_name(), "exact")
            return

        # Bind `expr_val` to a fresh let if complex (lazily guarded by `path_cond` when inside a mask!)
        def _bind_if_complex(expr_val: Expr, hint: str) -> Expr:
            if isinstance(expr_val, (NumLit, VarRef)):
                return expr_val
            if isinstance(expr_val, IndexExpr) and all(isinstance(ix, (VarRef, NumLit)) for ix in expr_val.indices if ix is not None):
                return expr_val
            nm = self.ngen.fresh(hint)
            emit_lets.append(LetStmt([nm], _guard(expr_val)))
            return VarRef(nm)

        if isinstance(e, UnaryOp):
            op = e.op
            if op == "stop_grad":
                self.record_ob("stopGrad", self.default_wrt_name(), self.default_cot_name(), "stop_grad_zero")
                return
            if op in ("i32", "i8", "u8", "!", "isfinite", "isnan", "isinf", "bit_not", "e8m0_scale", "unpack_i4_lo", "unpack_i4_hi", "unpack_f4_lo", "unpack_f4_hi"):
                return
            if op in ("round", "floor", "ceil", "trunc", "f4e2m1"):
                if op in self.config.ste_ops:
                    self.record_ob("ste", self.default_wrt_name(), self.default_cot_name(), "ste_identity", f"ste({op})")
                    self.backprop_expr(e.arg, g, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                else:
                    self.record_ob("stopGrad", self.default_wrt_name(), self.default_cot_name(), "zero", f"non_ste({op})")
                return
            if not self.expr_depends_on_diff(e.arg, diff_locals):
                return

            a = _bind_if_complex(e.arg, "_arg")
            if op == "-":
                self.record_ob("neg", self.default_wrt_name(), self.default_cot_name(), "exact")
                self.backprop_expr(e.arg, _neg(g), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                return
            if op in ("f32", "f16", "bf16", "f8e4m3", "f8e5m2", "lift_lse"):
                self.record_ob("ste" if op != "lift_lse" else "identity", self.default_wrt_name(), self.default_cot_name(), "ste_identity" if op != "lift_lse" else "exact")
                self.backprop_expr(e.arg, g, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                return

            self.record_ob("chain", self.default_wrt_name(), self.default_cot_name(), "exact")
            if op == "exp":
                y = primal_hint if primal_hint is not None else _bind_if_complex(UnaryOp("exp", a), "_exp")
                self.record_ob("exp", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(g, y)
            elif op == "expm1":
                self.record_ob("expm1", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(g, UnaryOp("exp", a))
            elif op == "log":
                self.record_ob("log", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _div(g, a)
            elif op == "log1p":
                self.record_ob("log1p", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _div(g, _add(NumLit(1.0), a))
            elif op == "sqrt":
                y = primal_hint if primal_hint is not None else _bind_if_complex(MaskExpr(BinOp(">", a, NumLit(0.0)), UnaryOp("sqrt", a), NumLit(1.0)), "_sq")
                self.record_ob("sqrt", self.default_wrt_name(), self.default_cot_name(), "exact")
                safe_y = BinOp("max", y, NumLit(1e-30))
                da = MaskExpr(BinOp(">", a, NumLit(0.0)), _div(_mul(g, NumLit(0.5)), safe_y), NumLit(0.0))
            elif op == "rsqrt":
                y = primal_hint if primal_hint is not None else _bind_if_complex(UnaryOp("rsqrt", a), "_rsq")
                self.record_ob("rsqrt", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(_mul(NumLit(-0.5), g), _mul(y, _mul(y, y)))
            elif op == "tanh":
                y = primal_hint if primal_hint is not None else _bind_if_complex(UnaryOp("tanh", a), "_th")
                self.record_ob("tanh", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(g, _sub(NumLit(1.0), _mul(y, y)))
            elif op == "sigmoid":
                y = primal_hint if primal_hint is not None else _bind_if_complex(UnaryOp("sigmoid", a), "_sg")
                self.record_ob("sigmoid", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(g, _mul(y, _sub(NumLit(1.0), y)))
            elif op == "softplus":
                self.record_ob("softplus", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(g, UnaryOp("sigmoid", a))
            elif op == "logsigmoid":
                self.record_ob("logsigmoid", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(g, _sub(NumLit(1.0), UnaryOp("sigmoid", a)))
            elif op == "erf":
                self.record_ob("erf", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(g, _mul(NumLit(_TWO_OVER_SQRT_PI), UnaryOp("exp", _neg(_mul(a, a)))))
            elif op == "sin":
                self.record_ob("sin", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(g, UnaryOp("cos", a))
            elif op == "cos":
                self.record_ob("cos", self.default_wrt_name(), self.default_cot_name(), "exact")
                da = _mul(_neg(g), UnaryOp("sin", a))
            elif op == "abs":
                self.record_ob("abs", self.default_wrt_name(), self.default_cot_name(), "zero", "abs_at_zero=0")
                da = MaskExpr(
                    BinOp(">", a, NumLit(0.0)),
                    g,
                    MaskExpr(BinOp("<", a, NumLit(0.0)), _neg(g), NumLit(0.0)),
                )
            else:
                raise BeanCompileError(f"bean_grad: unsupported unary op {op!r}")

            da_v = _bind_if_complex(da, "_du")
            self.backprop_expr(e.arg, da_v, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=a, vec_adj=vec_adj, path_cond=path_cond)
            return

        if isinstance(e, BinOp):
            op = e.op
            if op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||", "floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr", "pack_i4x2", "pack_f4e2m1x2"):
                return
            if op == "straight_through":
                self.record_ob("ste", self.default_wrt_name(), self.default_cot_name(), "ste_identity", "straight_through")
                if self.expr_depends_on_diff(e.rhs, diff_locals):
                    self.backprop_expr(e.rhs, g, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                return
            if op in ("quant_i8", "quant_f8e4m3", "quant_f8e5m2", "quant_f4e2m1"):
                if op in self.config.ste_ops:
                    self.record_ob("ste", self.default_wrt_name(), self.default_cot_name(), "ste_identity", f"ste({op})")
                    if self.expr_depends_on_diff(e.lhs, diff_locals):
                        self.backprop_expr(e.lhs, g, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                else:
                    self.record_ob("stopGrad", self.default_wrt_name(), self.default_cot_name(), "zero", f"non_ste({op})")
                return
            if op == "dequant_mxfp4":
                self.record_ob("mul", self.default_wrt_name(), self.default_cot_name(), "exact")
                if self.expr_depends_on_diff(e.lhs, diff_locals):
                    sc_e = UnaryOp("e8m0_scale", e.rhs)
                    self.backprop_expr(e.lhs, _mul(g, sc_e), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                return
            if op == "dequant_nvfp4":
                self.record_ob("mul", self.default_wrt_name(), self.default_cot_name(), "exact")
                sc_e = UnaryOp("f8e4m3", e.rhs)
                if self.expr_depends_on_diff(e.lhs, diff_locals):
                    self.backprop_expr(e.lhs, _mul(g, sc_e), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                if self.expr_depends_on_diff(e.rhs, diff_locals):
                    self.backprop_expr(e.rhs, _mul(g, e.lhs), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                return

            l_diff = self.expr_depends_on_diff(e.lhs, diff_locals)
            r_diff = self.expr_depends_on_diff(e.rhs, diff_locals)
            if not l_diff and not r_diff:
                return

            g_v = _bind_if_complex(g, "_g") if (l_diff and r_diff) else g

            if op == "+":
                self.record_ob("add", self.default_wrt_name(), self.default_cot_name(), "exact")
                if l_diff:
                    self.backprop_expr(e.lhs, g_v, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                if r_diff:
                    self.backprop_expr(e.rhs, g_v, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                return
            if op == "-":
                self.record_ob("sub", self.default_wrt_name(), self.default_cot_name(), "exact")
                if l_diff:
                    self.backprop_expr(e.lhs, g_v, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                if r_diff:
                    self.backprop_expr(e.rhs, _neg(g_v), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
                return
            if op in ("*", "dequant"):
                self.record_ob("mul", self.default_wrt_name(), self.default_cot_name(), "exact")
                a = _bind_if_complex(e.lhs, "_ml") if r_diff else e.lhs
                b = _bind_if_complex(e.rhs, "_mr") if l_diff else e.rhs
                if l_diff:
                    self.backprop_expr(e.lhs, _bind_if_complex(_mul(g_v, b), "_dml"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=a, vec_adj=vec_adj, path_cond=path_cond)
                if r_diff:
                    self.backprop_expr(e.rhs, _bind_if_complex(_mul(g_v, a), "_dmr"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=b, vec_adj=vec_adj, path_cond=path_cond)
                return
            if op == "/":
                self.record_ob("div", self.default_wrt_name(), self.default_cot_name(), "exact")
                a = _bind_if_complex(e.lhs, "_dl") if r_diff else e.lhs
                b = _bind_if_complex(e.rhs, "_dr")
                if l_diff:
                    self.backprop_expr(e.lhs, _bind_if_complex(_div(g_v, b), "_ddl"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=a, vec_adj=vec_adj, path_cond=path_cond)
                if r_diff:
                    db = _neg(_div(_mul(g_v, a), _mul(b, b)))
                    self.backprop_expr(e.rhs, _bind_if_complex(db, "_ddr"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=b, vec_adj=vec_adj, path_cond=path_cond)
                return
            if op == "pow":
                self.record_ob("pow", self.default_wrt_name(), self.default_cot_name(), "exact")
                a = _bind_if_complex(e.lhs, "_pl")
                b = _bind_if_complex(e.rhs, "_pr")
                if l_diff:
                    if isinstance(e.rhs, NumLit):
                        p_val = e.rhs.value
                        if p_val == 0.0:
                            da: Expr = NumLit(0.0)
                        elif p_val == 1.0:
                            da = g_v
                        elif p_val == 2.0:
                            da = _mul(g_v, _mul(NumLit(2.0), a))
                        elif p_val == 3.0:
                            da = _mul(g_v, _mul(NumLit(3.0), _mul(a, a)))
                        else:
                            da = _mul(g_v, _mul(NumLit(p_val), BinOp("pow", a, NumLit(p_val - 1.0))))
                    else:
                        da = _mul(g_v, _mul(b, BinOp("pow", a, _sub(b, NumLit(1.0)))))
                    self.backprop_expr(e.lhs, _bind_if_complex(da, "_dpl"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=a, vec_adj=vec_adj, path_cond=path_cond)
                if r_diff:
                    y = primal_hint if primal_hint is not None else _bind_if_complex(MaskExpr(BinOp(">", a, NumLit(0.0)), BinOp("pow", a, b), NumLit(0.0)), "_py")
                    safe_a = BinOp("max", a, NumLit(1e-30))
                    db = MaskExpr(BinOp(">", a, NumLit(0.0)), _mul(_mul(g_v, y), UnaryOp("log", safe_a)), NumLit(0.0))
                    self.backprop_expr(e.rhs, _bind_if_complex(db, "_dpr"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=b, vec_adj=vec_adj, path_cond=path_cond)
                return
            if op in ("max", "min"):
                tc = self.config.tie_convention
                self.record_ob("maxOp" if op == "max" else "minOp", self.default_wrt_name(), self.default_cot_name(), tc)
                a = _bind_if_complex(e.lhs, "_xl")
                b = _bind_if_complex(e.rhs, "_xr")
                strict_l = BinOp(">" if op == "max" else "<", a, b)
                strict_r = BinOp("<" if op == "max" else ">", a, b)
                le_l = BinOp(">=" if op == "max" else "<=", a, b)
                eq_ab = BinOp("==", a, b)
                if tc == "subgradient_half":
                    da = MaskExpr(strict_l, g_v, MaskExpr(eq_ab, _mul(g_v, NumLit(0.5)), NumLit(0.0)))
                    db = MaskExpr(strict_r, g_v, MaskExpr(eq_ab, _mul(g_v, NumLit(0.5)), NumLit(0.0)))
                elif tc == "left":
                    da = MaskExpr(le_l, g_v, NumLit(0.0))
                    db = MaskExpr(le_l, NumLit(0.0), g_v)
                elif tc == "right":
                    da = MaskExpr(strict_l, g_v, NumLit(0.0))
                    db = MaskExpr(strict_l, NumLit(0.0), g_v)
                else:  # "zero"
                    da = MaskExpr(strict_l, g_v, NumLit(0.0))
                    db = MaskExpr(strict_r, g_v, NumLit(0.0))
                if l_diff:
                    self.backprop_expr(e.lhs, _bind_if_complex(da, "_dxl"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=a, vec_adj=vec_adj, path_cond=path_cond)
                if r_diff:
                    self.backprop_expr(e.rhs, _bind_if_complex(db, "_dxr"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=b, vec_adj=vec_adj, path_cond=path_cond)
                return
            raise BeanCompileError(f"bean_grad: unsupported binary op {op!r}")

        if isinstance(e, ClampExpr):
            self.record_ob("clamp", self.default_wrt_name(), self.default_cot_name(), "exact")
            x_diff = self.expr_depends_on_diff(e.expr, diff_locals)
            lo_diff = self.expr_depends_on_diff(e.lo, diff_locals)
            hi_diff = self.expr_depends_on_diff(e.hi, diff_locals)
            if not (x_diff or lo_diff or hi_diff):
                return
            xv = _bind_if_complex(e.expr, "_cx")
            lv = _bind_if_complex(e.lo, "_cl")
            hv = _bind_if_complex(e.hi, "_ch")
            if x_diff:
                if not lo_diff and not hi_diff:
                    in_range = BinOp("&&", BinOp(">=", xv, lv), BinOp("<=", xv, hv))
                    dx = MaskExpr(in_range, g, NumLit(0.0))
                else:
                    in_strict = BinOp("&&", BinOp(">", xv, lv), BinOp("<", xv, hv))
                    at_lo = BinOp("==", xv, lv)
                    at_hi = BinOp("==", xv, hv)
                    tc = self.config.tie_convention
                    if tc == "subgradient_half":
                        dx = MaskExpr(in_strict, g, MaskExpr(BinOp("||", at_lo, at_hi), _mul(g, NumLit(0.5)), NumLit(0.0)))
                    elif tc == "left":
                        dx = MaskExpr(BinOp("&&", BinOp(">=", xv, lv), BinOp("<=", xv, hv)), g, NumLit(0.0))
                    else:
                        dx = MaskExpr(in_strict, g, NumLit(0.0))
                self.backprop_expr(e.expr, _bind_if_complex(dx, "_dcx"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=xv, vec_adj=vec_adj, path_cond=path_cond)
            if lo_diff:
                dlo = MaskExpr(BinOp("<", xv, lv), g, NumLit(0.0))
                self.backprop_expr(e.lo, _bind_if_complex(dlo, "_dcl"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=lv, vec_adj=vec_adj, path_cond=path_cond)
            if hi_diff:
                dhi = MaskExpr(BinOp(">", xv, hv), g, NumLit(0.0))
                self.backprop_expr(e.hi, _bind_if_complex(dhi, "_dch"), diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=hv, vec_adj=vec_adj, path_cond=path_cond)
            return

        if isinstance(e, MaskExpr):
            self.record_ob("mask", self.default_wrt_name(), self.default_cot_name(), "strict_zero_masked")
            t_diff = (not isinstance(e.true_val, AbsentExpr)) and self.expr_depends_on_diff(e.true_val, diff_locals)
            f_diff = (not isinstance(e.false_val, AbsentExpr)) and self.expr_depends_on_diff(e.false_val, diff_locals)
            if not t_diff and not f_diff:
                return
            g_v = _bind_if_complex(g, "_mg") if (t_diff and f_diff) else g
            if t_diff:
                t_cond = e.cond if path_cond is None else BinOp("&&", path_cond, e.cond)
                gt = _bind_if_complex(MaskExpr(t_cond, g_v, NumLit(0.0)), "_mt")
                self.backprop_expr(e.true_val, gt, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=t_cond)
            if f_diff:
                not_c = UnaryOp("!", e.cond)
                f_cond = not_c if path_cond is None else BinOp("&&", path_cond, not_c)
                gf = _bind_if_complex(MaskExpr(f_cond, g_v, NumLit(0.0)), "_mf")
                self.backprop_expr(e.false_val, gf, diff_locals, local_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=f_cond)
            return

        if isinstance(e, LetExpr):
            # Re-emit let bindings locally (guarded by `path_cond` when under a mask) and reverse through them
            dl = set(diff_locals)
            loc_adj: Dict[str, Expr] = {}
            for st in e.stmts:
                if path_cond is not None and len(st.targets) == 1:
                    emit_lets.append(LetStmt(st.targets, _guard(st.rhs)))
                else:
                    emit_lets.append(st)
                if self.expr_depends_on_diff(st.rhs, dl):
                    dl.update(st.targets)
            self.backprop_expr(e.result, g, dl, loc_adj, tensor_contribs, contract_contribs, emit_lets, vec_adj=vec_adj, path_cond=path_cond)
            for st in reversed(e.stmts):
                vn = st.targets[0]
                gv = loc_adj.get(vn, NumLit(0.0))
                if not _is_zero(gv):
                    self.backprop_expr(st.rhs, gv, dl, loc_adj, tensor_contribs, contract_contribs, emit_lets, primal_hint=VarRef(vn), vec_adj=vec_adj, path_cond=path_cond)
            for k, v in loc_adj.items():
                if k in diff_locals and all(k not in st.targets for st in e.stmts):
                    local_adj[k] = _add(local_adj.get(k, NumLit(0.0)), _guard(v))
            return

        raise BeanCompileError(f"bean_grad: unsupported expression node {type(e).__name__}")


# ============================================================================
# Saved Intermediate Matching & Byte Estimation
# ============================================================================

def _match_saved_intermediate(
    req_names: Sequence[str],
    prog: BeanProgram,
) -> Dict[str, str]:
    """Map forward variable/output name -> requested saved tensor input name."""
    if not req_names:
        return {}
    mapping: Dict[str, str] = {}
    out_names = {p.name for p in prog.outputs}

    # Collect all let bindings and their RHS expressions in the program
    let_rhs: Dict[str, Expr] = {}

    def walk(stmts: List[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, LetStmt):
                for t in st.targets:
                    let_rhs[t] = st.rhs
                if isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                    walk(st.rhs.body_stmts)
            elif isinstance(st, (ParStmt, ForStmt)):
                walk(st.body)
            elif isinstance(st, IfStmt):
                walk(st.then_body)
                walk(st.else_body)

    walk(prog.body)

    for req in req_names:
        if req in let_rhs or req in out_names:
            mapping[req] = req
            continue
        low = req.lower()
        # Canonical alias matching (Rstd -> rsqrt let, Mean -> sum/D let, LSE -> m + log(l) let)
        if low in ("rstd", "inv_rms", "inv_std"):
            for v, rhs in let_rhs.items():
                if isinstance(rhs, UnaryOp) and rhs.op == "rsqrt":
                    mapping[v] = req
                    break
        elif low in ("mean", "mu"):
            for v, rhs in let_rhs.items():
                if isinstance(rhs, BinOp) and rhs.op == "/" and isinstance(rhs.lhs, VarRef) and isinstance(rhs.rhs, UnaryOp) and rhs.rhs.op == "f32":
                    mapping[v] = req
                    break
        elif low in ("lse", "logsumexp"):
            if "lse" in out_names:
                mapping["lse"] = req
            else:
                found_lse = False
                for v, rhs in let_rhs.items():
                    if isinstance(rhs, BinOp) and rhs.op == "+" and isinstance(rhs.rhs, UnaryOp) and rhs.rhs.op == "log":
                        mapping[v] = req
                        found_lse = True
                        break
                if not found_lse:
                    # Also match OnlineLSE / OnlineSoftmax folds whose implicit LSE = m + log(l)
                    for rhs in let_rhs.values():
                        if isinstance(rhs, TileFoldExpr) and (
                            "OnlineLSE" in rhs.monoid or "OnlineSoftmax" in rhs.monoid
                        ):
                            mapping["lse"] = req
                            break
    return mapping


def _estimate_saved_bytes(saved_params: Sequence[Param]) -> str:
    if not saved_params:
        return "0"
    terms: List[str] = []
    for p in saved_params:
        bpe = DTYPE_SPECS[p.dtype].byte_size
        if not p.shape:
            terms.append(str(bpe))
        else:
            terms.append(" * ".join([str(bpe)] + list(p.shape)))
    return " + ".join(terms)


# ============================================================================
# Direct Store vs Scatter-Add Ownership Classification
# ============================================================================

def _is_direct_store_eligible(
    tensor: str,
    indices: List[Expr],
    enclosing_par_vars: List[str],
    total_write_sites_for_tensor: int,
    inside_non_par_loop: bool,
) -> bool:
    """Return True iff `dT[indices] := val` is strictly 1-to-1 (race-free direct store)."""
    if inside_non_par_loop or total_write_sites_for_tensor > 1:
        return False
    if len(indices) != len(enclosing_par_vars):
        return False
    idx_vars: List[str] = []
    for ix in indices:
        if not isinstance(ix, VarRef):
            return False
        idx_vars.append(ix.name)
    if len(set(idx_vars)) != len(idx_vars):
        return False
    return set(idx_vars) == set(enclosing_par_vars)


def _group_tensor_contribs(
    contribs: List[_TensorContrib],
) -> List[Tuple[str, List[Expr], Expr]]:
    """Fuse multiple cotangent contributions to the exact same `(tensor, indices)` key."""
    order: List[Tuple[str, Tuple[str, ...]]] = []
    grouped_ixs: Dict[Tuple[str, Tuple[str, ...]], List[Expr]] = {}
    grouped_val: Dict[Tuple[str, Tuple[str, ...]], Expr] = {}
    for tc in contribs:
        if _is_zero(tc.val):
            continue
        k = (tc.tensor, tuple(_expr_key(ix) for ix in tc.indices))
        if k not in grouped_val:
            order.append(k)
            grouped_ixs[k] = tc.indices
            grouped_val[k] = tc.val
        else:
            grouped_val[k] = _add(grouped_val[k], tc.val)
    return [(t, grouped_ixs[(t, ik)], grouped_val[(t, ik)]) for (t, ik) in order if not _is_zero(grouped_val[(t, ik)])]


# ============================================================================
# Block Reverse-Mode AD Helper (Scalar / Inner `par` / Fold Body)
# ============================================================================

def _reverse_straight_line_block(
    stmts: List[Stmt],
    ctx: _ADContext,
    outer_diff_vars: Set[str],
    init_adj: Optional[Dict[str, Expr]] = None,
    vec_diff_vars: Optional[Set[str]] = None,
) -> Tuple[
    List[Stmt],                          # emitted forward+backward lets
    Dict[str, Expr],                     # cotangents flowing to outer_diff_vars
    List[_TensorContrib],                # wrt tensor writes
    List[_ContractContrib],              # contract cotangents
    Dict[str, List[Tuple[Expr, Expr]]],  # local vector cotangents
]:
    """Differentiate a straight-line sequence of `LetStmt`s and `StoreStmt`s."""
    emit_lets: List[Stmt] = []
    diff_locals: Set[str] = set(outer_diff_vars) | set(vec_diff_vars or set())
    local_adj: Dict[str, Expr] = dict(init_adj or {})
    tensor_contribs: List[_TensorContrib] = []
    contract_contribs: List[_ContractContrib] = []
    vec_adj: Dict[str, List[Tuple[Expr, Expr]]] = {}

    fwd_lets: List[LetStmt] = []
    stores: List[StoreStmt] = []

    for st in stmts:
        if isinstance(st, LetStmt):
            emit_lets.append(st)
            ctx.recompute_vars.update(st.targets)
            fwd_lets.append(st)
            if ctx.expr_depends_on_diff(st.rhs, diff_locals):
                diff_locals.update(st.targets)
        elif isinstance(st, StoreStmt):
            stores.append(st)
        else:
            raise BeanCompileError(f"bean_grad: unexpected statement {type(st).__name__} in straight-line block")

    # Seed cotangents from stores to float outputs
    for st in reversed(stores):
        if st.target in ctx.cot_map:
            cot_t = ctx.cot_map[st.target]
            g_out = IndexExpr(cot_t, list(st.indices))
            ctx.backprop_expr(
                st.rhs, g_out, diff_locals, local_adj,
                tensor_contribs, contract_contribs, emit_lets,
                vec_adj=vec_adj,
            )

    # Reverse through forward lets
    for lst in reversed(fwd_lets):
        if len(lst.targets) != 1:
            continue
        vn = lst.targets[0]
        gv = local_adj.get(vn, NumLit(0.0))
        if not _is_zero(gv):
            ctx.backprop_expr(
                lst.rhs, gv, diff_locals, local_adj,
                tensor_contribs, contract_contribs, emit_lets,
                primal_hint=VarRef(vn), vec_adj=vec_adj,
            )

    outer_adj = {v: local_adj[v] for v in outer_diff_vars if v in local_adj and not _is_zero(local_adj[v])}
    return emit_lets, outer_adj, tensor_contribs, contract_contribs, vec_adj


# ============================================================================
# Pattern-Aware Structural AD Drivers (All Composing on `_ADContext`)
# ============================================================================

def _unwrap_outer_pars(p0: ParStmt) -> Tuple[List[ParStmt], List[Stmt]]:
    outer = [p0]
    cur = p0
    while len(cur.body) == 1 and isinstance(cur.body[0], ParStmt):
        nxt = cur.body[0]
        outer.append(nxt)
        cur = nxt
    return outer, cur.body


def _unwrap_outer_pars_row_block(p0: ParStmt) -> Tuple[List[ParStmt], List[Stmt]]:
    outer = [p0]
    cur = p0
    while len(cur.body) == 1 and isinstance(cur.body[0], ParStmt):
        nxt = cur.body[0]
        has_nested = any(
            isinstance(s, ParStmt) or (isinstance(s, LetStmt) and isinstance(s.rhs, (TileFoldExpr, ScanFoldExpr)))
            for s in nxt.body
        )
        if not has_nested:
            break
        outer.append(nxt)
        cur = nxt
    return outer, cur.body


def _build_pure_par_chain_bwd(
    outer_pars: List[ParStmt],
    leaf_body: List[Stmt],
    ctx: _ADContext,
    saved_map: Dict[str, str],
) -> List[Stmt]:
    """Differentiate a pure N-D `par` chain (elementwise, broadcast, gather, GEMM, Linear+Act)."""
    par_vars = [p.var for p in outer_pars]
    par_bounds = [p.bound for p in outer_pars]

    # Separate contract lets so nonlinear epilogues can recompute `z = tile_fold k ...` cleanly in Pattern 1
    rewritten_stmts: List[Stmt] = []
    contract_var_map: Dict[str, ContractExpr] = {}
    saved_val_subst: Dict[str, Expr] = {}

    for st in leaf_body:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            tname = st.targets[0]
            if not ctx.config.checkpoint and tname in saved_map:
                sname = ctx.ensure_saved_param(saved_map[tname], "f32", par_bounds)
                saved_val_subst[tname] = IndexExpr(sname, [VarRef(v) for v in par_vars])
                ctx.record_ob("checkpointEquiv", tname, ctx.default_cot_name(), "saved_stats_reuse")
                # Still track contracts inside if needed for gradient routing!
                if isinstance(st.rhs, ContractExpr):
                    contract_var_map[tname] = st.rhs
                continue
            rhs_s = _subst_expr(st.rhs, saved_val_subst)
            if isinstance(rhs_s, ContractExpr):
                contract_var_map[tname] = rhs_s
                rewritten_stmts.append(LetStmt([tname], _expand_contract_to_sum_fold(rhs_s, ctx.tp, ctx.ngen)))
            elif _has_contract_expr(rhs_s):
                # Hoist contracts out of compound expression into named lets
                def _hoist_contracts(e_in: Expr) -> Expr:
                    if isinstance(e_in, ContractExpr):
                        cn = ctx.ngen.fresh("_cdot")
                        contract_var_map[cn] = e_in
                        rewritten_stmts.append(LetStmt([cn], _expand_contract_to_sum_fold(e_in, ctx.tp, ctx.ngen)))
                        return VarRef(cn)
                    if isinstance(e_in, UnaryOp):
                        return UnaryOp(e_in.op, _hoist_contracts(e_in.arg))
                    if isinstance(e_in, BinOp):
                        return BinOp(e_in.op, _hoist_contracts(e_in.lhs), _hoist_contracts(e_in.rhs))
                    if isinstance(e_in, MaskExpr):
                        return MaskExpr(_hoist_contracts(e_in.cond), _hoist_contracts(e_in.true_val), _hoist_contracts(e_in.false_val))
                    if isinstance(e_in, ClampExpr):
                        return ClampExpr(_hoist_contracts(e_in.expr), _hoist_contracts(e_in.lo), _hoist_contracts(e_in.hi))
                    return e_in
                rewritten_stmts.append(LetStmt([tname], _hoist_contracts(rhs_s)))
            else:
                rewritten_stmts.append(LetStmt([tname], rhs_s))
        elif isinstance(st, StoreStmt):
            rhs_s = _subst_expr(st.rhs, saved_val_subst)
            if _has_contract_expr(rhs_s):
                def _hoist_c_store(e_in: Expr) -> Expr:
                    if isinstance(e_in, ContractExpr):
                        cn = ctx.ngen.fresh("_cdot")
                        contract_var_map[cn] = e_in
                        rewritten_stmts.append(LetStmt([cn], _expand_contract_to_sum_fold(e_in, ctx.tp, ctx.ngen)))
                        return VarRef(cn)
                    if isinstance(e_in, UnaryOp):
                        return UnaryOp(e_in.op, _hoist_c_store(e_in.arg))
                    if isinstance(e_in, BinOp):
                        return BinOp(e_in.op, _hoist_c_store(e_in.lhs), _hoist_c_store(e_in.rhs))
                    if isinstance(e_in, MaskExpr):
                        return MaskExpr(_hoist_c_store(e_in.cond), _hoist_c_store(e_in.true_val), _hoist_c_store(e_in.false_val))
                    if isinstance(e_in, ClampExpr):
                        return ClampExpr(_hoist_c_store(e_in.expr), _hoist_c_store(e_in.lo), _hoist_c_store(e_in.hi))
                    return e_in
                rewritten_stmts.append(StoreStmt(st.node_id, st.target, st.indices, _hoist_c_store(rhs_s), is_atomic=st.is_atomic))
            else:
                rewritten_stmts.append(StoreStmt(st.node_id, st.target, st.indices, rhs_s, is_atomic=st.is_atomic))
        else:
            rewritten_stmts.append(st)

    # Differentiate the straight-line epilogue (treating contract_var_map keys as diff leaves!)
    contract_vars = set(contract_var_map.keys())
    epilogue_stmts: List[Stmt] = []
    fwd_folds: List[LetStmt] = []
    for st in rewritten_stmts:
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            fwd_folds.append(st)
            ctx.recompute_vars.update(st.targets)
        else:
            epilogue_stmts.append(st)

    emit_lets, contract_adj, tensor_contribs, direct_contracts, _ = _reverse_straight_line_block(
        epilogue_stmts, ctx, outer_diff_vars=contract_vars,
    )

    # Collect all active contract cotangents
    all_contract_contribs: List[_ContractContrib] = list(direct_contracts)
    for cname, cexpr in contract_var_map.items():
        cg = contract_adj.get(cname, NumLit(0.0))
        if not _is_zero(cg):
            all_contract_contribs.append(_ContractContrib(cexpr, cg))
            assert isinstance(cexpr.lhs, IndexExpr) and isinstance(cexpr.rhs, IndexExpr)
            if cexpr.lhs.tensor in ctx.wrt_set:
                ctx.record_ob("contractLhs", cexpr.lhs.tensor, ctx.default_cot_name(), "exact")
            if cexpr.rhs.tensor in ctx.wrt_set:
                ctx.record_ob("contractRhs", cexpr.rhs.tensor, ctx.default_cot_name(), "exact")

    # Group tensor writes outside contractions
    grouped_direct = _group_tensor_contribs(tensor_contribs)

    # Count total write sites per wrt tensor (across direct + contractions)
    write_site_counts: Dict[str, int] = {}
    for t, _, _ in grouped_direct:
        write_site_counts[t] = write_site_counts.get(t, 0) + 1
    for cc in all_contract_contribs:
        assert isinstance(cc.contract.lhs, IndexExpr) and isinstance(cc.contract.rhs, IndexExpr)
        if cc.contract.lhs.tensor in ctx.wrt_set:
            write_site_counts[cc.contract.lhs.tensor] = write_site_counts.get(cc.contract.lhs.tensor, 0) + 1
        if cc.contract.rhs.tensor in ctx.wrt_set:
            write_site_counts[cc.contract.rhs.tensor] = write_site_counts.get(cc.contract.rhs.tensor, 0) + 1

    # Assemble leaf body: forward folds (only kept if DCE keeps them!) + epilogue lets + stores + contract inner par(s)
    bwd_body: List[Stmt] = list(fwd_folds) + list(emit_lets)

    for t, idxs, val in grouped_direct:
        direct_ok = _is_direct_store_eligible(t, idxs, par_vars, write_site_counts[t], inside_non_par_loop=False)
        if not direct_ok:
            if any(not isinstance(ix, VarRef) for ix in idxs):
                ctx.record_ob("gatherScatter", t, ctx.default_cot_name(), "exact")
            else:
                ctx.record_ob("broadcast", t, ctx.default_cot_name(), "exact")
        bwd_body.append(StoreStmt(
            ctx.ngen.fresh_node("s"),
            ctx.grad_map[t],
            idxs,
            val,
            is_atomic=not direct_ok,
        ))

    # Group contract adjoints by contraction dimension K
    by_kdim: Dict[str, List[_ContractContrib]] = {}
    for cc in all_contract_contribs:
        kdim = ctx.tp.contracts[cc.contract.node_id].k_dim
        by_kdim.setdefault(kdim, []).append(cc)

    for kdim, ccs in by_kdim.items():
        k_var = ctx.ngen.fresh("_k")
        k_contribs: List[_TensorContrib] = []
        for cc in ccs:
            assert isinstance(cc.contract.lhs, IndexExpr) and isinstance(cc.contract.rhs, IndexExpr)
            lhs_t, rhs_t = cc.contract.lhs.tensor, cc.contract.rhs.tensor
            lhs_pref = [ix for ix in cc.contract.lhs.indices[:-1] if ix is not None]
            rhs_pref = [ix for ix in cc.contract.rhs.indices[:-1] if ix is not None]
            if lhs_t in ctx.wrt_set:
                k_contribs.append(_TensorContrib(
                    lhs_t,
                    lhs_pref + [VarRef(k_var)],
                    _mul(cc.cotangent, IndexExpr(rhs_t, rhs_pref + [VarRef(k_var)])),
                ))
            if rhs_t in ctx.wrt_set:
                k_contribs.append(_TensorContrib(
                    rhs_t,
                    rhs_pref + [VarRef(k_var)],
                    _mul(cc.cotangent, IndexExpr(lhs_t, lhs_pref + [VarRef(k_var)])),
                ))
        k_grouped = _group_tensor_contribs(k_contribs)
        k_stmts: List[Stmt] = []
        for t, idxs, val in k_grouped:
            # Contraction reduces over outer par dims (e.g. n for dX[m, k], m for dW[n, k]) -> scatter_add
            direct_ok = _is_direct_store_eligible(t, idxs, par_vars + [k_var], write_site_counts[t], inside_non_par_loop=False)
            k_stmts.append(StoreStmt(
                ctx.ngen.fresh_node("s"),
                ctx.grad_map[t],
                idxs,
                val,
                is_atomic=not direct_ok,
            ))
        if k_stmts:
            bwd_body.append(ParStmt(ctx.ngen.fresh_node("p"), k_var, kdim, k_stmts))

    bwd_body = _dce_stmts(bwd_body)

    # Wrap back in outer_pars
    cur: List[Stmt] = bwd_body
    for opar in reversed(outer_pars):
        cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
    return cur


# ============================================================================
# Row-Block Reverse-Mode AD (Scalar Folds + Inner `par`s + Saved Stats Reuse)
# ============================================================================

def _find_lse_aliases(stmts: List[Stmt]) -> Dict[str, Tuple[str, str]]:
    """Detect `let lse_v = m + log(l)` bindings so OnlineLSE can use exact shift-invariant weights."""
    out: Dict[str, Tuple[str, str]] = {}
    for st in stmts:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            rhs = st.rhs
            if (
                isinstance(rhs, BinOp) and rhs.op == "+"
                and isinstance(rhs.lhs, VarRef)
                and isinstance(rhs.rhs, UnaryOp) and rhs.rhs.op == "log"
                and isinstance(rhs.rhs.arg, VarRef)
            ):
                out[st.targets[0]] = (rhs.lhs.name, rhs.rhs.arg.name)
            elif (
                isinstance(rhs, BinOp) and rhs.op == "+"
                and isinstance(rhs.rhs, VarRef)
                and isinstance(rhs.lhs, UnaryOp) and rhs.lhs.op == "log"
                and isinstance(rhs.lhs.arg, VarRef)
            ):
                out[st.targets[0]] = (rhs.rhs.name, rhs.lhs.arg.name)
    return out


def _build_row_block_bwd(
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    ctx: _ADContext,
    saved_map: Dict[str, str],
) -> List[Stmt]:
    """General reverse-mode AD for N-D Row-Block programs with 1+ scalar `tile_fold`s and 0+ inner `par`s.

    Handles RMSNorm, LayerNorm+GELU, OnlineSoftmax, RMSNorm+SwiGLU, Row-Sum/Max/Min/LSE,
    and arbitrary compositions of sequential scalar folds + pointwise inner loops.
    Supports BOTH `checkpoint=True` recomputation AND `saved_intermediates` reuse!
    """
    outer_vars = [p.var for p in outer_pars]
    outer_bounds = [p.bound for p in outer_pars]
    lse_aliases = _find_lse_aliases(inner_body)

    # Map OnlineLSE fold targets (m, l) -> any lse_var = m + log(l)
    ml_to_lse: Dict[Tuple[str, str], str] = {pair: lse_v for lse_v, pair in lse_aliases.items()}

    # 1. Forward pass analysis: track saved substitutions and forward statements
    saved_subst: Dict[str, Expr] = {}
    outer_diff_vars: Set[str] = set()
    fwd_stmts: List[Stmt] = []
    # Map forward output tensor name -> RHS expression if stored at outer scope
    out_store_to_var: Dict[str, str] = {}

    for st in inner_body:
        if isinstance(st, LetStmt):
            if len(st.targets) == 1 and not ctx.config.checkpoint and st.targets[0] in saved_map:
                tname = st.targets[0]
                sname = ctx.ensure_saved_param(saved_map[tname], "f32", outer_bounds)
                saved_subst[tname] = IndexExpr(sname, [VarRef(v) for v in outer_vars])
                ctx.record_ob("checkpointEquiv", tname, ctx.default_cot_name(), "saved_stats_reuse")
                # Even though `tname` is loaded from saved tensor, it STILL differentiates backward through its defining RHS!
                if ctx.expr_depends_on_diff(st.rhs, outer_diff_vars):
                    outer_diff_vars.add(tname)
                fwd_stmts.append(st)
                continue
            if len(st.targets) > 1 and not ctx.config.checkpoint and all(t in saved_map for t in st.targets):
                for t in st.targets:
                    sname = ctx.ensure_saved_param(saved_map[t], "f32", outer_bounds)
                    saved_subst[t] = IndexExpr(sname, [VarRef(v) for v in outer_vars])
                    ctx.record_ob("checkpointEquiv", t, ctx.default_cot_name(), "saved_stats_reuse")
                if ctx.expr_depends_on_diff(st.rhs, outer_diff_vars):
                    outer_diff_vars.update(st.targets)
                fwd_stmts.append(st)
                continue
            if ctx.expr_depends_on_diff(st.rhs, outer_diff_vars):
                outer_diff_vars.update(st.targets)
            fwd_stmts.append(st)
        elif isinstance(st, StoreStmt):
            if isinstance(st.rhs, VarRef):
                out_store_to_var[st.target] = st.rhs.name
                if not ctx.config.checkpoint and st.target in saved_map and st.rhs.name not in saved_subst:
                    sname = ctx.ensure_saved_param(saved_map[st.target], "f32", outer_bounds)
                    saved_subst[st.rhs.name] = IndexExpr(sname, [VarRef(v) for v in outer_vars])
                    ctx.record_ob("checkpointEquiv", st.target, ctx.default_cot_name(), "saved_stats_reuse")
            fwd_stmts.append(st)
        else:
            fwd_stmts.append(st)

    # Emit forward recomputation lets for non-saved outer lets/folds (DCE will drop unused ones!)
    bwd_prefix_stmts: List[Stmt] = []
    for st in fwd_stmts:
        if isinstance(st, LetStmt):
            if all(t in saved_subst for t in st.targets):
                continue
            rhs_sub = _subst_expr(st.rhs, saved_subst)
            bwd_prefix_stmts.append(LetStmt(list(st.targets), rhs_sub))
            ctx.recompute_vars.update(st.targets)
            if ctx.config.checkpoint:
                ctx.record_ob("checkpointEquiv", st.targets[0], ctx.default_cot_name(), "checkpoint_recompute")

    # 2. Reverse pass through `fwd_stmts`
    outer_adj: Dict[str, Expr] = {}
    bwd_mid_stmts: List[Stmt] = []
    outer_tensor_contribs: List[_TensorContrib] = []
    # Per inner-bound fused column pass: bound -> (canonical_var, list of prep lets, list of _TensorContrib)
    per_bound_lets: Dict[str, List[Stmt]] = {}
    per_bound_contribs: Dict[str, List[_TensorContrib]] = {}
    per_bound_var: Dict[str, str] = {}

    def _get_bound_var(bound: str, preferred: str) -> str:
        if bound not in per_bound_var:
            per_bound_var[bound] = preferred
            per_bound_lets[bound] = []
            per_bound_contribs[bound] = []
        return per_bound_var[bound]

    # Track whether a `lse = m + log(l)` binding has already absorbed its adjoint into `lse_var`
    absorbed_lse_folds: Dict[Tuple[str, str], Expr] = {}

    for st in reversed(fwd_stmts):
        if isinstance(st, StoreStmt):
            if st.target in ctx.cot_map:
                g_out = IndexExpr(ctx.cot_map[st.target], list(st.indices))
                rhs_sub = _subst_expr(st.rhs, saved_subst)
                # Note: if st.rhs is VarRef(v) and v is in saved_subst, keep VarRef(v) as target for adjoint!
                if isinstance(st.rhs, VarRef) and st.rhs.name in outer_diff_vars:
                    outer_adj[st.rhs.name] = _add(outer_adj.get(st.rhs.name, NumLit(0.0)), g_out)
                else:
                    ctx.backprop_expr(
                        rhs_sub, g_out, outer_diff_vars, outer_adj,
                        outer_tensor_contribs, [], bwd_mid_stmts,
                    )
            continue

        if isinstance(st, ParStmt):
            cvar = _get_bound_var(st.bound, st.var)
            ren = {st.var: VarRef(cvar)} if st.var != cvar else {}
            sub_env = {**saved_subst, **ren}
            # Preserve outer_diff_vars that are in saved_subst ONLY in primal expressions (still track adj to var name!)
            # So substitute saved_subst ONLY inside expressions where we read primal values, OR keep var name as a let!
            # Cleanest: bind saved_subst vars to their original name ONLY if not already defined?
            # Wait: if `inv_rms` is substituted by `Rstd[r]`, then `backprop_expr` would see `Rstd[r]` (not in wrt_set)
            # instead of `VarRef("inv_rms")`!
            # SOLUTION: Keep `let inv_rms = Rstd[r]` at the top of `bwd_prefix_stmts`!
            # That's 0 ops, preserves `VarRef("inv_rms")` everywhere, and eliminates recomputing `s_sq` and `rsqrt(...)`!
            # (We handle this cleanly right below by emitting `let tname = saved_tensor[outer_vars]`!)
            renamed_body = [_subst_stmt(s, ren) for s in st.body]
            # Avoid name collisions when merging multiple passes over the same bound
            inner_lets, inner_outer_adj, inner_t_contribs, inner_c_contribs, _ = _reverse_straight_line_block(
                renamed_body, ctx, outer_diff_vars=outer_diff_vars,
            )
            if inner_c_contribs:
                raise BeanCompileError("bean_grad: unexpected contract inside inner row-block par")
            # For every outer variable that received a cotangent inside `par cvar in 0..bound`,
            # reduce it with a `tile_fold cvar in 0..bound using Sum`!
            for ovar, contrib_expr in inner_outer_adj.items():
                fold_body_clean = _dce_stmts(
                    list(inner_lets) + [StoreStmt("_tmp", "_tmp", [], contrib_expr)]
                )
                fold_lets = [s for s in fold_body_clean if isinstance(s, LetStmt)]
                red_nm = ctx.ngen.fresh(f"_d_{ovar}")
                bwd_mid_stmts.append(LetStmt(
                    [red_nm],
                    TileFoldExpr(ctx.ngen.fresh_node("f"), cvar, st.bound, "Sum", fold_lets, contrib_expr),
                ))
                outer_adj[ovar] = _add(outer_adj.get(ovar, NumLit(0.0)), VarRef(red_nm))
                ctx.record_ob("sumReduce", ovar, ctx.default_cot_name(), "exact", f"par_to_outer_{ovar}")

            # Record inner tensor writes for final fused `par cvar in 0..bound`
            if inner_t_contribs:
                # Rename inner let vars uniquely so multiple passes over the same bound never collide
                ren_inner: Dict[str, Expr] = {}
                for il in inner_lets:
                    assert isinstance(il, LetStmt)
                    new_tgts = []
                    for t in il.targets:
                        nt = ctx.ngen.fresh(t)
                        ren_inner[t] = VarRef(nt)
                        new_tgts.append(nt)
                    per_bound_lets[st.bound].append(LetStmt(new_tgts, _subst_expr(il.rhs, ren_inner)))
                for tc in inner_t_contribs:
                    per_bound_contribs[st.bound].append(_TensorContrib(
                        tc.tensor,
                        [_subst_expr(ix, ren_inner) for ix in tc.indices],
                        _subst_expr(tc.val, ren_inner),
                    ))
            continue

        if isinstance(st, LetStmt) and not isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
            vn = st.targets[0]
            gv = outer_adj.get(vn, NumLit(0.0))
            if _is_zero(gv):
                continue
            # Check if `vn = m + log(l)` for an OnlineLSE fold (exact shift-invariant shortcut!)
            if vn in lse_aliases:
                m_var, l_var = lse_aliases[vn]
                absorbed_lse_folds[(m_var, l_var)] = _add(
                    absorbed_lse_folds.get((m_var, l_var), NumLit(0.0)), gv
                )
                ctx.record_ob("onlineLSE", vn, ctx.default_cot_name(), "exact", "lse_shift_invariant")
                continue
            # Bind gv if complex
            if not isinstance(gv, (NumLit, VarRef)):
                gv_nm = ctx.ngen.fresh(f"_adj_{vn}")
                bwd_mid_stmts.append(LetStmt([gv_nm], gv))
                gv = VarRef(gv_nm)
            ctx.backprop_expr(
                st.rhs, gv, outer_diff_vars, outer_adj,
                outer_tensor_contribs, [], bwd_mid_stmts,
                primal_hint=VarRef(vn),
            )
            continue

        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            f = st.rhs
            minfo = parse_monoid_info(f.monoid)
            cvar = _get_bound_var(f.bound, f.var)
            ren = {f.var: VarRef(cvar)} if f.var != cvar else {}
            f_body_ren = [_subst_stmt(s, ren) for s in f.body_stmts]
            f_res_ren = _subst_expr(f.result, ren)

            # Unwrap optional outer `mask(cond, ..., absent)` on fold result
            whole_guard, f_res_inner = _unwrap_absent(f_res_ren)
            if minfo.input_arity == 1:
                comp_inputs = [f_res_inner]
            else:
                assert isinstance(f_res_inner, TupleExpr)
                comp_inputs = list(f_res_inner.elems)

            # Compute per-component cotangent expressions inside `cvar in 0..f.bound`
            st_pos = 0
            in_pos = 0
            fold_comp_pairs: List[Tuple[Expr, Expr]] = []  # (comp_input_expr, comp_cotangent)
            any_active = False

            for comp in minfo.components:
                if comp == "Sum":
                    t_name = st.targets[st_pos]; st_pos += 1
                    c_in = comp_inputs[in_pos]; in_pos += 1
                    g_c = outer_adj.get(t_name, NumLit(0.0))
                    if not _is_zero(g_c):
                        any_active = True
                        if not isinstance(g_c, (NumLit, VarRef)):
                            gnm = ctx.ngen.fresh(f"_adj_{t_name}")
                            bwd_mid_stmts.append(LetStmt([gnm], g_c))
                            g_c = VarRef(gnm)
                        ctx.record_ob("sumReduce", t_name, ctx.default_cot_name(), "exact")
                        fold_comp_pairs.append((c_in, g_c))
                elif comp in ("Max", "Min"):
                    t_name = st.targets[st_pos]; st_pos += 1
                    c_in = comp_inputs[in_pos]; in_pos += 1
                    g_c = outer_adj.get(t_name, NumLit(0.0))
                    if not _is_zero(g_c):
                        any_active = True
                        if not isinstance(g_c, (NumLit, VarRef)):
                            gnm = ctx.ngen.fresh(f"_adj_{t_name}")
                            bwd_mid_stmts.append(LetStmt([gnm], g_c))
                            g_c = VarRef(gnm)
                        c_guard, c_val = _unwrap_absent(c_in)
                        eq_mx = BinOp("==", c_val, VarRef(t_name))
                        if c_guard is not None:
                            eq_mx = BinOp("&&", c_guard, eq_mx)
                        if whole_guard is not None:
                            eq_mx = BinOp("&&", whole_guard, eq_mx)
                        tc = ctx.config.tie_convention
                        ctx.record_ob("maxReduce" if comp == "Max" else "minReduce", t_name, ctx.default_cot_name(), tc)
                        if tc == "left":
                            am_v = ctx.ngen.fresh(f"_amv_{t_name}")
                            am_i = ctx.ngen.fresh(f"_ami_{t_name}")
                            am_mon = "ArgMax" if comp == "Max" else "ArgMin"
                            bwd_mid_stmts.append(LetStmt(
                                [am_v, am_i],
                                TileFoldExpr(
                                    ctx.ngen.fresh_node("f"), cvar, f.bound, am_mon,
                                    list(f_body_ren),
                                    c_val if c_guard is None else MaskExpr(c_guard, c_val, AbsentExpr()),
                                ),
                            ))
                            g_el = MaskExpr(BinOp("==", VarRef(cvar), VarRef(am_i)), g_c, NumLit(0.0))
                        else:
                            # Count ties for subgradient_half / zero / right
                            cnt_nm = ctx.ngen.fresh(f"_tie_cnt_{t_name}")
                            bwd_mid_stmts.append(LetStmt(
                                [cnt_nm],
                                TileFoldExpr(
                                    ctx.ngen.fresh_node("f"), cvar, f.bound, "Sum",
                                    list(f_body_ren),
                                    MaskExpr(eq_mx, NumLit(1.0), NumLit(0.0)),
                                ),
                            ))
                            if tc == "subgradient_half":
                                g_el = MaskExpr(eq_mx, _div(g_c, BinOp("max", VarRef(cnt_nm), NumLit(1.0))), NumLit(0.0))
                            elif tc == "zero":
                                g_el = MaskExpr(BinOp("&&", eq_mx, BinOp("<=", VarRef(cnt_nm), NumLit(1.0))), g_c, NumLit(0.0))
                            else:
                                g_el = MaskExpr(eq_mx, _div(g_c, BinOp("max", VarRef(cnt_nm), NumLit(1.0))), NumLit(0.0))
                        fold_comp_pairs.append((c_val, g_el))
                elif comp == "OnlineLSE":
                    m_name, l_name = st.targets[st_pos], st.targets[st_pos + 1]
                    st_pos += 2
                    c_in = comp_inputs[in_pos]; in_pos += 1
                    c_guard, c_unw = _unwrap_absent(c_in)
                    z_expr = _resolve_lse_arg(c_unw, f_body_ren)
                    g_lse = absorbed_lse_folds.get((m_name, l_name), NumLit(0.0))
                    gm = outer_adj.get(m_name, NumLit(0.0))
                    gl = outer_adj.get(l_name, NumLit(0.0))
                    if not (_is_zero(g_lse) and _is_zero(gm) and _is_zero(gl)):
                        any_active = True
                        lse_var_name = ml_to_lse.get((m_name, l_name))
                        ctx.record_ob("onlineLSE", m_name, ctx.default_cot_name(), "exact")
                        eff_g = NumLit(0.0)
                        if not _is_zero(g_lse):
                            if not isinstance(g_lse, (NumLit, VarRef)):
                                gnm = ctx.ngen.fresh("_adj_lse")
                                bwd_mid_stmts.append(LetStmt([gnm], g_lse))
                                g_lse = VarRef(gnm)
                            if lse_var_name is not None:
                                w_lse = UnaryOp("exp", _sub(z_expr, VarRef(lse_var_name)))
                            else:
                                w_lse = _div(UnaryOp("exp", _sub(z_expr, VarRef(m_name))), VarRef(l_name))
                            eff_g = _add(eff_g, _mul(g_lse, w_lse))
                        if not (_is_zero(gm) and _is_zero(gl)):
                            # General (m, l) Jacobian: gl * exp(z - m) + (gm - gl * l) * d(max)/dz
                            if not isinstance(gl, (NumLit, VarRef)):
                                gl_nm = ctx.ngen.fresh("_adj_l")
                                bwd_mid_stmts.append(LetStmt([gl_nm], gl))
                                gl = VarRef(gl_nm)
                            eff_g = _add(eff_g, _mul(gl, UnaryOp("exp", _sub(z_expr, VarRef(m_name)))))
                            rem_m = _sub(gm, _mul(gl, VarRef(l_name)))
                            if not _is_zero(rem_m):
                                rem_nm = ctx.ngen.fresh("_rem_m")
                                bwd_mid_stmts.append(LetStmt([rem_nm], rem_m))
                                eq_m = BinOp("==", z_expr, VarRef(m_name))
                                if c_guard is not None:
                                    eq_m = BinOp("&&", c_guard, eq_m)
                                cnt_nm = ctx.ngen.fresh("_tie_m")
                                bwd_mid_stmts.append(LetStmt(
                                    [cnt_nm],
                                    TileFoldExpr(
                                        ctx.ngen.fresh_node("f"), cvar, f.bound, "Sum",
                                        list(f_body_ren),
                                        MaskExpr(eq_m, NumLit(1.0), NumLit(0.0)),
                                    ),
                                ))
                                eff_g = _add(eff_g, MaskExpr(eq_m, _div(VarRef(rem_nm), BinOp("max", VarRef(cnt_nm), NumLit(1.0))), NumLit(0.0)))
                        if c_guard is not None:
                            eff_g = MaskExpr(c_guard, eff_g, NumLit(0.0))
                        if whole_guard is not None:
                            eff_g = MaskExpr(whole_guard, eff_g, NumLit(0.0))
                        fold_comp_pairs.append((z_expr, eff_g))
                else:
                    raise BeanCompileError(f"bean_grad: unsupported row-block monoid component {comp!r}")

            if not any_active:
                continue

            # Backprop through fold body + component inputs
            f_emit_lets: List[Stmt] = []
            f_diff_locals: Set[str] = set(outer_diff_vars)
            f_local_adj: Dict[str, Expr] = {}
            f_t_contribs: List[_TensorContrib] = []
            f_c_contribs: List[_ContractContrib] = []

            for bst in f_body_ren:
                assert isinstance(bst, LetStmt)
                f_emit_lets.append(bst)
                ctx.recompute_vars.update(bst.targets)
                if ctx.expr_depends_on_diff(bst.rhs, f_diff_locals):
                    f_diff_locals.update(bst.targets)

            for comp_in_expr, comp_g in fold_comp_pairs:
                if whole_guard is not None:
                    comp_g = MaskExpr(whole_guard, comp_g, NumLit(0.0))
                ctx.backprop_expr(
                    comp_in_expr, comp_g, f_diff_locals, f_local_adj,
                    f_t_contribs, f_c_contribs, f_emit_lets,
                )

            for bst in reversed(f_body_ren):
                assert isinstance(bst, LetStmt)
                if len(bst.targets) == 1:
                    vn = bst.targets[0]
                    gv = f_local_adj.get(vn, NumLit(0.0))
                    if not _is_zero(gv):
                        ctx.backprop_expr(
                            bst.rhs, gv, f_diff_locals, f_local_adj,
                            f_t_contribs, f_c_contribs, f_emit_lets,
                            primal_hint=VarRef(vn),
                        )

            # Propagate any cotangent flowing to outer_diff_vars (e.g. `mu` inside LayerNorm variance fold!)
            for ovar in outer_diff_vars:
                if ovar in f_local_adj and not _is_zero(f_local_adj[ovar]):
                    oc = f_local_adj[ovar]
                    clean_fl = _dce_stmts(list(f_emit_lets) + [StoreStmt("_tmp", "_tmp", [], oc)])
                    fl_lets = [s for s in clean_fl if isinstance(s, LetStmt)]
                    red_nm = ctx.ngen.fresh(f"_df_{ovar}")
                    bwd_mid_stmts.append(LetStmt(
                        [red_nm],
                        TileFoldExpr(ctx.ngen.fresh_node("f"), cvar, f.bound, "Sum", fl_lets, oc),
                    ))
                    outer_adj[ovar] = _add(outer_adj.get(ovar, NumLit(0.0)), VarRef(red_nm))
                    ctx.record_ob("sumReduce", ovar, ctx.default_cot_name(), "exact")

            # Record fold wrt tensor writes into fused per-bound column pass
            if f_t_contribs:
                ren_f: Dict[str, Expr] = {}
                for il in f_emit_lets:
                    assert isinstance(il, LetStmt)
                    new_tgts = []
                    for t in il.targets:
                        nt = ctx.ngen.fresh(t)
                        ren_f[t] = VarRef(nt)
                        new_tgts.append(nt)
                    per_bound_lets[f.bound].append(LetStmt(new_tgts, _subst_expr(il.rhs, ren_f)))
                for tc in f_t_contribs:
                    per_bound_contribs[f.bound].append(_TensorContrib(
                        tc.tensor,
                        [_subst_expr(ix, ren_f) for ix in tc.indices],
                        _subst_expr(tc.val, ren_f),
                    ))
            continue

    # Fix saved-var bindings: prepend `let v = saved_tensor[outer_vars]` for every saved var!
    saved_let_stmts: List[Stmt] = [
        LetStmt([v], expr) for v, expr in saved_subst.items()
    ]
    # Re-build bwd_prefix_stmts WITHOUT substituting saved_subst inside expressions (since saved_let_stmts defines them!)
    # AND without recomputing the saved vars themselves!
    clean_prefix_stmts: List[Stmt] = list(saved_let_stmts)
    for st in fwd_stmts:
        if isinstance(st, LetStmt):
            if all(t in saved_subst for t in st.targets):
                continue
            clean_prefix_stmts.append(st)

    # Count total write sites per wrt tensor across outer + all per-bound passes
    grouped_outer = _group_tensor_contribs(outer_tensor_contribs)
    grouped_by_bound: Dict[str, List[Tuple[str, List[Expr], Expr]]] = {
        b: _group_tensor_contribs(cs) for b, cs in per_bound_contribs.items()
    }
    write_sites: Dict[str, int] = {}
    for t, _, _ in grouped_outer:
        write_sites[t] = write_sites.get(t, 0) + 1
    for b, gl in grouped_by_bound.items():
        for t, _, _ in gl:
            write_sites[t] = write_sites.get(t, 0) + 1

    # Assemble outer body
    full_body: List[Stmt] = clean_prefix_stmts + bwd_mid_stmts

    for t, idxs, val in grouped_outer:
        direct_ok = _is_direct_store_eligible(t, idxs, outer_vars, write_sites[t], inside_non_par_loop=False)
        if not direct_ok:
            ctx.record_ob("broadcast", t, ctx.default_cot_name(), "exact")
        full_body.append(StoreStmt(
            ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=not direct_ok,
        ))

    for b, gl in grouped_by_bound.items():
        if not gl:
            continue
        cvar = per_bound_var[b]
        p_body: List[Stmt] = list(per_bound_lets[b])
        for t, idxs, val in gl:
            direct_ok = _is_direct_store_eligible(t, idxs, outer_vars + [cvar], write_sites[t], inside_non_par_loop=False)
            if not direct_ok:
                ctx.record_ob("broadcast", t, ctx.default_cot_name(), "exact")
            p_body.append(StoreStmt(
                ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=not direct_ok,
            ))
        p_body = _dce_stmts(p_body)
        full_body.append(ParStmt(ctx.ngen.fresh_node("p"), cvar, b, p_body))

    full_body = _dce_stmts(full_body)
    cur: List[Stmt] = full_body
    for opar in reversed(outer_pars):
        cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
    return cur


# ============================================================================
# Contracting Scalar Fold Reverse-Mode AD (e.g. FLCE `Product(OnlineLSE, Sum)`)
# ============================================================================

def _build_contract_fold_bwd(
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    fold_let: LetStmt,
    ctx: _ADContext,
    saved_map: Dict[str, str],
) -> List[Stmt]:
    """Reverse-mode AD for outer `par` containing a contracting scalar `tile_fold` (e.g. FLCE)."""
    fold = fold_let.rhs
    assert isinstance(fold, TileFoldExpr)
    minfo = parse_monoid_info(fold.monoid)
    outer_vars = [p.var for p in outer_pars]
    outer_bounds = [p.bound for p in outer_pars]
    lse_aliases = _find_lse_aliases(inner_body)
    ml_to_lse: Dict[Tuple[str, str], str] = {pair: lv for lv, pair in lse_aliases.items()}

    # Identify pre-fold & post-fold statements
    pre_stmts: List[Stmt] = []
    post_stmts: List[Stmt] = []
    seen = False
    for st in inner_body:
        if st is fold_let:
            seen = True
            continue
        (post_stmts if seen else pre_stmts).append(st)

    # Check if LSE (or fold targets) is saved in `saved_intermediates`
    saved_lse_expr: Optional[Expr] = None
    lse_var_name: Optional[str] = None
    for lv, (m_n, l_n) in lse_aliases.items():
        if m_n in fold_let.targets and l_n in fold_let.targets:
            lse_var_name = lv
            break
    if not ctx.config.checkpoint:
        # Check if `lse` output or `lse_var_name` is in saved_map
        for st in post_stmts:
            if isinstance(st, StoreStmt) and st.target in saved_map:
                if (isinstance(st.rhs, VarRef) and st.rhs.name == lse_var_name) or st.target == "lse":
                    sname = ctx.ensure_saved_param(saved_map[st.target], "f32", outer_bounds)
                    saved_lse_expr = IndexExpr(sname, [VarRef(v) for v in outer_vars])
                    ctx.record_ob("checkpointEquiv", st.target, ctx.default_cot_name(), "saved_stats_reuse")
        if saved_lse_expr is None and lse_var_name is not None and lse_var_name in saved_map:
            sname = ctx.ensure_saved_param(saved_map[lse_var_name], "f32", outer_bounds)
            saved_lse_expr = IndexExpr(sname, [VarRef(v) for v in outer_vars])
            ctx.record_ob("checkpointEquiv", lse_var_name, ctx.default_cot_name(), "saved_stats_reuse")

    # Reverse through post_stmts to get cotangents of fold_let.targets (and lse_var_name)
    post_diff_vars: Set[str] = set(fold_let.targets)
    if lse_var_name is not None:
        post_diff_vars.add(lse_var_name)
    post_lets: List[Stmt] = []
    post_adj: Dict[str, Expr] = {}
    post_t_contribs: List[_TensorContrib] = []
    # Do straight-line reverse on post_stmts, stopping before expanding lse_var_name = m + log(l)
    post_filtered = [
        st for st in post_stmts
        if not (isinstance(st, LetStmt) and len(st.targets) == 1 and st.targets[0] == lse_var_name)
    ]
    p_emit, p_outer_adj, p_t_c, _, _ = _reverse_straight_line_block(
        post_filtered, ctx, outer_diff_vars=post_diff_vars,
    )
    post_lets.extend(p_emit)
    post_adj.update(p_outer_adj)
    post_t_contribs.extend(p_t_c)

    # Differentiate fold components inside `v in 0..fold.bound`
    v_var = fold.var
    v_bound = fold.bound
    whole_guard, f_res_inner = _unwrap_absent(fold.result)
    comp_inputs = [f_res_inner] if minfo.input_arity == 1 else list(f_res_inner.elems)  # type: ignore[union-attr]

    lse_ref_name = ctx.ngen.fresh("_lse_v")
    needs_lse_recompute = False

    st_pos = 0
    in_pos = 0
    comp_cot_pairs: List[Tuple[Expr, Expr]] = []
    for comp in minfo.components:
        if comp == "OnlineLSE":
            m_n, l_n = fold_let.targets[st_pos], fold_let.targets[st_pos + 1]
            st_pos += 2
            c_in = comp_inputs[in_pos]; in_pos += 1
            c_guard, c_unw = _unwrap_absent(c_in)
            z_expr = _resolve_lse_arg(c_unw, fold.body_stmts)
            g_lse = post_adj.get(lse_var_name, NumLit(0.0)) if lse_var_name is not None else NumLit(0.0)
            gm = post_adj.get(m_n, NumLit(0.0))
            gl = post_adj.get(l_n, NumLit(0.0))
            if not _is_zero(gm) or not _is_zero(gl):
                g_lse = _add(g_lse, gm)
            if not _is_zero(g_lse):
                ctx.record_ob("productLSESum" if len(minfo.components) > 1 else "onlineLSE", m_n, ctx.default_cot_name(), "exact")
                if saved_lse_expr is None:
                    needs_lse_recompute = True
                w = UnaryOp("exp", _sub(z_expr, VarRef(lse_ref_name)))
                g_z = _mul(g_lse, w)
                if c_guard is not None:
                    g_z = MaskExpr(c_guard, g_z, NumLit(0.0))
                comp_cot_pairs.append((z_expr, g_z))
        elif comp == "Sum":
            t_n = fold_let.targets[st_pos]; st_pos += 1
            c_in = comp_inputs[in_pos]; in_pos += 1
            g_s = post_adj.get(t_n, NumLit(0.0))
            if not _is_zero(g_s):
                ctx.record_ob("sumReduce", t_n, ctx.default_cot_name(), "exact")
                comp_cot_pairs.append((c_in, g_s))
        else:
            raise BeanCompileError(f"bean_grad: unsupported contracting fold monoid component {comp!r}")

    # Differentiate fold body to get contract cotangents!
    f_emit_lets: List[Stmt] = []
    f_diff_locals: Set[str] = set()
    f_local_adj: Dict[str, Expr] = {}
    f_t_contribs: List[_TensorContrib] = []
    f_c_contribs: List[_ContractContrib] = []
    fold_contract_lets: Dict[str, ContractExpr] = {}

    for bst in fold.body_stmts:
        assert isinstance(bst, LetStmt)
        if len(bst.targets) == 1 and isinstance(bst.rhs, ContractExpr):
            fold_contract_lets[bst.targets[0]] = bst.rhs
            f_diff_locals.add(bst.targets[0])
            ctx.recompute_vars.add(bst.targets[0])
        else:
            f_emit_lets.append(bst)
            ctx.recompute_vars.update(bst.targets)
            if ctx.expr_depends_on_diff(bst.rhs, f_diff_locals):
                f_diff_locals.update(bst.targets)

    for c_in, c_g in comp_cot_pairs:
        if whole_guard is not None:
            c_g = MaskExpr(whole_guard, c_g, NumLit(0.0))
        ctx.backprop_expr(c_in, c_g, f_diff_locals, f_local_adj, f_t_contribs, f_c_contribs, f_emit_lets)

    for bst in reversed(fold.body_stmts):
        assert isinstance(bst, LetStmt)
        if len(bst.targets) == 1:
            vn = bst.targets[0]
            if vn in fold_contract_lets:
                continue
            gv = f_local_adj.get(vn, NumLit(0.0))
            if not _is_zero(gv):
                ctx.backprop_expr(bst.rhs, gv, f_diff_locals, f_local_adj, f_t_contribs, f_c_contribs, f_emit_lets, primal_hint=VarRef(vn))

    # Gather contract cotangents
    for cn, cexpr in fold_contract_lets.items():
        cg = f_local_adj.get(cn, NumLit(0.0))
        if not _is_zero(cg):
            f_c_contribs.append(_ContractContrib(cexpr, cg))
            assert isinstance(cexpr.lhs, IndexExpr) and isinstance(cexpr.rhs, IndexExpr)
            if cexpr.lhs.tensor in ctx.wrt_set:
                ctx.record_ob("contractLhs", cexpr.lhs.tensor, ctx.default_cot_name(), "exact")
            if cexpr.rhs.tensor in ctx.wrt_set:
                ctx.record_ob("contractRhs", cexpr.rhs.tensor, ctx.default_cot_name(), "exact")

    # Check if we can emit Pattern 4 (`SumVec(D)`) — fast CUDA & CPU kernel matching `examples/flce_bwd_dh.bean`!
    can_use_sumvec = (
        not needs_lse_recompute
        and saved_lse_expr is not None
        and len(f_c_contribs) == 1
        and not f_t_contribs
        and not post_t_contribs
    )
    if can_use_sumvec:
        cc0 = f_c_contribs[0]
        assert isinstance(cc0.contract.lhs, IndexExpr) and isinstance(cc0.contract.rhs, IndexExpr)
        lhs_t, rhs_t = cc0.contract.lhs.tensor, cc0.contract.rhs.tensor
        lhs_wrt = lhs_t in ctx.wrt_set
        rhs_wrt = rhs_t in ctx.wrt_set
        # Single wrt operand whose prefix indices depend ONLY on outer_vars (e.g. `H[t, :]` when `wrt=["H"]`)
        lhs_pref = [ix for ix in cc0.contract.lhs.indices[:-1] if ix is not None]
        rhs_pref = [ix for ix in cc0.contract.rhs.indices[:-1] if ix is not None]
        if lhs_wrt and not rhs_wrt and all(v_var not in _free_vars_expr(ix) for ix in lhs_pref):
            kdim = ctx.tp.contracts[cc0.contract.node_id].k_dim
            vec_nm = ctx.ngen.fresh(f"d{lhs_t}_vec")
            d_var = ctx.ngen.fresh("d")
            sv_body: List[Stmt] = [LetStmt([cn], cexpr) for cn, cexpr in fold_contract_lets.items()] + list(f_emit_lets)
            sv_body = _dce_stmts(sv_body + [StoreStmt("_tmp", "_tmp", [], cc0.cotangent)])
            sv_lets = [s for s in sv_body if isinstance(s, LetStmt)]
            dz_nm = ctx.ngen.fresh("_dz")
            sv_lets.append(LetStmt([dz_nm], cc0.cotangent))
            rhs_slice = IndexExpr(rhs_t, rhs_pref + [None])
            sv_fold = TileFoldExpr(
                ctx.ngen.fresh_node("f"), v_var, v_bound, f"SumVec({kdim})",
                sv_lets,
                BinOp("*", VarRef(dz_nm), rhs_slice),
            )
            ctx.record_ob("sumVec", lhs_t, ctx.default_cot_name(), "exact")
            direct_ok = _is_direct_store_eligible(lhs_t, lhs_pref + [VarRef(d_var)], outer_vars + [d_var], 1, False)
            out_body: List[Stmt] = (
                list(pre_stmts)
                + [LetStmt([lse_ref_name], saved_lse_expr)]
                + list(post_lets)
                + [
                    LetStmt([vec_nm], sv_fold),
                    ParStmt(
                        ctx.ngen.fresh_node("p"), d_var, kdim,
                        [StoreStmt(
                            ctx.ngen.fresh_node("s"), ctx.grad_map[lhs_t],
                            lhs_pref + [VarRef(d_var)], IndexExpr(vec_nm, [VarRef(d_var)]),
                            is_atomic=not direct_ok,
                        )],
                    ),
                ]
            )
            out_body = _dce_stmts(out_body)
            cur: List[Stmt] = out_body
            for opar in reversed(outer_pars):
                cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
            return cur

    # General case: emit Pattern 1 `par outer... { par v in 0..V { tile_fold d ...; par d { scatter_add ... } } }`
    # when saved_lse_expr is available (compiles on BOTH CPU & CUDA!),
    # OR `for outer... { let (m, l) = tile_fold v_r { let z_r = tile_fold d_r ... }; par v { ... } }`
    # when recomputing LSE (`checkpoint=True`, compiles on native CPU & interprets in FP64!).
    v_body: List[Stmt] = []
    # Recompute contracts inside `v` using scalar Sum `tile_fold` over `kdim`
    for cn, cexpr in fold_contract_lets.items():
        v_body.append(LetStmt([cn], _expand_contract_to_sum_fold(cexpr, ctx.tp, ctx.ngen)))
        ctx.recompute_vars.add(cn)
    v_body.extend(f_emit_lets)

    # Emit non-contract tensor writes inside `v`
    for t, idxs, val in _group_tensor_contribs(f_t_contribs):
        v_body.append(StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=True))

    # Emit inner `par d in 0..K` for all contract cotangents
    by_kdim: Dict[str, List[_ContractContrib]] = {}
    for cc in f_c_contribs:
        kdim = ctx.tp.contracts[cc.contract.node_id].k_dim
        by_kdim.setdefault(kdim, []).append(cc)

    for kdim, ccs in by_kdim.items():
        d_var = ctx.ngen.fresh("_d")
        d_contribs: List[_TensorContrib] = []
        for cc in ccs:
            assert isinstance(cc.contract.lhs, IndexExpr) and isinstance(cc.contract.rhs, IndexExpr)
            lhs_t, rhs_t = cc.contract.lhs.tensor, cc.contract.rhs.tensor
            lhs_pref = [ix for ix in cc.contract.lhs.indices[:-1] if ix is not None]
            rhs_pref = [ix for ix in cc.contract.rhs.indices[:-1] if ix is not None]
            dz_nm = ctx.ngen.fresh("_dz")
            v_body.append(LetStmt([dz_nm], cc.cotangent))
            if lhs_t in ctx.wrt_set:
                d_contribs.append(_TensorContrib(
                    lhs_t, lhs_pref + [VarRef(d_var)],
                    _mul(VarRef(dz_nm), IndexExpr(rhs_t, rhs_pref + [VarRef(d_var)])),
                ))
            if rhs_t in ctx.wrt_set:
                d_contribs.append(_TensorContrib(
                    rhs_t, rhs_pref + [VarRef(d_var)],
                    _mul(VarRef(dz_nm), IndexExpr(lhs_t, lhs_pref + [VarRef(d_var)])),
                ))
        d_stmts = [
            StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=True)
            for t, idxs, val in _group_tensor_contribs(d_contribs)
        ]
        if d_stmts:
            v_body.append(ParStmt(ctx.ngen.fresh_node("p"), d_var, kdim, d_stmts))

    if not needs_lse_recompute and saved_lse_expr is not None:
        # Pure Pattern 1: outer_pars + par v in 0..V (compiles on BOTH CPU and CUDA!)
        full_v_body = list(pre_stmts) + [LetStmt([lse_ref_name], saved_lse_expr)] + list(post_lets) + v_body
        full_v_body = _dce_stmts(full_v_body)
        cur = [ParStmt(ctx.ngen.fresh_node("p"), v_var, v_bound, full_v_body)]
        for opar in reversed(outer_pars):
            cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
        return cur

    # Checkpoint recompute of OnlineLSE over `v_r in 0..V` (nested Sum fold for each contract)
    ctx.record_ob("checkpointEquiv", lse_ref_name, ctx.default_cot_name(), "checkpoint_recompute")
    vr = ctx.ngen.fresh("_vr")
    ren_r = {v_var: VarRef(vr)}
    rec_body_stmts: List[Stmt] = []
    for bst in fold.body_stmts:
        assert isinstance(bst, LetStmt)
        rhs_r = _subst_expr(bst.rhs, ren_r)
        if len(bst.targets) == 1 and isinstance(rhs_r, ContractExpr):
            rec_body_stmts.append(LetStmt(list(bst.targets), _expand_contract_to_sum_fold(rhs_r, ctx.tp, ctx.ngen)))
        else:
            rec_body_stmts.append(LetStmt(list(bst.targets), rhs_r))
        ctx.recompute_vars.update(bst.targets)
    # Extract the OnlineLSE component input expression
    lse_comp_idx = minfo.components.index("OnlineLSE")
    lse_in_raw = comp_inputs[lse_comp_idx]
    lse_in_r = _subst_expr(lse_in_raw, ren_r)
    if whole_guard is not None:
        lse_in_r = MaskExpr(_subst_expr(whole_guard, ren_r), lse_in_r, AbsentExpr())
    m_rec, l_rec = ctx.ngen.fresh("_m_rec"), ctx.ngen.fresh("_l_rec")
    ctx.recompute_vars.update([m_rec, l_rec, lse_ref_name])
    rec_fold = LetStmt(
        [m_rec, l_rec],
        TileFoldExpr(ctx.ngen.fresh_node("f"), vr, v_bound, "OnlineLSE", rec_body_stmts, lse_in_r),
    )
    lse_let = LetStmt([lse_ref_name], BinOp("+", VarRef(m_rec), UnaryOp("log", VarRef(l_rec))))

    outer_body: List[Stmt] = (
        list(pre_stmts)
        + [rec_fold, lse_let]
        + list(post_lets)
        + [ParStmt(ctx.ngen.fresh_node("p"), v_var, v_bound, _dce_stmts(v_body))]
    )
    outer_body = _dce_stmts(outer_body)
    cur = outer_body
    # Use `for` for outermost loop so nested `tile_fold` lowers via Pattern 5 on native CPU too!
    for idx_op in range(len(outer_pars) - 1, -1, -1):
        opar = outer_pars[idx_op]
        if idx_op == 0:
            cur = [ForStmt(ctx.ngen.fresh_node("l"), opar.var, opar.bound, cur)]
        else:
            cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
    return cur


# ============================================================================
# Vector-Valued `tile_fold` Reverse-Mode AD (`OnlineSoftmax(D)` & `SumVec(D)`)
# ============================================================================

def _extract_vec_at(e: Expr, d_var: str) -> Expr:
    """Evaluate a vector expression `vec:D` at scalar index `d_var`."""
    if isinstance(e, IndexExpr) and e.indices and e.indices[-1] is None:
        return IndexExpr(e.tensor, list(e.indices[:-1]) + [VarRef(d_var)])
    if isinstance(e, VarRef):
        return IndexExpr(e.name, [VarRef(d_var)])
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _extract_vec_at(e.arg, d_var))
    if isinstance(e, BinOp):
        return BinOp(e.op, _extract_vec_at(e.lhs, d_var), _extract_vec_at(e.rhs, d_var))
    if isinstance(e, MaskExpr):
        return MaskExpr(e.cond, _extract_vec_at(e.true_val, d_var), _extract_vec_at(e.false_val, d_var))
    return e


def _build_online_softmax_bwd(
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    fold_let: LetStmt,
    ctx: _ADContext,
    saved_map: Dict[str, str],
) -> List[Stmt]:
    """Reverse-mode AD for `OnlineSoftmax(D)` (FlashAttention-style) -> exact `dQ, dK, dV`!

    Computes:
      D_q  = sum_d dO[q, d] * O[q, d]
      dP   = sum_d dO[q, d] * V[kv, d]
      dS   = p * (dP - D_q)
      dV  += p * dO
      dQ, dK via score contraction adjoints!

    - With `saved_intermediates=["O", "lse"]`: emits pure Pattern 1 (`par q { par kv { ... } }`),
      compiling cleanly on BOTH CPU AND CUDA!
    - With `checkpoint=True`: recomputes `lse_q` and `D_q = sum_j p_j * dP_j` (zero saved stats!).
    """
    fold = fold_let.rhs
    assert isinstance(fold, TileFoldExpr)
    minfo = parse_monoid_info(fold.monoid)
    assert minfo.vec_dim is not None
    vdim = minfo.vec_dim
    outer_vars = [p.var for p in outer_pars]
    outer_bounds = [p.bound for p in outer_pars]
    kv_var, kv_bound = fold.var, fold.bound
    m_tgt, l_tgt, ovec_tgt = fold_let.targets

    # Extract `(score_expr, vec_expr)` and optional absent mask from `fold.result`
    whole_guard, res_unw = _unwrap_absent(fold.result)
    assert isinstance(res_unw, TupleExpr) and len(res_unw.elems) == 2
    sc_guard, sc_raw = _unwrap_absent(res_unw.elems[0])
    score_expr = _resolve_lse_arg(sc_raw, fold.body_stmts)
    v_guard, vec_expr = _unwrap_absent(res_unw.elems[1])
    eff_guard = whole_guard
    for g_part in (sc_guard, v_guard):
        if g_part is not None:
            eff_guard = g_part if eff_guard is None else BinOp("&&", eff_guard, g_part)

    # Identify pre-fold lets and post-fold output store (usually `par d in 0..D { O[outer..., d] := O_vec[d] / l }`)
    pre_stmts: List[Stmt] = []
    post_stmts: List[Stmt] = []
    seen = False
    for st in inner_body:
        if st is fold_let:
            seen = True
            continue
        (post_stmts if seen else pre_stmts).append(st)

    # Discover the output tensor `O` written in post-fold `par d in 0..D`
    out_par = next((st for st in post_stmts if isinstance(st, ParStmt)), None)
    if out_par is None:
        raise BeanCompileError("bean_grad: OnlineSoftmax(D) requires post-fold inner `par d in 0..D` output store")
    d_var_fwd = out_par.var
    out_store = next((st for st in out_par.body if isinstance(st, StoreStmt) and st.target in ctx.cot_map), None)
    if out_store is None:
        raise BeanCompileError("bean_grad: OnlineSoftmax(D) post-fold `par` has no differentiable output store")
    out_name = out_store.target
    cot_o_name = ctx.cot_map[out_name]
    out_idxs_template = list(out_store.indices)

    # Helper to index `dO` or saved `O` at a given `d_sym`
    def _idx_o(tensor: str, d_sym: str) -> IndexExpr:
        return IndexExpr(tensor, [_subst_expr(ix, {d_var_fwd: VarRef(d_sym)}) for ix in out_idxs_template])

    # Check if `O` and `lse` are saved in `saved_intermediates`
    saved_o_name: Optional[str] = None
    saved_lse_name: Optional[str] = None
    if not ctx.config.checkpoint:
        if out_name in saved_map:
            saved_o_name = ctx.ensure_saved_param(saved_map[out_name], "f32", outer_bounds + [vdim])
            ctx.record_ob("checkpointEquiv", out_name, cot_o_name, "saved_stats_reuse")
        for cand in ("lse", "LSE", "lse_val"):
            if cand in saved_map:
                saved_lse_name = ctx.ensure_saved_param(saved_map[cand], "f32", outer_bounds)
                ctx.record_ob("checkpointEquiv", cand, cot_o_name, "saved_stats_reuse")
                break

    ctx.record_ob("onlineSoftmax", ctx.default_wrt_name(), cot_o_name, "exact")
    if eff_guard is not None:
        ctx.record_ob("mask", ctx.default_wrt_name(), cot_o_name, "strict_zero_masked")

    # Separate contract lets inside fold.body_stmts so we can expand & backprop score_expr cleanly
    fold_contract_lets: Dict[str, ContractExpr] = {}
    fold_other_lets: List[LetStmt] = []
    for bst in fold.body_stmts:
        assert isinstance(bst, LetStmt)
        if len(bst.targets) == 1 and isinstance(bst.rhs, ContractExpr):
            fold_contract_lets[bst.targets[0]] = bst.rhs
        elif len(bst.targets) == 1 and _has_contract_expr(bst.rhs):
            # Hoist contracts out of expressions like `let s = contract(Q[q,:], K[kv,:]^T) * scale`
            def _hoist_s_c(e_in: Expr) -> Expr:
                if isinstance(e_in, ContractExpr):
                    cn = ctx.ngen.fresh("_qk")
                    fold_contract_lets[cn] = e_in
                    return VarRef(cn)
                if isinstance(e_in, UnaryOp):
                    return UnaryOp(e_in.op, _hoist_s_c(e_in.arg))
                if isinstance(e_in, BinOp):
                    return BinOp(e_in.op, _hoist_s_c(e_in.lhs), _hoist_s_c(e_in.rhs))
                if isinstance(e_in, MaskExpr):
                    return MaskExpr(_hoist_s_c(e_in.cond), _hoist_s_c(e_in.true_val), _hoist_s_c(e_in.false_val))
                return e_in
            fold_other_lets.append(LetStmt(list(bst.targets), _hoist_s_c(bst.rhs)))
        else:
            fold_other_lets.append(bst)

    # Also hoist any contract directly inside score_expr
    if _has_contract_expr(score_expr):
        def _hoist_sc(e_in: Expr) -> Expr:
            if isinstance(e_in, ContractExpr):
                cn = ctx.ngen.fresh("_qk")
                fold_contract_lets[cn] = e_in
                return VarRef(cn)
            if isinstance(e_in, UnaryOp):
                return UnaryOp(e_in.op, _hoist_sc(e_in.arg))
            if isinstance(e_in, BinOp):
                return BinOp(e_in.op, _hoist_sc(e_in.lhs), _hoist_sc(e_in.rhs))
            return e_in
        score_expr = _hoist_sc(score_expr)

    # Differentiate score_expr wrt `dS` (placeholder VarRef("_ds_sym")) to get score contract/tensor adjoints!
    ds_var = ctx.ngen.fresh("_dS")
    sc_emit_lets: List[Stmt] = []
    sc_diff_locals: Set[str] = set(fold_contract_lets.keys())
    sc_local_adj: Dict[str, Expr] = {}
    sc_t_contribs: List[_TensorContrib] = []
    sc_c_contribs: List[_ContractContrib] = []
    for ol in fold_other_lets:
        sc_emit_lets.append(ol)
        if ctx.expr_depends_on_diff(ol.rhs, sc_diff_locals):
            sc_diff_locals.update(ol.targets)
    ctx.backprop_expr(score_expr, VarRef(ds_var), sc_diff_locals, sc_local_adj, sc_t_contribs, sc_c_contribs, sc_emit_lets)
    for ol in reversed(fold_other_lets):
        if len(ol.targets) == 1:
            vn = ol.targets[0]
            gv = sc_local_adj.get(vn, NumLit(0.0))
            if not _is_zero(gv):
                ctx.backprop_expr(ol.rhs, gv, sc_diff_locals, sc_local_adj, sc_t_contribs, sc_c_contribs, sc_emit_lets, primal_hint=VarRef(vn))
    for cn, cexpr in fold_contract_lets.items():
        cg = sc_local_adj.get(cn, NumLit(0.0))
        if not _is_zero(cg):
            sc_c_contribs.append(_ContractContrib(cexpr, cg))
            assert isinstance(cexpr.lhs, IndexExpr) and isinstance(cexpr.rhs, IndexExpr)
            if cexpr.lhs.tensor in ctx.wrt_set:
                ctx.record_ob("contractLhs", cexpr.lhs.tensor, cot_o_name, "exact")
            if cexpr.rhs.tensor in ctx.wrt_set:
                ctx.record_ob("contractRhs", cexpr.rhs.tensor, cot_o_name, "exact")

    # Build the `kv`-level backward body (given `lse_var` and `D_row_var` in scope!)
    lse_var = ctx.ngen.fresh("_lse")
    drow_var = ctx.ngen.fresh("_D_row")
    p_var = ctx.ngen.fresh("_p")
    dp_var = ctx.ngen.fresh("_dP")
    d_loop = ctx.ngen.fresh("_d")

    kv_body: List[Stmt] = []
    for cn, cexpr in fold_contract_lets.items():
        kv_body.append(LetStmt([cn], _expand_contract_to_sum_fold(cexpr, ctx.tp, ctx.ngen)))
        ctx.recompute_vars.add(cn)
    kv_body.extend(fold_other_lets)
    for ol in fold_other_lets:
        ctx.recompute_vars.update(ol.targets)

    # p = mask(eff_guard, exp(score - lse), 0.0)
    p_expr_raw: Expr = UnaryOp("exp", _sub(score_expr, VarRef(lse_var)))
    p_expr: Expr = MaskExpr(eff_guard, p_expr_raw, NumLit(0.0)) if eff_guard is not None else p_expr_raw
    kv_body.append(LetStmt([p_var], p_expr))

    # dP = tile_fold d_dp in 0..D using Sum { dO[q, d_dp] * V_expr[d_dp] }
    d_dp = ctx.ngen.fresh("_d_dp")
    v_at_dp = _extract_vec_at(vec_expr, d_dp)
    kv_body.append(LetStmt(
        [dp_var],
        TileFoldExpr(
            ctx.ngen.fresh_node("f"), d_dp, vdim, "Sum", [],
            BinOp("*", _idx_o(cot_o_name, d_dp), v_at_dp),
        ),
    ))

    # dS = p * (dP - D_row)
    ds_expr = _mul(VarRef(p_var), _sub(VarRef(dp_var), VarRef(drow_var)))
    if eff_guard is not None:
        ds_expr = MaskExpr(eff_guard, ds_expr, NumLit(0.0))
    kv_body.append(LetStmt([ds_var], ds_expr))

    # Add any score-epilogue backward lets (skipping duplicate fold_other_lets already emitted)
    emitted_names = {t for st in kv_body if isinstance(st, LetStmt) for t in st.targets}
    for sl in sc_emit_lets:
        if isinstance(sl, LetStmt) and all(t not in emitted_names for t in sl.targets):
            kv_body.append(sl)
            emitted_names.update(sl.targets)

    # Non-contract score tensor writes (e.g. attention bias)
    for t, idxs, val in _group_tensor_contribs(sc_t_contribs):
        kv_body.append(StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=True))

    # Inner `par d_loop in 0..D` scattering dQ, dK, and dV!
    d_contribs: List[_TensorContrib] = []
    # Value gradient `dV`: backprop `vec_expr[d_loop]` with cotangent `p * dO[q, d_loop]`
    v_at_d = _extract_vec_at(vec_expr, d_loop)
    d_emit_lets: List[Stmt] = []
    ctx.backprop_expr(
        v_at_d,
        _mul(VarRef(p_var), _idx_o(cot_o_name, d_loop)),
        set(), {}, d_contribs, [], d_emit_lets,
    )
    # Score contraction gradients `dQ, dK`
    for cc in sc_c_contribs:
        assert isinstance(cc.contract.lhs, IndexExpr) and isinstance(cc.contract.rhs, IndexExpr)
        lhs_t, rhs_t = cc.contract.lhs.tensor, cc.contract.rhs.tensor
        lhs_pref = [ix for ix in cc.contract.lhs.indices[:-1] if ix is not None]
        rhs_pref = [ix for ix in cc.contract.rhs.indices[:-1] if ix is not None]
        kdim_c = ctx.tp.contracts[cc.contract.node_id].k_dim
        if kdim_c == vdim:
            if lhs_t in ctx.wrt_set:
                d_contribs.append(_TensorContrib(
                    lhs_t, lhs_pref + [VarRef(d_loop)],
                    _mul(cc.cotangent, IndexExpr(rhs_t, rhs_pref + [VarRef(d_loop)])),
                ))
            if rhs_t in ctx.wrt_set:
                d_contribs.append(_TensorContrib(
                    rhs_t, rhs_pref + [VarRef(d_loop)],
                    _mul(cc.cotangent, IndexExpr(lhs_t, lhs_pref + [VarRef(d_loop)])),
                ))
        else:
            # Different head dim for QK vs V (e.g. MLA): emit dedicated par k_c in 0..kdim_c
            kc_var = ctx.ngen.fresh("_dk")
            kc_stmts: List[Stmt] = []
            if lhs_t in ctx.wrt_set:
                kc_stmts.append(StoreStmt(
                    ctx.ngen.fresh_node("s"), ctx.grad_map[lhs_t],
                    lhs_pref + [VarRef(kc_var)],
                    _mul(cc.cotangent, IndexExpr(rhs_t, rhs_pref + [VarRef(kc_var)])),
                    is_atomic=True,
                ))
            if rhs_t in ctx.wrt_set:
                kc_stmts.append(StoreStmt(
                    ctx.ngen.fresh_node("s"), ctx.grad_map[rhs_t],
                    rhs_pref + [VarRef(kc_var)],
                    _mul(cc.cotangent, IndexExpr(lhs_t, lhs_pref + [VarRef(kc_var)])),
                    is_atomic=True,
                ))
            if kc_stmts:
                kv_body.append(ParStmt(ctx.ngen.fresh_node("p"), kc_var, kdim_c, kc_stmts))

    d_stmts: List[Stmt] = list(d_emit_lets) + [
        StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=True)
        for t, idxs, val in _group_tensor_contribs(d_contribs)
    ]
    if d_stmts:
        kv_body.append(ParStmt(ctx.ngen.fresh_node("p"), d_loop, vdim, _dce_stmts(d_stmts)))

    # Mode 1: Saved `O` AND saved `lse` -> Pure Pattern 1 `par outer... { par kv in 0..M { ... } }` (CPU + CUDA!)
    if saved_o_name is not None and saved_lse_name is not None:
        d_dr = ctx.ngen.fresh("_d_dr")
        drow_fold = LetStmt(
            [drow_var],
            TileFoldExpr(
                ctx.ngen.fresh_node("f"), d_dr, vdim, "Sum", [],
                BinOp("*", _idx_o(cot_o_name, d_dr), _idx_o(saved_o_name, d_dr)),
            ),
        )
        lse_load = LetStmt([lse_var], IndexExpr(saved_lse_name, [VarRef(v) for v in outer_vars]))
        full_kv = _dce_stmts(list(pre_stmts) + [lse_load, drow_fold] + kv_body)
        cur: List[Stmt] = [ParStmt(ctx.ngen.fresh_node("p"), kv_var, kv_bound, full_kv)]
        for opar in reversed(outer_pars):
            cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
        return cur

    # Mode 2: Checkpoint recompute (`checkpoint=True` or missing saved `O`/`lse`)
    # Recomputes `lse` via OnlineLSE and `D_row = sum_j p_j * dP_j` (exact scalar identity, O(1) memory!)
    ctx.record_ob("checkpointEquiv", lse_var, cot_o_name, "checkpoint_recompute")
    pre_outer: List[Stmt] = list(pre_stmts)

    if saved_lse_name is not None:
        pre_outer.append(LetStmt([lse_var], IndexExpr(saved_lse_name, [VarRef(v) for v in outer_vars])))
    else:
        j_lse = ctx.ngen.fresh("_jl")
        ren_jl = {kv_var: VarRef(j_lse)}
        jl_body: List[Stmt] = []
        for cn, cexpr in fold_contract_lets.items():
            jl_body.append(LetStmt([cn], _expand_contract_to_sum_fold(_subst_expr(cexpr, ren_jl), ctx.tp, ctx.ngen)))  # type: ignore[arg-type]
            ctx.recompute_vars.add(cn)
        for ol in fold_other_lets:
            jl_body.append(_subst_stmt(ol, ren_jl))
            ctx.recompute_vars.update(ol.targets)
        sc_jl = _subst_expr(score_expr, ren_jl)
        lse_item: Expr = UnaryOp("lift_lse", sc_jl)
        if eff_guard is not None:
            lse_item = MaskExpr(_subst_expr(eff_guard, ren_jl), lse_item, AbsentExpr())
        m_r, l_r = ctx.ngen.fresh("_m_r"), ctx.ngen.fresh("_l_r")
        ctx.recompute_vars.update([m_r, l_r, lse_var])
        pre_outer.append(LetStmt([m_r, l_r], TileFoldExpr(ctx.ngen.fresh_node("f"), j_lse, kv_bound, "OnlineLSE", jl_body, lse_item)))
        pre_outer.append(LetStmt([lse_var], BinOp("+", VarRef(m_r), UnaryOp("log", VarRef(l_r)))))

    if saved_o_name is not None:
        d_dr = ctx.ngen.fresh("_d_dr")
        pre_outer.append(LetStmt(
            [drow_var],
            TileFoldExpr(
                ctx.ngen.fresh_node("f"), d_dr, vdim, "Sum", [],
                BinOp("*", _idx_o(cot_o_name, d_dr), _idx_o(saved_o_name, d_dr)),
            ),
        ))
    else:
        # Exact identity: D_row = sum_{j in 0..M} p_j * dP_j (zero O_vec materialization!)
        j_dr = ctx.ngen.fresh("_jd")
        ren_jd = {kv_var: VarRef(j_dr)}
        jd_body: List[Stmt] = []
        for cn, cexpr in fold_contract_lets.items():
            jd_body.append(LetStmt([cn], _expand_contract_to_sum_fold(_subst_expr(cexpr, ren_jd), ctx.tp, ctx.ngen)))  # type: ignore[arg-type]
            ctx.recompute_vars.add(cn)
        for ol in fold_other_lets:
            jd_body.append(_subst_stmt(ol, ren_jd))
        sc_jd = _subst_expr(score_expr, ren_jd)
        d_jdp = ctx.ngen.fresh("_d_jdp")
        v_at_jdp = _subst_expr(_extract_vec_at(vec_expr, d_jdp), ren_jd)
        dp_jd = ctx.ngen.fresh("_dp_jd")
        jd_body.append(LetStmt(
            [dp_jd],
            TileFoldExpr(ctx.ngen.fresh_node("f"), d_jdp, vdim, "Sum", [], BinOp("*", _idx_o(cot_o_name, d_jdp), v_at_jdp)),
        ))
        p_jd = UnaryOp("exp", _sub(sc_jd, VarRef(lse_var)))
        term_jd: Expr = BinOp("*", p_jd, VarRef(dp_jd))
        if eff_guard is not None:
            term_jd = MaskExpr(_subst_expr(eff_guard, ren_jd), term_jd, NumLit(0.0))
        ctx.recompute_vars.add(drow_var)
        pre_outer.append(LetStmt([drow_var], TileFoldExpr(ctx.ngen.fresh_node("f"), j_dr, kv_bound, "Sum", jd_body, term_jd)))

    outer_body = _dce_stmts(pre_outer + [ParStmt(ctx.ngen.fresh_node("p"), kv_var, kv_bound, _dce_stmts(kv_body))])
    cur = outer_body
    for idx_op in range(len(outer_pars) - 1, -1, -1):
        opar = outer_pars[idx_op]
        if idx_op == 0:
            cur = [ForStmt(ctx.ngen.fresh_node("l"), opar.var, opar.bound, cur)]
        else:
            cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
    return cur


def _build_sumvec_bwd(
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    fold_let: LetStmt,
    ctx: _ADContext,
) -> List[Stmt]:
    """Reverse-mode AD for `SumVec(D)` vector reduction."""
    fold = fold_let.rhs
    assert isinstance(fold, TileFoldExpr)
    minfo = parse_monoid_info(fold.monoid)
    assert minfo.vec_dim is not None
    vdim = minfo.vec_dim
    k_var, k_bound = fold.var, fold.bound
    vec_tgt = fold_let.targets[0]

    pre_stmts: List[Stmt] = []
    post_stmts: List[Stmt] = []
    seen = False
    for st in inner_body:
        if st is fold_let:
            seen = True
            continue
        (post_stmts if seen else pre_stmts).append(st)

    out_par = next((st for st in post_stmts if isinstance(st, ParStmt)), None)
    if out_par is None:
        raise BeanCompileError("bean_grad: SumVec(D) requires post-fold inner `par d in 0..D`")
    d_fwd = out_par.var
    # Backprop `out_par.body` to get cotangent of `vec_tgt[d]`
    p_lets, _, p_t_contribs, _, p_vec_adj = _reverse_straight_line_block(
        out_par.body, ctx, outer_diff_vars=set(), vec_diff_vars={vec_tgt},
    )
    vec_g_terms = [g for _, g in p_vec_adj.get(vec_tgt, [])]
    if not vec_g_terms:
        raise BeanCompileError("bean_grad: SumVec(D) output does not depend on vector fold result")
    d_vec_expr = vec_g_terms[0]
    for extra_g in vec_g_terms[1:]:
        d_vec_expr = _add(d_vec_expr, extra_g)

    ctx.record_ob("sumVec", ctx.default_wrt_name(), ctx.default_cot_name(), "exact")

    # Decompose `fold.result` = `scalar_w * U[...]` or general elementwise expression at `d`
    whole_guard, f_res_unw = _unwrap_absent(fold.result)
    d_loop = ctx.ngen.fresh("_d")
    d_vec_at_d = _subst_expr(d_vec_expr, {d_fwd: VarRef(d_loop)})
    if whole_guard is not None:
        d_vec_at_d = MaskExpr(whole_guard, d_vec_at_d, NumLit(0.0))

    # Expand contracts inside fold.body_stmts
    k_body: List[Stmt] = list(pre_stmts)
    fold_contracts: Dict[str, ContractExpr] = {}
    fold_lets_clean: List[LetStmt] = []
    for bst in fold.body_stmts:
        assert isinstance(bst, LetStmt)
        if len(bst.targets) == 1 and isinstance(bst.rhs, ContractExpr):
            fold_contracts[bst.targets[0]] = bst.rhs
            k_body.append(LetStmt(list(bst.targets), _expand_contract_to_sum_fold(bst.rhs, ctx.tp, ctx.ngen)))
            ctx.recompute_vars.update(bst.targets)
        else:
            fold_lets_clean.append(bst)
            k_body.append(bst)
            ctx.recompute_vars.update(bst.targets)

    # Check if `f_res_unw` is `scalar_expr * vec_slice` (e.g. `(p * dloss[t]) * W[v, :]`)
    def _is_scalar_of_k(e: Expr) -> bool:
        if isinstance(e, IndexExpr) and e.indices and e.indices[-1] is None:
            return False
        if isinstance(e, VarRef) and e.name in ctx.tp.input_map and len(ctx.tp.input_map[e.name].shape) == 1:
            return False
        return True

    sc_w_expr: Optional[Expr] = None
    vec_u_expr: Optional[Expr] = None
    if isinstance(f_res_unw, BinOp) and f_res_unw.op == "*":
        if _is_scalar_of_k(f_res_unw.lhs) and not _is_scalar_of_k(f_res_unw.rhs):
            sc_w_expr, vec_u_expr = f_res_unw.lhs, f_res_unw.rhs
        elif _is_scalar_of_k(f_res_unw.rhs) and not _is_scalar_of_k(f_res_unw.lhs):
            sc_w_expr, vec_u_expr = f_res_unw.rhs, f_res_unw.lhs

    k_t_contribs: List[_TensorContrib] = []
    k_c_contribs: List[_ContractContrib] = []
    d_contribs: List[_TensorContrib] = []

    if sc_w_expr is not None and vec_u_expr is not None:
        # Scalar weight adjoint: d_w = sum_d d_vec[d] * vec_u[d]
        d_dot = ctx.ngen.fresh("_d_dot")
        dw_nm = ctx.ngen.fresh("_d_w")
        k_body.append(LetStmt(
            [dw_nm],
            TileFoldExpr(
                ctx.ngen.fresh_node("f"), d_dot, vdim, "Sum", [],
                BinOp("*", _subst_expr(d_vec_expr, {d_fwd: VarRef(d_dot)}), _extract_vec_at(vec_u_expr, d_dot)),
            ),
        ))
        f_diff = set(fold_contracts.keys())
        for fl in fold_lets_clean:
            if ctx.expr_depends_on_diff(fl.rhs, f_diff):
                f_diff.update(fl.targets)
        f_adj: Dict[str, Expr] = {}
        ctx.backprop_expr(sc_w_expr, VarRef(dw_nm), f_diff, f_adj, k_t_contribs, k_c_contribs, k_body)
        for fl in reversed(fold_lets_clean):
            if len(fl.targets) == 1:
                vn = fl.targets[0]
                gv = f_adj.get(vn, NumLit(0.0))
                if not _is_zero(gv):
                    ctx.backprop_expr(fl.rhs, gv, f_diff, f_adj, k_t_contribs, k_c_contribs, k_body, primal_hint=VarRef(vn))
        for cn, cexpr in fold_contracts.items():
            cg = f_adj.get(cn, NumLit(0.0))
            if not _is_zero(cg):
                k_c_contribs.append(_ContractContrib(cexpr, cg))
        # Vec operand adjoint inside `par d_loop in 0..D`
        ctx.backprop_expr(_extract_vec_at(vec_u_expr, d_loop), _mul(sc_w_expr, d_vec_at_d), set(), {}, d_contribs, [], [])
    else:
        # General elementwise vec expression at `d_loop`
        ctx.backprop_expr(_extract_vec_at(f_res_unw, d_loop), d_vec_at_d, set(), {}, d_contribs, [], [])

    for t, idxs, val in _group_tensor_contribs(k_t_contribs):
        k_body.append(StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=True))

    for cc in k_c_contribs:
        assert isinstance(cc.contract.lhs, IndexExpr) and isinstance(cc.contract.rhs, IndexExpr)
        lhs_t, rhs_t = cc.contract.lhs.tensor, cc.contract.rhs.tensor
        lhs_pref = [ix for ix in cc.contract.lhs.indices[:-1] if ix is not None]
        rhs_pref = [ix for ix in cc.contract.rhs.indices[:-1] if ix is not None]
        kdim_c = ctx.tp.contracts[cc.contract.node_id].k_dim
        if kdim_c == vdim:
            if lhs_t in ctx.wrt_set:
                d_contribs.append(_TensorContrib(lhs_t, lhs_pref + [VarRef(d_loop)], _mul(cc.cotangent, IndexExpr(rhs_t, rhs_pref + [VarRef(d_loop)]))))
            if rhs_t in ctx.wrt_set:
                d_contribs.append(_TensorContrib(rhs_t, rhs_pref + [VarRef(d_loop)], _mul(cc.cotangent, IndexExpr(lhs_t, lhs_pref + [VarRef(d_loop)]))))

    d_stmts = [
        StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=True)
        for t, idxs, val in _group_tensor_contribs(d_contribs)
    ]
    if d_stmts:
        k_body.append(ParStmt(ctx.ngen.fresh_node("p"), d_loop, vdim, d_stmts))

    cur: List[Stmt] = [ParStmt(ctx.ngen.fresh_node("p"), k_var, k_bound, _dce_stmts(k_body))]
    for opar in reversed(outer_pars):
        cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
    return cur


# ============================================================================
# ScanFold (`scan_fold` Prefix Sum) & Bounded Recurrent `for` Loop AD
# ============================================================================

def _build_scan_fold_bwd(
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    scan_let: LetStmt,
    ctx: _ADContext,
) -> List[Stmt]:
    """Reverse-mode AD for `tile_scan` / `scan_fold`:
    - `Sum`: inclusive/exclusive, forward/reverse, segmented (`reset`) via exact reverse/forward scan adjoint!
    - `LinearRecurrence`: `(a, b)` -> exact reverse `LinearRecurrence` adjoint `dh_t = d_h[t] + (!r[t+1] ? a[t+1] : 0) * dh[t+1]`, `db_t = dh[t]`, `da_t = dh[t] * h_prev`!
    - `GRNDecay`: `(g, x)` -> exact reverse `LinearRecurrence` adjoint `dh_t = d_h[t] + (!r[t+1] ? g[t+1] : 0) * dh[t+1]`, `dx_t = (1 - g_t) * dh[t]`, `dg_t = (h_prev - x_t) * dh[t]`!
    """
    sf = scan_let.rhs
    assert isinstance(sf, ScanFoldExpr)
    mname = sf.monoid.strip()
    if mname not in ("Sum", "LinearRecurrence", "GRNDecay"):
        raise BeanCompileError(f"bean_grad: tile_scan supports Sum, LinearRecurrence, GRNDecay, got {sf.monoid!r}")
    t_bound = sf.bound
    outer_vars = [p.var for p in outer_pars]

    pre_stmts: List[Stmt] = []
    post_stmts: List[Stmt] = []
    seen = False
    for st in inner_body:
        if st is scan_let:
            seen = True
            continue
        (post_stmts if seen else pre_stmts).append(st)

    out_par = next((st for st in post_stmts if isinstance(st, ParStmt)), None)
    if out_par is None:
        raise BeanCompileError("bean_grad: tile_scan requires post-scan `par` loop over scanned dimension")

    tgt_set = set(scan_let.targets)
    # Backprop `out_par.body` to get cotangent `d_tgt[t]`
    p_lets, _, p_t_contribs, _, p_vec_adj = _reverse_straight_line_block(
        out_par.body, ctx, outer_diff_vars=set(), vec_diff_vars=tgt_set,
    )

    if mname == "Sum":
        s_tgt = scan_let.targets[0]
        vec_g_terms = [g for _, g in p_vec_adj.get(s_tgt, [])]
        if not vec_g_terms:
            raise BeanCompileError("bean_grad: tile_scan output does not depend on scanned vector")
        d_s_expr = vec_g_terms[0]
        for eg in vec_g_terms[1:]:
            d_s_expr = _add(d_s_expr, eg)

        ctx.record_ob("scanSum", ctx.default_wrt_name(), ctx.default_cot_name(), "exact")
        u_var = sf.var
        t_sum = ctx.ngen.fresh("_t_adj")
        ren_t = {out_par.var: VarRef(t_sum)}
        adj_lets = [
            _subst_stmt(s, ren_t) for s in p_lets
            if isinstance(s, LetStmt) and not (tgt_set & _free_vars_expr(s.rhs))
        ]
        d_s_at_t = _subst_expr(d_s_expr, ren_t)

        if sf.reset_cond is None:
            # Pure O(T) adjoint scan (reverse for forward scan, forward for reverse scan; inclusive/exclusive preserved!)
            d_vec_nm = ctx.ngen.fresh("_d_scan_vec")
            adj_scan = LetStmt(
                [d_vec_nm],
                ScanFoldExpr(
                    ctx.ngen.fresh_node("sf"), t_sum, t_bound, "Sum", adj_lets, d_s_at_t,
                    reset_cond=None, inclusive=sf.inclusive, reverse=(not sf.reverse),
                ),
            )
            f_emit: List[Stmt] = []
            f_diff: Set[str] = set()
            f_adj: Dict[str, Expr] = {}
            f_t_contribs: List[_TensorContrib] = []
            for bst in sf.body_stmts:
                assert isinstance(bst, LetStmt)
                f_emit.append(bst)
                ctx.recompute_vars.update(bst.targets)
                if ctx.expr_depends_on_diff(bst.rhs, f_diff):
                    f_diff.update(bst.targets)
            ctx.backprop_expr(sf.result, IndexExpr(d_vec_nm, [VarRef(u_var)]), f_diff, f_adj, f_t_contribs, [], f_emit)
            for bst in reversed(sf.body_stmts):
                assert isinstance(bst, LetStmt)
                if len(bst.targets) == 1:
                    vn = bst.targets[0]
                    gv = f_adj.get(vn, NumLit(0.0))
                    if not _is_zero(gv):
                        ctx.backprop_expr(bst.rhs, gv, f_diff, f_adj, f_t_contribs, [], f_emit, primal_hint=VarRef(vn))
            for tc in p_t_contribs:
                f_t_contribs.append(_TensorContrib(
                    tc.tensor,
                    [_subst_expr(ix, {out_par.var: VarRef(u_var)}) for ix in tc.indices],
                    _subst_expr(tc.val, {out_par.var: VarRef(u_var)}),
                ))
            grouped = _group_tensor_contribs(f_t_contribs)
            write_sites = {t: sum(1 for t2, _, _ in grouped if t2 == t) for t, _, _ in grouped}
            for t, idxs, val in grouped:
                direct_ok = _is_direct_store_eligible(t, idxs, outer_vars + [u_var], write_sites[t], False)
                f_emit.append(StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=not direct_ok))
            row_stmts: List[Stmt] = list(pre_stmts) + [adj_scan, ParStmt(ctx.ngen.fresh_node("p"), u_var, t_bound, _dce_stmts(f_emit))]
            cur = row_stmts
            for opar in reversed(outer_pars):
                cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
            return cur

        # Segmented forward inclusive Sum with reset_cond: reverse LinearRecurrence with gate=(t+1<T && !reset(t+1)) ? 1 : 0
        if sf.reverse or not sf.inclusive:
            raise BeanCompileError("bean_grad: segmented Sum AD currently supports forward inclusive scans")
        nxt_idx = BinOp("+", VarRef(t_sum), NumLit(1.0))
        rst_next = _subst_expr(sf.reset_cond, {sf.var: SafeIdxExpr("clamp_idx", nxt_idx, t_bound)})
        gate_e = MaskExpr(
            BinOp("&&", BinOp("<", nxt_idx, VarRef(t_bound)), UnaryOp("!", rst_next)),
            NumLit(1.0), NumLit(0.0),
        )
        ra_nm, dh_nm = ctx.ngen.fresh("_ra"), ctx.ngen.fresh("_dh_seg")
        adj_scan = LetStmt(
            [ra_nm, dh_nm],
            ScanFoldExpr(
                ctx.ngen.fresh_node("sf"), t_sum, t_bound, "LinearRecurrence", adj_lets,
                TupleExpr([gate_e, d_s_at_t]), reset_cond=None, inclusive=True, reverse=True,
            ),
        )
        f_emit = []
        f_diff = set()
        f_adj = {}
        f_t_contribs = []
        for bst in sf.body_stmts:
            assert isinstance(bst, LetStmt)
            f_emit.append(bst)
            ctx.recompute_vars.update(bst.targets)
            if ctx.expr_depends_on_diff(bst.rhs, f_diff):
                f_diff.update(bst.targets)
        ctx.backprop_expr(sf.result, IndexExpr(dh_nm, [VarRef(u_var)]), f_diff, f_adj, f_t_contribs, [], f_emit)
        for bst in reversed(sf.body_stmts):
            assert isinstance(bst, LetStmt)
            if len(bst.targets) == 1:
                vn = bst.targets[0]
                gv = f_adj.get(vn, NumLit(0.0))
                if not _is_zero(gv):
                    ctx.backprop_expr(bst.rhs, gv, f_diff, f_adj, f_t_contribs, [], f_emit, primal_hint=VarRef(vn))
        for tc in p_t_contribs:
            f_t_contribs.append(_TensorContrib(
                tc.tensor,
                [_subst_expr(ix, {out_par.var: VarRef(u_var)}) for ix in tc.indices],
                _subst_expr(tc.val, {out_par.var: VarRef(u_var)}),
            ))
        grouped = _group_tensor_contribs(f_t_contribs)
        write_sites = {t: sum(1 for t2, _, _ in grouped if t2 == t) for t, _, _ in grouped}
        for t, idxs, val in grouped:
            direct_ok = _is_direct_store_eligible(t, idxs, outer_vars + [u_var], write_sites[t], False)
            f_emit.append(StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=not direct_ok))
        cur = list(pre_stmts) + [adj_scan, ParStmt(ctx.ngen.fresh_node("p"), u_var, t_bound, _dce_stmts(f_emit))]
        for opar in reversed(outer_pars):
            cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
        return cur

    # LinearRecurrence or GRNDecay: forward inclusive scan -> exact reverse LinearRecurrence adjoint!
    if sf.reverse or not sf.inclusive:
        raise BeanCompileError(f"bean_grad: {mname} AD currently supports forward inclusive scans")
    if not isinstance(sf.result, TupleExpr) or len(sf.result.elems) != 2:
        raise BeanCompileError(f"bean_grad: {mname} requires 2-tuple body result")
    a_tgt, h_tgt = scan_let.targets[0], scan_let.targets[1]
    if p_vec_adj.get(a_tgt):
        raise BeanCompileError(f"bean_grad: {mname} AD differentiates with respect to state trajectory {h_tgt!r} (not cumulative decay {a_tgt!r})")
    vec_h_terms = [g for _, g in p_vec_adj.get(h_tgt, [])]
    if not vec_h_terms:
        raise BeanCompileError(f"bean_grad: {mname} output does not depend on state trajectory {h_tgt!r}")
    d_h_expr = vec_h_terms[0]
    for eg in vec_h_terms[1:]:
        d_h_expr = _add(d_h_expr, eg)

    ctx.record_ob("scanSum", ctx.default_wrt_name(), ctx.default_cot_name(), "exact")
    ctx.record_ob("chain", ctx.default_wrt_name(), ctx.default_cot_name(), "exact")

    # 1. Recompute forward scan (A_fwd, H_fwd) in row scope
    fwd_a_nm, fwd_h_nm = ctx.ngen.fresh("_fwd_A"), ctx.ngen.fresh("_fwd_H")
    fwd_scan = LetStmt([fwd_a_nm, fwd_h_nm], sf)

    # 2. Reverse LinearRecurrence scan for dh[t] = d_h[t] + gate_{t+1} * dh[t+1]
    a_expr_raw, b_expr_raw = sf.result.elems[0], sf.result.elems[1]
    t_rev = ctx.ngen.fresh("_t_rev")
    nxt_idx = BinOp("+", VarRef(t_rev), NumLit(1.0))
    nxt_safe = SafeIdxExpr("clamp_idx", nxt_idx, t_bound)

    # Evaluate a(t+1) cleanly inside reverse scan body by substituting sf.var -> nxt_safe
    rev_lets: List[Stmt] = []
    ren_out = {out_par.var: VarRef(t_rev)}
    for s in p_lets:
        if isinstance(s, LetStmt):
            s_sub = _subst_stmt(s, ren_out)
            s_sub = _subst_stmt(s_sub, {h_tgt: VarRef(fwd_h_nm), a_tgt: VarRef(fwd_a_nm)})
            rev_lets.append(s_sub)
    d_h_at_t = _subst_expr(_subst_expr(d_h_expr, ren_out), {h_tgt: VarRef(fwd_h_nm), a_tgt: VarRef(fwd_a_nm)})

    ren_nxt_map: Dict[str, Expr] = {sf.var: nxt_safe}
    for bst in sf.body_stmts:
        assert isinstance(bst, LetStmt) and len(bst.targets) == 1
        fresh_bn = ctx.ngen.fresh("_nxt_" + bst.targets[0])
        rev_lets.append(LetStmt([fresh_bn], _subst_expr(bst.rhs, ren_nxt_map)))
        ren_nxt_map[bst.targets[0]] = VarRef(fresh_bn)
    a_next_expr = _subst_expr(a_expr_raw, ren_nxt_map)
    in_b_cond: Expr = BinOp("<", nxt_idx, VarRef(t_bound))
    if sf.reset_cond is not None:
        rst_next = _subst_expr(sf.reset_cond, {sf.var: nxt_safe})
        in_b_cond = BinOp("&&", in_b_cond, UnaryOp("!", rst_next))
    rev_a_expr = MaskExpr(in_b_cond, a_next_expr, NumLit(0.0))

    ra_nm, dh_nm = ctx.ngen.fresh("_rev_A"), ctx.ngen.fresh("_dh_vec")
    rev_scan = LetStmt(
        [ra_nm, dh_nm],
        ScanFoldExpr(
            ctx.ngen.fresh_node("sf"), t_rev, t_bound, "LinearRecurrence", rev_lets,
            TupleExpr([rev_a_expr, d_h_at_t]), reset_cond=None, inclusive=True, reverse=True,
        ),
    )

    # 3. Elementwise parameter gradients par u in 0..T
    u_var = sf.var
    prev_idx = SafeIdxExpr("clamp_idx", BinOp("-", VarRef(u_var), NumLit(1.0)), t_bound)
    has_prev: Expr = BinOp(">", VarRef(u_var), NumLit(0.0))
    if sf.reset_cond is not None:
        has_prev = BinOp("&&", has_prev, UnaryOp("!", sf.reset_cond))
    h_prev_nm = ctx.ngen.fresh("_h_prev")
    dh_cur_nm = ctx.ngen.fresh("_dh_cur")
    f_emit = [
        LetStmt([h_prev_nm], MaskExpr(has_prev, IndexExpr(fwd_h_nm, [prev_idx]), NumLit(0.0))),
        LetStmt([dh_cur_nm], IndexExpr(dh_nm, [VarRef(u_var)])),
    ]
    f_diff = set()
    f_adj = {}
    f_t_contribs = []
    for bst in sf.body_stmts:
        assert isinstance(bst, LetStmt)
        f_emit.append(bst)
        ctx.recompute_vars.update(bst.targets)
        if ctx.expr_depends_on_diff(bst.rhs, f_diff):
            f_diff.update(bst.targets)

    if mname == "LinearRecurrence":
        # h_t = a_t * h_{t-1} + b_t  =>  da_t = dh_t * h_{t-1},  db_t = dh_t
        da_cot = _mul(VarRef(dh_cur_nm), VarRef(h_prev_nm))
        db_cot = VarRef(dh_cur_nm)
    else:
        # GRNDecay: h_t = g_t * h_{t-1} + (1 - g_t) * x_t  =>  dg_t = (h_{t-1} - x_t) * dh_t, dx_t = (1 - g_t) * dh_t
        da_cot = _mul(_sub(VarRef(h_prev_nm), b_expr_raw), VarRef(dh_cur_nm))
        db_cot = _mul(_sub(NumLit(1.0), a_expr_raw), VarRef(dh_cur_nm))

    ctx.backprop_expr(a_expr_raw, da_cot, f_diff, f_adj, f_t_contribs, [], f_emit)
    ctx.backprop_expr(b_expr_raw, db_cot, f_diff, f_adj, f_t_contribs, [], f_emit)
    for bst in reversed(sf.body_stmts):
        assert isinstance(bst, LetStmt)
        if len(bst.targets) == 1:
            vn = bst.targets[0]
            gv = f_adj.get(vn, NumLit(0.0))
            if not _is_zero(gv):
                ctx.backprop_expr(bst.rhs, gv, f_diff, f_adj, f_t_contribs, [], f_emit, primal_hint=VarRef(vn))

    for tc in p_t_contribs:
        f_t_contribs.append(_TensorContrib(
            tc.tensor,
            [_subst_expr(ix, {out_par.var: VarRef(u_var)}) for ix in tc.indices],
            _subst_expr(
                _subst_expr(tc.val, {out_par.var: VarRef(u_var)}),
                {h_tgt: VarRef(fwd_h_nm), a_tgt: VarRef(fwd_a_nm)},
            ),
        ))

    grouped = _group_tensor_contribs(f_t_contribs)
    write_sites = {t: sum(1 for t2, _, _ in grouped if t2 == t) for t, _, _ in grouped}
    for t, idxs, val in grouped:
        direct_ok = _is_direct_store_eligible(t, idxs, outer_vars + [u_var], write_sites[t], False)
        f_emit.append(StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=not direct_ok))

    cur = list(pre_stmts) + [fwd_scan, rev_scan, ParStmt(ctx.ngen.fresh_node("p"), u_var, t_bound, _dce_stmts(f_emit))]
    for opar in reversed(outer_pars):
        cur = [ParStmt(ctx.ngen.fresh_node("p"), opar.var, opar.bound, cur)]
    return cur


def _build_recurrent_for_bwd(
    prog: BeanProgram,
    ctx: _ADContext,
) -> Tuple[List[Stmt], List[Param]]:
    """Reverse-mode AD for bounded recurrent `for t in 0..T` loops (stateless OR stateful `state (S: f32[...])`).

    For a stateful recurrence updating `S[0]` (or `S[idx]`) across `t in 0..T`:
    Uses O(1)-memory checkpointed reverse-time BPTT (`for _rev in 0..T { let t = T - 1 - _rev; ... }`)
    with auxiliary `state (S_cur, dS)` buffers so the generated backward program is 100% pure Bean,
    typechecks, runs in FP64 interpreter, and compiles natively on CPU!
    """
    if len(prog.body) != 1 or not isinstance(prog.body[0], ForStmt):
        raise BeanCompileError("bean_grad: recurrent `for` AD expects a top-level `for` statement")
    floop = prog.body[0]
    t_var, t_bound = floop.var, floop.bound
    ctx.record_ob("recurrentFor", ctx.default_wrt_name(), ctx.default_cot_name(), "exact")

    # Case 1: Stateless `for` loop (no `prog.states`)
    if not prog.states:
        emit_lets, _, t_contribs, c_contribs, _ = _reverse_straight_line_block(
            floop.body, ctx, outer_diff_vars=set(),
        )
        if c_contribs:
            raise BeanCompileError("bean_grad: contracts inside stateless `for` not supported")
        grouped = _group_tensor_contribs(t_contribs)
        b_stmts: List[Stmt] = list(emit_lets)
        for t, idxs, val in grouped:
            b_stmts.append(StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=True))
        return [ForStmt(ctx.ngen.fresh_node("l"), t_var, t_bound, _dce_stmts(b_stmts))], []

    # Case 2: Stateful recurrent `for t in 0..T` with scalar/1-elem state(s) `S: f32[1]`
    if not all(p.dtype in FLOAT_DTYPES and p.shape == ["1"] for p in prog.states):
        raise BeanCompileError("bean_grad: stateful recurrent `for` AD currently supports f32[1] recurrent state tensors")

    state_names = [p.name for p in prog.states]
    bwd_states: List[Param] = []
    cur_state_map: Dict[str, str] = {}
    adj_state_map: Dict[str, str] = {}
    for sp in prog.states:
        s_cur = ctx.ngen.fresh(f"{sp.name}_cur")
        s_adj = ctx.ngen.fresh(f"d{sp.name}")
        cur_state_map[sp.name] = s_cur
        adj_state_map[sp.name] = s_adj
        bwd_states.append(Param(s_cur, "f32", ["1"], is_state=True))
        bwd_states.append(Param(s_adj, "f32", ["1"], is_state=True))

    # Build reverse-time loop `for _rev in 0..T` where `t = clamp_idx(T - 1 - _rev, T)`
    rev_var = ctx.ngen.fresh("_rev")
    bound_expr: Expr = NumLit(float(int(t_bound))) if t_bound.isdigit() else VarRef(t_bound)
    t_idx_expr = SafeIdxExpr("clamp_idx", _sub(_sub(bound_expr, NumLit(1.0)), VarRef(rev_var)), t_bound)

    # 1. Reset `S_cur[0] := 0.0` and replay forward steps `u = 0 .. t-1` to recover `S_cur` at start of step `t`!
    replay_init: List[Stmt] = [
        StoreStmt(ctx.ngen.fresh_node("s"), cur_state_map[sn], [NumLit(0.0)], NumLit(0.0))
        for sn in state_names
    ]
    u_var = ctx.ngen.fresh("_u")
    ren_u = {t_var: VarRef(u_var), **{sn: VarRef(cur_state_map[sn]) for sn in state_names}}
    replay_step_stmts: List[Stmt] = []
    for st in floop.body:
        if isinstance(st, LetStmt):
            replay_step_stmts.append(LetStmt(list(st.targets), _subst_expr(st.rhs, ren_u)))
            ctx.recompute_vars.update(st.targets)
        elif isinstance(st, StoreStmt) and st.target in cur_state_map:
            replay_step_stmts.append(StoreStmt(
                ctx.ngen.fresh_node("s"),
                cur_state_map[st.target],
                [_subst_expr(ix, ren_u) for ix in st.indices],
                _subst_expr(st.rhs, ren_u),
            ))
    replay_loop = ForStmt(
        ctx.ngen.fresh_node("l"), u_var, t_bound,
        [IfStmt(ctx.ngen.fresh_node("if"), BinOp("<", VarRef(u_var), VarRef(t_var)), replay_step_stmts)],
    )

    # 2. One-step reverse-mode AD at time `t`!
    # Read initial state `s_prev_k = S_cur[0]` into local vars, then track state mutations through the step!
    step_body: List[Stmt] = [LetStmt([t_var], t_idx_expr)] + replay_init + [replay_loop]

    # Convert step statements into SSA by threading state versions `sn -> current local var`
    state_ver: Dict[str, str] = {}
    state_prev_vars: Dict[str, str] = {}
    for sn in state_names:
        pv = ctx.ngen.fresh(f"_{sn}_prev")
        step_body.append(LetStmt([pv], IndexExpr(cur_state_map[sn], [NumLit(0.0)])))
        state_ver[sn] = pv
        state_prev_vars[sn] = pv

    def _subst_state_reads(e: Expr, sver: Dict[str, str]) -> Expr:
        if isinstance(e, IndexExpr) and e.tensor in sver:
            return VarRef(sver[e.tensor])
        if isinstance(e, UnaryOp):
            return UnaryOp(e.op, _subst_state_reads(e.arg, sver))
        if isinstance(e, BinOp):
            return BinOp(e.op, _subst_state_reads(e.lhs, sver), _subst_state_reads(e.rhs, sver))
        if isinstance(e, MaskExpr):
            return MaskExpr(_subst_state_reads(e.cond, sver), _subst_state_reads(e.true_val, sver), _subst_state_reads(e.false_val, sver))
        if isinstance(e, ClampExpr):
            return ClampExpr(_subst_state_reads(e.expr, sver), _subst_state_reads(e.lo, sver), _subst_state_reads(e.hi, sver))
        return e

    ssa_stmts: List[Stmt] = []
    for st in floop.body:
        if isinstance(st, LetStmt):
            ssa_stmts.append(LetStmt(list(st.targets), _subst_state_reads(st.rhs, state_ver)))
        elif isinstance(st, StoreStmt):
            if st.target in state_ver:
                nv = ctx.ngen.fresh(f"_{st.target}_next")
                ssa_stmts.append(LetStmt([nv], _subst_state_reads(st.rhs, state_ver)))
                state_ver[st.target] = nv
            else:
                ssa_stmts.append(StoreStmt(st.node_id, st.target, st.indices, _subst_state_reads(st.rhs, state_ver), is_atomic=st.is_atomic))

    # Initial adjoints for end-of-step state values come from `dS[0]`!
    init_adj: Dict[str, Expr] = {
        state_ver[sn]: IndexExpr(adj_state_map[sn], [NumLit(0.0)])
        for sn in state_names
    }
    outer_diff = set(state_prev_vars.values())
    s_lets, s_prev_adj, s_t_contribs, _, _ = _reverse_straight_line_block(
        ssa_stmts, ctx, outer_diff_vars=outer_diff, init_adj=init_adj,
    )
    step_body.extend(s_lets)

    # Scatter parameter/input gradients
    for t, idxs, val in _group_tensor_contribs(s_t_contribs):
        step_body.append(StoreStmt(ctx.ngen.fresh_node("s"), ctx.grad_map[t], idxs, val, is_atomic=True))

    # Update `dS[0]` with cotangent wrt `s_prev` (to pass to step `t - 1`)
    for sn in state_names:
        pv = state_prev_vars[sn]
        new_ds = s_prev_adj.get(pv, NumLit(0.0))
        step_body.append(StoreStmt(ctx.ngen.fresh_node("s"), adj_state_map[sn], [NumLit(0.0)], new_ds))

    return [ForStmt(ctx.ngen.fresh_node("l"), rev_var, t_bound, _dce_stmts(step_body))], bwd_states


# ============================================================================
# Public Entry Point: `bean_grad`
# ============================================================================

def _guard_v052_grad_unsupported(tp: TypedProgram) -> None:
    """Fail closed when differentiating v0.5.2 sparse/view/sub-K/k_gather constructs."""
    for cid, ci in tp.contracts.items():
        if ci.is_sp24:
            raise BeanCompileError(
                f"bean_grad: 2:4 structured-sparse contraction `contract_sp24` (node {cid!r}) "
                f"is not supported for automatic differentiation (fail-closed)."
            )
        if ci.has_operand_view:
            feats: List[str] = []
            if ci.lhs_cast_dtype or ci.rhs_cast_dtype:
                feats.append("cast_view")
            if ci.lhs_block_scale or ci.rhs_block_scale:
                feats.append("block_scale")
            if ci.lhs_linear_view is not None or ci.rhs_linear_view is not None:
                feats.append("linear_view")
            raise BeanCompileError(
                f"bean_grad: v0.5.2 contraction operand views ({', '.join(feats) or 'operand_view'}) "
                f"on node {cid!r} are not supported for automatic differentiation (fail-closed)."
            )
        if ci.has_sub_k:
            feats = []
            if ci.lhs_slice_range is not None or ci.rhs_slice_range is not None:
                feats.append("slice_range")
            if ci.k_mask_pred is not None:
                feats.append("k_mask")
            raise BeanCompileError(
                f"bean_grad: v0.5.2 sub-K contraction slices/masks ({', '.join(feats) or 'sub_k'}) "
                f"on node {cid!r} are not supported for automatic differentiation (fail-closed)."
            )
        if ci.has_k_gather:
            raise BeanCompileError(
                f"bean_grad: v0.5.2 K-axis gather (`k_gather`) on node {cid!r} "
                f"is not supported for automatic differentiation (fail-closed)."
            )

    def _scan_expr(e: Optional[Expr]) -> None:
        if e is None:
            return
        if isinstance(e, (ContractSp24Expr, BlockScaleExpr, SliceRange)):
            raise BeanCompileError(
                f"bean_grad: v0.5.2 construct {type(e).__name__} in {tp.program.name!r} "
                f"is not supported for automatic differentiation (fail-closed)."
            )
        if isinstance(e, IndexExpr):
            for ix in e.indices:
                _scan_expr(ix)
        elif isinstance(e, GatherExpr):
            for ix in e.indices:
                _scan_expr(ix)
        elif isinstance(e, UnaryOp):
            _scan_expr(e.arg)
        elif isinstance(e, BitOpExpr):
            for a in e.args:
                _scan_expr(a)
        elif isinstance(e, BinOp):
            _scan_expr(e.lhs)
            _scan_expr(e.rhs)
        elif isinstance(e, MaskExpr):
            _scan_expr(e.cond)
            _scan_expr(e.true_val)
            _scan_expr(e.false_val)
        elif isinstance(e, ClampExpr):
            _scan_expr(e.expr)
            _scan_expr(e.lo)
            _scan_expr(e.hi)
        elif isinstance(e, (ContractExpr, OuterExpr)):
            _scan_expr(e.lhs)
            _scan_expr(e.rhs)
        elif isinstance(e, (SafeIdxExpr, SortExpr)):
            _scan_expr(e.expr)
        elif isinstance(e, RandExpr):
            _scan_expr(e.seed)
            _scan_expr(e.stream)
            _scan_expr(e.step)
        elif isinstance(e, PopOpExpr):
            _scan_expr(e.arg)
        elif isinstance(e, OracleCallExpr):
            _scan_expr(e.arg)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                _scan_expr(el)
        elif isinstance(e, LetExpr):
            for st in e.stmts:
                _scan_expr(st.rhs)
            _scan_expr(e.result)
        elif isinstance(e, TileFoldExpr):
            for st in e.body_stmts:
                _scan_stmt(st)
            _scan_expr(e.result)
        elif isinstance(e, ScanFoldExpr):
            _scan_expr(e.reset_cond)
            for st in e.body_stmts:
                _scan_stmt(st)
            _scan_expr(e.result)

    def _scan_stmt(st: Stmt) -> None:
        if isinstance(st, LetStmt):
            _scan_expr(st.rhs)
        elif isinstance(st, StoreStmt):
            for ix in st.indices:
                _scan_expr(ix)
            _scan_expr(st.rhs)
        elif isinstance(st, (ParStmt, ForStmt)):
            for s in st.body:
                _scan_stmt(s)
        elif isinstance(st, IfStmt):
            _scan_expr(st.cond)
            for s in st.then_body:
                _scan_stmt(s)
            for s in st.else_body:
                _scan_stmt(s)
        elif isinstance(st, WhileTileStmt):
            _scan_expr(st.cond)
            for _, ce in (st.carry_inits or ()):
                _scan_expr(ce)
            for s in st.body:
                _scan_stmt(s)
            for _, ue in (st.carry_updates or ()):
                _scan_expr(ue)

    for st in tp.program.body:
        _scan_stmt(st)


def bean_grad(prog: BeanProgram, config: Optional[GradConfig] = None) -> GradResult:
    """First-class source-to-source reverse-mode automatic differentiation on `BeanProgram`."""
    cfg = config if config is not None else GradConfig()
    cfg.validate()
    tp = typecheck_program(prog)
    _guard_v052_grad_unsupported(tp)

    # 1. Resolve `wrt` inputs
    in_map = tp.input_map
    if cfg.wrt is None:
        wrt_list = [p.name for p in prog.inputs if p.shape and p.dtype in FLOAT_DTYPES]
    else:
        wrt_list = list(cfg.wrt)
        for wn in wrt_list:
            if wn not in in_map:
                raise BeanCompileError(f"bean_grad: wrt input {wn!r} is not an input of {prog.name!r}")
            if in_map[wn].dtype not in FLOAT_DTYPES:
                raise BeanCompileError(f"bean_grad: wrt input {wn!r} has non-float dtype {in_map[wn].dtype!r}")
            if not in_map[wn].shape:
                raise BeanCompileError(f"bean_grad: scalar wrt input {wn!r} cannot be a Bean tensor output; wrap as f32[1]")
    if not wrt_list:
        raise BeanCompileError(f"bean_grad: no differentiable float tensor inputs found for {prog.name!r}")
    wrt_set = set(wrt_list)

    # 2. Construct collision-free cotangent input names & gradient output names
    used_names = _collect_all_names(prog)
    ngen = _NameGen(used_names)

    cot_map: Dict[str, str] = {}
    cot_params: List[Param] = []
    for op in prog.outputs:
        if op.dtype in FLOAT_DTYPES:
            cname = f"d{op.name}"
            if cname in used_names:
                cname = ngen.fresh(f"d_{op.name}")
            else:
                used_names.add(cname)
                ngen.used.add(cname)
            cot_map[op.name] = cname
            cot_params.append(Param(cname, "f32", list(op.shape), is_output=False))
    if not cot_params:
        raise BeanCompileError(f"bean_grad: program {prog.name!r} has no differentiable float outputs")

    grad_map: Dict[str, str] = {}
    grad_params: List[Param] = []
    for wn in wrt_list:
        p = in_map[wn]
        gname = f"d{wn}"
        if gname in used_names:
            gname = ngen.fresh(f"d_{wn}")
        else:
            used_names.add(gname)
            ngen.used.add(gname)
        grad_map[wn] = gname
        # Always f32 for gradient outputs (exact accumulation + CUDA atomicAdd compatibility)
        grad_params.append(Param(gname, "f32", list(p.shape), is_output=True))

    ctx = _ADContext(tp, cfg, wrt_set, cot_map, grad_map, ngen)
    saved_map = {} if cfg.checkpoint else _match_saved_intermediate(cfg.saved_intermediates or [], prog)

    # 3. Structural dispatch on typed AST
    bwd_states: List[Param] = []
    if len(prog.body) == 1 and isinstance(prog.body[0], ForStmt):
        bwd_body, bwd_states = _build_recurrent_for_bwd(prog, ctx)
    elif len(prog.body) >= 1 and isinstance(prog.body[-1], ParStmt):
        top_scan_lets = [st for st in prog.body[:-1] if isinstance(st, LetStmt) and isinstance(st.rhs, ScanFoldExpr)]
        if top_scan_lets:
            bwd_body = _build_scan_fold_bwd([], list(prog.body), top_scan_lets[0], ctx)
        else:
            leading_lets = [st for st in prog.body[:-1] if isinstance(st, LetStmt)]
            p0 = prog.body[-1]
            assert isinstance(p0, ParStmt)

            # Check if pure leaf `par` chain (no tile_fold/scan_fold)
            all_outer, leaf_body = _unwrap_outer_pars(p0)
            has_fold = any(isinstance(s, LetStmt) and isinstance(s.rhs, (TileFoldExpr, ScanFoldExpr)) for s in leaf_body)
            has_inner_par = any(isinstance(s, ParStmt) for s in leaf_body)

            if not has_fold and not has_inner_par:
                bwd_body = list(leading_lets) + _build_pure_par_chain_bwd(all_outer, leaf_body, ctx, saved_map)
            else:
                rb_outer, rb_body = _unwrap_outer_pars_row_block(p0)
                # Check for ScanFoldExpr
                scan_lets = [st for st in rb_body if isinstance(st, LetStmt) and isinstance(st.rhs, ScanFoldExpr)]
                vec_fold_lets = [
                    st for st in rb_body
                    if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr)
                    and parse_monoid_info(st.rhs.monoid).vec_dim is not None
                ]
                contract_fold_lets = [
                    st for st in rb_body
                    if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr)
                    and parse_monoid_info(st.rhs.monoid).vec_dim is None
                    and _has_contract_expr(st.rhs)
                ]

                if scan_lets:
                    bwd_body = list(leading_lets) + _build_scan_fold_bwd(rb_outer, rb_body, scan_lets[0], ctx)
                elif vec_fold_lets:
                    vf_let = vec_fold_lets[0]
                    assert isinstance(vf_let.rhs, TileFoldExpr)
                    vminfo = parse_monoid_info(vf_let.rhs.monoid)
                    if vminfo.components == ("OnlineSoftmax",):
                        bwd_body = list(leading_lets) + _build_online_softmax_bwd(rb_outer, rb_body, vf_let, ctx, saved_map)
                    elif vminfo.components == ("SumVec",):
                        bwd_body = list(leading_lets) + _build_sumvec_bwd(rb_outer, rb_body, vf_let, ctx)
                    else:
                        raise BeanCompileError(f"bean_grad: unsupported vector monoid {vminfo.name!r}")
                elif contract_fold_lets:
                    bwd_body = list(leading_lets) + _build_contract_fold_bwd(rb_outer, rb_body, contract_fold_lets[0], ctx, saved_map)
                else:
                    bwd_body = list(leading_lets) + _build_row_block_bwd(rb_outer, rb_body, ctx, saved_map)
    else:
        raise BeanCompileError(f"bean_grad: unsupported top-level body structure in {prog.name!r}")

    # 4. Guarantee every requested grad output is written (even if mathematically 0, e.g. stop_grad-only!)
    written_grads: Set[str] = set()

    def _collect_stores(stmts: List[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, StoreStmt):
                written_grads.add(st.target)
            elif isinstance(st, (ParStmt, ForStmt)):
                _collect_stores(st.body)
            elif isinstance(st, IfStmt):
                _collect_stores(st.then_body)
                _collect_stores(st.else_body)

    _collect_stores(bwd_body)
    missing_grads = [gp for gp in grad_params if gp.name not in written_grads]
    if missing_grads:
        # Emit explicit zero-fill inside the outermost par (or dedicated zero store) so Bean typecheck succeeds!
        # Find if we can emit inside a single top-level par or add zero-write
        zero_stmts: List[Stmt] = []
        for gp in missing_grads:
            ivars = [ngen.fresh(f"_z{k}") for k in range(len(gp.shape))]
            cur_z: List[Stmt] = [StoreStmt(ngen.fresh_node("s"), gp.name, [VarRef(v) for v in ivars], NumLit(0.0))]
            for v, dim_s in reversed(list(zip(ivars, gp.shape))):
                cur_z = [ParStmt(ngen.fresh_node("p"), v, dim_s, cur_z)]
            zero_stmts.extend(cur_z)
        # If bwd_body is a single ParStmt with matching outer dim, fuse zero stores into it when possible;
        # otherwise if missing_grads is the ONLY output, replace with zero_stmts!
        if not written_grads:
            bwd_body = zero_stmts
        else:
            # Fuse into innermost matching par if single missing grad matches shape, else wrap via ForStmt
            bwd_body = _fuse_zero_grads(bwd_body, missing_grads, ngen)

    # 5. Assemble final backward BeanProgram, verify lossless `.bean` round-trip & strict typecheck!
    bwd_name = cfg.backward_name if cfg.backward_name else f"{prog.name}_bwd"
    bwd_inputs = list(prog.inputs) + list(ctx.saved_params) + list(cot_params)
    all_param_names = {p.name for p in bwd_inputs + grad_params + bwd_states}
    bwd_body = _deshadow_local_lets(bwd_body, all_param_names, ngen)
    bwd_prog = BeanProgram(
        name=bwd_name,
        inputs=bwd_inputs,
        outputs=grad_params,
        body=bwd_body,
        states=bwd_states,
    )
    bwd_src = format_bean(bwd_prog)
    # Lossless parse round-trip & strict typecheck guarantee!
    bwd_rt = parse_bean_source(bwd_src)
    typecheck_program(bwd_rt)

    if not ctx.obligations:
        ctx.record_ob("identity", wrt_list[0], cot_params[0].name, "exact")

    recompute_ops = _count_recompute_ops(bwd_rt.body, ctx.recompute_vars)
    saved_bytes_est = _estimate_saved_bytes(ctx.saved_params)

    return GradResult(
        forward_program=prog,
        backward_program=bwd_rt,
        backward_source=bwd_src,
        wrt_inputs=tuple(wrt_list),
        cotangent_inputs=tuple(p.name for p in cot_params),
        grad_outputs=tuple(p.name for p in grad_params),
        saved_tensors=tuple(p.name for p in ctx.saved_params),
        derivative_conventions=dict(ctx.conventions),
        vjp_obligations=list(ctx.obligations),
        recompute_ops=recompute_ops,
        saved_bytes_estimate=saved_bytes_est,
    )


def _fuse_zero_grads(
    bwd_body: List[Stmt],
    missing_grads: List[Param],
    ngen: _NameGen,
) -> List[Stmt]:
    """Attach zero stores for zero-gradient wrt outputs while preserving valid single-par Bean structure."""
    if len(bwd_body) == 1 and isinstance(bwd_body[0], ParStmt):
        p0 = bwd_body[0]
        outer_pars, leaf = _unwrap_outer_pars(p0)
        dim_to_var = {op.bound: op.var for op in outer_pars}
        extra_stores: List[Stmt] = []
        still_missing: List[Param] = []
        for gp in missing_grads:
            if all(d in dim_to_var for d in gp.shape):
                idxs = [VarRef(dim_to_var[d]) for d in gp.shape]
                is_at = len(gp.shape) < len(outer_pars)
                extra_stores.append(StoreStmt(ngen.fresh_node("s"), gp.name, idxs, NumLit(0.0), is_atomic=is_at))
            else:
                still_missing.append(gp)
        if not still_missing:
            # Append zero stores inside the innermost outer_par
            cur: List[Stmt] = list(leaf) + extra_stores
            for op in reversed(outer_pars):
                cur = [ParStmt(op.node_id, op.var, op.bound, cur)]
            return cur
    # Fallback: emit sequential zero-fill loops via ForStmt (always typechecks & compiles on CPU)
    out = list(bwd_body)
    for gp in missing_grads:
        ivars = [ngen.fresh(f"_z{k}") for k in range(len(gp.shape))]
        cur_z: List[Stmt] = [StoreStmt(ngen.fresh_node("s"), gp.name, [VarRef(v) for v in ivars], NumLit(0.0))]
        for v, dim_s in reversed(list(zip(ivars, gp.shape))):
            cur_z = [ForStmt(ngen.fresh_node("l"), v, dim_s, cur_z)]
        out.extend(cur_z)
    return out


# ============================================================================
# Lean 4 VJP Proof Generation & Verification (`Bean.Verified.VJP`)
# ============================================================================

_LEAN_RULE_MAP: Dict[str, str] = {
    "identity": ".identity",
    "add": ".add",
    "sub": ".sub",
    "neg": ".neg",
    "mul": ".mul",
    "div": ".div",
    "exp": ".exp",
    "log": ".log",
    "log1p": ".log1p",
    "expm1": ".expm1",
    "sqrt": ".sqrt",
    "rsqrt": ".rsqrt",
    "tanh": ".tanh",
    "sigmoid": ".sigmoid",
    "softplus": ".softplus",
    "logsigmoid": ".logsigmoid",
    "erf": ".erf",
    "sin": ".sin",
    "cos": ".cos",
    "abs": ".abs",
    "pow": ".pow",
    "clamp": ".clamp",
    "maxOp": ".maxOp",
    "minOp": ".minOp",
    "mask": ".mask",
    "ste": ".ste",
    "stopGrad": ".stopGrad",
    "chain": ".chain",
    "broadcast": ".broadcast",
    "sumReduce": ".sumReduce",
    "maxReduce": ".maxReduce",
    "minReduce": ".minReduce",
    "onlineLSE": ".onlineLSE",
    "productLSESum": ".productLSESum",
    "onlineSoftmax": ".onlineSoftmax",
    "sumVec": ".sumVec",
    "contractLhs": ".contractLhs",
    "contractRhs": ".contractRhs",
    "gatherScatter": ".gatherScatter",
    "scanSum": ".scanSum",
    "recurrentFor": ".recurrentFor",
    "checkpointEquiv": ".checkpointEquiv",
}

_STANDARD_LEAN_AXIOMS: Set[str] = {
    "propext", "Classical.choice", "Quot.sound",
}


def _lean_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _float_to_vjp_rat(val: float) -> Tuple[int, int]:
    """Convert a Python float literal to an exact `(num, den)` rational pair for Lean `VJPExpr.lit`."""
    import math
    from fractions import Fraction
    if math.isnan(val) or math.isinf(val):
        return (0, 1)
    if val == int(val):
        return (int(val), 1)
    fr = Fraction(str(val))
    return (fr.numerator, fr.denominator)


_LEAN_UNOP_MAP: Dict[str, str] = {
    "-": "VJPUnOp.neg",
    "exp": "VJPUnOp.exp",
    "expm1": "VJPUnOp.expm1",
    "log": "VJPUnOp.log",
    "log1p": "VJPUnOp.log1p",
    "sqrt": "VJPUnOp.sqrt",
    "rsqrt": "VJPUnOp.rsqrt",
    "tanh": "VJPUnOp.tanh",
    "sigmoid": "VJPUnOp.sigmoid",
    "softplus": "VJPUnOp.softplus",
    "logsigmoid": "VJPUnOp.logsigmoid",
    "erf": "VJPUnOp.erf",
    "sin": "VJPUnOp.sin",
    "cos": "VJPUnOp.cos",
    "abs": "VJPUnOp.abs",
    "stop_grad": "VJPUnOp.stopGrad",
    "f32": "VJPUnOp.f32",
    "f16": "VJPUnOp.f16",
    "bf16": "VJPUnOp.bf16",
    "f8e4m3": "VJPUnOp.f8e4m3",
    "f8e5m2": "VJPUnOp.f8e5m2",
    "lift_lse": "VJPUnOp.liftLse",
    "!": "VJPUnOp.lnot",
    "round": "VJPUnOp.round",
    "floor": "VJPUnOp.floor",
    "ceil": "VJPUnOp.ceil",
    "trunc": "VJPUnOp.trunc",
    "f4e2m1": "VJPUnOp.f4e2m1",
    "i32": "VJPUnOp.i32",
    "i8": "VJPUnOp.i8",
    "u8": "VJPUnOp.u8",
    "isfinite": "VJPUnOp.isfinite",
    "isnan": "VJPUnOp.isnan",
    "isinf": "VJPUnOp.isinf",
    "e8m0_scale": "VJPUnOp.e8m0Scale",
}

_LEAN_BINOP_MAP: Dict[str, str] = {
    "+": "VJPBinOp.add",
    "-": "VJPBinOp.sub",
    "*": "VJPBinOp.mul",
    "/": "VJPBinOp.div",
    "pow": "VJPBinOp.pow",
    "max": "VJPBinOp.max",
    "min": "VJPBinOp.min",
    "dequant": "VJPBinOp.dequant",
    "straight_through": "VJPBinOp.straightThrough",
    "quant_i8": "VJPBinOp.quantI8",
    "quant_f8e4m3": "VJPBinOp.quantF8e4m3",
    "quant_f8e5m2": "VJPBinOp.quantF8e5m2",
    "quant_f4e2m1": "VJPBinOp.quantF4e2m1",
    "dequant_mxfp4": "VJPBinOp.dequantMxfp4",
    "dequant_nvfp4": "VJPBinOp.dequantNvfp4",
    "<": "VJPBinOp.lt",
    "<=": "VJPBinOp.le",
    ">": "VJPBinOp.gt",
    ">=": "VJPBinOp.ge",
    "==": "VJPBinOp.eq",
    "!=": "VJPBinOp.ne",
    "&&": "VJPBinOp.land",
    "||": "VJPBinOp.lor",
    "floordiv": "VJPBinOp.floordiv",
    "mod": "VJPBinOp.mod",
}

_LEAN_TIE_MAP: Dict[str, str] = {
    "subgradient_half": "VJPTieConv.subgradientHalf",
    "left": "VJPTieConv.left",
    "right": "VJPTieConv.right",
    "zero": "VJPTieConv.zero",
}


class _SymInterner:
    """Deterministic `String -> Nat` symbol interner (duplicate-free, verified by Lean `symTableNodup`)."""
    def __init__(self) -> None:
        self.syms: List[str] = []
        self._map: Dict[str, int] = {}

    def intern(self, name: str) -> int:
        if name not in self._map:
            self._map[name] = len(self.syms)
            self.syms.append(name)
        return self._map[name]


def _infer_contract_kdim(
    c: ContractExpr,
    prog: BeanProgram,
    tp: Optional[TypedProgram],
) -> Optional[str]:
    """Determine the contraction dimension `K` of `contract(A[..., :], B[..., :]^T)`."""
    if tp is not None and c.node_id in tp.contracts:
        return tp.contracts[c.node_id].k_dim
    if isinstance(c.lhs, IndexExpr):
        for p in prog.inputs:
            if p.name == c.lhs.tensor and p.shape:
                return p.shape[-1]
    if isinstance(c.rhs, IndexExpr):
        for p in prog.inputs:
            if p.name == c.rhs.tensor and p.shape:
                return p.shape[-1]
    return None


@dataclass
class _VJPExtractEnv:
    """Lexical binding environment for independent Bean AST -> Lean `VJPExpr` extraction."""
    lets: List[Tuple[int, str]] = field(default_factory=list)
    let_map: Dict[str, str] = field(default_factory=dict)
    direct: Dict[str, str] = field(default_factory=dict)
    lse_pairs: Dict[Tuple[str, str], str] = field(default_factory=dict)
    softmax_triples: Dict[Tuple[str, str], Tuple[TileFoldExpr, str, Optional[Expr], Expr, Expr, "_VJPExtractEnv"]] = field(default_factory=dict)
    sumvec_map: Dict[str, Tuple[TileFoldExpr, "_VJPExtractEnv"]] = field(default_factory=dict)
    scan_map: Dict[str, Tuple[str, ScanFoldExpr, "_VJPExtractEnv"]] = field(default_factory=dict)

    def copy(self) -> "_VJPExtractEnv":
        return _VJPExtractEnv(
            lets=list(self.lets),
            let_map=dict(self.let_map),
            direct=dict(self.direct),
            lse_pairs=dict(self.lse_pairs),
            softmax_triples=dict(self.softmax_triples),
            sumvec_map=dict(self.sumvec_map),
            scan_map=dict(self.scan_map),
        )

    def shadow(self, name: str, sym_id: int) -> None:
        self.let_map.pop(name, None)
        self.direct.pop(name, None)
        self.sumvec_map.pop(name, None)
        self.scan_map.pop(name, None)
        self.lets = [(k, v) for (k, v) in self.lets if k != sym_id]


def _lean_opt_expr(opt_s: Optional[str]) -> str:
    return "none" if opt_s is None else f"(some {opt_s})"


def _lean_bool(b: bool) -> str:
    return "true" if b else "false"


def _lean_str_list(xs: Sequence[str]) -> str:
    return "[" + ", ".join(f'"{_lean_escape(x)}"' for x in xs) + "]"


def _lean_nat_list(xs: Sequence[int]) -> str:
    return "[" + ", ".join(str(x) for x in xs) + "]"


def _lean_loops(loops: Sequence[Tuple[int, int]]) -> str:
    return "[" + ", ".join(f"({v}, {b})" for v, b in loops) + "]"


def _wrap_live_lets(expr_s: str, lets: List[Tuple[int, str]]) -> str:
    """Wrap `expr_s` in `VJPExpr.letBind` ONLY for lets actually referenced by `expr_s` (transitively)."""
    live_lets: List[Tuple[int, str]] = []
    cur_text = expr_s
    for sym_id, rhs_s in reversed(lets):
        tok = f"(VJPExpr.var {sym_id})"
        if tok in cur_text:
            live_lets.append((sym_id, rhs_s))
            cur_text = cur_text + " " + rhs_s
    out = expr_s
    for sym_id, rhs_s in live_lets:
        out = f"(VJPExpr.letBind {sym_id} {rhs_s} {out})"
    return out


def _extract_vec_at_safe(e: Expr, d_var: str, scalar_vars: Set[str]) -> Expr:
    """Evaluate a vector expression `vec:D` at scalar index `d_var`, leaving scalar lets untouched."""
    if isinstance(e, IndexExpr) and e.indices and e.indices[-1] is None:
        return IndexExpr(e.tensor, list(e.indices[:-1]) + [VarRef(d_var)])
    if isinstance(e, VarRef):
        if e.name in scalar_vars:
            return e
        return IndexExpr(e.name, [VarRef(d_var)])
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _extract_vec_at_safe(e.arg, d_var, scalar_vars))
    if isinstance(e, BinOp):
        return BinOp(
            e.op,
            _extract_vec_at_safe(e.lhs, d_var, scalar_vars),
            _extract_vec_at_safe(e.rhs, d_var, scalar_vars),
        )
    if isinstance(e, MaskExpr):
        return MaskExpr(
            e.cond,
            _extract_vec_at_safe(e.true_val, d_var, scalar_vars),
            _extract_vec_at_safe(e.false_val, d_var, scalar_vars),
        )
    return e


def _ast_expr_to_vjp_lean(
    e: Expr,
    env: _VJPExtractEnv,
    prog: BeanProgram,
    tp: Optional[TypedProgram],
    syms: _SymInterner,
    state_read_map: Optional[Dict[str, int]] = None,
    depth: int = 0,
) -> str:
    """Serialize a Bean AST `Expr` into an EXACT, index-aware Lean `VJPExpr` (zero index erasure!)."""
    if depth > 48:
        return '(VJPExpr.unsupported "depth_limit")'
    if isinstance(e, NumLit):
        n, d = _float_to_vjp_rat(float(e.value))
        n_s = f"({n})" if n < 0 else str(n)
        return f"(VJPExpr.lit {n_s} {d})"
    if isinstance(e, AbsentExpr):
        return "(VJPExpr.lit 0 1)"
    if isinstance(e, VarRef):
        if e.name in env.direct:
            return env.direct[e.name]
        return f"(VJPExpr.var {syms.intern(e.name)})"
    if isinstance(e, SafeIdxExpr):
        idx_s = _ast_expr_to_vjp_lean(e.expr, env, prog, tp, syms, state_read_map, depth + 1)
        return f"(VJPExpr.safeIdx {syms.intern(e.op)} {idx_s} {syms.intern(e.bound_dim)})"
    if isinstance(e, IndexExpr):
        if state_read_map is not None and e.tensor in state_read_map:
            return f"(VJPExpr.var {state_read_map[e.tensor]})"
        if e.tensor in env.sumvec_map and len(e.indices) == 1 and e.indices[0] is not None:
            fold, f_env = env.sumvec_map[e.tensor]
            ix_e = e.indices[0]
            if isinstance(ix_e, VarRef):
                scalar_lets = set(f_env.let_map.keys()) | set(f_env.direct.keys()) | set(env.let_map.keys()) | set(env.direct.keys())
                body_at_d = _extract_vec_at_safe(fold.result, ix_e.name, scalar_lets)
                whole_g, inner_b = _unwrap_absent(body_at_d)
                if whole_g is not None:
                    inner_b = MaskExpr(whole_g, inner_b, NumLit(0.0))
                b_s = _wrap_live_lets(
                    _ast_expr_to_vjp_lean(inner_b, f_env, prog, tp, syms, state_read_map, depth + 1),
                    f_env.lets,
                )
                return f"(VJPExpr.foldSumVec {syms.intern(fold.var)} {syms.intern(fold.bound)} {b_s})"
            return '(VJPExpr.unsupported "sumvec_nonvar_idx")'
        if e.tensor in env.scan_map and len(e.indices) == 1 and e.indices[0] is not None:
            kind, sf, sf_env = env.scan_map[e.tensor]
            at_s = _ast_expr_to_vjp_lean(e.indices[0], env, prog, tp, syms, state_read_map, depth + 1)
            rc_s = (
                None if sf.reset_cond is None
                else _wrap_live_lets(
                    _ast_expr_to_vjp_lean(sf.reset_cond, sf_env, prog, tp, syms, state_read_map, depth + 1),
                    sf_env.lets,
                )
            )
            if kind == "scanSum":
                body_s = _wrap_live_lets(
                    _ast_expr_to_vjp_lean(sf.result, sf_env, prog, tp, syms, state_read_map, depth + 1),
                    sf_env.lets,
                )
                return (
                    f"(VJPExpr.scanSum {syms.intern(sf.var)} {syms.intern(sf.bound)} "
                    f"{_lean_bool(sf.inclusive)} {_lean_bool(sf.reverse)} "
                    f"{_lean_opt_expr(rc_s)} {body_s} {at_s})"
                )
            if kind in ("scanLinRec", "scanGRN") and isinstance(sf.result, TupleExpr) and len(sf.result.elems) == 2:
                g_s = _wrap_live_lets(
                    _ast_expr_to_vjp_lean(sf.result.elems[0], sf_env, prog, tp, syms, state_read_map, depth + 1),
                    sf_env.lets,
                )
                inp_s = _wrap_live_lets(
                    _ast_expr_to_vjp_lean(sf.result.elems[1], sf_env, prog, tp, syms, state_read_map, depth + 1),
                    sf_env.lets,
                )
                return (
                    f"(VJPExpr.{kind} {syms.intern(sf.var)} {syms.intern(sf.bound)} "
                    f"{_lean_bool(sf.inclusive)} {_lean_bool(sf.reverse)} "
                    f"{_lean_opt_expr(rc_s)} {g_s} {inp_s} {at_s})"
                )
            return f'(VJPExpr.unsupported "scan_{_lean_escape(kind)}")'
        if any(ix is None for ix in e.indices):
            return '(VJPExpr.unsupported "slice_load")'
        ixs = ", ".join(
            _ast_expr_to_vjp_lean(ix, env, prog, tp, syms, state_read_map, depth + 1)
            for ix in e.indices if ix is not None
        )
        return f"(VJPExpr.load {syms.intern(e.tensor)} [{ixs}])"
    if isinstance(e, GatherExpr):
        ixs = ", ".join(
            _ast_expr_to_vjp_lean(ix, env, prog, tp, syms, state_read_map, depth + 1)
            for ix in e.indices
        )
        return f"(VJPExpr.load {syms.intern(e.tensor)} [{ixs}])"
    if isinstance(e, UnaryOp):
        ctor = _LEAN_UNOP_MAP.get(e.op)
        if ctor is None:
            return f'(VJPExpr.unsupported "unop_{_lean_escape(e.op)}")'
        a_s = _ast_expr_to_vjp_lean(e.arg, env, prog, tp, syms, state_read_map, depth + 1)
        return f"(VJPExpr.unop {ctor} {a_s})"
    if isinstance(e, BinOp):
        if e.op == "+":
            if (
                isinstance(e.lhs, VarRef)
                and isinstance(e.rhs, UnaryOp) and e.rhs.op == "log"
                and isinstance(e.rhs.arg, VarRef)
                and (e.lhs.name, e.rhs.arg.name) in env.lse_pairs
            ):
                return env.lse_pairs[(e.lhs.name, e.rhs.arg.name)]
            if (
                isinstance(e.rhs, VarRef)
                and isinstance(e.lhs, UnaryOp) and e.lhs.op == "log"
                and isinstance(e.lhs.arg, VarRef)
                and (e.rhs.name, e.lhs.arg.name) in env.lse_pairs
            ):
                return env.lse_pairs[(e.rhs.name, e.lhs.arg.name)]
        if (
            e.op == "/"
            and isinstance(e.lhs, IndexExpr) and len(e.lhs.indices) == 1
            and isinstance(e.lhs.indices[0], VarRef)
            and isinstance(e.rhs, VarRef)
            and (e.lhs.tensor, e.rhs.name) in env.softmax_triples
        ):
            fold, vdim, eff_guard, sc_expr, vec_expr, f_env = env.softmax_triples[(e.lhs.tensor, e.rhs.name)]
            d_var = e.lhs.indices[0].name
            g_s = (
                None if eff_guard is None
                else _wrap_live_lets(
                    _ast_expr_to_vjp_lean(eff_guard, f_env, prog, tp, syms, state_read_map, depth + 1),
                    f_env.lets,
                )
            )
            sc_s = _wrap_live_lets(
                _ast_expr_to_vjp_lean(sc_expr, f_env, prog, tp, syms, state_read_map, depth + 1),
                f_env.lets,
            )
            val_d = _extract_vec_at(vec_expr, d_var)
            val_s = _wrap_live_lets(
                _ast_expr_to_vjp_lean(val_d, f_env, prog, tp, syms, state_read_map, depth + 1),
                f_env.lets,
            )
            return (
                f"(VJPExpr.onlineSoftmax {syms.intern(fold.var)} {syms.intern(fold.bound)} "
                f"{syms.intern(d_var)} {syms.intern(vdim)} "
                f"{_lean_opt_expr(g_s)} {sc_s} {val_s})"
            )
        ctor = _LEAN_BINOP_MAP.get(e.op)
        if ctor is None:
            return f'(VJPExpr.unsupported "binop_{_lean_escape(e.op)}")'
        l_s = _ast_expr_to_vjp_lean(e.lhs, env, prog, tp, syms, state_read_map, depth + 1)
        r_s = _ast_expr_to_vjp_lean(e.rhs, env, prog, tp, syms, state_read_map, depth + 1)
        return f"(VJPExpr.binop {ctor} {l_s} {r_s})"
    if isinstance(e, MaskExpr):
        c_s = _ast_expr_to_vjp_lean(e.cond, env, prog, tp, syms, state_read_map, depth + 1)
        t_s = _ast_expr_to_vjp_lean(e.true_val, env, prog, tp, syms, state_read_map, depth + 1)
        f_s = _ast_expr_to_vjp_lean(e.false_val, env, prog, tp, syms, state_read_map, depth + 1)
        return f"(VJPExpr.mask {c_s} {t_s} {f_s})"
    if isinstance(e, ClampExpr):
        x_s = _ast_expr_to_vjp_lean(e.expr, env, prog, tp, syms, state_read_map, depth + 1)
        lo_s = _ast_expr_to_vjp_lean(e.lo, env, prog, tp, syms, state_read_map, depth + 1)
        hi_s = _ast_expr_to_vjp_lean(e.hi, env, prog, tp, syms, state_read_map, depth + 1)
        return f"(VJPExpr.clamp {x_s} {lo_s} {hi_s})"
    if isinstance(e, LetExpr):
        env2 = env.copy()
        local_lets: List[Tuple[int, str]] = []
        for st in e.stmts:
            if len(st.targets) == 1:
                rhs_s = _ast_expr_to_vjp_lean(st.rhs, env2, prog, tp, syms, state_read_map, depth + 1)
                tid = syms.intern(st.targets[0])
                env2.shadow(st.targets[0], tid)
                local_lets.append((tid, rhs_s))
        res_s = _ast_expr_to_vjp_lean(e.result, env2, prog, tp, syms, state_read_map, depth + 1)
        return _wrap_live_lets(res_s, local_lets)
    if isinstance(e, ContractExpr):
        kdim = _infer_contract_kdim(e, prog, tp)
        if kdim is None or not isinstance(e.lhs, IndexExpr) or not isinstance(e.rhs, IndexExpr):
            return '(VJPExpr.unsupported "contract_shape")'
        lp_s = ", ".join(
            _ast_expr_to_vjp_lean(ix, env, prog, tp, syms, state_read_map, depth + 1)
            for ix in e.lhs.indices[:-1] if ix is not None
        )
        rp_s = ", ".join(
            _ast_expr_to_vjp_lean(ix, env, prog, tp, syms, state_read_map, depth + 1)
            for ix in e.rhs.indices[:-1] if ix is not None
        )
        return (
            f"(VJPExpr.contract {syms.intern(kdim)} "
            f"{syms.intern(e.lhs.tensor)} [{lp_s}] "
            f"{syms.intern(e.rhs.tensor)} [{rp_s}])"
        )
    if isinstance(e, TileFoldExpr):
        minfo = parse_monoid_info(e.monoid)
        if len(minfo.components) == 1 and minfo.components[0] in ("Sum", "Max", "Min"):
            f_env = _build_fold_body_env(e.var, e.body_stmts, env, prog, tp, syms, state_read_map, depth + 1)
            whole_g, inner_r = _unwrap_absent(e.result)
            if whole_g is not None and minfo.components[0] == "Sum":
                inner_r = MaskExpr(whole_g, inner_r, NumLit(0.0))
            elif whole_g is not None:
                return f'(VJPExpr.unsupported "guarded_{minfo.components[0]}")'
            body_s = _wrap_live_lets(
                _ast_expr_to_vjp_lean(inner_r, f_env, prog, tp, syms, state_read_map, depth + 1),
                f_env.lets,
            )
            ctor = {"Sum": "foldSum", "Max": "foldMax", "Min": "foldMin"}[minfo.components[0]]
            return f"(VJPExpr.{ctor} {syms.intern(e.var)} {syms.intern(e.bound)} {body_s})"
        return f'(VJPExpr.unsupported "tile_fold_{_lean_escape(e.monoid)}")'
    return f'(VJPExpr.unsupported "{_lean_escape(type(e).__name__)}")'


def _build_fold_body_env(
    bound_var: str,
    body_stmts: List[Stmt],
    outer_env: _VJPExtractEnv,
    prog: BeanProgram,
    tp: Optional[TypedProgram],
    syms: _SymInterner,
    state_read_map: Optional[Dict[str, int]],
    depth: int,
) -> _VJPExtractEnv:
    f_env = outer_env.copy()
    f_env.lets = []
    f_env.shadow(bound_var, syms.intern(bound_var))
    for bst in body_stmts:
        if isinstance(bst, LetStmt):
            _bind_let_in_env(bst, f_env, prog, tp, syms, state_read_map, depth)
    return f_env


def _bind_let_in_env(
    st: LetStmt,
    env: _VJPExtractEnv,
    prog: BeanProgram,
    tp: Optional[TypedProgram],
    syms: _SymInterner,
    state_read_map: Optional[Dict[str, int]],
    depth: int = 0,
) -> bool:
    rhs = st.rhs
    if len(st.targets) == 1:
        t = st.targets[0]
        tid = syms.intern(t)
        if isinstance(rhs, TileFoldExpr):
            minfo = parse_monoid_info(rhs.monoid)
            if minfo.components == ("SumVec",) and minfo.vec_dim is not None:
                f_env = _build_fold_body_env(rhs.var, rhs.body_stmts, env, prog, tp, syms, state_read_map, depth + 1)
                env.shadow(t, tid)
                env.sumvec_map[t] = (rhs, f_env)
                return True
        if isinstance(rhs, ScanFoldExpr):
            mname = rhs.monoid.strip()
            if mname == "Sum":
                sf_env = _build_fold_body_env(rhs.var, rhs.body_stmts, env, prog, tp, syms, state_read_map, depth + 1)
                env.shadow(t, tid)
                env.scan_map[t] = ("scanSum", rhs, sf_env)
                return True
            env.shadow(t, tid)
            env.direct[t] = f'(VJPExpr.unsupported "scan_{_lean_escape(mname)}")'
            return False
        rhs_s = _ast_expr_to_vjp_lean(rhs, env, prog, tp, syms, state_read_map, depth + 1)
        env.shadow(t, tid)
        env.let_map[t] = rhs_s
        env.lets.append((tid, rhs_s))
        return True

    if isinstance(rhs, TileFoldExpr):
        minfo = parse_monoid_info(rhs.monoid)
        f_env = _build_fold_body_env(rhs.var, rhs.body_stmts, env, prog, tp, syms, state_read_map, depth + 1)
        whole_guard, res_unw = _unwrap_absent(rhs.result)

        if minfo.components == ("OnlineSoftmax",) and minfo.vec_dim is not None and len(st.targets) == 3:
            if not (isinstance(res_unw, TupleExpr) and len(res_unw.elems) == 2):
                for t in st.targets:
                    env.shadow(t, syms.intern(t))
                    env.direct[t] = '(VJPExpr.unsupported "online_softmax_tuple")'
                return False
            sc_g, sc_raw = _unwrap_absent(res_unw.elems[0])
            sc_expr = _resolve_lse_arg(sc_raw, rhs.body_stmts)
            v_g, vec_expr = _unwrap_absent(res_unw.elems[1])
            eff_g = whole_guard
            for gp in (sc_g, v_g):
                if gp is not None:
                    eff_g = gp if eff_g is None else BinOp("&&", eff_g, gp)
            m_t, l_t, ovec_t = st.targets
            for t in st.targets:
                env.shadow(t, syms.intern(t))
            env.softmax_triples[(ovec_t, l_t)] = (rhs, minfo.vec_dim, eff_g, sc_expr, vec_expr, f_env)
            g_s = (
                None if eff_g is None
                else _wrap_live_lets(_ast_expr_to_vjp_lean(eff_g, f_env, prog, tp, syms, state_read_map, depth + 1), f_env.lets)
            )
            sc_s = _wrap_live_lets(_ast_expr_to_vjp_lean(sc_expr, f_env, prog, tp, syms, state_read_map, depth + 1), f_env.lets)
            env.lse_pairs[(m_t, l_t)] = (
                f"(VJPExpr.foldLSE {syms.intern(rhs.var)} {syms.intern(rhs.bound)} "
                f"{_lean_opt_expr(g_s)} {sc_s} false)"
            )
            return True

        if minfo.components in (("ArgMax",), ("ArgMin",)) and len(st.targets) == 2:
            v_t, i_t = st.targets
            for t in st.targets:
                env.shadow(t, syms.intern(t))
            ctor = "foldArgMax" if minfo.components == ("ArgMax",) else "foldArgMin"
            b_s = _wrap_live_lets(_ast_expr_to_vjp_lean(res_unw, f_env, prog, tp, syms, state_read_map, depth + 1), f_env.lets)
            env.direct[i_t] = f"(VJPExpr.{ctor} {syms.intern(rhs.var)} {syms.intern(rhs.bound)} {b_s})"
            v_ctor = "foldMax" if minfo.components == ("ArgMax",) else "foldMin"
            env.direct[v_t] = f"(VJPExpr.{v_ctor} {syms.intern(rhs.var)} {syms.intern(rhs.bound)} {b_s})"
            return True

        comp_inputs = [res_unw] if minfo.input_arity == 1 else (list(res_unw.elems) if isinstance(res_unw, TupleExpr) else [])
        if len(comp_inputs) != minfo.input_arity:
            for t in st.targets:
                env.shadow(t, syms.intern(t))
                env.direct[t] = '(VJPExpr.unsupported "product_arity")'
            return False
        from_prod = len(minfo.components) > 1
        st_pos = 0
        in_pos = 0
        ok = True
        for comp in minfo.components:
            if comp == "OnlineLSE":
                m_t, l_t = st.targets[st_pos], st.targets[st_pos + 1]
                st_pos += 2
                c_in = comp_inputs[in_pos]; in_pos += 1
                c_g, c_unw = _unwrap_absent(c_in)
                z_expr = _resolve_lse_arg(c_unw, rhs.body_stmts)
                eff_g = whole_guard
                if c_g is not None:
                    eff_g = c_g if eff_g is None else BinOp("&&", eff_g, c_g)
                g_s = (
                    None if eff_g is None
                    else _wrap_live_lets(_ast_expr_to_vjp_lean(eff_g, f_env, prog, tp, syms, state_read_map, depth + 1), f_env.lets)
                )
                z_s = _wrap_live_lets(_ast_expr_to_vjp_lean(z_expr, f_env, prog, tp, syms, state_read_map, depth + 1), f_env.lets)
                env.shadow(m_t, syms.intern(m_t)); env.shadow(l_t, syms.intern(l_t))
                env.lse_pairs[(m_t, l_t)] = (
                    f"(VJPExpr.foldLSE {syms.intern(rhs.var)} {syms.intern(rhs.bound)} "
                    f"{_lean_opt_expr(g_s)} {z_s} {_lean_bool(from_prod)})"
                )
                env.direct[m_t] = '(VJPExpr.unsupported "raw_online_lse_m")'
                env.direct[l_t] = '(VJPExpr.unsupported "raw_online_lse_l")'
            elif comp in ("Sum", "Max", "Min"):
                t_nm = st.targets[st_pos]; st_pos += 1
                c_in = comp_inputs[in_pos]; in_pos += 1
                c_g, c_val = _unwrap_absent(c_in)
                eff_g = whole_guard
                if c_g is not None:
                    eff_g = c_g if eff_g is None else BinOp("&&", eff_g, c_g)
                if eff_g is not None and comp == "Sum":
                    c_val = MaskExpr(eff_g, c_val, NumLit(0.0))
                elif eff_g is not None:
                    env.shadow(t_nm, syms.intern(t_nm))
                    env.direct[t_nm] = f'(VJPExpr.unsupported "guarded_{comp}")'
                    ok = False
                    continue
                b_s = _wrap_live_lets(_ast_expr_to_vjp_lean(c_val, f_env, prog, tp, syms, state_read_map, depth + 1), f_env.lets)
                ctor = {"Sum": "foldSum", "Max": "foldMax", "Min": "foldMin"}[comp]
                env.shadow(t_nm, syms.intern(t_nm))
                env.direct[t_nm] = f"(VJPExpr.{ctor} {syms.intern(rhs.var)} {syms.intern(rhs.bound)} {b_s})"
            else:
                ok = False
                for t in st.targets[st_pos:]:
                    env.shadow(t, syms.intern(t))
                    env.direct[t] = f'(VJPExpr.unsupported "monoid_{_lean_escape(comp)}")'
                break
        return ok

    if isinstance(rhs, ScanFoldExpr):
        mname = rhs.monoid.strip()
        if mname in ("LinearRecurrence", "GRNDecay") and len(st.targets) == 2:
            a_t, h_t = st.targets
            sf_env = _build_fold_body_env(rhs.var, rhs.body_stmts, env, prog, tp, syms, state_read_map, depth + 1)
            env.shadow(a_t, syms.intern(a_t)); env.shadow(h_t, syms.intern(h_t))
            env.direct[a_t] = '(VJPExpr.unsupported "scan_cum_decay")'
            kind = "scanLinRec" if mname == "LinearRecurrence" else "scanGRN"
            env.scan_map[h_t] = (kind, rhs, sf_env)
            return True
        for t in st.targets:
            env.shadow(t, syms.intern(t))
            env.direct[t] = f'(VJPExpr.unsupported "scan_{_lean_escape(mname)}")'
        return False

    for t in st.targets:
        env.shadow(t, syms.intern(t))
        env.direct[t] = '(VJPExpr.unsupported "multi_let")'
    return False


@dataclass
class _ExtractedStore:
    target: str
    loops: List[Tuple[int, int]]
    idxs_lean: List[str]
    expr_lean: str
    is_atomic: bool


@dataclass
class _ExtractedLetInfo:
    name: str
    loops: List[Tuple[int, int]]
    expr_lean: str
    rhs_ast: Expr


def _extract_prog_vjp_info(
    prog: BeanProgram,
    syms: _SymInterner,
) -> Tuple[List[_ExtractedStore], List[_ExtractedLetInfo], List[Tuple[List[Tuple[int, int]], str]], bool]:
    try:
        tp: Optional[TypedProgram] = typecheck_program(prog)
    except Exception:
        tp = None

    stores: List[_ExtractedStore] = []
    let_infos: List[_ExtractedLetInfo] = []
    lse_infos: List[Tuple[List[Tuple[int, int]], str]] = []
    has_unsupported = False

    def walk(stmts: List[Stmt], loops: List[Tuple[int, int]], env: _VJPExtractEnv) -> None:
        nonlocal has_unsupported
        local_env = env.copy()
        for st in stmts:
            if isinstance(st, LetStmt):
                ok = _bind_let_in_env(st, local_env, prog, tp, syms, None)
                if not ok:
                    has_unsupported = True
                if len(st.targets) == 1:
                    tn = st.targets[0]
                    if tn in local_env.let_map:
                        wrapped = _wrap_live_lets(local_env.let_map[tn], local_env.lets[:-1])
                        let_infos.append(_ExtractedLetInfo(tn, list(loops), wrapped, st.rhs))
                else:
                    for (m_t, l_t), lse_s in local_env.lse_pairs.items():
                        if m_t in st.targets and l_t in st.targets:
                            lse_infos.append((list(loops), _wrap_live_lets(lse_s, local_env.lets)))
            elif isinstance(st, StoreStmt):
                idxs_l = [
                    _wrap_live_lets(_ast_expr_to_vjp_lean(ix, local_env, prog, tp, syms, None), local_env.lets)
                    for ix in st.indices
                ]
                rhs_l = _wrap_live_lets(
                    _ast_expr_to_vjp_lean(st.rhs, local_env, prog, tp, syms, None),
                    local_env.lets,
                )
                stores.append(_ExtractedStore(st.target, list(loops), idxs_l, rhs_l, st.is_atomic))
            elif isinstance(st, ParStmt):
                vid = syms.intern(st.var)
                bid = syms.intern(st.bound)
                sub_env = local_env.copy()
                sub_env.shadow(st.var, vid)
                walk(st.body, loops + [(vid, bid)], sub_env)
            elif isinstance(st, ForStmt):
                if prog.states:
                    has_unsupported = True
                else:
                    vid = syms.intern(st.var)
                    bid = syms.intern(st.bound)
                    sub_env = local_env.copy()
                    sub_env.shadow(st.var, vid)
                    walk(st.body, loops + [(vid, bid)], sub_env)
            else:
                has_unsupported = True

    walk(prog.body, [], _VJPExtractEnv())
    return stores, let_infos, lse_infos, has_unsupported


def _extract_recurrent_fwd_lean(prog: BeanProgram, syms: _SymInterner) -> Optional[Tuple[str, bool]]:
    if not (len(prog.body) == 1 and isinstance(prog.body[0], ForStmt) and prog.states):
        return None
    try:
        tp: Optional[TypedProgram] = typecheck_program(prog)
    except Exception:
        tp = None
    floop = prog.body[0]
    state_names = [p.name for p in prog.states]
    state_ids = [syms.intern(sn) for sn in state_names]
    state_read_map: Dict[str, int] = {sn: 60000 + idx for idx, sn in enumerate(state_names)}
    env = _VJPExtractEnv()
    state_next: Dict[int, str] = {}
    step_outputs: List[str] = []
    has_unsup = False
    lvid = syms.intern(floop.var)
    lbid = syms.intern(floop.bound)

    for st in floop.body:
        if isinstance(st, LetStmt):
            if not _bind_let_in_env(st, env, prog, tp, syms, state_read_map):
                has_unsup = True
        elif isinstance(st, StoreStmt):
            rhs_s = _wrap_live_lets(_ast_expr_to_vjp_lean(st.rhs, env, prog, tp, syms, state_read_map), env.lets)
            if st.target in state_read_map:
                sid = syms.intern(st.target)
                state_next[sid] = rhs_s
                upd_id = syms.intern(f"__st_upd_{st.target}")
                env.lets.append((upd_id, rhs_s))
                state_read_map[st.target] = upd_id
            else:
                ixs_s = ", ".join(
                    _wrap_live_lets(_ast_expr_to_vjp_lean(ix, env, prog, tp, syms, state_read_map), env.lets)
                    for ix in st.indices
                )
                cot_id = syms.intern(f"d{st.target}")
                step_outputs.append(
                    f'{{ outName := "{_lean_escape(st.target)}", '
                    f'cotId := {cot_id}, '
                    f'loops := [({lvid}, {lbid})], '
                    f'outIdxs := [{ixs_s}], outExpr := {rhs_s} }}'
                )
        else:
            has_unsup = True

    if len(state_next) != len(state_ids):
        has_unsup = True
    missing_sn = '(VJPExpr.unsupported "missing_state_next")'
    sn_list = ", ".join(f"({sid}, {state_next.get(sid, missing_sn)})" for sid in state_ids)
    so_list = ", ".join(step_outputs)
    lean_s = (
        f"{{ loopVar := {lvid}, "
        f"bound := {lbid}, "
        f"stateIds := {_lean_nat_list(state_ids)}, "
        f"stateNext := [{sn_list}], "
        f"stepOutputs := [{so_list}] }}"
    )
    return lean_s, has_unsup


def _extract_recurrent_bwd_lean(
    bwd: BeanProgram,
    fwd: BeanProgram,
    wrt_names: Sequence[str],
    syms: _SymInterner,
) -> Optional[Tuple[str, bool]]:
    if not (len(bwd.body) == 1 and isinstance(bwd.body[0], ForStmt) and bwd.states and fwd.states):
        return None
    try:
        tp: Optional[TypedProgram] = typecheck_program(bwd)
    except Exception:
        tp = None
    floop = bwd.body[0]
    fwd_state_names = [p.name for p in fwd.states]
    fwd_state_ids = [syms.intern(sn) for sn in fwd_state_names]
    if len(bwd.states) != 2 * len(fwd_state_names):
        return None
    cur_map: Dict[str, Tuple[int, int]] = {}
    adj_map: Dict[str, Tuple[int, int]] = {}
    for idx, sn in enumerate(fwd_state_names):
        sid = fwd_state_ids[idx]
        cur_map[bwd.states[2 * idx].name] = (sid, idx)
        adj_map[bwd.states[2 * idx + 1].name] = (sid, idx)

    if not floop.body or not isinstance(floop.body[0], LetStmt) or len(floop.body[0].targets) != 1:
        return None
    time_var = floop.body[0].targets[0]
    tvid = syms.intern(time_var)
    lvid = syms.intern(floop.var)
    lbid = syms.intern(floop.bound)
    time_expr_s = _ast_expr_to_vjp_lean(floop.body[0].rhs, _VJPExtractEnv(), bwd, tp, syms, None)

    replay_next: Dict[int, str] = {}
    env = _VJPExtractEnv()
    state_read_map: Dict[str, int] = {}
    for cur_nm, (_, idx) in cur_map.items():
        state_read_map[cur_nm] = 60000 + idx
    for adj_nm, (_, idx) in adj_map.items():
        state_read_map[adj_nm] = 70000 + idx

    adj_next: Dict[int, str] = {}
    grad_stores: List[str] = []
    grad_to_wrt = {f"d{w}": w for w in wrt_names}
    has_unsup = False
    found_replay = False

    for st in floop.body[1:]:
        if isinstance(st, StoreStmt) and st.target in cur_map and _is_zero(st.rhs):
            continue
        if isinstance(st, ForStmt) and len(st.body) == 1 and isinstance(st.body[0], IfStmt):
            if_st = st.body[0]
            if (
                isinstance(if_st.cond, BinOp) and if_st.cond.op == "<"
                and isinstance(if_st.cond.lhs, VarRef) and if_st.cond.lhs.name == st.var
                and isinstance(if_st.cond.rhs, VarRef) and if_st.cond.rhs.name == time_var
            ):
                found_replay = True
                rep_env = _VJPExtractEnv()
                rep_env.direct[st.var] = f"(VJPExpr.var {tvid})"
                rep_smap = {cur_nm: 60000 + idx for cur_nm, (_, idx) in cur_map.items()}
                for rst in if_st.then_body:
                    if isinstance(rst, LetStmt):
                        if not _bind_let_in_env(rst, rep_env, bwd, tp, syms, rep_smap):
                            has_unsup = True
                    elif isinstance(rst, StoreStmt) and rst.target in cur_map:
                        sid, _ = cur_map[rst.target]
                        r_s = _wrap_live_lets(_ast_expr_to_vjp_lean(rst.rhs, rep_env, bwd, tp, syms, rep_smap), rep_env.lets)
                        replay_next[sid] = r_s
                        upd_id = syms.intern(f"__rep_upd_{sid}")
                        rep_env.lets.append((upd_id, r_s))
                        rep_smap[rst.target] = upd_id
                    else:
                        has_unsup = True
                continue
        if isinstance(st, LetStmt):
            if not _bind_let_in_env(st, env, bwd, tp, syms, state_read_map):
                has_unsup = True
        elif isinstance(st, StoreStmt):
            rhs_s = _wrap_live_lets(_ast_expr_to_vjp_lean(st.rhs, env, bwd, tp, syms, state_read_map), env.lets)
            if st.target in adj_map:
                sid, _ = adj_map[st.target]
                adj_next[sid] = rhs_s
            elif st.target in grad_to_wrt:
                wn = grad_to_wrt[st.target]
                ixs_s = ", ".join(
                    _wrap_live_lets(_ast_expr_to_vjp_lean(ix, env, bwd, tp, syms, state_read_map), env.lets)
                    for ix in st.indices
                )
                grad_stores.append(
                    f'{{ wrtName := "{_lean_escape(wn)}", '
                    f'wrtId := {syms.intern(wn)}, '
                    f'loops := [({tvid}, {lbid})], '
                    f'gradIdxs := [{ixs_s}], gradExpr := {rhs_s}, '
                    f'isAtomic := {_lean_bool(st.is_atomic)} }}'
                )
            else:
                has_unsup = True
        else:
            has_unsup = True

    if not found_replay:
        has_unsup = True
    missing_rep = '(VJPExpr.unsupported "missing_replay")'
    missing_adj = '(VJPExpr.unsupported "missing_adj_next")'
    rn_list = ", ".join(f"({sid}, {replay_next.get(sid, missing_rep)})" for sid in fwd_state_ids)
    an_list = ", ".join(f"({sid}, {adj_next.get(sid, missing_adj)})" for sid in fwd_state_ids)
    gs_list = ", ".join(grad_stores)
    lean_s = (
        f"{{ loopVar := {lvid}, "
        f"bound := {lbid}, "
        f"timeVar := {tvid}, "
        f"timeExpr := {time_expr_s}, "
        f"clampIdxOp := {syms.intern('clamp_idx')}, "
        f"stateIds := {_lean_nat_list(fwd_state_ids)}, "
        f"replayNext := [{rn_list}], "
        f"adjNext := [{an_list}], "
        f"gradStores := [{gs_list}] }}"
    )
    return lean_s, has_unsup


def _extract_saved_bindings_lean(
    fwd: BeanProgram,
    bwd: BeanProgram,
    fwd_stores: List[_ExtractedStore],
    fwd_lets: List[_ExtractedLetInfo],
    fwd_lses: List[Tuple[List[Tuple[int, int]], str]],
    syms: _SymInterner,
) -> List[str]:
    fwd_in_names = {p.name for p in fwd.inputs}
    cot_names = {f"d{p.name}" for p in fwd.outputs}
    extra_inputs = [p for p in bwd.inputs if p.name not in fwd_in_names and p.name not in cot_names]
    out_store_map = {st.target: st for st in fwd_stores}
    let_map = {li.name: li for li in fwd_lets}
    bindings: List[str] = []

    for sp in extra_inputs:
        matched: Optional[Tuple[List[int], str]] = None
        if sp.name in out_store_map:
            st = out_store_map[sp.name]
            matched = ([v for v, _ in st.loops], st.expr_lean)
        elif sp.name in let_map:
            li = let_map[sp.name]
            matched = ([v for v, _ in li.loops], li.expr_lean)
        else:
            low = sp.name.lower()
            if low in ("rstd", "inv_rms", "inv_std"):
                for li in fwd_lets:
                    if isinstance(li.rhs_ast, UnaryOp) and li.rhs_ast.op == "rsqrt":
                        matched = ([v for v, _ in li.loops], li.expr_lean)
                        break
            elif low in ("mean", "mu"):
                for li in fwd_lets:
                    if (
                        isinstance(li.rhs_ast, BinOp) and li.rhs_ast.op == "/"
                        and isinstance(li.rhs_ast.rhs, UnaryOp) and li.rhs_ast.rhs.op == "f32"
                    ):
                        matched = ([v for v, _ in li.loops], li.expr_lean)
                        break
            elif low in ("lse", "logsumexp"):
                if "lse" in out_store_map:
                    st = out_store_map["lse"]
                    matched = ([v for v, _ in st.loops], st.expr_lean)
                elif fwd_lses:
                    l_loops, l_expr = fwd_lses[0]
                    matched = ([v for v, _ in l_loops], l_expr)
        if matched is not None:
            pvars, def_e = matched
            bindings.append(
                f'    {{ tensorName := "{_lean_escape(sp.name)}", '
                f'tensorId := {syms.intern(sp.name)}, '
                f'paramVars := {_lean_nat_list(pvars)}, '
                f'defExpr := {def_e} }}'
            )
    return bindings


def generate_vjp_lean_proof(res: GradResult, theorem_prefix: str = "BeanVJP") -> str:
    """Generate a machine-checkable, zero-sorry, index-aware Lean 4 VJP proof certificate
    formally bound to the actual forward AST (`res.forward_program`) and generated backward AST
    (`res.backward_program`) with ZERO index erasure and ZERO nonzero-only fallback."""
    safe_prefix = re.sub(r"[^A-Za-z0-9_]", "_", theorem_prefix)
    if not safe_prefix or safe_prefix[0].isdigit():
        safe_prefix = "BeanVJP_" + safe_prefix

    ob_lines: List[str] = []
    for ob in res.vjp_obligations:
        rule_ctor = _LEAN_RULE_MAP.get(str(ob["rule"]))
        if rule_ctor is None:
            raise BeanCompileError(f"Unknown VJP rule {ob['rule']!r} for Lean 4 proof generation")
        ob_lines.append(
            f'  {{ obId := "{_lean_escape(str(ob["id"]))}", '
            f'rule := {rule_ctor}, '
            f'wrtName := "{_lean_escape(str(ob["wrt"]))}", '
            f'cotangentName := "{_lean_escape(str(ob["cotangent"]))}", '
            f'convention := "{_lean_escape(str(ob["convention"]))}" }}'
        )

    obs_block = "[\n" + ",\n".join(ob_lines) + "\n]" if ob_lines else "[]"

    syms = _SymInterner()
    clamp_op_id = syms.intern("clamp_idx")
    for w in res.wrt_inputs:
        syms.intern(w)
    for p in res.forward_program.outputs:
        syms.intern(f"d{p.name}")

    rec_fwd = _extract_recurrent_fwd_lean(res.forward_program, syms)
    rec_bwd = _extract_recurrent_bwd_lean(res.backward_program, res.forward_program, res.wrt_inputs, syms)

    if rec_fwd is not None:
        fwd_stores_list: List[_ExtractedStore] = []
        fwd_lets: List[_ExtractedLetInfo] = []
        fwd_lses: List[Tuple[List[Tuple[int, int]], str]] = []
        fwd_rec_s, fwd_has_unsup = rec_fwd
        fwd_rec_lean = f"some {fwd_rec_s}"
    else:
        fwd_stores_list, fwd_lets, fwd_lses, fwd_has_unsup = _extract_prog_vjp_info(res.forward_program, syms)
        fwd_rec_lean = "none"

    if rec_bwd is not None:
        bwd_stores_list: List[_ExtractedStore] = []
        bwd_rec_s, bwd_has_unsup = rec_bwd
        bwd_rec_lean = f"some {bwd_rec_s}"
    else:
        bwd_stores_list, _, _, bwd_has_unsup = _extract_prog_vjp_info(res.backward_program, syms)
        bwd_rec_lean = "none"

    saved_bindings_list = (
        [] if rec_fwd is not None
        else _extract_saved_bindings_lean(
            res.forward_program, res.backward_program, fwd_stores_list, fwd_lets, fwd_lses, syms,
        )
    )

    fwd_ins = ", ".join(f'"{_lean_escape(p.name)}"' for p in res.forward_program.inputs)
    fwd_outs = ", ".join(f'"{_lean_escape(p.name)}"' for p in res.forward_program.outputs)
    wrt_list = ", ".join(f'"{_lean_escape(w)}"' for w in res.wrt_inputs)

    fwd_store_lines = [
        f'    {{ outName := "{_lean_escape(st.target)}", '
        f'cotId := {syms.intern("d" + st.target)}, '
        f'loops := {_lean_loops(st.loops)}, '
        f'outIdxs := [{", ".join(st.idxs_lean)}], '
        f'outExpr := {st.expr_lean} }}'
        for st in fwd_stores_list
    ]
    fwd_stores_block = "[\n" + ",\n".join(fwd_store_lines) + "\n  ]" if fwd_store_lines else "[]"

    bwd_ins = ", ".join(f'"{_lean_escape(p.name)}"' for p in res.backward_program.inputs)
    bwd_outs = ", ".join(f'"{_lean_escape(p.name)}"' for p in res.backward_program.outputs)

    grad_to_wrt = {f"d{w}": w for w in res.wrt_inputs}
    bwd_store_lines = [
        f'    {{ wrtName := "{_lean_escape(grad_to_wrt[st.target])}", '
        f'wrtId := {syms.intern(grad_to_wrt[st.target])}, '
        f'loops := {_lean_loops(st.loops)}, '
        f'gradIdxs := [{", ".join(st.idxs_lean)}], '
        f'gradExpr := {st.expr_lean}, '
        f'isAtomic := {_lean_bool(st.is_atomic)} }}'
        for st in bwd_stores_list
        if st.target in grad_to_wrt
    ]
    bwd_stores_block = "[\n" + ",\n".join(bwd_store_lines) + "\n  ]" if bwd_store_lines else "[]"
    saved_block = "[\n" + ",\n".join(saved_bindings_list) + "\n  ]" if saved_bindings_list else "[]"

    tie_conv_str = res.derivative_conventions.get("max_min_ties", "subgradient_half")
    tie_conv_lean = _LEAN_TIE_MAP.get(tie_conv_str, "VJPTieConv.subgradientHalf")
    ste_ops_raw = res.derivative_conventions.get("ste_ops", "")
    ste_ops = [s.strip() for s in ste_ops_raw.split(",") if s.strip()]
    ste_un_ops = [_LEAN_UNOP_MAP[s] for s in ste_ops if s in _LEAN_UNOP_MAP]
    ste_bin_ops = [_LEAN_BINOP_MAP[s] for s in ste_ops if s in _LEAN_BINOP_MAP]

    lines = [
        "import Bean.Verified.VJP",
        "",
        "open Bean.Verified.VJP",
        "",
        "set_option maxRecDepth 16384",
        "set_option maxHeartbeats 8000000",
        "",
        f"namespace {safe_prefix}Cert",
        "",
        f"/-- Forward program specification extracted directly from `{res.forward_program.name}`. -/",
        f"def {safe_prefix}_fwd : VJPFwdSpec := {{",
        f'  progName := "{_lean_escape(res.forward_program.name)}",',
        f"  symTable := {_lean_str_list(syms.syms)},",
        f"  inputs := [{fwd_ins}],",
        f"  outputs := [{fwd_outs}],",
        f"  wrtNames := [{wrt_list}],",
        f"  stores := {fwd_stores_block},",
        f"  tieConvention := {tie_conv_lean},",
        f"  steUnOps := [{', '.join(ste_un_ops)}],",
        f"  steBinOps := [{', '.join(ste_bin_ops)}],",
        f"  clampIdxOp := {clamp_op_id},",
        f"  recurrent := {fwd_rec_lean},",
        f"  hasUnsupported := {_lean_bool(fwd_has_unsup)}",
        "}",
        "",
        f"/-- Backward program specification extracted independently from `{res.backward_program.name}`. -/",
        f"def {safe_prefix}_bwd : VJPBwdSpec := {{",
        f'  progName := "{_lean_escape(res.backward_program.name)}",',
        f"  inputs := [{bwd_ins}],",
        f"  outputs := [{bwd_outs}],",
        f"  stores := {bwd_stores_block},",
        f"  savedBindings := {saved_block},",
        f"  recurrent := {bwd_rec_lean},",
        f"  hasUnsupported := {_lean_bool(bwd_has_unsup)}",
        "}",
        "",
        f"/-- Compositional VJP proof obligations for `{res.forward_program.name}` -> `{res.backward_program.name}`. -/",
        f"def {safe_prefix}_obligations : List VJPObligation :=",
        obs_block,
        "",
        f"theorem {safe_prefix}_valid : validateVJPCertificate {safe_prefix}_fwd {safe_prefix}_bwd {safe_prefix}_obligations = true := by",
        "  decide",
        "",
        f"theorem {safe_prefix}_sound {{R : Type}} [DiffField R] :",
        f"    (∀ ob ∈ {safe_prefix}_obligations, VJPObligationSound R ob) ∧",
        f"    (∀ w ∈ {safe_prefix}_fwd.wrtNames, (\"d\" ++ w) ∈ {safe_prefix}_bwd.outputs) ∧",
        f"    (∀ y ∈ {safe_prefix}_fwd.outputs, (\"d\" ++ y) ∈ {safe_prefix}_bwd.inputs) ∧",
        f"    (activeWrtsOf {safe_prefix}_fwd ≠ [] → {safe_prefix}_obligations ≠ []) ∧",
        f"    (∀ r ∈ requiredRulesOf {safe_prefix}_fwd, ∃ ob ∈ {safe_prefix}_obligations, ob.rule = r ∧ VJPObligationSound R ob) ∧",
        f"    VJPBindingSound {safe_prefix}_fwd {safe_prefix}_bwd {safe_prefix}_obligations :=",
        f"  validateVJPCertificate_sound {safe_prefix}_fwd {safe_prefix}_bwd {safe_prefix}_obligations {safe_prefix}_valid",
        "",
        f"#print axioms {safe_prefix}_valid",
        f"#print axioms {safe_prefix}_sound",
        "",
        f"end {safe_prefix}Cert",
        "",
    ]
    return "\n".join(lines)


def verify_vjp_lean(res: GradResult, timeout_s: int = 60) -> Tuple[bool, List[str], str]:
    """Verify the generated Lean 4 VJP proof certificate via direct `lean` (`bean_lean_runner`) and audit axioms."""
    from bean_lean_runner import find_lean_dir, run_lean

    lean_root = find_lean_dir(__file__)
    prefix = re.sub(r"[^A-Za-z0-9_]", "_", f"BeanVJP_{res.backward_program.name}")
    lean_src = generate_vjp_lean_proof(res, theorem_prefix=prefix)

    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(lean_src)
        tmp_path = Path(tf.name)

    try:
        proc = run_lean([str(tmp_path)], lean_root, timeout_s=timeout_s)
        combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        axioms: Set[str] = set()
        for m in re.finditer(r"depends on axioms:\s*\[([^\]]*)\]", proc.stdout or "", flags=re.S):
            for tok in m.group(1).split(","):
                t = tok.strip()
                if t:
                    axioms.add(t)

        bad_axioms = sorted(a for a in axioms if a not in _STANDARD_LEAN_AXIOMS)
        has_sorry = ("sorryAx" in axioms) or ("declaration uses 'sorry'" in combined)
        ok = (proc.returncode == 0) and (not bad_axioms) and (not has_sorry)
        return ok, sorted(axioms), combined.strip()
    except subprocess.TimeoutExpired as exc:
        return False, [], f"Lean verification timed out after {timeout_s}s: {exc}"
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
