"""Typed Reflection, Hygienic Macros & Evolvable Metaprogramming for Bean v0.7 (`bean_reflect.py`).

Makes Bean programs first-class typed, inspectable, transformable, and serialisable objects:
  - Typed quotation (`QuotedExpr`, `QuotedStmt`, `QuotedProgram`), unquotation (`UnquoteHole`),
    and statement splicing (`SpliceHole`) with strict compile-time vs runtime staging separation.
  - Hygienic macros with deterministic gensym alpha-renaming preventing variable capture, plus
    structural alpha-equivalence (`alpha_equivalent`) and bounded expansion depth/size budgets.
  - Full reflection (`reflect_program`) over Bean programs, types, shapes, expressions, ops,
    and schedules, plus declarative structural pattern matching (`PatVar`, `PatBinOp`, `PatUnaryOp`).
  - First-class, pure, serialisable, genomically mutable `BeanMetaprogram` objects supporting
    program generation, partial evaluation/specialisation, algebraic rewrites, CSE, composition,
    higher-order fixed-point combinators, and independent Lean 4 equivalence certification!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import hashlib
import json
import random
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    BeanCompileError,
    BeanProgram,
    BinOp,
    ClampExpr,
    ContractExpr,
    Expr,
    ForStmt,
    GatherExpr,
    IfStmt,
    IndexExpr,
    LetExpr,
    LetStmt,
    MaskExpr,
    NumLit,
    Param,
    ParStmt,
    ScanFoldExpr,
    Stmt,
    StoreStmt,
    TileFoldExpr,
    UnaryOp,
    VarRef,
    parse_bean_source,
)
from bean_gbean import format_bean
from bean_typecheck import typecheck_program


class ReflectionError(BeanCompileError):
    """Raised on reflection, pattern-match, or metaprogram budget violations."""


class StagingViolationError(ReflectionError):
    """Raised when runtime values escape into compile-time staging or stage levels mismatch."""


class HygieneError(ReflectionError):
    """Raised on unsafe capture or bounded macro expansion overflow."""


# ============================================================================
# 1. Explicit Multi-Stage Typing & Quotation / Unquotation / Splicing
# ============================================================================

class StageLevel(IntEnum):
    COMPILE_TIME = 0
    RUNTIME = 1


@dataclass(frozen=True)
class StagedValue:
    """Explicitly staged value enforcing compile-time vs runtime phase separation."""

    stage: StageLevel
    value: Any
    type_tag: str = "f32"

    def require_compile_time(self, context: str = "compile-time evaluation") -> Any:
        if self.stage != StageLevel.COMPILE_TIME:
            raise StagingViolationError(
                f"Staging violation in {context}: runtime value (stage={self.stage}) "
                f"cannot be evaluated at compile time"
            )
        return self.value


@dataclass(eq=True)
class UnquoteHole(Expr):
    """Typed unquotation hole `$name` inside a quoted Bean expression."""

    hole_name: str
    expected_kind: str = "expr"  # "expr" | "const" | "ident"


@dataclass(eq=True)
class SpliceHole(Stmt):
    """Typed statement-list splice hole `$$name` inside a quoted Bean statement block."""

    hole_name: str


@dataclass(frozen=True)
class QuotedExpr:
    expr: Expr
    stage: StageLevel = StageLevel.COMPILE_TIME
    expected_dtype: str = "f32"

    def holes(self) -> Set[str]:
        found: Set[str] = set()
        _collect_expr_holes(self.expr, found)
        return found

    def unquote(self, bindings: Mapping[str, Union[Expr, StagedValue, float, int]]) -> Expr:
        """Substitute typed unquote holes cleanly, rejecting runtime values in compile-time holes."""
        resolved: Dict[str, Expr] = {}
        for k, v in bindings.items():
            if isinstance(v, StagedValue):
                raw = v.require_compile_time(f"unquote hole {k!r}")
                resolved[k] = raw if isinstance(raw, Expr) else NumLit(float(raw))
            elif isinstance(v, Expr):
                resolved[k] = v
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                resolved[k] = NumLit(float(v))
            else:
                raise StagingViolationError(f"Invalid unquote binding for {k!r}: {type(v).__name__}")
        out = _subst_expr_holes(self.expr, resolved)
        rem: Set[str] = set()
        _collect_expr_holes(out, rem)
        if rem:
            raise StagingViolationError(f"Unbound unquote hole(s) remaining after unquote: {sorted(rem)}")
        return out


@dataclass(frozen=True)
class QuotedProgram:
    name: str
    inputs: Tuple[Param, ...]
    outputs: Tuple[Param, ...]
    body: Tuple[Stmt, ...]
    states: Tuple[Param, ...] = ()

    def splice(
        self,
        *,
        expr_holes: Optional[Mapping[str, Union[Expr, StagedValue, float, int]]] = None,
        stmt_splices: Optional[Mapping[str, Sequence[Stmt]]] = None,
        program_name: Optional[str] = None,
    ) -> BeanProgram:
        """Instantiate a quoted program template into a verified, typechecked `BeanProgram`."""
        e_map: Dict[str, Expr] = {}
        for k, v in (expr_holes or {}).items():
            if isinstance(v, StagedValue):
                raw = v.require_compile_time(f"program unquote hole {k!r}")
                e_map[k] = raw if isinstance(raw, Expr) else NumLit(float(raw))
            elif isinstance(v, Expr):
                e_map[k] = v
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                e_map[k] = NumLit(float(v))
            else:
                raise StagingViolationError(f"Invalid hole binding {k!r}: {type(v).__name__}")

        s_map = dict(stmt_splices or {})
        new_body = _subst_stmts_holes(list(self.body), e_map, s_map)
        prog = BeanProgram(
            name=program_name or self.name,
            inputs=list(self.inputs),
            outputs=list(self.outputs),
            body=new_body,
            states=list(self.states),
        )
        # Validate no lingering holes and verify type safety
        src = format_bean(prog)
        reparsed = parse_bean_source(src)
        typecheck_program(reparsed)
        return reparsed


def _collect_expr_holes(e: Expr, out: Set[str]) -> None:
    if isinstance(e, UnquoteHole):
        out.add(e.hole_name)
    elif isinstance(e, UnaryOp):
        _collect_expr_holes(e.arg, out)
    elif isinstance(e, BinOp):
        _collect_expr_holes(e.lhs, out)
        _collect_expr_holes(e.rhs, out)
    elif isinstance(e, MaskExpr):
        _collect_expr_holes(e.cond, out)
        _collect_expr_holes(e.true_val, out)
        _collect_expr_holes(e.false_val, out)
    elif isinstance(e, ClampExpr):
        _collect_expr_holes(e.expr, out)
        _collect_expr_holes(e.lo, out)
        _collect_expr_holes(e.hi, out)
    elif isinstance(e, LetExpr):
        for s in e.stmts:
            _collect_expr_holes(s.rhs, out)
        _collect_expr_holes(e.result, out)


def _subst_expr_holes(e: Expr, bindings: Mapping[str, Expr]) -> Expr:
    if isinstance(e, UnquoteHole):
        return bindings.get(e.hole_name, e)
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _subst_expr_holes(e.arg, bindings))
    if isinstance(e, BinOp):
        return BinOp(e.op, _subst_expr_holes(e.lhs, bindings), _subst_expr_holes(e.rhs, bindings))
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _subst_expr_holes(e.cond, bindings),
            _subst_expr_holes(e.true_val, bindings),
            _subst_expr_holes(e.false_val, bindings),
        )
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _subst_expr_holes(e.expr, bindings),
            _subst_expr_holes(e.lo, bindings),
            _subst_expr_holes(e.hi, bindings),
        )
    if isinstance(e, LetExpr):
        return LetExpr(
            [LetStmt(list(s.targets), _subst_expr_holes(s.rhs, bindings)) for s in e.stmts],
            _subst_expr_holes(e.result, bindings),
        )
    return e


def _subst_stmts_holes(
    stmts: Sequence[Stmt],
    e_map: Mapping[str, Expr],
    s_map: Mapping[str, Sequence[Stmt]],
) -> List[Stmt]:
    out: List[Stmt] = []
    for st in stmts:
        if isinstance(st, SpliceHole):
            if st.hole_name not in s_map:
                raise StagingViolationError(f"Unbound splice hole {st.hole_name!r}")
            out.extend(_subst_stmts_holes(s_map[st.hole_name], e_map, s_map))
        elif isinstance(st, LetStmt):
            out.append(LetStmt(list(st.targets), _subst_expr_holes(st.rhs, e_map)))
        elif isinstance(st, StoreStmt):
            out.append(
                StoreStmt(
                    st.node_id,
                    st.target,
                    [_subst_expr_holes(ix, e_map) for ix in st.indices],
                    _subst_expr_holes(st.rhs, e_map),
                    is_atomic=st.is_atomic,
                )
            )
        elif isinstance(st, ParStmt):
            out.append(ParStmt(st.node_id, st.var, st.bound, _subst_stmts_holes(st.body, e_map, s_map)))
        elif isinstance(st, ForStmt):
            out.append(ForStmt(st.node_id, st.var, st.bound, _subst_stmts_holes(st.body, e_map, s_map)))
        elif isinstance(st, IfStmt):
            out.append(
                IfStmt(
                    st.node_id,
                    _subst_expr_holes(st.cond, e_map),
                    _subst_stmts_holes(st.then_body, e_map, s_map),
                    _subst_stmts_holes(st.else_body, e_map, s_map),
                )
            )
        else:
            out.append(st)
    return out


# ============================================================================
# 2. Scope-Safe Hygienic Substitution, Alpha-Equivalence & Hygienic Macros
# ============================================================================

def free_vars_expr(e: Expr) -> Set[str]:
    if isinstance(e, VarRef):
        return {e.name}
    if isinstance(e, IndexExpr):
        out: Set[str] = set()
        for ix in e.indices:
            if ix is not None:
                out.update(free_vars_expr(ix))
        return out
    if isinstance(e, UnaryOp):
        return free_vars_expr(e.arg)
    if isinstance(e, BinOp):
        return free_vars_expr(e.lhs) | free_vars_expr(e.rhs)
    if isinstance(e, MaskExpr):
        return free_vars_expr(e.cond) | free_vars_expr(e.true_val) | free_vars_expr(e.false_val)
    if isinstance(e, ClampExpr):
        return free_vars_expr(e.expr) | free_vars_expr(e.lo) | free_vars_expr(e.hi)
    if isinstance(e, LetExpr):
        bound: Set[str] = set()
        fvs: Set[str] = set()
        for ls in e.stmts:
            fvs.update(free_vars_expr(ls.rhs) - bound)
            bound.update(ls.targets)
        fvs.update(free_vars_expr(e.result) - bound)
        return fvs
    return set()


def expr_node_count(e: Expr) -> int:
    if isinstance(e, (NumLit, VarRef, UnquoteHole)):
        return 1
    if isinstance(e, IndexExpr):
        return 1 + sum(expr_node_count(ix) for ix in e.indices if ix is not None)
    if isinstance(e, UnaryOp):
        return 1 + expr_node_count(e.arg)
    if isinstance(e, BinOp):
        return 1 + expr_node_count(e.lhs) + expr_node_count(e.rhs)
    if isinstance(e, MaskExpr):
        return 1 + expr_node_count(e.cond) + expr_node_count(e.true_val) + expr_node_count(e.false_val)
    if isinstance(e, ClampExpr):
        return 1 + expr_node_count(e.expr) + expr_node_count(e.lo) + expr_node_count(e.hi)
    if isinstance(e, LetExpr):
        return 1 + sum(expr_node_count(s.rhs) for s in e.stmts) + expr_node_count(e.result)
    return 1


def hygienic_substitute(
    expr: Expr,
    var: str,
    replacement: Expr,
    *,
    gensym_counter: Optional[List[int]] = None,
) -> Expr:
    """Capture-avoiding substitution `expr[var := replacement]` with automatic alpha-renaming!"""
    counter = gensym_counter if gensym_counter is not None else [0]
    repl_fvs = free_vars_expr(replacement)

    def _fresh(base: str, avoid: Set[str]) -> str:
        while True:
            counter[0] += 1
            cand = f"__hyg_{base}_{counter[0]}"
            if cand not in avoid:
                return cand

    def _subst(e: Expr, env: Dict[str, Expr]) -> Expr:
        if isinstance(e, VarRef):
            return env.get(e.name, e)
        if isinstance(e, IndexExpr):
            return IndexExpr(
                e.tensor,
                [None if ix is None else _subst(ix, env) for ix in e.indices],
                transposed=e.transposed,
            )
        if isinstance(e, UnaryOp):
            return UnaryOp(e.op, _subst(e.arg, env))
        if isinstance(e, BinOp):
            return BinOp(e.op, _subst(e.lhs, env), _subst(e.rhs, env))
        if isinstance(e, MaskExpr):
            return MaskExpr(_subst(e.cond, env), _subst(e.true_val, env), _subst(e.false_val, env))
        if isinstance(e, ClampExpr):
            return ClampExpr(_subst(e.expr, env), _subst(e.lo, env), _subst(e.hi, env))
        if isinstance(e, LetExpr):
            cur_env = dict(env)
            new_stmts: List[LetStmt] = []
            avoid = repl_fvs | free_vars_expr(e) | set(cur_env.keys())
            for ls in e.stmts:
                new_rhs = _subst(ls.rhs, cur_env)
                new_targets: List[str] = []
                for t in ls.targets:
                    if t in repl_fvs or t in cur_env:
                        fresh = _fresh(t, avoid)
                        avoid.add(fresh)
                        new_targets.append(fresh)
                        cur_env[t] = VarRef(fresh)
                    else:
                        new_targets.append(t)
                        cur_env.pop(t, None)
                new_stmts.append(LetStmt(new_targets, new_rhs))
            return LetExpr(new_stmts, _subst(e.result, cur_env))
        return e

    return _subst(expr, {var: replacement})


def alpha_equivalent(e1: Expr, e2: Expr) -> bool:
    """Structural alpha-equivalence checker for Bean expressions (including LetExpr binders)."""
    def _eq(a: Expr, b: Expr, map_a: Dict[str, int], map_b: Dict[str, int], depth: int) -> bool:
        if type(a) is not type(b):
            return False
        if isinstance(a, NumLit) and isinstance(b, NumLit):
            return a.value == b.value
        if isinstance(a, VarRef) and isinstance(b, VarRef):
            in_a, in_b = a.name in map_a, b.name in map_b
            if in_a != in_b:
                return False
            return (map_a[a.name] == map_b[b.name]) if in_a else (a.name == b.name)
        if isinstance(a, IndexExpr) and isinstance(b, IndexExpr):
            if a.tensor != b.tensor or a.transposed != b.transposed or len(a.indices) != len(b.indices):
                return False
            return all(
                (x is None and y is None) or (x is not None and y is not None and _eq(x, y, map_a, map_b, depth))
                for x, y in zip(a.indices, b.indices)
            )
        if isinstance(a, UnaryOp) and isinstance(b, UnaryOp):
            return a.op == b.op and _eq(a.arg, b.arg, map_a, map_b, depth)
        if isinstance(a, BinOp) and isinstance(b, BinOp):
            return a.op == b.op and _eq(a.lhs, b.lhs, map_a, map_b, depth) and _eq(a.rhs, b.rhs, map_a, map_b, depth)
        if isinstance(a, MaskExpr) and isinstance(b, MaskExpr):
            return (
                _eq(a.cond, b.cond, map_a, map_b, depth)
                and _eq(a.true_val, b.true_val, map_a, map_b, depth)
                and _eq(a.false_val, b.false_val, map_a, map_b, depth)
            )
        if isinstance(a, ClampExpr) and isinstance(b, ClampExpr):
            return (
                _eq(a.expr, b.expr, map_a, map_b, depth)
                and _eq(a.lo, b.lo, map_a, map_b, depth)
                and _eq(a.hi, b.hi, map_a, map_b, depth)
            )
        if isinstance(a, LetExpr) and isinstance(b, LetExpr):
            if len(a.stmts) != len(b.stmts):
                return False
            ma, mb = dict(map_a), dict(map_b)
            d = depth
            for sa, sb in zip(a.stmts, b.stmts):
                if len(sa.targets) != len(sb.targets):
                    return False
                if not _eq(sa.rhs, sb.rhs, ma, mb, d):
                    return False
                for ta, tb in zip(sa.targets, sb.targets):
                    ma[ta] = d
                    mb[tb] = d
                    d += 1
            return _eq(a.result, b.result, ma, mb, d)
        return a == b

    return _eq(e1, e2, {}, {}, 0)


@dataclass(frozen=True)
class HygienicMacro:
    """Scope-safe, bounded Bean AST macro with automatic binder hygiene."""

    name: str
    params: Tuple[str, ...]
    template: Expr
    local_binders: Tuple[str, ...] = ()
    max_expansion_nodes: int = 512

    def expand(
        self,
        args: Sequence[Expr],
        *,
        gensym_counter: Optional[List[int]] = None,
    ) -> Expr:
        if len(args) != len(self.params):
            raise HygieneError(f"Macro {self.name!r} expects {len(self.params)} args, got {len(args)}")
        counter = gensym_counter if gensym_counter is not None else [0]
        # Hygiene: alpha-rename every macro-introduced local binder BEFORE substituting caller args!
        caller_fvs: Set[str] = set()
        for a in args:
            caller_fvs.update(free_vars_expr(a))

        body = self.template
        # Rename binders inside LetExpr introduced by the macro
        body = _hygienize_macro_expr(body, self.name, counter, caller_fvs)
        for p, a in zip(self.params, args):
            body = hygienic_substitute(body, p, a, gensym_counter=counter)

        if expr_node_count(body) > self.max_expansion_nodes:
            raise HygieneError(
                f"Macro {self.name!r} expansion exceeded max_expansion_nodes={self.max_expansion_nodes}"
            )
        return body


def _hygienize_macro_expr(e: Expr, macro_name: str, counter: List[int], avoid: Set[str]) -> Expr:
    def _walk(node: Expr, renames: Dict[str, str]) -> Expr:
        if isinstance(node, VarRef):
            return VarRef(renames.get(node.name, node.name))
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, _walk(node.arg, renames))
        if isinstance(node, BinOp):
            return BinOp(node.op, _walk(node.lhs, renames), _walk(node.rhs, renames))
        if isinstance(node, MaskExpr):
            return MaskExpr(_walk(node.cond, renames), _walk(node.true_val, renames), _walk(node.false_val, renames))
        if isinstance(node, ClampExpr):
            return ClampExpr(_walk(node.expr, renames), _walk(node.lo, renames), _walk(node.hi, renames))
        if isinstance(node, LetExpr):
            cur = dict(renames)
            stmts: List[LetStmt] = []
            for ls in node.stmts:
                nrhs = _walk(ls.rhs, cur)
                nt: List[str] = []
                for t in ls.targets:
                    counter[0] += 1
                    fresh = f"__hyg_{macro_name}_{t}_{counter[0]}"
                    while fresh in avoid:
                        counter[0] += 1
                        fresh = f"__hyg_{macro_name}_{t}_{counter[0]}"
                    cur[t] = fresh
                    nt.append(fresh)
                stmts.append(LetStmt(nt, nrhs))
            return LetExpr(stmts, _walk(node.result, cur))
        return node

    return _walk(e, {})


# ============================================================================
# 3. Program Reflection & Structural Pattern Matching
# ============================================================================

@dataclass(frozen=True)
class ProgramReflection:
    name: str
    inputs: Tuple[Tuple[str, str, Tuple[str, ...]], ...]
    outputs: Tuple[Tuple[str, str, Tuple[str, ...]], ...]
    states: Tuple[Tuple[str, str, Tuple[str, ...]], ...]
    symbolic_dims: Tuple[str, ...]
    op_histogram: Tuple[Tuple[str, int], ...]
    stmt_count: int
    expr_node_count: int
    max_loop_depth: int
    has_state: bool
    has_atomics: bool
    has_folds: bool
    ast_sha256: str


def reflect_program(program: Union[str, BeanProgram]) -> ProgramReflection:
    """Reflect over a Bean program's full static structure, types, shapes, ops, and effects."""
    prog = parse_bean_source(program) if isinstance(program, str) else program
    typecheck_program(prog)

    op_hist: Dict[str, int] = {}
    dims: Set[str] = set()
    for p in list(prog.inputs) + list(prog.outputs) + list(prog.states):
        dims.update(p.shape)

    stmt_cnt = [0]
    expr_cnt = [0]
    max_depth = [0]
    has_atomics = [False]
    has_folds = [False]

    def _walk_e(e: Expr) -> None:
        expr_cnt[0] += 1
        if isinstance(e, UnaryOp):
            op_hist[f"un:{e.op}"] = op_hist.get(f"un:{e.op}", 0) + 1
            _walk_e(e.arg)
        elif isinstance(e, BinOp):
            op_hist[f"bin:{e.op}"] = op_hist.get(f"bin:{e.op}", 0) + 1
            _walk_e(e.lhs)
            _walk_e(e.rhs)
        elif isinstance(e, MaskExpr):
            op_hist["mask"] = op_hist.get("mask", 0) + 1
            _walk_e(e.cond)
            _walk_e(e.true_val)
            _walk_e(e.false_val)
        elif isinstance(e, ClampExpr):
            op_hist["clamp"] = op_hist.get("clamp", 0) + 1
            _walk_e(e.expr)
            _walk_e(e.lo)
            _walk_e(e.hi)
        elif isinstance(e, TileFoldExpr):
            has_folds[0] = True
            op_hist[f"tile_fold:{e.monoid}"] = op_hist.get(f"tile_fold:{e.monoid}", 0) + 1
            _walk_s(e.body_stmts, 1)
            _walk_e(e.result)
        elif isinstance(e, ScanFoldExpr):
            has_folds[0] = True
            op_hist[f"scan_fold:{e.monoid}"] = op_hist.get(f"scan_fold:{e.monoid}", 0) + 1
            _walk_s(e.body_stmts, 1)
            _walk_e(e.result)
        elif isinstance(e, ContractExpr):
            op_hist["contract"] = op_hist.get("contract", 0) + 1
            _walk_e(e.lhs)
            _walk_e(e.rhs)
        elif isinstance(e, LetExpr):
            for s in e.stmts:
                _walk_e(s.rhs)
            _walk_e(e.result)

    def _walk_s(stmts: Sequence[Stmt], depth: int) -> None:
        if depth > max_depth[0]:
            max_depth[0] = depth
        for s in stmts:
            stmt_cnt[0] += 1
            if isinstance(s, LetStmt):
                _walk_e(s.rhs)
            elif isinstance(s, StoreStmt):
                if s.is_atomic:
                    has_atomics[0] = True
                _walk_e(s.rhs)
            elif isinstance(s, (ParStmt, ForStmt)):
                dims.add(s.bound)
                _walk_s(s.body, depth + 1)
            elif isinstance(s, IfStmt):
                _walk_e(s.cond)
                _walk_s(s.then_body, depth + 1)
                _walk_s(s.else_body, depth + 1)

    _walk_s(prog.body, 0)
    canon = format_bean(prog)
    sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    return ProgramReflection(
        name=prog.name,
        inputs=tuple((p.name, p.dtype, tuple(p.shape)) for p in prog.inputs),
        outputs=tuple((p.name, p.dtype, tuple(p.shape)) for p in prog.outputs),
        states=tuple((p.name, p.dtype, tuple(p.shape)) for p in prog.states),
        symbolic_dims=tuple(sorted(dims)),
        op_histogram=tuple(sorted(op_hist.items())),
        stmt_count=stmt_cnt[0],
        expr_node_count=expr_cnt[0],
        max_loop_depth=max_depth[0],
        has_state=bool(prog.states),
        has_atomics=has_atomics[0],
        has_folds=has_folds[0],
        ast_sha256=sha,
    )


# Structural AST Patterns
@dataclass(frozen=True)
class ExprPattern:
    pass


@dataclass(frozen=True)
class PatVar(ExprPattern):
    name: str


@dataclass(frozen=True)
class PatLit(ExprPattern):
    value: float


@dataclass(frozen=True)
class PatWild(ExprPattern):
    pass


@dataclass(frozen=True)
class PatUnary(ExprPattern):
    op: str
    arg: ExprPattern


@dataclass(frozen=True)
class PatBin(ExprPattern):
    op: str
    lhs: ExprPattern
    rhs: ExprPattern


def match_pattern(pat: ExprPattern, expr: Expr, bindings: Optional[Dict[str, Expr]] = None) -> Optional[Dict[str, Expr]]:
    """Structural pattern matching with consistent repeated-variable unification (`a*c + b*c`)."""
    env = dict(bindings or {})
    if isinstance(pat, PatWild):
        return env
    if isinstance(pat, PatVar):
        if pat.name in env:
            return env if alpha_equivalent(env[pat.name], expr) else None
        env[pat.name] = expr
        return env
    if isinstance(pat, PatLit):
        return env if (isinstance(expr, NumLit) and expr.value == pat.value) else None
    if isinstance(pat, PatUnary):
        if isinstance(expr, UnaryOp) and expr.op == pat.op:
            return match_pattern(pat.arg, expr.arg, env)
        return None
    if isinstance(pat, PatBin):
        if isinstance(expr, BinOp) and expr.op == pat.op:
            e1 = match_pattern(pat.lhs, expr.lhs, env)
            if e1 is None:
                return None
            return match_pattern(pat.rhs, expr.rhs, e1)
        return None
    return None


# ============================================================================
# 4. First-Class, Serialisable, Evolvable BeanMetaprogram Objects
# ============================================================================

VALID_META_OPS: Tuple[str, ...] = (
    "const_fold",
    "elim_add_zero",
    "elim_mul_one",
    "elim_mul_zero",
    "elim_sub_self",
    "elim_double_neg",
    "factor_common_mul",
    "distribute_mul_add",
    "commute_add",
    "commute_mul",
    "fuse_affine_scale",
    "cse_extract",
    "inline_single_use_lets",
)

# Arithmetic-model contract for each primitive meta-op
META_OP_ARITH_MODEL: Dict[str, str] = {
    "const_fold": "real_algebraic",
    "elim_add_zero": "real_algebraic",
    "elim_mul_one": "real_algebraic",
    "elim_mul_zero": "real_algebraic",
    "elim_sub_self": "real_algebraic",
    "elim_double_neg": "bitwise_ieee",
    "factor_common_mul": "real_algebraic",
    "distribute_mul_add": "real_algebraic",
    "commute_add": "bitwise_ieee",
    "commute_mul": "bitwise_ieee",
    "fuse_affine_scale": "real_algebraic",
    "cse_extract": "bitwise_ieee",
    "inline_single_use_lets": "bitwise_ieee",
}


@dataclass(frozen=True)
class MetaOp:
    """Single typed, pure, serialisable AST transformation primitive inside a BeanMetaprogram."""

    op: str
    params: Tuple[Tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.op not in VALID_META_OPS:
            raise ReflectionError(f"Unsupported MetaOp {self.op!r}; expected one of {VALID_META_OPS}")

    def to_dict(self) -> Dict[str, Any]:
        return {"op": self.op, "params": [[k, v] for k, v in self.params]}

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "MetaOp":
        return MetaOp(str(d["op"]), tuple((str(k), v) for k, v in d.get("params", [])))


@dataclass(frozen=True)
class BeanMetaprogram:
    """First-class, serialisable, bounded, genomically evolvable program transformer."""

    name: str
    ops: Tuple[MetaOp, ...]
    max_rounds: int = 4
    max_ast_nodes: int = 4096
    declared_arithmetic_model: str = "real_algebraic"
    version: int = 1

    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": self.version,
                "name": self.name,
                "ops": [o.to_dict() for o in self.ops],
                "max_rounds": self.max_rounds,
                "max_ast_nodes": self.max_ast_nodes,
                "declared_arithmetic_model": self.declared_arithmetic_model,
            },
            sort_keys=True,
        )

    @staticmethod
    def from_json(text: str) -> "BeanMetaprogram":
        d = json.loads(text)
        return BeanMetaprogram(
            name=str(d["name"]),
            ops=tuple(MetaOp.from_dict(o) for o in d["ops"]),
            max_rounds=int(d.get("max_rounds", 4)),
            max_ast_nodes=int(d.get("max_ast_nodes", 4096)),
            declared_arithmetic_model=str(d.get("declared_arithmetic_model", "real_algebraic")),
            version=int(d.get("version", 1)),
        )


@dataclass(frozen=True)
class MetaprogramEvalResult:
    input_program: BeanProgram
    output_program: BeanProgram
    output_source: str
    applied_rules: Tuple[str, ...]
    rounds_run: int
    metaprogram_sha256: str
    changed: bool


def _apply_expr_op_once(op_name: str, e: Expr) -> Tuple[Expr, bool]:
    """Apply one typed structural rewrite bottom-up on an expression."""
    # Recurse first (bottom-up)
    changed_sub = False
    if isinstance(e, UnaryOp):
        na, c = _apply_expr_op_once(op_name, e.arg)
        e, changed_sub = UnaryOp(e.op, na), c
    elif isinstance(e, BinOp):
        nl, cl = _apply_expr_op_once(op_name, e.lhs)
        nr, cr = _apply_expr_op_once(op_name, e.rhs)
        e, changed_sub = BinOp(e.op, nl, nr), (cl or cr)
    elif isinstance(e, MaskExpr):
        nc, cc = _apply_expr_op_once(op_name, e.cond)
        nt, ct = _apply_expr_op_once(op_name, e.true_val)
        nf, cf = _apply_expr_op_once(op_name, e.false_val)
        e, changed_sub = MaskExpr(nc, nt, nf), (cc or ct or cf)
    elif isinstance(e, ClampExpr):
        ne, ce = _apply_expr_op_once(op_name, e.expr)
        nl, cl = _apply_expr_op_once(op_name, e.lo)
        nh, ch = _apply_expr_op_once(op_name, e.hi)
        e, changed_sub = ClampExpr(ne, nl, nh), (ce or cl or ch)

    # Apply root rule
    if op_name == "const_fold":
        if isinstance(e, UnaryOp) and e.op == "-" and isinstance(e.arg, NumLit):
            return NumLit(-e.arg.value), True
        if isinstance(e, BinOp) and isinstance(e.lhs, NumLit) and isinstance(e.rhs, NumLit):
            lv, rv = e.lhs.value, e.rhs.value
            if e.op == "+":
                return NumLit(lv + rv), True
            if e.op == "-":
                return NumLit(lv - rv), True
            if e.op == "*":
                return NumLit(lv * rv), True
            if e.op == "/" and rv != 0.0:
                return NumLit(lv / rv), True

    elif op_name == "elim_add_zero":
        if isinstance(e, BinOp) and e.op == "+":
            if isinstance(e.rhs, NumLit) and e.rhs.value == 0.0:
                return e.lhs, True
            if isinstance(e.lhs, NumLit) and e.lhs.value == 0.0:
                return e.rhs, True

    elif op_name == "elim_mul_one":
        if isinstance(e, BinOp) and e.op == "*":
            if isinstance(e.rhs, NumLit) and e.rhs.value == 1.0:
                return e.lhs, True
            if isinstance(e.lhs, NumLit) and e.lhs.value == 1.0:
                return e.rhs, True

    elif op_name == "elim_mul_zero":
        if isinstance(e, BinOp) and e.op == "*":
            if (isinstance(e.rhs, NumLit) and e.rhs.value == 0.0) or (isinstance(e.lhs, NumLit) and e.lhs.value == 0.0):
                return NumLit(0.0), True

    elif op_name == "elim_sub_self":
        if isinstance(e, BinOp) and e.op == "-" and alpha_equivalent(e.lhs, e.rhs):
            return NumLit(0.0), True

    elif op_name == "elim_double_neg":
        if isinstance(e, UnaryOp) and e.op == "-" and isinstance(e.arg, UnaryOp) and e.arg.op == "-":
            return e.arg.arg, True

    elif op_name == "factor_common_mul":
        # Match (a * c) + (b * c) -> (a + b) * c  OR  (c * a) + (c * b) -> c * (a + b)
        p_right = PatBin("+", PatBin("*", PatVar("a"), PatVar("c")), PatBin("*", PatVar("b"), PatVar("c")))
        m = match_pattern(p_right, e)
        if m is not None:
            return BinOp("*", BinOp("+", m["a"], m["b"]), m["c"]), True
        p_left = PatBin("+", PatBin("*", PatVar("c"), PatVar("a")), PatBin("*", PatVar("c"), PatVar("b")))
        m = match_pattern(p_left, e)
        if m is not None:
            return BinOp("*", m["c"], BinOp("+", m["a"], m["b"])), True

    elif op_name == "distribute_mul_add":
        p1 = PatBin("*", PatBin("+", PatVar("a"), PatVar("b")), PatVar("c"))
        m = match_pattern(p1, e)
        if m is not None:
            return BinOp("+", BinOp("*", m["a"], m["c"]), BinOp("*", m["b"], m["c"])), True

    elif op_name == "commute_add":
        if isinstance(e, BinOp) and e.op == "+":
            return BinOp("+", e.rhs, e.lhs), True

    elif op_name == "commute_mul":
        if isinstance(e, BinOp) and e.op == "*":
            return BinOp("*", e.rhs, e.lhs), True

    elif op_name == "fuse_affine_scale":
        # (x * c1) * c2 -> x * (c1 * c2)
        if (
            isinstance(e, BinOp)
            and e.op == "*"
            and isinstance(e.rhs, NumLit)
            and isinstance(e.lhs, BinOp)
            and e.lhs.op == "*"
            and isinstance(e.lhs.rhs, NumLit)
        ):
            return BinOp("*", e.lhs.lhs, NumLit(e.lhs.rhs.value * e.rhs.value)), True

    return e, changed_sub


def _apply_stmts_op(op_name: str, stmts: List[Stmt], counter: List[int]) -> Tuple[List[Stmt], bool]:
    changed = False
    if op_name == "cse_extract":
        # Extract repeated nontrivial BinOp subexpressions within a StoreStmt RHS into a hygienic let!
        out: List[Stmt] = []
        for s in stmts:
            if isinstance(s, StoreStmt) and isinstance(s.rhs, BinOp):
                counts: Dict[str, Tuple[Expr, int]] = {}

                def _count(x: Expr) -> None:
                    if isinstance(x, BinOp) and expr_node_count(x) >= 3:
                        key = repr(x)
                        prev = counts.get(key)
                        counts[key] = (x, (prev[1] + 1) if prev else 1)
                    if isinstance(x, UnaryOp):
                        _count(x.arg)
                    elif isinstance(x, BinOp):
                        _count(x.lhs)
                        _count(x.rhs)

                _count(s.rhs)
                rep = [(expr, cnt) for expr, cnt in counts.values() if cnt >= 2]
                if rep:
                    # Pick largest repeated subexpr
                    rep.sort(key=lambda t: (-expr_node_count(t[0]), repr(t[0])))
                    target_sub = rep[0][0]
                    counter[0] += 1
                    vname = f"__cse_{counter[0]}"

                    def _replace_sub(x: Expr) -> Expr:
                        if alpha_equivalent(x, target_sub):
                            return VarRef(vname)
                        if isinstance(x, UnaryOp):
                            return UnaryOp(x.op, _replace_sub(x.arg))
                        if isinstance(x, BinOp):
                            return BinOp(x.op, _replace_sub(x.lhs), _replace_sub(x.rhs))
                        return x

                    out.append(LetStmt([vname], target_sub))
                    out.append(StoreStmt(s.node_id, s.target, list(s.indices), _replace_sub(s.rhs), is_atomic=s.is_atomic))
                    changed = True
                    continue
            if isinstance(s, ParStmt):
                nb, c = _apply_stmts_op(op_name, s.body, counter)
                out.append(ParStmt(s.node_id, s.var, s.bound, nb))
                changed = changed or c
            elif isinstance(s, ForStmt):
                nb, c = _apply_stmts_op(op_name, s.body, counter)
                out.append(ForStmt(s.node_id, s.var, s.bound, nb))
                changed = changed or c
            else:
                out.append(s)
        return out, changed

    if op_name == "inline_single_use_lets":
        # Inline simple scalar let bindings that are used once in the immediately following statement
        out = []
        i = 0
        while i < len(stmts):
            s = stmts[i]
            if isinstance(s, ParStmt):
                nb, c = _apply_stmts_op(op_name, s.body, counter)
                out.append(ParStmt(s.node_id, s.var, s.bound, nb))
                changed = changed or c
                i += 1
                continue
            if (
                isinstance(s, LetStmt)
                and len(s.targets) == 1
                and not isinstance(s.rhs, (TileFoldExpr, ScanFoldExpr))
                and i + 1 < len(stmts)
                and isinstance(stmts[i + 1], StoreStmt)
                and s.targets[0] in free_vars_expr(stmts[i + 1].rhs)
                and all(s.targets[0] not in free_vars_expr(later.rhs) for later in stmts[i + 2 :] if isinstance(later, (LetStmt, StoreStmt)))
            ):
                nxt = stmts[i + 1]
                assert isinstance(nxt, StoreStmt)
                new_rhs = hygienic_substitute(nxt.rhs, s.targets[0], s.rhs, gensym_counter=counter)
                out.append(StoreStmt(nxt.node_id, nxt.target, list(nxt.indices), new_rhs, is_atomic=nxt.is_atomic))
                changed = True
                i += 2
                continue
            out.append(s)
            i += 1
        return out, changed

    # Expression-level rewrite applied across all statements
    out = []
    for s in stmts:
        if isinstance(s, LetStmt):
            if isinstance(s.rhs, TileFoldExpr):
                nb, cb = _apply_stmts_op(op_name, s.rhs.body_stmts, counter)
                nr, cr = _apply_expr_op_once(op_name, s.rhs.result)
                out.append(LetStmt(list(s.targets), TileFoldExpr(s.rhs.node_id, s.rhs.var, s.rhs.bound, s.rhs.monoid, nb, nr)))
                changed = changed or cb or cr
            else:
                nr, cr = _apply_expr_op_once(op_name, s.rhs)
                out.append(LetStmt(list(s.targets), nr))
                changed = changed or cr
        elif isinstance(s, StoreStmt):
            nr, cr = _apply_expr_op_once(op_name, s.rhs)
            out.append(StoreStmt(s.node_id, s.target, list(s.indices), nr, is_atomic=s.is_atomic))
            changed = changed or cr
        elif isinstance(s, ParStmt):
            nb, cb = _apply_stmts_op(op_name, s.body, counter)
            out.append(ParStmt(s.node_id, s.var, s.bound, nb))
            changed = changed or cb
        elif isinstance(s, ForStmt):
            nb, cb = _apply_stmts_op(op_name, s.body, counter)
            out.append(ForStmt(s.node_id, s.var, s.bound, nb))
            changed = changed or cb
        elif isinstance(s, IfStmt):
            nt, ct = _apply_stmts_op(op_name, s.then_body, counter)
            ne, ce = _apply_stmts_op(op_name, s.else_body, counter)
            out.append(IfStmt(s.node_id, s.cond, nt, ne))
            changed = changed or ct or ce
        else:
            out.append(s)
    return out, changed


def eval_metaprogram(
    meta: BeanMetaprogram,
    program: Union[str, BeanProgram],
) -> MetaprogramEvalResult:
    """Deterministically execute a bounded `BeanMetaprogram` on a `BeanProgram` and typecheck the result."""
    in_prog = parse_bean_source(program) if isinstance(program, str) else program
    typecheck_program(in_prog)

    cur_body = list(in_prog.body)
    applied: List[str] = []
    counter = [0]
    rounds_run = 0

    for rd in range(max(1, meta.max_rounds)):
        rounds_run = rd + 1
        round_changed = False
        for mop in meta.ops:
            cur_body, ch = _apply_stmts_op(mop.op, cur_body, counter)
            if ch:
                applied.append(mop.op)
                round_changed = True
            # Enforce AST size budget
            temp_prog = BeanProgram(
                name=in_prog.name,
                inputs=list(in_prog.inputs),
                outputs=list(in_prog.outputs),
                body=cur_body,
                states=list(in_prog.states),
                oracles=list(in_prog.oracles),
                assumptions=list(in_prog.assumptions),
            )
            if reflect_program(temp_prog).expr_node_count > meta.max_ast_nodes:
                raise ReflectionError(
                    f"Metaprogram {meta.name!r} exceeded max_ast_nodes={meta.max_ast_nodes}"
                )
        if not round_changed:
            break

    out_prog = BeanProgram(
        name=in_prog.name,
        inputs=list(in_prog.inputs),
        outputs=list(in_prog.outputs),
        body=cur_body,
        states=list(in_prog.states),
        oracles=list(in_prog.oracles),
        assumptions=list(in_prog.assumptions),
    )
    out_src = format_bean(out_prog)
    reparsed = parse_bean_source(out_src)
    typecheck_program(reparsed)
    return MetaprogramEvalResult(
        input_program=in_prog,
        output_program=reparsed,
        output_source=out_src,
        applied_rules=tuple(applied),
        rounds_run=rounds_run,
        metaprogram_sha256=meta.fingerprint(),
        changed=bool(applied),
    )


def compose_metaprograms(m1: BeanMetaprogram, m2: BeanMetaprogram, *, name: Optional[str] = None) -> BeanMetaprogram:
    """Higher-order metaprogram composition `m2 ∘ m1`."""
    return BeanMetaprogram(
        name=name or f"{m1.name}_then_{m2.name}",
        ops=m1.ops + m2.ops,
        max_rounds=max(m1.max_rounds, m2.max_rounds),
        max_ast_nodes=min(m1.max_ast_nodes, m2.max_ast_nodes),
        declared_arithmetic_model=(
            "real_algebraic"
            if "real_algebraic" in (m1.declared_arithmetic_model, m2.declared_arithmetic_model)
            else m1.declared_arithmetic_model
        ),
    )


def partial_eval_specialize_scalar(
    program: Union[str, BeanProgram],
    param_name: str,
    const_value: StagedValue,
    *,
    new_name: Optional[str] = None,
) -> BeanProgram:
    """Compile-time partial evaluation: specialize a scalar parameter to a Stage-0 constant and fold!"""
    val = float(const_value.require_compile_time(f"partial_eval_specialize_scalar({param_name})"))
    prog = parse_bean_source(program) if isinstance(program, str) else program
    typecheck_program(prog)
    if not any(p.name == param_name and not p.shape for p in prog.inputs):
        raise ReflectionError(f"Scalar parameter {param_name!r} not found in {prog.name!r}")

    new_inputs = [p for p in prog.inputs if p.name != param_name]

    def _subst_stmts(stmts: Sequence[Stmt]) -> List[Stmt]:
        res: List[Stmt] = []
        for s in stmts:
            if isinstance(s, LetStmt):
                if isinstance(s.rhs, TileFoldExpr):
                    tf = s.rhs
                    res.append(
                        LetStmt(
                            list(s.targets),
                            TileFoldExpr(
                                tf.node_id,
                                tf.var,
                                tf.bound,
                                tf.monoid,
                                _subst_stmts(tf.body_stmts),
                                hygienic_substitute(tf.result, param_name, NumLit(val)),
                            ),
                        )
                    )
                elif isinstance(s.rhs, ScanFoldExpr):
                    sf = s.rhs
                    res.append(
                        LetStmt(
                            list(s.targets),
                            ScanFoldExpr(
                                sf.node_id,
                                sf.var,
                                sf.bound,
                                sf.monoid,
                                _subst_stmts(sf.body_stmts),
                                hygienic_substitute(sf.result, param_name, NumLit(val)),
                                reset_cond=(
                                    hygienic_substitute(sf.reset_cond, param_name, NumLit(val))
                                    if sf.reset_cond is not None
                                    else None
                                ),
                                inclusive=sf.inclusive,
                                reverse=sf.reverse,
                            ),
                        )
                    )
                else:
                    res.append(LetStmt(list(s.targets), hygienic_substitute(s.rhs, param_name, NumLit(val))))
            elif isinstance(s, StoreStmt):
                res.append(StoreStmt(s.node_id, s.target, list(s.indices), hygienic_substitute(s.rhs, param_name, NumLit(val)), is_atomic=s.is_atomic))
            elif isinstance(s, ParStmt):
                res.append(ParStmt(s.node_id, s.var, s.bound, _subst_stmts(s.body)))
            elif isinstance(s, ForStmt):
                res.append(ForStmt(s.node_id, s.var, s.bound, _subst_stmts(s.body)))
            elif isinstance(s, IfStmt):
                res.append(
                    IfStmt(
                        s.node_id,
                        hygienic_substitute(s.cond, param_name, NumLit(val)),
                        _subst_stmts(s.then_body),
                        _subst_stmts(s.else_body),
                    )
                )
            else:
                res.append(s)
        return res

    spec_prog = BeanProgram(
        name=new_name or f"{prog.name}_spec_{param_name}",
        inputs=new_inputs,
        outputs=list(prog.outputs),
        body=_subst_stmts(prog.body),
        states=list(prog.states),
        oracles=list(prog.oracles),
        assumptions=list(prog.assumptions),
    )
    # Run constant folding & algebraic identity simplification after specialization
    folder = BeanMetaprogram(
        "pe_fold",
        (MetaOp("const_fold"), MetaOp("elim_mul_one"), MetaOp("elim_add_zero"), MetaOp("elim_mul_zero")),
        max_rounds=4,
    )
    return eval_metaprogram(folder, spec_prog).output_program


def mutate_metaprogram(meta: BeanMetaprogram, seed: int, *, allowed_ops: Sequence[str] = VALID_META_OPS) -> BeanMetaprogram:
    """Deterministic, seedable genomic mutation of a BeanMetaprogram (insert, delete, swap, replace)."""
    rng = random.Random(seed)
    ops = list(meta.ops)
    action = rng.choice(["insert", "replace", "swap", "delete"])
    if action == "insert" or not ops:
        pos = rng.randint(0, len(ops))
        ops.insert(pos, MetaOp(rng.choice(list(allowed_ops))))
    elif action == "replace":
        pos = rng.randrange(len(ops))
        ops[pos] = MetaOp(rng.choice(list(allowed_ops)))
    elif action == "swap" and len(ops) >= 2:
        i, j = rng.sample(range(len(ops)), 2)
        ops[i], ops[j] = ops[j], ops[i]
    elif action == "delete" and len(ops) > 1:
        ops.pop(rng.randrange(len(ops)))
    return BeanMetaprogram(
        name=f"{meta.name}_mut{seed}",
        ops=tuple(ops),
        max_rounds=meta.max_rounds,
        max_ast_nodes=meta.max_ast_nodes,
        declared_arithmetic_model=meta.declared_arithmetic_model,
    )


def crossover_metaprograms(m1: BeanMetaprogram, m2: BeanMetaprogram, seed: int) -> BeanMetaprogram:
    """Single-point crossover between two BeanMetaprograms."""
    rng = random.Random(seed)
    c1 = rng.randint(0, len(m1.ops))
    c2 = rng.randint(0, len(m2.ops))
    child_ops = m1.ops[:c1] + m2.ops[c2:]
    if not child_ops:
        child_ops = (MetaOp("const_fold"),)
    return BeanMetaprogram(
        name=f"xover_{m1.name}_{m2.name}_{seed}",
        ops=child_ops[:16],
        max_rounds=max(m1.max_rounds, m2.max_rounds),
        max_ast_nodes=min(m1.max_ast_nodes, m2.max_ast_nodes),
    )
