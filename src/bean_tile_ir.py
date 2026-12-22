"""Shared Tile Program IR & Schedule Bridge for Bean Tile-Level Backends.

Pure-stdlib structural front-end IR consumed by tile-level code generators
(Triton today, plus future CuTe DSL / Pallas / Mosaic backends).

Design invariants:
  - ZERO third-party imports (pure Python stdlib + Bean `src/` modules only).
  - ZERO operator-name hardcoding: classification, operand layout analysis, and
    shared-operand equivalence groups are derived purely from typed AST structure.
  - Immutable (`@dataclass(frozen=True)`) IR structures so lowering passes are
    pure functions over `TileProgramIR`.
  - Bidirectional bridge between `ScheduleIR` (`bean_sched_ir.py`) and backend
    tile config dicts (`TritonSchedule` / CuTe / Pallas configs).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

from bean_ast import (
    AbsentExpr,
    BeanCompileError,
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
    OuterExpr,
    ParStmt,
    SafeIdxExpr,
    ScanFoldExpr,
    SortExpr,
    Stmt,
    StoreStmt,
    TileFoldExpr,
    TupleExpr,
    UnaryOp,
    VarRef,
)
from bean_sched_ir import (
    FusionAndOrderStrategy,
    InstructionStrategy,
    PipelineStrategy,
    ResidencyStrategy,
    ScheduleIR,
    TilingStrategy,
    VectorisationStrategy,
    WarpStrategy,
)
from bean_typecheck import ContractInfo, MonoidInfo, TypedProgram, parse_monoid_info


# ============================================================================
# 1. Core Immutable Tile Program IR Dataclasses
# ============================================================================

TileClassKind = Literal[
    "elementwise",
    "row_block",
    "gemm",
    "streaming_contract_fold",
    "attention",
]


@dataclass(frozen=True)
class ContractOperandLayout:
    """Structural layout descriptor for a single `ContractExpr`."""

    node_id: str
    lhs_tensor: str
    rhs_tensor: str
    lhs_dtype: str
    rhs_dtype: str
    layout: str                     # "NN" | "NT" | "TN" | "TT" | "other"
    lhs_k_axis: int
    rhs_k_axis: int
    lhs_free_axis: int
    rhs_free_axis: int
    batch_vars: Tuple[str, ...]
    m_var: Optional[str]
    n_var: Optional[str]
    k_dim: str
    lhs_key: str
    rhs_key: str


@dataclass(frozen=True)
class TileProgramIR:
    """Immutable tile-level front-end IR derived purely from a `TypedProgram`."""

    kind: TileClassKind
    typed_program: TypedProgram
    outer_pars: Tuple[ParStmt, ...]
    body_stmts: Tuple[Stmt, ...]
    folds: Tuple[Tuple[LetStmt, TileFoldExpr, MonoidInfo], ...]
    contracts: Tuple[ContractExpr, ...]
    contract_layouts: Tuple[ContractOperandLayout, ...]
    shared_lhs_groups: Tuple[Tuple[str, ...], ...]
    shared_rhs_groups: Tuple[Tuple[str, ...], ...]
    assumptions: Tuple[Any, ...] = ()


# ============================================================================
# 2. Pure Structural AST Introspection Helpers
# ============================================================================

def unwrap_perfect_pars(stmts: Sequence[Stmt]) -> Tuple[Tuple[ParStmt, ...], Tuple[Stmt, ...]]:
    """Unwrap nested single-statement `par` loops into `(outer_pars, inner_body)`."""
    pars: List[ParStmt] = []
    cur: Sequence[Stmt] = stmts
    while len(cur) == 1 and isinstance(cur[0], ParStmt):
        p = cur[0]
        pars.append(p)
        cur = p.body
    return tuple(pars), tuple(cur)


def find_folds_in_stmts(
    stmts: Sequence[Stmt],
    tp: TypedProgram,
) -> Tuple[Tuple[LetStmt, TileFoldExpr, MonoidInfo], ...]:
    """Return all top-level `let ... = tile_fold ...` bindings in `stmts` with `MonoidInfo`."""
    out: List[Tuple[LetStmt, TileFoldExpr, MonoidInfo]] = []
    for st in stmts:
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            minfo = tp.monoids.get(st.rhs.node_id) or parse_monoid_info(st.rhs.monoid)
            out.append((st, st.rhs, minfo))
    return tuple(out)


def find_contracts_in_expr(e: Expr) -> List[ContractExpr]:
    """Collect all `ContractExpr` nodes inside `e` in deterministic pre-order."""
    out: List[ContractExpr] = []
    if isinstance(e, ContractExpr):
        out.append(e)
    elif isinstance(e, BinOp):
        out.extend(find_contracts_in_expr(e.lhs))
        out.extend(find_contracts_in_expr(e.rhs))
    elif isinstance(e, UnaryOp):
        out.extend(find_contracts_in_expr(e.arg))
    elif isinstance(e, MaskExpr):
        out.extend(find_contracts_in_expr(e.cond))
        out.extend(find_contracts_in_expr(e.true_val))
        out.extend(find_contracts_in_expr(e.false_val))
    elif isinstance(e, ClampExpr):
        out.extend(find_contracts_in_expr(e.expr))
        out.extend(find_contracts_in_expr(e.lo))
        out.extend(find_contracts_in_expr(e.hi))
    elif isinstance(e, OuterExpr):
        out.extend(find_contracts_in_expr(e.lhs))
        out.extend(find_contracts_in_expr(e.rhs))
    elif isinstance(e, SortExpr):
        out.extend(find_contracts_in_expr(e.expr))
    elif isinstance(e, LetExpr):
        for st in e.stmts:
            out.extend(find_contracts_in_expr(st.rhs))
        out.extend(find_contracts_in_expr(e.result))
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            out.extend(find_contracts_in_expr(el))
    elif isinstance(e, TileFoldExpr):
        for st in e.body_stmts:
            out.extend(find_contracts_in_stmt(st))
        out.extend(find_contracts_in_expr(e.result))
    elif isinstance(e, ScanFoldExpr):
        if e.reset_cond is not None:
            out.extend(find_contracts_in_expr(e.reset_cond))
        for st in e.body_stmts:
            out.extend(find_contracts_in_stmt(st))
        out.extend(find_contracts_in_expr(e.result))
    return out


def find_contracts_in_stmt(st: Stmt) -> List[ContractExpr]:
    """Collect all `ContractExpr` nodes inside a single statement `st`."""
    if isinstance(st, (ParStmt, ForStmt)):
        out: List[ContractExpr] = []
        for s in st.body:
            out.extend(find_contracts_in_stmt(s))
        return out
    if isinstance(st, IfStmt):
        out = find_contracts_in_expr(st.cond)
        for s in st.then_body:
            out.extend(find_contracts_in_stmt(s))
        for s in st.else_body:
            out.extend(find_contracts_in_stmt(s))
        return out
    if isinstance(st, LetStmt):
        return find_contracts_in_expr(st.rhs)
    if isinstance(st, StoreStmt):
        return find_contracts_in_expr(st.rhs)
    return []


def find_contracts_in_stmts(stmts: Sequence[Stmt]) -> Tuple[ContractExpr, ...]:
    """Collect all `ContractExpr` nodes across `stmts` in deterministic order."""
    out: List[ContractExpr] = []
    for st in stmts:
        out.extend(find_contracts_in_stmt(st))
    return tuple(out)


def _collect_expr_free_vars(e: Optional[Expr]) -> Set[str]:
    if e is None:
        return set()
    if isinstance(e, VarRef):
        return {e.name}
    if isinstance(e, IndexExpr):
        out: Set[str] = {e.tensor}
        for ix in e.indices:
            out.update(_collect_expr_free_vars(ix))
        return out
    if isinstance(e, GatherExpr):
        out = {e.tensor}
        for ix in e.indices:
            out.update(_collect_expr_free_vars(ix))
        return out
    if isinstance(e, UnaryOp):
        return _collect_expr_free_vars(e.arg)
    if isinstance(e, BinOp):
        return _collect_expr_free_vars(e.lhs) | _collect_expr_free_vars(e.rhs)
    if isinstance(e, MaskExpr):
        return (
            _collect_expr_free_vars(e.cond)
            | _collect_expr_free_vars(e.true_val)
            | _collect_expr_free_vars(e.false_val)
        )
    if isinstance(e, ClampExpr):
        return (
            _collect_expr_free_vars(e.expr)
            | _collect_expr_free_vars(e.lo)
            | _collect_expr_free_vars(e.hi)
        )
    if isinstance(e, SafeIdxExpr):
        return _collect_expr_free_vars(e.expr)
    if isinstance(e, TupleExpr):
        out = set()
        for el in e.elems:
            out.update(_collect_expr_free_vars(el))
        return out
    if isinstance(e, ContractExpr):
        return _collect_expr_free_vars(e.lhs) | _collect_expr_free_vars(e.rhs)
    if isinstance(e, LetExpr):
        out = set()
        bound: Set[str] = set()
        for st in e.stmts:
            out.update(_collect_expr_free_vars(st.rhs) - bound)
            bound.update(st.targets)
        out.update(_collect_expr_free_vars(e.result) - bound)
        return out
    return set()


def _canonical_expr_key(e: Optional[Expr]) -> str:
    """Return a canonical, deterministic structural string key for an AST index expression."""
    if e is None:
        return ":"
    if isinstance(e, AbsentExpr):
        return "absent"
    if isinstance(e, VarRef):
        return f"v:{e.name}"
    if isinstance(e, NumLit):
        if e.value == int(e.value):
            return f"i:{int(e.value)}"
        return f"f:{e.value!r}"
    if isinstance(e, UnaryOp):
        return f"u({e.op},{_canonical_expr_key(e.arg)})"
    if isinstance(e, BinOp):
        return f"b({e.op},{_canonical_expr_key(e.lhs)},{_canonical_expr_key(e.rhs)})"
    if isinstance(e, MaskExpr):
        return (
            f"m({_canonical_expr_key(e.cond)},"
            f"{_canonical_expr_key(e.true_val)},"
            f"{_canonical_expr_key(e.false_val)})"
        )
    if isinstance(e, ClampExpr):
        return (
            f"clamp({_canonical_expr_key(e.expr)},"
            f"{_canonical_expr_key(e.lo)},"
            f"{_canonical_expr_key(e.hi)})"
        )
    if isinstance(e, SafeIdxExpr):
        return f"{e.op}({_canonical_expr_key(e.expr)},{e.bound_dim})"
    if isinstance(e, IndexExpr):
        idxs = ",".join(_canonical_expr_key(ix) for ix in e.indices)
        return f"{e.tensor}[{idxs}]"
    if isinstance(e, GatherExpr):
        idxs = ",".join(_canonical_expr_key(ix) for ix in e.indices)
        return f"gather({e.tensor},{idxs})"
    if isinstance(e, TupleExpr):
        els = ",".join(_canonical_expr_key(el) for el in e.elems)
        return f"({els})"
    if isinstance(e, LetExpr):
        lets = ";".join(
            f"{','.join(st.targets)}={_canonical_expr_key(st.rhs)}" for st in e.stmts
        )
        return f"let({lets};{_canonical_expr_key(e.result)})"
    return repr(e)


def _canonical_operand_key(tensor_name: str, prefix_exprs: Sequence[Expr], k_axis: int) -> str:
    full_idxs: List[Optional[Expr]] = list(prefix_exprs[:k_axis]) + [None] + list(prefix_exprs[k_axis:])
    return f"{tensor_name}[{','.join(_canonical_expr_key(ix) for ix in full_idxs)}]"


def _find_free_axis(
    prefix_exprs: Sequence[Expr],
    k_axis: int,
    primary_var: Optional[str],
    secondary_var: Optional[str],
    batch_var_set: Set[str],
) -> int:
    """Resolve the contraction's free (M or N) axis index in the tensor's native rank."""
    full_idxs: List[Optional[Expr]] = list(prefix_exprs[:k_axis]) + [None] + list(prefix_exprs[k_axis:])
    non_k_axes = [ax for ax in range(len(full_idxs)) if ax != k_axis]
    if not non_k_axes:
        return -1

    if primary_var is not None:
        for ax in non_k_axes:
            if primary_var in _collect_expr_free_vars(full_idxs[ax]):
                return ax
    if secondary_var is not None:
        for ax in non_k_axes:
            if secondary_var in _collect_expr_free_vars(full_idxs[ax]):
                return ax
    for ax in reversed(non_k_axes):
        fvs = _collect_expr_free_vars(full_idxs[ax])
        if not fvs or not fvs.issubset(batch_var_set):
            return ax
    return non_k_axes[-1]


def _build_contract_layout(
    c_expr: ContractExpr,
    tp: TypedProgram,
    batch_vars: Tuple[str, ...],
    m_var: Optional[str],
    n_var: Optional[str],
) -> ContractOperandLayout:
    cinfo: ContractInfo = tp.contracts[c_expr.node_id]
    lhs_p = tp.input_map[cinfo.lhs_tensor]
    rhs_p = tp.input_map[cinfo.rhs_tensor]
    lhs_k_axis = cinfo.lhs_k_axis_resolved
    rhs_k_axis = cinfo.rhs_k_axis_resolved
    lhs_rank = len(lhs_p.shape)
    rhs_rank = len(rhs_p.shape)

    batch_set = set(batch_vars)
    lhs_free_axis = _find_free_axis(cinfo.lhs_prefix_exprs, lhs_k_axis, m_var, n_var, batch_set)
    rhs_free_axis = _find_free_axis(cinfo.rhs_prefix_exprs, rhs_k_axis, n_var, m_var, batch_set)

    if lhs_k_axis == lhs_rank - 1:
        l_ch: Optional[str] = "N"
    elif lhs_free_axis == lhs_rank - 1:
        l_ch = "T"
    else:
        l_ch = None

    if rhs_k_axis == rhs_rank - 1:
        r_ch: Optional[str] = "T"
    elif rhs_free_axis == rhs_rank - 1:
        r_ch = "N"
    else:
        r_ch = None

    layout = (l_ch + r_ch) if (l_ch is not None and r_ch is not None) else "other"

    lhs_key = _canonical_operand_key(cinfo.lhs_tensor, cinfo.lhs_prefix_exprs, lhs_k_axis)
    rhs_key = _canonical_operand_key(cinfo.rhs_tensor, cinfo.rhs_prefix_exprs, rhs_k_axis)

    return ContractOperandLayout(
        node_id=c_expr.node_id,
        lhs_tensor=cinfo.lhs_tensor,
        rhs_tensor=cinfo.rhs_tensor,
        lhs_dtype=lhs_p.dtype,
        rhs_dtype=rhs_p.dtype,
        layout=layout,
        lhs_k_axis=lhs_k_axis,
        rhs_k_axis=rhs_k_axis,
        lhs_free_axis=lhs_free_axis,
        rhs_free_axis=rhs_free_axis,
        batch_vars=batch_vars,
        m_var=m_var,
        n_var=n_var,
        k_dim=cinfo.k_dim,
        lhs_key=lhs_key,
        rhs_key=rhs_key,
    )


def _derive_shared_groups(
    layouts: Sequence[ContractOperandLayout],
    side: Literal["lhs", "rhs"],
) -> Tuple[Tuple[str, ...], ...]:
    buckets: Dict[str, List[str]] = {}
    for lo in layouts:
        key = lo.lhs_key if side == "lhs" else lo.rhs_key
        buckets.setdefault(key, []).append(lo.node_id)
    return tuple(tuple(ids) for ids in buckets.values() if len(ids) >= 2)


# ============================================================================
# 3. Structural Classifier: TypedProgram -> TileProgramIR
# ============================================================================

def classify_tile_program(tp: TypedProgram) -> TileProgramIR:
    """Classify a typed parallel ML `BeanProgram` strictly from its AST structure."""
    if tp.program.is_algorithmic:
        raise BeanCompileError(
            "Tile IR supports parallel ML BeanPrograms (not stateful algorithmic programs)"
        )

    outer_pars, body = unwrap_perfect_pars(tp.program.body)
    if not outer_pars:
        raise BeanCompileError(
            f"Program {tp.program.name!r} must have at least one outer `par` loop for tile lowering"
        )

    folds = find_folds_in_stmts(body, tp)
    body_contracts = find_contracts_in_stmts(body)
    assumptions = tuple(getattr(tp.program, "assumptions", ()) or ())

    kind: TileClassKind
    selected_contracts: Tuple[ContractExpr, ...] = ()
    batch_vars: Tuple[str, ...] = ()
    m_var: Optional[str] = None
    n_var: Optional[str] = None

    if folds:
        attn_match: Optional[Tuple[TileFoldExpr, Tuple[ContractExpr, ...]]] = None
        stream_match: Optional[Tuple[TileFoldExpr, Tuple[ContractExpr, ...]]] = None
        for _lst, fold, minfo in folds:
            f_contracts = tuple(find_contracts_in_expr(fold))
            if "OnlineSoftmax" in minfo.components and f_contracts and attn_match is None:
                attn_match = (fold, f_contracts)
                break
            if f_contracts and stream_match is None:
                stream_match = (fold, f_contracts)

        if attn_match is not None:
            kind = "attention"
            fold_node, selected_contracts = attn_match
            batch_vars = tuple(p.var for p in outer_pars[:-1])
            m_var = outer_pars[-1].var
            n_var = fold_node.var
        elif stream_match is not None:
            kind = "streaming_contract_fold"
            fold_node, selected_contracts = stream_match
            batch_vars = tuple(p.var for p in outer_pars[:-1])
            m_var = outer_pars[-1].var
            n_var = fold_node.var
        else:
            kind = "row_block"
            selected_contracts = ()
    elif body_contracts:
        if len(outer_pars) < 2:
            raise BeanCompileError(
                "Contraction kernel without tile_fold requires at least 2 nested outer `par` loops"
            )
        kind = "gemm"
        selected_contracts = body_contracts
        batch_vars = tuple(p.var for p in outer_pars[:-2])
        m_var = outer_pars[-2].var
        n_var = outer_pars[-1].var
    elif any(isinstance(st, ParStmt) for st in body):
        kind = "row_block"
    else:
        kind = "elementwise"

    contract_layouts = tuple(
        _build_contract_layout(c_expr, tp, batch_vars, m_var, n_var)
        for c_expr in selected_contracts
    )
    shared_lhs_groups = _derive_shared_groups(contract_layouts, "lhs")
    shared_rhs_groups = _derive_shared_groups(contract_layouts, "rhs")

    return TileProgramIR(
        kind=kind,
        typed_program=tp,
        outer_pars=outer_pars,
        body_stmts=body,
        folds=folds,
        contracts=selected_contracts,
        contract_layouts=contract_layouts,
        shared_lhs_groups=shared_lhs_groups,
        shared_rhs_groups=shared_rhs_groups,
        assumptions=assumptions,
    )


# ============================================================================
# 4. Assumption Clause Normalization Helper (P0-2a Forward-Compatible)
# ============================================================================

_RE_ASSUME_MOD = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*%\s*(\d+)\s*==\s*0\s*$")
_RE_ASSUME_GE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*>=\s*(\d+)\s*$")
_RE_ASSUME_GT = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*>\s*(\d+)\s*$")


def normalize_assumption_clause(clause: Any) -> Optional[Tuple[str, Literal["divisible", "ge"], int]]:
    """Normalize a Bean `assume` clause into `(dim, kind, const)`.

    Supports dataclasses/objects, dicts, 3-tuples, `BinOp` AST nodes, and canonical
    strings so emitters remain compatible across `BeanProgram.assumptions` evolutions:
      - `DIM % CONST == 0` -> `(DIM, "divisible", CONST)` (when `CONST > 0`)
      - `DIM >= CONST`     -> `(DIM, "ge", CONST)`
    """
    if clause is None:
        return None

    if isinstance(clause, str):
        m = _RE_ASSUME_MOD.match(clause)
        if m:
            c = int(m.group(2))
            return (m.group(1), "divisible", c) if c > 0 else None
        m = _RE_ASSUME_GE.match(clause)
        if m:
            return (m.group(1), "ge", int(m.group(2)))
        m = _RE_ASSUME_GT.match(clause)
        if m:
            return (m.group(1), "ge", int(m.group(2)) + 1)
        return None

    if isinstance(clause, BinOp):
        if (
            clause.op == "=="
            and isinstance(clause.lhs, BinOp)
            and clause.lhs.op in ("mod", "%")
            and isinstance(clause.lhs.lhs, VarRef)
            and isinstance(clause.lhs.rhs, NumLit)
            and isinstance(clause.rhs, NumLit)
            and int(clause.rhs.value) == 0
        ):
            c = int(clause.lhs.rhs.value)
            return (clause.lhs.lhs.name, "divisible", c) if c > 0 else None
        if clause.op == ">=" and isinstance(clause.lhs, VarRef) and isinstance(clause.rhs, NumLit):
            return (clause.lhs.name, "ge", int(clause.rhs.value))
        if clause.op == ">" and isinstance(clause.lhs, VarRef) and isinstance(clause.rhs, NumLit):
            return (clause.lhs.name, "ge", int(clause.rhs.value) + 1)
        return None

    if isinstance(clause, (tuple, list)) and len(clause) == 3:
        dim_v, op_v, const_v = clause
        return _normalize_assume_triple(dim_v, op_v, const_v)

    if isinstance(clause, dict):
        if "expr" in clause:
            return normalize_assumption_clause(clause["expr"])
        dim_v = next((clause[k] for k in ("dim", "symbol", "name", "var", "lhs") if k in clause), None)
        op_v = next((clause[k] for k in ("kind", "op", "relation", "predicate") if k in clause), None)
        const_v = next(
            (clause[k] for k in ("const", "value", "divisor", "modulus", "bound", "rhs", "k") if k in clause),
            None,
        )
        if op_v is None and "divisor" in clause and clause["divisor"] is not None:
            op_v = "divisible"
            const_v = clause["divisor"]
        elif op_v is None and "min_val" in clause and clause["min_val"] is not None:
            op_v = "ge"
            const_v = clause["min_val"]
        return _normalize_assume_triple(dim_v, op_v, const_v)

    # Generic dataclass / object inspection
    expr_attr = getattr(clause, "expr", None)
    if expr_attr is not None:
        return normalize_assumption_clause(expr_attr)

    dim_v = None
    for attr in ("dim", "symbol", "name", "var", "lhs"):
        val = getattr(clause, attr, None)
        if val is not None:
            dim_v = val
            break

    op_v = None
    for attr in ("kind", "op", "relation", "predicate"):
        val = getattr(clause, attr, None)
        if val is not None:
            op_v = val
            break

    const_v = None
    for attr in ("const", "value", "divisor", "modulus", "bound", "rhs", "k"):
        val = getattr(clause, attr, None)
        if val is not None:
            const_v = val
            break

    if op_v is None:
        div_attr = getattr(clause, "divisor", None)
        if div_attr is not None:
            op_v = "divisible"
            const_v = div_attr
        else:
            min_attr = getattr(clause, "min_val", None)
            if min_attr is not None:
                op_v = "ge"
                const_v = min_attr

    return _normalize_assume_triple(dim_v, op_v, const_v)


def _normalize_assume_triple(
    dim_v: Any, op_v: Any, const_v: Any
) -> Optional[Tuple[str, Literal["divisible", "ge"], int]]:
    if not isinstance(dim_v, str) or not dim_v or op_v is None or const_v is None:
        return None
    try:
        c = int(const_v)
    except (TypeError, ValueError):
        return None
    op_s = str(op_v).strip().lower()
    if op_s in (
        "divisible", "div", "mod", "%", "%==", "mod0", "mod_eq_0",
        "mod_eq_zero", "multiple", "multiple_of", "align", "aligned",
    ):
        return (dim_v, "divisible", c) if c > 0 else None
    if op_s in (">=", "ge", "gte", "min", "at_least"):
        return (dim_v, "ge", c)
    if op_s in (">", "gt"):
        return (dim_v, "ge", c + 1)
    return None


# ============================================================================
# 5. Bidirectional Schedule Bridge: ScheduleIR <-> Tile Config Dict
# ============================================================================

_KIND_TO_WORKLOAD_FAMILY: Dict[TileClassKind, str] = {
    "elementwise": "elementwise",
    "row_block": "reduction",
    "gemm": "gemm",
    "streaming_contract_fold": "reduction",
    "attention": "attention",
}


def _cfg_lookup(cfg: Dict[str, Any], name: str, default: Any) -> Any:
    if name in cfg:
        return cfg[name]
    for k, v in cfg.items():
        if "." in k and k.rsplit(".", 1)[1] == name:
            return v
    return default


def _factor_warps_2d(num_warps: int) -> Tuple[int, int]:
    nw = max(1, int(num_warps))
    wm = 1
    d = 1
    while d * d <= nw:
        if nw % d == 0:
            wm = d
        d += 1
    return wm, nw // wm


def schedule_ir_to_tile_config(sched_ir: ScheduleIR, tile_ir: TileProgramIR) -> Dict[str, Any]:
    """Bridge a `ScheduleIR` to a tile-backend schedule config dict for `tile_ir`.

    Preserves exact round-trip fidelity when `sched_ir` was produced by
    `tile_config_to_schedule_ir`, while immediately reflecting any mutations made
    to `ScheduleIR`'s 7 strategy axes (`tiling`, `warp`, `residency`,
    `vectorisation`, `pipeline`, `instruction`, `fusion_order`).
    """
    t = sched_ir.tiling
    w = sched_ir.warp
    r = sched_ir.residency
    v = sched_ir.vectorisation
    p = sched_ir.pipeline
    ins = sched_ir.instruction
    fo = sched_ir.fusion_order
    nb = sched_ir.node_bindings or {}

    snap_bm = nb.get("tile_bm_snapshot")
    snap_bn = nb.get("tile_bn_snapshot")
    snap_bk = nb.get("tile_bk_snapshot")

    if tile_ir.kind == "attention":
        if snap_bm is not None:
            if int(t.BR) != int(snap_bm):
                block_m = int(t.BR)
            elif int(t.tile_m) != int(snap_bm):
                block_m = int(t.tile_m)
            elif int(t.BM) != int(snap_bm):
                block_m = int(t.BM)
            else:
                block_m = int(snap_bm)
        else:
            block_m = int(t.BR)

        if snap_bn is not None:
            if int(t.BC) != int(snap_bn):
                block_n = int(t.BC)
            elif int(t.tile_n) != int(snap_bn):
                block_n = int(t.tile_n)
            elif int(t.BN) != int(snap_bn):
                block_n = int(t.BN)
            else:
                block_n = int(snap_bn)
        else:
            block_n = int(t.BC)
    else:
        if snap_bm is not None:
            if int(t.tile_m) != int(snap_bm):
                block_m = int(t.tile_m)
            elif int(t.BM) != int(snap_bm):
                block_m = int(t.BM)
            else:
                block_m = int(snap_bm)
        else:
            block_m = int(t.BM) if (int(t.BM) != 64 and int(t.tile_m) == 64) else int(t.tile_m)

        if snap_bn is not None:
            if int(t.tile_n) != int(snap_bn):
                block_n = int(t.tile_n)
            elif int(t.BN) != int(snap_bn):
                block_n = int(t.BN)
            else:
                block_n = int(snap_bn)
        else:
            block_n = int(t.BN) if (int(t.BN) != 64 and int(t.tile_n) == 64) else int(t.tile_n)

    if snap_bk is not None:
        if int(t.tile_k) != int(snap_bk):
            block_k = int(t.tile_k)
        elif int(t.BK) != int(snap_bk):
            block_k = int(t.BK)
        else:
            block_k = int(snap_bk)
    else:
        block_k = int(t.BK) if (int(t.BK) != 32 and int(t.tile_k) == 32) else int(t.tile_k)

    # Resolve block_size: honour exact snapshot unless warp/vectorisation axes changed
    if (
        "tile_block_size" in nb
        and int(w.threads_per_cta) == int(nb.get("tile_threads_snapshot", -1))
        and int(v.elem_per_thread) == int(nb.get("tile_ept_snapshot", -1))
    ):
        block_size = int(nb["tile_block_size"])
    else:
        block_size = max(1, int(w.threads_per_cta) * max(1, int(v.elem_per_thread)))

    return {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "block_size": block_size,
        "num_warps": max(1, int(w.warps_per_cta)),
        "num_stages": max(1, int(p.stages)),
        "split_k": max(1, int(t.split_k)),
        "vec_width": max(1, int(v.vec_width)),
        "smem_swizzle": int(r.smem_swizzle),
        "mma_mode": str(ins.mma_mode),
        "mma_shape": str(ins.mma_shape),
        "cta_order": str(fo.cta_order),
        "epilogue_fusion": str(fo.epilogue_fusion),
        "tma_enabled": bool(p.tma_enabled),
        "warp_specialised": bool(p.warp_specialised),
    }


def tile_config_to_schedule_ir(
    cfg: Dict[str, Any],
    tile_ir: TileProgramIR,
    target: str = "cuda",
) -> ScheduleIR:
    """Bridge a tile-backend schedule config dict (e.g. `TritonSchedule.to_dict()`) to `ScheduleIR`."""
    raw: Dict[str, Any] = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)

    block_m = int(_cfg_lookup(raw, "block_m", _cfg_lookup(raw, "tile_m", 64)))
    block_n = int(_cfg_lookup(raw, "block_n", _cfg_lookup(raw, "tile_n", 64)))
    block_k = int(_cfg_lookup(raw, "block_k", _cfg_lookup(raw, "tile_k", 32)))
    block_size = int(_cfg_lookup(raw, "block_size", 1024))
    num_warps = max(1, int(_cfg_lookup(raw, "num_warps", _cfg_lookup(raw, "warps", 4))))
    num_stages = max(1, int(_cfg_lookup(raw, "num_stages", _cfg_lookup(raw, "pipe_stages", 2))))
    split_k = max(1, int(_cfg_lookup(raw, "split_k", 1)))
    vec_width = max(1, int(_cfg_lookup(raw, "vec_width", 4)))
    smem_swizzle = int(_cfg_lookup(raw, "smem_swizzle", 2))
    mma_mode = str(_cfg_lookup(raw, "mma_mode", "tc_mma" if tile_ir.kind in ("gemm", "attention", "streaming_contract_fold") else "fma"))
    mma_shape = str(_cfg_lookup(raw, "mma_shape", "m16n8k16" if mma_mode != "fma" else "none"))
    cta_order = str(_cfg_lookup(raw, "cta_order", "row"))
    epilogue_fusion = str(_cfg_lookup(raw, "epilogue_fusion", "none"))
    tma_enabled = bool(_cfg_lookup(raw, "tma_enabled", False))
    warp_specialised = bool(_cfg_lookup(raw, "warp_specialised", False))

    wave_size = 64 if target == "rocm" else (1 if target == "cpu" else 32)
    threads_per_cta = num_warps * wave_size
    warp_m, warp_n = _factor_warps_2d(num_warps)
    elem_per_thread = max(1, block_size // max(1, threads_per_cta))

    layout_mode = "auto"
    if tile_ir.contract_layouts:
        lo0 = tile_ir.contract_layouts[0].layout.lower()
        if lo0 in ("nn", "nt", "tn", "tt"):
            layout_mode = lo0

    tiling = TilingStrategy(
        BM=block_m,
        BN=block_n,
        BK=block_k,
        BD=block_k if tile_ir.kind == "attention" else 64,
        BR=block_m,
        BC=block_n,
        tile_m=block_m,
        tile_n=block_n,
        tile_k=block_k,
        split_k=split_k,
        split_k_mode="atomic",
    )
    warp = WarpStrategy(
        warps_per_cta=num_warps,
        warp_m=warp_m,
        warp_n=warp_n,
        threads_per_cta=threads_per_cta,
        wave_size=wave_size,
        launch_min_ctas=1,
    )
    residency = ResidencyStrategy(
        smem_swizzle=smem_swizzle,
        contract_layout_mode=layout_mode,
    )
    vectorisation = VectorisationStrategy(
        vec_width=vec_width,
        elem_per_thread=elem_per_thread,
    )
    pipeline = PipelineStrategy(
        stages=num_stages,
        cp_async=(target == "cuda" and num_stages >= 2),
        warp_specialised=warp_specialised,
        tma_enabled=tma_enabled,
    )
    instruction = InstructionStrategy(
        mma_mode=mma_mode,
        mma_shape=mma_shape,
    )
    fusion_order = FusionAndOrderStrategy(
        epilogue_fusion=epilogue_fusion,
        cta_order=cta_order,
        rev_causal=(cta_order == "rev_causal"),
        gqa_swizzle=(cta_order == "gqa_swizzle"),
        persistent=(cta_order == "persistent"),
    )

    prog_name = tile_ir.typed_program.program.name
    return ScheduleIR(
        tiling=tiling,
        warp=warp,
        residency=residency,
        vectorisation=vectorisation,
        pipeline=pipeline,
        instruction=instruction,
        fusion_order=fusion_order,
        workload_family=_KIND_TO_WORKLOAD_FAMILY[tile_ir.kind],
        target=target,
        name=f"{prog_name}_{tile_ir.kind}",
        schema_version="0.3",
        node_bindings={
            "program_name": prog_name,
            "tile_kind": tile_ir.kind,
            "tile_bm_snapshot": block_m,
            "tile_bn_snapshot": block_n,
            "tile_bk_snapshot": block_k,
            "tile_block_size": block_size,
            "tile_threads_snapshot": threads_per_cta,
            "tile_ept_snapshot": elem_per_thread,
        },
    )


__all__ = [
    "ContractOperandLayout",
    "TileClassKind",
    "TileProgramIR",
    "classify_tile_program",
    "find_contracts_in_expr",
    "find_contracts_in_stmt",
    "find_contracts_in_stmts",
    "find_folds_in_stmts",
    "normalize_assumption_clause",
    "schedule_ir_to_tile_config",
    "tile_config_to_schedule_ir",
    "unwrap_perfect_pars",
]
