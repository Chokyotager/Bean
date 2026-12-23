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
    BlockScaleExpr,
    ClampExpr,
    ContractExpr,
    ContractSp24Expr,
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
    SliceRange,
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
class GatherDescriptor:
    """Structural descriptor for bounded indirect gather/scatter-write addressing (`P1-5`)."""

    operand: Literal["lhs", "rhs", "out"]
    tensor_name: str
    index_buf: str
    bound_expr: str
    axis: int = 0
    predicated: bool = False
    loop_var: str = ""


@dataclass(frozen=True)
class RaggedSegmentDescriptor:
    """Structural descriptor for ragged / `varlen` CSR segment contractions (`P1-5`)."""

    offsets_buf: str
    num_segments: str
    total_tokens: str
    expert_weight_tensor: str
    expert_weight_axis: Optional[int]
    segment_var: str
    token_var: str = ""


@dataclass(frozen=True)
class BlockMaskScheduleDescriptor:
    """Structural descriptor for generalised 2D block-mask `IntervalSkip` & two-phase attention (`P1-6`)."""

    mask_kind: Literal[
        "none",
        "causal",
        "sliding_window",
        "prefix_lm",
        "sink_window",
        "doc_id",
        "block_mask_2d",
        "custom",
    ]
    q_var: str
    kv_var: str
    q_bound: str
    kv_bound: str
    two_phase_eligible: bool
    causal: bool = False
    causal_offset_expr: str = "0"
    window_expr: str = "0"
    sink_expr: str = "0"
    prefix_len_expr: str = "0"
    doc_id_buf: Optional[str] = None
    block_mask_buf: Optional[str] = None
    kv_min_buf: Optional[str] = None
    kv_max_buf: Optional[str] = None
    block_mask_q_tile: int = 64
    block_mask_kv_tile: int = 64
    has_all_masked_guard: bool = True


@dataclass(frozen=True)
class EpilogueQuantDescriptor:
    """Structural descriptor for Pattern-2B fused GEMM + nonlinear epilogue + online FP8 `amax` & requant (`P1-7`)."""

    quant_dtype: Literal["f8e4m3", "f8e5m2"]
    fp8_max: float
    granularity: Literal["per_row", "block_1x128"]
    block_size: int
    quant_output: str
    scale_output: Optional[str] = None
    aux_outputs: Tuple[str, ...] = ()
    scale_mode: Literal["scale", "inv_scale"] = "scale"
    dual_contract_shared_a: bool = False
    eps_value: float = 1e-12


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
    gathers: Tuple[GatherDescriptor, ...] = ()
    ragged: Optional[RaggedSegmentDescriptor] = None
    block_mask: Optional[BlockMaskScheduleDescriptor] = None
    epilogue_quant: Optional[EpilogueQuantDescriptor] = None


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
    """Collect all `ContractExpr` / `ContractSp24Expr` nodes inside `e` in deterministic pre-order."""
    out: List[ContractExpr] = []
    if isinstance(e, (ContractExpr, ContractSp24Expr)):
        out.append(e)  # type: ignore[arg-type]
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


def _resolve_let_env(stmts: Sequence[Stmt]) -> Dict[str, Expr]:
    """Collect scalar `let` bindings across `stmts` (including inside `IfStmt` / `ParStmt`)."""
    env: Dict[str, Expr] = {}
    for st in stmts:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            env[st.targets[0]] = st.rhs
        elif isinstance(st, IfStmt):
            env.update(_resolve_let_env(st.then_body))
            env.update(_resolve_let_env(st.else_body))
        elif isinstance(st, ParStmt):
            env.update(_resolve_let_env(st.body))
    return env


def _expand_expr_with_lets(e: Expr, env: Dict[str, Expr], depth: int = 0) -> Expr:
    if depth > 8:
        return e
    if isinstance(e, VarRef) and e.name in env:
        return _expand_expr_with_lets(env[e.name], env, depth + 1)
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _expand_expr_with_lets(e.expr, env, depth + 1), e.bound_dim)
    if isinstance(e, IndexExpr):
        return IndexExpr(
            e.tensor,
            [None if ix is None else _expand_expr_with_lets(ix, env, depth + 1) for ix in e.indices],
        )
    if isinstance(e, BinOp):
        return BinOp(
            e.op,
            _expand_expr_with_lets(e.lhs, env, depth + 1),
            _expand_expr_with_lets(e.rhs, env, depth + 1),
        )
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _expand_expr_with_lets(e.arg, env, depth + 1))
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _expand_expr_with_lets(e.expr, env, depth + 1),
            _expand_expr_with_lets(e.lo, env, depth + 1),
            _expand_expr_with_lets(e.hi, env, depth + 1),
        )
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _expand_expr_with_lets(e.cond, env, depth + 1),
            _expand_expr_with_lets(e.true_val, env, depth + 1),
            _expand_expr_with_lets(e.false_val, env, depth + 1),
        )
    return e


def _extract_safe_gather_from_idx(
    ix: Optional[Expr],
    let_env: Dict[str, Expr],
    tp: TypedProgram,
) -> Optional[Tuple[str, str, str]]:
    """If `ix` resolves to `clamp_idx(idx_buf[loop_var], BoundDim)`, return `(idx_buf, BoundDim, loop_var)`."""
    if ix is None:
        return None
    exp = _expand_expr_with_lets(ix, let_env)
    if isinstance(exp, SafeIdxExpr) and exp.op == "clamp_idx":
        inner = exp.expr
        if isinstance(inner, IndexExpr) and inner.tensor in tp.input_map and len(inner.indices) == 1:
            ix0 = inner.indices[0]
            if isinstance(ix0, VarRef):
                return (inner.tensor, exp.bound_dim, ix0.name)
            fvs = _collect_expr_free_vars(ix0)
            lv = sorted(fvs - set(tp.dims) - set(tp.input_map.keys()))
            return (inner.tensor, exp.bound_dim, lv[0] if lv else "")
    return None


def _extract_gather_descriptors(
    tp: TypedProgram,
    outer_pars: Sequence[ParStmt],
    body: Sequence[Stmt],
    contracts: Sequence[ContractExpr],
    let_env: Dict[str, Expr],
) -> Tuple[GatherDescriptor, ...]:
    """Purely structural extraction of `P1-5` gather/scatter-write descriptors."""
    descs: List[GatherDescriptor] = []
    seen: Set[Tuple[str, str, str, str, int, bool]] = set()

    for c_expr in contracts:
        cinfo = tp.contracts[c_expr.node_id]
        for side, tensor_nm, prefix_exprs, k_ax in (
            ("lhs", cinfo.lhs_tensor, cinfo.lhs_prefix_exprs, cinfo.lhs_k_axis_resolved),
            ("rhs", cinfo.rhs_tensor, cinfo.rhs_prefix_exprs, cinfo.rhs_k_axis_resolved),
        ):
            full_idxs: List[Optional[Expr]] = list(prefix_exprs[:k_ax]) + [None] + list(prefix_exprs[k_ax:])
            for ax, ix in enumerate(full_idxs):
                if ax == k_ax:
                    continue
                res = _extract_safe_gather_from_idx(ix, let_env, tp)
                if res is not None:
                    ibuf, bdim, lvar = res
                    key = (side, tensor_nm, ibuf, bdim, ax, False)
                    if key not in seen:
                        seen.add(key)
                        descs.append(
                            GatherDescriptor(
                                operand=side,  # type: ignore[arg-type]
                                tensor_name=tensor_nm,
                                index_buf=ibuf,
                                bound_expr=bdim,
                                axis=ax,
                                predicated=False,
                                loop_var=lvar,
                            )
                        )

    def _scan_stores(stmts: Sequence[Stmt], under_if: bool) -> None:
        for st in stmts:
            if isinstance(st, StoreStmt):
                for ax, ix in enumerate(st.indices):
                    res = _extract_safe_gather_from_idx(ix, let_env, tp)
                    if res is not None:
                        ibuf, bdim, lvar = res
                        key = ("out", st.target, ibuf, bdim, ax, under_if)
                        if key not in seen:
                            seen.add(key)
                            descs.append(
                                GatherDescriptor(
                                    operand="out",
                                    tensor_name=st.target,
                                    index_buf=ibuf,
                                    bound_expr=bdim,
                                    axis=ax,
                                    predicated=under_if,
                                    loop_var=lvar,
                                )
                            )
            elif isinstance(st, IfStmt):
                _scan_stores(st.then_body, True)
                _scan_stores(st.else_body, True)
            elif isinstance(st, ParStmt):
                _scan_stores(st.body, under_if)

    _scan_stores(body, False)
    return tuple(descs)


def _find_offsets_pair_in_cond(
    cond: Expr,
    seg_var: str,
    tok_var: str,
    let_env: Dict[str, Expr],
    tp: TypedProgram,
) -> Optional[str]:
    """Detect CSR segment range predicate `tok_var >= offsets[e] && tok_var < offsets[e+1]`
    (or clamped variants) purely structurally, returning `offsets` tensor name."""
    exp = _expand_expr_with_lets(cond, let_env)

    def _collect_conj(e: Expr) -> List[Expr]:
        if isinstance(e, BinOp) and e.op == "&&":
            return _collect_conj(e.lhs) + _collect_conj(e.rhs)
        return [e]

    def _extract_offset_access(e: Expr) -> Optional[Tuple[str, int]]:
        """Return `(offsets_buf, delta)` where `delta in {0, 1}` if `e` accesses `offsets[e + delta]`."""
        if isinstance(e, ClampExpr):
            return _extract_offset_access(e.expr)
        if isinstance(e, SafeIdxExpr):
            return _extract_offset_access(e.expr)
        if isinstance(e, IndexExpr) and e.tensor in tp.input_map and len(e.indices) == 1:
            p = tp.input_map[e.tensor]
            if p.dtype != "i32":
                return None
            ix0 = e.indices[0]
            if isinstance(ix0, SafeIdxExpr):
                ix0 = ix0.expr
            if isinstance(ix0, VarRef) and ix0.name == seg_var:
                return (e.tensor, 0)
            if isinstance(ix0, BinOp) and ix0.op == "+":
                if isinstance(ix0.lhs, VarRef) and ix0.lhs.name == seg_var and isinstance(ix0.rhs, NumLit) and int(ix0.rhs.value) == 1:
                    return (e.tensor, 1)
                if isinstance(ix0.rhs, VarRef) and ix0.rhs.name == seg_var and isinstance(ix0.lhs, NumLit) and int(ix0.lhs.value) == 1:
                    return (e.tensor, 1)
        return None

    lo_buf: Optional[str] = None
    hi_buf: Optional[str] = None
    for part in _collect_conj(exp):
        if not isinstance(part, BinOp):
            continue
        # tok_var >= offsets[e]  OR  offsets[e] <= tok_var
        if part.op == ">=" and isinstance(part.lhs, VarRef) and part.lhs.name == tok_var:
            acc = _extract_offset_access(part.rhs)
            if acc is not None and acc[1] == 0:
                lo_buf = acc[0]
        elif part.op == "<=" and isinstance(part.rhs, VarRef) and part.rhs.name == tok_var:
            acc = _extract_offset_access(part.lhs)
            if acc is not None and acc[1] == 0:
                lo_buf = acc[0]
        # tok_var < offsets[e + 1]  OR  offsets[e + 1] > tok_var
        elif part.op == "<" and isinstance(part.lhs, VarRef) and part.lhs.name == tok_var:
            acc = _extract_offset_access(part.rhs)
            if acc is not None and acc[1] == 1:
                hi_buf = acc[0]
        elif part.op == ">" and isinstance(part.rhs, VarRef) and part.rhs.name == tok_var:
            acc = _extract_offset_access(part.lhs)
            if acc is not None and acc[1] == 1:
                hi_buf = acc[0]
        # Local form: lm < stop - start
        elif part.op == "<" and isinstance(part.lhs, VarRef) and part.lhs.name == tok_var:
            if isinstance(part.rhs, BinOp) and part.rhs.op == "-":
                a_hi = _extract_offset_access(part.rhs.lhs)
                a_lo = _extract_offset_access(part.rhs.rhs)
                if a_hi is not None and a_lo is not None and a_hi[0] == a_lo[0] and a_hi[1] == 1 and a_lo[1] == 0:
                    lo_buf = hi_buf = a_hi[0]
    if lo_buf is not None and lo_buf == hi_buf:
        return lo_buf
    return None


def _extract_ragged_descriptor(
    tp: TypedProgram,
    outer_pars: Sequence[ParStmt],
    body: Sequence[Stmt],
    contracts: Sequence[ContractExpr],
    let_env: Dict[str, Expr],
) -> Optional[RaggedSegmentDescriptor]:
    """Purely structural extraction of `P1-5` ragged / `varlen` CSR segment contractions."""
    if len(outer_pars) < 3 or not contracts:
        return None
    seg_par = outer_pars[-3]
    tok_par = outer_pars[-2]
    offsets_buf: Optional[str] = None

    def _find_if_offsets(stmts: Sequence[Stmt]) -> Optional[str]:
        for st in stmts:
            if isinstance(st, IfStmt):
                ob = _find_offsets_pair_in_cond(st.cond, seg_par.var, tok_par.var, let_env, tp)
                if ob is not None:
                    return ob
                r = _find_if_offsets(st.then_body) or _find_if_offsets(st.else_body)
                if r is not None:
                    return r
            elif isinstance(st, ParStmt):
                r = _find_if_offsets(st.body)
                if r is not None:
                    return r
        return None

    offsets_buf = _find_if_offsets(body)
    if offsets_buf is None:
        return None

    cinfo = tp.contracts[contracts[0].node_id]
    rhs_p = tp.input_map[cinfo.rhs_tensor]
    w_axis: Optional[int] = None
    full_rhs: List[Optional[Expr]] = (
        list(cinfo.rhs_prefix_exprs[: cinfo.rhs_k_axis_resolved])
        + [None]
        + list(cinfo.rhs_prefix_exprs[cinfo.rhs_k_axis_resolved :])
    )
    for ax, ix in enumerate(full_rhs):
        if ax != cinfo.rhs_k_axis_resolved and ix is not None and seg_par.var in _collect_expr_free_vars(ix):
            w_axis = ax
            break
    lhs_p = tp.input_map[cinfo.lhs_tensor]
    tot_tokens = lhs_p.shape[0] if lhs_p.shape else tok_par.bound

    return RaggedSegmentDescriptor(
        offsets_buf=offsets_buf,
        num_segments=seg_par.bound,
        total_tokens=str(tot_tokens),
        expert_weight_tensor=rhs_p.name,
        expert_weight_axis=w_axis,
        segment_var=seg_par.var,
        token_var=tok_par.var,
    )


def _extract_block_mask_descriptor(
    tp: TypedProgram,
    outer_pars: Sequence[ParStmt],
    folds: Sequence[Tuple[LetStmt, TileFoldExpr, MonoidInfo]],
) -> Optional[BlockMaskScheduleDescriptor]:
    """Purely structural extraction of `P1-6` 2D block-mask / interval-skip metadata for attention folds."""
    attn_fold: Optional[TileFoldExpr] = None
    for _lst, f, minfo in folds:
        if "OnlineSoftmax" in minfo.components:
            attn_fold = f
            break
    if attn_fold is None or not outer_pars:
        return None

    q_par = outer_pars[-1]
    q_var, q_bound = q_par.var, q_par.bound
    kv_var, kv_bound = attn_fold.var, attn_fold.bound

    # Collect all mask conditions inside the attention fold
    let_env = _resolve_let_env(attn_fold.body_stmts)
    conds: List[Expr] = []

    def _collect_masks(e: Expr) -> None:
        if isinstance(e, MaskExpr):
            conds.append(_expand_expr_with_lets(e.cond, let_env))
            _collect_masks(e.true_val)
            _collect_masks(e.false_val)
        elif isinstance(e, BinOp):
            _collect_masks(e.lhs)
            _collect_masks(e.rhs)
        elif isinstance(e, UnaryOp):
            _collect_masks(e.arg)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                _collect_masks(el)
        elif isinstance(e, LetExpr):
            for st in e.stmts:
                _collect_masks(st.rhs)
            _collect_masks(e.result)

    for bst in attn_fold.body_stmts:
        if isinstance(bst, LetStmt):
            _collect_masks(bst.rhs)
    _collect_masks(attn_fold.result)

    if not conds:
        return BlockMaskScheduleDescriptor(
            mask_kind="none",
            q_var=q_var,
            kv_var=kv_var,
            q_bound=q_bound,
            kv_bound=kv_bound,
            two_phase_eligible=True,
            causal=False,
        )

    causal = False
    causal_off = "0"
    window_expr = "0"
    sink_expr = "0"
    prefix_expr = "0"
    doc_id_buf: Optional[str] = None
    block_mask_buf: Optional[str] = None
    kv_min_buf: Optional[str] = None
    kv_max_buf: Optional[str] = None
    bm_q_tile = 64
    bm_kv_tile = 64

    def _expr_to_c_str(e: Expr) -> str:
        if isinstance(e, NumLit):
            return str(int(e.value)) if e.value == int(e.value) else repr(e.value)
        if isinstance(e, VarRef):
            return e.name
        if isinstance(e, BinOp):
            return f"({_expr_to_c_str(e.lhs)} {e.op} {_expr_to_c_str(e.rhs)})"
        if isinstance(e, UnaryOp):
            return f"({e.op}{_expr_to_c_str(e.arg)})"
        return "0"

    def _is_var(e: Expr, v: str) -> bool:
        return isinstance(e, VarRef) and e.name == v

    def _is_div_var(e: Expr, v: str) -> Optional[int]:
        if isinstance(e, SafeIdxExpr):
            e = e.expr
        if isinstance(e, BinOp) and e.op in ("floordiv", "/") and _is_var(e.lhs, v) and isinstance(e.rhs, NumLit) and int(e.rhs.value) > 0:
            return int(e.rhs.value)
        return None

    def _analyze_cond(c: Expr, in_or: bool = False) -> None:
        nonlocal causal, causal_off, window_expr, sink_expr, prefix_expr
        nonlocal doc_id_buf, block_mask_buf, kv_min_buf, kv_max_buf, bm_q_tile, bm_kv_tile
        if isinstance(c, BinOp) and c.op == "&&":
            _analyze_cond(c.lhs, in_or=in_or)
            _analyze_cond(c.rhs, in_or=in_or)
            return
        if isinstance(c, BinOp) and c.op == "||":
            _analyze_cond(c.lhs, in_or=True)
            _analyze_cond(c.rhs, in_or=True)
            return
        if not isinstance(c, BinOp):
            return

        # 1. Document ID equality: doc_id[q] == doc_id[kv]
        if c.op == "==" and isinstance(c.lhs, IndexExpr) and isinstance(c.rhs, IndexExpr):
            if c.lhs.tensor == c.rhs.tensor and c.lhs.tensor in tp.input_map:
                lv = _collect_expr_free_vars(c.lhs)
                rv = _collect_expr_free_vars(c.rhs)
                if (q_var in lv and kv_var in rv) or (kv_var in lv and q_var in rv):
                    doc_id_buf = c.lhs.tensor
                    return

        # 2. 2D block-mask bitmap: block_mask[q // Bq, kv // Bkv] != 0 (or > 0)
        if c.op in ("!=", ">") and isinstance(c.rhs, NumLit) and int(c.rhs.value) == 0 and isinstance(c.lhs, IndexExpr):
            if c.lhs.tensor in tp.input_map and len(c.lhs.indices) >= 2:
                dq = _is_div_var(c.lhs.indices[-2], q_var) if c.lhs.indices[-2] is not None else None
                dk = _is_div_var(c.lhs.indices[-1], kv_var) if c.lhs.indices[-1] is not None else None
                if dq is not None and dk is not None:
                    block_mask_buf = c.lhs.tensor
                    bm_q_tile = dq
                    bm_kv_tile = dk
                    return

        # 3. Per-Q-block bounds buffers: kv >= kv_min[q // Bq] && kv < kv_max[q // Bq]
        if c.op in (">=", ">") and _is_var(c.lhs, kv_var) and isinstance(c.rhs, IndexExpr) and c.rhs.tensor in tp.input_map:
            if any(ix is not None and q_var in _collect_expr_free_vars(ix) for ix in c.rhs.indices):
                kv_min_buf = c.rhs.tensor
                return
        if c.op in ("<", "<=") and _is_var(c.lhs, kv_var) and isinstance(c.rhs, IndexExpr) and c.rhs.tensor in tp.input_map:
            if any(ix is not None and q_var in _collect_expr_free_vars(ix) for ix in c.rhs.indices):
                kv_max_buf = c.rhs.tensor
                return

        # 4. Causal: kv <= q  or  kv <= q + off  or  q >= kv
        if c.op == "<=" and _is_var(c.lhs, kv_var):
            if _is_var(c.rhs, q_var):
                causal = True
                return
            if isinstance(c.rhs, BinOp) and c.rhs.op in ("+", "-") and _is_var(c.rhs.lhs, q_var):
                causal = True
                causal_off = _expr_to_c_str(c.rhs.rhs) if c.rhs.op == "+" else f"(-({_expr_to_c_str(c.rhs.rhs)}))"
                return
        if c.op == ">=" and _is_var(c.rhs, kv_var) and _is_var(c.lhs, q_var):
            causal = True
            return

        # 5. Sliding window: kv > q - W  or  kv >= q - W + 1  or  q - kv < W
        if c.op in (">", ">=") and _is_var(c.lhs, kv_var) and q_var in _collect_expr_free_vars(c.rhs):
            if isinstance(c.rhs, BinOp) and c.rhs.op == "-" and _is_var(c.rhs.lhs, q_var):
                window_expr = _expr_to_c_str(c.rhs.rhs)
                return
        if c.op in ("<", "<=") and _is_var(c.rhs, kv_var) and q_var in _collect_expr_free_vars(c.lhs):
            if isinstance(c.lhs, BinOp) and c.lhs.op == "-" and _is_var(c.lhs.lhs, q_var):
                window_expr = _expr_to_c_str(c.lhs.rhs)
                return
        if c.op in ("<", "<=") and isinstance(c.lhs, BinOp) and c.lhs.op == "-" and _is_var(c.lhs.lhs, q_var) and _is_var(c.lhs.rhs, kv_var):
            window_expr = _expr_to_c_str(c.rhs)
            return

        # 6. Prefix-LM / Sink token branch inside OR: kv < prefix_len  or  kv < sink_k
        if in_or and c.op in ("<", "<=") and _is_var(c.lhs, kv_var) and q_var not in _collect_expr_free_vars(c.rhs):
            rhs_s = _expr_to_c_str(c.rhs)
            if c.op == "<=":
                rhs_s = f"({rhs_s} + 1)"
            if window_expr != "0":
                sink_expr = rhs_s
            else:
                # Could be prefix_len or sink_k (disambiguated after scanning full cond)
                prefix_expr = rhs_s

    for c in conds:
        _analyze_cond(c)

    # Disambiguate prefix_lm vs sink_window when `kv < K` appeared before window clause
    if window_expr != "0" and prefix_expr != "0" and sink_expr == "0":
        sink_expr = prefix_expr
        prefix_expr = "0"

    if block_mask_buf is not None:
        mkind: Literal[
            "none", "causal", "sliding_window", "prefix_lm",
            "sink_window", "doc_id", "block_mask_2d", "custom",
        ] = "block_mask_2d"
    elif doc_id_buf is not None:
        mkind = "doc_id"
    elif sink_expr != "0" and window_expr != "0":
        mkind = "sink_window"
    elif prefix_expr != "0" and causal:
        mkind = "prefix_lm"
    elif window_expr != "0":
        mkind = "sliding_window"
    elif causal:
        mkind = "causal"
    else:
        mkind = "custom"

    return BlockMaskScheduleDescriptor(
        mask_kind=mkind,
        q_var=q_var,
        kv_var=kv_var,
        q_bound=q_bound,
        kv_bound=kv_bound,
        two_phase_eligible=(mkind != "custom"),
        causal=causal,
        causal_offset_expr=causal_off,
        window_expr=window_expr,
        sink_expr=sink_expr,
        prefix_len_expr=prefix_expr,
        doc_id_buf=doc_id_buf,
        block_mask_buf=block_mask_buf,
        kv_min_buf=kv_min_buf,
        kv_max_buf=kv_max_buf,
        block_mask_q_tile=bm_q_tile,
        block_mask_kv_tile=bm_kv_tile,
        has_all_masked_guard=True,
    )


def _extract_epilogue_quant_descriptor(
    tp: TypedProgram,
    outer_pars: Sequence[ParStmt],
    body: Sequence[Stmt],
    folds: Sequence[Tuple[LetStmt, TileFoldExpr, MonoidInfo]],
    shared_lhs_groups: Tuple[Tuple[str, ...], ...],
) -> Optional[EpilogueQuantDescriptor]:
    """Purely structural extraction of `P1-7` Pattern-2B online FP8 `amax` & requantisation epilogues."""
    if not folds:
        return None
    has_max_fold = any("Max" in minfo.components and find_contracts_in_expr(f) for _lst, f, minfo in folds)
    if not has_max_fold:
        return None

    # Identify FP8 output tensor(s) and scale / aux outputs purely by output param dtypes and store structure
    fp8_outs: List[Tuple[str, str]] = []
    other_outs: List[str] = []
    for p in tp.program.outputs:
        if p.dtype in ("f8e4m3", "f8e5m2"):
            fp8_outs.append((p.name, p.dtype))
        else:
            other_outs.append(p.name)
    if not fp8_outs:
        return None

    q_out_name, q_dtype = fp8_outs[0]
    fp8_max = 448.0 if q_dtype == "f8e4m3" else 57344.0

    # Detect scale output (written outside inner `par` or rank <= len(outer_pars)) vs aux outputs
    scale_out: Optional[str] = None
    aux_outs: List[str] = []
    top_store_targets = {st.target for st in body if isinstance(st, StoreStmt)}
    for nm in other_outs:
        if nm in top_store_targets and scale_out is None:
            scale_out = nm
        else:
            aux_outs.append(nm)

    # Determine granularity: if fold bound is literal 128 or there are >= 2 outer pars with 2D scale [M, N_blks]
    granularity: Literal["per_row", "block_1x128"] = "per_row"
    block_size = 0
    for _lst, f, minfo in folds:
        if "Max" in minfo.components and find_contracts_in_expr(f):
            if str(f.bound) == "128" or (scale_out is not None and len(tp.output_map[scale_out].shape) >= 2 and len(outer_pars) >= 2):
                granularity = "block_1x128"
                block_size = 128
            break

    # Detect scale_mode ("scale" vs "inv_scale") from let bindings
    scale_mode: Literal["scale", "inv_scale"] = "scale"
    eps_val = 1e-12
    for st in body:
        if isinstance(st, LetStmt) and isinstance(st.rhs, BinOp) and st.rhs.op == "/":
            if isinstance(st.rhs.lhs, NumLit) and abs(float(st.rhs.lhs.value) - fp8_max) < 1.0:
                scale_mode = "inv_scale"
            if isinstance(st.rhs.lhs, BinOp) and st.rhs.lhs.op == "max":
                if isinstance(st.rhs.lhs.rhs, NumLit):
                    eps_val = float(st.rhs.lhs.rhs.value)
            if isinstance(st.rhs.rhs, BinOp) and st.rhs.rhs.op == "max":
                if isinstance(st.rhs.rhs.rhs, NumLit):
                    eps_val = float(st.rhs.rhs.rhs.value)

    return EpilogueQuantDescriptor(
        quant_dtype=q_dtype,  # type: ignore[arg-type]
        fp8_max=fp8_max,
        granularity=granularity,
        block_size=block_size,
        quant_output=q_out_name,
        scale_output=scale_out,
        aux_outputs=tuple(aux_outs),
        scale_mode=scale_mode,
        dual_contract_shared_a=bool(shared_lhs_groups),
        eps_value=eps_val,
    )


# ============================================================================
# 3. Structural Classifier: TypedProgram -> TileProgramIR
# ============================================================================

def _unwrap_pars_with_pre_lets(stmts: Sequence[Stmt]) -> Tuple[Tuple[ParStmt, ...], Tuple[Stmt, ...], Tuple[LetStmt, ...]]:
    """Unwrap nested `par` loops allowing pure scalar `let` bindings between `par` levels."""
    pars: List[ParStmt] = []
    pre_lets: List[LetStmt] = []
    cur: Sequence[Stmt] = stmts
    while cur:
        if len(cur) == 1 and isinstance(cur[0], ParStmt):
            pars.append(cur[0])
            cur = cur[0].body
            continue
        if (
            len(cur) >= 2
            and isinstance(cur[-1], ParStmt)
            and all(isinstance(s, LetStmt) and not isinstance(s.rhs, (TileFoldExpr, ScanFoldExpr)) for s in cur[:-1])
        ):
            for s in cur[:-1]:
                assert isinstance(s, LetStmt)
                pre_lets.append(s)
            pars.append(cur[-1])
            cur = cur[-1].body
            continue
        break
    return tuple(pars), tuple(cur), tuple(pre_lets)


def classify_tile_program(tp: TypedProgram) -> TileProgramIR:
    """Classify a typed parallel ML `BeanProgram` strictly from its AST structure."""
    if tp.program.is_algorithmic:
        raise BeanCompileError(
            "Tile IR supports parallel ML BeanPrograms (not stateful algorithmic programs)"
        )

    outer_pars, body, pre_lets = _unwrap_pars_with_pre_lets(tp.program.body)
    if not outer_pars:
        raise BeanCompileError(
            f"Program {tp.program.name!r} must have at least one outer `par` loop for tile lowering"
        )
    if pre_lets:
        body = pre_lets + body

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

    let_env = _resolve_let_env(body)
    gathers = _extract_gather_descriptors(tp, outer_pars, body, selected_contracts, let_env)
    ragged = _extract_ragged_descriptor(tp, outer_pars, body, selected_contracts, let_env)
    block_mask = _extract_block_mask_descriptor(tp, outer_pars, folds) if kind == "attention" else None
    epilogue_quant = (
        _extract_epilogue_quant_descriptor(tp, outer_pars, body, folds, shared_lhs_groups)
        if kind == "streaming_contract_fold"
        else None
    )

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
        gathers=gathers,
        ragged=ragged,
        block_mask=block_mask,
        epilogue_quant=epilogue_quant,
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
        "dual_contract_fuse": int(getattr(sched_ir, "dual_contract_fuse", 0)),
        "subwarp_threads": int(getattr(sched_ir, "subwarp_threads", 0)),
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
    dcf_raw = _cfg_lookup(raw, "dual_contract_fuse", 0)
    dual_contract_fuse = (1 if dcf_raw.lower() in ("auto", "on", "1", "true") else 0) if isinstance(dcf_raw, str) else (1 if int(dcf_raw) != 0 else 0)
    subwarp_threads = int(_cfg_lookup(raw, "subwarp_threads", 0))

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
    shared_a_k = max((len(g) for g in tile_ir.shared_lhs_groups), default=1)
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
        dual_contract_fuse=dual_contract_fuse,
        subwarp_threads=subwarp_threads,
        node_bindings={
            "program_name": prog_name,
            "tile_kind": tile_ir.kind,
            "tile_bm_snapshot": block_m,
            "tile_bn_snapshot": block_n,
            "tile_bk_snapshot": block_k,
            "tile_block_size": block_size,
            "tile_threads_snapshot": threads_per_cta,
            "tile_ept_snapshot": elem_per_thread,
            "num_contracts": len(tile_ir.contracts),
            "shared_a_contract_count": shared_a_k,
        },
    )


__all__ = [
    "BlockMaskScheduleDescriptor",
    "ContractOperandLayout",
    "EpilogueQuantDescriptor",
    "GatherDescriptor",
    "RaggedSegmentDescriptor",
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
