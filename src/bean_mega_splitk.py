"""Bean v0.4 Megakernel-Native Split-K Expansion (P1-10) & Cross-GEMM Handoff Analysis (P1-12).

Part A — P1-10 (`expand_mega_split_k`):
  Detects any `MegaNode` configured with `split_k > 1` and
  `split_k_mode in ("workspace", "deterministic")` (via `sched_overrides` or `sched_q`)
  and lowers it into a first-class 2-stage deterministic pair inside `MegaGraph`:
    1. `<nid>__splitk_partial`: computes per-slice partial sums in FP32 into an
       automatically allocated scratch `MegaBuffer` `[SPLIT_K, M, N]` (or
       `[...batch..., SPLIT_K, M, N]`), eligible for `plan_megakernel_memory`
       arena reuse. Supports standard 2D GEMMs, `dW` / training GEMMs (both
       trailing-dim `contract` and non-trailing `tile_fold`), batched 3D
       contractions, transposed contractions, and both exact-divisible (`K % SK == 0`,
       tiled GEMM/MMA fast path) and arbitrary non-divisible `K`.
    2. `<nid>__splitk_reduce`: deterministically sums slices in strict ascending
       order `0, 1, ..., SPLIT_K - 1` (zero non-deterministic `atomicAdd`) and
       applies the exact original epilogue (bias, residual, SiLU/GELU/ReLU,
       multi-output stores, BF16/FP16/FP32 output casts) strictly AFTER reduction.
  Rewires incoming/outgoing edges cleanly (routing contraction inputs to `partial`
  and epilogue-only inputs to `reduce`) and preserves `MegaLayerLoop` membership.

Part B — P1-12 (Cross-GEMM Tile-Local SMEM Handoff Analysis):
  Provides formal legality, layout/dtype/stride compatibility, compact 2D strided
  sub-tile packing geometry (`[BM, BN]` -> `BM * BN * elem_bytes`, eliminating up to
  480x SMEM bloat on wide GEMM matrices!), and fusion-group lifetime / resource
  budget verification for `_plan_tile_local_smem_handoff` in `bean_mega_emit.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import copy
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from bean_ast import (
    AbsentExpr,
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
    OracleCallExpr,
    OuterExpr,
    Param,
    ParStmt,
    PermuteExpr,
    PopOpExpr,
    RandExpr,
    SafeIdxExpr,
    ScanFoldExpr,
    SortExpr,
    Stmt,
    StoreStmt,
    TileFoldExpr,
    TupleExpr,
    UnaryOp,
    VarRef,
    parse_bean_file,
    parse_bean_source,
)
from bean_gbean import format_bean
from bean_mega_ir import (
    BufferBinding,
    DimVal,
    MegaBuffer,
    MegaEdge,
    MegaGraph,
    MegaIRValidationError,
    MegaLayerLoop,
    MegaNode,
)
from bean_typecheck import typecheck_program


# ============================================================================
# Shared Helpers
# ============================================================================

def _eval_dim_val(v: Any, dims: Dict[str, int]) -> int:
    if isinstance(v, int):
        return int(v)
    s = str(v).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    if s in dims:
        return int(dims[s])
    safe_ns: Dict[str, Any] = {
        "__builtins__": {},
        "cdiv": lambda a, b: (int(a) + int(b) - 1) // max(1, int(b)),
        "max": max,
        "min": min,
    }
    safe_ns.update({k: int(val) for k, val in dims.items()})
    s_int = s.replace("//", "/").replace("/", "//")
    return int(eval(s_int, safe_ns, {}))


def _align_up_int(val: int, align: int) -> int:
    if align <= 1:
        return int(val)
    return ((int(val) + align - 1) // align) * align


def _load_node_program_with_dtypes(node: MegaNode) -> BeanProgram:
    if node.bean_source:
        prog = parse_bean_source(node.bean_source)
    elif node.bean_path:
        prog = parse_bean_file(node.bean_path)
    else:
        raise MegaIRValidationError(f"Node {node.node_id!r} has neither bean_source nor bean_path")
    if node.dtype_map:
        new_inputs = [
            replace(p, dtype=node.dtype_map[p.name]) if p.name in node.dtype_map else p
            for p in prog.inputs
        ]
        new_outputs = [
            replace(p, dtype=node.dtype_map[p.name]) if p.name in node.dtype_map else p
            for p in prog.outputs
        ]
        prog = replace(prog, inputs=new_inputs, outputs=new_outputs)
    return prog


# ============================================================================
# Part A — P1-10: Megakernel-Native Deterministic Split-K Expansion
# ============================================================================

@dataclass(frozen=True)
class SplitKExpansionRecord:
    """Metadata describing a single Split-K node expansion inside a `MegaGraph`."""

    orig_node_id: str
    partial_node_id: str
    reduce_node_id: str
    workspace_buffer: str
    split_k: int
    split_k_mode: str
    partial_strategy: str  # "reshaped_contract" | "masked_tile_fold" | "tile_fold_sum"
    k_dim: str
    k_value: int
    workspace_shape: Tuple[DimVal, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "orig_node_id": self.orig_node_id,
            "partial_node_id": self.partial_node_id,
            "reduce_node_id": self.reduce_node_id,
            "workspace_buffer": self.workspace_buffer,
            "split_k": self.split_k,
            "split_k_mode": self.split_k_mode,
            "partial_strategy": self.partial_strategy,
            "k_dim": self.k_dim,
            "k_value": self.k_value,
            "workspace_shape": list(self.workspace_shape),
        }


def detect_node_split_k(node: MegaNode) -> Tuple[int, str]:
    """Return `(split_k, split_k_mode)` configured on `node` via `sched_overrides` or `sched_q`.

    Only returns `(sk > 1, mode)` when `split_k > 1` is explicitly requested.
    """
    sk = 1
    mode = "atomic"

    # 1. Check `sched_q` first if provided
    if node.sched_q is not None:
        try:
            from bean_sched import derive_schedule_schema
            prog = _load_node_program_with_dtypes(node)
            tp = typecheck_program(prog)
            for prune in (True, False):
                schema = derive_schedule_schema(tp, target="cuda", prune_inactive=prune)
                if len(node.sched_q) == len(schema.knobs):
                    sd = schema.unpack(list(node.sched_q))
                    for k, v in sd.items():
                        if k == "split_k" or k.endswith(".split_k"):
                            sk = int(v)
                        elif k == "split_k_mode" or k.endswith(".split_k_mode"):
                            mode = str(v)
                    break
        except Exception:
            pass

    # 2. Apply explicit `sched_overrides` on top of `sched_q`
    for k, v in node.sched_overrides.items():
        if k == "split_k" or k.endswith(".split_k"):
            sk = int(v)
        elif k == "split_k_mode" or k.endswith(".split_k_mode"):
            mode = str(v)

    return sk, mode


def graph_has_expandable_split_k(graph: MegaGraph) -> bool:
    """Fast check whether any node in `graph` requests deterministic/workspace Split-K > 1."""
    for n in graph.nodes:
        sk, mode = detect_node_split_k(n)
        if sk > 1 and mode in ("workspace", "deterministic"):
            return True
    return False


def _collect_refs_in_expr(e: Optional[Expr], out_vars: Set[str], out_tensors: Set[str]) -> None:
    if e is None:
        return
    if isinstance(e, VarRef):
        out_vars.add(e.name)
    elif isinstance(e, IndexExpr):
        out_tensors.add(e.tensor)
        for ix in e.indices:
            _collect_refs_in_expr(ix, out_vars, out_tensors)
    elif isinstance(e, UnaryOp):
        _collect_refs_in_expr(e.arg, out_vars, out_tensors)
    elif isinstance(e, BinOp):
        _collect_refs_in_expr(e.lhs, out_vars, out_tensors)
        _collect_refs_in_expr(e.rhs, out_vars, out_tensors)
    elif isinstance(e, MaskExpr):
        _collect_refs_in_expr(e.cond, out_vars, out_tensors)
        _collect_refs_in_expr(e.true_val, out_vars, out_tensors)
        _collect_refs_in_expr(e.false_val, out_vars, out_tensors)
    elif isinstance(e, LetExpr):
        for st in e.stmts:
            _collect_refs_in_stmt(st, out_vars, out_tensors)
        _collect_refs_in_expr(e.result, out_vars, out_tensors)
    elif isinstance(e, ClampExpr):
        _collect_refs_in_expr(e.expr, out_vars, out_tensors)
        _collect_refs_in_expr(e.lo, out_vars, out_tensors)
        _collect_refs_in_expr(e.hi, out_vars, out_tensors)
    elif isinstance(e, OuterExpr):
        _collect_refs_in_expr(e.lhs, out_vars, out_tensors)
        _collect_refs_in_expr(e.rhs, out_vars, out_tensors)
    elif isinstance(e, PermuteExpr):
        out_tensors.add(e.tensor)
    elif isinstance(e, ContractExpr):
        _collect_refs_in_expr(e.lhs, out_vars, out_tensors)
        _collect_refs_in_expr(e.rhs, out_vars, out_tensors)
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            _collect_refs_in_expr(el, out_vars, out_tensors)
    elif isinstance(e, TileFoldExpr):
        for st in e.body_stmts:
            _collect_refs_in_stmt(st, out_vars, out_tensors)
        _collect_refs_in_expr(e.result, out_vars, out_tensors)
    elif isinstance(e, ScanFoldExpr):
        for st in e.body_stmts:
            _collect_refs_in_stmt(st, out_vars, out_tensors)
        _collect_refs_in_expr(e.result, out_vars, out_tensors)
        _collect_refs_in_expr(e.reset_cond, out_vars, out_tensors)
    elif isinstance(e, SafeIdxExpr):
        _collect_refs_in_expr(e.expr, out_vars, out_tensors)
    elif isinstance(e, GatherExpr):
        out_tensors.add(e.tensor)
        for ix in e.indices:
            _collect_refs_in_expr(ix, out_vars, out_tensors)
    elif isinstance(e, PopOpExpr):
        out_tensors.add(e.tensor)
        _collect_refs_in_expr(e.arg, out_vars, out_tensors)
    elif isinstance(e, OracleCallExpr):
        _collect_refs_in_expr(e.arg, out_vars, out_tensors)
    elif isinstance(e, RandExpr):
        _collect_refs_in_expr(e.seed, out_vars, out_tensors)
        _collect_refs_in_expr(e.stream, out_vars, out_tensors)
        _collect_refs_in_expr(e.step, out_vars, out_tensors)
    elif isinstance(e, SortExpr):
        _collect_refs_in_expr(e.expr, out_vars, out_tensors)


def _collect_refs_in_stmt(st: Stmt, out_vars: Set[str], out_tensors: Set[str]) -> None:
    if isinstance(st, LetStmt):
        _collect_refs_in_expr(st.rhs, out_vars, out_tensors)
    elif isinstance(st, StoreStmt):
        for ix in st.indices:
            _collect_refs_in_expr(ix, out_vars, out_tensors)
        _collect_refs_in_expr(st.rhs, out_vars, out_tensors)
    elif isinstance(st, (ParStmt, ForStmt)):
        for sub in st.body:
            _collect_refs_in_stmt(sub, out_vars, out_tensors)
    elif isinstance(st, IfStmt):
        _collect_refs_in_expr(st.cond, out_vars, out_tensors)
        for sub in st.then_body:
            _collect_refs_in_stmt(sub, out_vars, out_tensors)
        for sub in st.else_body:
            _collect_refs_in_stmt(sub, out_vars, out_tensors)


def _find_contracts_in_expr(e: Optional[Expr], out: List[ContractExpr]) -> None:
    if e is None:
        return
    if isinstance(e, ContractExpr):
        out.append(e)
        return
    if isinstance(e, UnaryOp):
        _find_contracts_in_expr(e.arg, out)
    elif isinstance(e, BinOp):
        _find_contracts_in_expr(e.lhs, out)
        _find_contracts_in_expr(e.rhs, out)
    elif isinstance(e, MaskExpr):
        _find_contracts_in_expr(e.cond, out)
        _find_contracts_in_expr(e.true_val, out)
        _find_contracts_in_expr(e.false_val, out)
    elif isinstance(e, LetExpr):
        for st in e.stmts:
            if isinstance(st, LetStmt):
                _find_contracts_in_expr(st.rhs, out)
        _find_contracts_in_expr(e.result, out)
    elif isinstance(e, ClampExpr):
        _find_contracts_in_expr(e.expr, out)
        _find_contracts_in_expr(e.lo, out)
        _find_contracts_in_expr(e.hi, out)
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            _find_contracts_in_expr(el, out)


def _replace_contract_in_expr(e: Expr, target_cid: str, repl: Expr) -> Expr:
    if isinstance(e, ContractExpr):
        return copy.deepcopy(repl) if e.node_id == target_cid else e
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _replace_contract_in_expr(e.arg, target_cid, repl))
    if isinstance(e, BinOp):
        return BinOp(
            e.op,
            _replace_contract_in_expr(e.lhs, target_cid, repl),
            _replace_contract_in_expr(e.rhs, target_cid, repl),
        )
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _replace_contract_in_expr(e.cond, target_cid, repl),
            _replace_contract_in_expr(e.true_val, target_cid, repl),
            _replace_contract_in_expr(e.false_val, target_cid, repl),
        )
    if isinstance(e, LetExpr):
        new_stmts = [
            LetStmt(list(s.targets), _replace_contract_in_expr(s.rhs, target_cid, repl))
            for s in e.stmts
        ]
        return LetExpr(new_stmts, _replace_contract_in_expr(e.result, target_cid, repl))
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _replace_contract_in_expr(e.expr, target_cid, repl),
            _replace_contract_in_expr(e.lo, target_cid, repl),
            _replace_contract_in_expr(e.hi, target_cid, repl),
        )
    if isinstance(e, TupleExpr):
        return TupleExpr([_replace_contract_in_expr(el, target_cid, repl) for el in e.elems])
    return e


def _fresh_name(base: str, taken: Set[str]) -> str:
    if base not in taken:
        taken.add(base)
        return base
    i = 0
    while f"{base}_{i}" in taken:
        i += 1
    nm = f"{base}_{i}"
    taken.add(nm)
    return nm


def _extract_par_nest(body: Sequence[Stmt]) -> Tuple[List[LetStmt], List[ParStmt], List[Stmt]]:
    """Extract `(leading_lets, par_chain, inner_body)` for a pure nested `par` program."""
    leading: List[LetStmt] = []
    cur_stmts = list(body)
    idx = 0
    while idx < len(cur_stmts) and isinstance(cur_stmts[idx], LetStmt):
        leading.append(cur_stmts[idx])  # type: ignore[arg-type]
        idx += 1
    if idx != len(cur_stmts) - 1 or not isinstance(cur_stmts[idx], ParStmt):
        raise MegaIRValidationError(
            "Split-K expansion requires a single nested `par` loop chain in the kernel body"
        )
    par_chain: List[ParStmt] = []
    p: ParStmt = cur_stmts[idx]  # type: ignore[assignment]
    while True:
        par_chain.append(p)
        if len(p.body) == 1 and isinstance(p.body[0], ParStmt):
            p = p.body[0]
        else:
            break
    if len(par_chain) < 2:
        raise MegaIRValidationError(
            f"Split-K expansion requires at least 2 nested `par` loops, found {len(par_chain)}"
        )
    return leading, par_chain, list(p.body)


def _wrap_par_chain(pars: Sequence[Tuple[str, str, str]], inner_body: List[Stmt]) -> List[Stmt]:
    """Wrap `inner_body` inside nested `ParStmt(nid, var, bound, ...)` from outermost to innermost."""
    cur: List[Stmt] = inner_body
    for nid, var, bound in reversed(pars):
        cur = [ParStmt(nid, var, bound, cur)]
    return cur


def _build_splitk_pair_for_node(
    node: MegaNode,
    split_k: int,
    split_k_mode: str,
    dims: Dict[str, int],
    existing_buf_names: Set[str],
    existing_op_names: Set[str],
) -> Tuple[MegaBuffer, MegaNode, MegaNode, SplitKExpansionRecord]:
    """Build `(ws_buffer, partial_node, reduce_node, expansion_record)` for a single Split-K `MegaNode`."""
    prog = _load_node_program_with_dtypes(node)
    tp = typecheck_program(prog)
    leading_lets, par_chain, inner_body = _extract_par_nest(prog.body)

    if prog.states or prog.oracles:
        raise MegaIRValidationError(
            f"Split-K expansion does not support stateful/oracle programs (node {node.node_id!r})"
        )

    # Reject atomic stores inside Split-K workspace expansion
    for st in inner_body:
        if isinstance(st, StoreStmt) and st.is_atomic:
            raise MegaIRValidationError(
                f"Split-K deterministic workspace expansion does not support atomic store on {st.target!r}",
                node_id=node.node_id,
            )

    in_map = {p.name: p for p in prog.inputs}
    taken_syms: Set[str] = (
        set(prog.dim_symbols())
        | {p.name for p in prog.all_params()}
        | {p.var for p in par_chain}
    )
    for st in leading_lets:
        taken_syms.update(st.targets)
    for st in inner_body:
        if isinstance(st, LetStmt):
            taken_syms.update(st.targets)

    sk_dim = _fresh_name("SK", taken_syms)
    kc_dim = _fresh_name("KC", taken_syms)
    s_var = _fresh_name("_sk_s", taken_syms)
    ws_param_name = _fresh_name("_sk_ws", taken_syms)
    sum_var = _fresh_name("_sk_sum", taken_syms)

    batch_pars = par_chain[:-2]
    m_par = par_chain[-2]
    n_par = par_chain[-1]

    # Detect contraction kind: Case A (`ContractExpr`) or Case B (`TileFoldExpr(..., monoid="Sum")`)
    contracts: List[ContractExpr] = []
    for st in inner_body:
        if isinstance(st, LetStmt):
            _find_contracts_in_expr(st.rhs, contracts)
        elif isinstance(st, StoreStmt):
            _find_contracts_in_expr(st.rhs, contracts)

    tile_fold_idx: Optional[int] = None
    tile_fold_stmt: Optional[LetStmt] = None
    if len(contracts) == 0:
        for i, st in enumerate(inner_body):
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and st.rhs.monoid == "Sum":
                if tile_fold_stmt is not None:
                    raise MegaIRValidationError(
                        f"Split-K expansion requires exactly 1 Sum reduction/contraction in {node.node_id!r}",
                        node_id=node.node_id,
                    )
                tile_fold_idx = i
                tile_fold_stmt = st
        if tile_fold_stmt is None:
            raise MegaIRValidationError(
                f"Node {node.node_id!r} requests split_k={split_k} ({split_k_mode}) but contains "
                f"neither a single contract() nor a Sum tile_fold reduction",
                node_id=node.node_id,
            )
    elif len(contracts) > 1:
        raise MegaIRValidationError(
            f"Node {node.node_id!r} contains {len(contracts)} contract() ops; Split-K expansion supports 1",
            node_id=node.node_id,
        )

    # Workspace shape in partial & reduce `.bean`: [*batch_bounds, sk_dim, m_bound, n_bound]
    ws_bean_shape = [bp.bound for bp in batch_pars] + [sk_dim, m_par.bound, n_par.bound]
    ws_buf_name = _fresh_name(f"__sk_ws_{node.node_id}", existing_buf_names)

    def _map_dim_to_graph(d: str) -> DimVal:
        if d == sk_dim:
            return int(split_k)
        if d in node.dim_bindings:
            return node.dim_bindings[d]
        return d

    ws_graph_shape: Tuple[DimVal, ...] = tuple(_map_dim_to_graph(d) for d in ws_bean_shape)
    ws_buffer = MegaBuffer(
        name=ws_buf_name,
        dtype="f32",
        shape=ws_graph_shape,
        kind="scratch",
        layout="row_major",
        owner="megakernel",
        alignment_bytes=128,
    )

    ws_out_param = Param(ws_param_name, "f32", list(ws_bean_shape), is_output=True)
    ws_in_param = Param(ws_param_name, "f32", list(ws_bean_shape), is_output=False)
    ws_store_indices: List[Expr] = (
        [VarRef(bp.var) for bp in batch_pars] + [VarRef(s_var), VarRef(m_par.var), VarRef(n_par.var)]
    )

    # =========================================================================
    # Build PARTIAL program (`<nid>__splitk_partial`)
    # =========================================================================
    partial_op_base = f"{node.op_name}_sk{split_k}_partial"
    partial_op_name = _fresh_name(partial_op_base, existing_op_names)
    reduce_op_base = f"{node.op_name}_sk{split_k}_reduce"
    reduce_op_name = _fresh_name(reduce_op_base, existing_op_names)

    partial_dim_bindings: Dict[str, DimVal] = {}
    partial_scalar_bindings: Dict[str, DimVal] = {}
    partial_in_bindings: Dict[str, BufferBinding] = {}
    partial_strategy: str = ""
    k_dim: str = ""
    k_val: int = 0

    if len(contracts) == 1:
        c0 = contracts[0]
        assert isinstance(c0.lhs, IndexExpr) and isinstance(c0.rhs, IndexExpr)
        lhs_p = in_map[c0.lhs.tensor]
        rhs_p = in_map[c0.rhs.tensor]
        k_dim = lhs_p.shape[-1]
        k_graph_expr = node.dim_bindings.get(k_dim, k_dim)
        k_val = _eval_dim_val(k_graph_expr, dims)
        if k_val <= 0:
            raise MegaIRValidationError(f"Non-positive contraction dim {k_dim}={k_val}", node_id=node.node_id)

        # Collect any inner_body lets required to compute c0.lhs / c0.rhs indices
        idx_vars: Set[str] = set()
        idx_tensors: Set[str] = set()
        for ix in list(c0.lhs.indices) + list(c0.rhs.indices):
            _collect_refs_in_expr(ix, idx_vars, idx_tensors)
        pre_lets: List[LetStmt] = []
        for st in inner_body:
            if isinstance(st, LetStmt):
                c_in_st: List[ContractExpr] = []
                _find_contracts_in_expr(st.rhs, c_in_st)
                if c_in_st:
                    break
                if any(t in idx_vars for t in st.targets):
                    pre_lets.append(copy.deepcopy(st))
                    _collect_refs_in_expr(st.rhs, idx_vars, idx_tensors)

        needed_in_names: List[str] = []
        for nm in [c0.lhs.tensor, c0.rhs.tensor] + sorted(idx_tensors) + sorted(idx_vars):
            if nm in in_map and nm not in needed_in_names:
                needed_in_names.append(nm)

        if (k_val % split_k) == 0 and k_val >= split_k:
            # Fast path: exact reshaped [..., SK, KC] tiled GEMM / TC-MMA contraction!
            partial_strategy = "reshaped_contract"
            partial_inputs: List[Param] = []
            for p in prog.inputs:
                if p.name not in needed_in_names:
                    continue
                if p.name in (c0.lhs.tensor, c0.rhs.tensor):
                    new_sh = list(p.shape[:-1]) + [sk_dim, kc_dim]
                    partial_inputs.append(Param(p.name, p.dtype, new_sh, is_output=False))
                else:
                    partial_inputs.append(copy.deepcopy(p))
            new_lhs = IndexExpr(
                c0.lhs.tensor,
                [copy.deepcopy(ix) for ix in c0.lhs.indices[:-1]] + [VarRef(s_var), None],
                transposed=c0.lhs.transposed,
            )
            new_rhs = IndexExpr(
                c0.rhs.tensor,
                [copy.deepcopy(ix) for ix in c0.rhs.indices[:-1]] + [VarRef(s_var), None],
                transposed=c0.rhs.transposed,
            )
            partial_inner: List[Stmt] = pre_lets + [
                StoreStmt("s0", ws_param_name, ws_store_indices, ContractExpr("c0", new_lhs, new_rhs), is_atomic=False)
            ]
            partial_pars: List[Tuple[str, str, str]] = []
            p_ctr = 0
            for bp in batch_pars:
                partial_pars.append((f"p{p_ctr}", bp.var, bp.bound))
                p_ctr += 1
            partial_pars.append((f"p{p_ctr}", s_var, sk_dim)); p_ctr += 1
            partial_pars.append((f"p{p_ctr}", m_par.var, m_par.bound)); p_ctr += 1
            partial_pars.append((f"p{p_ctr}", n_par.var, n_par.bound)); p_ctr += 1

            partial_prog = BeanProgram(
                name=partial_op_name,
                inputs=partial_inputs,
                outputs=[ws_out_param],
                body=list(leading_lets) + _wrap_par_chain(partial_pars, partial_inner),
            )
            for d in partial_prog.dim_symbols():
                if d == sk_dim:
                    partial_dim_bindings[d] = int(split_k)
                elif d == kc_dim:
                    if isinstance(k_graph_expr, int):
                        partial_dim_bindings[d] = k_val // split_k
                    else:
                        partial_dim_bindings[d] = f"({k_graph_expr} / {split_k})"
                else:
                    partial_dim_bindings[d] = node.dim_bindings.get(d, d)
        else:
            # Arbitrary non-divisible K: exact masked tile_fold over [k0, k1)
            partial_strategy = "masked_tile_fold"
            partial_inputs = [copy.deepcopy(p) for p in prog.inputs if p.name in needed_in_names]
            k_var = _fresh_name("_sk_k", taken_syms)
            k_chunk_var = _fresh_name("_sk_chunk", taken_syms)
            k0_var = _fresh_name("_sk_k0", taken_syms)
            k1_var = _fresh_name("_sk_k1", taken_syms)
            acc_var = _fresh_name("_sk_acc", taken_syms)

            lhs_elem = IndexExpr(
                c0.lhs.tensor,
                [copy.deepcopy(ix) for ix in c0.lhs.indices[:-1]] + [VarRef(k_var)],
                transposed=False,
            )
            rhs_elem = IndexExpr(
                c0.rhs.tensor,
                [copy.deepcopy(ix) for ix in c0.rhs.indices[:-1]] + [VarRef(k_var)],
                transposed=False,
            )
            cond_e = BinOp(
                "&&",
                BinOp(">=", VarRef(k_var), VarRef(k0_var)),
                BinOp("<", VarRef(k_var), VarRef(k1_var)),
            )
            fold_e = TileFoldExpr(
                node_id="f0",
                var=k_var,
                bound=k_dim,
                monoid="Sum",
                body_stmts=[],
                result=MaskExpr(cond_e, BinOp("*", lhs_elem, rhs_elem), NumLit(0.0)),
            )
            partial_inner = pre_lets + [
                LetStmt([k_chunk_var], BinOp("floordiv", BinOp("-", BinOp("+", VarRef(k_dim), VarRef(sk_dim)), NumLit(1)), VarRef(sk_dim))),
                LetStmt([k0_var], BinOp("*", VarRef(s_var), VarRef(k_chunk_var))),
                LetStmt([k1_var], BinOp("min", VarRef(k_dim), BinOp("+", VarRef(k0_var), VarRef(k_chunk_var)))),
                LetStmt([acc_var], fold_e),
                StoreStmt("s0", ws_param_name, ws_store_indices, VarRef(acc_var), is_atomic=False),
            ]
            partial_pars = []
            p_ctr = 0
            for bp in batch_pars:
                partial_pars.append((f"p{p_ctr}", bp.var, bp.bound))
                p_ctr += 1
            partial_pars.append((f"p{p_ctr}", s_var, sk_dim)); p_ctr += 1
            partial_pars.append((f"p{p_ctr}", m_par.var, m_par.bound)); p_ctr += 1
            partial_pars.append((f"p{p_ctr}", n_par.var, n_par.bound)); p_ctr += 1

            partial_prog = BeanProgram(
                name=partial_op_name,
                inputs=partial_inputs,
                outputs=[ws_out_param],
                body=list(leading_lets) + _wrap_par_chain(partial_pars, partial_inner),
            )
            for d in partial_prog.dim_symbols():
                if d == sk_dim:
                    partial_dim_bindings[d] = int(split_k)
                else:
                    partial_dim_bindings[d] = node.dim_bindings.get(d, d)

        for p in partial_prog.inputs:
            if not p.shape:
                if p.name in node.scalar_bindings:
                    partial_scalar_bindings[p.name] = node.scalar_bindings[p.name]
            elif p.name in node.input_bindings:
                partial_in_bindings[p.name] = node.input_bindings[p.name]
    else:
        # Case B: Non-trailing `tile_fold k in 0..K using Sum { ... }` (e.g. dW training GEMM!)
        assert tile_fold_stmt is not None and tile_fold_idx is not None
        tf = tile_fold_stmt.rhs
        assert isinstance(tf, TileFoldExpr)
        partial_strategy = "tile_fold_sum"
        k_dim = tf.bound
        k_graph_expr = node.dim_bindings.get(k_dim, k_dim)
        k_val = _eval_dim_val(k_graph_expr, dims)
        if k_val <= 0:
            raise MegaIRValidationError(f"Non-positive reduction dim {k_dim}={k_val}", node_id=node.node_id)

        pre_lets = [copy.deepcopy(st) for st in inner_body[:tile_fold_idx] if isinstance(st, LetStmt)]
        tf_vars: Set[str] = set()
        tf_tensors: Set[str] = set()
        for st in pre_lets:
            _collect_refs_in_stmt(st, tf_vars, tf_tensors)
        _collect_refs_in_expr(tf, tf_vars, tf_tensors)

        needed_in_names = [
            p.name for p in prog.inputs if (p.name in tf_tensors or p.name in tf_vars)
        ]
        partial_inputs = [copy.deepcopy(p) for p in prog.inputs if p.name in needed_in_names]

        k_chunk_var = _fresh_name("_sk_chunk", taken_syms)
        k0_var = _fresh_name("_sk_k0", taken_syms)
        k1_var = _fresh_name("_sk_k1", taken_syms)
        acc_var = _fresh_name("_sk_acc", taken_syms)

        cond_e = BinOp(
            "&&",
            BinOp(">=", VarRef(tf.var), VarRef(k0_var)),
            BinOp("<", VarRef(tf.var), VarRef(k1_var)),
        )
        sliced_tf = TileFoldExpr(
            node_id="f0",
            var=tf.var,
            bound=tf.bound,
            monoid="Sum",
            body_stmts=copy.deepcopy(tf.body_stmts),
            result=MaskExpr(cond_e, copy.deepcopy(tf.result), NumLit(0.0)),
        )
        partial_inner = pre_lets + [
            LetStmt([k_chunk_var], BinOp("floordiv", BinOp("-", BinOp("+", VarRef(k_dim), VarRef(sk_dim)), NumLit(1)), VarRef(sk_dim))),
            LetStmt([k0_var], BinOp("*", VarRef(s_var), VarRef(k_chunk_var))),
            LetStmt([k1_var], BinOp("min", VarRef(k_dim), BinOp("+", VarRef(k0_var), VarRef(k_chunk_var)))),
            LetStmt([acc_var], sliced_tf),
            StoreStmt("s0", ws_param_name, ws_store_indices, VarRef(acc_var), is_atomic=False),
        ]
        partial_pars = []
        p_ctr = 0
        for bp in batch_pars:
            partial_pars.append((f"p{p_ctr}", bp.var, bp.bound))
            p_ctr += 1
        partial_pars.append((f"p{p_ctr}", s_var, sk_dim)); p_ctr += 1
        partial_pars.append((f"p{p_ctr}", m_par.var, m_par.bound)); p_ctr += 1
        partial_pars.append((f"p{p_ctr}", n_par.var, n_par.bound)); p_ctr += 1

        partial_prog = BeanProgram(
            name=partial_op_name,
            inputs=partial_inputs,
            outputs=[ws_out_param],
            body=list(leading_lets) + _wrap_par_chain(partial_pars, partial_inner),
        )
        for d in partial_prog.dim_symbols():
            if d == sk_dim:
                partial_dim_bindings[d] = int(split_k)
            else:
                partial_dim_bindings[d] = node.dim_bindings.get(d, d)
        for p in partial_prog.inputs:
            if not p.shape:
                if p.name in node.scalar_bindings:
                    partial_scalar_bindings[p.name] = node.scalar_bindings[p.name]
            elif p.name in node.input_bindings:
                partial_in_bindings[p.name] = node.input_bindings[p.name]

    # =========================================================================
    # Build DETERMINISTIC REDUCE + EPILOGUE program (`<nid>__splitk_reduce`)
    # Strict ascending sum: (((WS[..., 0, m, n] + WS[..., 1, m, n]) + ...) + WS[..., SK-1, m, n])
    # followed by the EXACT original epilogue & output dtype casts!
    # =========================================================================
    def _ws_read_at(s_idx: int) -> IndexExpr:
        return IndexExpr(
            ws_param_name,
            [VarRef(bp.var) for bp in batch_pars]
            + [SafeIdxExpr("clamp_idx", NumLit(s_idx), sk_dim), VarRef(m_par.var), VarRef(n_par.var)],
            transposed=False,
        )

    asc_sum_expr: Expr = _ws_read_at(0)
    for s_idx in range(1, split_k):
        asc_sum_expr = BinOp("+", asc_sum_expr, _ws_read_at(s_idx))

    reduce_inner: List[Stmt] = [LetStmt([sum_var], asc_sum_expr)]
    if len(contracts) == 1:
        c0_id = contracts[0].node_id
        for st in inner_body:
            if isinstance(st, LetStmt):
                reduce_inner.append(
                    LetStmt(list(st.targets), _replace_contract_in_expr(copy.deepcopy(st.rhs), c0_id, VarRef(sum_var)))
                )
            elif isinstance(st, StoreStmt):
                reduce_inner.append(
                    StoreStmt(
                        st.node_id,
                        st.target,
                        [copy.deepcopy(ix) for ix in st.indices],
                        _replace_contract_in_expr(copy.deepcopy(st.rhs), c0_id, VarRef(sum_var)),
                        is_atomic=False,
                    )
                )
            else:
                reduce_inner.append(copy.deepcopy(st))
    else:
        assert tile_fold_stmt is not None and tile_fold_idx is not None
        for i, st in enumerate(inner_body):
            if i == tile_fold_idx:
                reduce_inner.append(LetStmt(list(tile_fold_stmt.targets), VarRef(sum_var)))
            else:
                reduce_inner.append(copy.deepcopy(st))

    # Determine which original inputs are STILL referenced in the reduce + epilogue body
    red_vars: Set[str] = set()
    red_tensors: Set[str] = set()
    for st in leading_lets:
        _collect_refs_in_stmt(st, red_vars, red_tensors)
    for st in reduce_inner:
        _collect_refs_in_stmt(st, red_vars, red_tensors)

    reduce_inputs: List[Param] = [ws_in_param]
    reduce_in_bindings: Dict[str, BufferBinding] = {
        ws_param_name: BufferBinding(ws_buf_name, 1),
    }
    reduce_scalar_bindings: Dict[str, DimVal] = {}
    for p in prog.inputs:
        if p.name in red_tensors or p.name in red_vars:
            reduce_inputs.append(copy.deepcopy(p))
            if not p.shape:
                if p.name in node.scalar_bindings:
                    reduce_scalar_bindings[p.name] = node.scalar_bindings[p.name]
            elif p.name in node.input_bindings:
                reduce_in_bindings[p.name] = node.input_bindings[p.name]

    reduce_pars: List[Tuple[str, str, str]] = [
        (f"p{i}", p.var, p.bound) for i, p in enumerate(par_chain)
    ]
    reduce_prog = BeanProgram(
        name=reduce_op_name,
        inputs=reduce_inputs,
        outputs=[copy.deepcopy(o) for o in prog.outputs],
        body=list(leading_lets) + _wrap_par_chain(reduce_pars, reduce_inner),
    )
    reduce_dim_bindings: Dict[str, DimVal] = {}
    for d in reduce_prog.dim_symbols():
        if d == sk_dim:
            reduce_dim_bindings[d] = int(split_k)
        else:
            reduce_dim_bindings[d] = node.dim_bindings.get(d, d)

    partial_src = format_bean(partial_prog)
    reduce_src = format_bean(reduce_prog)

    # Validate both synthesized programs typecheck cleanly before emitting!
    typecheck_program(parse_bean_source(partial_src))
    typecheck_program(parse_bean_source(reduce_src))

    # Build cleaned non-split_k schedule overrides for partial node (stripping split_k/split_k_mode!)
    partial_sched_ov: Dict[str, Any] = {}
    for k, v in node.sched_overrides.items():
        if k == "split_k" or k.endswith(".split_k") or k == "split_k_mode" or k.endswith(".split_k_mode"):
            continue
        # Only forward compatible contraction/tile overrides when using reshaped_contract
        if partial_strategy == "reshaped_contract":
            if k.startswith("c0.") and k not in ("c0.split_k", "c0.split_k_mode", "c0.skinny_gemv"):
                partial_sched_ov[k] = v

    partial_nid = f"{node.node_id}__splitk_partial"
    reduce_nid = f"{node.node_id}__splitk_reduce"

    partial_node = MegaNode(
        node_id=partial_nid,
        op_name=partial_op_name,
        bean_source=partial_src,
        dtype_map={},
        sched_q=None,
        sched_overrides=partial_sched_ov,
        grid_dims=("auto", "auto", "auto"),
        input_bindings=partial_in_bindings,
        output_bindings={ws_param_name: BufferBinding(ws_buf_name, 1)},
        scalar_bindings=partial_scalar_bindings,
        dim_bindings=partial_dim_bindings,
        stage=node.stage,
        fp_contract=node.fp_contract,
        inline_policy=node.inline_policy,
        layer_scoped=node.layer_scoped,
        device_id=node.device_id,
    )

    reduce_node = MegaNode(
        node_id=reduce_nid,
        op_name=reduce_op_name,
        bean_source=reduce_src,
        dtype_map={},
        sched_q=None,
        sched_overrides={},
        grid_dims=("auto", "auto", "auto"),
        input_bindings=reduce_in_bindings,
        output_bindings=dict(node.output_bindings),
        scalar_bindings=reduce_scalar_bindings,
        dim_bindings=reduce_dim_bindings,
        stage=node.stage,
        fp_contract=node.fp_contract,
        inline_policy=node.inline_policy,
        layer_scoped=node.layer_scoped,
        device_id=node.device_id,
    )

    rec = SplitKExpansionRecord(
        orig_node_id=node.node_id,
        partial_node_id=partial_nid,
        reduce_node_id=reduce_nid,
        workspace_buffer=ws_buf_name,
        split_k=split_k,
        split_k_mode=split_k_mode,
        partial_strategy=partial_strategy,
        k_dim=k_dim,
        k_value=k_val,
        workspace_shape=ws_graph_shape,
    )
    return ws_buffer, partial_node, reduce_node, rec


def expand_mega_split_k(
    graph: MegaGraph,
    dims: Dict[str, int],
    *,
    return_records: bool = False,
) -> Any:
    """Expand every deterministic/workspace Split-K (`split_k > 1`) node in `graph`
    into a first-class 2-stage deterministic pair (`<nid>__splitk_partial` -> `<nid>__splitk_reduce`).

    Idempotent: if no node configures `split_k > 1` with `split_k_mode in ("workspace", "deterministic")`,
    returns `graph` unchanged (or `(graph, [])` when `return_records=True`).
    """
    graph.validate()

    # Check which nodes need expansion
    to_expand: Dict[str, Tuple[int, str]] = {}
    for n in graph.nodes:
        sk, mode = detect_node_split_k(n)
        if sk > 1 and mode in ("workspace", "deterministic"):
            to_expand[n.node_id] = (sk, mode)

    if not to_expand:
        return (graph, []) if return_records else graph

    existing_buf_names: Set[str] = {b.name for b in graph.buffers}
    existing_op_names: Set[str] = {n.op_name for n in graph.nodes}
    existing_edge_ids: Set[str] = {e.edge_id for e in graph.edges}

    new_buffers: List[MegaBuffer] = list(graph.buffers)
    new_nodes: List[MegaNode] = []
    records: List[SplitKExpansionRecord] = []
    # Map orig_nid -> (partial_node, reduce_node, ws_buf_name)
    expanded_map: Dict[str, Tuple[MegaNode, MegaNode, str]] = {}

    for n in graph.nodes:
        if n.node_id not in to_expand:
            new_nodes.append(n)
            continue
        sk, mode = to_expand[n.node_id]
        ws_buf, p_node, r_node, rec = _build_splitk_pair_for_node(
            n, sk, mode, dims, existing_buf_names, existing_op_names
        )
        new_buffers.append(ws_buf)
        new_nodes.append(p_node)
        new_nodes.append(r_node)
        records.append(rec)
        expanded_map[n.node_id] = (p_node, r_node, ws_buf.name)

    def _node_reads(nd: MegaNode, buf: str, ver: int) -> bool:
        return any(b.buffer == buf and b.version == ver for b in nd.input_bindings.values())

    def _node_writes(nd: MegaNode, buf: str, ver: int) -> bool:
        return any(b.buffer == buf and b.version == ver for b in nd.output_bindings.values())

    def _node_writes_gt(nd: MegaNode, buf: str, ver: int) -> bool:
        return any(b.buffer == buf and b.version > ver for b in nd.output_bindings.values())

    # Rewire all original edges & insert exact `tile_dep` partial -> reduce edges
    new_edges: List[MegaEdge] = []
    for e in graph.edges:
        src_exp = expanded_map.get(e.src_node)
        dst_exp = expanded_map.get(e.dst_node)

        # Determine source endpoints
        src_targets: List[str] = []
        if src_exp is None:
            src_targets = [e.src_node]
        else:
            p_src, r_src, _ = src_exp
            if e.dep_kind in ("raw", "waw"):
                if _node_writes(r_src, e.buffer, e.version):
                    src_targets.append(r_src.node_id)
                elif _node_writes(p_src, e.buffer, e.version):
                    src_targets.append(p_src.node_id)
            else:  # war
                if _node_reads(p_src, e.buffer, e.version):
                    src_targets.append(p_src.node_id)
                if _node_reads(r_src, e.buffer, e.version):
                    src_targets.append(r_src.node_id)

        # Determine destination endpoints
        dst_targets: List[Tuple[str, bool]] = []  # (dst_nid, force_tile_dep)
        if dst_exp is None:
            dst_targets = [(e.dst_node, False)]
        else:
            p_dst, r_dst, _ = dst_exp
            if e.dep_kind == "raw":
                if _node_reads(p_dst, e.buffer, e.version):
                    # Partial has grid_z = SK -> never matches upstream non-splitk tile_local grid
                    dst_targets.append((p_dst.node_id, True))
                if _node_reads(r_dst, e.buffer, e.version):
                    dst_targets.append((r_dst.node_id, False))
            else:  # war / waw
                if _node_writes_gt(r_dst, e.buffer, e.version):
                    dst_targets.append((r_dst.node_id, False))
                elif _node_writes_gt(p_dst, e.buffer, e.version):
                    dst_targets.append((p_dst.node_id, True))

        # Emit rewired edges (preserving original edge_id for the first pair)
        first = True
        for s_nid in src_targets:
            for d_nid, force_dep in dst_targets:
                eid = e.edge_id if first else _fresh_name(f"{e.edge_id}__sk", existing_edge_ids)
                first = False
                ekind = "tile_dep" if (force_dep or e.kind == "tile_dep") else e.kind
                new_edges.append(replace(e, edge_id=eid, src_node=s_nid, dst_node=d_nid, kind=ekind))

    # Add exact `tile_dep` edge (`partial -> reduce`) for every expanded Split-K pair
    for rec in records:
        eid = _fresh_name(f"e__{rec.orig_node_id}__splitk", existing_edge_ids)
        new_edges.append(
            MegaEdge(
                edge_id=eid,
                src_node=rec.partial_node_id,
                dst_node=rec.reduce_node_id,
                kind="tile_dep",
                buffer=rec.workspace_buffer,
                version=1,
            )
        )

    # Preserve MegaLayerLoop membership by replacing `orig_nid` with `(partial_nid, reduce_nid)`
    new_layer_loops: List[MegaLayerLoop] = []
    for lp in graph.layer_loops:
        new_body: List[str] = []
        for nid in lp.body_node_ids:
            if nid in expanded_map:
                p_n, r_n, _ = expanded_map[nid]
                new_body.append(p_n.node_id)
                new_body.append(r_n.node_id)
            else:
                new_body.append(nid)
        new_layer_loops.append(replace(lp, body_node_ids=tuple(new_body)))

    # Preserve MegaParamTableLoop membership if any
    new_pt_loops = []
    for pt in graph.param_table_loops:
        new_body = []
        for nid in pt.body_node_ids:
            if nid in expanded_map:
                p_n, r_n, _ = expanded_map[nid]
                new_body.append(p_n.node_id)
                new_body.append(r_n.node_id)
            else:
                new_body.append(nid)
        new_pt_loops.append(replace(pt, body_node_ids=tuple(new_body)))

    prev_exps = dict(graph.metadata.get("split_k_expansions", {}))
    for rec in records:
        prev_exps[rec.orig_node_id] = rec.to_dict()

    out_graph = MegaGraph(
        name=graph.name,
        buffers=new_buffers,
        nodes=new_nodes,
        edges=new_edges,
        dim_args=graph.dim_args,
        layer_loops=new_layer_loops,
        param_table_loops=new_pt_loops,
        version=graph.version,
        metadata={
            **graph.metadata,
            "split_k_expansions": prev_exps,
        },
    )
    out_graph.validate()
    return (out_graph, records) if return_records else out_graph


# ============================================================================
# Part B — P1-12: Cross-GEMM Tile-Local SMEM Handoff Analysis Helpers
# ============================================================================

def check_handoff_layout_dtype_compat(
    prod_node: MegaNode,
    prod_km: Any,
    prod_param: str,
    cons_entries: Sequence[Tuple[MegaNode, Any, str]],
    buf: MegaBuffer,
    dims: Dict[str, int],
) -> Tuple[bool, str]:
    """Formally verify layout, contiguous strides, and exact dtype compatibility for SMEM handoff."""
    if buf.layout != "row_major":
        return False, f"incompatible_buffer_layout:{buf.layout}"

    # Verify strides (if explicitly specified) match contiguous row-major layout
    if buf.strides is not None:
        try:
            shape_vals = [_eval_dim_val(s, dims) for s in buf.shape]
            stride_vals = [_eval_dim_val(st, dims) for st in buf.strides]
            expected_strides: List[int] = [1] * len(shape_vals)
            acc = 1
            for i in range(len(shape_vals) - 1, -1, -1):
                expected_strides[i] = acc
                acc *= max(1, shape_vals[i])
            if stride_vals != expected_strides:
                return False, "non_contiguous_buffer_strides"
        except Exception:
            return False, "unverifiable_buffer_strides"

    # Verify exact dtype agreement across buffer, producer param, and ALL consumer params
    prod_p_obj = next((p for p in prod_km.params if p.name == prod_param), None)
    if prod_p_obj is None or prod_p_obj.dtype != buf.dtype:
        return False, "producer_dtype_mismatch"
    for _c_node, c_km, c_param in cons_entries:
        cp_obj = next((p for p in c_km.params if p.name == c_param), None)
        if cp_obj is None or cp_obj.dtype != buf.dtype:
            return False, "consumer_dtype_mismatch"

    return True, ""


def _param_uses_decl_ptr_or_vec_pack(km: Any, param_name: str) -> Tuple[bool, int]:
    """Return `(uses_decl_ptr, max_vec_width)` for `param_name` inside `km`."""
    from bean_kir import KDeclPtr, KIf, KLoop, KTileScan, KVecLoadPack, KVecStorePack

    uses_decl = [False]
    max_vw = [1]

    def _walk(stmts: Sequence[Any]) -> None:
        for st in stmts:
            if isinstance(st, KDeclPtr) and st.base_tensor == param_name:
                uses_decl[0] = True
            elif isinstance(st, (KVecLoadPack, KVecStorePack)) and st.tensor == param_name:
                max_vw[0] = max(max_vw[0], int(getattr(st, "vec_width", 1) or getattr(st, "width", 1)))
            elif isinstance(st, KLoop):
                _walk(st.body)
            elif isinstance(st, KIf):
                _walk(st.then_body)
                _walk(st.else_body)
            elif isinstance(st, KTileScan):
                _walk(st.body_stmts)
                _walk(st.epilogue_stmts)

    _walk(km.body)
    return uses_decl[0], max_vw[0]


def detect_compact_2d_smem_geometry(
    prod_km: Any,
    prod_node: MegaNode,
    prod_param: str,
    cons_entries: Sequence[Tuple[MegaNode, Any, str]],
    buffer_name: str,
    bmap: Dict[str, MegaBuffer],
    phys_buf_ids: Dict[str, int],
    dims: Dict[str, int],
    grid_val: Tuple[int, int, int],
    p_coeffs: Tuple[int, int, int],
    p_lo: int,
    raw_flat_bytes: int,
    shape_dims: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Detect and formally prove compact 2D strided SMEM sub-tile packing (`[BM, BN]`).

    For 2D GEMM -> Epilogue / SwiGLU / Residual Add, a tile `[BM=16, BN=8]` inside a
    matrix `[M, N]` spans `(BM - 1) * N + BN` elements in linear GMEM (e.g. 240 KiB
    when `N = 4096`), even though only `BM * BN = 128` elements (`512 B`) are touched!

    Maps every tile-relative linear offset `rel = off - base` via the exact bijection:
        `packed = (rel / row_stride_elems) * packed_w_elems + (rel % row_stride_elems)`
    whenever proven safe across tile `(0,0,0)`, neighbor tiles, and boundary tile
    `(gx-1, gy-1, gz-1)`. Returns `None` if flat 1D slicing is already tight or 2D
    packing cannot be proven exact.
    """
    from bean_mega_footprint import derive_tile_memory_footprints

    buf = bmap[buffer_name]
    elem_b = max(1, buf.elem_bytes)
    alias_off = buf.alias_byte_offset if buf.alias_of is not None else 0
    gx, gy, gz = grid_val

    # KDeclPtr hoists a single contiguous row pointer -> keep flat 1D slicing for KDeclPtr
    p_decl, p_vw = _param_uses_decl_ptr_or_vec_pack(prod_km, prod_param)
    if p_decl:
        return None
    max_vw = p_vw
    for _cn, c_km, cp in cons_entries:
        c_decl, c_vw = _param_uses_decl_ptr_or_vec_pack(c_km, cp)
        if c_decl:
            return None
        max_vw = max(max_vw, c_vw)

    def _tile_rel_intervals(km_x: Any, node_x: MegaNode, is_w: bool, dims_u: Dict[str, int], tc: Tuple[int, int, int], g_u: Tuple[int, int, int], coeffs_u: Tuple[int, int, int], lo_u: int) -> Optional[List[Tuple[int, int]]]:
        fps = [
            f for f in derive_tile_memory_footprints(km_x, node_x, bmap, phys_buf_ids, dims_u, tc, g_u)
            if f.buffer_name == buffer_name and f.is_write == is_w
        ]
        if not fps:
            return None
        exp_base = alias_off + tc[0] * coeffs_u[0] + tc[1] * coeffs_u[1] + tc[2] * coeffs_u[2] + lo_u
        ivs: List[Tuple[int, int]] = []
        for f in fps:
            for s, e in f.intervals():
                if s < exp_base or ((s - exp_base) % elem_b) != 0 or ((e - exp_base) % elem_b) != 0:
                    return None
                ivs.append(((s - exp_base) // elem_b, (e - exp_base) // elem_b))
        ivs.sort()
        return ivs

    p0_ivs = _tile_rel_intervals(prod_km, prod_node, True, dims, (0, 0, 0), grid_val, p_coeffs, p_lo)
    if not p0_ivs or len(p0_ivs) < 2:
        return None

    # Identify uniform row stride & row width from tile (0,0,0) intervals
    row0_s, row0_e = p0_ivs[0]
    row1_s, _row1_e = p0_ivs[1]
    if row0_s != 0:
        return None
    row_stride_e = row1_s - row0_s
    row_width_e = max(e - s for s, e in p0_ivs)
    if row_stride_e <= row_width_e or row_width_e <= 0:
        return None

    # Verify every interval in tile (0,0,0) lies on exact row pitch `r * row_stride_e + [0, row_width_e)`
    max_row = 0
    for s_e, e_e in p0_ivs:
        r = s_e // row_stride_e
        c_lo = s_e % row_stride_e
        c_hi = (e_e - 1) % row_stride_e + 1
        if (e_e - 1) // row_stride_e != r:
            return None  # Interval wraps across rows
        if c_lo < 0 or c_hi > row_width_e:
            return None
        max_row = max(max_row, r)
    num_rows = max_row + 1
    packed_w_e = _align_up_int(row_width_e, max_vw)
    compact_raw_bytes = num_rows * packed_w_e * elem_b
    compact_slice_bytes = _align_up_int(compact_raw_bytes, 16)

    if compact_slice_bytes >= _align_up_int(raw_flat_bytes, 16):
        return None  # Flat 1D slice is already as small or smaller!

    # Concrete verification across (0,0,0), neighbors, and boundary tile (gx-1, gy-1, gz-1)
    check_tiles: List[Tuple[int, int, int]] = [(0, 0, 0)]
    if gx > 1:
        check_tiles.append((1, 0, 0))
    if gy > 1:
        check_tiles.append((0, 1, 0))
    if gz > 1:
        check_tiles.append((0, 0, 1))
    if (gx - 1, gy - 1, gz - 1) not in check_tiles:
        check_tiles.append((gx - 1, gy - 1, gz - 1))

    def _verify_ivs_in_2d_box(ivs: Optional[List[Tuple[int, int]]]) -> bool:
        if not ivs:
            return False
        for s_e, e_e in ivs:
            if s_e < 0 or e_e <= s_e:
                return False
            r_s = s_e // row_stride_e
            r_e = (e_e - 1) // row_stride_e
            if r_s != r_e or r_s >= num_rows:
                return False
            c_lo = s_e % row_stride_e
            c_hi = (e_e - 1) % row_stride_e + 1
            if c_lo < 0 or c_hi > packed_w_e or c_hi > row_stride_e:
                return False
        return True

    for tc in check_tiles:
        p_ivs = _tile_rel_intervals(prod_km, prod_node, True, dims, tc, grid_val, p_coeffs, p_lo)
        if not _verify_ivs_in_2d_box(p_ivs):
            return None
        for c_node, c_km, _cp in cons_entries:
            c_ivs = _tile_rel_intervals(c_km, c_node, False, dims, tc, grid_val, p_coeffs, p_lo)
            if not _verify_ivs_in_2d_box(c_ivs):
                return None

    # Derive exact runtime-safe symbolic C++ expression for `row_stride_elems`
    stride_dep_dims: List[Tuple[str, int]] = []
    for dname in shape_dims:
        dv = int(dims[dname])
        if dv <= 1:
            continue
        d_pert = dict(dims)
        d_pert[dname] = dv + 1
        p0_p = _tile_rel_intervals(prod_km, prod_node, True, d_pert, (0, 0, 0), grid_val, p_coeffs, p_lo)
        if p0_p and len(p0_p) >= 2:
            st_p = p0_p[1][0] - p0_p[0][0]
            if st_p != row_stride_e:
                stride_dep_dims.append((dname, st_p))

    extra_guards: List[Tuple[str, str, int]] = []
    if not stride_dep_dims:
        row_stride_c_expr = f"{row_stride_e}ULL"
    elif len(stride_dep_dims) == 1:
        dn, st_p = stride_dep_dims[0]
        dv = int(dims[dn])
        if (row_stride_e % dv) == 0 and st_p == (row_stride_e // dv) * (dv + 1):
            k_fac = row_stride_e // dv
            row_stride_c_expr = f"(u64)({dn})" if k_fac == 1 else f"({k_fac}ULL * (u64)({dn}))"
        else:
            row_stride_c_expr = f"{row_stride_e}ULL"
            extra_guards.append((dn, "==", dv))
    else:
        row_stride_c_expr = f"{row_stride_e}ULL"
        for dn, _ in stride_dep_dims:
            extra_guards.append((dn, "==", int(dims[dn])))

    return {
        "packing_mode": "strided_2d",
        "slice_bytes": compact_slice_bytes,
        "raw_slice_bytes": compact_raw_bytes,
        "tile_rows": num_rows,
        "tile_cols": row_width_e,
        "packed_w_elems": packed_w_e,
        "row_stride_elems": row_stride_e,
        "row_stride_c_expr": row_stride_c_expr,
        "extra_dim_guards": extra_guards,
    }


def analyze_fusion_group_smem_lifetimes(
    group_nodes: Sequence[str],
    edges: Sequence[MegaEdge],
) -> Dict[Tuple[str, str, int], Tuple[int, int, List[str]]]:
    """Compute per-buffer `(prod_step, last_cons_step, consumer_node_ids)` within a fusion group.

    Proves single-consumer and multi-consumer read lifetimes inside a CTA fusion group
    so no slice is ever clobbered while any consumer in the group still needs it.
    """
    pos = {nid: idx for idx, nid in enumerate(group_nodes)}
    lifetimes: Dict[Tuple[str, str, int], Tuple[int, int, List[str]]] = {}
    for e in edges:
        if e.kind == "tile_local" and e.src_node in pos and e.dst_node in pos:
            key = (e.src_node, e.buffer, e.version)
            p_st = pos[e.src_node]
            c_st = pos[e.dst_node]
            if key not in lifetimes:
                lifetimes[key] = (p_st, c_st, [e.dst_node])
            else:
                lo, hi, c_list = lifetimes[key]
                if e.dst_node not in c_list:
                    c_list.append(e.dst_node)
                lifetimes[key] = (min(lo, p_st), max(hi, c_st), c_list)
    return lifetimes
