"""Semantics-Driven Typed AST -> Executable KernelIR Lowering.

ZERO operator-name checks. ZERO operator-specific templates.
Lowering inspects ONLY the typed AST structure:
  - Pattern 1 (Row-Block): 1D outer `par` with 0+ non-contract `tile_fold`s and 0+ inner `par`/stores
    (automatically handles RMSNorm+SwiGLU, LayerNorm+GELU, Online Softmax, etc.)
  - Pattern 2 (Tiled Contract-Fold): 1D outer `par` containing a `tile_fold` with 1+ `contract`s
    (automatically handles FLCE Forward, mutated FLCE, multi-contract streaming folds, etc.)
  - Pattern 3 (2D Par + Contractions): Nested `par m { par n { ... } }` with 0+ independent `contract`s
    (automatically handles Fused SwiGLU Linear, GEMM+bias+act, multi-contraction MLPs, etc.)
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Set, Tuple
from bean_ast import (
    BeanCompileError, BinOp, ContractExpr, Expr, IndexExpr, LetStmt,
    MaskExpr, NumLit, ParStmt, Stmt, StoreStmt, TileFoldExpr, TupleExpr,
    UnaryOp, VarRef,
)
from bean_typecheck import MonoidInfo, TypedProgram
from bean_kir import (
    KArrayRef, KAssign, KAvx2DotAccum, KBinOp, KBlockReduce, KCtaBarrier,
    KDeclArray, KDeclScalar, KDeclSmem, KEarlyReturn, KExpr, KFma, KIf,
    KLit, KLoadGmem, KLoadSmem, KLoop, KMonoidCombine, KMonoidInit,
    KSelect, KStmt, KStoreGmem, KStoreSmem, KUnOp, KVar, KVecLoadPack,
    KVecStorePack, KWarpReduce, KernelModule, LaunchMeta, OutputOwnership,
    SwizzleSpec,
)


# ============================================================================
# AST Introspection Helpers (Strictly Structural — Zero Operator Names!)
# ============================================================================

def find_contracts_in_expr(e: Expr) -> List[ContractExpr]:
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
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            out.extend(find_contracts_in_expr(el))
    elif isinstance(e, TileFoldExpr):
        for st in e.body_stmts:
            out.extend(find_contracts_in_stmt(st))
        out.extend(find_contracts_in_expr(e.result))
    return out


def find_contracts_in_stmt(st: Stmt) -> List[ContractExpr]:
    if isinstance(st, ParStmt):
        out: List[ContractExpr] = []
        for s in st.body:
            out.extend(find_contracts_in_stmt(s))
        return out
    if isinstance(st, LetStmt):
        return find_contracts_in_expr(st.rhs)
    if isinstance(st, StoreStmt):
        return find_contracts_in_expr(st.rhs)
    return []


def _u64_offset(shape: List[str], idx_exprs: List[KExpr]) -> KExpr:
    """Compute exact 64-bit unsigned flat offset from shape and index KExprs."""
    assert len(shape) == len(idx_exprs)
    if len(shape) == 1:
        return idx_exprs[0]
    acc = idx_exprs[0]
    for dim_s, idx_e in zip(shape[1:], idx_exprs[1:]):
        dim_k: KExpr = KLit(int(dim_s), "u64") if dim_s.isdigit() else KVar(dim_s)
        acc = KBinOp("+", KBinOp("*", acc, dim_k), idx_e)
    return acc


def _lower_expr(
    e: Expr,
    tp: TypedProgram,
    var_subst: Dict[str, KExpr],
    contract_subst: Dict[str, KExpr],
    fast_math: bool,
    vec_load_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
) -> KExpr:
    """Lower ANY scalar/tensor MathIR Expr to executable KExpr."""
    if isinstance(e, NumLit):
        return KLit(e.value, "f32")
    if isinstance(e, VarRef):
        return var_subst.get(e.name, KVar(e.name))
    if isinstance(e, ContractExpr):
        if e.node_id not in contract_subst:
            raise BeanCompileError(f"Unlowered contract node {e.node_id}")
        return contract_subst[e.node_id]
    if isinstance(e, IndexExpr):
        if vec_load_subst is not None:
            sig = (e.tensor, tuple(_idx_key(ix) for ix in e.indices))
            if sig in vec_load_subst:
                return vec_load_subst[sig]
        param = tp.input_map[e.tensor]
        kidxs = [
            _lower_expr(ix, tp, var_subst, contract_subst, fast_math, vec_load_subst)
            for ix in e.indices if ix is not None
        ]
        off = _u64_offset(param.shape, kidxs)
        return KLoadGmem(tensor=e.tensor, offset_u64=off, dtype=param.dtype)
    if isinstance(e, UnaryOp):
        arg = _lower_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        if e.op == "lift_lse":
            return arg
        ptag = "exact"
        if fast_math and e.op in ("exp", "rsqrt"):
            ptag = f"fast_{e.op}"
        return KUnOp(e.op, arg, precision_tag=ptag)
    if isinstance(e, BinOp):
        l = _lower_expr(e.lhs, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        r = _lower_expr(e.rhs, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        return KBinOp(e.op, l, r)
    if isinstance(e, MaskExpr):
        c = _lower_expr(e.cond, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        tv = _lower_expr(e.true_val, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        fv = _lower_expr(e.false_val, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        return KSelect(c, tv, fv)
    raise BeanCompileError(f"Unsupported expression in lowering: {type(e).__name__}")


def _idx_key(ix: Optional[Expr]) -> str:
    if ix is None:
        return ":"
    if isinstance(ix, VarRef):
        return ix.name
    return repr(ix)


def _monoid_component_inputs(e: Expr, minfo: MonoidInfo) -> List[Expr]:
    if minfo.input_arity == 1:
        return [e]
    assert isinstance(e, TupleExpr)
    return list(e.elems)


def _monoid_state_count(c: str) -> int:
    return 2 if c == "OnlineLSE" else 1


def _collect_contiguous_accesses(e: Expr, row_var: str, col_var: str, tp: TypedProgram) -> Optional[List[Tuple[str, Tuple[str, ...]]]]:
    """Return list of contiguous f32 tensor accesses indexed by `col_var` in last dim, or None if non-vectorizable."""
    acc: List[Tuple[str, Tuple[str, ...]]] = []

    def visit(x: Expr) -> bool:
        if isinstance(x, (NumLit, VarRef)):
            return True
        if isinstance(x, IndexExpr):
            param = tp.input_map[x.tensor]
            if param.dtype != "f32":
                return False
            keys = tuple(_idx_key(ix) for ix in x.indices)
            if len(keys) == 1 and keys[0] == col_var:
                if (x.tensor, keys) not in acc:
                    acc.append((x.tensor, keys))
                return True
            if len(keys) == 2 and keys[0] == row_var and keys[1] == col_var:
                if (x.tensor, keys) not in acc:
                    acc.append((x.tensor, keys))
                return True
            return False
        if isinstance(x, UnaryOp):
            return visit(x.arg)
        if isinstance(x, BinOp):
            return visit(x.lhs) and visit(x.rhs)
        if isinstance(x, MaskExpr):
            return visit(x.cond) and visit(x.true_val) and visit(x.false_val)
        return False

    return acc if visit(e) else None


def _collect_stmts_contiguous_accesses(
    stmts: List[Stmt], row_var: str, col_var: str, tp: TypedProgram
) -> Optional[Tuple[List[Tuple[str, Tuple[str, ...]]], List[Tuple[str, Tuple[str, ...]]]]]:
    """Check if a list of inner-par statements is cleanly vectorizable along `col_var`."""
    in_acc: List[Tuple[str, Tuple[str, ...]]] = []
    out_acc: List[Tuple[str, Tuple[str, ...]]] = []
    for st in stmts:
        if isinstance(st, LetStmt):
            res = _collect_contiguous_accesses(st.rhs, row_var, col_var, tp)
            if res is None:
                return None
            for item in res:
                if item not in in_acc:
                    in_acc.append(item)
        elif isinstance(st, StoreStmt):
            if st.is_atomic:
                return None
            op = tp.output_map[st.target]
            if op.dtype != "f32":
                return None
            keys = tuple(_idx_key(ix) for ix in st.indices)
            if not ((len(keys) == 1 and keys[0] == col_var) or (len(keys) == 2 and keys[0] == row_var and keys[1] == col_var)):
                return None
            res = _collect_contiguous_accesses(st.rhs, row_var, col_var, tp)
            if res is None:
                return None
            for item in res:
                if item not in in_acc:
                    in_acc.append(item)
            if (st.target, keys) not in out_acc:
                out_acc.append((st.target, keys))
        else:
            return None
    return (in_acc, out_acc)


def _tensor_row_base_u64(tensor: str, keys: Tuple[str, ...], row_var: str, col_dim: str) -> KExpr:
    if len(keys) == 1:
        return KLit(0, "u64")
    return KBinOp("*", KVar(f"(u64){row_var}"), KVar(f"(u64){col_dim}"))


def _collect_output_ast_exprs(tp: TypedProgram) -> List[Tuple[str, Any]]:
    """Collect (output_name, Expr) pairs directly from the parsed AST for Lean expression binding."""
    out: List[Tuple[str, Any]] = []
    let_env: Dict[str, Any] = {}

    def subst_ast(e: Expr, env: Dict[str, Any]) -> Any:
        if isinstance(e, VarRef) and e.name in env:
            return env[e.name]
        if isinstance(e, UnaryOp):
            return UnaryOp(e.op, subst_ast(e.arg, env))
        if isinstance(e, BinOp):
            return BinOp(e.op, subst_ast(e.lhs, env), subst_ast(e.rhs, env))
        if isinstance(e, MaskExpr):
            return MaskExpr(subst_ast(e.cond, env), subst_ast(e.true_val, env), subst_ast(e.false_val, env))
        if isinstance(e, TupleExpr):
            return TupleExpr([subst_ast(x, env) for x in e.elems])
        return e

    def walk(stmts: List[Stmt], env: Dict[str, Any]) -> None:
        cur = dict(env)
        for st in stmts:
            if isinstance(st, ParStmt):
                walk(st.body, cur)
            elif isinstance(st, LetStmt):
                if isinstance(st.rhs, TileFoldExpr):
                    f = st.rhs
                    fenv = dict(cur)
                    for bst in f.body_stmts:
                        if isinstance(bst, LetStmt) and len(bst.targets) == 1:
                            fenv[bst.targets[0]] = subst_ast(bst.rhs, fenv)
                    fbody = subst_ast(f.result, fenv)
                    folded = TileFoldExpr(f.node_id, f.var, f.bound, f.monoid, [], fbody)
                    for i, tgt in enumerate(st.targets):
                        cur[tgt] = VarRef(f"fold_{f.node_id}_{tgt}") if len(st.targets) > 1 else folded
                    if len(st.targets) > 1:
                        out.append((f"fold_{f.node_id}", folded))
                else:
                    cur[st.targets[0]] = subst_ast(st.rhs, cur)
            elif isinstance(st, StoreStmt):
                out.append((st.target, subst_ast(st.rhs, cur)))

    walk(tp.program.body, let_env)
    return out


# ============================================================================
# Master Semantics-Driven Lowering Entry Point
# ============================================================================

def lower_typed_program(
    tp: TypedProgram,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    """Lower ANY valid TypedProgram -> Executable KernelModule without operator-name dispatch."""
    prog = tp.program
    if len(prog.body) != 1 or not isinstance(prog.body[0], ParStmt):
        raise BeanCompileError("Top-level Bean program body must be a single `par` region")

    p0 = prog.body[0]
    contracts_all = find_contracts_in_stmt(p0)

    # Pattern 3: 2D nested `par m { par n { ... } }`
    if len(p0.body) == 1 and isinstance(p0.body[0], ParStmt):
        p1 = p0.body[0]
        # Ensure no unsupported nested tile_fold inside 2D par (yet)
        for st in p1.body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                raise BeanCompileError("tile_fold inside 2D nested par is not yet supported by KernelIR lowering")
            if isinstance(st, ParStmt):
                raise BeanCompileError("3D nested par is not yet supported by KernelIR lowering")
        return _lower_par2d(tp, p0, p1, target, sched, q_vec)

    # Pattern 2: 1D `par` with a `tile_fold` containing >= 1 `contract`
    if contracts_all:
        # Verify contracts live inside a tile_fold (not bare in 1D par)
        contract_folds = [
            st.rhs for st in p0.body
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and find_contracts_in_expr(st.rhs)
        ]
        if len(contract_folds) != 1:
            raise BeanCompileError(
                f"1D par with contractions requires exactly 1 contracting tile_fold, found {len(contract_folds)}"
            )
        return _lower_tiled_contract_fold(tp, p0, contract_folds[0], target, sched, q_vec)

    # Pattern 1: 1D `par` with 0+ non-contract `tile_fold`s and 0+ inner `par` / stores
    return _lower_row_block(tp, p0, target, sched, q_vec)


# ============================================================================
# Pattern 1: 1D Row-Block Lowering (RMSNorm+SwiGLU, LayerNorm+GELU, Softmax...)
# ============================================================================

def _lower_row_block(
    tp: TypedProgram,
    p0: ParStmt,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    prog = tp.program
    row_var = p0.var
    row_bound = p0.bound
    body: List[KStmt] = []
    smem_bytes = 0
    uses_atomic = any(
        isinstance(st, StoreStmt) and st.is_atomic
        for st in p0.body
    )

    if target == "cuda":
        blk = int(sched[f"{p0.node_id}.block_size"])
        body.append(KDeclScalar(row_var, "i32", KVar("blockIdx.x")))
        body.append(KEarlyReturn(KBinOp(">=", KVar(row_var), KVar(row_bound)), uniformity="ctaUniform"))
        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))

        # Check max state width needed for block reductions
        max_monoid_slots = 0
        for st in p0.body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                minfo = tp.monoids[st.rhs.node_id]
                max_monoid_slots = max(max_monoid_slots, minfo.state_arity)
        if max_monoid_slots > 0:
            body.append(KDeclSmem("sm_red", "f32", elems_per_stage=blk * max_monoid_slots, stages=1, dynamic=False))
            smem_bytes = blk * max_monoid_slots * 4

        for st in p0.body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                minfo = tp.monoids[f.node_id]
                fast_math = sched.get(f"{f.node_id}.math_mode", "ieee") == "fast"
                red_mode = sched.get(f"{f.node_id}.reduce_mode", "warp_shfl")
                vec_w = int(sched.get(f"{f.node_id}.vec_width", 1))
                unroll = int(sched.get(f"{f.node_id}.unroll", 1))

                # Declare local monoid state variables
                state_vars = [KVar(t) for t in st.targets]
                for t in st.targets:
                    body.append(KDeclScalar(t, "f32"))
                body.append(KMonoidInit(minfo, state_vars))

                lse_fast = fast_math and ("OnlineLSE" in minfo.components)
                # Build scalar fold iteration body
                def build_fold_iter(idx_expr: KExpr, vec_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None) -> List[KStmt]:
                    sub: List[KStmt] = []
                    vmap = {f.var: idx_expr}
                    for bst in f.body_stmts:
                        assert isinstance(bst, LetStmt)
                        sub.append(KDeclScalar(bst.targets[0], "f32",
                                               _lower_expr(bst.rhs, tp, vmap, {}, fast_math, vec_subst)))
                    comp_exprs = _monoid_component_inputs(f.result, minfo)
                    src_vars: List[KExpr] = []
                    for ci_idx, (comp, ce) in enumerate(zip(minfo.components, comp_exprs)):
                        kv = _lower_expr(ce, tp, vmap, {}, fast_math, vec_subst)
                        if comp == "OnlineLSE":
                            src_vars.extend([kv, KLit(1.0, "f32")])
                        else:
                            src_vars.append(kv)
                    sub.append(KMonoidCombine(minfo, state_vars, src_vars, fast_math=lse_fast))
                    return sub

                # Check if cleanly vectorizable along f.bound (contiguous f32 accesses, no body_stmts side effects)
                vec_accesses = None
                if vec_w in (2, 4) and not f.body_stmts and minfo.input_arity == 1:
                    vec_accesses = _collect_contiguous_accesses(f.result, row_var, f.var, tp)

                if vec_accesses is not None and len(vec_accesses) > 0:
                    guard_name = f"al_{f.node_id}_{vec_w}"
                    align_mask = vec_w * 4 - 1
                    ptr_or: KExpr = KLit(0, "u64")
                    for tname, keys in vec_accesses:
                        base_off = _tensor_row_base_u64(tname, keys, row_var, f.bound)
                        ptr_expr = KBinOp("+", KVar(f"(u64){tname}"), KBinOp("*", base_off, KLit(4, "u64")))
                        ptr_or = ptr_expr if isinstance(ptr_or, KLit) else KBinOp("|", ptr_or, ptr_expr)
                    al_cond = KBinOp(
                        "&&",
                        KBinOp("==", KBinOp("&", ptr_or, KLit(align_mask, "u64")), KLit(0, "u64")),
                        KBinOp("==", KBinOp("&", KVar(f.bound), KLit(vec_w - 1, "i32")), KLit(0, "i32")),
                    )
                    body.append(KDeclScalar(guard_name, "bool", al_cond))

                    vec_loop_body: List[KStmt] = []
                    lane_maps: List[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = [{} for _ in range(vec_w)]
                    for a_idx, (tname, keys) in enumerate(vec_accesses):
                        base_off = _tensor_row_base_u64(tname, keys, row_var, f.bound)
                        dst_names = [f"v_{f.node_id}_{a_idx}_{l}" for l in range(vec_w)]
                        vec_loop_body.append(KVecLoadPack(
                            tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vi_{f.node_id}"),
                            vec_width=vec_w, dst_vars=dst_names, aligned_guard=guard_name,
                        ))
                        for l in range(vec_w):
                            lane_maps[l][(tname, keys)] = KVar(dst_names[l])
                    for l in range(vec_w):
                        idx_l = KBinOp("+", KBinOp("*", KVar(f"vi_{f.node_id}"), KLit(vec_w, "i32")), KLit(l, "i32"))
                        vec_loop_body.extend(build_fold_iter(idx_l, lane_maps[l]))

                    vec_loop = KLoop(
                        var=f"vi_{f.node_id}", start=KVar("tid"),
                        end=KBinOp(">>", KVar(f.bound), KLit(2 if vec_w == 4 else 1, "i32")),
                        step=KLit(blk, "i32"), body=vec_loop_body, unroll=unroll,
                        fold_monoid=minfo.name, fold_chunk_size=blk * vec_w,
                    )
                    scalar_loop = KLoop(
                        var=f.var, start=KVar("tid"), end=KVar(f.bound), step=KLit(blk, "i32"),
                        body=build_fold_iter(KVar(f.var)), unroll=unroll,
                        fold_monoid=minfo.name, fold_chunk_size=blk,
                    )
                    body.append(KIf(KVar(guard_name), uniformity="ctaUniform", then_body=[vec_loop], else_body=[scalar_loop]))
                else:
                    body.append(KLoop(
                        var=f.var, start=KVar("tid"), end=KVar(f.bound), step=KLit(blk, "i32"),
                        body=build_fold_iter(KVar(f.var)), unroll=unroll,
                        fold_monoid=minfo.name, fold_chunk_size=blk,
                    ))

                body.append(KBlockReduce(
                    monoid=minfo, state_vars=state_vars, smem_buf="sm_red",
                    blk_size=blk, reduce_mode=red_mode, fast_math=lse_fast,
                ))

            elif isinstance(st, LetStmt):
                p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                body.append(KDeclScalar(st.targets[0], "f32", _lower_expr(st.rhs, tp, {}, {}, p0_fast)))

            elif isinstance(st, ParStmt):
                # Inner 1D parallel loop (e.g. pointwise epilogue over D)
                col_var = st.var
                col_bound = st.bound
                vec_w = int(sched.get(f"{st.node_id}.vec_width", 1))
                unroll = int(sched.get(f"{st.node_id}.unroll", 1))
                fast_math = sched.get(f"{st.node_id}.math_mode", "ieee") == "fast"

                def build_inner_iter(idx_expr: KExpr, vec_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
                                     collect_store: Optional[Dict[Tuple[str, Tuple[str, ...]], List[KExpr]]] = None,
                                     lane_tag: str = "") -> List[KStmt]:
                    sub: List[KStmt] = []
                    vmap: Dict[str, KExpr] = {col_var: idx_expr}
                    for ist in st.body:
                        if isinstance(ist, LetStmt):
                            vname = f"{ist.targets[0]}{lane_tag}"
                            sub.append(KDeclScalar(vname, "f32",
                                                   _lower_expr(ist.rhs, tp, vmap, {}, fast_math, vec_subst)))
                            if lane_tag:
                                vmap[ist.targets[0]] = KVar(vname)
                        elif isinstance(ist, StoreStmt):
                            val = _lower_expr(ist.rhs, tp, vmap, {}, fast_math, vec_subst)
                            keys = tuple(_idx_key(ix) for ix in ist.indices)
                            if collect_store is not None and (ist.target, keys) in collect_store:
                                collect_store[(ist.target, keys)].append(val)
                            else:
                                op = tp.output_map[ist.target]
                                kidxs = [_lower_expr(ix, tp, vmap, {}, fast_math, vec_subst) for ix in ist.indices]
                                sub.append(KStoreGmem(
                                    tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                                    val=val, dtype=op.dtype, is_atomic=ist.is_atomic,
                                    ownership=OutputOwnership("row_1d_threads", blk, 1, 1, blk, ist.is_atomic),
                                ))
                    return sub

                vec_info = _collect_stmts_contiguous_accesses(st.body, row_var, col_var, tp) if vec_w in (2, 4) else None
                if vec_info is not None and (vec_info[0] or vec_info[1]):
                    in_acc, out_acc = vec_info
                    guard_name = f"al_{st.node_id}_{vec_w}"
                    align_mask = vec_w * 4 - 1
                    ptr_or: KExpr = KLit(0, "u64")
                    for tname, keys in in_acc + out_acc:
                        base_off = _tensor_row_base_u64(tname, keys, row_var, col_bound)
                        ptr_expr = KBinOp("+", KVar(f"(u64){tname}"), KBinOp("*", base_off, KLit(4, "u64")))
                        ptr_or = ptr_expr if isinstance(ptr_or, KLit) else KBinOp("|", ptr_or, ptr_expr)
                    al_cond = KBinOp(
                        "&&",
                        KBinOp("==", KBinOp("&", ptr_or, KLit(align_mask, "u64")), KLit(0, "u64")),
                        KBinOp("==", KBinOp("&", KVar(col_bound), KLit(vec_w - 1, "i32")), KLit(0, "i32")),
                    )
                    body.append(KDeclScalar(guard_name, "bool", al_cond))

                    vec_body: List[KStmt] = []
                    lane_maps = [{} for _ in range(vec_w)]
                    for a_idx, (tname, keys) in enumerate(in_acc):
                        base_off = _tensor_row_base_u64(tname, keys, row_var, col_bound)
                        dst_names = [f"vi_{st.node_id}_{a_idx}_{l}" for l in range(vec_w)]
                        vec_body.append(KVecLoadPack(
                            tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vidx_{st.node_id}"),
                            vec_width=vec_w, dst_vars=dst_names, aligned_guard=guard_name,
                        ))
                        for l in range(vec_w):
                            lane_maps[l][(tname, keys)] = KVar(dst_names[l])

                    out_collect: Dict[Tuple[str, Tuple[str, ...]], List[KExpr]] = {k: [] for k in out_acc}
                    for l in range(vec_w):
                        idx_l = KBinOp("+", KBinOp("*", KVar(f"vidx_{st.node_id}"), KLit(vec_w, "i32")), KLit(l, "i32"))
                        vec_body.extend(build_inner_iter(idx_l, lane_maps[l], out_collect, lane_tag=f"_l{l}"))
                    for (tname, keys), vals in out_collect.items():
                        base_off = _tensor_row_base_u64(tname, keys, row_var, col_bound)
                        vec_body.append(KVecStorePack(
                            tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vidx_{st.node_id}"),
                            vec_width=vec_w, vals=vals, aligned_guard=guard_name,
                            ownership=OutputOwnership("row_1d_threads", blk, vec_w, 1, blk * vec_w, False),
                        ))

                    vec_loop = KLoop(
                        var=f"vidx_{st.node_id}", start=KVar("tid"),
                        end=KBinOp(">>", KVar(col_bound), KLit(2 if vec_w == 4 else 1, "i32")),
                        step=KLit(blk, "i32"), body=vec_body, unroll=unroll,
                    )
                    scalar_loop = KLoop(
                        var=col_var, start=KVar("tid"), end=KVar(col_bound), step=KLit(blk, "i32"),
                        body=build_inner_iter(KVar(col_var)), unroll=unroll,
                    )
                    body.append(KIf(KVar(guard_name), uniformity="ctaUniform", then_body=[vec_loop], else_body=[scalar_loop]))
                else:
                    body.append(KLoop(
                        var=col_var, start=KVar("tid"), end=KVar(col_bound), step=KLit(blk, "i32"),
                        body=build_inner_iter(KVar(col_var)), unroll=unroll,
                    ))

            elif isinstance(st, StoreStmt):
                p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                op = tp.output_map[st.target]
                kidxs = [_lower_expr(ix, tp, {}, {}, p0_fast) for ix in st.indices]
                store_stmt = KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, {}, {}, p0_fast),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                )
                body.append(KIf(KBinOp("==", KVar("tid"), KLit(0, "i32")), uniformity="laneVarying", then_body=[store_stmt]))

        launch = LaunchMeta(
            target="cuda", grid_expr=(row_bound, "1", "1"), block_dims=(blk, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=blk, uses_atomic=uses_atomic,
        )

    else:
        # CPU: OpenMP parallel over outer `par` rows
        threads = int(sched[f"{p0.node_id}.threads"])
        row_body: List[KStmt] = []
        for st in p0.body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                minfo = tp.monoids[f.node_id]
                fast_math = sched.get(f"{f.node_id}.math_mode", "ieee") == "fast"
                state_vars = [KVar(t) for t in st.targets]
                for t in st.targets:
                    row_body.append(KDeclScalar(t, "f32"))
                row_body.append(KMonoidInit(minfo, state_vars))

                fbody: List[KStmt] = []
                for bst in f.body_stmts:
                    assert isinstance(bst, LetStmt)
                    fbody.append(KDeclScalar(bst.targets[0], "f32", _lower_expr(bst.rhs, tp, {}, {}, fast_math)))
                comp_exprs = _monoid_component_inputs(f.result, minfo)
                src_vars: List[KExpr] = []
                for comp, ce in zip(minfo.components, comp_exprs):
                    kv = _lower_expr(ce, tp, {}, {}, fast_math)
                    if comp == "OnlineLSE":
                        src_vars.extend([kv, KLit(1.0, "f32")])
                    else:
                        src_vars.append(kv)
                fbody.append(KMonoidCombine(minfo, state_vars, src_vars, fast_math=False))
                row_body.append(KLoop(
                    var=f.var, start=KLit(0, "i32"), end=KVar(f.bound), step=KLit(1, "i32"),
                    body=fbody, unroll=1,
                    fold_monoid=minfo.name, fold_chunk_size=1,
                ))
            elif isinstance(st, LetStmt):
                row_body.append(KDeclScalar(st.targets[0], "f32", _lower_expr(st.rhs, tp, {}, {}, False)))
            elif isinstance(st, ParStmt):
                inner: List[KStmt] = []
                for ist in st.body:
                    if isinstance(ist, LetStmt):
                        inner.append(KDeclScalar(ist.targets[0], "f32", _lower_expr(ist.rhs, tp, {}, {}, False)))
                    elif isinstance(ist, StoreStmt):
                        op = tp.output_map[ist.target]
                        kidxs = [_lower_expr(ix, tp, {}, {}, False) for ix in ist.indices]
                        inner.append(KStoreGmem(
                            tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=_lower_expr(ist.rhs, tp, {}, {}, False),
                            dtype=op.dtype, is_atomic=ist.is_atomic,
                            ownership=OutputOwnership("row_1d_threads", 1, 1, 1, 1, ist.is_atomic),
                        ))
                row_body.append(KLoop(
                    var=st.var, start=KLit(0, "i32"), end=KVar(st.bound), step=KLit(1, "i32"),
                    body=inner, unroll=1,
                ))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_expr(ix, tp, {}, {}, False) for ix in st.indices]
                row_body.append(KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, {}, {}, False),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                ))

        body.append(KLoop(
            var=row_var, start=KLit(0, "i32"), end=KVar(row_bound), step=KLit(1, "i32"),
            body=row_body, is_omp=True, omp_threads=threads,
        ))
        launch = LaunchMeta(
            target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=threads, uses_atomic=uses_atomic,
        )

    return KernelModule(
        name=prog.name, target=target, program=prog,
        params=prog.all_params(), dim_args=tp.dims, launch=launch,
        body=body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )


# ============================================================================
# Pattern 2: Tiled Streaming Contract-Fold Lowering (FLCE Forward, etc.)
# ============================================================================

def _collect_row_invariant_1d_loads(stmts: List[Stmt], result: Expr, row_var: str, tp: TypedProgram) -> List[str]:
    """General LICM: find read-only 1D input tensors indexed purely by `row_var` inside a fold."""
    found: List[str] = []

    def visit_e(e: Expr) -> None:
        if isinstance(e, IndexExpr):
            if len(e.indices) == 1 and isinstance(e.indices[0], VarRef) and e.indices[0].name == row_var:
                if e.tensor in tp.input_map and e.tensor not in found:
                    found.append(e.tensor)
            else:
                for ix in e.indices:
                    if ix is not None:
                        visit_e(ix)
        elif isinstance(e, UnaryOp):
            visit_e(e.arg)
        elif isinstance(e, BinOp):
            visit_e(e.lhs); visit_e(e.rhs)
        elif isinstance(e, MaskExpr):
            visit_e(e.cond); visit_e(e.true_val); visit_e(e.false_val)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                visit_e(el)

    for st in stmts:
        if isinstance(st, LetStmt):
            visit_e(st.rhs)
    visit_e(result)
    return found


def _lower_tiled_contract_fold(
    tp: TypedProgram,
    p0: ParStmt,
    fold: TileFoldExpr,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    prog = tp.program
    row_var = p0.var
    row_bound = p0.bound
    col_var = fold.var
    col_bound = fold.bound
    minfo = tp.monoids[fold.node_id]
    contracts = find_contracts_in_expr(fold)
    body: List[KStmt] = []
    uses_atomic = any(isinstance(st, StoreStmt) and st.is_atomic for st in p0.body)

    # Locate the LetStmt binding `fold`
    fold_let = next(
        st for st in p0.body if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and st.rhs.node_id == fold.node_id
    )

    if target == "cuda":
        warps = int(sched[f"{p0.node_id}.warps"])
        thr = warps * 32
        bt = int(sched[f"{p0.node_id}.tile_m"])
        bv = int(sched[f"{fold.node_id}.tile_chunk"])
        stages = int(sched[f"{fold.node_id}.pipe_stages"])
        fast_math = sched.get(f"{fold.node_id}.math_mode", "ieee") == "fast"
        lse_fast = fast_math and ("OnlineLSE" in minfo.components)
        rpw = (bt + warps - 1) // warps
        vpl = (bv + 31) // 32
        exact_bt = (bt % warps == 0)

        # General LICM: hoist read-only 1D loads indexed solely by `row_var` out of the `v0` loop!
        hoisted_1d = _collect_row_invariant_1d_loads(fold.body_stmts, fold.result, row_var, tp)

        body.append(KDeclScalar("t_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bt, "i32"))))
        body.append(KEarlyReturn(KBinOp(">=", KVar("t_base"), KVar(row_bound)), uniformity="ctaUniform"))
        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
        body.append(KDeclScalar("wid", "i32", KBinOp(">>", KVar("tid"), KLit(5, "i32"))))
        body.append(KDeclScalar("lane", "i32", KBinOp("&", KVar("tid"), KLit(31, "i32"))))

        # Allocate SMEM slabs for each contract node inside the fold
        total_smem_floats = 0
        c_specs: List[Tuple[ContractExpr, int, SwizzleSpec, int]] = []
        for c in contracts:
            bk = int(sched[f"{c.node_id}.tile_k"])
            swz_B = int(sched[f"{c.node_id}.swz_B"])
            log2_bk = bk.bit_length() - 1
            eff_B = min(swz_B, log2_bk)
            swz_S = max(eff_B, log2_bk)
            align_u = 1 << eff_B
            slab = ((bv * bk + align_u - 1) // align_u) * align_u
            swz = SwizzleSpec(
                B=eff_B, M=0, S=swz_S, slab_elems=slab, width_bytes=4,
                active_lanes=min(32, bv), row_stride=bk,
            )
            h_slab = bt * bk
            body.append(KDeclSmem(f"sA_{c.node_id}", "f32", elems_per_stage=h_slab, stages=stages, dynamic=True))
            body.append(KDeclSmem(f"sB_{c.node_id}", "f32", elems_per_stage=slab, stages=stages, swizzle=swz, dynamic=True))
            total_smem_floats += stages * (h_slab + slab)
            c_specs.append((c, bk, swz, h_slab))

        # Per-warp row indices, hoisted loop-invariant 1D values, & running monoid states
        body.append(KDeclArray("t_idx", "i32", [rpw]))
        for hname in hoisted_1d:
            body.append(KDeclArray(f"hoist_{hname}", tp.input_map[hname].dtype, [rpw]))
        for tname in fold_let.targets:
            body.append(KDeclArray(f"run_{tname}", "f32", [rpw]))

        init_body: List[KStmt] = [
            KDeclScalar("lr", "i32", KBinOp("+", KBinOp("*", KVar("wid"), KLit(rpw, "i32")), KVar("r"))),
            KDeclScalar("gr", "i32", KBinOp("+", KVar("t_base"), KVar("lr"))),
            KAssign(
                KArrayRef("t_idx", [KVar("r")]),
                KSelect(
                    KBinOp("<", KVar("gr"), KVar(row_bound)) if exact_bt
                    else KBinOp("&&", KBinOp("<", KVar("lr"), KLit(bt, "i32")), KBinOp("<", KVar("gr"), KVar(row_bound))),
                    KVar("gr"), KLit(-1, "i32"),
                ),
            ),
            KMonoidInit(minfo, [KArrayRef(f"run_{t}", [KVar("r")]) for t in fold_let.targets]),
        ]
        for hname in hoisted_1d:
            hdt = tp.input_map[hname].dtype
            default_v = KLit(-1, "i32") if hdt == "i32" else KLit(0.0, "f32")
            init_body.append(KAssign(
                KArrayRef(f"hoist_{hname}", [KVar("r")]),
                KSelect(
                    KBinOp(">=", KArrayRef("t_idx", [KVar("r")]), KLit(0, "i32")),
                    KLoadGmem(hname, KArrayRef("t_idx", [KVar("r")]), dtype=hdt),
                    default_v,
                ),
            ))
        body.append(KLoop("r", KLit(0, "i32"), KLit(rpw, "i32"), KLit(1, "i32"), init_body, unroll=rpw))

        # Outer streaming chunk loop: v0 = 0 .. V step BV
        chunk_body: List[KStmt] = []
        for c, bk, swz, h_slab in c_specs:
            ci = tp.contracts[c.node_id]
            k_dim = ci.k_dim
            unroll = int(sched[f"{c.node_id}.unroll"])
            snake = sched.get(f"{c.node_id}.mma_order", "row") == "snake"
            log2_bk = bk.bit_length() - 1
            bk_mask = bk - 1
            a_unroll = 1
            b_unroll = 1

            chunk_body.append(KDeclArray(f"acc_{c.node_id}", "f32", [rpw, vpl], init_val=KLit(0.0, "f32")))
            chunk_body.append(KDeclScalar(f"nk_{c.node_id}", "i32",
                                          KBinOp(">>", KBinOp("+", KVar(k_dim), KLit(bk - 1, "i32")), KLit(log2_bk, "i32"))))

            def emit_g2s_load(k0_expr: KExpr, slot_expr: KExpr) -> List[KStmt]:
                ld: List[KStmt] = []
                # Load sA (power-of-2 shift/mask + unrolled LDG overlap!)
                a_body: List[KStmt] = [
                    KDeclScalar("tr", "i32", KBinOp(">>", KVar("idx"), KLit(log2_bk, "i32"))),
                    KDeclScalar("kk", "i32", KBinOp("&", KVar("idx"), KLit(bk_mask, "i32"))),
                    KDeclScalar("gr", "i32", KBinOp("+", KVar("t_base"), KVar("tr"))),
                    KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("kk"))),
                    KStoreSmem(
                        buf_name=f"sA_{c.node_id}", slot_expr=slot_expr, idx_expr=KVar("idx"),
                        val=KSelect(
                            KBinOp("&&", KBinOp("<", KVar("gr"), KVar(row_bound)), KBinOp("<", KVar("gk"), KVar(k_dim))),
                            KLoadGmem(ci.lhs_tensor, _u64_offset(tp.input_map[ci.lhs_tensor].shape, [KVar("gr"), KVar("gk")])),
                            KLit(0.0, "f32"),
                        ),
                        coop_threads=thr, coop_elems=h_slab,
                    ),
                ]
                ld.append(KLoop("idx", KVar("tid"), KLit(h_slab, "i32"), KLit(thr, "i32"), a_body, unroll=a_unroll))
                # Load sB (swizzled + power-of-2 shift/mask + unrolled LDG overlap!)
                b_body: List[KStmt] = [
                    KDeclScalar("vr", "i32", KBinOp(">>", KVar("idx"), KLit(log2_bk, "i32"))),
                    KDeclScalar("kk", "i32", KBinOp("&", KVar("idx"), KLit(bk_mask, "i32"))),
                    KDeclScalar("gv", "i32", KBinOp("+", KVar("v0"), KVar("vr"))),
                    KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("kk"))),
                    KStoreSmem(
                        buf_name=f"sB_{c.node_id}", slot_expr=slot_expr, idx_expr=KVar("idx"),
                        val=KSelect(
                            KBinOp("&&", KBinOp("<", KVar("gv"), KVar(col_bound)), KBinOp("<", KVar("gk"), KVar(k_dim))),
                            KLoadGmem(ci.rhs_tensor, _u64_offset(tp.input_map[ci.rhs_tensor].shape, [KVar("gv"), KVar("gk")])),
                            KLit(0.0, "f32"),
                        ),
                        swizzle=swz, coop_threads=thr, coop_elems=bv * bk,
                    ),
                ]
                ld.append(KLoop("idx", KVar("tid"), KLit(bv * bk, "i32"), KLit(thr, "i32"), b_body, unroll=b_unroll))
                return ld

            def emit_compute_slot(slot_expr: KExpr) -> KStmt:
                w_loads: List[KStmt] = [
                    KDeclArray("w_reg", "f32", [vpl]),
                ]
                for vp in range(vpl):
                    vc = KVar("lane") if vp == 0 else KBinOp("+", KVar("lane"), KLit(vp * 32, "i32"))
                    sm_load = KLoadSmem(
                        f"sB_{c.node_id}", slot_expr,
                        KBinOp("+", KBinOp("<<", vc, KLit(log2_bk, "i32")), KVar("kk")),
                        swizzle=swz, width_bytes=4,
                    )
                    w_val: KExpr = sm_load if ((vp + 1) * 32 <= bv) else KSelect(KBinOp("<", vc, KLit(bv, "i32")), sm_load, KLit(0.0, "f32"))
                    w_loads.append(KAssign(KArrayRef("w_reg", [KLit(vp, "i32")]), w_val))

                r_body: List[KStmt] = [
                    KDeclScalar("lr", "i32", KBinOp("+", KBinOp("*", KVar("wid"), KLit(rpw, "i32")), KVar("r"))),
                ]
                a_sm_load = KLoadSmem(
                    f"sA_{c.node_id}", slot_expr,
                    KBinOp("+", KBinOp("<<", KVar("lr"), KLit(log2_bk, "i32")), KVar("kk")),
                    width_bytes=4,
                )
                hv_val: KExpr = a_sm_load if exact_bt else KSelect(KBinOp("<", KVar("lr"), KLit(bt, "i32")), a_sm_load, KLit(0.0, "f32"))
                r_body.append(KDeclScalar("hv", "f32", hv_val))
                for vp_i in range(vpl):
                    if snake and vpl > 1:
                        vp_e = KSelect(KBinOp("!=", KBinOp("&", KVar("r"), KLit(1, "i32")), KLit(0, "i32")),
                                       KLit(vpl - 1 - vp_i, "i32"), KLit(vp_i, "i32"))
                    else:
                        vp_e = KLit(vp_i, "i32")
                    r_body.append(KAssign(
                        KArrayRef(f"acc_{c.node_id}", [KVar("r"), vp_e]),
                        KFma(KVar("hv"), KArrayRef("w_reg", [vp_e]), KArrayRef(f"acc_{c.node_id}", [KVar("r"), vp_e])),
                    ))
                w_loads.append(KLoop("r", KLit(0, "i32"), KLit(rpw, "i32"), KLit(1, "i32"), r_body, unroll=rpw))
                return KLoop("kk", KLit(0, "i32"), KLit(bk, "i32"), KLit(1, "i32"), w_loads, unroll=unroll)

            if stages == 2:
                pipe_body: List[KStmt] = []
                pipe_body.extend(emit_g2s_load(KLit(0, "i32"), KLit(0, "i32")))
                pipe_body.append(KCtaBarrier())
                ks_body: List[KStmt] = [
                    KDeclScalar("cur", "i32", KBinOp("&", KVar("ks"), KLit(1, "i32"))),
                    KDeclScalar("nxt", "i32", KBinOp("&", KBinOp("+", KVar("ks"), KLit(1, "i32")), KLit(1, "i32"))),
                    KIf(
                        KBinOp("<", KBinOp("+", KVar("ks"), KLit(1, "i32")), KVar(f"nk_{c.node_id}")),
                        uniformity="ctaUniform",
                        then_body=emit_g2s_load(KBinOp("<<", KBinOp("+", KVar("ks"), KLit(1, "i32")), KLit(log2_bk, "i32")), KVar("nxt")),
                    ),
                    emit_compute_slot(KVar("cur")),
                    KCtaBarrier(),
                ]
                pipe_body.append(KLoop("ks", KLit(0, "i32"), KVar(f"nk_{c.node_id}"), KLit(1, "i32"), ks_body, dot_k_chunk=bk))
                chunk_body.append(KIf(KBinOp(">", KVar(f"nk_{c.node_id}"), KLit(0, "i32")), uniformity="ctaUniform", then_body=pipe_body))
            else:
                ks_body = []
                ks_body.extend(emit_g2s_load(KBinOp("<<", KVar("ks"), KLit(log2_bk, "i32")), KLit(0, "i32")))
                ks_body.append(KCtaBarrier())
                ks_body.append(emit_compute_slot(KLit(0, "i32")))
                ks_body.append(KCtaBarrier())
                chunk_body.append(KLoop("ks", KLit(0, "i32"), KVar(f"nk_{c.node_id}"), KLit(1, "i32"), ks_body, dot_k_chunk=bk))

        # Evaluate actual AST `fold_stmts` + `fold_res` per lane (using hoisted 1D loads!) and warp-reduce!
        red_r_body: List[KStmt] = [
            KDeclScalar("gr_row", "i32", KArrayRef("t_idx", [KVar("r")])),
        ]
        loc_vars = [KVar(f"loc_{t}") for t in fold_let.targets]
        for t in fold_let.targets:
            red_r_body.append(KDeclScalar(f"loc_{t}", "f32"))
        red_r_body.append(KMonoidInit(minfo, loc_vars))

        hoist_subst: Dict[Tuple[str, Tuple[str, ...]], KExpr] = {
            (hname, (row_var,)): KArrayRef(f"hoist_{hname}", [KVar("r")]) for hname in hoisted_1d
        }
        for vp in range(vpl):
            vc_e = KVar("lane") if vp == 0 else KBinOp("+", KVar("lane"), KLit(vp * 32, "i32"))
            gv_e = KBinOp("+", KVar("v0"), vc_e)
            valid_cond = KBinOp(
                "&&",
                KBinOp(">=", KVar("gr_row"), KLit(0, "i32")),
                KBinOp("<", gv_e, KVar(col_bound)) if ((vp + 1) * 32 <= bv)
                else KBinOp("&&", KBinOp("<", vc_e, KLit(bv, "i32")), KBinOp("<", gv_e, KVar(col_bound))),
            )
            vmap = {row_var: KVar("gr_row"), col_var: gv_e}
            cmap = {c.node_id: KArrayRef(f"acc_{c.node_id}", [KVar("r"), KLit(vp, "i32")]) for c, _, _, _ in c_specs}
            vp_body: List[KStmt] = []
            for bst in fold.body_stmts:
                assert isinstance(bst, LetStmt)
                vp_body.append(KDeclScalar(bst.targets[0], "f32", _lower_expr(bst.rhs, tp, vmap, cmap, fast_math, hoist_subst)))
            comp_exprs = _monoid_component_inputs(fold.result, minfo)
            src_vars: List[KExpr] = []
            for comp, ce in zip(minfo.components, comp_exprs):
                kv = _lower_expr(ce, tp, vmap, cmap, fast_math, hoist_subst)
                if comp == "OnlineLSE":
                    src_vars.extend([kv, KLit(1.0, "f32")])
                else:
                    src_vars.append(kv)
            vp_body.append(KMonoidCombine(minfo, loc_vars, src_vars, fast_math=lse_fast))
            red_r_body.append(KIf(valid_cond, uniformity="laneVarying", then_body=vp_body))

        red_r_body.append(KWarpReduce(minfo, loc_vars, active_mask=0xFFFFFFFF, fast_math=lse_fast))
        red_r_body.append(KMonoidCombine(
            minfo, [KArrayRef(f"run_{t}", [KVar("r")]) for t in fold_let.targets], loc_vars, fast_math=lse_fast
        ))
        chunk_body.append(KLoop("r", KLit(0, "i32"), KLit(rpw, "i32"), KLit(1, "i32"), red_r_body, unroll=rpw))

        body.append(KLoop(
            var="v0", start=KLit(0, "i32"), end=KVar(col_bound), step=KLit(bv, "i32"),
            body=chunk_body, fold_monoid=minfo.name, fold_chunk_size=bv,
        ))

        # Post-fold statements (actual AST `let`s and `StoreStmt`s!), written by lane 0
        epi_r_body: List[KStmt] = [
            KDeclScalar(row_var, "i32", KArrayRef("t_idx", [KVar("r")])),
        ]
        post_stmts: List[KStmt] = []
        vmap_post = {t: KArrayRef(f"run_{t}", [KVar("r")]) for t in fold_let.targets}
        seen_fold = False
        for st in p0.body:
            if st is fold_let:
                seen_fold = True
                continue
            if not seen_fold:
                continue
            if isinstance(st, LetStmt):
                post_stmts.append(KDeclScalar(st.targets[0], "f32", _lower_expr(st.rhs, tp, vmap_post, {}, fast_math)))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_expr(ix, tp, vmap_post, {}, fast_math) for ix in st.indices]
                own = OutputOwnership("warp_rows", warps, rpw, bt, 1, st.is_atomic) if (bt % warps == 0) else None
                post_stmts.append(KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, vmap_post, {}, fast_math),
                    dtype=op.dtype, is_atomic=st.is_atomic, ownership=own,
                ))
            else:
                raise BeanCompileError(f"Unsupported post-fold statement {type(st).__name__} in tiled contract fold")

        epi_r_body.append(KIf(KBinOp(">=", KVar(row_var), KLit(0, "i32")), uniformity="laneVarying", then_body=post_stmts))
        body.append(KIf(
            KBinOp("==", KVar("lane"), KLit(0, "i32")), uniformity="laneVarying",
            then_body=[KLoop("r", KLit(0, "i32"), KLit(rpw, "i32"), KLit(1, "i32"), epi_r_body, unroll=rpw)],
        ))

        launch = LaunchMeta(
            target="cuda",
            grid_expr=(f"({row_bound} + {bt - 1}) / {bt}", "1", "1"),
            block_dims=(thr, 1, 1),
            dynamic_smem_bytes=total_smem_floats * 4,
            threads_per_cta=thr,
            uses_atomic=uses_atomic,
        )

    else:
        # CPU: OpenMP parallel over token blocks t0 += bt, streaming v0 += bv, AVX2 FMA cache-blocked K
        threads = int(sched[f"{p0.node_id}.threads"])
        bt = int(sched[f"{p0.node_id}.tile_m"])
        bv = int(sched[f"{fold.node_id}.tile_chunk"])
        fast_math = False  # CPU uses exact std::exp / std::sqrt

        t_body: List[KStmt] = [
            KDeclScalar("t_cnt", "i32", KSelect(
                KBinOp("<", KBinOp("+", KVar("t0"), KLit(bt, "i32")), KVar(row_bound)),
                KLit(bt, "i32"), KBinOp("-", KVar(row_bound), KVar("t0")),
            )),
        ]
        for tname in fold_let.targets:
            t_body.append(KDeclArray(f"run_{tname}", "f32", [bt]))
        t_body.append(KLoop(
            "r", KLit(0, "i32"), KVar("t_cnt"), KLit(1, "i32"),
            [KMonoidInit(minfo, [KArrayRef(f"run_{t}", [KVar("r")]) for t in fold_let.targets])],
        ))

        v_body: List[KStmt] = [
            KDeclScalar("v_cnt", "i32", KSelect(
                KBinOp("<", KBinOp("+", KVar("v0"), KLit(bv, "i32")), KVar(col_bound)),
                KLit(bv, "i32"), KBinOp("-", KVar(col_bound), KVar("v0")),
            )),
        ]
        for c in contracts:
            ci = tp.contracts[c.node_id]
            bk = int(sched[f"{c.node_id}.tile_k"])
            simd = int(sched[f"{c.node_id}.simd_width"])
            prefetch = int(sched[f"{c.node_id}.prefetch"])
            v_body.append(KDeclArray(f"z_{c.node_id}", "f32", [bt, bv], init_val=KLit(0.0, "f32")))
            k_body: List[KStmt] = [
                KDeclScalar("k_len", "i32", KSelect(
                    KBinOp("<", KBinOp("+", KVar("k0"), KLit(bk, "i32")), KVar(ci.k_dim)),
                    KLit(bk, "i32"), KBinOp("-", KVar(ci.k_dim), KVar("k0")),
                )),
                KLoop("r", KLit(0, "i32"), KVar("t_cnt"), KLit(1, "i32"), [
                    KLoop("c_i", KLit(0, "i32"), KVar("v_cnt"), KLit(1, "i32"), [
                        KAvx2DotAccum(
                            acc_var=KArrayRef(f"z_{c.node_id}", [KVar("r"), KVar("c_i")]),
                            lhs_tensor=ci.lhs_tensor,
                            lhs_offset_u64=KBinOp("+", KBinOp("*", KBinOp("+", KVar("t0"), KVar("r")), KVar(ci.k_dim)), KVar("k0")),
                            rhs_tensor=ci.rhs_tensor,
                            rhs_offset_u64=KBinOp("+", KBinOp("*", KBinOp("+", KVar("v0"), KVar("c_i")), KVar(ci.k_dim)), KVar("k0")),
                            k_len=KVar("k_len"), simd_width=simd,
                            prefetch_rhs_next=(
                                KBinOp("+", KBinOp("*", KBinOp("+", KVar("v0"), KBinOp("+", KVar("c_i"), KLit(1, "i32"))), KVar(ci.k_dim)), KVar("k0"))
                                if prefetch else None
                            ),
                        ),
                    ]),
                ]),
            ]
            v_body.append(KLoop("k0", KLit(0, "i32"), KVar(ci.k_dim), KLit(bk, "i32"), k_body, dot_k_chunk=bk))

        # Reduce chunk using actual AST `fold_stmts` + `fold_res`
        rc_body: List[KStmt] = []
        loc_vars = [KVar(f"mc_{t}") for t in fold_let.targets]
        for t in fold_let.targets:
            rc_body.append(KDeclScalar(f"mc_{t}", "f32"))
        rc_body.append(KMonoidInit(minfo, loc_vars))

        vmap_c = {row_var: KBinOp("+", KVar("t0"), KVar("r")), col_var: KBinOp("+", KVar("v0"), KVar("c_i"))}
        cmap_c = {c.node_id: KArrayRef(f"z_{c.node_id}", [KVar("r"), KVar("c_i")]) for c in contracts}
        inner_c: List[KStmt] = []
        for bst in fold.body_stmts:
            assert isinstance(bst, LetStmt)
            inner_c.append(KDeclScalar(bst.targets[0], "f32", _lower_expr(bst.rhs, tp, vmap_c, cmap_c, fast_math)))
        comp_exprs = _monoid_component_inputs(fold.result, minfo)
        src_vars = []
        for comp, ce in zip(minfo.components, comp_exprs):
            kv = _lower_expr(ce, tp, vmap_c, cmap_c, fast_math)
            src_vars.extend([kv, KLit(1.0, "f32")] if comp == "OnlineLSE" else [kv])
        inner_c.append(KMonoidCombine(minfo, loc_vars, src_vars, fast_math=fast_math))

        rc_body.append(KLoop("c_i", KLit(0, "i32"), KVar("v_cnt"), KLit(1, "i32"), inner_c))
        rc_body.append(KMonoidCombine(minfo, [KArrayRef(f"run_{t}", [KVar("r")]) for t in fold_let.targets], loc_vars, fast_math=fast_math))
        v_body.append(KLoop("r", KLit(0, "i32"), KVar("t_cnt"), KLit(1, "i32"), rc_body))

        t_body.append(KLoop("v0", KLit(0, "i32"), KVar(col_bound), KLit(bv, "i32"), v_body,
                            fold_monoid=minfo.name, fold_chunk_size=bv))

        # Post-fold AST statements
        post_body: List[KStmt] = [KDeclScalar(row_var, "i32", KBinOp("+", KVar("t0"), KVar("r")))]
        vmap_p = {t: KArrayRef(f"run_{t}", [KVar("r")]) for t in fold_let.targets}
        seen = False
        for st in p0.body:
            if st is fold_let:
                seen = True
                continue
            if not seen:
                continue
            if isinstance(st, LetStmt):
                post_body.append(KDeclScalar(st.targets[0], "f32", _lower_expr(st.rhs, tp, vmap_p, {}, fast_math)))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_expr(ix, tp, vmap_p, {}, fast_math) for ix in st.indices]
                post_body.append(KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, vmap_p, {}, fast_math),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                ))
        t_body.append(KLoop("r", KLit(0, "i32"), KVar("t_cnt"), KLit(1, "i32"), post_body))

        body.append(KLoop("t0", KLit(0, "i32"), KVar(row_bound), KLit(bt, "i32"), t_body, is_omp=True, omp_threads=threads))
        launch = LaunchMeta(
            target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=threads, uses_atomic=uses_atomic,
        )

    return KernelModule(
        name=prog.name, target=target, program=prog,
        params=prog.all_params(), dim_args=tp.dims, launch=launch,
        body=body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )


# ============================================================================
# Pattern 3: 2D Nested `par m { par n { ... } }` with 0..K Independent Contractions
# ============================================================================

def _lower_par2d(
    tp: TypedProgram,
    p0: ParStmt,
    p1: ParStmt,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    prog = tp.program
    m_var, m_bound = p0.var, p0.bound
    n_var, n_bound = p1.var, p1.bound
    contracts = find_contracts_in_stmt(p1)
    body: List[KStmt] = []
    uses_atomic = any(isinstance(st, StoreStmt) and st.is_atomic for st in p1.body)
    fast_math = (target == "cuda") and (sched.get(f"{p1.node_id}.math_mode", "ieee") == "fast")

    if target == "cuda":
        bm = int(sched[f"{p0.node_id}.tile_m"])
        bn = int(sched[f"{p1.node_id}.tile_n"])
        thr = bm * bn

        body.append(KDeclScalar("m_base", "i32", KBinOp("*", KVar("blockIdx.y"), KLit(bm, "i32"))))
        body.append(KDeclScalar("n_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bn, "i32"))))
        body.append(KEarlyReturn(
            KBinOp("||", KBinOp(">=", KVar("m_base"), KVar(m_bound)), KBinOp(">=", KVar("n_base"), KVar(n_bound))),
            uniformity="ctaUniform",
        ))
        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
        body.append(KDeclScalar("lm", "i32", KBinOp("/", KVar("tid"), KLit(bn, "i32"))))
        body.append(KDeclScalar("ln", "i32", KBinOp("-", KVar("tid"), KBinOp("*", KVar("lm"), KLit(bn, "i32")))))
        body.append(KDeclScalar(m_var, "i32", KBinOp("+", KVar("m_base"), KVar("lm"))))
        body.append(KDeclScalar(n_var, "i32", KBinOp("+", KVar("n_base"), KVar("ln"))))

        total_smem_floats = 0
        cmap: Dict[str, KExpr] = {}
        for c in contracts:
            ci = tp.contracts[c.node_id]
            bk = int(sched[f"{c.node_id}.tile_k"])
            swz_B = int(sched[f"{c.node_id}.swz_B"])
            unroll = int(sched[f"{c.node_id}.unroll"])
            log2_bk = bk.bit_length() - 1
            eff_B = min(swz_B, log2_bk)
            swz_S = max(eff_B, log2_bk)
            align_u = 1 << eff_B
            b_slab = ((bn * bk + align_u - 1) // align_u) * align_u
            swz = SwizzleSpec(
                B=eff_B, M=0, S=swz_S, slab_elems=b_slab, width_bytes=4,
                active_lanes=min(32, bn), row_stride=bk,
            )
            a_slab = bm * bk
            body.append(KDeclSmem(f"sA_{c.node_id}", "f32", elems_per_stage=a_slab, stages=1, dynamic=True))
            body.append(KDeclSmem(f"sB_{c.node_id}", "f32", elems_per_stage=b_slab, stages=1, swizzle=swz, dynamic=True))
            total_smem_floats += a_slab + b_slab

            acc_name = f"acc_{c.node_id}"
            body.append(KDeclScalar(acc_name, "f32", KLit(0.0, "f32")))
            cmap[c.node_id] = KVar(acc_name)

            k_body: List[KStmt] = [
                KLoop("idx", KVar("tid"), KLit(a_slab, "i32"), KLit(thr, "i32"), [
                    KDeclScalar("r_i", "i32", KBinOp("/", KVar("idx"), KLit(bk, "i32"))),
                    KDeclScalar("k_i", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("r_i"), KLit(bk, "i32")))),
                    KDeclScalar("gm", "i32", KBinOp("+", KVar("m_base"), KVar("r_i"))),
                    KDeclScalar("gk", "i32", KBinOp("+", KVar("k0"), KVar("k_i"))),
                    KStoreSmem(
                        f"sA_{c.node_id}", KLit(0, "i32"), KVar("idx"),
                        KSelect(
                            KBinOp("&&", KBinOp("<", KVar("gm"), KVar(m_bound)), KBinOp("<", KVar("gk"), KVar(ci.k_dim))),
                            KLoadGmem(ci.lhs_tensor, _u64_offset(tp.input_map[ci.lhs_tensor].shape, [KVar("gm"), KVar("gk")])),
                            KLit(0.0, "f32"),
                        ),
                        coop_threads=thr, coop_elems=a_slab,
                    ),
                ]),
                KLoop("idx", KVar("tid"), KLit(bn * bk, "i32"), KLit(thr, "i32"), [
                    KDeclScalar("c_i", "i32", KBinOp("/", KVar("idx"), KLit(bk, "i32"))),
                    KDeclScalar("k_i", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("c_i"), KLit(bk, "i32")))),
                    KDeclScalar("gn", "i32", KBinOp("+", KVar("n_base"), KVar("c_i"))),
                    KDeclScalar("gk", "i32", KBinOp("+", KVar("k0"), KVar("k_i"))),
                    KStoreSmem(
                        f"sB_{c.node_id}", KLit(0, "i32"), KVar("idx"),
                        KSelect(
                            KBinOp("&&", KBinOp("<", KVar("gn"), KVar(n_bound)), KBinOp("<", KVar("gk"), KVar(ci.k_dim))),
                            KLoadGmem(ci.rhs_tensor, _u64_offset(tp.input_map[ci.rhs_tensor].shape, [KVar("gn"), KVar("gk")])),
                            KLit(0.0, "f32"),
                        ),
                        swizzle=swz, coop_threads=thr, coop_elems=bn * bk,
                    ),
                ]),
                KCtaBarrier(),
                KLoop("kk", KLit(0, "i32"), KLit(bk, "i32"), KLit(1, "i32"), [
                    KAssign(
                        KVar(acc_name),
                        KFma(
                            KLoadSmem(f"sA_{c.node_id}", KLit(0, "i32"), KBinOp("+", KBinOp("*", KVar("lm"), KLit(bk, "i32")), KVar("kk"))),
                            KLoadSmem(f"sB_{c.node_id}", KLit(0, "i32"), KBinOp("+", KBinOp("*", KVar("ln"), KLit(bk, "i32")), KVar("kk")), swizzle=swz),
                            KVar(acc_name),
                        ),
                    ),
                ], unroll=unroll),
                KCtaBarrier(),
            ]
            body.append(KLoop("k0", KLit(0, "i32"), KVar(ci.k_dim), KLit(bk, "i32"), k_body, dot_k_chunk=bk))

        epi: List[KStmt] = []
        for st in p1.body:
            if isinstance(st, LetStmt):
                epi.append(KDeclScalar(st.targets[0], "f32", _lower_expr(st.rhs, tp, {}, cmap, fast_math)))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_expr(ix, tp, {}, cmap, fast_math) for ix in st.indices]
                epi.append(KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, {}, cmap, fast_math),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("block_2d", thr, 1, bm, bn, st.is_atomic),
                ))
        body.append(KIf(
            KBinOp("&&", KBinOp("<", KVar(m_var), KVar(m_bound)), KBinOp("<", KVar(n_var), KVar(n_bound))),
            uniformity="laneVarying", then_body=epi,
        ))
        launch = LaunchMeta(
            target="cuda",
            grid_expr=(f"({n_bound} + {bn - 1}) / {bn}", f"({m_bound} + {bm - 1}) / {bm}", "1"),
            block_dims=(thr, 1, 1),
            dynamic_smem_bytes=total_smem_floats * 4,
            threads_per_cta=thr,
            uses_atomic=uses_atomic,
        )

    else:
        threads = int(sched[f"{p0.node_id}.threads"])
        bm = int(sched[f"{p0.node_id}.tile_m"])
        bn = int(sched[f"{p1.node_id}.tile_n"])

        cell_body: List[KStmt] = []
        cmap = {}
        for c in contracts:
            ci = tp.contracts[c.node_id]
            bk = int(sched[f"{c.node_id}.tile_k"])
            simd = int(sched[f"{c.node_id}.simd_width"])
            acc_name = f"acc_{c.node_id}"
            cell_body.append(KDeclScalar(acc_name, "f32", KLit(0.0, "f32")))
            cmap[c.node_id] = KVar(acc_name)
            cell_body.append(KLoop("k0", KLit(0, "i32"), KVar(ci.k_dim), KLit(bk, "i32"), [
                KDeclScalar("k_len", "i32", KSelect(
                    KBinOp("<", KBinOp("+", KVar("k0"), KLit(bk, "i32")), KVar(ci.k_dim)),
                    KLit(bk, "i32"), KBinOp("-", KVar(ci.k_dim), KVar("k0")),
                )),
                KAvx2DotAccum(
                    acc_var=KVar(acc_name),
                    lhs_tensor=ci.lhs_tensor,
                    lhs_offset_u64=KBinOp("+", KBinOp("*", KVar(m_var), KVar(ci.k_dim)), KVar("k0")),
                    rhs_tensor=ci.rhs_tensor,
                    rhs_offset_u64=KBinOp("+", KBinOp("*", KVar(n_var), KVar(ci.k_dim)), KVar("k0")),
                    k_len=KVar("k_len"), simd_width=simd,
                ),
            ], dot_k_chunk=bk))

        for st in p1.body:
            if isinstance(st, LetStmt):
                cell_body.append(KDeclScalar(st.targets[0], "f32", _lower_expr(st.rhs, tp, {}, cmap, fast_math)))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_expr(ix, tp, {}, cmap, fast_math) for ix in st.indices]
                cell_body.append(KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, {}, cmap, fast_math),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("block_2d", 1, 1, 1, 1, st.is_atomic),
                ))

        inner_n = KLoop(n_var, KVar("n0"), KSelect(KBinOp("<", KBinOp("+", KVar("n0"), KLit(bn, "i32")), KVar(n_bound)),
                                                   KBinOp("+", KVar("n0"), KLit(bn, "i32")), KVar(n_bound)),
                        KLit(1, "i32"), cell_body)
        inner_m = KLoop(m_var, KVar("m0"), KSelect(KBinOp("<", KBinOp("+", KVar("m0"), KLit(bm, "i32")), KVar(m_bound)),
                                                   KBinOp("+", KVar("m0"), KLit(bm, "i32")), KVar(m_bound)),
                        KLit(1, "i32"), [inner_n])
        outer_n = KLoop("n0", KLit(0, "i32"), KVar(n_bound), KLit(bn, "i32"), [inner_m])
        outer_m = KLoop("m0", KLit(0, "i32"), KVar(m_bound), KLit(bm, "i32"), [outer_n],
                        is_omp=True, omp_threads=threads)
        body.append(outer_m)
        launch = LaunchMeta(
            target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=threads, uses_atomic=uses_atomic,
        )

    return KernelModule(
        name=prog.name, target=target, program=prog,
        params=prog.all_params(), dim_args=tp.dims, launch=launch,
        body=body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )
