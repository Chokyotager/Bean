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
import math
from typing import Any, Dict, List, Optional, Set, Tuple
from bean_ast import (
    AbsentExpr, BeanCompileError, BinOp, ClampExpr, ContractExpr, Expr, ForStmt, GatherExpr, IfStmt,
    IndexExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr, OuterExpr, ParStmt, PermuteExpr, PopOpExpr,
    RandExpr, SafeIdxExpr, ScanFoldExpr, SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp,
    VarRef,
)
from bean_typecheck import ContractInfo, MonoidInfo, TypedProgram
from bean_interval import FoldSkipPlan, extract_fold_active_interval
from bean_kir import (
    KArrayRef, KAssign, KAvx2DotAccum, KBinOp, KBlockReduce, KCtaBarrier,
    KDeclArray, KDeclScalar, KDeclSmem, KEarlyReturn, KExpr, KFma, KIf,
    KLit, KLoadGmem, KLoadSmem, KLoop, KMonoidCombine, KMonoidInit,
    KOracleCall, KPopOp, KRand, KSafeIdx, KSelect, KStmt, KStoreGmem,
    KStoreSmem, KTcMmaTile, KUnOp, KVar, KVecLoadPack, KVecStorePack,
    KWarpReduce, KernelModule, LaunchMeta, OutputOwnership, SwizzleSpec,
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


def _u64_row_base_offset(shape: List[str], prefix_k: List[KExpr]) -> KExpr:
    """Flat element offset of row start `[prefix_k..., 0]` without redundant trailing `+ 0`."""
    assert len(shape) == len(prefix_k) + 1
    acc = prefix_k[0]
    for dim_s, idx_e in zip(shape[1:-1], prefix_k[1:]):
        dim_k: KExpr = KLit(int(dim_s), "u64") if dim_s.isdigit() else KVar(dim_s)
        acc = KBinOp("+", KBinOp("*", acc, dim_k), idx_e)
    last_d: KExpr = KLit(int(shape[-1]), "u64") if shape[-1].isdigit() else KVar(shape[-1])
    return KBinOp("*", acc, last_d)


def _exact_i32_lit(e: Expr) -> Optional[int]:
    if isinstance(e, NumLit) and math.isfinite(e.value) and e.value == int(e.value):
        iv = int(e.value)
        if -2147483648 <= iv <= 2147483647:
            return iv
    return None


def _is_int_expr(e: Expr, tp: TypedProgram, int_vars: Optional[Set[str]] = None) -> bool:
    """Return True if `e` has integer (`i32` / `idx:*` / dimension) semantics."""
    if isinstance(e, VarRef):
        if int_vars and e.name in int_vars:
            return True
        if e.name in tp.dims:
            return True
        p = tp.input_map.get(e.name)
        if p is not None and not p.shape and p.dtype == "i32":
            return True
        return False
    if isinstance(e, (IndexExpr, GatherExpr)):
        p = tp.input_map.get(e.tensor) or tp.state_map.get(e.tensor)
        return p is not None and p.dtype == "i32"
    if isinstance(e, SafeIdxExpr):
        return True
    if isinstance(e, RandExpr):
        return e.op == "rand_idx"
    if isinstance(e, PopOpExpr):
        return e.op in ("argmin", "argmax", "rank_of")
    if isinstance(e, UnaryOp):
        if e.op == "i32":
            return True
        if e.op == "-":
            return _is_int_expr(e.arg, tp, int_vars)
        return False
    if isinstance(e, BinOp):
        if e.op in ("floordiv", "mod"):
            return True
        if e.op in ("+", "-", "*", "max", "min"):
            li = _is_int_expr(e.lhs, tp, int_vars)
            ri = _is_int_expr(e.rhs, tp, int_vars)
            ll = _exact_i32_lit(e.lhs) is not None
            rl = _exact_i32_lit(e.rhs) is not None
            return (li and (ri or rl)) or (ri and ll)
        return False
    return False


def _collect_prog_int_vars(tp: TypedProgram) -> Set[str]:
    """Collect all loop variables, dims, scalar `i32` inputs, and integer `let` names in `tp`."""
    ivs: Set[str] = set(tp.dims) | {p.name for p in tp.program.inputs if not p.shape and p.dtype == "i32"}

    def walk(stmts: List[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, (ParStmt, ForStmt)):
                ivs.add(st.var)
                walk(st.body)
            elif isinstance(st, IfStmt):
                walk(st.then_body)
                walk(st.else_body)
            elif isinstance(st, LetStmt):
                if isinstance(st.rhs, TileFoldExpr):
                    ivs.add(st.rhs.var)
                    walk(st.rhs.body_stmts)
                elif len(st.targets) == 1 and _is_int_expr(st.rhs, tp, ivs):
                    ivs.add(st.targets[0])

    walk(tp.program.body)
    return ivs


def _lower_int_expr(
    e: Expr,
    tp: TypedProgram,
    var_subst: Dict[str, KExpr],
    contract_subst: Dict[str, KExpr],
    fast_math: bool,
    vec_load_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
    int_vars: Optional[Set[str]] = None,
) -> KExpr:
    """Lower an integer-context expression preserving exact `i32` literals (never promoting to `f32`)."""
    iv = _exact_i32_lit(e)
    if iv is not None:
        return KLit(iv, "i32")
    if isinstance(e, UnaryOp) and e.op == "-":
        inner_iv = _exact_i32_lit(e.arg)
        if inner_iv is not None and -inner_iv >= -2147483648:
            return KLit(-inner_iv, "i32")
        return KUnOp("-", _lower_int_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, int_vars))
    if isinstance(e, BinOp) and e.op in ("+", "-", "*", "floordiv", "mod", "max", "min"):
        return KBinOp(
            e.op,
            _lower_int_expr(e.lhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, int_vars),
            _lower_int_expr(e.rhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, int_vars),
        )
    return _lower_expr(e, tp, var_subst, contract_subst, fast_math, vec_load_subst, int_vars)


def _lower_index_expr(
    ix: Expr,
    tp: TypedProgram,
    var_subst: Dict[str, KExpr],
    contract_subst: Dict[str, KExpr],
    fast_math: bool,
    vec_load_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
    int_vars: Optional[Set[str]] = None,
) -> KExpr:
    return _lower_int_expr(ix, tp, var_subst, contract_subst, fast_math, vec_load_subst, int_vars)


def _lower_expr(
    e: Expr,
    tp: TypedProgram,
    var_subst: Dict[str, KExpr],
    contract_subst: Dict[str, KExpr],
    fast_math: bool,
    vec_load_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
    int_vars: Optional[Set[str]] = None,
) -> KExpr:
    """Lower ANY scalar/tensor MathIR Expr to executable KExpr."""
    ivs = int_vars if int_vars is not None else _collect_prog_int_vars(tp)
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
            if (e.tensor, ("*",)) in vec_load_subst:
                return vec_load_subst[(e.tensor, ("*",))]
            if (e.tensor, ("__arr__",)) in vec_load_subst:
                kidxs = [
                    _lower_index_expr(ix, tp, var_subst, contract_subst, fast_math, vec_load_subst)
                    for ix in e.indices if ix is not None
                ]
                return KArrayRef(e.tensor, kidxs)
        param = tp.input_map.get(e.tensor) or tp.state_map[e.tensor]
        kidxs = [
            _lower_index_expr(ix, tp, var_subst, contract_subst, fast_math, vec_load_subst)
            for ix in e.indices if ix is not None
        ]
        off = _u64_offset(param.shape, kidxs)
        return KLoadGmem(tensor=e.tensor, offset_u64=off, dtype=param.dtype)
    if isinstance(e, GatherExpr):
        param = tp.input_map.get(e.tensor) or tp.state_map[e.tensor]
        kidxs = [
            _lower_index_expr(ix, tp, var_subst, contract_subst, fast_math, vec_load_subst)
            for ix in e.indices
        ]
        return KLoadGmem(tensor=e.tensor, offset_u64=_u64_offset(param.shape, kidxs), dtype=param.dtype)
    if isinstance(e, RandExpr):
        sd = _lower_index_expr(e.seed, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        st = _lower_index_expr(e.stream, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        sp = _lower_index_expr(e.step, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        be = None if e.bound_dim is None else (KLit(int(e.bound_dim), "i32") if e.bound_dim.isdigit() else KVar(e.bound_dim))
        return KRand(e.op, sd, st, sp, be)
    if isinstance(e, SafeIdxExpr):
        ev = _lower_index_expr(e.expr, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        be = KLit(int(e.bound_dim), "i32") if e.bound_dim.isdigit() else KVar(e.bound_dim)
        return KSafeIdx(e.op, ev, be)
    if isinstance(e, PopOpExpr):
        param = tp.input_map.get(e.tensor) or tp.state_map[e.tensor]
        pdim = param.shape[0]
        len_e: KExpr = KLit(int(pdim), "i32") if pdim.isdigit() else KVar(pdim)
        arg_e = None if e.arg is None else _lower_index_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst)
        return KPopOp(e.op, e.tensor, len_e, arg_e)
    if isinstance(e, OracleCallExpr):
        odecl = tp.oracle_map[e.oracle]
        vlen: KExpr = KLit(int(odecl.arg_dim), "i32") if odecl.arg_dim.isdigit() else KVar(odecl.arg_dim)
        if isinstance(e.arg, VarRef):
            param = tp.input_map.get(e.arg.name) or tp.state_map[e.arg.name]
            return KOracleCall(e.oracle, e.arg.name, KLit(0, "u64"), vlen, param.dtype)
        if isinstance(e.arg, IndexExpr) and e.arg.indices[-1] is None:
            param = tp.input_map.get(e.arg.tensor) or tp.state_map[e.arg.tensor]
            prefix = [
                _lower_index_expr(ix, tp, var_subst, contract_subst, fast_math, vec_load_subst)
                for ix in e.arg.indices[:-1] if ix is not None
            ]
            base_off = _u64_offset(param.shape, prefix + [KLit(0, "i32")])
            return KOracleCall(e.oracle, e.arg.tensor, base_off, vlen, param.dtype)
        raise BeanCompileError(f"Unsupported oracle vector argument {type(e.arg).__name__}")
    if isinstance(e, UnaryOp):
        if e.op == "bit_not":
            arg = _lower_int_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KUnOp("bit_not", arg)
        arg = _lower_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        if e.op in ("lift_lse", "stop_grad"):
            return arg
        ptag = "exact"
        if fast_math and e.op in ("exp", "rsqrt"):
            ptag = f"fast_{e.op}"
        elif e.op in ("f16", "bf16"):
            ptag = f"cast_{e.op}"
        return KUnOp(e.op, arg, precision_tag=ptag)
    if isinstance(e, ClampExpr):
        lx = _lower_expr(e.expr, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        llo = _lower_expr(e.lo, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        lhi = _lower_expr(e.hi, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        return KBinOp("min", KBinOp("max", lx, llo), lhi)
    if isinstance(e, BinOp):
        if e.op == "straight_through":
            return _lower_expr(e.lhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        if e.op in ("floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr"):
            l = _lower_int_expr(e.lhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            r = _lower_int_expr(e.rhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KBinOp(e.op, l, r)
        if e.op in ("==", "!=", "<", "<=", ">", ">="):
            li = _is_int_expr(e.lhs, tp, ivs)
            ri = _is_int_expr(e.rhs, tp, ivs)
            ll = _exact_i32_lit(e.lhs) is not None
            rl = _exact_i32_lit(e.rhs) is not None
            if (li and (ri or rl)) or (ri and ll):
                l = _lower_int_expr(e.lhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
                r = _lower_int_expr(e.rhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
                return KBinOp(e.op, l, r)
        l = _lower_expr(e.lhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        r = _lower_expr(e.rhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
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


def _expr_has_absent(e: Expr, absent_lets: Optional[Dict[str, Expr]] = None) -> bool:
    if isinstance(e, AbsentExpr):
        return True
    if isinstance(e, VarRef) and absent_lets is not None and e.name in absent_lets:
        return True
    if isinstance(e, UnaryOp):
        return _expr_has_absent(e.arg, absent_lets)
    if isinstance(e, BinOp):
        return _expr_has_absent(e.lhs, absent_lets) or _expr_has_absent(e.rhs, absent_lets)
    if isinstance(e, MaskExpr):
        return (
            _expr_has_absent(e.cond, absent_lets)
            or _expr_has_absent(e.true_val, absent_lets)
            or _expr_has_absent(e.false_val, absent_lets)
        )
    if isinstance(e, TupleExpr):
        return any(_expr_has_absent(el, absent_lets) for el in e.elems)
    return False


def _collect_absent_lets(stmts: Sequence[Stmt]) -> Dict[str, Expr]:
    out: Dict[str, Expr] = {}
    for bst in stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and _expr_has_absent(bst.rhs, out):
            out[bst.targets[0]] = bst.rhs
    return out


def _unwrap_absent_mask(e: Expr, absent_lets: Dict[str, Expr]) -> Tuple[Optional[Expr], Expr]:
    """Unwrap `mask(cond, val, absent)` / `mask(cond, absent, val)` through `lift_lse` and local lets.

    Returns `(active_cond_or_none, active_inner_expr)`.
    """
    if isinstance(e, VarRef) and e.name in absent_lets:
        return _unwrap_absent_mask(absent_lets[e.name], absent_lets)
    if isinstance(e, UnaryOp) and e.op == "lift_lse":
        c, inner = _unwrap_absent_mask(e.arg, absent_lets)
        return c, UnaryOp("lift_lse", inner)
    if isinstance(e, AbsentExpr):
        return BinOp("==", NumLit(0.0), NumLit(1.0)), NumLit(0.0)
    if isinstance(e, MaskExpr):
        if isinstance(e.false_val, AbsentExpr):
            c_in, v_in = _unwrap_absent_mask(e.true_val, absent_lets)
            comb = e.cond if c_in is None else BinOp("&&", e.cond, c_in)
            return comb, v_in
        if isinstance(e.true_val, AbsentExpr):
            c_in, v_in = _unwrap_absent_mask(e.false_val, absent_lets)
            neg = UnaryOp("!", e.cond)
            comb = neg if c_in is None else BinOp("&&", neg, c_in)
            return comb, v_in
    return None, e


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
            if isinstance(st, (ParStmt, ForStmt)):
                walk(st.body, cur)
            elif isinstance(st, IfStmt):
                walk(st.then_body, cur)
                walk(st.else_body, cur)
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


def _collect_atomic_outputs(st: Stmt) -> List[str]:
    out: Set[str] = set()
    if isinstance(st, ParStmt):
        for s in st.body:
            out.update(_collect_atomic_outputs(s))
    elif isinstance(st, StoreStmt) and st.is_atomic:
        out.add(st.target)
    return sorted(out)


def _infer_ml_scalar_dtype(e: Expr, tp: TypedProgram, int_vars: Optional[Set[str]] = None) -> str:
    """Infer C/CUDA scalar dtype (`i32` | `bool` | `f32`) for a `LetStmt` RHS in ML kernels."""
    if isinstance(e, SafeIdxExpr):
        return "i32"
    if isinstance(e, UnaryOp):
        if e.op in ("!", "isfinite", "isnan", "isinf"):
            return "bool"
        if e.op in ("i32", "bit_not"):
            return "i32"
        return "f32"
    if isinstance(e, BinOp):
        if e.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"):
            return "bool"
        if e.op in ("floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr"):
            return "i32"
        return "f32"
    if isinstance(e, VarRef):
        if int_vars and e.name in int_vars:
            return "i32"
        p = tp.input_map.get(e.name)
        if p is not None and not p.shape and p.dtype == "i32":
            return "i32"
        return "f32"
    if isinstance(e, (IndexExpr, GatherExpr)):
        p = tp.input_map.get(e.tensor) or tp.state_map.get(e.tensor)
        if p is not None and p.dtype == "i32":
            return "i32"
        return "f32"
    return "f32"


def _monoid_comp_state_arity(comp: str) -> int:
    if comp in ("OnlineLSE", "ArgMin", "ArgMax"):
        return 2
    if comp in ("Welford", "Entropy"):
        return 3
    return 1


def _monoid_comp_src_kexprs(comp: str, kv: KExpr, idx_k: KExpr) -> List[KExpr]:
    if comp == "OnlineLSE":
        return [kv, KLit(1.0, "f32")]
    if comp == "Welford":
        return [KLit(1.0, "f32"), kv, KLit(0.0, "f32")]
    if comp in ("ArgMin", "ArgMax"):
        return [kv, idx_k]
    if comp == "Entropy":
        return [kv, KLit(1.0, "f32"), kv]
    return [kv]


def _unwrap_leaf_pars(p0: ParStmt) -> Optional[List[ParStmt]]:
    """If `p0` is a pure chain of singly-nested `par` loops ending in a leaf body (no nested par/tile_fold), return the chain."""
    chain = [p0]
    cur = p0
    while len(cur.body) == 1 and isinstance(cur.body[0], ParStmt):
        cur = cur.body[0]
        chain.append(cur)
    has_nested = any(
        isinstance(st, ParStmt) or (isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr))
        for st in cur.body
    )
    return None if has_nested else chain


def unwrap_outer_pars(p0: ParStmt) -> Tuple[List[ParStmt], List[Stmt]]:
    """Unwrap 1+ singly-nested outer `par` loops for N-D row-block / vector-fold kernels.

    Leaves a leaf inner `par` (with no nested `par`/`tile_fold`) intact as the inner block loop.
    """
    outer = [p0]
    cur = p0
    while len(cur.body) == 1 and isinstance(cur.body[0], ParStmt):
        nxt = cur.body[0]
        has_nested = any(
            isinstance(s, ParStmt) or (isinstance(s, LetStmt) and isinstance(s.rhs, TileFoldExpr))
            for s in nxt.body
        )
        if not has_nested:
            break
        outer.append(nxt)
        cur = nxt
    return outer, cur.body


# ============================================================================
# Master Semantics-Driven Lowering Entry Point
# ============================================================================

# Internal compiler-generated C++/CUDA/ROCm loop & tile identifiers that user let-vars
# must never shadow in lowered KernelIR (e.g., `.gbean` v2 SSA emits `v0`, `v1`, ...).
_RESERVED_LOWER_NAMES: Set[str] = {
    "t0", "v0", "k0", "m0", "n0", "d0", "c0", "r", "c_i", "dl", "c_idx", "d_col",
    "t_cnt", "v_cnt", "k_len", "d_len", "tid", "wid", "lane", "bm", "bn", "bk",
    "o_acc", "m_acc", "l_acc", "c_tile", "row_idx", "row_lin",
}


def _collect_bound_var_names(stmts: Sequence[Stmt], out: Set[str]) -> None:
    for st in stmts:
        if isinstance(st, LetStmt):
            out.update(st.targets)
            if isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                out.add(st.rhs.var)
                _collect_bound_var_names(st.rhs.body_stmts, out)
        elif isinstance(st, (ParStmt, ForStmt)):
            out.add(st.var)
            _collect_bound_var_names(st.body, out)
        elif isinstance(st, IfStmt):
            _collect_bound_var_names(st.then_body, out)
            _collect_bound_var_names(st.else_body, out)


def _rename_expr_vars(e: Expr, rmap: Dict[str, str]) -> Expr:
    if isinstance(e, VarRef):
        return VarRef(rmap.get(e.name, e.name))
    if isinstance(e, (NumLit, AbsentExpr)):
        return e
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _rename_expr_vars(e.arg, rmap))
    if isinstance(e, BinOp):
        return BinOp(e.op, _rename_expr_vars(e.lhs, rmap), _rename_expr_vars(e.rhs, rmap))
    if isinstance(e, MaskExpr):
        return MaskExpr(_rename_expr_vars(e.cond, rmap), _rename_expr_vars(e.true_val, rmap), _rename_expr_vars(e.false_val, rmap))
    if isinstance(e, ClampExpr):
        return ClampExpr(_rename_expr_vars(e.expr, rmap), _rename_expr_vars(e.lo, rmap), _rename_expr_vars(e.hi, rmap))
    if isinstance(e, IndexExpr):
        return IndexExpr(rmap.get(e.tensor, e.tensor), [None if ix is None else _rename_expr_vars(ix, rmap) for ix in e.indices])
    if isinstance(e, GatherExpr):
        return GatherExpr(rmap.get(e.tensor, e.tensor), [_rename_expr_vars(ix, rmap) for ix in e.indices])
    if isinstance(e, ContractExpr):
        return ContractExpr(
            e.node_id,
            _rename_expr_vars(e.lhs, rmap),  # type: ignore[arg-type]
            _rename_expr_vars(e.rhs, rmap),  # type: ignore[arg-type]
        )
    if isinstance(e, TupleExpr):
        return TupleExpr([_rename_expr_vars(el, rmap) for el in e.elems])
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _rename_expr_vars(e.expr, rmap), e.bound_dim)
    if isinstance(e, RandExpr):
        return RandExpr(e.op, _rename_expr_vars(e.seed, rmap), _rename_expr_vars(e.stream, rmap), _rename_expr_vars(e.step, rmap), e.bound_dim)
    if isinstance(e, PopOpExpr):
        return PopOpExpr(e.op, e.tensor, None if e.arg is None else _rename_expr_vars(e.arg, rmap))
    if isinstance(e, OracleCallExpr):
        return OracleCallExpr(e.oracle, _rename_expr_vars(e.arg, rmap))
    if isinstance(e, OuterExpr):
        return OuterExpr(_rename_expr_vars(e.lhs, rmap), _rename_expr_vars(e.rhs, rmap))
    if isinstance(e, PermuteExpr):
        return PermuteExpr(rmap.get(e.tensor, e.tensor), list(e.perm))
    if isinstance(e, SortExpr):
        return SortExpr(e.op, _rename_expr_vars(e.expr, rmap))
    if isinstance(e, TileFoldExpr):
        nrmap = dict(rmap)
        nv = nrmap.get(e.var, e.var)
        return TileFoldExpr(
            e.node_id, nv, e.bound, e.monoid,
            _rename_stmts_vars(e.body_stmts, nrmap),
            _rename_expr_vars(e.result, nrmap),
        )
    if isinstance(e, ScanFoldExpr):
        nrmap = dict(rmap)
        nv = nrmap.get(e.var, e.var)
        return ScanFoldExpr(
            e.node_id, nv, e.bound, e.monoid,
            _rename_stmts_vars(e.body_stmts, nrmap),
            _rename_expr_vars(e.result, nrmap),
            reset_cond=None if e.reset_cond is None else _rename_expr_vars(e.reset_cond, nrmap),
        )
    return e


def _rename_stmts_vars(stmts: Sequence[Stmt], rmap: Dict[str, str]) -> List[Stmt]:
    out: List[Stmt] = []
    for st in stmts:
        if isinstance(st, LetStmt):
            out.append(LetStmt([rmap.get(t, t) for t in st.targets], _rename_expr_vars(st.rhs, rmap)))
        elif isinstance(st, StoreStmt):
            out.append(StoreStmt(
                st.node_id, st.target,
                [_rename_expr_vars(ix, rmap) for ix in st.indices],
                _rename_expr_vars(st.rhs, rmap),
                is_atomic=st.is_atomic,
            ))
        elif isinstance(st, ParStmt):
            out.append(ParStmt(st.node_id, rmap.get(st.var, st.var), st.bound, _rename_stmts_vars(st.body, rmap)))
        elif isinstance(st, ForStmt):
            out.append(ForStmt(st.node_id, rmap.get(st.var, st.var), st.bound, _rename_stmts_vars(st.body, rmap)))
        elif isinstance(st, IfStmt):
            out.append(IfStmt(st.node_id, _rename_expr_vars(st.cond, rmap), _rename_stmts_vars(st.then_body, rmap), _rename_stmts_vars(st.else_body, rmap)))
        else:
            out.append(st)
    return out


def _sanitize_reserved_user_vars(tp: TypedProgram) -> TypedProgram:
    """Alpha-rename ONLY user-bound variables that collide with internal lowered C++/CUDA loop names.
    Programs with no collisions are returned untouched (zero overhead, identical IR)."""
    prog = tp.program
    used: Set[str] = {p.name for p in prog.all_params()} | set(tp.dims)
    bound: Set[str] = set()
    _collect_bound_var_names(prog.body, bound)
    colliding = sorted(bound & _RESERVED_LOWER_NAMES)
    if not colliding:
        return tp
    all_taken = used | bound | _RESERVED_LOWER_NAMES
    rmap: Dict[str, str] = {}
    for nm in colliding:
        cand = f"u_{nm}"
        idx = 1
        while cand in all_taken:
            cand = f"u_{nm}_{idx}"
            idx += 1
        rmap[nm] = cand
        all_taken.add(cand)
    from bean_ast import BeanProgram
    from bean_typecheck import typecheck_program
    new_prog = BeanProgram(
        name=prog.name,
        inputs=list(prog.inputs),
        outputs=list(prog.outputs),
        body=_rename_stmts_vars(prog.body, rmap),
        states=list(prog.states),
        oracles=list(prog.oracles),
    )
    return typecheck_program(new_prog)


def lower_typed_program(
    tp: TypedProgram,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    """Lower ANY valid TypedProgram -> Executable KernelModule without operator-name dispatch."""
    orig_prog = tp.program
    tp = _sanitize_reserved_user_vars(tp)
    prog = tp.program

    # Pattern 5: Composable Algorithmic / Stateful / Oracle Programs (bounded for/if/state/RNG/pop/oracle)
    if prog.is_algorithmic:
        km = _lower_algorithmic(tp, target, sched, q_vec)
        km.program = orig_prog
        return km

    if len(prog.body) != 1 or not isinstance(prog.body[0], ParStmt):
        raise BeanCompileError("Top-level Bean kernel body must be a single `par` region (or use `for`/`state`/`oracle`)")

    p0 = prog.body[0]

    # Pattern 3: Exact 2D nested `par m { par n { ... } }` OR N-D (>= 3) leaf `par` chain with contractions
    leaf_chain = _unwrap_leaf_pars(p0)
    if leaf_chain is not None and len(leaf_chain) >= 2:
        if len(leaf_chain) == 2 or find_contracts_in_stmt(leaf_chain[-1]):
            km = _lower_par2d(tp, leaf_chain[-2], leaf_chain[-1], target, sched, q_vec, batch_pars=leaf_chain[:-2])
            km.program = orig_prog
            return km

    outer_pars, inner_body = unwrap_outer_pars(p0)

    # Pattern 4: Vector-valued `tile_fold` (OnlineSoftmax(D) / SumVec(D): FlashAttention, FLCE bwd dH...)
    vec_fold_lets = [
        st for st in inner_body
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and tp.monoids[st.rhs.node_id].vec_dim is not None
    ]
    if vec_fold_lets:
        if len(vec_fold_lets) != 1:
            raise BeanCompileError(f"Expected 1 vector-valued tile_fold per block, found {len(vec_fold_lets)}")
        km = _lower_vector_fold(tp, outer_pars, inner_body, vec_fold_lets[0], target, sched, q_vec)
        km.program = orig_prog
        return km

    contracts_all = find_contracts_in_stmt(p0)

    # Pattern 2: 1+ outer `par` with a scalar `tile_fold` containing >= 1 `contract`
    if contracts_all:
        contract_folds = [
            st.rhs for st in inner_body
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and find_contracts_in_expr(st.rhs)
        ]
        if len(contract_folds) != 1:
            raise BeanCompileError(
                f"Par with contractions requires exactly 1 contracting tile_fold, found {len(contract_folds)}"
            )
        km = _lower_tiled_contract_fold(tp, outer_pars, contract_folds[0], target, sched, q_vec)
        km.program = orig_prog
        return km

    # Pattern 1: N-D Row-Block (1+ outer `par`, 0+ scalar `tile_fold`s, 0+ inner `par`/stores)
    km = _lower_row_block(tp, outer_pars, inner_body, target, sched, q_vec)
    km.program = orig_prog
    return km


# ============================================================================
# Pattern 1: N-D Row-Block Lowering (RMSNorm, LayerNorm, Softmax, GroupNorm, RoPE, RMSNorm Bwd...)
# ============================================================================

def _lower_row_block(
    tp: TypedProgram,
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    prog = tp.program
    p0 = outer_pars[0]
    row_var = p0.var
    row_bound = p0.bound
    is_1d_outer = (len(outer_pars) == 1)
    body: List[KStmt] = []
    smem_bytes = 0
    atomic_outputs = _collect_atomic_outputs(p0)
    uses_atomic = len(atomic_outputs) > 0

    if target in ("cuda", "rocm"):
        ws = int(sched.get(f"{p0.node_id}.wave_size", 64)) if target == "rocm" else 32
        blk = int(sched[f"{p0.node_id}.block_size"])
        if is_1d_outer:
            body.append(KDeclScalar(row_var, "i32", KVar("blockIdx.x")))
            body.append(KEarlyReturn(KBinOp(">=", KVar(row_var), KVar(row_bound)), uniformity="ctaUniform"))
            grid_x_expr = row_bound
        else:
            tot_kexpr: KExpr = KVar(outer_pars[0].bound)
            for opar in outer_pars[1:]:
                tot_kexpr = KBinOp("*", tot_kexpr, KVar(opar.bound))
            body.append(KDeclScalar("_flat_bid", "i32", KVar("blockIdx.x")))
            body.append(KDeclScalar("_total_blks", "i32", tot_kexpr))
            body.append(KEarlyReturn(KBinOp(">=", KVar("_flat_bid"), KVar("_total_blks")), uniformity="ctaUniform"))
            body.append(KDeclScalar("_rem_bid", "i32", KVar("_flat_bid")))
            for opar in reversed(outer_pars[1:]):
                body.append(KDeclScalar(opar.var, "i32", KBinOp("%", KVar("_rem_bid"), KVar(opar.bound))))
                body.append(KAssign(KVar("_rem_bid"), KBinOp("/", KVar("_rem_bid"), KVar(opar.bound))))
            body.append(KDeclScalar(outer_pars[0].var, "i32", KVar("_rem_bid")))
            grid_x_expr = " * ".join(op.bound for op in outer_pars)
        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))

        # Check max state width needed for block reductions
        max_monoid_slots = 0
        for st in inner_body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                minfo = tp.monoids[st.rhs.node_id]
                max_monoid_slots = max(max_monoid_slots, minfo.state_arity)
        if max_monoid_slots > 0:
            body.append(KDeclSmem("sm_red", "f32", elems_per_stage=blk * max_monoid_slots, stages=1, dynamic=False))
            smem_bytes = blk * max_monoid_slots * 4

        for st in inner_body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                minfo = tp.monoids[f.node_id]
                fast_math = sched.get(f"{f.node_id}.math_mode", "ieee") == "fast"
                red_mode = sched.get(f"{f.node_id}.reduce_mode", "warp_shfl")
                vec_w = int(sched.get(f"{f.node_id}.vec_width", 1))
                unroll = int(sched.get(f"{f.node_id}.unroll", 1))

                # Declare local monoid state variables
                state_vars = [KVar(t) for t in st.targets]
                for i_t, t in enumerate(st.targets):
                    st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
                    body.append(KDeclScalar(t, st_dt))
                body.append(KMonoidInit(minfo, state_vars))

                lse_fast = fast_math and ("OnlineLSE" in minfo.components)
                # Build scalar fold iteration body (supporting explicit `absent` reduction guards)
                absent_lets_p1: Dict[str, Expr] = {
                    bst.targets[0]: bst.rhs
                    for bst in f.body_stmts
                    if isinstance(bst, LetStmt) and len(bst.targets) == 1 and _expr_has_absent(bst.rhs)
                }
                whole_act_p1, res_unwrapped_p1 = _unwrap_absent_mask(f.result, absent_lets_p1)

                def build_fold_iter(idx_expr: KExpr, vec_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None) -> List[KStmt]:
                    sub: List[KStmt] = []
                    vmap = {f.var: idx_expr}
                    for bst in f.body_stmts:
                        assert isinstance(bst, LetStmt)
                        if bst.targets[0] in absent_lets_p1:
                            continue
                        sub.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp),
                                               _lower_expr(bst.rhs, tp, vmap, {}, fast_math, vec_subst)))
                    comp_exprs = _monoid_component_inputs(res_unwrapped_p1, minfo)
                    # Check per-component absent guards
                    comp_guards: List[Tuple[Optional[Expr], Expr]] = [
                        _unwrap_absent_mask(ce, absent_lets_p1) for ce in comp_exprs
                    ]
                    if whole_act_p1 is None and all(cg is None for cg, _ in comp_guards):
                        src_vars: List[KExpr] = []
                        for comp, (_, ce_in) in zip(minfo.components, comp_guards):
                            kv = _lower_expr(ce_in, tp, vmap, {}, fast_math, vec_subst)
                            src_vars.extend(_monoid_comp_src_kexprs(comp, kv, idx_expr))
                        sub.append(KMonoidCombine(minfo, state_vars, src_vars, fast_math=lse_fast))
                    else:
                        pos_s = 0
                        for comp, (cg, ce_in) in zip(minfo.components, comp_guards):
                            eff_c = whole_act_p1 if cg is None else (cg if whole_act_p1 is None else BinOp("&&", whole_act_p1, cg))
                            c_ar = _monoid_comp_state_arity(comp)
                            c_minfo = MonoidInfo(comp, (comp,), c_ar, 1)
                            c_sv = state_vars[pos_s : pos_s + c_ar]
                            pos_s += c_ar
                            kv = _lower_expr(ce_in, tp, vmap, {}, fast_math, vec_subst)
                            c_src = _monoid_comp_src_kexprs(comp, kv, idx_expr)
                            comb_st = KMonoidCombine(c_minfo, c_sv, c_src, fast_math=lse_fast)
                            if eff_c is not None:
                                sub.append(KIf(_lower_expr(eff_c, tp, vmap, {}, fast_math, vec_subst), uniformity="laneVarying", then_body=[comb_st]))
                            else:
                                sub.append(comb_st)
                    return sub

                # Generic symbolic interval / disjoint-union tile-skipping for masked scalar folds
                skip_plan = extract_fold_active_interval(f, minfo, tp, [op.var for op in outer_pars])
                if skip_plan is not None:
                    rg_k = (
                        _lower_expr(skip_plan.runtime_full_guard, tp, {}, {}, False)
                        if skip_plan.runtime_full_guard is not None else None
                    )
                    seg_stmts, seg_bounds = skip_plan.lower_union_bounds_kstmts(1, guard_k=rg_k, prefix=f"_fs_{f.node_id}")
                    body.extend(seg_stmts)
                    for seg_s, seg_e in seg_bounds:
                        body.append(KLoop(
                            var=f.var, start=KBinOp("+", seg_s, KVar("tid")), end=seg_e, step=KLit(blk, "i32"),
                            body=build_fold_iter(KVar(f.var)), unroll=unroll,
                            fold_monoid=minfo.name, fold_chunk_size=blk,
                        ))
                    body.append(KBlockReduce(
                        monoid=minfo, state_vars=state_vars, smem_buf="sm_red",
                        blk_size=blk, reduce_mode=red_mode, fast_math=lse_fast,
                        warp_size=ws,
                    ))
                    continue

                # Check if cleanly vectorizable along f.bound (contiguous 1D/2D f32 accesses)
                vec_accesses = None
                if is_1d_outer and vec_w in (2, 4) and not f.body_stmts and minfo.input_arity == 1:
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
                    warp_size=ws,
                ))

            elif isinstance(st, LetStmt):
                p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                dt = _infer_ml_scalar_dtype(st.rhs, tp)
                body.append(KDeclScalar(st.targets[0], dt, _lower_expr(st.rhs, tp, {}, {}, p0_fast)))

            elif isinstance(st, ParStmt):
                # Inner 1D parallel loop (e.g. pointwise epilogue over D / M / Dh)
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
                            dt = _infer_ml_scalar_dtype(ist.rhs, tp)
                            sub.append(KDeclScalar(vname, dt,
                                                   _lower_expr(ist.rhs, tp, vmap, {}, fast_math, vec_subst)))
                            if lane_tag:
                                vmap[ist.targets[0]] = KVar(vname)
                        elif isinstance(ist, StoreStmt):
                            val = _lower_expr(ist.rhs, tp, vmap, {}, fast_math, vec_subst)
                            keys = tuple(_idx_key(ix) for ix in ist.indices)
                            if collect_store is not None and not ist.is_atomic and (ist.target, keys) in collect_store:
                                collect_store[(ist.target, keys)].append(val)
                            else:
                                op = tp.output_map[ist.target]
                                kidxs = [_lower_index_expr(ix, tp, vmap, {}, fast_math, vec_subst) for ix in ist.indices]
                                sub.append(KStoreGmem(
                                    tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                                    val=val, dtype=op.dtype, is_atomic=ist.is_atomic,
                                    ownership=OutputOwnership("row_1d_threads", blk, 1, 1, blk, ist.is_atomic),
                                ))
                    return sub

                vec_info = _collect_stmts_contiguous_accesses(st.body, row_var, col_var, tp) if (is_1d_outer and vec_w in (2, 4)) else None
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
                kidxs = [_lower_index_expr(ix, tp, {}, {}, p0_fast) for ix in st.indices]
                store_stmt = KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, {}, {}, p0_fast),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                )
                body.append(KIf(KBinOp("==", KVar("tid"), KLit(0, "i32")), uniformity="laneVarying", then_body=[store_stmt]))

        launch = LaunchMeta(
            target=target, grid_expr=(grid_x_expr, "1", "1"), block_dims=(blk, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=blk, uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs, warp_size=ws,
        )

    else:
        # CPU: OpenMP parallel over outer `par` loop(s)
        threads = int(sched[f"{p0.node_id}.threads"])
        row_body: List[KStmt] = []
        local_arr_subst: Dict[Tuple[str, Tuple[str, ...]], KExpr] = {}
        for st in inner_body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                minfo = tp.monoids[f.node_id]
                fast_math = sched.get(f"{f.node_id}.math_mode", "ieee") == "fast"
                # TopK(K) streaming fold on CPU (stack-allocated K-element sorted arrays)
                if minfo.topk_k is not None:
                    k_lim = minfo.topk_k
                    v_arr, i_arr = st.targets[0], st.targets[1]
                    row_body.append(KDeclArray(v_arr, "f32", [k_lim], KLit(-1e30, "f32")))
                    row_body.append(KDeclArray(i_arr, "i32", [k_lim], KLit(0, "i32")))
                    local_arr_subst[(v_arr, ("__arr__",))] = KVar(v_arr)
                    local_arr_subst[(i_arr, ("__arr__",))] = KVar(i_arr)
                    absent_lets_tk: Dict[str, Expr] = {
                        bst.targets[0]: bst.rhs
                        for bst in f.body_stmts
                        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and _expr_has_absent(bst.rhs)
                    }
                    tk_act, tk_res = _unwrap_absent_mask(f.result, absent_lets_tk)
                    tk_body: List[KStmt] = []
                    for bst in f.body_stmts:
                        assert isinstance(bst, LetStmt)
                        if bst.targets[0] in absent_lets_tk:
                            continue
                        tk_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, {}, {}, fast_math, local_arr_subst)))
                    ins_stmts: List[KStmt] = [
                        KDeclScalar("_tk_v", "f32", _lower_expr(tk_res, tp, {}, {}, fast_math, local_arr_subst)),
                        KDeclScalar("_tk_i", "i32", KVar(f.var)),
                    ]
                    for ki in range(k_lim):
                        ki_k = KLit(ki, "i32")
                        cmp_better = KBinOp(
                            "||",
                            KBinOp(">", KVar("_tk_v"), KArrayRef(v_arr, [ki_k])),
                            KBinOp("&&", KBinOp("==", KVar("_tk_v"), KArrayRef(v_arr, [ki_k])), KBinOp("<", KVar("_tk_i"), KArrayRef(i_arr, [ki_k]))),
                        )
                        ins_stmts.append(KIf(cmp_better, uniformity="laneVarying", then_body=[
                            KDeclScalar("_sw_v", "f32", KArrayRef(v_arr, [ki_k])),
                            KDeclScalar("_sw_i", "i32", KArrayRef(i_arr, [ki_k])),
                            KAssign(KArrayRef(v_arr, [ki_k]), KVar("_tk_v")),
                            KAssign(KArrayRef(i_arr, [ki_k]), KVar("_tk_i")),
                            KAssign(KVar("_tk_v"), KVar("_sw_v")),
                            KAssign(KVar("_tk_i"), KVar("_sw_i")),
                        ]))
                    if tk_act is not None:
                        tk_body.append(KIf(_lower_expr(tk_act, tp, {}, {}, fast_math, local_arr_subst), uniformity="laneVarying", then_body=ins_stmts))
                    else:
                        tk_body.extend(ins_stmts)
                    row_body.append(KLoop(var=f.var, start=KLit(0, "i32"), end=KVar(f.bound), step=KLit(1, "i32"), body=tk_body, fold_monoid=minfo.name, fold_chunk_size=1))
                    continue

                state_vars = [KVar(t) for t in st.targets]
                for i_t, t in enumerate(st.targets):
                    st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
                    row_body.append(KDeclScalar(t, st_dt))
                row_body.append(KMonoidInit(minfo, state_vars))

                absent_lets_cpu1: Dict[str, Expr] = {
                    bst.targets[0]: bst.rhs
                    for bst in f.body_stmts
                    if isinstance(bst, LetStmt) and len(bst.targets) == 1 and _expr_has_absent(bst.rhs)
                }
                whole_act_cpu1, res_unwrapped_cpu1 = _unwrap_absent_mask(f.result, absent_lets_cpu1)

                fbody: List[KStmt] = []
                for bst in f.body_stmts:
                    assert isinstance(bst, LetStmt)
                    if bst.targets[0] in absent_lets_cpu1:
                        continue
                    fbody.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, {}, {}, fast_math, local_arr_subst)))
                comp_exprs = _monoid_component_inputs(res_unwrapped_cpu1, minfo)
                comp_guards_c = [_unwrap_absent_mask(ce, absent_lets_cpu1) for ce in comp_exprs]
                if whole_act_cpu1 is None and all(cg is None for cg, _ in comp_guards_c):
                    src_vars: List[KExpr] = []
                    for comp, (_, ce_in) in zip(minfo.components, comp_guards_c):
                        kv = _lower_expr(ce_in, tp, {}, {}, fast_math, local_arr_subst)
                        src_vars.extend(_monoid_comp_src_kexprs(comp, kv, KVar(f.var)))
                    fbody.append(KMonoidCombine(minfo, state_vars, src_vars, fast_math=False))
                else:
                    pos_s = 0
                    for comp, (cg, ce_in) in zip(minfo.components, comp_guards_c):
                        eff_c = whole_act_cpu1 if cg is None else (cg if whole_act_cpu1 is None else BinOp("&&", whole_act_cpu1, cg))
                        c_ar = _monoid_comp_state_arity(comp)
                        c_minfo = MonoidInfo(comp, (comp,), c_ar, 1)
                        c_sv = state_vars[pos_s : pos_s + c_ar]
                        pos_s += c_ar
                        kv = _lower_expr(ce_in, tp, {}, {}, fast_math, local_arr_subst)
                        c_src = _monoid_comp_src_kexprs(comp, kv, KVar(f.var))
                        comb_st = KMonoidCombine(c_minfo, c_sv, c_src, fast_math=False)
                        if eff_c is not None:
                            fbody.append(KIf(_lower_expr(eff_c, tp, {}, {}, fast_math, local_arr_subst), uniformity="laneVarying", then_body=[comb_st]))
                        else:
                            fbody.append(comb_st)
                skip_plan = extract_fold_active_interval(f, minfo, tp, [op.var for op in outer_pars])
                if skip_plan is not None:
                    rg_k = (
                        _lower_expr(skip_plan.runtime_full_guard, tp, {}, {}, False, local_arr_subst)
                        if skip_plan.runtime_full_guard is not None else None
                    )
                    seg_stmts, seg_bounds = skip_plan.lower_union_bounds_kstmts(1, guard_k=rg_k, prefix=f"_fs_{f.node_id}")
                    row_body.extend(seg_stmts)
                    for seg_s, seg_e in seg_bounds:
                        row_body.append(KLoop(
                            var=f.var, start=seg_s, end=seg_e, step=KLit(1, "i32"),
                            body=fbody, unroll=1,
                            fold_monoid=minfo.name, fold_chunk_size=1,
                        ))
                else:
                    row_body.append(KLoop(
                        var=f.var, start=KLit(0, "i32"), end=KVar(f.bound), step=KLit(1, "i32"),
                        body=fbody, unroll=1,
                        fold_monoid=minfo.name, fold_chunk_size=1,
                    ))
                # Normalize empty ArgMin/ArgMax index (-1 -> 0)
                pos_n = 0
                for comp in minfo.components:
                    c_ar = _monoid_comp_state_arity(comp)
                    if comp in ("ArgMin", "ArgMax"):
                        idx_v = KVar(st.targets[pos_n + 1])
                        row_body.append(KIf(KBinOp("<", idx_v, KLit(0, "i32")), uniformity="laneVarying", then_body=[
                            KAssign(idx_v, KLit(0, "i32")),
                        ]))
                    pos_n += c_ar
            elif isinstance(st, LetStmt):
                row_body.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(st.rhs, tp), _lower_expr(st.rhs, tp, {}, {}, False, local_arr_subst)))
            elif isinstance(st, ParStmt):
                inner: List[KStmt] = []
                for ist in st.body:
                    if isinstance(ist, LetStmt):
                        inner.append(KDeclScalar(ist.targets[0], _infer_ml_scalar_dtype(ist.rhs, tp), _lower_expr(ist.rhs, tp, {}, {}, False, local_arr_subst)))
                    elif isinstance(ist, StoreStmt):
                        op = tp.output_map[ist.target]
                        kidxs = [_lower_index_expr(ix, tp, {}, {}, False, local_arr_subst) for ix in ist.indices]
                        inner.append(KStoreGmem(
                            tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=_lower_expr(ist.rhs, tp, {}, {}, False, local_arr_subst),
                            dtype=op.dtype, is_atomic=ist.is_atomic,
                            ownership=OutputOwnership("row_1d_threads", 1, 1, 1, 1, ist.is_atomic),
                        ))
                row_body.append(KLoop(
                    var=st.var, start=KLit(0, "i32"), end=KVar(st.bound), step=KLit(1, "i32"),
                    body=inner, unroll=1,
                ))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_index_expr(ix, tp, {}, {}, False, local_arr_subst) for ix in st.indices]
                row_body.append(KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, {}, {}, False, local_arr_subst),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                ))

        cur_loop_body = row_body
        for idx_op in range(len(outer_pars) - 1, -1, -1):
            opar = outer_pars[idx_op]
            cur_loop_body = [KLoop(
                var=opar.var, start=KLit(0, "i32"), end=KVar(opar.bound), step=KLit(1, "i32"),
                body=cur_loop_body, is_omp=(idx_op == 0), omp_threads=threads if idx_op == 0 else 1,
            )]
        body.extend(cur_loop_body)
        launch = LaunchMeta(
            target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=threads, uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs,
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

def _free_vars_expr(e: Expr) -> Set[str]:
    """Collect all variable names referenced in an AST expression."""
    out: Set[str] = set()
    if isinstance(e, VarRef):
        out.add(e.name)
    elif isinstance(e, IndexExpr):
        for ix in e.indices:
            if ix is not None:
                out.update(_free_vars_expr(ix))
    elif isinstance(e, UnaryOp):
        out.update(_free_vars_expr(e.arg))
    elif isinstance(e, BinOp):
        out.update(_free_vars_expr(e.lhs))
        out.update(_free_vars_expr(e.rhs))
    elif isinstance(e, MaskExpr):
        out.update(_free_vars_expr(e.cond))
        out.update(_free_vars_expr(e.true_val))
        out.update(_free_vars_expr(e.false_val))
    elif isinstance(e, SafeIdxExpr):
        out.update(_free_vars_expr(e.expr))
    elif isinstance(e, GatherExpr):
        out.update(_free_vars_expr(e.idx))
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            out.update(_free_vars_expr(el))
    return out


def _resolve_2axis_contract(
    ci: ContractInfo, axis0_var: str, axis1_var: str
) -> Tuple[bool, bool, str, List[Expr], str, List[Expr]]:
    """Classify how a typed `ContractInfo` (rank >= 2) maps onto two tiled axes `(axis0_var, axis1_var)`.

    Returns `(separable, swapped, a_tensor, a_prefix_exprs, b_tensor, b_prefix_exprs)` where:
      - `a_*` depends at most on `axis0_var` (and batch vars), tiled along `sA`,
      - `b_*` depends at most on `axis1_var` (and batch vars), tiled along `sB`,
      - `swapped=True` means `a_*` came from `ci.rhs_*` and `b_*` came from `ci.lhs_*`.
    """
    lhs_vars: Set[str] = set()
    for ix in ci.lhs_prefix_exprs:
        lhs_vars.update(_free_vars_expr(ix))
    rhs_vars: Set[str] = set()
    for ix in ci.rhs_prefix_exprs:
        rhs_vars.update(_free_vars_expr(ix))
    lhs_uses_0 = axis0_var in lhs_vars
    lhs_uses_1 = axis1_var in lhs_vars
    rhs_uses_0 = axis0_var in rhs_vars
    rhs_uses_1 = axis1_var in rhs_vars
    if not lhs_uses_1 and not rhs_uses_0:
        return True, False, ci.lhs_tensor, ci.lhs_prefix_exprs, ci.rhs_tensor, ci.rhs_prefix_exprs
    if not lhs_uses_0 and not rhs_uses_1:
        return True, True, ci.rhs_tensor, ci.rhs_prefix_exprs, ci.lhs_tensor, ci.lhs_prefix_exprs
    return False, False, ci.lhs_tensor, ci.lhs_prefix_exprs, ci.rhs_tensor, ci.rhs_prefix_exprs


def _lower_prefix_kexprs(
    prefix_exprs: List[Expr],
    tp: TypedProgram,
    var_subst: Dict[str, KExpr],
    fast_math: bool,
    hoist_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
) -> List[KExpr]:
    return [
        _lower_index_expr(ix, tp, var_subst, {}, fast_math, hoist_subst)
        for ix in prefix_exprs
    ]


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
    outer_pars: List[ParStmt],
    fold: TileFoldExpr,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    prog = tp.program
    p0 = outer_pars[0]
    batch_pars = outer_pars[:-1]
    p_row = outer_pars[-1]
    row_var = p_row.var
    row_bound = p_row.bound
    col_var = fold.var
    col_bound = fold.bound
    minfo = tp.monoids[fold.node_id]
    contracts = find_contracts_in_expr(fold)
    body: List[KStmt] = []
    uses_atomic = any(isinstance(st, StoreStmt) and st.is_atomic for st in p_row.body)

    # Locate the LetStmt binding `fold` and any pre-fold Lets in `p_row.body`
    fold_let = next(
        st for st in p_row.body if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and st.rhs.node_id == fold.node_id
    )
    pre_lets: List[LetStmt] = []
    for st in p_row.body:
        if st is fold_let:
            break
        if isinstance(st, LetStmt):
            pre_lets.append(st)

    if target in ("cuda", "rocm"):
        ws = int(sched.get(f"{p0.node_id}.wave_size", 64)) if target == "rocm" else 32
        log2_ws = ws.bit_length() - 1
        wmask = 0xFFFFFFFFFFFFFFFF if ws == 64 else 0xFFFFFFFF
        warps = int(sched[f"{p0.node_id}.warps"])
        thr = warps * ws
        bt = int(sched[f"{p0.node_id}.tile_m"])
        bv = int(sched[f"{fold.node_id}.tile_chunk"])
        stages = int(sched[f"{fold.node_id}.pipe_stages"])
        fast_math = sched.get(f"{fold.node_id}.math_mode", "ieee") == "fast"
        lse_fast = fast_math and ("OnlineLSE" in minfo.components)
        rpw = (bt + warps - 1) // warps
        vpl = (bv + ws - 1) // ws
        exact_bt = (bt % warps == 0)

        # General LICM: hoist read-only 1D loads indexed solely by `row_var` out of the `v0` loop!
        hoisted_1d = _collect_row_invariant_1d_loads(fold.body_stmts, fold.result, row_var, tp)

        if batch_pars:
            if len(batch_pars) == 1:
                body.append(KDeclScalar(batch_pars[0].var, "i32", KVar("blockIdx.y")))
                body.append(KEarlyReturn(KBinOp(">=", KVar(batch_pars[0].var), KVar(batch_pars[0].bound)), uniformity="ctaUniform"))
                grid_y_expr = batch_pars[0].bound
            else:
                tot_b: KExpr = KVar(batch_pars[0].bound)
                for bp in batch_pars[1:]:
                    tot_b = KBinOp("*", tot_b, KVar(bp.bound))
                body.append(KDeclScalar("_flat_by", "i32", KVar("blockIdx.y")))
                body.append(KDeclScalar("_total_by", "i32", tot_b))
                body.append(KEarlyReturn(KBinOp(">=", KVar("_flat_by"), KVar("_total_by")), uniformity="ctaUniform"))
                body.append(KDeclScalar("_rem_by", "i32", KVar("_flat_by")))
                for bp in reversed(batch_pars[1:]):
                    body.append(KDeclScalar(bp.var, "i32", KBinOp("%", KVar("_rem_by"), KVar(bp.bound))))
                    body.append(KAssign(KVar("_rem_by"), KBinOp("/", KVar("_rem_by"), KVar(bp.bound))))
                body.append(KDeclScalar(batch_pars[0].var, "i32", KVar("_rem_by")))
                grid_y_expr = " * ".join(bp.bound for bp in batch_pars)
        else:
            grid_y_expr = "1"

        body.append(KDeclScalar("t_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bt, "i32"))))
        body.append(KEarlyReturn(KBinOp(">=", KVar("t_base"), KVar(row_bound)), uniformity="ctaUniform"))
        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
        body.append(KDeclScalar("wid", "i32", KBinOp(">>", KVar("tid"), KLit(log2_ws, "i32"))))
        body.append(KDeclScalar("lane", "i32", KBinOp("&", KVar("tid"), KLit(ws - 1, "i32"))))

        # Emit batch-only pre-lets (not referencing row_var) at CTA scope
        row_dep_pre_lets: List[LetStmt] = []
        for pl in pre_lets:
            if row_var in _free_vars_expr(pl.rhs):
                row_dep_pre_lets.append(pl)
            else:
                body.append(KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, {}, {}, fast_math)))

        # Allocate SMEM slabs for each separable contract node inside the fold
        total_smem_floats = 0
        c_specs: List[Tuple[ContractExpr, int, SwizzleSpec, int, bool, str, List[Expr], str, List[Expr]]] = []
        non_sep_contracts: List[ContractExpr] = []
        for c in contracts:
            ci = tp.contracts[c.node_id]
            sep, swapped, a_t, a_pref, b_t, b_pref = _resolve_2axis_contract(ci, row_var, col_var)
            if not sep or any(pl.targets[0] in set().union(*(_free_vars_expr(ix) for ix in a_pref + b_pref)) for pl in row_dep_pre_lets):
                non_sep_contracts.append(c)
                continue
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
            c_specs.append((c, bk, swz, h_slab, swapped, a_t, a_pref, b_t, b_pref))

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
        for c, bk, swz, h_slab, swapped, a_t, a_pref, b_t, b_pref in c_specs:
            ci = tp.contracts[c.node_id]
            k_dim = ci.k_dim
            unroll = int(sched[f"{c.node_id}.unroll"])
            snake = sched.get(f"{c.node_id}.mma_order", "row") == "snake"
            log2_bk = bk.bit_length() - 1
            bk_mask = bk - 1
            a_unroll = 1
            b_unroll = 1
            a_pref_k = _lower_prefix_kexprs(a_pref, tp, {row_var: KVar("gr")}, fast_math)
            b_pref_k = _lower_prefix_kexprs(b_pref, tp, {col_var: KVar("gv")}, fast_math)

            chunk_body.append(KDeclArray(f"acc_{c.node_id}", "f32", [rpw, vpl], init_val=KLit(0.0, "f32")))
            chunk_body.append(KDeclScalar(f"nk_{c.node_id}", "i32",
                                          KBinOp(">>", KBinOp("+", KVar(k_dim), KLit(bk - 1, "i32")), KLit(log2_bk, "i32"))))

            def emit_g2s_load(k0_expr: KExpr, slot_expr: KExpr) -> List[KStmt]:
                ld: List[KStmt] = []
                # Load sA (respecting actual typed prefix indices `a_pref`!)
                a_body: List[KStmt] = [
                    KDeclScalar("tr", "i32", KBinOp(">>", KVar("idx"), KLit(log2_bk, "i32"))),
                    KDeclScalar("kk", "i32", KBinOp("&", KVar("idx"), KLit(bk_mask, "i32"))),
                    KDeclScalar("gr", "i32", KBinOp("+", KVar("t_base"), KVar("tr"))),
                    KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("kk"))),
                    KStoreSmem(
                        buf_name=f"sA_{c.node_id}", slot_expr=slot_expr, idx_expr=KVar("idx"),
                        val=KSelect(
                            KBinOp("&&", KBinOp("<", KVar("gr"), KVar(row_bound)), KBinOp("<", KVar("gk"), KVar(k_dim))),
                            KLoadGmem(a_t, _u64_offset(tp.input_map[a_t].shape, a_pref_k + [KVar("gk")]), dtype=tp.input_map[a_t].dtype),
                            KLit(0.0, "f32"),
                        ),
                        coop_threads=thr, coop_elems=h_slab,
                    ),
                ]
                ld.append(KLoop("idx", KVar("tid"), KLit(h_slab, "i32"), KLit(thr, "i32"), a_body, unroll=a_unroll))
                # Load sB (swizzled, respecting actual typed prefix indices `b_pref`!)
                b_body: List[KStmt] = [
                    KDeclScalar("vr", "i32", KBinOp(">>", KVar("idx"), KLit(log2_bk, "i32"))),
                    KDeclScalar("kk", "i32", KBinOp("&", KVar("idx"), KLit(bk_mask, "i32"))),
                    KDeclScalar("gv", "i32", KBinOp("+", KVar("v0"), KVar("vr"))),
                    KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("kk"))),
                    KStoreSmem(
                        buf_name=f"sB_{c.node_id}", slot_expr=slot_expr, idx_expr=KVar("idx"),
                        val=KSelect(
                            KBinOp("&&", KBinOp("<", KVar("gv"), KVar(col_bound)), KBinOp("<", KVar("gk"), KVar(k_dim))),
                            KLoadGmem(b_t, _u64_offset(tp.input_map[b_t].shape, b_pref_k + [KVar("gk")]), dtype=tp.input_map[b_t].dtype),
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
                    vc = KVar("lane") if vp == 0 else KBinOp("+", KVar("lane"), KLit(vp * ws, "i32"))
                    sm_load = KLoadSmem(
                        f"sB_{c.node_id}", slot_expr,
                        KBinOp("+", KBinOp("<<", vc, KLit(log2_bk, "i32")), KVar("kk")),
                        swizzle=swz, width_bytes=4,
                    )
                    w_val: KExpr = sm_load if ((vp + 1) * ws <= bv) else KSelect(KBinOp("<", vc, KLit(bv, "i32")), sm_load, KLit(0.0, "f32"))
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
                    fma_lhs, fma_rhs = (KArrayRef("w_reg", [vp_e]), KVar("hv")) if swapped else (KVar("hv"), KArrayRef("w_reg", [vp_e]))
                    r_body.append(KAssign(
                        KArrayRef(f"acc_{c.node_id}", [KVar("r"), vp_e]),
                        KFma(fma_lhs, fma_rhs, KArrayRef(f"acc_{c.node_id}", [KVar("r"), vp_e])),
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
            vc_e = KVar("lane") if vp == 0 else KBinOp("+", KVar("lane"), KLit(vp * ws, "i32"))
            gv_e = KBinOp("+", KVar("v0"), vc_e)
            valid_cond = KBinOp(
                "&&",
                KBinOp(">=", KVar("gr_row"), KLit(0, "i32")),
                KBinOp("<", gv_e, KVar(col_bound)) if ((vp + 1) * ws <= bv)
                else KBinOp("&&", KBinOp("<", vc_e, KLit(bv, "i32")), KBinOp("<", gv_e, KVar(col_bound))),
            )
            vmap = {row_var: KVar("gr_row"), col_var: gv_e}
            cmap: Dict[str, KExpr] = {
                c.node_id: KArrayRef(f"acc_{c.node_id}", [KVar("r"), KLit(vp, "i32")])
                for c, _, _, _, _, _, _, _, _ in c_specs
            }
            vp_body: List[KStmt] = []
            for pl in row_dep_pre_lets:
                vp_body.append(KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, vmap, {}, fast_math, hoist_subst)))
            for nc in non_sep_contracts:
                nci = tp.contracts[nc.node_id]
                acc_nc = f"dot_{nc.node_id}_{vp}"
                l_pref = _lower_prefix_kexprs(nci.lhs_prefix_exprs, tp, vmap, fast_math, hoist_subst)
                r_pref = _lower_prefix_kexprs(nci.rhs_prefix_exprs, tp, vmap, fast_math, hoist_subst)
                vp_body.append(KDeclScalar(acc_nc, "f32", KLit(0.0, "f32")))
                vp_body.append(KLoop("kk", KLit(0, "i32"), KVar(nci.k_dim), KLit(1, "i32"), [
                    KAssign(
                        KVar(acc_nc),
                        KFma(
                            KLoadGmem(nci.lhs_tensor, _u64_offset(tp.input_map[nci.lhs_tensor].shape, l_pref + [KVar("kk")]), dtype=tp.input_map[nci.lhs_tensor].dtype),
                            KLoadGmem(nci.rhs_tensor, _u64_offset(tp.input_map[nci.rhs_tensor].shape, r_pref + [KVar("kk")]), dtype=tp.input_map[nci.rhs_tensor].dtype),
                            KVar(acc_nc),
                        ),
                    ),
                ], dot_k_chunk=1))
                cmap[nc.node_id] = KVar(acc_nc)
            for bst in fold.body_stmts:
                assert isinstance(bst, LetStmt)
                vp_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, vmap, cmap, fast_math, hoist_subst)))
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

        red_r_body.append(KWarpReduce(minfo, loc_vars, active_mask=wmask, fast_math=lse_fast, warp_size=ws))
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
        for pl in row_dep_pre_lets:
            post_stmts.append(KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, vmap_post, {}, fast_math)))
        for st in p_row.body:
            if st is fold_let:
                seen_fold = True
                continue
            if not seen_fold:
                continue
            if isinstance(st, LetStmt):
                post_stmts.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(st.rhs, tp), _lower_expr(st.rhs, tp, vmap_post, {}, fast_math)))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_index_expr(ix, tp, vmap_post, {}, fast_math) for ix in st.indices]
                own = OutputOwnership("warp_rows", warps, rpw, bt, 1, st.is_atomic) if (bt % warps == 0 and not batch_pars) else None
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
            target=target,
            grid_expr=(f"({row_bound} + {bt - 1}) / {bt}", grid_y_expr, "1"),
            block_dims=(thr, 1, 1),
            dynamic_smem_bytes=total_smem_floats * 4,
            threads_per_cta=thr,
            uses_atomic=uses_atomic,
            warp_size=ws,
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
        vmap_rc = {row_var: KBinOp("+", KVar("t0"), KVar("r")), col_var: KBinOp("+", KVar("v0"), KVar("c_i"))}
        row_dep_pre_cpu = [pl for pl in pre_lets if row_var in _free_vars_expr(pl.rhs)]
        batch_pre_cpu = [pl for pl in pre_lets if row_var not in _free_vars_expr(pl.rhs)]
        for c in contracts:
            ci = tp.contracts[c.node_id]
            bk = int(sched.get(f"{c.node_id}.tile_k", 16))
            simd = int(sched.get(f"{c.node_id}.simd_width", 8))
            prefetch = int(sched.get(f"{c.node_id}.prefetch", 0))
            lhs_pref_k = _lower_prefix_kexprs(ci.lhs_prefix_exprs, tp, vmap_rc, False)
            rhs_pref_k = _lower_prefix_kexprs(ci.rhs_prefix_exprs, tp, vmap_rc, False)
            can_prefetch_rhs = (
                prefetch
                and len(ci.rhs_prefix_exprs) == 1
                and isinstance(ci.rhs_row_expr, VarRef)
                and ci.rhs_row_expr.name == col_var
            )
            v_body.append(KDeclArray(f"z_{c.node_id}", "f32", [bt, bv], init_val=KLit(0.0, "f32")))
            r_inner_pre = [
                KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, vmap_rc, {}, False))
                for pl in row_dep_pre_cpu
            ]
            k_body: List[KStmt] = [
                KDeclScalar("k_len", "i32", KSelect(
                    KBinOp("<", KBinOp("+", KVar("k0"), KLit(bk, "i32")), KVar(ci.k_dim)),
                    KLit(bk, "i32"), KBinOp("-", KVar(ci.k_dim), KVar("k0")),
                )),
                KLoop("r", KLit(0, "i32"), KVar("t_cnt"), KLit(1, "i32"), r_inner_pre + [
                    KLoop("c_i", KLit(0, "i32"), KVar("v_cnt"), KLit(1, "i32"), [
                        KAvx2DotAccum(
                            acc_var=KArrayRef(f"z_{c.node_id}", [KVar("r"), KVar("c_i")]),
                            lhs_tensor=ci.lhs_tensor,
                            lhs_offset_u64=_u64_offset(tp.input_map[ci.lhs_tensor].shape, lhs_pref_k + [KVar("k0")]),
                            rhs_tensor=ci.rhs_tensor,
                            rhs_offset_u64=_u64_offset(tp.input_map[ci.rhs_tensor].shape, rhs_pref_k + [KVar("k0")]),
                            k_len=KVar("k_len"), simd_width=simd,
                            prefetch_rhs_next=(
                                KBinOp("+", KBinOp("*", KBinOp("+", KVar("v0"), KBinOp("+", KVar("c_i"), KLit(1, "i32"))), KVar(ci.k_dim)), KVar("k0"))
                                if can_prefetch_rhs else None
                            ),
                            lhs_dtype=tp.input_map[ci.lhs_tensor].dtype,
                            rhs_dtype=tp.input_map[ci.rhs_tensor].dtype,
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
        for pl in row_dep_pre_cpu:
            inner_c.append(KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, vmap_c, {}, fast_math)))
        for bst in fold.body_stmts:
            assert isinstance(bst, LetStmt)
            inner_c.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, vmap_c, cmap_c, fast_math)))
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
        for pl in row_dep_pre_cpu:
            post_body.append(KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, vmap_p, {}, fast_math)))
        seen = False
        for st in p_row.body:
            if st is fold_let:
                seen = True
                continue
            if not seen:
                continue
            if isinstance(st, LetStmt):
                post_body.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(st.rhs, tp), _lower_expr(st.rhs, tp, vmap_p, {}, fast_math)))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_index_expr(ix, tp, vmap_p, {}, fast_math) for ix in st.indices]
                post_body.append(KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, vmap_p, {}, fast_math),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                ))
        t_body.append(KLoop("r", KLit(0, "i32"), KVar("t_cnt"), KLit(1, "i32"), post_body))

        t_loop = KLoop("t0", KLit(0, "i32"), KVar(row_bound), KLit(bt, "i32"), t_body,
                       is_omp=(not batch_pars), omp_threads=threads if not batch_pars else 1)
        cur_b: List[KStmt] = [
            KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, {}, {}, fast_math))
            for pl in batch_pre_cpu
        ] + [t_loop]
        for idx_bp in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[idx_bp]
            cur_b = [KLoop(
                var=bp.var, start=KLit(0, "i32"), end=KVar(bp.bound), step=KLit(1, "i32"),
                body=cur_b, is_omp=(idx_bp == 0), omp_threads=threads if idx_bp == 0 else 1,
            )]
        body.extend(cur_b)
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
    batch_pars: Optional[List[ParStmt]] = None,
) -> KernelModule:
    prog = tp.program
    bpars = list(batch_pars or [])
    sched_p0 = bpars[0] if bpars else p0
    m_var, m_bound = p0.var, p0.bound
    n_var, n_bound = p1.var, p1.bound
    contracts = find_contracts_in_stmt(p1)
    body: List[KStmt] = []
    atomic_outputs = _collect_atomic_outputs(sched_p0)
    uses_atomic = len(atomic_outputs) > 0
    fast_math = (target in ("cuda", "rocm")) and (sched.get(f"{p1.node_id}.math_mode", "ieee") == "fast")
    ws_p3 = int(sched.get(f"{sched_p0.node_id}.wave_size", 64)) if target == "rocm" else 32

    # Identify batch-only pre-lets (e.g. `let kv_h = clamp_idx(floordiv(h, g), H_kv)`) that can be hoisted before contractions
    hoisted_batch_lets: List[LetStmt] = []
    hoisted_batch_names: Set[str] = set()
    for st in p1.body:
        if isinstance(st, LetStmt) and not find_contracts_in_expr(st.rhs):
            fv = _free_vars_expr(st.rhs)
            if m_var not in fv and n_var not in fv and not (fv - set(tp.dims) - set(tp.input_map.keys()) - {bp.var for bp in bpars} - hoisted_batch_names):
                hoisted_batch_lets.append(st)
                hoisted_batch_names.update(st.targets)

    def _emit_batch_z_prelude() -> str:
        if not bpars:
            return "1"
        if len(bpars) == 1:
            body.append(KDeclScalar(bpars[0].var, "i32", KVar("blockIdx.z")))
            body.append(KEarlyReturn(KBinOp(">=", KVar(bpars[0].var), KVar(bpars[0].bound)), uniformity="ctaUniform"))
            return bpars[0].bound
        tot_b: KExpr = KVar(bpars[0].bound)
        for bp in bpars[1:]:
            tot_b = KBinOp("*", tot_b, KVar(bp.bound))
        body.append(KDeclScalar("_flat_bz", "i32", KVar("blockIdx.z")))
        body.append(KDeclScalar("_total_bz", "i32", tot_b))
        body.append(KEarlyReturn(KBinOp(">=", KVar("_flat_bz"), KVar("_total_bz")), uniformity="ctaUniform"))
        body.append(KDeclScalar("_rem_bz", "i32", KVar("_flat_bz")))
        for bp in reversed(bpars[1:]):
            body.append(KDeclScalar(bp.var, "i32", KBinOp("%", KVar("_rem_bz"), KVar(bp.bound))))
            body.append(KAssign(KVar("_rem_bz"), KBinOp("/", KVar("_rem_bz"), KVar(bp.bound))))
        body.append(KDeclScalar(bpars[0].var, "i32", KVar("_rem_bz")))
        return " * ".join(bp.bound for bp in bpars)

    use_tc_mma = (
        target in ("cuda", "rocm")
        and len(contracts) > 0
        and all(tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype in ("bf16", "f16") for c in contracts)
        and all(_resolve_2axis_contract(tp.contracts[c.node_id], m_var, n_var)[0] for c in contracts)
        and sched.get(f"{contracts[0].node_id}.mma_mode", "fma") == "tc_mma"
    )

    if target in ("cuda", "rocm") and use_tc_mma:
        # Warp-level Tensor Core MMA (m16n8k16): 2 warps (64 threads) per 16x16 CTA tile!
        bm, bn, thr = 16, 16, 64
        grid_z_expr = _emit_batch_z_prelude()
        body.append(KDeclScalar("m_base", "i32", KBinOp("*", KVar("blockIdx.y"), KLit(bm, "i32"))))
        body.append(KDeclScalar("n_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bn, "i32"))))
        body.append(KEarlyReturn(
            KBinOp("||", KBinOp(">=", KVar("m_base"), KVar(m_bound)), KBinOp(">=", KVar("n_base"), KVar(n_bound))),
            uniformity="ctaUniform",
        ))
        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
        body.append(KDeclScalar("wid", "i32", KBinOp(">>", KVar("tid"), KLit(5, "i32"))))
        body.append(KDeclScalar("lane", "i32", KBinOp("&", KVar("tid"), KLit(31, "i32"))))
        body.append(KDeclScalar("mg", "i32", KBinOp(">>", KVar("lane"), KLit(2, "i32"))))
        body.append(KDeclScalar("mt", "i32", KBinOp("&", KVar("lane"), KLit(3, "i32"))))
        for hbl in hoisted_batch_lets:
            body.append(KDeclScalar(hbl.targets[0], _infer_ml_scalar_dtype(hbl.rhs, tp), _lower_expr(hbl.rhs, tp, {}, {}, fast_math)))

        total_smem_floats = 0
        for c in contracts:
            ci = tp.contracts[c.node_id]
            _, _, a_t, a_pref, b_t, b_pref = _resolve_2axis_contract(ci, m_var, n_var)
            a_pref_k = _lower_prefix_kexprs(a_pref, tp, {m_var: KVar("gm")}, fast_math)
            b_pref_k = _lower_prefix_kexprs(b_pref, tp, {n_var: KVar("gn")}, fast_math)
            dt = tp.input_map[a_t].dtype
            bk = max(16, (int(sched[f"{c.node_id}.tile_k"]) // 16) * 16)
            a_slab = bm * bk
            b_slab = bn * bk
            body.append(KDeclSmem(f"sA_{c.node_id}", "f32", elems_per_stage=a_slab, stages=1, dynamic=True))
            body.append(KDeclSmem(f"sB_{c.node_id}", "f32", elems_per_stage=b_slab, stages=1, dynamic=True))
            total_smem_floats += a_slab + b_slab

            acc_vars = [f"acc_{c.node_id}_{s}" for s in range(4)]
            for av in acc_vars:
                body.append(KDeclScalar(av, "f32", KLit(0.0, "f32")))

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
                            KLoadGmem(a_t, _u64_offset(tp.input_map[a_t].shape, a_pref_k + [KVar("gk")]), dtype=dt),
                            KLit(0.0, "f32"),
                        ),
                        coop_threads=thr, coop_elems=a_slab,
                    ),
                ]),
                KLoop("idx", KVar("tid"), KLit(b_slab, "i32"), KLit(thr, "i32"), [
                    KDeclScalar("c_i", "i32", KBinOp("/", KVar("idx"), KLit(bk, "i32"))),
                    KDeclScalar("k_i", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("c_i"), KLit(bk, "i32")))),
                    KDeclScalar("gn", "i32", KBinOp("+", KVar("n_base"), KVar("c_i"))),
                    KDeclScalar("gk", "i32", KBinOp("+", KVar("k0"), KVar("k_i"))),
                    KStoreSmem(
                        f"sB_{c.node_id}", KLit(0, "i32"), KVar("idx"),
                        KSelect(
                            KBinOp("&&", KBinOp("<", KVar("gn"), KVar(n_bound)), KBinOp("<", KVar("gk"), KVar(ci.k_dim))),
                            KLoadGmem(b_t, _u64_offset(tp.input_map[b_t].shape, b_pref_k + [KVar("gk")]), dtype=dt),
                            KLit(0.0, "f32"),
                        ),
                        coop_threads=thr, coop_elems=b_slab,
                    ),
                ]),
                KCtaBarrier(),
                KTcMmaTile(
                    acc_vars=acc_vars,
                    smem_a=f"sA_{c.node_id}",
                    smem_b=f"sB_{c.node_id}",
                    dtype=dt,
                    bk=bk,
                    warp_m_off=KLit(0, "i32"),
                    warp_n_off=KBinOp("*", KVar("wid"), KLit(8, "i32")),
                    warp_size=ws_p3,
                ),
                KCtaBarrier(),
            ]
            body.append(KLoop("k0", KLit(0, "i32"), KVar(ci.k_dim), KLit(bk, "i32"), k_body, dot_k_chunk=bk))

        # Fragment epilogue: 4 owned (m, n) positions per lane in the 16x8 warp sub-tile
        frag_coords = [
            (KVar("mg"), KBinOp("*", KVar("mt"), KLit(2, "i32"))),
            (KVar("mg"), KBinOp("+", KBinOp("*", KVar("mt"), KLit(2, "i32")), KLit(1, "i32"))),
            (KBinOp("+", KVar("mg"), KLit(8, "i32")), KBinOp("*", KVar("mt"), KLit(2, "i32"))),
            (KBinOp("+", KVar("mg"), KLit(8, "i32")), KBinOp("+", KBinOp("*", KVar("mt"), KLit(2, "i32")), KLit(1, "i32"))),
        ]
        for slot_i, (dm_e, dn_e) in enumerate(frag_coords):
            gm_e = KBinOp("+", KVar("m_base"), dm_e)
            gn_e = KBinOp("+", KBinOp("+", KVar("n_base"), KBinOp("*", KVar("wid"), KLit(8, "i32"))), dn_e)
            vmap_s = {m_var: KVar(f"gm_s{slot_i}"), n_var: KVar(f"gn_s{slot_i}")}
            cmap_s = {c.node_id: KVar(f"acc_{c.node_id}_{slot_i}") for c in contracts}
            epi_s: List[KStmt] = [
                KDeclScalar(f"gm_s{slot_i}", "i32", gm_e),
                KDeclScalar(f"gn_s{slot_i}", "i32", gn_e),
            ]
            inner_s: List[KStmt] = []
            for st in p1.body:
                if st in hoisted_batch_lets:
                    continue
                if isinstance(st, LetStmt):
                    vname = f"{st.targets[0]}_s{slot_i}"
                    inner_s.append(KDeclScalar(vname, _infer_ml_scalar_dtype(st.rhs, tp), _lower_expr(st.rhs, tp, vmap_s, cmap_s, fast_math)))
                    vmap_s[st.targets[0]] = KVar(vname)
                elif isinstance(st, StoreStmt):
                    op = tp.output_map[st.target]
                    kidxs = [_lower_index_expr(ix, tp, vmap_s, cmap_s, fast_math) for ix in st.indices]
                    inner_s.append(KStoreGmem(
                        tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                        val=_lower_expr(st.rhs, tp, vmap_s, cmap_s, fast_math),
                        dtype=op.dtype, is_atomic=st.is_atomic,
                        ownership=OutputOwnership("tc_mma_16x8", 32, 4, 16, 8, st.is_atomic),
                    ))
            epi_s.append(KIf(
                KBinOp("&&", KBinOp("<", KVar(f"gm_s{slot_i}"), KVar(m_bound)), KBinOp("<", KVar(f"gn_s{slot_i}"), KVar(n_bound))),
                uniformity="laneVarying", then_body=inner_s,
            ))
            body.extend(epi_s)

        launch = LaunchMeta(
            target=target,
            grid_expr=(f"({n_bound} + {bn - 1}) / {bn}", f"({m_bound} + {bm - 1}) / {bm}", grid_z_expr),
            block_dims=(thr, 1, 1),
            dynamic_smem_bytes=total_smem_floats * 4,
            threads_per_cta=thr,
            uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs,
            warp_size=ws_p3,
        )

    elif target in ("cuda", "rocm"):
        bm = int(sched[f"{p0.node_id}.tile_m"])
        bn = int(sched[f"{p1.node_id}.tile_n"])
        thr = bm * bn

        grid_z_expr = _emit_batch_z_prelude()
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
        for hbl in hoisted_batch_lets:
            body.append(KDeclScalar(hbl.targets[0], _infer_ml_scalar_dtype(hbl.rhs, tp), _lower_expr(hbl.rhs, tp, {}, {}, fast_math)))

        total_smem_floats = 0
        cmap: Dict[str, KExpr] = {}
        non_sep_p3: List[ContractExpr] = []
        for c in contracts:
            ci = tp.contracts[c.node_id]
            sep, swapped, a_t, a_pref, b_t, b_pref = _resolve_2axis_contract(ci, m_var, n_var)
            if not sep:
                non_sep_p3.append(c)
                continue
            a_pref_k = _lower_prefix_kexprs(a_pref, tp, {m_var: KVar("gm")}, fast_math)
            b_pref_k = _lower_prefix_kexprs(b_pref, tp, {n_var: KVar("gn")}, fast_math)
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

            smem_a_ld = KLoadSmem(f"sA_{c.node_id}", KLit(0, "i32"), KBinOp("+", KBinOp("*", KVar("lm"), KLit(bk, "i32")), KVar("kk")))
            smem_b_ld = KLoadSmem(f"sB_{c.node_id}", KLit(0, "i32"), KBinOp("+", KBinOp("*", KVar("ln"), KLit(bk, "i32")), KVar("kk")), swizzle=swz)
            fma_lhs, fma_rhs = (smem_b_ld, smem_a_ld) if swapped else (smem_a_ld, smem_b_ld)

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
                            KLoadGmem(a_t, _u64_offset(tp.input_map[a_t].shape, a_pref_k + [KVar("gk")]), dtype=tp.input_map[a_t].dtype),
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
                            KLoadGmem(b_t, _u64_offset(tp.input_map[b_t].shape, b_pref_k + [KVar("gk")]), dtype=tp.input_map[b_t].dtype),
                            KLit(0.0, "f32"),
                        ),
                        swizzle=swz, coop_threads=thr, coop_elems=bn * bk,
                    ),
                ]),
                KCtaBarrier(),
                KLoop("kk", KLit(0, "i32"), KLit(bk, "i32"), KLit(1, "i32"), [
                    KAssign(KVar(acc_name), KFma(fma_lhs, fma_rhs, KVar(acc_name))),
                ], unroll=unroll),
                KCtaBarrier(),
            ]
            body.append(KLoop("k0", KLit(0, "i32"), KVar(ci.k_dim), KLit(bk, "i32"), k_body, dot_k_chunk=bk))

        epi: List[KStmt] = []
        for nc in non_sep_p3:
            nci = tp.contracts[nc.node_id]
            acc_nc = f"acc_{nc.node_id}"
            l_pref = _lower_prefix_kexprs(nci.lhs_prefix_exprs, tp, {}, fast_math)
            r_pref = _lower_prefix_kexprs(nci.rhs_prefix_exprs, tp, {}, fast_math)
            epi.append(KDeclScalar(acc_nc, "f32", KLit(0.0, "f32")))
            epi.append(KLoop("kk", KLit(0, "i32"), KVar(nci.k_dim), KLit(1, "i32"), [
                KAssign(
                    KVar(acc_nc),
                    KFma(
                        KLoadGmem(nci.lhs_tensor, _u64_offset(tp.input_map[nci.lhs_tensor].shape, l_pref + [KVar("kk")]), dtype=tp.input_map[nci.lhs_tensor].dtype),
                        KLoadGmem(nci.rhs_tensor, _u64_offset(tp.input_map[nci.rhs_tensor].shape, r_pref + [KVar("kk")]), dtype=tp.input_map[nci.rhs_tensor].dtype),
                        KVar(acc_nc),
                    ),
                ),
            ], dot_k_chunk=1))
            cmap[nc.node_id] = KVar(acc_nc)
        for st in p1.body:
            if st in hoisted_batch_lets:
                continue
            if isinstance(st, LetStmt):
                epi.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(st.rhs, tp), _lower_expr(st.rhs, tp, {}, cmap, fast_math)))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_index_expr(ix, tp, {}, cmap, fast_math) for ix in st.indices]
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
            target=target,
            grid_expr=(f"({n_bound} + {bn - 1}) / {bn}", f"({m_bound} + {bm - 1}) / {bm}", grid_z_expr),
            block_dims=(thr, 1, 1),
            dynamic_smem_bytes=total_smem_floats * 4,
            threads_per_cta=thr,
            uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs,
            warp_size=ws_p3,
        )

    else:
        threads = int(sched[f"{sched_p0.node_id}.threads"])
        bm = int(sched[f"{p0.node_id}.tile_m"])
        bn = int(sched[f"{p1.node_id}.tile_n"])

        cell_body: List[KStmt] = []
        cmap = {}
        for c in contracts:
            ci = tp.contracts[c.node_id]
            bk = int(sched[f"{c.node_id}.tile_k"])
            simd = int(sched[f"{c.node_id}.simd_width"])
            acc_name = f"acc_{c.node_id}"
            lhs_pref_k = _lower_prefix_kexprs(ci.lhs_prefix_exprs, tp, {}, False)
            rhs_pref_k = _lower_prefix_kexprs(ci.rhs_prefix_exprs, tp, {}, False)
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
                    lhs_offset_u64=_u64_offset(tp.input_map[ci.lhs_tensor].shape, lhs_pref_k + [KVar("k0")]),
                    rhs_tensor=ci.rhs_tensor,
                    rhs_offset_u64=_u64_offset(tp.input_map[ci.rhs_tensor].shape, rhs_pref_k + [KVar("k0")]),
                    k_len=KVar("k_len"), simd_width=simd,
                    lhs_dtype=tp.input_map[ci.lhs_tensor].dtype,
                    rhs_dtype=tp.input_map[ci.rhs_tensor].dtype,
                ),
            ], dot_k_chunk=bk))

        for st in p1.body:
            if st in hoisted_batch_lets:
                continue
            if isinstance(st, LetStmt):
                cell_body.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(st.rhs, tp), _lower_expr(st.rhs, tp, {}, cmap, fast_math)))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_index_expr(ix, tp, {}, cmap, fast_math) for ix in st.indices]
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
                        is_omp=(not bpars), omp_threads=threads if not bpars else 1)
        cur_p3: List[KStmt] = [
            KDeclScalar(hbl.targets[0], _infer_ml_scalar_dtype(hbl.rhs, tp), _lower_expr(hbl.rhs, tp, {}, {}, False))
            for hbl in hoisted_batch_lets
        ] + [outer_m]
        for idx_bp in range(len(bpars) - 1, -1, -1):
            bp = bpars[idx_bp]
            cur_p3 = [KLoop(
                var=bp.var, start=KLit(0, "i32"), end=KVar(bp.bound), step=KLit(1, "i32"),
                body=cur_p3, is_omp=(idx_bp == 0), omp_threads=threads if idx_bp == 0 else 1,
            )]
        body.extend(cur_p3)
        launch = LaunchMeta(
            target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=threads, uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs,
        )

    return KernelModule(
        name=prog.name, target=target, program=prog,
        params=prog.all_params(), dim_args=tp.dims, launch=launch,
        body=body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )


# ============================================================================
# Pattern 4: Vector-Valued `tile_fold` (OnlineSoftmax(D), SumVec(D): FlashAttn, FLCE Bwd dH...)
# ============================================================================

def _is_vec_expr(e: Expr, tp: TypedProgram, vec_env: Optional[Dict[str, Expr]] = None) -> bool:
    if isinstance(e, VarRef) and vec_env is not None and e.name in vec_env:
        return True
    if isinstance(e, IndexExpr) and len(e.indices) >= 2 and e.indices[-1] is None:
        return True
    if isinstance(e, BinOp):
        return _is_vec_expr(e.lhs, tp, vec_env) or _is_vec_expr(e.rhs, tp, vec_env)
    return False


def _split_vec_expr_at(
    e: Expr,
    tp: TypedProgram,
    d_kexpr: KExpr,
    c_subst: Dict[str, KExpr],
    scalar_slots: List[Expr],
    use_smem: bool,
    vec_env: Optional[Dict[str, Expr]] = None,
) -> KExpr:
    """Lower a `vec:D` expression at column `d_kexpr`, hoisting scalar factors into `scalar_slots`."""
    if isinstance(e, VarRef) and vec_env is not None and e.name in vec_env:
        return _split_vec_expr_at(vec_env[e.name], tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env)
    if isinstance(e, IndexExpr) and len(e.indices) >= 2 and e.indices[-1] is None:
        param = tp.input_map[e.tensor]
        prefix = [_lower_index_expr(ix, tp, c_subst, {}, False) for ix in e.indices[:-1] if ix is not None]
        return KLoadGmem(e.tensor, _u64_offset(param.shape, prefix + [d_kexpr]), dtype=param.dtype)
    if isinstance(e, BinOp):
        lv = _is_vec_expr(e.lhs, tp, vec_env)
        rv = _is_vec_expr(e.rhs, tp, vec_env)
        if lv and rv:
            return KBinOp(
                e.op,
                _split_vec_expr_at(e.lhs, tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env),
                _split_vec_expr_at(e.rhs, tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env),
            )
        if lv and not rv:
            sidx = len(scalar_slots)
            scalar_slots.append(e.rhs)
            sc_k: KExpr = KLoadSmem(f"sm_sc_{sidx}", None, KVar("j")) if use_smem else KArrayRef(f"sc_{sidx}", [KVar("j")])
            return KBinOp(e.op, _split_vec_expr_at(e.lhs, tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env), sc_k)
        if rv and not lv:
            sidx = len(scalar_slots)
            scalar_slots.append(e.lhs)
            sc_k = KLoadSmem(f"sm_sc_{sidx}", None, KVar("j")) if use_smem else KArrayRef(f"sc_{sidx}", [KVar("j")])
            return KBinOp(e.op, sc_k, _split_vec_expr_at(e.rhs, tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env))
    raise BeanCompileError(f"Unsupported vector expression in vector tile_fold: {type(e).__name__}")


def _lower_vector_fold(
    tp: TypedProgram,
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    fold_let: LetStmt,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    prog = tp.program
    p0 = outer_pars[0]
    fold = fold_let.rhs
    assert isinstance(fold, TileFoldExpr)
    minfo = tp.monoids[fold.node_id]
    assert minfo.vec_dim is not None
    vdim = minfo.vec_dim
    c_var, c_bound = fold.var, fold.bound
    is_softmax = (minfo.components == ("OnlineSoftmax",))
    contracts = find_contracts_in_expr(fold)
    atomic_outputs = _collect_atomic_outputs(p0)
    uses_atomic = len(atomic_outputs) > 0
    fast_math = (target in ("cuda", "rocm")) and (sched.get(f"{fold.node_id}.math_mode", "ieee") == "fast")

    absent_lets_p4 = _collect_absent_lets(fold.body_stmts)
    vec_lets_p4: Dict[str, Expr] = {}
    for bst in fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and bst.targets[0] not in absent_lets_p4:
            if _is_vec_expr(bst.rhs, tp, vec_lets_p4):
                vec_lets_p4[bst.targets[0]] = bst.rhs
    skip_scalar_lets_p4 = set(absent_lets_p4.keys()) | set(vec_lets_p4.keys())
    whole_act_p4, fold_res_unwrapped = _unwrap_absent_mask(fold.result, absent_lets_p4)

    if is_softmax:
        assert isinstance(fold_res_unwrapped, TupleExpr) and len(fold_res_unwrapped.elems) == 2
        sc_act, score_raw = _unwrap_absent_mask(fold_res_unwrapped.elems[0], absent_lets_p4)
        score_expr = score_raw.arg if isinstance(score_raw, UnaryOp) and score_raw.op == "lift_lse" else score_raw
        vec_act, vec_expr = _unwrap_absent_mask(fold_res_unwrapped.elems[1], absent_lets_p4)
        item_act_expr: Optional[Expr] = whole_act_p4
        for c_part in (sc_act, vec_act):
            if c_part is not None:
                item_act_expr = c_part if item_act_expr is None else BinOp("&&", item_act_expr, c_part)
        m_tgt, l_tgt, vec_tgt = fold_let.targets
    else:
        score_expr = None
        vec_act, vec_expr = _unwrap_absent_mask(fold_res_unwrapped, absent_lets_p4)
        item_act_expr = whole_act_p4 if vec_act is None else (
            vec_act if whole_act_p4 is None else BinOp("&&", whole_act_p4, vec_act)
        )
        m_tgt, l_tgt, vec_tgt = "", "", fold_let.targets[0]

    body: List[KStmt] = []
    pre_stmts: List[Stmt] = []
    post_stmts: List[Stmt] = []
    seen_fold = False
    for st in inner_body:
        if st is fold_let:
            seen_fold = True
            continue
        (post_stmts if seen_fold else pre_stmts).append(st)

    if target in ("cuda", "rocm"):
        ws = int(sched.get(f"{p0.node_id}.wave_size", 64)) if target == "rocm" else 32
        log2_ws = ws.bit_length() - 1
        wmask = 0xFFFFFFFFFFFFFFFF if ws == 64 else 0xFFFFFFFF
        blk = int(sched[f"{p0.node_id}.block_size"])
        warps = blk // ws
        bc = int(sched[f"{fold.node_id}.tile_chunk"])

        if len(outer_pars) == 1:
            body.append(KDeclScalar(p0.var, "i32", KVar("blockIdx.x")))
            body.append(KEarlyReturn(KBinOp(">=", KVar(p0.var), KVar(p0.bound)), uniformity="ctaUniform"))
            grid_x_expr = p0.bound
        else:
            tot_kexpr: KExpr = KVar(outer_pars[0].bound)
            for opar in outer_pars[1:]:
                tot_kexpr = KBinOp("*", tot_kexpr, KVar(opar.bound))
            body.append(KDeclScalar("_flat_bid", "i32", KVar("blockIdx.x")))
            body.append(KDeclScalar("_total_blks", "i32", tot_kexpr))
            body.append(KEarlyReturn(KBinOp(">=", KVar("_flat_bid"), KVar("_total_blks")), uniformity="ctaUniform"))
            body.append(KDeclScalar("_rem_bid", "i32", KVar("_flat_bid")))
            for opar in reversed(outer_pars[1:]):
                body.append(KDeclScalar(opar.var, "i32", KBinOp("%", KVar("_rem_bid"), KVar(opar.bound))))
                body.append(KAssign(KVar("_rem_bid"), KBinOp("/", KVar("_rem_bid"), KVar(opar.bound))))
            body.append(KDeclScalar(outer_pars[0].var, "i32", KVar("_rem_bid")))
            grid_x_expr = " * ".join(op.bound for op in outer_pars)

        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
        body.append(KDeclScalar("wid", "i32", KBinOp(">>", KVar("tid"), KLit(log2_ws, "i32"))))
        body.append(KDeclScalar("lane", "i32", KBinOp("&", KVar("tid"), KLit(ws - 1, "i32"))))

        for pst in pre_stmts:
            if isinstance(pst, LetStmt):
                body.append(KDeclScalar(pst.targets[0], _infer_ml_scalar_dtype(pst.rhs, tp), _lower_expr(pst.rhs, tp, {}, {}, fast_math)))

        # Split vec_expr to discover hoisted scalar slots
        scalar_slots: List[Expr] = []
        v_el_kexpr = _split_vec_expr_at(vec_expr, tp, KVar("d_col"), {c_var: KVar("c_idx")}, scalar_slots, use_smem=True, vec_env=vec_lets_p4)

        if is_softmax:
            body.append(KDeclSmem("sm_score", "f32", elems_per_stage=bc, stages=1, dynamic=False))
        if item_act_expr is not None:
            body.append(KDeclSmem("sm_act", "i32", elems_per_stage=bc, stages=1, dynamic=False))
        for sidx in range(len(scalar_slots)):
            body.append(KDeclSmem(f"sm_sc_{sidx}", "f32", elems_per_stage=bc, stages=1, dynamic=False))

        # Tile over vdim in steps of blk (zero spill for any runtime D!)
        d0_body: List[KStmt] = [
            KDeclScalar("d_col", "i32", KBinOp("+", KVar("d0"), KVar("tid"))),
        ]
        if is_softmax:
            d0_body.append(KDeclScalar("m_acc", "f32", KLit(-1e30, "f32")))
            d0_body.append(KDeclScalar("l_acc", "f32", KLit(0.0, "f32")))
        d0_body.append(KDeclScalar("o_acc", "f32", KLit(0.0, "f32")))

        # Chunk loop over c0 = 0 .. c_bound step bc
        sum_monoid = MonoidInfo("Sum", ("Sum",), state_arity=1, input_arity=1)
        score_j_body: List[KStmt] = [
            KDeclScalar(c_var, "i32", KBinOp("+", KVar("c0"), KVar("j"))),
        ]
        # Any non-contract LetStmt in fold.body_stmts appearing before the first contract (e.g. `let kv_h = ...`)
        # must be evaluated by all lanes before contracts use it!
        first_contract_idx = next(
            (i for i, bst in enumerate(fold.body_stmts) if isinstance(bst, LetStmt) and find_contracts_in_expr(bst.rhs)),
            len(fold.body_stmts),
        )
        pre_c_fold_lets = fold.body_stmts[:first_contract_idx]
        post_c_fold_lets = fold.body_stmts[first_contract_idx:]
        for bst in pre_c_fold_lets:
            assert isinstance(bst, LetStmt)
            if bst.targets[0] in skip_scalar_lets_p4:
                continue
            score_j_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, {}, {}, fast_math)))

        cmap: Dict[str, KExpr] = {}
        for c in contracts:
            ci = tp.contracts[c.node_id]
            lhs_dt = tp.input_map[ci.lhs_tensor].dtype
            rhs_dt = tp.input_map[ci.rhs_tensor].dtype
            acc_c = f"dot_{c.node_id}"
            cmap[c.node_id] = KVar(acc_c)
            lhs_pref = _lower_prefix_kexprs(ci.lhs_prefix_exprs, tp, {}, fast_math)
            rhs_pref = _lower_prefix_kexprs(ci.rhs_prefix_exprs, tp, {}, fast_math)
            score_j_body.append(KDeclScalar(acc_c, "f32", KLit(0.0, "f32")))
            score_j_body.append(KLoop("kk", KVar("lane"), KVar(ci.k_dim), KLit(ws, "i32"), [
                KAssign(
                    KVar(acc_c),
                    KFma(
                        KLoadGmem(ci.lhs_tensor, _u64_offset(tp.input_map[ci.lhs_tensor].shape, lhs_pref + [KVar("kk")]), dtype=lhs_dt),
                        KLoadGmem(ci.rhs_tensor, _u64_offset(tp.input_map[ci.rhs_tensor].shape, rhs_pref + [KVar("kk")]), dtype=rhs_dt),
                        KVar(acc_c),
                    ),
                ),
            ], dot_k_chunk=ws))
            score_j_body.append(KWarpReduce(sum_monoid, [KVar(acc_c)], wmask, fast_math=False, warp_size=ws))

        lane0_body: List[KStmt] = []
        for bst in post_c_fold_lets:
            assert isinstance(bst, LetStmt)
            if bst.targets[0] in skip_scalar_lets_p4:
                continue
            lane0_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, {}, cmap, fast_math)))
        if item_act_expr is not None:
            act_k = _lower_expr(item_act_expr, tp, {}, cmap, fast_math)
            lane0_body.append(KStoreSmem("sm_act", None, KVar("j"), KSelect(act_k, KLit(1, "i32"), KLit(0, "i32"))))
        if is_softmax:
            assert score_expr is not None
            lane0_body.append(KStoreSmem("sm_score", None, KVar("j"), _lower_expr(score_expr, tp, {}, cmap, fast_math)))
        for sidx, sexpr in enumerate(scalar_slots):
            lane0_body.append(KStoreSmem(f"sm_sc_{sidx}", None, KVar("j"), _lower_expr(sexpr, tp, {}, cmap, fast_math)))
        score_j_body.append(KIf(KBinOp("==", KVar("lane"), KLit(0, "i32")), uniformity="laneVarying", then_body=lane0_body))

        # Vector accumulate loop over j = 0 .. c_len
        acc_j_inner: List[KStmt] = [
            KDeclScalar("c_idx", "i32", KBinOp("+", KVar("c0"), KVar("j"))),
            KDeclScalar("v_el", "f32", v_el_kexpr),
        ]
        if is_softmax:
            exp_tag = "fast_exp" if fast_math else "exact"
            acc_j_inner.extend([
                KDeclScalar("sc_j", "f32", KLoadSmem("sm_score", None, KVar("j"))),
                KDeclScalar("mn", "f32", KSelect(
                    KBinOp(">", KVar("l_acc"), KLit(0.0, "f32")),
                    KBinOp("max", KVar("m_acc"), KVar("sc_j")),
                    KVar("sc_j"),
                )),
                KDeclScalar("a1", "f32", KSelect(
                    KBinOp(">", KVar("l_acc"), KLit(0.0, "f32")),
                    KUnOp("exp", KBinOp("-", KVar("m_acc"), KVar("mn")), precision_tag=exp_tag),
                    KLit(0.0, "f32"),
                )),
                KDeclScalar("a2", "f32", KUnOp("exp", KBinOp("-", KVar("sc_j"), KVar("mn")), precision_tag=exp_tag)),
                KAssign(KVar("l_acc"), KFma(KVar("l_acc"), KVar("a1"), KVar("a2"))),
                KAssign(KVar("o_acc"), KFma(KVar("o_acc"), KVar("a1"), KBinOp("*", KVar("v_el"), KVar("a2")))),
                KAssign(KVar("m_acc"), KVar("mn")),
            ])
        else:
            acc_j_inner.append(KAssign(KVar("o_acc"), KBinOp("+", KVar("o_acc"), KVar("v_el"))))
        if item_act_expr is not None:
            acc_j_body: List[KStmt] = [KIf(
                KBinOp("!=", KLoadSmem("sm_act", None, KVar("j")), KLit(0, "i32")),
                uniformity="laneVarying",
                then_body=acc_j_inner,
            )]
        else:
            acc_j_body = acc_j_inner

        skip_plan = extract_fold_active_interval(fold, minfo, tp, [op.var for op in outer_pars])
        if skip_plan is not None:
            rg_k = (
                _lower_expr(skip_plan.runtime_full_guard, tp, {}, {}, False)
                if skip_plan.runtime_full_guard is not None else None
            )
            seg_stmts, seg_bounds = skip_plan.lower_union_bounds_kstmts(bc, guard_k=rg_k, prefix="_c_seg")
            d0_body.extend(seg_stmts)
        else:
            seg_bounds = [(KLit(0, "i32"), KVar(c_bound))]

        for c_start_expr, c_end_expr in seg_bounds:
            c_loop_body: List[KStmt] = [
                KDeclScalar("c_len", "i32", KSelect(
                    KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc, "i32")), c_end_expr),
                    KLit(bc, "i32"), KBinOp("-", c_end_expr, KVar("c0")),
                )),
                KLoop("j", KVar("wid"), KVar("c_len"), KLit(warps, "i32"), score_j_body),
                KCtaBarrier(),
                KIf(KBinOp("<", KVar("d_col"), KVar(vdim)), uniformity="laneVarying", then_body=[
                    KLoop("j", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"), acc_j_body),
                ]),
                KCtaBarrier(),
            ]
            d0_body.append(KLoop(
                "c0", c_start_expr, c_end_expr, KLit(bc, "i32"), c_loop_body,
                fold_monoid=minfo.name, fold_chunk_size=bc,
            ))

        # Post-fold statements (inside `if (d_col < vdim)`)
        vmap_post: Dict[str, KExpr] = {}
        if is_softmax:
            vmap_post[m_tgt] = KVar("m_acc")
            vmap_post[l_tgt] = KVar("l_acc")
        vec_subst = {(vec_tgt, ("*",)): KVar("o_acc")}

        post_d_body: List[KStmt] = []
        post_scalar_stores: List[KStmt] = []
        for pst in post_stmts:
            if isinstance(pst, LetStmt):
                post_d_body.append(KDeclScalar(pst.targets[0], "f32", _lower_expr(pst.rhs, tp, vmap_post, {}, fast_math, vec_subst)))
            elif isinstance(pst, ParStmt):
                vmap_in = dict(vmap_post)
                vmap_in[pst.var] = KVar("d_col")
                for ist in pst.body:
                    if isinstance(ist, LetStmt):
                        post_d_body.append(KDeclScalar(ist.targets[0], "f32", _lower_expr(ist.rhs, tp, vmap_in, {}, fast_math, vec_subst)))
                    elif isinstance(ist, StoreStmt):
                        op = tp.output_map[ist.target]
                        kidxs = [_lower_index_expr(ix, tp, vmap_in, {}, fast_math, vec_subst) for ix in ist.indices]
                        post_d_body.append(KStoreGmem(
                            tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=_lower_expr(ist.rhs, tp, vmap_in, {}, fast_math, vec_subst),
                            dtype=op.dtype, is_atomic=ist.is_atomic,
                            ownership=OutputOwnership("row_1d_threads", blk, 1, 1, blk, ist.is_atomic),
                        ))
            elif isinstance(pst, StoreStmt):
                op = tp.output_map[pst.target]
                kidxs = [_lower_index_expr(ix, tp, vmap_post, {}, fast_math, vec_subst) for ix in pst.indices]
                post_scalar_stores.append(KStoreGmem(
                    tensor=pst.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(pst.rhs, tp, vmap_post, {}, fast_math, vec_subst),
                    dtype=op.dtype, is_atomic=pst.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, pst.is_atomic),
                ))

        if post_d_body:
            d0_body.append(KIf(KBinOp("<", KVar("d_col"), KVar(vdim)), uniformity="laneVarying", then_body=post_d_body))
        if post_scalar_stores:
            d0_body.append(KIf(
                KBinOp("&&", KBinOp("==", KVar("tid"), KLit(0, "i32")), KBinOp("==", KVar("d0"), KLit(0, "i32"))),
                uniformity="laneVarying", then_body=post_scalar_stores,
            ))

        body.append(KLoop("d0", KLit(0, "i32"), KVar(vdim), KLit(blk, "i32"), d0_body))
        launch = LaunchMeta(
            target=target, grid_expr=(grid_x_expr, "1", "1"), block_dims=(blk, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=blk, uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs, warp_size=ws,
        )

    else:
        # CPU: OpenMP parallel over outer `par` loop(s) with stack-tiled vector accumulators
        threads = int(sched[f"{p0.node_id}.threads"])
        bc = int(sched[f"{fold.node_id}.tile_chunk"])
        d_tile = 64

        scalar_slots = []
        v_el_kexpr = _split_vec_expr_at(
            vec_expr, tp, KBinOp("+", KVar("d0"), KVar("dl")), {c_var: KVar("c_idx")}, scalar_slots, use_smem=False, vec_env=vec_lets_p4
        )

        row_body: List[KStmt] = []
        for pst in pre_stmts:
            if isinstance(pst, LetStmt):
                row_body.append(KDeclScalar(pst.targets[0], _infer_ml_scalar_dtype(pst.rhs, tp), _lower_expr(pst.rhs, tp, {}, {}, False)))

        d0_body = [
            KDeclScalar("d_len", "i32", KSelect(
                KBinOp("<", KBinOp("+", KVar("d0"), KLit(d_tile, "i32")), KVar(vdim)),
                KLit(d_tile, "i32"), KBinOp("-", KVar(vdim), KVar("d0")),
            )),
            KDeclArray("o_acc", "f32", [d_tile], init_val=KLit(0.0, "f32")),
        ]
        if is_softmax:
            d0_body.append(KDeclScalar("m_acc", "f32", KLit(-1e30, "f32")))
            d0_body.append(KDeclScalar("l_acc", "f32", KLit(0.0, "f32")))
            d0_body.append(KDeclArray("sc_score", "f32", [bc]))
        if item_act_expr is not None:
            d0_body.append(KDeclArray("sc_act", "i32", [bc]))
        for sidx in range(len(scalar_slots)):
            d0_body.append(KDeclArray(f"sc_{sidx}", "f32", [bc]))

        # Score computation loop j = 0 .. c_len
        sj_body: List[KStmt] = [KDeclScalar(c_var, "i32", KBinOp("+", KVar("c0"), KVar("j")))]
        first_c_cpu = next(
            (i for i, bst in enumerate(fold.body_stmts) if isinstance(bst, LetStmt) and find_contracts_in_expr(bst.rhs)),
            len(fold.body_stmts),
        )
        for bst in fold.body_stmts[:first_c_cpu]:
            assert isinstance(bst, LetStmt)
            if bst.targets[0] in skip_scalar_lets_p4:
                continue
            sj_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, {}, {}, False)))
        cmap = {}
        for c in contracts:
            ci = tp.contracts[c.node_id]
            acc_c = f"dot_{c.node_id}"
            cmap[c.node_id] = KVar(acc_c)
            lhs_pref = _lower_prefix_kexprs(ci.lhs_prefix_exprs, tp, {}, False)
            rhs_pref = _lower_prefix_kexprs(ci.rhs_prefix_exprs, tp, {}, False)
            sj_body.append(KDeclScalar(acc_c, "f32", KLit(0.0, "f32")))
            sj_body.append(KAvx2DotAccum(
                acc_var=KVar(acc_c),
                lhs_tensor=ci.lhs_tensor,
                lhs_offset_u64=_u64_row_base_offset(tp.input_map[ci.lhs_tensor].shape, lhs_pref),
                rhs_tensor=ci.rhs_tensor,
                rhs_offset_u64=_u64_row_base_offset(tp.input_map[ci.rhs_tensor].shape, rhs_pref),
                k_len=KVar(ci.k_dim),
                simd_width=8,
                lhs_dtype=tp.input_map[ci.lhs_tensor].dtype,
                rhs_dtype=tp.input_map[ci.rhs_tensor].dtype,
            ))
        for bst in fold.body_stmts[first_c_cpu:]:
            assert isinstance(bst, LetStmt)
            if bst.targets[0] in skip_scalar_lets_p4:
                continue
            sj_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, {}, cmap, False)))
        if item_act_expr is not None:
            act_k_cpu = _lower_expr(item_act_expr, tp, {}, cmap, False)
            sj_body.append(KAssign(KArrayRef("sc_act", [KVar("j")]), KSelect(act_k_cpu, KLit(1, "i32"), KLit(0, "i32"))))
        if is_softmax:
            assert score_expr is not None
            sj_body.append(KAssign(KArrayRef("sc_score", [KVar("j")]), _lower_expr(score_expr, tp, {}, cmap, False)))
        for sidx, sexpr in enumerate(scalar_slots):
            sj_body.append(KAssign(KArrayRef(f"sc_{sidx}", [KVar("j")]), _lower_expr(sexpr, tp, {}, cmap, False)))

        # Vector combine over j = 0 .. c_len
        vj_inner: List[KStmt] = [KDeclScalar("c_idx", "i32", KBinOp("+", KVar("c0"), KVar("j")))]
        if is_softmax:
            vj_inner.extend([
                KDeclScalar("sc_j", "f32", KArrayRef("sc_score", [KVar("j")])),
                KDeclScalar("mn", "f32", KSelect(
                    KBinOp(">", KVar("l_acc"), KLit(0.0, "f32")),
                    KBinOp("max", KVar("m_acc"), KVar("sc_j")),
                    KVar("sc_j"),
                )),
                KDeclScalar("a1", "f32", KSelect(
                    KBinOp(">", KVar("l_acc"), KLit(0.0, "f32")),
                    KUnOp("exp", KBinOp("-", KVar("m_acc"), KVar("mn"))),
                    KLit(0.0, "f32"),
                )),
                KDeclScalar("a2", "f32", KUnOp("exp", KBinOp("-", KVar("sc_j"), KVar("mn")))),
                KAssign(KVar("l_acc"), KFma(KVar("l_acc"), KVar("a1"), KVar("a2"))),
                KAssign(KVar("m_acc"), KVar("mn")),
                KLoop("dl", KLit(0, "i32"), KVar("d_len"), KLit(1, "i32"), [
                    KAssign(
                        KArrayRef("o_acc", [KVar("dl")]),
                        KFma(KArrayRef("o_acc", [KVar("dl")]), KVar("a1"), KBinOp("*", v_el_kexpr, KVar("a2"))),
                    ),
                ]),
            ])
        else:
            vj_inner.append(KLoop("dl", KLit(0, "i32"), KVar("d_len"), KLit(1, "i32"), [
                KAssign(KArrayRef("o_acc", [KVar("dl")]), KBinOp("+", KArrayRef("o_acc", [KVar("dl")]), v_el_kexpr)),
            ]))
        if item_act_expr is not None:
            vj_body: List[KStmt] = [KIf(
                KBinOp("!=", KArrayRef("sc_act", [KVar("j")]), KLit(0, "i32")),
                uniformity="laneVarying",
                then_body=vj_inner,
            )]
        else:
            vj_body = vj_inner

        skip_plan_cpu = extract_fold_active_interval(fold, minfo, tp, [op.var for op in outer_pars])
        if skip_plan_cpu is not None:
            rg_k = (
                _lower_expr(skip_plan_cpu.runtime_full_guard, tp, {}, {}, False)
                if skip_plan_cpu.runtime_full_guard is not None else None
            )
            seg_stmts_cpu, seg_bounds_cpu = skip_plan_cpu.lower_union_bounds_kstmts(bc, guard_k=rg_k, prefix="_c_seg")
            d0_body.extend(seg_stmts_cpu)
        else:
            seg_bounds_cpu = [(KLit(0, "i32"), KVar(c_bound))]

        for c_start_cpu, c_end_cpu in seg_bounds_cpu:
            c_loop_body = [
                KDeclScalar("c_len", "i32", KSelect(
                    KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc, "i32")), c_end_cpu),
                    KLit(bc, "i32"), KBinOp("-", c_end_cpu, KVar("c0")),
                )),
                KLoop("j", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"), sj_body),
                KLoop("j", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"), vj_body),
            ]
            d0_body.append(KLoop(
                "c0", c_start_cpu, c_end_cpu, KLit(bc, "i32"), c_loop_body,
                fold_monoid=minfo.name, fold_chunk_size=bc,
            ))

        vmap_post = {}
        if is_softmax:
            vmap_post[m_tgt] = KVar("m_acc")
            vmap_post[l_tgt] = KVar("l_acc")
        vec_subst = {(vec_tgt, ("*",)): KArrayRef("o_acc", [KVar("dl")])}

        for pst in post_stmts:
            if isinstance(pst, LetStmt):
                d0_body.append(KDeclScalar(pst.targets[0], "f32", _lower_expr(pst.rhs, tp, vmap_post, {}, False, vec_subst)))
            elif isinstance(pst, ParStmt):
                vmap_in = dict(vmap_post)
                vmap_in[pst.var] = KBinOp("+", KVar("d0"), KVar("dl"))
                dl_body: List[KStmt] = []
                for ist in pst.body:
                    if isinstance(ist, LetStmt):
                        dl_body.append(KDeclScalar(ist.targets[0], "f32", _lower_expr(ist.rhs, tp, vmap_in, {}, False, vec_subst)))
                    elif isinstance(ist, StoreStmt):
                        op = tp.output_map[ist.target]
                        kidxs = [_lower_index_expr(ix, tp, vmap_in, {}, False, vec_subst) for ix in ist.indices]
                        dl_body.append(KStoreGmem(
                            tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=_lower_expr(ist.rhs, tp, vmap_in, {}, False, vec_subst),
                            dtype=op.dtype, is_atomic=ist.is_atomic,
                            ownership=OutputOwnership("row_1d_threads", 1, 1, 1, 1, ist.is_atomic),
                        ))
                d0_body.append(KLoop("dl", KLit(0, "i32"), KVar("d_len"), KLit(1, "i32"), dl_body))
            elif isinstance(pst, StoreStmt):
                op = tp.output_map[pst.target]
                kidxs = [_lower_index_expr(ix, tp, vmap_post, {}, False, vec_subst) for ix in pst.indices]
                d0_body.append(KIf(KBinOp("==", KVar("d0"), KLit(0, "i32")), uniformity="ctaUniform", then_body=[
                    KStoreGmem(
                        tensor=pst.target, offset_u64=_u64_offset(op.shape, kidxs),
                        val=_lower_expr(pst.rhs, tp, vmap_post, {}, False, vec_subst),
                        dtype=op.dtype, is_atomic=pst.is_atomic,
                        ownership=OutputOwnership("row_leader", 1, 1, 1, 1, pst.is_atomic),
                    ),
                ]))

        row_body.append(KLoop("d0", KLit(0, "i32"), KVar(vdim), KLit(d_tile, "i32"), d0_body))
        cur_loop_body = row_body
        for idx_op in range(len(outer_pars) - 1, -1, -1):
            opar = outer_pars[idx_op]
            cur_loop_body = [KLoop(
                var=opar.var, start=KLit(0, "i32"), end=KVar(opar.bound), step=KLit(1, "i32"),
                body=cur_loop_body, is_omp=(idx_op == 0), omp_threads=threads if idx_op == 0 else 1,
            )]
        body.extend(cur_loop_body)
        launch = LaunchMeta(
            target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=threads, uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs,
        )

    return KernelModule(
        name=prog.name, target=target, program=prog,
        params=prog.all_params(), dim_args=tp.dims, launch=launch,
        body=body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )


# ============================================================================
# Pattern 5: Composable Bounded Stateful / Population / Oracle Algorithmic Lowering
# ============================================================================

def _infer_alg_scalar_dtype(e: Expr, tp: TypedProgram, int_vars: Set[str], bool_vars: Set[str]) -> str:
    if isinstance(e, RandExpr):
        return "i32" if e.op == "rand_idx" else "f32"
    if isinstance(e, SafeIdxExpr):
        return "i32"
    if isinstance(e, PopOpExpr):
        return "i32" if e.op in ("argmin", "argmax", "rank_of") else "f32"
    if isinstance(e, UnaryOp):
        if e.op == "!":
            return "bool"
        if e.op in ("i32", "bit_not"):
            return "i32"
        return "f32"
    if isinstance(e, BinOp):
        if e.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"):
            return "bool"
        if e.op in ("floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr"):
            return "i32"
        return "f32"
    if isinstance(e, VarRef):
        if e.name in bool_vars:
            return "bool"
        if e.name in int_vars:
            return "i32"
        return "f32"
    if isinstance(e, (IndexExpr, GatherExpr)):
        p = tp.input_map.get(e.tensor) or tp.state_map.get(e.tensor)
        if p is not None and p.dtype == "i32":
            return "i32"
        return "f32"
    return "f32"


def _resolve_alg_slice_aliases(e: Expr, slice_env: Dict[str, IndexExpr]) -> Expr:
    """Resolve local named vector-slice aliases (`let v = pop[p, :]`) into their underlying slice."""
    if not slice_env:
        return e
    if isinstance(e, OracleCallExpr) and isinstance(e.arg, VarRef) and e.arg.name in slice_env:
        return OracleCallExpr(e.oracle, slice_env[e.arg.name])
    if isinstance(e, IndexExpr) and e.tensor in slice_env and len(e.indices) == 1:
        base = slice_env[e.tensor]
        new_idxs = [e.indices[0] if ix is None else ix for ix in base.indices]
        return IndexExpr(base.tensor, new_idxs)
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _resolve_alg_slice_aliases(e.arg, slice_env))
    if isinstance(e, BinOp):
        return BinOp(e.op, _resolve_alg_slice_aliases(e.lhs, slice_env), _resolve_alg_slice_aliases(e.rhs, slice_env))
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _resolve_alg_slice_aliases(e.cond, slice_env),
            _resolve_alg_slice_aliases(e.true_val, slice_env),
            _resolve_alg_slice_aliases(e.false_val, slice_env),
        )
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _resolve_alg_slice_aliases(e.expr, slice_env),
            _resolve_alg_slice_aliases(e.lo, slice_env),
            _resolve_alg_slice_aliases(e.hi, slice_env),
        )
    return e


def _lower_algorithmic(
    tp: TypedProgram,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
) -> KernelModule:
    """Lower arbitrary composable bounded for/par/if/state/RNG/gather-scatter/pop/oracle programs."""
    prog = tp.program
    if target != "cpu" and prog.oracles:
        raise BeanCompileError("Programs with host external `oracle` callbacks target `cpu` execution")

    write_map = {**tp.output_map, **tp.state_map}
    int_vars: Set[str] = set(tp.dims) | {p.name for p in prog.inputs if not p.shape and p.dtype == "i32"}
    bool_vars: Set[str] = set()
    atomic_outs: Set[str] = set()

    def lower_stmts(
        stmts: List[Stmt],
        cur_ints: Set[str],
        cur_bools: Set[str],
        cur_slices: Optional[Dict[str, IndexExpr]] = None,
    ) -> List[KStmt]:
        out: List[KStmt] = []
        li = set(cur_ints)
        lb = set(cur_bools)
        ls: Dict[str, IndexExpr] = dict(cur_slices or {})
        for st in stmts:
            if isinstance(st, ForStmt):
                b_expr: KExpr = KLit(int(st.bound), "i32") if st.bound.isdigit() else KVar(st.bound)
                out.append(KLoop(
                    var=st.var, start=KLit(0, "i32"), end=b_expr, step=KLit(1, "i32"),
                    body=lower_stmts(st.body, li | {st.var}, lb, ls),
                ))
            elif isinstance(st, ParStmt):
                b_expr = KLit(int(st.bound), "i32") if st.bound.isdigit() else KVar(st.bound)
                out.append(KLoop(
                    var=st.var, start=KLit(0, "i32"), end=b_expr, step=KLit(1, "i32"),
                    body=lower_stmts(st.body, li | {st.var}, lb, ls),
                ))
            elif isinstance(st, IfStmt):
                out.append(KIf(
                    cond=_lower_expr(_resolve_alg_slice_aliases(st.cond, ls), tp, {}, {}, False),
                    uniformity="ctaUniform",
                    then_body=lower_stmts(st.then_body, li, lb, ls),
                    else_body=lower_stmts(st.else_body, li, lb, ls),
                ))
            elif isinstance(st, LetStmt):
                if isinstance(st.rhs, TileFoldExpr):
                    f = st.rhs
                    minfo = tp.monoids[f.node_id]
                    svars = [KVar(t) for t in st.targets]
                    for t in st.targets:
                        out.append(KDeclScalar(t, "f32"))
                    out.append(KMonoidInit(minfo, svars))
                    fb = lower_stmts(f.body_stmts, li | {f.var}, lb, ls)
                    comp_exprs = _monoid_component_inputs(f.result, minfo)
                    src_vars: List[KExpr] = []
                    for comp, ce in zip(minfo.components, comp_exprs):
                        kv = _lower_expr(_resolve_alg_slice_aliases(ce, ls), tp, {}, {}, False)
                        src_vars.extend([kv, KLit(1.0, "f32")] if comp == "OnlineLSE" else [kv])
                    fb.append(KMonoidCombine(minfo, svars, src_vars, fast_math=False))
                    out.append(KLoop(
                        var=f.var, start=KLit(0, "i32"), end=KVar(f.bound), step=KLit(1, "i32"),
                        body=fb, fold_monoid=minfo.name, fold_chunk_size=1,
                    ))
                elif isinstance(st.rhs, IndexExpr) and any(ix is None for ix in st.rhs.indices):
                    # Named vector slice alias (e.g. `let v1 = pop[l0, :]`) consumed by oracle or indexing
                    ls[st.targets[0]] = st.rhs
                else:
                    rhs_res = _resolve_alg_slice_aliases(st.rhs, ls)
                    dt = _infer_alg_scalar_dtype(rhs_res, tp, li, lb)
                    k_rhs = _lower_expr(rhs_res, tp, {}, {}, False)
                    out.append(KDeclScalar(st.targets[0], dt, k_rhs))
                    if dt == "i32":
                        li.add(st.targets[0])
                    elif dt == "bool":
                        lb.add(st.targets[0])
            elif isinstance(st, StoreStmt):
                wp = write_map[st.target]
                kidxs = [_lower_index_expr(_resolve_alg_slice_aliases(ix, ls), tp, {}, {}, False) for ix in st.indices]
                if st.is_atomic and st.target in tp.output_map:
                    atomic_outs.add(st.target)
                out.append(KStoreGmem(
                    tensor=st.target,
                    offset_u64=_u64_offset(wp.shape, kidxs),
                    val=_lower_expr(_resolve_alg_slice_aliases(st.rhs, ls), tp, {}, {}, False),
                    dtype=wp.dtype,
                    is_atomic=st.is_atomic,
                ))
            else:
                raise BeanCompileError(f"Unsupported algorithmic stmt {type(st).__name__}")
        return out

    body = lower_stmts(prog.body, int_vars, bool_vars)
    launch = LaunchMeta(
        target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
        dynamic_smem_bytes=0, threads_per_cta=1, uses_atomic=len(atomic_outs) > 0,
        atomic_outputs=sorted(atomic_outs),
    )
    return KernelModule(
        name=prog.name, target="cpu", program=prog,
        params=prog.all_params(), dim_args=tp.dims, launch=launch,
        body=body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )
