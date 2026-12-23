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
    AbsentExpr, BeanCompileError, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr, ContractExpr, ContractSp24Expr,
    Expr, ForStmt, GatherExpr, IfStmt,
    IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr, OuterExpr, Param, ParStmt, PermuteExpr, PopOpExpr,
    RandExpr, SafeIdxExpr, ScanFoldExpr, SliceRange, SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp,
    VarRef, WhileTileStmt,
)
from bean_typecheck import ContractInfo, MonoidInfo, TypedProgram, deduce_dim_divisibility
from bean_interval import (
    FoldSkipPlan, Par2dTileSkipPlan, _parse_sym_pred, analyze_par2d_if_tile_skip,
    extract_fold_active_interval, extract_pred_union,
)
from bean_kir import (
    KArrayRef, KAssign, KAsyncCommit, KAsyncCopyG2S, KAsyncWait, KAvx2DotAccum,
    KBinOp, KBlockReduce, KCtaAny, KCtaBarrier, KDeclArray, KDeclPtr, KDeclScalar, KDeclSmem,
    KEarlyReturn, KExpr, KFma, KIf, KLetExpr, KLit, KLoadGmem, KLoadSmem,
    KLoop, KMonoidCombine, KMonoidInit, KOracleCall, KPopOp, KRand, KSafeIdx,
    KSelect, KStmt, KStoreGmem, KStoreSmem, KTcMmaGrid, KTcMmaTile, KTileScan, KUnOp,
    KVar, KVecLoadPack, KVecStorePack, KWarpReduce, KernelModule, LaunchMeta,
    OutputOwnership, SwizzleSpec,
)


from bean_hw import (
    GpuHardwareInfo,
    detect_cuda_hardware,
    detect_rocm_hardware,
    get_hardware_profile,
    hardware_grid_stride_ctas,
)


def _resolve_grid_stride_ctas(
    target: str,
    hw_info: Optional[GpuHardwareInfo],
    threads_per_cta: int,
    *,
    regs_per_thread: int = 64,
    smem_bytes: int = 0,
    wave_mult: int = 2,
) -> int:
    """Derive a hardware-aware grid-stride / persistent CTA count from `bean_hw`.

    When an explicit `hw_info` is passed (e.g. cross-compiling for `sm_61` or `sm_90`),
    its exact SM/CU count and occupancy limits are honoured without probing the host GPU.
    """
    hw = hw_info
    if hw is None:
        if target == "cuda":
            hw = detect_cuda_hardware() or get_hardware_profile("sm_86")
        elif target == "rocm":
            hw = detect_rocm_hardware() or get_hardware_profile("gfx942")
        else:
            return 1
    return hardware_grid_stride_ctas(
        hw,
        threads_per_cta=max(32, int(threads_per_cta)),
        regs_per_thread=regs_per_thread,
        smem_bytes=smem_bytes,
        wave_mult=wave_mult,
    )


# ============================================================================
# AST Introspection Helpers (Strictly Structural — Zero Operator Names!)
# ============================================================================

def find_contracts_in_expr(e: Expr) -> List[ContractExpr]:
    out: List[ContractExpr] = []
    if isinstance(e, (ContractExpr, ContractSp24Expr)):
        out.append(e)  # type: ignore[arg-type]
    elif isinstance(e, BinOp):
        out.extend(find_contracts_in_expr(e.lhs))
        out.extend(find_contracts_in_expr(e.rhs))
    elif isinstance(e, UnaryOp):
        out.extend(find_contracts_in_expr(e.arg))
    elif isinstance(e, BitOpExpr):
        for a in e.args:
            out.extend(find_contracts_in_expr(a))
    elif isinstance(e, MaskExpr):
        out.extend(find_contracts_in_expr(e.cond))
        out.extend(find_contracts_in_expr(e.true_val))
        out.extend(find_contracts_in_expr(e.false_val))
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
    return out


def find_contracts_in_stmt(st: Stmt) -> List[ContractExpr]:
    if isinstance(st, (ParStmt, WhileTileStmt)):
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


def _u64_offset_with_k(
    shape: List[str], non_k_exprs: List[KExpr], k_axis: int, k_expr: KExpr
) -> KExpr:
    """Compute exact 64-bit unsigned flat offset inserting `k_expr` at arbitrary axis `k_axis`."""
    full_idxs = list(non_k_exprs[:k_axis]) + [k_expr] + list(non_k_exprs[k_axis:])
    return _u64_offset(shape, full_idxs)


def _u64_axis_stride(shape: List[str], k_axis: int) -> KExpr:
    """Return row-major u64 element stride along `k_axis` (`1` when `k_axis == len(shape) - 1`)."""
    trailing = shape[k_axis + 1:]
    if not trailing:
        return KLit(1, "u64")
    acc: KExpr = KLit(int(trailing[0]), "u64") if trailing[0].isdigit() else KVar(trailing[0])
    for dim_s in trailing[1:]:
        dim_k: KExpr = KLit(int(dim_s), "u64") if dim_s.isdigit() else KVar(dim_s)
        acc = KBinOp("*", acc, dim_k)
    return acc


def _k_dim_kexpr(k_dim: str) -> KExpr:
    return KLit(int(k_dim), "i32") if k_dim.isdigit() else KVar(k_dim)


def _resolve_contract_k_axes(ci: ContractInfo, swapped: bool) -> Tuple[int, int]:
    """Return `(a_k_axis, b_k_axis)` matching `(a_t, b_t)` after `_resolve_2axis_contract`."""
    if swapped:
        return ci.rhs_k_axis_resolved, ci.lhs_k_axis_resolved
    return ci.lhs_k_axis_resolved, ci.rhs_k_axis_resolved


def _build_strided_dot_cpu_stmts(
    *,
    acc_var: KExpr,
    ci: ContractInfo,
    tp: TypedProgram,
    lhs_pref_k: List[KExpr],
    rhs_pref_k: List[KExpr],
    k_start_expr: KExpr,
    k_len_expr: KExpr,
    simd_width: int = 8,
    prefetch_rhs_next: Optional[KExpr] = None,
    loop_var: str = "_dk",
) -> List[KStmt]:
    """Lower CPU contraction directly without materialised transpose.

    Uses `KAvx2DotAccum` AVX2 fast path when both operands have `stride_k == 1`, and a
    clean direct strided FMA loop when either operand has non-trailing `k_axis` (`stride_k > 1`).
    """
    lhs_p = tp.input_map[ci.lhs_tensor]
    rhs_p = tp.input_map[ci.rhs_tensor]
    lhs_k_ax = ci.lhs_k_axis_resolved
    rhs_k_ax = ci.rhs_k_axis_resolved
    lhs_off = _u64_offset_with_k(lhs_p.shape, lhs_pref_k, lhs_k_ax, k_start_expr)
    rhs_off = _u64_offset_with_k(rhs_p.shape, rhs_pref_k, rhs_k_ax, k_start_expr)
    if ci.lhs_is_k_trailing and ci.rhs_is_k_trailing:
        return [KAvx2DotAccum(
            acc_var=acc_var,
            lhs_tensor=ci.lhs_tensor,
            lhs_offset_u64=lhs_off,
            rhs_tensor=ci.rhs_tensor,
            rhs_offset_u64=rhs_off,
            k_len=k_len_expr,
            simd_width=simd_width,
            prefetch_rhs_next=prefetch_rhs_next,
            lhs_dtype=lhs_p.dtype,
            rhs_dtype=rhs_p.dtype,
        )]
    stride_a = _u64_axis_stride(lhs_p.shape, lhs_k_ax)
    stride_b = _u64_axis_stride(rhs_p.shape, rhs_k_ax)
    base_a_nm = f"_ba_{loop_var}"
    base_b_nm = f"_bb_{loop_var}"
    addr_a: KExpr = (
        KBinOp("+", KVar(base_a_nm), KVar(loop_var))
        if ci.lhs_is_k_trailing
        else KBinOp("+", KVar(base_a_nm), KBinOp("*", KVar(loop_var), stride_a))
    )
    addr_b: KExpr = (
        KBinOp("+", KVar(base_b_nm), KVar(loop_var))
        if ci.rhs_is_k_trailing
        else KBinOp("+", KVar(base_b_nm), KBinOp("*", KVar(loop_var), stride_b))
    )
    ld_a: KExpr = KLoadGmem(ci.lhs_tensor, addr_a, dtype=lhs_p.dtype)
    ld_b: KExpr = KLoadGmem(ci.rhs_tensor, addr_b, dtype=rhs_p.dtype)
    if lhs_p.dtype in ("i8", "u8"):
        ld_a = KUnOp("f32", ld_a)
    if rhs_p.dtype in ("i8", "u8"):
        ld_b = KUnOp("f32", ld_b)
    return [
        KDeclScalar(base_a_nm, "u64", lhs_off),
        KDeclScalar(base_b_nm, "u64", rhs_off),
        KLoop(
            var=loop_var, start=KLit(0, "i32"), end=k_len_expr, step=KLit(1, "i32"),
            body=[KAssign(acc_var, KFma(ld_a, ld_b, acc_var))],
        ),
    ]


def _dim_divisible_by(tp: TypedProgram, dim_name: str, divisor: int) -> bool:
    """Return True iff `dim_name` is statically proven divisible by `divisor` (literal or `assume`)."""
    if divisor <= 1:
        return True
    try:
        iv = int(dim_name)
        return iv > 0 and (iv % divisor == 0)
    except (TypeError, ValueError):
        pass
    return deduce_dim_divisibility(tp.assumptions, dim_name, divisor)


def _apply_load_cache_hint_expr(e: Optional[KExpr], hint: str) -> None:
    if e is None:
        return
    if isinstance(e, KLoadGmem):
        if e.dtype in ("f32", "bf16", "f16", "f8e4m3", "f8e5m2", "i8", "u8", "i32"):
            e.cache_hint = hint
        _apply_load_cache_hint_expr(e.offset_u64, hint)
    elif isinstance(e, KArrayRef):
        for ix in e.indices:
            _apply_load_cache_hint_expr(ix, hint)
    elif isinstance(e, KUnOp):
        _apply_load_cache_hint_expr(e.arg, hint)
    elif isinstance(e, KBinOp):
        _apply_load_cache_hint_expr(e.lhs, hint)
        _apply_load_cache_hint_expr(e.rhs, hint)
    elif isinstance(e, KFma):
        _apply_load_cache_hint_expr(e.a, hint)
        _apply_load_cache_hint_expr(e.b, hint)
        _apply_load_cache_hint_expr(e.c, hint)
    elif isinstance(e, KSelect):
        _apply_load_cache_hint_expr(e.cond, hint)
        _apply_load_cache_hint_expr(e.true_val, hint)
        _apply_load_cache_hint_expr(e.false_val, hint)
    elif isinstance(e, KLetExpr):
        _apply_load_cache_hint_stmts(e.stmts, hint)
        _apply_load_cache_hint_expr(e.result, hint)
    elif isinstance(e, KLoadSmem):
        _apply_load_cache_hint_expr(e.slot_expr, hint)
        _apply_load_cache_hint_expr(e.idx_expr, hint)
    elif isinstance(e, KSafeIdx):
        _apply_load_cache_hint_expr(e.expr, hint)
        _apply_load_cache_hint_expr(e.bound_expr, hint)


def _apply_load_cache_hint_stmts(stmts: List[KStmt], hint: str) -> None:
    for st in stmts:
        if isinstance(st, KDeclScalar):
            _apply_load_cache_hint_expr(st.init, hint)
        elif isinstance(st, KAssign):
            _apply_load_cache_hint_expr(st.lhs, hint)
            _apply_load_cache_hint_expr(st.rhs, hint)
        elif isinstance(st, KIf):
            _apply_load_cache_hint_expr(st.cond, hint)
            _apply_load_cache_hint_stmts(st.then_body, hint)
            _apply_load_cache_hint_stmts(st.else_body, hint)
        elif isinstance(st, KLoop):
            _apply_load_cache_hint_expr(st.start, hint)
            _apply_load_cache_hint_expr(st.end, hint)
            _apply_load_cache_hint_expr(st.step, hint)
            _apply_load_cache_hint_stmts(st.body, hint)
        elif isinstance(st, KStoreGmem):
            _apply_load_cache_hint_expr(st.offset_u64, hint)
            _apply_load_cache_hint_expr(st.val, hint)
        elif isinstance(st, KStoreSmem):
            _apply_load_cache_hint_expr(st.slot_expr, hint)
            _apply_load_cache_hint_expr(st.idx_expr, hint)
            _apply_load_cache_hint_expr(st.val, hint)
        elif isinstance(st, KVecLoadPack):
            st.cache_hint = hint
            _apply_load_cache_hint_expr(st.base_offset_u64, hint)
            _apply_load_cache_hint_expr(st.vec_idx, hint)
        elif isinstance(st, KVecStorePack):
            _apply_load_cache_hint_expr(st.base_offset_u64, hint)
            _apply_load_cache_hint_expr(st.vec_idx, hint)
            for v in st.vals:
                _apply_load_cache_hint_expr(v, hint)
        elif isinstance(st, KMonoidCombine):
            for v in st.src_vars:
                _apply_load_cache_hint_expr(v, hint)


def _finalize_km(
    km: KernelModule,
    orig_prog: Any,
    tp: TypedProgram,
    sched: Dict[str, Any],
    target: str,
) -> KernelModule:
    """Attach canonical program, runtime assumptions, and optional cache-hint / packed-half ALU flags."""
    km.program = orig_prog
    dim_set = set(km.dim_args)
    km.assumptions = tuple(
        (c.dim, c.op, int(c.value)) for c in tp.assumptions if c.dim in dim_set
    )
    if km.splitk_reduce_km is not None:
        km.splitk_reduce_km.program = orig_prog
        km.splitk_reduce_km.assumptions = km.assumptions
    if target == "cuda":
        for k_s, v_s in sched.items():
            if k_s.endswith(".load_cache_hint") and str(v_s) in ("cg", "cs"):
                _apply_load_cache_hint_stmts(km.body, str(v_s))
                break
        for k_s, v_s in sched.items():
            if k_s.endswith(".packed_half_alu") and int(v_s) == 1:
                if any(p.dtype in ("bf16", "f16") for p in km.params if p.shape):
                    km.packed_half_alu = True
                break
    return km


def _build_smem_tile_load_gpu(
    *,
    buf_name: str,
    slot_expr: KExpr,
    tensor_name: str,
    tensor_shape: List[str],
    tensor_dtype: str,
    pref_k: List[KExpr],
    k_axis: int,
    tile_rows: int,
    bk: int,
    thr: int,
    row_base_var: str,
    row_bound: str,
    g_row_var: str,
    k0_expr: KExpr,
    k_dim: str,
    swz: Optional[SwizzleSpec],
    smem_dtype: str,
    use_native_smem: bool = False,
    k_chunks: int = 0,
    shift16_c: int = 3,
    swz_mask: int = 0,
    aligned_guard: Optional[str] = None,
    use_fast_unpred: bool = False,
    loop_unroll: int = 1,
    row_idx_var: str = "r_i",
    trans_smem: bool = False,
    r_chunks: int = 0,
    swz_mask_r: int = 0,
    k_div_tile: bool = False,
    k_div_elems16: bool = False,
    row_div_tile: bool = False,
    row_div_elems16: bool = False,
    col_pred_safe: bool = False,
    coop_idx_var: str = "idx",
    row_bound_expr: Optional[KExpr] = None,
    row_map_smem: Optional[str] = None,
    k_dim_expr: Optional[KExpr] = None,
) -> List[KStmt]:
    """Cooperative GMEM -> SMEM tile loader supporting BOTH trailing-K and non-trailing-K.

    - When `k_axis == len(tensor_shape) - 1` (trailing-K): uses 16B `KAsyncCopyG2S` (native SMEM)
      or standard row-major coalesced `KStoreSmem` (`f32` SMEM) — identical to existing lowering.
    - When `k_axis < len(tensor_shape) - 1` (non-trailing-K, e.g. `A[:, m]`, `B[:, n]`, `A[b, :, m]`):
      performs coalesced global loads along the contiguous row/free axis (`r_i` varies across adjacent
      threads) and stores directly transposed into `sBuf[r_i, k_i]` with the exact matching XOR swizzle
      — ZERO materialised GMEM transpose, compatible with FMA + TC-MMA (`ldmatrix` / `m16n8k16` / `m16n8k32` / CDNA MFMA)!
    - Supports `row_map_smem` (P1-5 CTA-prefetched `sIdx_m[BM]` gathered row indirection) and
      `row_bound_expr` (P1-5 ragged CSR segment-clamped upper bound) without shadowing user `idx` params.
    """
    k_dim_e = k_dim_expr if k_dim_expr is not None else _k_dim_kexpr(k_dim)
    row_bnd_e: KExpr = row_bound_expr if row_bound_expr is not None else KVar(row_bound)
    idx_v = KVar(coop_idx_var)
    if row_map_smem is not None:
        g_row_init: KExpr = KLoadSmem(row_map_smem, None, KVar(row_idx_var), dtype="i32")
        row_valid_e: KExpr = KBinOp("<", KBinOp("+", KVar(row_base_var), KVar(row_idx_var)), row_bnd_e)
    else:
        g_row_init = KBinOp("+", KVar(row_base_var), KVar(row_idx_var))
        row_valid_e = KBinOp("<", KVar(g_row_var), row_bnd_e)

    is_k_trailing = (k_axis == len(tensor_shape) - 1)
    if is_k_trailing:
        if use_native_smem:
            assert aligned_guard is not None
            use_col_pred_k = bool(k_div_elems16 or k_div_tile or col_pred_safe)
            if use_fast_unpred:
                unroll_f = min(8, max(1, (tile_rows * k_chunks) // thr))
                if k_div_tile and row_div_tile and row_bound_expr is None:
                    fast_c: KExpr = KVar(aligned_guard)
                elif k_div_tile:
                    fast_c = KBinOp(
                        "&&", KVar(aligned_guard),
                        KBinOp("<=", KBinOp("+", KVar(row_base_var), KLit(tile_rows, "i32")), row_bnd_e),
                    )
                elif row_div_tile and row_bound_expr is None:
                    fast_c = KBinOp(
                        "&&", KVar(aligned_guard),
                        KBinOp("<=", KBinOp("+", k0_expr, KLit(bk, "i32")), k_dim_e),
                    )
                else:
                    fast_c = KBinOp(
                        "&&", KVar(aligned_guard),
                        KBinOp(
                            "&&",
                            KBinOp("<=", KBinOp("+", KVar(row_base_var), KLit(tile_rows, "i32")), row_bnd_e),
                            KBinOp("<=", KBinOp("+", k0_expr, KLit(bk, "i32")), k_dim_e),
                        ),
                    )
                fast_lp = KLoop(coop_idx_var, KVar("tid"), KLit(tile_rows * k_chunks, "i32"), KLit(thr, "i32"), [
                    KDeclScalar(row_idx_var, "i32", KBinOp("/", idx_v, KLit(k_chunks, "i32"))),
                    KDeclScalar("k8_i", "i32", KBinOp("-", idx_v, KBinOp("*", KVar(row_idx_var), KLit(k_chunks, "i32")))),
                    KDeclScalar(g_row_var, "i32", g_row_init),
                    KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KBinOp("<<", KVar("k8_i"), KLit(shift16_c, "i32")))),
                    KAsyncCopyG2S(
                        buf_name=buf_name, slot_expr=slot_expr, row_expr=KVar(row_idx_var), vec_col_expr=KVar("k8_i"),
                        gmem_tensor=tensor_name, gmem_offset_u64=_u64_offset(tensor_shape, pref_k + [KVar("gk")]),
                        row_valid=KLit(True, "bool"), col_base_expr=KVar("gk"), col_bound_expr=k_dim_e,
                        dtype=tensor_dtype, row_stride_elems=bk, swz_mask=swz_mask, aligned_guard=aligned_guard,
                        coop_threads=thr, coop_elems=tile_rows * k_chunks, unpredicated=True,
                    ),
                ], unroll=unroll_f)
                slow_lp = KLoop(coop_idx_var, KVar("tid"), KLit(tile_rows * k_chunks, "i32"), KLit(thr, "i32"), [
                    KDeclScalar(row_idx_var, "i32", KBinOp("/", idx_v, KLit(k_chunks, "i32"))),
                    KDeclScalar("k8_i", "i32", KBinOp("-", idx_v, KBinOp("*", KVar(row_idx_var), KLit(k_chunks, "i32")))),
                    KDeclScalar(g_row_var, "i32", g_row_init),
                    KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KBinOp("<<", KVar("k8_i"), KLit(shift16_c, "i32")))),
                    KAsyncCopyG2S(
                        buf_name=buf_name, slot_expr=slot_expr, row_expr=KVar(row_idx_var), vec_col_expr=KVar("k8_i"),
                        gmem_tensor=tensor_name, gmem_offset_u64=_u64_offset(tensor_shape, pref_k + [KVar("gk")]),
                        row_valid=row_valid_e, col_base_expr=KVar("gk"), col_bound_expr=k_dim_e,
                        dtype=tensor_dtype, row_stride_elems=bk, swz_mask=swz_mask, aligned_guard=aligned_guard,
                        coop_threads=thr, coop_elems=tile_rows * k_chunks, unpredicated=False,
                        col_predicated=use_col_pred_k,
                    ),
                ])
                return [KIf(fast_c, uniformity="ctaUniform", then_body=[fast_lp], else_body=[slow_lp])]
            return [KLoop(coop_idx_var, KVar("tid"), KLit(tile_rows * k_chunks, "i32"), KLit(thr, "i32"), [
                KDeclScalar(row_idx_var, "i32", KBinOp("/", idx_v, KLit(k_chunks, "i32"))),
                KDeclScalar("k8_i", "i32", KBinOp("-", idx_v, KBinOp("*", KVar(row_idx_var), KLit(k_chunks, "i32")))),
                KDeclScalar(g_row_var, "i32", g_row_init),
                KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KBinOp("<<", KVar("k8_i"), KLit(shift16_c, "i32")))),
                KAsyncCopyG2S(
                    buf_name, slot_expr, KVar(row_idx_var), KVar("k8_i"),
                    tensor_name, _u64_offset(tensor_shape, pref_k + [KVar("gk")]),
                    row_valid_e, KVar("gk"), k_dim_e,
                    tensor_dtype, bk, swz_mask, aligned_guard, thr, tile_rows * k_chunks,
                    col_predicated=use_col_pred_k,
                ),
            ])]
        ld_e: KExpr = KLoadGmem(tensor_name, _u64_offset(tensor_shape, pref_k + [KVar("gk")]), dtype=tensor_dtype)
        if tensor_dtype in ("i8", "u8"):
            ld_e = KUnOp("f32", ld_e)
        if bk > 0 and (bk & (bk - 1)) == 0:
            log2_bk = bk.bit_length() - 1
            r_init: KExpr = KBinOp(">>", idx_v, KLit(log2_bk, "i32"))
            k_init: KExpr = KBinOp("&", idx_v, KLit(bk - 1, "i32"))
        else:
            r_init = KBinOp("/", idx_v, KLit(bk, "i32"))
            k_init = KBinOp("-", idx_v, KBinOp("*", KVar(row_idx_var), KLit(bk, "i32")))
        return [KLoop(coop_idx_var, KVar("tid"), KLit(tile_rows * bk, "i32"), KLit(thr, "i32"), [
            KDeclScalar(row_idx_var, "i32", r_init),
            KDeclScalar("k_i", "i32", k_init),
            KDeclScalar(g_row_var, "i32", g_row_init),
            KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("k_i"))),
            KStoreSmem(
                buf_name, slot_expr, idx_v,
                KSelect(
                    KBinOp("&&", row_valid_e, KBinOp("<", KVar("gk"), k_dim_e)),
                    ld_e, KLit(0.0, "f32"),
                ),
                swizzle=swz, coop_threads=thr, coop_elems=tile_rows * bk,
            ),
        ], unroll=loop_unroll)]

    # Non-trailing contraction axis (`k_axis < rank - 1`):
    if trans_smem and use_native_smem and r_chunks > 0 and row_map_smem is None:
        assert aligned_guard is not None
        gmem_off_tr = _u64_offset_with_k(tensor_shape, pref_k, k_axis, KVar("gk"))
        if r_chunks > 0 and (r_chunks & (r_chunks - 1)) == 0:
            log2_rc = r_chunks.bit_length() - 1
            tr_k_init: KExpr = KBinOp(">>", idx_v, KLit(log2_rc, "i32"))
            tr_r8_init: KExpr = KBinOp("&", idx_v, KLit(r_chunks - 1, "i32"))
        else:
            tr_k_init = KBinOp("/", idx_v, KLit(r_chunks, "i32"))
            tr_r8_init = KBinOp("-", idx_v, KBinOp("*", KVar("k_i"), KLit(r_chunks, "i32")))
        if use_fast_unpred:
            unroll_tr = min(8, max(1, (bk * r_chunks) // thr))
            use_col_pred_r = bool(row_div_elems16 or row_div_tile or col_pred_safe)
            if k_div_tile and row_div_tile and row_bound_expr is None:
                fast_c_tr: KExpr = KVar(aligned_guard)
            elif k_div_tile:
                fast_c_tr = KBinOp(
                    "&&", KVar(aligned_guard),
                    KBinOp("<=", KBinOp("+", KVar(row_base_var), KLit(tile_rows, "i32")), row_bnd_e),
                )
            elif row_div_tile and row_bound_expr is None:
                fast_c_tr = KBinOp(
                    "&&", KVar(aligned_guard),
                    KBinOp("<=", KBinOp("+", k0_expr, KLit(bk, "i32")), k_dim_e),
                )
            else:
                fast_c_tr = KBinOp(
                    "&&", KVar(aligned_guard),
                    KBinOp(
                        "&&",
                        KBinOp("<=", KBinOp("+", KVar(row_base_var), KLit(tile_rows, "i32")), row_bnd_e),
                        KBinOp("<=", KBinOp("+", k0_expr, KLit(bk, "i32")), k_dim_e),
                    ),
                )
            fast_lp_tr = KLoop(coop_idx_var, KVar("tid"), KLit(bk * r_chunks, "i32"), KLit(thr, "i32"), [
                KDeclScalar("k_i", "i32", tr_k_init),
                KDeclScalar("r8_i", "i32", tr_r8_init),
                KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("k_i"))),
                KDeclScalar(g_row_var, "i32", KBinOp("+", KVar(row_base_var), KBinOp("<<", KVar("r8_i"), KLit(shift16_c, "i32")))),
                KAsyncCopyG2S(
                    buf_name=buf_name, slot_expr=slot_expr, row_expr=KVar("k_i"), vec_col_expr=KVar("r8_i"),
                    gmem_tensor=tensor_name, gmem_offset_u64=gmem_off_tr,
                    row_valid=KLit(True, "bool"), col_base_expr=KVar(g_row_var), col_bound_expr=row_bnd_e,
                    dtype=tensor_dtype, row_stride_elems=tile_rows, swz_mask=swz_mask_r, aligned_guard=aligned_guard,
                    coop_threads=thr, coop_elems=bk * r_chunks, unpredicated=True,
                ),
            ], unroll=unroll_tr)
            slow_lp_tr = KLoop(coop_idx_var, KVar("tid"), KLit(bk * r_chunks, "i32"), KLit(thr, "i32"), [
                KDeclScalar("k_i", "i32", tr_k_init),
                KDeclScalar("r8_i", "i32", tr_r8_init),
                KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("k_i"))),
                KDeclScalar(g_row_var, "i32", KBinOp("+", KVar(row_base_var), KBinOp("<<", KVar("r8_i"), KLit(shift16_c, "i32")))),
                KAsyncCopyG2S(
                    buf_name=buf_name, slot_expr=slot_expr, row_expr=KVar("k_i"), vec_col_expr=KVar("r8_i"),
                    gmem_tensor=tensor_name, gmem_offset_u64=gmem_off_tr,
                    row_valid=KBinOp("<", KVar("gk"), k_dim_e), col_base_expr=KVar(g_row_var), col_bound_expr=row_bnd_e,
                    dtype=tensor_dtype, row_stride_elems=tile_rows, swz_mask=swz_mask_r, aligned_guard=aligned_guard,
                    coop_threads=thr, coop_elems=bk * r_chunks, unpredicated=False,
                    col_predicated=use_col_pred_r,
                ),
            ])
            return [KIf(fast_c_tr, uniformity="ctaUniform", then_body=[fast_lp_tr], else_body=[slow_lp_tr])]
        return [KLoop(coop_idx_var, KVar("tid"), KLit(bk * r_chunks, "i32"), KLit(thr, "i32"), [
            KDeclScalar("k_i", "i32", tr_k_init),
            KDeclScalar("r8_i", "i32", tr_r8_init),
            KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("k_i"))),
            KDeclScalar(g_row_var, "i32", KBinOp("+", KVar(row_base_var), KBinOp("<<", KVar("r8_i"), KLit(shift16_c, "i32")))),
            KAsyncCopyG2S(
                buf_name, slot_expr, KVar("k_i"), KVar("r8_i"),
                tensor_name, gmem_off_tr,
                KBinOp("<", KVar("gk"), k_dim_e), KVar(g_row_var), row_bnd_e,
                tensor_dtype, tile_rows, swz_mask_r, aligned_guard, thr, bk * r_chunks,
            ),
        ])]

    # Fallback non-trailing contraction axis (`f32` SMEM or non-contiguous row axis):
    is_i8_native = use_native_smem and (tensor_dtype == "i8")
    zero_val = KLit(0, "i32") if is_i8_native else KLit(0.0, "f32")
    gmem_off = _u64_offset_with_k(tensor_shape, pref_k, k_axis, KVar("gk"))
    ld_nt: KExpr = KLoadGmem(tensor_name, gmem_off, dtype=tensor_dtype)
    if not is_i8_native and tensor_dtype in ("i8", "u8"):
        ld_nt = KUnOp("f32", ld_nt)
    smem_idx = KBinOp("+", KBinOp("*", KVar(row_idx_var), KLit(bk, "i32")), KVar("k_i"))
    t_unroll = min(8, max(1, (tile_rows * bk) // thr)) if use_fast_unpred else loop_unroll
    if tile_rows > 0 and (tile_rows & (tile_rows - 1)) == 0:
        log2_tr = tile_rows.bit_length() - 1
        nt_k_init: KExpr = KBinOp(">>", idx_v, KLit(log2_tr, "i32"))
        nt_r_init: KExpr = KBinOp("&", idx_v, KLit(tile_rows - 1, "i32"))
    else:
        nt_k_init = KBinOp("/", idx_v, KLit(tile_rows, "i32"))
        nt_r_init = KBinOp("-", idx_v, KBinOp("*", KVar("k_i"), KLit(tile_rows, "i32")))
    return [KLoop(coop_idx_var, KVar("tid"), KLit(tile_rows * bk, "i32"), KLit(thr, "i32"), [
        KDeclScalar("k_i", "i32", nt_k_init),
        KDeclScalar(row_idx_var, "i32", nt_r_init),
        KDeclScalar(g_row_var, "i32", g_row_init),
        KDeclScalar("gk", "i32", KBinOp("+", k0_expr, KVar("k_i"))),
        KStoreSmem(
            buf_name, slot_expr, smem_idx,
            KSelect(
                KBinOp("&&", row_valid_e, KBinOp("<", KVar("gk"), k_dim_e)),
                ld_nt, zero_val,
            ),
            swizzle=swz, coop_threads=thr, coop_elems=tile_rows * bk, dtype=smem_dtype,
        ),
    ], unroll=t_unroll)]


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
    if (
        isinstance(e, UnaryOp)
        and e.op == "-"
        and isinstance(e.arg, NumLit)
        and math.isfinite(e.arg.value)
        and e.arg.value == int(e.arg.value)
    ):
        iv = -int(e.arg.value)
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
        if p is not None and not p.shape and p.dtype in ("i32", "u32"):
            return True
        return False
    if isinstance(e, (IndexExpr, GatherExpr)):
        p = tp.input_map.get(e.tensor) or tp.state_map.get(e.tensor)
        return p is not None and p.dtype in ("i32", "u32", "i8", "u8", "i4x2", "f4e2m1x2")
    if isinstance(e, SafeIdxExpr):
        return True
    if isinstance(e, RandExpr):
        return e.op == "rand_idx"
    if isinstance(e, PopOpExpr):
        return e.op in ("argmin", "argmax", "rank_of")
    if isinstance(e, UnaryOp):
        if e.op in ("i32", "u32", "popc", "i8", "u8", "unpack_i4_lo", "unpack_i4_hi", "bit_not"):
            return True
        if e.op == "-":
            return _is_int_expr(e.arg, tp, int_vars)
        return False
    if isinstance(e, BitOpExpr):
        if e.op in ("bfe", "bfi", "fshl", "fshr"):
            return True
        if e.op == "warp_lut":
            return _is_int_expr(e.args[0], tp, int_vars)
        return False
    if isinstance(e, BinOp):
        if e.op in ("floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr", "pack_i4x2", "pack_f4e2m1x2"):
            return True
        if e.op in ("+", "-", "*", "max", "min"):
            li = _is_int_expr(e.lhs, tp, int_vars)
            ri = _is_int_expr(e.rhs, tp, int_vars)
            ll = _exact_i32_lit(e.lhs) is not None
            rl = _exact_i32_lit(e.rhs) is not None
            return (li and (ri or rl)) or (ri and ll)
        return False
    if isinstance(e, MaskExpr):
        ti = _is_int_expr(e.true_val, tp, int_vars)
        fi = _is_int_expr(e.false_val, tp, int_vars)
        tl = _exact_i32_lit(e.true_val) is not None
        fl = _exact_i32_lit(e.false_val) is not None
        return (ti and (fi or fl)) or (fi and tl)
    if isinstance(e, LetExpr):
        li = set(int_vars)
        for st in e.stmts:
            if len(st.targets) == 1 and _is_int_expr(st.rhs, tp, li):
                li.add(st.targets[0])
        return _is_int_expr(e.result, tp, li)
    return False


def _collect_prog_int_vars(tp: TypedProgram) -> Set[str]:
    """Collect all loop variables, dims, scalar `i32`/`u32` inputs, and integer `let` names in `tp`."""
    ivs: Set[str] = set(tp.dims) | {p.name for p in tp.program.inputs if not p.shape and p.dtype in ("i32", "u32")}

    def walk(stmts: List[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, (ParStmt, ForStmt)):
                ivs.add(st.var)
                walk(st.body)
            elif isinstance(st, WhileTileStmt):
                if st.iter_var is not None:
                    ivs.add(st.iter_var)
                for cn, ce in st.carry_inits:
                    if _is_int_expr(ce, tp, ivs):
                        ivs.add(cn)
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


def _expr_has_warp_lut(e: Expr) -> bool:
    if isinstance(e, BitOpExpr):
        return e.op == "warp_lut" or any(_expr_has_warp_lut(a) for a in e.args)
    if isinstance(e, UnaryOp):
        return _expr_has_warp_lut(e.arg)
    if isinstance(e, BinOp):
        return _expr_has_warp_lut(e.lhs) or _expr_has_warp_lut(e.rhs)
    if isinstance(e, MaskExpr):
        return _expr_has_warp_lut(e.cond) or _expr_has_warp_lut(e.true_val) or _expr_has_warp_lut(e.false_val)
    if isinstance(e, ClampExpr):
        return _expr_has_warp_lut(e.expr) or _expr_has_warp_lut(e.lo) or _expr_has_warp_lut(e.hi)
    if isinstance(e, LetExpr):
        return any(_expr_has_warp_lut(st.rhs) for st in e.stmts) or _expr_has_warp_lut(e.result)
    if isinstance(e, IndexExpr):
        return any(_expr_has_warp_lut(ix) for ix in e.indices if ix is not None)
    if isinstance(e, GatherExpr):
        return any(_expr_has_warp_lut(ix) for ix in e.indices)
    if isinstance(e, SafeIdxExpr):
        return _expr_has_warp_lut(e.expr)
    if isinstance(e, RandExpr):
        return _expr_has_warp_lut(e.seed) or _expr_has_warp_lut(e.stream) or _expr_has_warp_lut(e.step)
    if isinstance(e, PopOpExpr):
        return e.arg is not None and _expr_has_warp_lut(e.arg)
    if isinstance(e, ContractSp24Expr):
        return _expr_has_warp_lut(e.a_nz) or _expr_has_warp_lut(e.a_meta) or _expr_has_warp_lut(e.b)
    if isinstance(e, BlockScaleExpr):
        return _expr_has_warp_lut(e.expr) or _expr_has_warp_lut(e.scale)
    if isinstance(e, SliceRange):
        return (
            (e.start is not None and _expr_has_warp_lut(e.start))
            or (e.stop is not None and _expr_has_warp_lut(e.stop))
            or (e.step is not None and _expr_has_warp_lut(e.step))
        )
    if isinstance(e, (ContractExpr, OuterExpr)):
        return _expr_has_warp_lut(e.lhs) or _expr_has_warp_lut(e.rhs)
    if isinstance(e, SortExpr):
        return _expr_has_warp_lut(e.expr)
    if isinstance(e, OracleCallExpr):
        return _expr_has_warp_lut(e.arg)
    if isinstance(e, TupleExpr):
        return any(_expr_has_warp_lut(el) for el in e.elems)
    if isinstance(e, (TileFoldExpr, ScanFoldExpr)):
        return (
            _stmts_has_warp_lut(e.body_stmts)
            or _expr_has_warp_lut(e.result)
            or (isinstance(e, ScanFoldExpr) and e.reset_cond is not None and _expr_has_warp_lut(e.reset_cond))
        )
    return False


def _stmts_has_warp_lut(stmts: Sequence[Stmt]) -> bool:
    for st in stmts:
        if isinstance(st, LetStmt) and _expr_has_warp_lut(st.rhs):
            return True
        if isinstance(st, StoreStmt):
            if any(_expr_has_warp_lut(ix) for ix in st.indices) or _expr_has_warp_lut(st.rhs):
                return True
        if isinstance(st, (ParStmt, ForStmt)) and _stmts_has_warp_lut(st.body):
            return True
        if isinstance(st, IfStmt):
            if _expr_has_warp_lut(st.cond) or _stmts_has_warp_lut(st.then_body) or _stmts_has_warp_lut(st.else_body):
                return True
        if isinstance(st, WhileTileStmt):
            if (
                _expr_has_warp_lut(st.cond)
                or any(_expr_has_warp_lut(ce) for _, ce in st.carry_inits)
                or any(_expr_has_warp_lut(ue) for _, ue in st.carry_updates)
                or _stmts_has_warp_lut(st.body)
            ):
                return True
    return False


def _has_nested_par_with_warp_lut(stmts: Sequence[Stmt]) -> bool:
    for st in stmts:
        if isinstance(st, ParStmt):
            if _stmts_has_warp_lut(st.body):
                return True
        elif isinstance(st, ForStmt):
            if _has_nested_par_with_warp_lut(st.body):
                return True
        elif isinstance(st, IfStmt):
            if _has_nested_par_with_warp_lut(st.then_body) or _has_nested_par_with_warp_lut(st.else_body):
                return True
        elif isinstance(st, WhileTileStmt):
            if _has_nested_par_with_warp_lut(st.body):
                return True
    return False


def _make_while_tile_kloop(
    node_id: str,
    kcond: KExpr,
    max_iters: int,
    kbody: List[KStmt],
    *,
    loop_var: Optional[str] = None,
) -> KLoop:
    brk_guard = KIf(
        KUnOp("!", kcond),
        uniformity="laneVarying",
        then_body=[KAssign(KVar("__bean_break"), KLit(1, "i32"))],
    )
    return KLoop(
        var=loop_var if loop_var is not None else f"__wt_{node_id}",
        start=KLit(0, "i32"),
        end=KLit(int(max_iters), "i32"),
        step=KLit(1, "i32"),
        body=[brk_guard] + list(kbody),
    )


def _lower_while_tile_kstmts(
    st: WhileTileStmt,
    tp: TypedProgram,
    vmap: Dict[str, KExpr],
    int_vars: Set[str],
    lower_expr_fn,
    lower_int_expr_fn,
    lower_body_fn,
    *,
    lane_tag: str = "",
) -> List[KStmt]:
    """Lower `WhileTileStmt` (including optional `iter_var` and register-carried `carry_inits`/`carry_updates`)
    purely to scalar registers with zero HBM state traffic."""
    out: List[KStmt] = []
    wt_var = f"__wt_{st.node_id}{lane_tag}"
    inner_vmap = dict(vmap)
    inner_ivs = set(int_vars)
    if st.iter_var is not None:
        inner_vmap[st.iter_var] = KVar(wt_var)
        inner_ivs.add(st.iter_var)

    carry_specs: List[Tuple[str, str, str]] = []
    for cn, ce in st.carry_inits:
        ct = _infer_ml_scalar_dtype(ce, tp, int_vars=int_vars)
        c_kname = f"{cn}{lane_tag}"
        kinit = lower_int_expr_fn(ce, vmap, int_vars) if ct in ("i32", "u32") else lower_expr_fn(ce, vmap, int_vars)
        out.append(KDeclScalar(c_kname, ct, kinit))
        if lane_tag:
            inner_vmap[cn] = KVar(c_kname)
            vmap[cn] = KVar(c_kname)
        if ct in ("i32", "u32"):
            inner_ivs.add(cn)
            int_vars.add(cn)
        carry_specs.append((cn, c_kname, ct))

    kcond = lower_expr_fn(st.cond, inner_vmap, inner_ivs)
    body_vmap = dict(inner_vmap)
    body_ivs = set(inner_ivs)
    kbody = lower_body_fn(st.body, body_vmap, body_ivs)

    if st.carry_updates:
        tmp_names: List[Tuple[str, str]] = []
        for idx_c, ((cn, c_kname, ct), (_, ue)) in enumerate(zip(carry_specs, st.carry_updates)):
            tmp_n = f"_wt_next_{st.node_id}_{idx_c}_{cn}{lane_tag}"
            kupd = (
                lower_int_expr_fn(ue, body_vmap, body_ivs)
                if ct in ("i32", "u32")
                else lower_expr_fn(ue, body_vmap, body_ivs)
            )
            kbody.append(KDeclScalar(tmp_n, ct, kupd))
            tmp_names.append((c_kname, tmp_n))
        for c_kname, tmp_n in tmp_names:
            kbody.append(KAssign(KVar(c_kname), KVar(tmp_n)))

    out.append(_make_while_tile_kloop(st.node_id, kcond, st.max_iters, kbody, loop_var=wt_var))
    return out


def _lower_cpu_warp_lut_par(
    par_var: str,
    par_bound: str,
    stmts: List[Stmt],
    tp: TypedProgram,
    *,
    ns: Optional[_NonScalarEnv] = None,
    local_arr_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
    is_omp: bool = False,
    omp_threads: int = 1,
    write_map_override: Optional[Dict[str, Param]] = None,
    int_vars_init: Optional[Set[str]] = None,
) -> List[KStmt]:
    """Lower an innermost CPU `ParStmt` containing `warp_lut` in 32-lane logical-warp tiles
    with lockstep array evaluation and per-iteration active tracking inside `WhileTileStmt`."""
    write_map = write_map_override if write_map_override is not None else tp.output_map
    cur_ns = ns.copy() if ns is not None else _NonScalarEnv()
    arr_sub = local_arr_subst or {}
    base_ivs = set(int_vars_init) if int_vars_init is not None else _collect_prog_int_vars(tp)
    base_ivs.add(par_var)
    uid = [0]

    def fresh(prefix: str) -> str:
        k = uid[0]
        uid[0] += 1
        return f"{prefix}_{k}"

    wb_var = fresh("_wb")
    wlen_var = fresh("_wlen")
    wl_var = fresh("_wl")
    init_act_arr = fresh("_wlut_act")

    def _extract_warp_luts(
        e: Expr,
        lane_vmap: Dict[str, KExpr],
        lane_ivs: Set[str],
        act_arr: str,
        out_stmts: List[KStmt],
    ) -> Expr:
        if not _expr_has_warp_lut(e):
            return e
        if isinstance(e, BitOpExpr) and e.op == "warp_lut":
            val_e = _extract_warp_luts(e.args[0], lane_vmap, lane_ivs, act_arr, out_stmts)
            lane_e = _extract_warp_luts(e.args[1], lane_vmap, lane_ivs, act_arr, out_stmts)
            is_int_v = _is_int_expr(val_e, tp, lane_ivs)
            vdt = "u32" if is_int_v else "f32"
            v_arr = fresh("_wlut_v")
            o_arr = fresh("_wlut_out")
            src_v = fresh("_wsrc")
            out_stmts.append(KDeclArray(v_arr, vdt, [32]))
            out_stmts.append(KDeclArray(o_arr, vdt, [32]))
            # Pass 1: evaluate `val_e` across all active lanes in the 32-lane logical warp
            kval = (
                _lower_int_expr(val_e, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
                if is_int_v
                else _lower_expr(val_e, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
            )
            out_stmts.append(KLoop(
                var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                body=[KIf(
                    KArrayRef(act_arr, [KVar(wl_var)]),
                    uniformity="laneVarying",
                    then_body=[KAssign(KArrayRef(v_arr, [KVar(wl_var)]), kval)],
                )],
            ))
            # Pass 2: active-mask + tail-checked shuffle from lane `src = lane & 31`
            klane = _lower_int_expr(lane_e, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
            src_ok = KBinOp(
                "&&",
                KBinOp("<", KVar(src_v), KVar(wlen_var)),
                KArrayRef(act_arr, [KVar(src_v)]),
            )
            picked_expr = KSelect(
                src_ok,
                KArrayRef(v_arr, [KVar(src_v)]),
                KArrayRef(v_arr, [KVar(wl_var)]),
            )
            out_stmts.append(KLoop(
                var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                body=[KIf(
                    KArrayRef(act_arr, [KVar(wl_var)]),
                    uniformity="laneVarying",
                    then_body=[
                        KDeclScalar(src_v, "i32", KBinOp("&", klane, KLit(31, "i32"))),
                        KAssign(KArrayRef(o_arr, [KVar(wl_var)]), picked_expr),
                    ],
                )],
            ))
            tmp_sym = fresh("__wl_res")
            lane_vmap[tmp_sym] = KArrayRef(o_arr, [KVar(wl_var)])
            if is_int_v:
                lane_ivs.add(tmp_sym)
            return VarRef(tmp_sym)

        if isinstance(e, UnaryOp):
            return UnaryOp(e.op, _extract_warp_luts(e.arg, lane_vmap, lane_ivs, act_arr, out_stmts))
        if isinstance(e, BinOp):
            return BinOp(
                e.op,
                _extract_warp_luts(e.lhs, lane_vmap, lane_ivs, act_arr, out_stmts),
                _extract_warp_luts(e.rhs, lane_vmap, lane_ivs, act_arr, out_stmts),
            )
        if isinstance(e, BitOpExpr):
            return BitOpExpr(e.op, [_extract_warp_luts(a, lane_vmap, lane_ivs, act_arr, out_stmts) for a in e.args])
        if isinstance(e, MaskExpr):
            return MaskExpr(
                _extract_warp_luts(e.cond, lane_vmap, lane_ivs, act_arr, out_stmts),
                _extract_warp_luts(e.true_val, lane_vmap, lane_ivs, act_arr, out_stmts),
                _extract_warp_luts(e.false_val, lane_vmap, lane_ivs, act_arr, out_stmts),
            )
        if isinstance(e, ClampExpr):
            return ClampExpr(
                _extract_warp_luts(e.expr, lane_vmap, lane_ivs, act_arr, out_stmts),
                _extract_warp_luts(e.lo, lane_vmap, lane_ivs, act_arr, out_stmts),
                _extract_warp_luts(e.hi, lane_vmap, lane_ivs, act_arr, out_stmts),
            )
        if isinstance(e, IndexExpr):
            return IndexExpr(
                e.tensor,
                [None if ix is None else _extract_warp_luts(ix, lane_vmap, lane_ivs, act_arr, out_stmts) for ix in e.indices],
                e.transposed,
            )
        if isinstance(e, GatherExpr):
            return GatherExpr(e.tensor, [_extract_warp_luts(ix, lane_vmap, lane_ivs, act_arr, out_stmts) for ix in e.indices])
        if isinstance(e, SafeIdxExpr):
            return SafeIdxExpr(e.op, _extract_warp_luts(e.expr, lane_vmap, lane_ivs, act_arr, out_stmts), e.bound_dim)
        if isinstance(e, RandExpr):
            return RandExpr(
                e.op,
                _extract_warp_luts(e.seed, lane_vmap, lane_ivs, act_arr, out_stmts),
                _extract_warp_luts(e.stream, lane_vmap, lane_ivs, act_arr, out_stmts),
                _extract_warp_luts(e.step, lane_vmap, lane_ivs, act_arr, out_stmts),
                e.bound_dim,
            )
        if isinstance(e, PopOpExpr):
            return PopOpExpr(
                e.op, e.tensor,
                None if e.arg is None else _extract_warp_luts(e.arg, lane_vmap, lane_ivs, act_arr, out_stmts),
            )
        if isinstance(e, LetExpr):
            l_vmap = dict(lane_vmap)
            l_ivs = set(lane_ivs)
            for lst in e.stmts:
                lrhs = _extract_warp_luts(lst.rhs, l_vmap, l_ivs, act_arr, out_stmts)
                ldt = _infer_ml_scalar_dtype(lrhs, tp, int_vars=l_ivs)
                larr = fresh(f"_wlv_{lst.targets[0]}")
                out_stmts.append(KDeclArray(larr, ldt, [32]))
                klv = (
                    _lower_int_expr(lrhs, tp, l_vmap, {}, False, arr_sub, l_ivs)
                    if ldt in ("i32", "u32")
                    else _lower_expr(lrhs, tp, l_vmap, {}, False, arr_sub, l_ivs)
                )
                out_stmts.append(KLoop(
                    var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                    body=[KIf(KArrayRef(act_arr, [KVar(wl_var)]), uniformity="laneVarying", then_body=[
                        KAssign(KArrayRef(larr, [KVar(wl_var)]), klv)
                    ])],
                ))
                l_vmap[lst.targets[0]] = KArrayRef(larr, [KVar(wl_var)])
                if ldt in ("i32", "u32"):
                    l_ivs.add(lst.targets[0])
            res_e = _extract_warp_luts(e.result, l_vmap, l_ivs, act_arr, out_stmts)
            rdt = _infer_ml_scalar_dtype(res_e, tp, int_vars=l_ivs)
            rarr = fresh("_wle_res")
            out_stmts.append(KDeclArray(rarr, rdt, [32]))
            krv = (
                _lower_int_expr(res_e, tp, l_vmap, {}, False, arr_sub, l_ivs)
                if rdt in ("i32", "u32")
                else _lower_expr(res_e, tp, l_vmap, {}, False, arr_sub, l_ivs)
            )
            out_stmts.append(KLoop(
                var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                body=[KIf(KArrayRef(act_arr, [KVar(wl_var)]), uniformity="laneVarying", then_body=[
                    KAssign(KArrayRef(rarr, [KVar(wl_var)]), krv)
                ])],
            ))
            rsym = fresh("__wle_sym")
            lane_vmap[rsym] = KArrayRef(rarr, [KVar(wl_var)])
            if rdt in ("i32", "u32"):
                lane_ivs.add(rsym)
            return VarRef(rsym)
        return e

    def _lower_warp_stmts(
        sts: List[Stmt],
        lane_vmap: Dict[str, KExpr],
        lane_ivs: Set[str],
        act_arr: str,
        st_ns: _NonScalarEnv,
    ) -> List[KStmt]:
        out: List[KStmt] = []
        for st in sts:
            if isinstance(st, LetStmt):
                if _bind_nonscalar_let(st.targets[0], st.rhs, tp, st_ns):
                    continue
                rhs_res = _resolve_nonscalar_expr(st.rhs, tp, st_ns)
                rhs_ex = _extract_warp_luts(rhs_res, lane_vmap, lane_ivs, act_arr, out)
                dt = _infer_ml_scalar_dtype(rhs_ex, tp, int_vars=lane_ivs)
                arr_nm = fresh(f"_wv_{st.targets[0]}")
                out.append(KDeclArray(arr_nm, dt, [32]))
                krhs = (
                    _lower_int_expr(rhs_ex, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
                    if dt in ("i32", "u32")
                    else _lower_expr(rhs_ex, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
                )
                out.append(KLoop(
                    var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                    body=[KIf(
                        KArrayRef(act_arr, [KVar(wl_var)]),
                        uniformity="laneVarying",
                        then_body=[KAssign(KArrayRef(arr_nm, [KVar(wl_var)]), krhs)],
                    )],
                ))
                lane_vmap[st.targets[0]] = KArrayRef(arr_nm, [KVar(wl_var)])
                if dt in ("i32", "u32"):
                    lane_ivs.add(st.targets[0])
            elif isinstance(st, StoreStmt):
                op = write_map[st.target]
                idx_exs = [
                    _extract_warp_luts(_resolve_nonscalar_expr(ix, tp, st_ns), lane_vmap, lane_ivs, act_arr, out)
                    for ix in st.indices
                ]
                rhs_ex = _extract_warp_luts(_resolve_nonscalar_expr(st.rhs, tp, st_ns), lane_vmap, lane_ivs, act_arr, out)
                kidxs = [_lower_index_expr(ix, tp, lane_vmap, {}, False, arr_sub, lane_ivs) for ix in idx_exs]
                kval = (
                    _lower_int_expr(rhs_ex, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
                    if op.dtype in ("i32", "u32") and (_is_int_expr(rhs_ex, tp, lane_ivs) or _exact_i32_lit(rhs_ex) is not None)
                    else _lower_expr(rhs_ex, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
                )
                out.append(KLoop(
                    var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                    body=[KIf(
                        KArrayRef(act_arr, [KVar(wl_var)]),
                        uniformity="laneVarying",
                        then_body=[KStoreGmem(
                            tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=kval, dtype=op.dtype, is_atomic=st.is_atomic,
                            ownership=OutputOwnership("row_1d_threads", 32, 1, 1, 32, st.is_atomic),
                        )],
                    )],
                ))
            elif isinstance(st, IfStmt):
                cond_ex = _extract_warp_luts(_resolve_nonscalar_expr(st.cond, tp, st_ns), lane_vmap, lane_ivs, act_arr, out)
                kcond = _lower_expr(cond_ex, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
                t_act = fresh("_wact_t")
                e_act = fresh("_wact_e")
                c_tmp = fresh("_wc")
                out.append(KDeclArray(t_act, "bool", [32]))
                if st.else_body:
                    out.append(KDeclArray(e_act, "bool", [32]))
                split_body: List[KStmt] = [
                    KDeclScalar(c_tmp, "bool", KBinOp("&&", KArrayRef(act_arr, [KVar(wl_var)]), kcond)),
                    KAssign(KArrayRef(t_act, [KVar(wl_var)]), KVar(c_tmp)),
                ]
                if st.else_body:
                    split_body.append(KAssign(
                        KArrayRef(e_act, [KVar(wl_var)]),
                        KBinOp("&&", KArrayRef(act_arr, [KVar(wl_var)]), KUnOp("!", KVar(c_tmp))),
                    ))
                out.append(KLoop(var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"), body=split_body))
                out.extend(_lower_warp_stmts(st.then_body, dict(lane_vmap), set(lane_ivs), t_act, st_ns.copy()))
                if st.else_body:
                    out.extend(_lower_warp_stmts(st.else_body, dict(lane_vmap), set(lane_ivs), e_act, st_ns.copy()))
            elif isinstance(st, ForStmt):
                b_expr: KExpr = KLit(int(st.bound), "i32") if st.bound.isdigit() else KVar(st.bound)
                f_vmap = dict(lane_vmap)
                f_ivs = set(lane_ivs) | {st.var}
                f_body = _lower_warp_stmts(st.body, f_vmap, f_ivs, act_arr, st_ns.copy())
                out.append(KLoop(var=st.var, start=KLit(0, "i32"), end=b_expr, step=KLit(1, "i32"), body=f_body))
            elif isinstance(st, WhileTileStmt):
                # 1. Initialize carry arrays across active lanes before loop (surviving after loop!)
                carry_arrs: List[Tuple[str, str, str]] = []
                for cn, ce in st.carry_inits:
                    ce_ex = _extract_warp_luts(_resolve_nonscalar_expr(ce, tp, st_ns), lane_vmap, lane_ivs, act_arr, out)
                    ct = _infer_ml_scalar_dtype(ce_ex, tp, int_vars=lane_ivs)
                    carr = fresh(f"_wcarry_{cn}")
                    out.append(KDeclArray(carr, ct, [32]))
                    kinit = (
                        _lower_int_expr(ce_ex, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
                        if ct in ("i32", "u32")
                        else _lower_expr(ce_ex, tp, lane_vmap, {}, False, arr_sub, lane_ivs)
                    )
                    out.append(KLoop(
                        var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                        body=[KIf(KArrayRef(act_arr, [KVar(wl_var)]), uniformity="laneVarying", then_body=[
                            KAssign(KArrayRef(carr, [KVar(wl_var)]), kinit)
                        ])],
                    ))
                    lane_vmap[cn] = KArrayRef(carr, [KVar(wl_var)])
                    if ct in ("i32", "u32"):
                        lane_ivs.add(cn)
                    carry_arrs.append((cn, carr, ct))

                # 2. Initialize monotonic per-lane active mask `_wt_act[32]`
                wt_act = fresh("_wlut_wt_act")
                out.append(KDeclArray(wt_act, "bool", [32]))
                out.append(KLoop(
                    var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                    body=[KAssign(KArrayRef(wt_act, [KVar(wl_var)]), KArrayRef(act_arr, [KVar(wl_var)]))],
                ))

                wt_var = fresh(f"__wt_{st.node_id}")
                w_vmap = dict(lane_vmap)
                w_ivs = set(lane_ivs)
                if st.iter_var is not None:
                    w_vmap[st.iter_var] = KVar(wt_var)
                    w_ivs.add(st.iter_var)

                loop_body: List[KStmt] = []
                cond_ex = _extract_warp_luts(_resolve_nonscalar_expr(st.cond, tp, st_ns), w_vmap, w_ivs, wt_act, loop_body)
                kcond = _lower_expr(cond_ex, tp, w_vmap, {}, False, arr_sub, w_ivs)
                any_v = fresh("_wt_any")
                loop_body.append(KDeclScalar(any_v, "bool", KLit(False, "bool")))
                loop_body.append(KLoop(
                    var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                    body=[KIf(
                        KArrayRef(wt_act, [KVar(wl_var)]),
                        uniformity="laneVarying",
                        then_body=[KIf(
                            kcond,
                            uniformity="laneVarying",
                            then_body=[KAssign(KVar(any_v), KLit(True, "bool"))],
                            else_body=[KAssign(KArrayRef(wt_act, [KVar(wl_var)]), KLit(False, "bool"))],
                        )],
                    )],
                ))
                loop_body.append(KIf(
                    KUnOp("!", KVar(any_v)),
                    uniformity="ctaUniform",
                    then_body=[KAssign(KVar("__bean_break"), KLit(1, "i32"))],
                ))
                loop_body.extend(_lower_warp_stmts(st.body, w_vmap, w_ivs, wt_act, st_ns.copy()))
                if st.carry_updates:
                    nxt_arrs: List[Tuple[str, str]] = []
                    for (cn, carr, ct), (_, ue) in zip(carry_arrs, st.carry_updates):
                        ue_ex = _extract_warp_luts(_resolve_nonscalar_expr(ue, tp, st_ns), w_vmap, w_ivs, wt_act, loop_body)
                        narr = fresh(f"_wnxt_{cn}")
                        loop_body.append(KDeclArray(narr, ct, [32]))
                        kupd = (
                            _lower_int_expr(ue_ex, tp, w_vmap, {}, False, arr_sub, w_ivs)
                            if ct in ("i32", "u32")
                            else _lower_expr(ue_ex, tp, w_vmap, {}, False, arr_sub, w_ivs)
                        )
                        loop_body.append(KLoop(
                            var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                            body=[KIf(KArrayRef(wt_act, [KVar(wl_var)]), uniformity="laneVarying", then_body=[
                                KAssign(KArrayRef(narr, [KVar(wl_var)]), kupd)
                            ])],
                        ))
                        nxt_arrs.append((carr, narr))
                    copy_body = [
                        KAssign(KArrayRef(carr, [KVar(wl_var)]), KArrayRef(narr, [KVar(wl_var)]))
                        for carr, narr in nxt_arrs
                    ]
                    loop_body.append(KLoop(
                        var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
                        body=[KIf(KArrayRef(wt_act, [KVar(wl_var)]), uniformity="laneVarying", then_body=copy_body)],
                    ))
                out.append(KLoop(
                    var=wt_var, start=KLit(0, "i32"), end=KLit(int(st.max_iters), "i32"),
                    step=KLit(1, "i32"), body=loop_body,
                ))
            else:
                raise BeanCompileError(f"CPU warp_lut lowering unsupported stmt {type(st).__name__}")
        return out

    bound_k: KExpr = KLit(int(par_bound), "i32") if par_bound.isdigit() else KVar(par_bound)
    rem_k = KBinOp("-", bound_k, KVar(wb_var))
    wlen_init = KSelect(KBinOp("<", rem_k, KLit(32, "i32")), rem_k, KLit(32, "i32"))
    tile_body: List[KStmt] = [
        KDeclScalar(wlen_var, "i32", wlen_init),
        KDeclArray(init_act_arr, "bool", [32]),
        KLoop(
            var=wl_var, start=KLit(0, "i32"), end=KVar(wlen_var), step=KLit(1, "i32"),
            body=[KAssign(KArrayRef(init_act_arr, [KVar(wl_var)]), KLit(True, "bool"))],
        ),
    ]
    init_vmap: Dict[str, KExpr] = {par_var: KBinOp("+", KVar(wb_var), KVar(wl_var))}
    tile_body.extend(_lower_warp_stmts(stmts, init_vmap, base_ivs, init_act_arr, cur_ns))
    return [KLoop(
        var=wb_var, start=KLit(0, "i32"), end=bound_k, step=KLit(32, "i32"),
        body=tile_body, is_omp=is_omp, omp_threads=omp_threads,
    )]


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
    ivs = int_vars if int_vars is not None else _collect_prog_int_vars(tp)
    iv = _exact_i32_lit(e)
    if iv is not None:
        return KLit(iv, "i32")
    if isinstance(e, UnaryOp) and e.op == "i32":
        inner_iv = _exact_i32_lit(e.arg)
        if inner_iv is not None:
            return KLit(inner_iv, "i32")
        if _is_int_expr(e.arg, tp, ivs):
            return _lower_int_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        return KUnOp("i32", _lower_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs))
    if isinstance(e, UnaryOp) and e.op == "-":
        if _is_int_expr(e.arg, tp, ivs) or _exact_i32_lit(e.arg) is not None:
            return KUnOp("-", _lower_int_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs))
        return _lower_expr(e, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
    if isinstance(e, BinOp) and e.op in ("floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr"):
        return KBinOp(
            e.op,
            _lower_int_expr(e.lhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs),
            _lower_int_expr(e.rhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs),
        )
    if isinstance(e, BinOp) and e.op in ("+", "-", "*", "max", "min"):
        l_ok = _is_int_expr(e.lhs, tp, ivs) or _exact_i32_lit(e.lhs) is not None
        r_ok = _is_int_expr(e.rhs, tp, ivs) or _exact_i32_lit(e.rhs) is not None
        if l_ok and r_ok:
            return KBinOp(
                e.op,
                _lower_int_expr(e.lhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs),
                _lower_int_expr(e.rhs, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs),
            )
    if isinstance(e, MaskExpr):
        c = _lower_expr(e.cond, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        tv = _lower_int_expr(e.true_val, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        fv = _lower_int_expr(e.false_val, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        return KSelect(c, tv, fv)
    if isinstance(e, LetExpr):
        return _lower_let_expr(e, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs, force_int=True)
    return _lower_expr(e, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)


def _lower_let_expr(
    e: LetExpr,
    tp: TypedProgram,
    var_subst: Dict[str, KExpr],
    contract_subst: Dict[str, KExpr],
    fast_math: bool,
    vec_load_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]],
    ivs: Set[str],
    *,
    force_int: bool = False,
) -> KLetExpr:
    """Lower branch-local `LetExpr` to a lazy `KLetExpr` preserving exact branch locality."""
    li = set(ivs)
    lb: Set[str] = set()
    lsubst = dict(var_subst)
    kstmts: List[KStmt] = []
    for st in e.stmts:
        nm = st.targets[0]
        dt = _infer_ml_scalar_dtype(st.rhs, tp, li, lb)
        if dt == "i32":
            krhs = _lower_int_expr(st.rhs, tp, lsubst, contract_subst, fast_math, vec_load_subst, li)
            li.add(nm)
        else:
            krhs = _lower_expr(st.rhs, tp, lsubst, contract_subst, fast_math, vec_load_subst, li)
            if dt == "bool":
                lb.add(nm)
        kstmts.append(KDeclScalar(nm, dt, krhs))
        lsubst[nm] = KVar(nm)
    if force_int:
        kres = _lower_int_expr(e.result, tp, lsubst, contract_subst, fast_math, vec_load_subst, li)
        return KLetExpr(kstmts, kres, "i32")
    res_dt = _infer_ml_scalar_dtype(e.result, tp, li, lb)
    if res_dt == "i32":
        kres = _lower_int_expr(e.result, tp, lsubst, contract_subst, fast_math, vec_load_subst, li)
    else:
        kres = _lower_expr(e.result, tp, lsubst, contract_subst, fast_math, vec_load_subst, li)
    return KLetExpr(kstmts, kres, res_dt)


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
    if isinstance(e, (ContractExpr, ContractSp24Expr)):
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
        param = tp.input_map.get(e.tensor) or tp.state_map.get(e.tensor)
        if param is None:
            raise BeanCompileError(f"Unknown or unlowered tensor/vector reference {e.tensor!r} in lowering")
        if any(ix is None for ix in e.indices):
            raise BeanCompileError(
                f"Unlowered vector slice {e.tensor}[...] cannot be used directly as a scalar expression"
            )
        kidxs = [
            _lower_index_expr(ix, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            for ix in e.indices if ix is not None
        ]
        if len(kidxs) != len(param.shape):
            raise BeanCompileError(
                f"Index rank mismatch lowering {e.tensor!r}: expected {len(param.shape)} indices, got {len(kidxs)}"
            )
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
        if e.op == "i32":
            iv = _exact_i32_lit(e.arg)
            if iv is not None:
                # Preserve legacy v1 algorithmic `OP_CAST_CONST(1)` (`i32(rf[a])` with small float lit)
                # for `validateAlgBytecode` ↔ `validateAlgKIR` parity; all ML kernels, v2 `const_i`
                # (`int` NumLit), and any literal outside exact FP32 range (> 2^24) emit exact `KLit(i32)`!
                is_legacy_small_float_cast = (
                    tp.program.is_algorithmic
                    and isinstance(e.arg, NumLit)
                    and isinstance(e.arg.value, float)
                    and abs(iv) <= 16777216
                )
                if not is_legacy_small_float_cast:
                    return KLit(iv, "i32")
            if _is_int_expr(e.arg, tp, ivs):
                return _lower_int_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            arg = _lower_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KUnOp("i32", arg)
        if e.op == "bit_not":
            arg = _lower_int_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KUnOp("bit_not", arg)
        if e.op == "u32":
            arg = (
                _lower_int_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
                if (_is_int_expr(e.arg, tp, ivs) or _exact_i32_lit(e.arg) is not None)
                else _lower_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            )
            return KUnOp("u32", arg)
        if e.op == "popc":
            arg = (
                _lower_int_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
                if (_is_int_expr(e.arg, tp, ivs) or _exact_i32_lit(e.arg) is not None)
                else _lower_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            )
            return KUnOp("popc", arg)
        arg = _lower_expr(e.arg, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        if e.op in ("lift_lse", "stop_grad"):
            return arg
        ptag = "exact"
        if fast_math and e.op in ("exp", "rsqrt"):
            ptag = f"fast_{e.op}"
        elif e.op in ("f16", "bf16"):
            ptag = f"cast_{e.op}"
        return KUnOp(e.op, arg, precision_tag=ptag)
    if isinstance(e, BitOpExpr):
        if e.op == "bfe":
            kx = _lower_int_expr(e.args[0], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            kp = _lower_int_expr(e.args[1], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            kw = _lower_int_expr(e.args[2], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KBinOp("bfe_u32", kx, KBinOp("__args", kp, kw))
        if e.op == "bfi":
            kd = _lower_int_expr(e.args[0], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            ks = _lower_int_expr(e.args[1], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            kp = _lower_int_expr(e.args[2], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            kw = _lower_int_expr(e.args[3], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KBinOp("bfi_u32", KBinOp("__args", kd, ks), KBinOp("__args", kp, kw))
        if e.op in ("fshl", "fshr"):
            khi = _lower_int_expr(e.args[0], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            klo = _lower_int_expr(e.args[1], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            ksh = _lower_int_expr(e.args[2], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KBinOp(f"{e.op}_u32", KBinOp("__args", khi, klo), ksh)
        if e.op == "warp_lut":
            klane = _lower_int_expr(e.args[1], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            if _is_int_expr(e.args[0], tp, ivs):
                kval = _lower_int_expr(e.args[0], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
                return KBinOp("warp_lut_u32", kval, klane)
            kval = _lower_expr(e.args[0], tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KBinOp("warp_lut_f32", kval, klane)
        raise BeanCompileError(f"Unsupported BitOpExpr in lowering: {e.op!r}")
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
        c = _lower_expr(e.cond, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        if _is_int_expr(e, tp, ivs):
            tv = _lower_int_expr(e.true_val, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            fv = _lower_int_expr(e.false_val, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
            return KSelect(c, tv, fv)
        tv = _lower_expr(e.true_val, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        fv = _lower_expr(e.false_val, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs)
        return KSelect(c, tv, fv)
    if isinstance(e, LetExpr):
        return _lower_let_expr(e, tp, var_subst, contract_subst, fast_math, vec_load_subst, ivs, force_int=False)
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


def _tensor_dtype(tname: str, tp: TypedProgram) -> str:
    if tname in tp.input_map:
        return tp.input_map[tname].dtype
    return tp.output_map[tname].dtype


def _can_vec_width(tp: TypedProgram, accesses: List[Tuple[str, Tuple[str, ...]]], vec_w: int) -> bool:
    if vec_w not in (2, 4, 8, 16) or not accesses:
        return False
    dts = [_tensor_dtype(tname, tp) for tname, _ in accesses]
    _vec_1b = ("f8e4m3", "f8e5m2", "i8", "u8")
    if any(dt not in ("f32", "bf16", "f16") and dt not in _vec_1b for dt in dts):
        return False
    if vec_w == 2:
        return all(dt in ("f32", "bf16", "f16") for dt in dts)
    if vec_w == 8:
        # 128-bit uint4 = 8 x 16-bit (bf16/f16) or 64-bit uint2 = 8 x 8-bit
        return all(dt in ("bf16", "f16") or dt in _vec_1b for dt in dts)
    if vec_w == 16:
        # 128-bit uint4 = 16 x 8-bit (1-byte low-prec only)
        return all(dt in _vec_1b for dt in dts)
    return True


def _build_vec_align_cond(
    tp: TypedProgram,
    accesses: List[Tuple[str, Tuple[str, ...]]],
    row_expr: KExpr,
    col_bound: str,
    vec_w: int,
    check_bound: bool = True,
) -> KExpr:
    """Build per-element-size alignment guard `((ptr + base * elem_bytes) & (vec_w * elem_bytes - 1)) == 0`."""
    _vec_1b = ("f8e4m3", "f8e5m2", "i8", "u8")
    by_eb: Dict[int, KExpr] = {}
    for tname, keys in accesses:
        dt = _tensor_dtype(tname, tp)
        eb = 4 if dt == "f32" else (1 if dt in _vec_1b else 2)
        if len(keys) == 1:
            base_off: KExpr = KLit(0, "u64")
        else:
            base_off = KBinOp("*", row_expr, KVar(f"(u64){col_bound}"))
        ptr_expr = KBinOp("+", KVar(f"(u64){tname}"), KBinOp("*", base_off, KLit(eb, "u64")))
        by_eb[eb] = ptr_expr if eb not in by_eb else KBinOp("|", by_eb[eb], ptr_expr)
    cond: Optional[KExpr] = (
        KBinOp("==", KBinOp("&", KVar(col_bound), KLit(vec_w - 1, "i32")), KLit(0, "i32"))
        if check_bound else None
    )
    for eb, ptr_or in sorted(by_eb.items()):
        align_mask = vec_w * eb - 1
        al_i = KBinOp("==", KBinOp("&", ptr_or, KLit(align_mask, "u64")), KLit(0, "u64"))
        cond = al_i if cond is None else KBinOp("&&", al_i, cond)
    return cond if cond is not None else KLit(True, "bool")


def _collect_contiguous_accesses(e: Expr, row_var: str, col_var: str, tp: TypedProgram) -> Optional[List[Tuple[str, Tuple[str, ...]]]]:
    """Return list of contiguous f32/bf16/f16 tensor accesses indexed by `col_var` in last dim, or None if non-vectorizable."""
    acc: List[Tuple[str, Tuple[str, ...]]] = []

    def visit(x: Expr) -> bool:
        if isinstance(x, NumLit):
            return True
        if isinstance(x, VarRef):
            # Disallow direct scalar use of `col_var` outside tensor indices (keeps Lean CanonMLExpr exact)
            return x.name != col_var
        if isinstance(x, IndexExpr):
            if x.tensor not in tp.input_map:
                return False
            param = tp.input_map[x.tensor]
            if param.dtype not in ("f32", "bf16", "f16"):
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
            res = _collect_contiguous_accesses(st.rhs, row_var, col_var, tp)
            if res is None:
                return None
            for item in res:
                if item not in in_acc:
                    in_acc.append(item)
            if st.is_atomic:
                # Atomic stores remain scalar per lane (`atomicAdd(&dW[vidx*w + l], ...)`) while inputs/non-atomic outputs vectorize!
                keys = tuple(_idx_key(ix) for ix in st.indices)
                if not ((len(keys) == 1 and keys[0] == col_var) or (len(keys) == 2 and keys[0] == row_var and keys[1] == col_var)):
                    return None
                continue
            op = tp.output_map[st.target]
            if op.dtype not in ("f32", "bf16", "f16"):
                return None
            keys = tuple(_idx_key(ix) for ix in st.indices)
            if not ((len(keys) == 1 and keys[0] == col_var) or (len(keys) == 2 and keys[0] == row_var and keys[1] == col_var)):
                return None
            if (st.target, keys) not in out_acc:
                out_acc.append((st.target, keys))
        else:
            return None
    return (in_acc, out_acc)


def _tensor_row_base_u64(tensor: str, keys: Tuple[str, ...], row_var: str, col_dim: str) -> KExpr:
    if len(keys) == 1:
        return KLit(0, "u64")
    return KBinOp("*", KVar(f"(u64){row_var}"), KVar(f"(u64){col_dim}"))


def _collect_contiguous_accesses_nd(
    e: Expr, outer_vars: Set[str], col_var: str, tp: TypedProgram
) -> Optional[List[Tuple[str, Tuple[str, ...]]]]:
    """N-D generalisation of `_collect_contiguous_accesses` allowing arbitrary `outer_vars` in prefix indices."""
    acc: List[Tuple[str, Tuple[str, ...]]] = []

    def visit(x: Expr) -> bool:
        if isinstance(x, NumLit):
            return True
        if isinstance(x, VarRef):
            return x.name != col_var
        if isinstance(x, IndexExpr):
            if x.tensor not in tp.input_map:
                return False
            param = tp.input_map[x.tensor]
            if param.dtype not in ("f32", "bf16", "f16"):
                return False
            keys = tuple(_idx_key(ix) for ix in x.indices)
            if not keys or keys[-1] != col_var:
                return False
            if all(k in outer_vars for k in keys[:-1]):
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


def _collect_stmts_contiguous_accesses_nd(
    stmts: List[Stmt], outer_vars: Set[str], col_var: str, tp: TypedProgram
) -> Optional[Tuple[List[Tuple[str, Tuple[str, ...]]], List[Tuple[str, Tuple[str, ...]]]]]:
    in_acc: List[Tuple[str, Tuple[str, ...]]] = []
    out_acc: List[Tuple[str, Tuple[str, ...]]] = []
    for st in stmts:
        if isinstance(st, LetStmt):
            res = _collect_contiguous_accesses_nd(st.rhs, outer_vars, col_var, tp)
            if res is None:
                return None
            for item in res:
                if item not in in_acc:
                    in_acc.append(item)
        elif isinstance(st, StoreStmt):
            res = _collect_contiguous_accesses_nd(st.rhs, outer_vars, col_var, tp)
            if res is None:
                return None
            for item in res:
                if item not in in_acc:
                    in_acc.append(item)
            keys = tuple(_idx_key(ix) for ix in st.indices)
            if not keys or keys[-1] != col_var or not all(k in outer_vars for k in keys[:-1]):
                return None
            if st.is_atomic:
                continue
            op = tp.output_map[st.target]
            if op.dtype not in ("f32", "bf16", "f16"):
                return None
            if (st.target, keys) not in out_acc:
                out_acc.append((st.target, keys))
        else:
            return None
    return (in_acc, out_acc)


def _build_vec_align_cond_nd(
    tp: TypedProgram,
    accesses: List[Tuple[str, Tuple[str, ...]]],
    col_bound: str,
    vec_w: int,
) -> KExpr:
    """CTA-uniform alignment guard valid for EVERY row in an N-D tensor:
    checks `(col_bound & (vec_w - 1)) == 0` and `(ptr & (vec_w * elem_bytes - 1)) == 0`."""
    _vec_1b = ("f8e4m3", "f8e5m2", "i8", "u8")
    by_eb: Dict[int, KExpr] = {}
    for tname, _ in accesses:
        dt = _tensor_dtype(tname, tp)
        eb = 4 if dt == "f32" else (1 if dt in _vec_1b else 2)
        ptr_expr: KExpr = KVar(f"(u64){tname}")
        by_eb[eb] = ptr_expr if eb not in by_eb else KBinOp("|", by_eb[eb], ptr_expr)
    cond: KExpr = KBinOp("==", KBinOp("&", KVar(col_bound), KLit(vec_w - 1, "i32")), KLit(0, "i32"))
    for eb, ptr_or in sorted(by_eb.items()):
        align_mask = vec_w * eb - 1
        al_i = KBinOp("==", KBinOp("&", ptr_or, KLit(align_mask, "u64")), KLit(0, "u64"))
        cond = KBinOp("&&", al_i, cond)
    return cond


def _tensor_row_base_u64_nd(tensor: str, keys: Tuple[str, ...], tp: TypedProgram) -> KExpr:
    if len(keys) <= 1:
        return KLit(0, "u64")
    param = tp.input_map.get(tensor) or tp.output_map[tensor]
    return _u64_offset(param.shape, [KVar(k) for k in keys[:-1]] + [KLit(0, "i32")])


def _collect_output_ast_exprs(tp: TypedProgram) -> List[Tuple[str, Any]]:
    """Collect (output_name, Expr) pairs directly from the parsed AST for Lean expression binding."""
    out: List[Tuple[str, Any]] = []
    let_env: Dict[str, Any] = {}

    def subst_ast(e: Expr, env: Dict[str, Any]) -> Any:
        if isinstance(e, VarRef) and e.name in env:
            return env[e.name]
        if isinstance(e, UnaryOp):
            return UnaryOp(e.op, subst_ast(e.arg, env))
        if isinstance(e, BitOpExpr):
            return BitOpExpr(e.op, [subst_ast(a, env) for a in e.args])
        if isinstance(e, BinOp):
            return BinOp(e.op, subst_ast(e.lhs, env), subst_ast(e.rhs, env))
        if isinstance(e, MaskExpr):
            return MaskExpr(subst_ast(e.cond, env), subst_ast(e.true_val, env), subst_ast(e.false_val, env))
        if isinstance(e, LetExpr):
            lenv = dict(env)
            new_sts: List[LetStmt] = []
            for st in e.stmts:
                new_sts.append(LetStmt(list(st.targets), subst_ast(st.rhs, lenv)))
                for t in st.targets:
                    lenv.pop(t, None)
            return LetExpr(new_sts, subst_ast(e.result, lenv))
        if isinstance(e, TupleExpr):
            return TupleExpr([subst_ast(x, env) for x in e.elems])
        return e

    def walk(stmts: List[Stmt], env: Dict[str, Any]) -> None:
        cur = dict(env)
        for st in stmts:
            if isinstance(st, (ParStmt, ForStmt, WhileTileStmt)):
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
    if isinstance(st, (ParStmt, ForStmt, WhileTileStmt)):
        for s in st.body:
            out.update(_collect_atomic_outputs(s))
    elif isinstance(st, IfStmt):
        for s in st.then_body:
            out.update(_collect_atomic_outputs(s))
        for s in st.else_body:
            out.update(_collect_atomic_outputs(s))
    elif isinstance(st, StoreStmt) and st.is_atomic:
        out.add(st.target)
    return sorted(out)


def _infer_ml_scalar_dtype(
    e: Expr,
    tp: TypedProgram,
    int_vars: Optional[Set[str]] = None,
    bool_vars: Optional[Set[str]] = None,
) -> str:
    """Infer C/CUDA scalar dtype (`i32` | `bool` | `f32`) for a `LetStmt` RHS in ML kernels."""
    ivs = int_vars if int_vars is not None else _collect_prog_int_vars(tp)
    bvs = bool_vars if bool_vars is not None else set()
    if isinstance(e, SafeIdxExpr):
        return "i32"
    if isinstance(e, RandExpr):
        return "i32" if e.op == "rand_idx" else "f32"
    if isinstance(e, PopOpExpr):
        return "i32" if e.op in ("argmin", "argmax", "rank_of") else "f32"
    if isinstance(e, UnaryOp):
        if e.op in ("!", "isfinite", "isnan", "isinf"):
            return "bool"
        if e.op == "u32":
            return "u32"
        if e.op in ("i32", "popc", "bit_not"):
            return "i32"
        if e.op == "-" and _is_int_expr(e.arg, tp, ivs):
            return "i32"
        return "f32"
    if isinstance(e, BitOpExpr):
        if e.op in ("bfe", "bfi", "fshl", "fshr"):
            return "u32"
        if e.op == "warp_lut":
            return "u32" if _is_int_expr(e.args[0], tp, ivs) else "f32"
        return "i32"
    if isinstance(e, BinOp):
        if e.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"):
            return "bool"
        if e.op in ("floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr"):
            return "i32"
        if e.op in ("+", "-", "*", "max", "min") and _is_int_expr(e.lhs, tp, ivs) and _is_int_expr(e.rhs, tp, ivs):
            return "i32"
        return "f32"
    if isinstance(e, MaskExpr):
        if _is_int_expr(e, tp, ivs):
            return "i32"
        return "f32"
    if isinstance(e, LetExpr):
        li = set(ivs)
        lb = set(bvs)
        for st in e.stmts:
            dt = _infer_ml_scalar_dtype(st.rhs, tp, li, lb)
            if dt == "i32":
                li.add(st.targets[0])
            elif dt == "bool":
                lb.add(st.targets[0])
        return _infer_ml_scalar_dtype(e.result, tp, li, lb)
    if isinstance(e, VarRef):
        if e.name in bvs:
            return "bool"
        p = tp.input_map.get(e.name)
        if p is not None and not p.shape and p.dtype == "u32":
            return "u32"
        if e.name in ivs:
            return "i32"
        if p is not None and not p.shape and p.dtype == "i32":
            return "i32"
        return "f32"
    if isinstance(e, (IndexExpr, GatherExpr)):
        p = tp.input_map.get(e.tensor) or tp.state_map.get(e.tensor)
        if p is not None and p.dtype == "u32":
            return "u32"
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


def _expr_has_slice_or_vec(e: Expr) -> bool:
    if isinstance(e, IndexExpr):
        return any(ix is None for ix in e.indices)
    if isinstance(e, (OuterExpr, SortExpr, PermuteExpr, TileFoldExpr, ScanFoldExpr)):
        return True
    if isinstance(e, BinOp):
        return _expr_has_slice_or_vec(e.lhs) or _expr_has_slice_or_vec(e.rhs)
    if isinstance(e, UnaryOp):
        return _expr_has_slice_or_vec(e.arg)
    if isinstance(e, MaskExpr):
        return _expr_has_slice_or_vec(e.cond) or _expr_has_slice_or_vec(e.true_val) or _expr_has_slice_or_vec(e.false_val)
    if isinstance(e, ClampExpr):
        return _expr_has_slice_or_vec(e.expr) or _expr_has_slice_or_vec(e.lo) or _expr_has_slice_or_vec(e.hi)
    if isinstance(e, LetExpr):
        return any(_expr_has_slice_or_vec(s.rhs) for s in e.stmts) or _expr_has_slice_or_vec(e.result)
    if isinstance(e, TupleExpr):
        return any(_expr_has_slice_or_vec(el) for el in e.elems)
    return False


def _unwrap_leaf_pars(p0: ParStmt) -> Optional[List[ParStmt]]:
    """If `p0` is a chain of nested `par` loops (allowing pure scalar `LetStmt`s between `par` levels
    when the inner `par` contains a `ContractExpr`) ending in a leaf body (no nested `par`/`tile_fold`),
    return the chain with any intervening scalar `LetStmt`s prepended onto a shallow copy of the leaf `ParStmt`."""
    chain = [p0]
    lifted_lets: List[LetStmt] = []
    cur = p0
    while True:
        if len(cur.body) == 1 and isinstance(cur.body[0], ParStmt):
            cur = cur.body[0]
            chain.append(cur)
            continue
        if (
            len(cur.body) >= 2
            and isinstance(cur.body[-1], ParStmt)
            and bool(find_contracts_in_stmt(cur.body[-1]))
            and all(
                isinstance(s, LetStmt)
                and len(s.targets) == 1
                and not _expr_has_slice_or_vec(s.rhs)
                for s in cur.body[:-1]
            )
        ):
            nxt_p = cur.body[-1]
            cand_names = {s.targets[0] for s in cur.body[:-1] if isinstance(s, LetStmt)}
            # Only lift intervening `let`s when they don't mix with `nxt_p.var` inside a single
            # contract operand (e.g. keep non-separable MoE `W[e, n, :]` on Pattern-1 row-block!).
            mixed_with_inner = False
            for c_ex in find_contracts_in_stmt(nxt_p):
                for side_ex in (c_ex.lhs, c_ex.rhs):
                    fvs = _free_vars_expr(side_ex)
                    if (fvs & cand_names) and (nxt_p.var in fvs):
                        mixed_with_inner = True
                        break
                if mixed_with_inner:
                    break
            if not mixed_with_inner:
                for s in cur.body[:-1]:
                    assert isinstance(s, LetStmt)
                    lifted_lets.append(s)
                cur = nxt_p
                chain.append(cur)
                continue
        break
    def _has_nested_par_or_fold(stmts_chk: Sequence[Stmt]) -> bool:
        for st in stmts_chk:
            if isinstance(st, ParStmt) or (isinstance(st, LetStmt) and isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr))):
                return True
            if isinstance(st, IfStmt) and (_has_nested_par_or_fold(st.then_body) or _has_nested_par_or_fold(st.else_body)):
                return True
            if isinstance(st, WhileTileStmt) and _has_nested_par_or_fold(st.body):
                return True
        return False

    if _has_nested_par_or_fold(cur.body):
        return None
    if lifted_lets:
        leaf_copy = ParStmt(node_id=cur.node_id, var=cur.var, bound=cur.bound, body=lifted_lets + list(cur.body))
        chain[-1] = leaf_copy
    return chain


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


def _collect_bound_var_names_expr(e: Expr, out: Set[str]) -> None:
    if isinstance(e, LetExpr):
        for st in e.stmts:
            out.update(st.targets)
            _collect_bound_var_names_expr(st.rhs, out)
        _collect_bound_var_names_expr(e.result, out)
    elif isinstance(e, UnaryOp):
        _collect_bound_var_names_expr(e.arg, out)
    elif isinstance(e, BitOpExpr):
        for a in e.args:
            _collect_bound_var_names_expr(a, out)
    elif isinstance(e, BinOp):
        _collect_bound_var_names_expr(e.lhs, out)
        _collect_bound_var_names_expr(e.rhs, out)
    elif isinstance(e, MaskExpr):
        _collect_bound_var_names_expr(e.cond, out)
        _collect_bound_var_names_expr(e.true_val, out)
        _collect_bound_var_names_expr(e.false_val, out)
    elif isinstance(e, ClampExpr):
        _collect_bound_var_names_expr(e.expr, out)
        _collect_bound_var_names_expr(e.lo, out)
        _collect_bound_var_names_expr(e.hi, out)
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            _collect_bound_var_names_expr(el, out)


def _collect_bound_var_names(stmts: Sequence[Stmt], out: Set[str]) -> None:
    for st in stmts:
        if isinstance(st, LetStmt):
            out.update(st.targets)
            if isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                out.add(st.rhs.var)
                _collect_bound_var_names(st.rhs.body_stmts, out)
                _collect_bound_var_names_expr(st.rhs.result, out)
            else:
                _collect_bound_var_names_expr(st.rhs, out)
        elif isinstance(st, StoreStmt):
            for ix in st.indices:
                _collect_bound_var_names_expr(ix, out)
            _collect_bound_var_names_expr(st.rhs, out)
        elif isinstance(st, (ParStmt, ForStmt)):
            out.add(st.var)
            _collect_bound_var_names(st.body, out)
        elif isinstance(st, WhileTileStmt):
            if st.iter_var is not None:
                out.add(st.iter_var)
            for cn, ce in st.carry_inits:
                out.add(cn)
                _collect_bound_var_names_expr(ce, out)
            _collect_bound_var_names_expr(st.cond, out)
            _collect_bound_var_names(st.body, out)
            for _, ue in st.carry_updates:
                _collect_bound_var_names_expr(ue, out)
        elif isinstance(st, IfStmt):
            _collect_bound_var_names_expr(st.cond, out)
            _collect_bound_var_names(st.then_body, out)
            _collect_bound_var_names(st.else_body, out)


def _rename_expr_vars(e: Expr, rmap: Dict[str, str]) -> Expr:
    if isinstance(e, VarRef):
        return VarRef(rmap.get(e.name, e.name))
    if isinstance(e, (NumLit, AbsentExpr)):
        return e
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _rename_expr_vars(e.arg, rmap))
    if isinstance(e, BitOpExpr):
        return BitOpExpr(e.op, [_rename_expr_vars(a, rmap) for a in e.args])
    if isinstance(e, BinOp):
        return BinOp(e.op, _rename_expr_vars(e.lhs, rmap), _rename_expr_vars(e.rhs, rmap))
    if isinstance(e, MaskExpr):
        return MaskExpr(_rename_expr_vars(e.cond, rmap), _rename_expr_vars(e.true_val, rmap), _rename_expr_vars(e.false_val, rmap))
    if isinstance(e, LetExpr):
        new_sts = [LetStmt([rmap.get(t, t) for t in st.targets], _rename_expr_vars(st.rhs, rmap)) for st in e.stmts]
        return LetExpr(new_sts, _rename_expr_vars(e.result, rmap))
    if isinstance(e, ClampExpr):
        return ClampExpr(_rename_expr_vars(e.expr, rmap), _rename_expr_vars(e.lo, rmap), _rename_expr_vars(e.hi, rmap))
    if isinstance(e, IndexExpr):
        return IndexExpr(
            rmap.get(e.tensor, e.tensor),
            [None if ix is None else _rename_expr_vars(ix, rmap) for ix in e.indices],
            transposed=e.transposed,
        )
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
        elif isinstance(st, WhileTileStmt):
            out.append(WhileTileStmt(
                st.node_id,
                _rename_expr_vars(st.cond, rmap),
                st.max_iters,
                _rename_stmts_vars(st.body, rmap),
                iter_var=None if st.iter_var is None else rmap.get(st.iter_var, st.iter_var),
                carry_inits=[(rmap.get(cn, cn), _rename_expr_vars(ce, rmap)) for cn, ce in st.carry_inits],
                carry_updates=[(rmap.get(un, un), _rename_expr_vars(ue, rmap)) for un, ue in st.carry_updates],
            ))
        else:
            out.append(st)
    return out


def _expr_has_shadow(e: Expr, seen: Set[str]) -> bool:
    if isinstance(e, LetExpr):
        lseen = set(seen)
        for st in e.stmts:
            if _expr_has_shadow(st.rhs, lseen):
                return True
            for t in st.targets:
                if t in lseen:
                    return True
                lseen.add(t)
        return _expr_has_shadow(e.result, lseen)
    if isinstance(e, UnaryOp):
        return _expr_has_shadow(e.arg, seen)
    if isinstance(e, BitOpExpr):
        return any(_expr_has_shadow(a, seen) for a in e.args)
    if isinstance(e, BinOp):
        return _expr_has_shadow(e.lhs, seen) or _expr_has_shadow(e.rhs, seen)
    if isinstance(e, MaskExpr):
        return _expr_has_shadow(e.cond, seen) or _expr_has_shadow(e.true_val, seen) or _expr_has_shadow(e.false_val, seen)
    if isinstance(e, ClampExpr):
        return _expr_has_shadow(e.expr, seen) or _expr_has_shadow(e.lo, seen) or _expr_has_shadow(e.hi, seen)
    if isinstance(e, TupleExpr):
        return any(_expr_has_shadow(el, seen) for el in e.elems)
    return False


def _has_any_shadow(stmts: Sequence[Stmt], outer_visible: Optional[Set[str]] = None) -> bool:
    seen: Set[str] = set(outer_visible or ())
    for st in stmts:
        if isinstance(st, LetStmt):
            if _expr_has_shadow(st.rhs, seen):
                return True
            for t in st.targets:
                if t in seen:
                    return True
                seen.add(t)
            if isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                if _has_any_shadow(st.rhs.body_stmts, seen | {st.rhs.var}) or _expr_has_shadow(st.rhs.result, seen | {st.rhs.var}):
                    return True
        elif isinstance(st, StoreStmt):
            if any(_expr_has_shadow(ix, seen) for ix in st.indices) or _expr_has_shadow(st.rhs, seen):
                return True
        elif isinstance(st, (ParStmt, ForStmt)):
            if st.var in seen or _has_any_shadow(st.body, seen | {st.var}):
                return True
        elif isinstance(st, IfStmt):
            if _expr_has_shadow(st.cond, seen) or _has_any_shadow(st.then_body, seen) or _has_any_shadow(st.else_body, seen):
                return True
        elif isinstance(st, WhileTileStmt):
            wseen = set(seen)
            if st.iter_var is not None:
                if st.iter_var in wseen:
                    return True
                wseen.add(st.iter_var)
            for cn, ce in st.carry_inits:
                if _expr_has_shadow(ce, seen) or cn in wseen:
                    return True
                wseen.add(cn)
                seen.add(cn)
            if (
                _expr_has_shadow(st.cond, wseen)
                or _has_any_shadow(st.body, wseen)
                or any(_expr_has_shadow(ue, wseen) for _, ue in st.carry_updates)
            ):
                return True
    return False


def _uniquify_expr_shadows(e: Expr, cur_map: Dict[str, str], taken: Set[str], vis: Set[str]) -> Expr:
    if isinstance(e, LetExpr):
        lmap = dict(cur_map)
        lvis = set(vis)
        new_sts: List[LetStmt] = []
        for st in e.stmts:
            new_rhs = _uniquify_expr_shadows(st.rhs, lmap, taken, lvis)
            new_tgts: List[str] = []
            for t in st.targets:
                if t in lvis:
                    cand = f"{t}_s1"
                    k = 2
                    while cand in taken:
                        cand = f"{t}_s{k}"
                        k += 1
                    taken.add(cand)
                    lmap[t] = cand
                    lvis.add(cand)
                    new_tgts.append(cand)
                else:
                    lvis.add(t)
                    new_tgts.append(t)
            new_sts.append(LetStmt(new_tgts, new_rhs))
        return LetExpr(new_sts, _uniquify_expr_shadows(e.result, lmap, taken, lvis))
    if isinstance(e, VarRef):
        return VarRef(cur_map.get(e.name, e.name))
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _uniquify_expr_shadows(e.arg, cur_map, taken, vis))
    if isinstance(e, BitOpExpr):
        return BitOpExpr(e.op, [_uniquify_expr_shadows(a, cur_map, taken, vis) for a in e.args])
    if isinstance(e, BinOp):
        return BinOp(e.op, _uniquify_expr_shadows(e.lhs, cur_map, taken, vis), _uniquify_expr_shadows(e.rhs, cur_map, taken, vis))
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _uniquify_expr_shadows(e.cond, cur_map, taken, vis),
            _uniquify_expr_shadows(e.true_val, cur_map, taken, vis),
            _uniquify_expr_shadows(e.false_val, cur_map, taken, vis),
        )
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _uniquify_expr_shadows(e.expr, cur_map, taken, vis),
            _uniquify_expr_shadows(e.lo, cur_map, taken, vis),
            _uniquify_expr_shadows(e.hi, cur_map, taken, vis),
        )
    if isinstance(e, TupleExpr):
        return TupleExpr([_uniquify_expr_shadows(el, cur_map, taken, vis) for el in e.elems])
    return _rename_expr_vars(e, cur_map)


def _uniquify_scope_shadows(
    stmts: Sequence[Stmt],
    rmap: Dict[str, str],
    taken: Set[str],
    visible: Optional[Set[str]] = None,
) -> List[Stmt]:
    """Alpha-rename same-scope AND nested-scope shadowed `LetStmt` targets so C++/CUDA
    never emits duplicate declarations or C++ self-shadowing UB (`float v = v - 5.0f;`)."""
    cur_map = dict(rmap)
    vis: Set[str] = set(visible or ())
    out: List[Stmt] = []
    for st in stmts:
        if isinstance(st, LetStmt):
            new_rhs = _uniquify_expr_shadows(st.rhs, cur_map, taken, vis)
            new_tgts: List[str] = []
            for t in st.targets:
                if t in vis:
                    cand = f"{t}_s1"
                    k = 2
                    while cand in taken:
                        cand = f"{t}_s{k}"
                        k += 1
                    taken.add(cand)
                    cur_map[t] = cand
                    vis.add(cand)
                    new_tgts.append(cand)
                else:
                    vis.add(t)
                    new_tgts.append(t)
            out.append(LetStmt(new_tgts, new_rhs))
        elif isinstance(st, StoreStmt):
            out.append(StoreStmt(
                st.node_id, st.target,
                [_uniquify_expr_shadows(ix, cur_map, taken, vis) for ix in st.indices],
                _uniquify_expr_shadows(st.rhs, cur_map, taken, vis),
                is_atomic=st.is_atomic,
            ))
        elif isinstance(st, ParStmt):
            nv = cur_map.get(st.var, st.var)
            out.append(ParStmt(st.node_id, nv, st.bound, _uniquify_scope_shadows(st.body, cur_map, taken, vis | {nv})))
        elif isinstance(st, ForStmt):
            nv = cur_map.get(st.var, st.var)
            out.append(ForStmt(st.node_id, nv, st.bound, _uniquify_scope_shadows(st.body, cur_map, taken, vis | {nv})))
        elif isinstance(st, IfStmt):
            out.append(IfStmt(
                st.node_id,
                _uniquify_expr_shadows(st.cond, cur_map, taken, vis),
                _uniquify_scope_shadows(st.then_body, cur_map, taken, vis),
                _uniquify_scope_shadows(st.else_body, cur_map, taken, vis),
            ))
        elif isinstance(st, WhileTileStmt):
            new_inits_u: List[Tuple[str, Expr]] = []
            wmap = dict(cur_map)
            wvis = set(vis)
            new_iv: Optional[str] = None
            if st.iter_var is not None:
                if st.iter_var in wvis:
                    cand = f"{st.iter_var}_s1"
                    k = 2
                    while cand in taken:
                        cand = f"{st.iter_var}_s{k}"
                        k += 1
                    taken.add(cand)
                    wmap[st.iter_var] = cand
                    wvis.add(cand)
                    new_iv = cand
                else:
                    wvis.add(st.iter_var)
                    new_iv = st.iter_var
            new_cnames_u: List[str] = []
            for cn, ce in st.carry_inits:
                nce = _uniquify_expr_shadows(ce, cur_map, taken, vis)
                if cn in wvis:
                    cand = f"{cn}_s1"
                    k = 2
                    while cand in taken:
                        cand = f"{cn}_s{k}"
                        k += 1
                    taken.add(cand)
                    cur_map[cn] = cand
                    wmap[cn] = cand
                    vis.add(cand)
                    wvis.add(cand)
                    new_cnames_u.append(cand)
                    new_inits_u.append((cand, nce))
                else:
                    vis.add(cn)
                    wvis.add(cn)
                    new_cnames_u.append(cn)
                    new_inits_u.append((cn, nce))
            new_cond_u = _uniquify_expr_shadows(st.cond, wmap, taken, wvis)
            new_body_u = _uniquify_scope_shadows(st.body, wmap, taken, wvis)
            new_upds_u = [
                (ncn, _uniquify_expr_shadows(ue, wmap, taken, wvis))
                for (_, ue), ncn in zip(st.carry_updates, new_cnames_u)
            ]
            out.append(WhileTileStmt(
                st.node_id, new_cond_u, st.max_iters, new_body_u,
                iter_var=new_iv, carry_inits=new_inits_u, carry_updates=new_upds_u,
            ))
        else:
            out.append(st)
    return out


def _sanitize_reserved_user_vars(tp: TypedProgram) -> TypedProgram:
    """Alpha-rename ONLY user-bound variables that collide with internal lowered C++/CUDA loop names
    or shadow an earlier declaration in the same or an enclosing lexical scope.
    Programs with no collisions/shadows are returned untouched (zero overhead, identical IR)."""
    prog = tp.program
    used: Set[str] = {p.name for p in prog.all_params()} | set(tp.dims)
    bound: Set[str] = set()
    _collect_bound_var_names(prog.body, bound)
    colliding = sorted(bound & _RESERVED_LOWER_NAMES)
    has_shadow = _has_any_shadow(prog.body, used)
    if not colliding and not has_shadow:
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
    new_body = _rename_stmts_vars(prog.body, rmap) if rmap else list(prog.body)
    if has_shadow:
        new_body = _uniquify_scope_shadows(new_body, {}, all_taken, used)
    from bean_ast import BeanProgram
    from bean_typecheck import typecheck_program
    new_prog = BeanProgram(
        name=prog.name,
        inputs=list(prog.inputs),
        outputs=list(prog.outputs),
        body=new_body,
        states=list(prog.states),
        oracles=list(prog.oracles),
    )
    return typecheck_program(new_prog)


# ============================================================================
# Symbolic Pointwise Resolver for Vector Slices, Vector Ops, Outer & Permute
# ============================================================================

class _NonScalarEnv:
    """Tracks local non-scalar bindings (`vec`, `mat`, `view`) for exact elementwise lowering."""

    def __init__(
        self,
        vecs: Optional[Dict[str, Expr]] = None,
        mats: Optional[Dict[str, Tuple[Expr, Expr]]] = None,
        views: Optional[Dict[str, Tuple[str, List[int]]]] = None,
    ) -> None:
        self.vecs: Dict[str, Expr] = dict(vecs or {})
        self.mats: Dict[str, Tuple[Expr, Expr]] = dict(mats or {})
        self.views: Dict[str, Tuple[str, List[int]]] = dict(views or {})

    def copy(self) -> "_NonScalarEnv":
        return _NonScalarEnv(self.vecs, self.mats, self.views)

    def is_empty(self) -> bool:
        return not (self.vecs or self.mats or self.views)


def _is_1d_float_tensor_param(name: str, tp: TypedProgram) -> bool:
    p = tp.input_map.get(name) or tp.state_map.get(name)
    return p is not None and len(p.shape) == 1 and p.dtype in ("f32", "f16", "bf16")


def _nonscalar_kind(e: Expr, tp: TypedProgram, ns: _NonScalarEnv) -> Optional[str]:
    """Classify non-scalar expressions: `'vec' | 'mat' | 'view' | 'unsupported' | None`."""
    if isinstance(e, (SortExpr, ScanFoldExpr)):
        return "unsupported"
    if isinstance(e, OuterExpr):
        return "mat"
    if isinstance(e, PermuteExpr):
        return "view"
    if isinstance(e, IndexExpr):
        if e.indices and e.indices[-1] is None:
            return "vec"
        return None
    if isinstance(e, VarRef):
        if e.name in ns.vecs or _is_1d_float_tensor_param(e.name, tp):
            return "vec"
        if e.name in ns.mats:
            return "mat"
        if e.name in ns.views:
            return "view"
        return None
    if isinstance(e, UnaryOp):
        return "vec" if _nonscalar_kind(e.arg, tp, ns) == "vec" else None
    if isinstance(e, ClampExpr):
        return "vec" if _nonscalar_kind(e.expr, tp, ns) == "vec" else None
    if isinstance(e, BinOp):
        if _nonscalar_kind(e.lhs, tp, ns) == "vec" or _nonscalar_kind(e.rhs, tp, ns) == "vec":
            return "vec"
        return None
    if isinstance(e, MaskExpr):
        if _nonscalar_kind(e.true_val, tp, ns) == "vec" or _nonscalar_kind(e.false_val, tp, ns) == "vec":
            return "vec"
        return None
    if isinstance(e, LetExpr):
        lns = ns.copy()
        for st in e.stmts:
            k = _nonscalar_kind(st.rhs, tp, lns)
            if k == "vec":
                lns.vecs[st.targets[0]] = st.rhs
            elif k == "unsupported":
                return "unsupported"
        return _nonscalar_kind(e.result, tp, lns)
    return None


def _bind_nonscalar_let(name: str, rhs: Expr, tp: TypedProgram, ns: _NonScalarEnv) -> bool:
    """If `rhs` is a `vec`/`mat`/`view` expression, bind it in `ns` and return True.
    Raises `BeanCompileError` for unsupported non-scalar constructs (`SortExpr`/`ScanFoldExpr`)."""
    kind = _nonscalar_kind(rhs, tp, ns)
    if kind is None:
        return False
    if kind == "unsupported":
        raise BeanCompileError(f"Unsupported non-scalar expression {type(rhs).__name__} in native lowering")
    if kind == "vec":
        ns.vecs[name] = rhs
        return True
    if kind == "mat":
        assert isinstance(rhs, OuterExpr)
        ns.mats[name] = (rhs.lhs, rhs.rhs)
        return True
    if kind == "view":
        assert isinstance(rhs, PermuteExpr)
        ns.views[name] = (rhs.tensor, list(rhs.perm))
        return True
    return False


def _eval_vec_at(ve: Expr, ix: Expr, tp: TypedProgram, ns: _NonScalarEnv, depth: int = 0) -> Expr:
    """Symbolically index a `vec` expression `ve` at scalar index `ix` (preserving lazy `mask`)."""
    if depth > 64:
        raise BeanCompileError("Vector expression expansion depth exceeded limit (64)")
    if isinstance(ve, VarRef):
        if ve.name in ns.vecs:
            return _eval_vec_at(ns.vecs[ve.name], ix, tp, ns, depth + 1)
        if _is_1d_float_tensor_param(ve.name, tp):
            return IndexExpr(ve.name, [ix])
        return ve
    if isinstance(ve, IndexExpr):
        if ve.indices and ve.indices[-1] is None:
            if ve.tensor in ns.vecs:
                return _eval_vec_at(ns.vecs[ve.tensor], ix, tp, ns, depth + 1)
            if ve.tensor in ns.views:
                base_tn, perm = ns.views[ve.tensor]
                pref = [_resolve_nonscalar_expr(x, tp, ns, depth + 1) for x in ve.indices[:-1] if x is not None]
                p_idxs = pref + [ix]
                orig: List[Optional[Expr]] = [None] * len(perm)
                for k_a, ax in enumerate(perm):
                    orig[ax] = p_idxs[k_a]
                return IndexExpr(base_tn, orig)
            pref = [_resolve_nonscalar_expr(x, tp, ns, depth + 1) for x in ve.indices[:-1] if x is not None]
            return IndexExpr(ve.tensor, pref + [ix])
        return _resolve_nonscalar_expr(ve, tp, ns, depth + 1)
    if isinstance(ve, UnaryOp):
        if _nonscalar_kind(ve.arg, tp, ns) == "vec":
            return UnaryOp(ve.op, _eval_vec_at(ve.arg, ix, tp, ns, depth + 1))
        return _resolve_nonscalar_expr(ve, tp, ns, depth + 1)
    if isinstance(ve, ClampExpr):
        if _nonscalar_kind(ve.expr, tp, ns) == "vec":
            return ClampExpr(
                _eval_vec_at(ve.expr, ix, tp, ns, depth + 1),
                _resolve_nonscalar_expr(ve.lo, tp, ns, depth + 1),
                _resolve_nonscalar_expr(ve.hi, tp, ns, depth + 1),
            )
        return _resolve_nonscalar_expr(ve, tp, ns, depth + 1)
    if isinstance(ve, BinOp):
        lv = _nonscalar_kind(ve.lhs, tp, ns) == "vec"
        rv = _nonscalar_kind(ve.rhs, tp, ns) == "vec"
        if lv or rv:
            l_el = _eval_vec_at(ve.lhs, ix, tp, ns, depth + 1) if lv else _resolve_nonscalar_expr(ve.lhs, tp, ns, depth + 1)
            r_el = _eval_vec_at(ve.rhs, ix, tp, ns, depth + 1) if rv else _resolve_nonscalar_expr(ve.rhs, tp, ns, depth + 1)
            return BinOp(ve.op, l_el, r_el)
        return _resolve_nonscalar_expr(ve, tp, ns, depth + 1)
    if isinstance(ve, MaskExpr):
        tv_is_v = _nonscalar_kind(ve.true_val, tp, ns) == "vec"
        fv_is_v = _nonscalar_kind(ve.false_val, tp, ns) == "vec"
        if tv_is_v or fv_is_v:
            c_el = _resolve_nonscalar_expr(ve.cond, tp, ns, depth + 1)
            t_el = _eval_vec_at(ve.true_val, ix, tp, ns, depth + 1) if tv_is_v else _resolve_nonscalar_expr(ve.true_val, tp, ns, depth + 1)
            f_el = _eval_vec_at(ve.false_val, ix, tp, ns, depth + 1) if fv_is_v else _resolve_nonscalar_expr(ve.false_val, tp, ns, depth + 1)
            return MaskExpr(c_el, t_el, f_el)
        return _resolve_nonscalar_expr(ve, tp, ns, depth + 1)
    if isinstance(ve, LetExpr):
        lns = ns.copy()
        scalar_sts: List[LetStmt] = []
        for st in ve.stmts:
            if _nonscalar_kind(st.rhs, tp, lns) == "vec":
                lns.vecs[st.targets[0]] = st.rhs
            else:
                scalar_sts.append(LetStmt(list(st.targets), _resolve_nonscalar_expr(st.rhs, tp, lns, depth + 1)))
        res_el = _eval_vec_at(ve.result, ix, tp, lns, depth + 1)
        return LetExpr(scalar_sts, res_el) if scalar_sts else res_el
    return _resolve_nonscalar_expr(ve, tp, ns, depth + 1)


def _expr_contains_let_expr(e: Expr) -> bool:
    if isinstance(e, LetExpr):
        return True
    if isinstance(e, UnaryOp):
        return _expr_contains_let_expr(e.arg)
    if isinstance(e, BinOp):
        return _expr_contains_let_expr(e.lhs) or _expr_contains_let_expr(e.rhs)
    if isinstance(e, MaskExpr):
        return _expr_contains_let_expr(e.cond) or _expr_contains_let_expr(e.true_val) or _expr_contains_let_expr(e.false_val)
    if isinstance(e, ClampExpr):
        return _expr_contains_let_expr(e.expr) or _expr_contains_let_expr(e.lo) or _expr_contains_let_expr(e.hi)
    if isinstance(e, TupleExpr):
        return any(_expr_contains_let_expr(el) for el in e.elems)
    return False


def _resolve_nonscalar_expr(e: Expr, tp: TypedProgram, ns: _NonScalarEnv, depth: int = 0) -> Expr:
    """Resolve all `vec`/`mat`/`view` indexing and raw oracle slice aliases inside scalar `e`."""
    if ns.is_empty() and not _expr_contains_let_expr(e):
        return e
    if depth > 64:
        raise BeanCompileError("Non-scalar expression resolution depth exceeded limit (64)")
    if isinstance(e, OracleCallExpr) and isinstance(e.arg, VarRef) and e.arg.name in ns.vecs:
        tgt = ns.vecs[e.arg.name]
        while isinstance(tgt, VarRef) and tgt.name in ns.vecs:
            tgt = ns.vecs[tgt.name]
        if isinstance(tgt, IndexExpr) and tgt.indices and tgt.indices[-1] is None:
            pref = [_resolve_nonscalar_expr(x, tp, ns, depth + 1) for x in tgt.indices[:-1] if x is not None]
            return OracleCallExpr(e.oracle, IndexExpr(tgt.tensor, pref + [None]))
        return e
    if isinstance(e, IndexExpr):
        if e.tensor in ns.vecs and len(e.indices) == 1 and e.indices[0] is not None:
            ix = _resolve_nonscalar_expr(e.indices[0], tp, ns, depth + 1)
            return _eval_vec_at(ns.vecs[e.tensor], ix, tp, ns, depth + 1)
        if e.tensor in ns.mats and len(e.indices) == 2 and e.indices[0] is not None and e.indices[1] is not None:
            u_e, v_e = ns.mats[e.tensor]
            i0 = _resolve_nonscalar_expr(e.indices[0], tp, ns, depth + 1)
            i1 = _resolve_nonscalar_expr(e.indices[1], tp, ns, depth + 1)
            return BinOp("*", _eval_vec_at(u_e, i0, tp, ns, depth + 1), _eval_vec_at(v_e, i1, tp, ns, depth + 1))
        if e.tensor in ns.views and not any(ix is None for ix in e.indices):
            base_tn, perm = ns.views[e.tensor]
            p_idxs = [_resolve_nonscalar_expr(ix, tp, ns, depth + 1) for ix in e.indices if ix is not None]
            orig: List[Optional[Expr]] = [None] * len(perm)
            for k_a, ax in enumerate(perm):
                orig[ax] = p_idxs[k_a]
            return IndexExpr(base_tn, orig)
        return IndexExpr(
            e.tensor,
            [None if ix is None else _resolve_nonscalar_expr(ix, tp, ns, depth + 1) for ix in e.indices],
            transposed=e.transposed,
        )
    if isinstance(e, GatherExpr):
        return GatherExpr(e.tensor, [_resolve_nonscalar_expr(ix, tp, ns, depth + 1) for ix in e.indices])
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _resolve_nonscalar_expr(e.arg, tp, ns, depth + 1))
    if isinstance(e, BinOp):
        return BinOp(
            e.op,
            _resolve_nonscalar_expr(e.lhs, tp, ns, depth + 1),
            _resolve_nonscalar_expr(e.rhs, tp, ns, depth + 1),
        )
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _resolve_nonscalar_expr(e.cond, tp, ns, depth + 1),
            _resolve_nonscalar_expr(e.true_val, tp, ns, depth + 1),
            _resolve_nonscalar_expr(e.false_val, tp, ns, depth + 1),
        )
    if isinstance(e, LetExpr):
        lns = ns.copy()
        new_sts: List[LetStmt] = []
        for st in e.stmts:
            if _bind_nonscalar_let(st.targets[0], st.rhs, tp, lns):
                continue
            new_sts.append(LetStmt(list(st.targets), _resolve_nonscalar_expr(st.rhs, tp, lns, depth + 1)))
        res_r = _resolve_nonscalar_expr(e.result, tp, lns, depth + 1)
        return LetExpr(new_sts, res_r) if new_sts else res_r
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _resolve_nonscalar_expr(e.expr, tp, ns, depth + 1),
            _resolve_nonscalar_expr(e.lo, tp, ns, depth + 1),
            _resolve_nonscalar_expr(e.hi, tp, ns, depth + 1),
        )
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _resolve_nonscalar_expr(e.expr, tp, ns, depth + 1), e.bound_dim)
    if isinstance(e, RandExpr):
        return RandExpr(
            e.op,
            _resolve_nonscalar_expr(e.seed, tp, ns, depth + 1),
            _resolve_nonscalar_expr(e.stream, tp, ns, depth + 1),
            _resolve_nonscalar_expr(e.step, tp, ns, depth + 1),
            e.bound_dim,
        )
    if isinstance(e, PopOpExpr):
        return PopOpExpr(
            e.op, e.tensor,
            None if e.arg is None else _resolve_nonscalar_expr(e.arg, tp, ns, depth + 1),
        )
    if isinstance(e, TupleExpr):
        return TupleExpr([_resolve_nonscalar_expr(el, tp, ns, depth + 1) for el in e.elems])
    if isinstance(e, ContractExpr):
        return ContractExpr(
            e.node_id,
            _resolve_nonscalar_expr(e.lhs, tp, ns, depth + 1),  # type: ignore[arg-type]
            _resolve_nonscalar_expr(e.rhs, tp, ns, depth + 1),  # type: ignore[arg-type]
        )
    return e


def _compute_km_envelope_smem_bytes(km: KernelModule) -> int:
    """Compute exact aligned SMEM byte footprint (both dynamic & static KDeclSmem)."""
    cur = 0
    max_b = 0
    def _walk(stmts: List[KStmt]) -> None:
        nonlocal cur, max_b
        for st in stmts:
            if isinstance(st, KDeclSmem):
                eb = 1 if st.dtype in ("f8e4m3", "f8e5m2", "i8", "u8", "i4x2", "f4e2m1x2") else (
                    2 if st.dtype in ("bf16", "f16") else 4
                )
                slab_b = st.stages * st.elems_per_stage * eb
                if getattr(st, "alias_offset_zero", False):
                    max_b = max(max_b, slab_b)
                else:
                    cur = ((cur + 127) & ~127) + slab_b
                    max_b = max(max_b, cur)
            elif isinstance(st, KLoop):
                _walk(st.body)
            elif isinstance(st, KIf):
                _walk(st.then_body)
                _walk(st.else_body)
    _walk(km.body)
    return max(int(km.launch.dynamic_smem_bytes), ((max_b + 127) & ~127) if max_b > 0 else 0)


def _mega_envelope_sched_candidates(sched: Dict[str, Any], envelope: Any) -> List[Dict[str, Any]]:
    """Generate candidate schedule adaptations enforcing `envelope.block_threads` uniformly."""
    bt = int(envelope.block_threads)
    warps = max(1, bt // 32)
    base = dict(sched)
    for k in list(base.keys()):
        if k.endswith(".threads") or k.endswith(".block_size"):
            base[k] = bt

    cands: List[Dict[str, Any]] = [base]

    # Candidate 2: adapt multi-warp TC-MMA / Pattern-4 warp counts to exactly `warps`
    # For 256-thread (8-warp) CTAs, prefer 4x2 warps (better register pressure on 128x128 tiles!)
    tc_cand = dict(base)
    wm = 1
    wn = warps
    wm_order = (4, 2, 1, 8) if warps == 8 else (2, 4, 1, 8)
    for cand_wm in wm_order:
        if warps % cand_wm == 0:
            wm = cand_wm
            wn = warps // cand_wm
            break
    for k in list(tc_cand.keys()):
        if k.endswith(".warps_m"):
            tc_cand[k] = wm
        elif k.endswith(".warps_n"):
            tc_cand[k] = wn
        elif k.endswith(".tile_q"):
            tc_cand[k] = min(128, max(16, warps * 16))
        elif k.endswith(".tile_m") and tc_cand.get(k.replace(".tile_m", ".mma_mode")) == "tc_mma":
            tc_cand[k] = max(int(tc_cand[k]), wm * 16)
        elif k.endswith(".tile_n") and tc_cand.get(k.replace(".tile_n", ".mma_mode")) == "tc_mma":
            tc_cand[k] = max(int(tc_cand[k]), wn * 16)
    cands.append(tc_cand)

    # Candidate 3: FMA 2D tile geometry matching `tile_m * tile_n == block_threads`
    fma_cand = dict(base)
    tm_f, tn_f = 16, max(1, bt // 16)
    if bt == 64:
        tm_f, tn_f = 8, 8
    elif bt == 128:
        tm_f, tn_f = 16, 8
    elif bt == 256:
        tm_f, tn_f = 16, 16
    elif bt == 512:
        tm_f, tn_f = 32, 16
    for k in list(fma_cand.keys()):
        if k.endswith(".mma_mode"):
            fma_cand[k] = "fma"
        elif k.endswith(".tile_m"):
            fma_cand[k] = tm_f
        elif k.endswith(".tile_n"):
            fma_cand[k] = tn_f
        elif k.endswith(".warps_m"):
            fma_cand[k] = wm
        elif k.endswith(".warps_n"):
            fma_cand[k] = wn
        elif k.endswith(".pipe_stages"):
            fma_cand[k] = 1
        elif k.endswith(".tile_k"):
            fma_cand[k] = min(int(fma_cand[k]), 16)
    cands.append(fma_cand)
    return cands


def _sink_tid0_only_loads(stmts: List[KStmt]) -> List[KStmt]:
    """Sink CTA-wide `KDeclScalar` global loads used ONLY inside `if (tid == 0)` store guards.

    Eliminates spurious KIR-level inter-warp WAR patterns on scalar in-place updates
    such as `let v = V[r]; V_out[r] := expr(v)` without changing semantics or touching
    any value referenced by non-zero threads or across barriers/stores.
    """
    def _is_tid0_guard(st: KStmt) -> bool:
        return (
            isinstance(st, KIf)
            and not st.else_body
            and isinstance(st.cond, KBinOp)
            and st.cond.op == "=="
            and isinstance(st.cond.lhs, KVar) and st.cond.lhs.name == "tid"
            and isinstance(st.cond.rhs, KLit) and st.cond.rhs.value == 0
        )

    def _expr_has_gmem_load(e: Any) -> bool:
        if e is None or isinstance(e, (int, float, str, bool)):
            return False
        if isinstance(e, KLoadGmem):
            return True
        if isinstance(e, (list, tuple)):
            return any(_expr_has_gmem_load(x) for x in e)
        for attr in ("lhs", "rhs", "arg", "cond", "true_val", "false_val", "t_val", "f_val", "offset_u64", "val", "a", "b", "c", "idx", "indices", "args"):
            sub = getattr(e, attr, None)
            if sub is not None and _expr_has_gmem_load(sub):
                return True
        return False

    def _collect_vars_in(obj: Any, out: Set[str]) -> None:
        if obj is None or isinstance(obj, (int, float, str, bool)):
            return
        if isinstance(obj, KVar):
            out.add(obj.name)
            return
        if isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_vars_in(x, out)
            return
        if hasattr(obj, "__dict__"):
            for k, v in obj.__dict__.items():
                if k == "name" and isinstance(obj, KDeclScalar):
                    continue
                _collect_vars_in(v, out)

    def _stmt_is_barrier_or_side_effect(st: KStmt, protected_vars: Set[str]) -> bool:
        if isinstance(st, (KCtaBarrier, KBlockReduce, KStoreGmem, KVecStorePack, KLoop, KAsyncCopyG2S, KAsyncWait, KStoreSmem)):
            return True
        if isinstance(st, KIf):
            return any(_stmt_is_barrier_or_side_effect(x, protected_vars) for x in st.then_body) or any(
                _stmt_is_barrier_or_side_effect(x, protected_vars) for x in st.else_body
            )
        if isinstance(st, KAssign):
            if isinstance(st.lhs, KVar) and st.lhs.name in protected_vars:
                return True
        return False

    if not any(_is_tid0_guard(st) for st in stmts):
        return stmts

    # Step 1: Merge adjacent `if (tid == 0)` guards so multi-store kernels such as
    # `C_st_out[r] := c_new; S_homeo[r] := expr(c_new)` share one `if (tid == 0)` block.
    res: List[KStmt] = []
    for st in stmts:
        if res and _is_tid0_guard(res[-1]) and _is_tid0_guard(st):
            prev = res[-1]
            res[-1] = KIf(
                cond=prev.cond,
                uniformity=prev.uniformity,
                then_body=list(prev.then_body) + list(st.then_body),
                else_body=[],
            )
        else:
            res.append(st)

    # Step 2: Generalise sinking to ALL `KDeclScalar` chains whose transitive uses all live inside
    # `if (tid == 0)` guards (when rooted in a `KLoadGmem`), merging spanning `if (tid == 0)` blocks
    # if separated only by pure scalar decls that also belong to `tid == 0`.
    changed = True
    while changed:
        changed = False
        # Identify every `KDeclScalar` index whose direct+transitive uses are ALL inside `tid == 0` guards
        # (and whose definition chain depends on a `KLoadGmem`).
        # First pass (backward): mark `tid0_only_idx` (all uses are in `tid0_only_idx` or `_is_tid0_guard`).
        tid0_only: Set[int] = set()
        for i in range(len(res) - 1, -1, -1):
            st = res[i]
            if not (isinstance(st, KDeclScalar) and st.init is not None):
                continue
            vname = st.name
            users: List[int] = []
            for j in range(i + 1, len(res)):
                used: Set[str] = set()
                _collect_vars_in(res[j], used)
                if vname in used:
                    users.append(j)
            if users and all(_is_tid0_guard(res[j]) or (j in tid0_only) for j in users):
                tid0_only.add(i)

        if not tid0_only:
            break

        # Second pass (forward): keep only `tid0_only` decls that contain a `KLoadGmem` or transitively
        # depend on a `tid0_only` decl containing a `KLoadGmem`.
        gmem_tainted_vars: Set[str] = set()
        sink_set: Set[int] = set()
        for i in sorted(tid0_only):
            st = res[i]
            assert isinstance(st, KDeclScalar)
            init_vars: Set[str] = set()
            _collect_vars_in(st.init, init_vars)
            if _expr_has_gmem_load(st.init) or bool(init_vars & gmem_tainted_vars):
                sink_set.add(i)
                gmem_tainted_vars.add(st.name)

        if not sink_set:
            break

        # Find the earliest sinkable decl `i` and sink its entire closure `[i, ...]` into the first
        # `if (tid == 0)` guard after it (merging subsequent `if (tid == 0)` guards if no barriers/other
        # side effects lie between them).
        for i in sorted(sink_set):
            # Collect all indices in `sink_set` reachable from `i` plus all `tid == 0` guard users
            group_decls: Set[int] = {i}
            group_guards: Set[int] = set()
            q_idx = [i]
            while q_idx:
                cur = q_idx.pop()
                cname = res[cur].name  # type: ignore[attr-defined]
                for j in range(cur + 1, len(res)):
                    used = set()
                    _collect_vars_in(res[j], used)
                    if cname in used:
                        if j in sink_set and j not in group_decls:
                            group_decls.add(j)
                            q_idx.append(j)
                        elif _is_tid0_guard(res[j]):
                            group_guards.add(j)
            if not group_guards:
                continue
            first_guard = min(group_guards)
            last_guard = max(group_guards)
            # Check no barrier/side-effect between `min(group_decls)` and `last_guard`
            # (other than statements inside `group_decls` or `group_guards` themselves)
            all_init_vars: Set[str] = set()
            for d_i in group_decls:
                _collect_vars_in(res[d_i].init, all_init_vars)  # type: ignore[attr-defined]
            # Also check that every statement strictly between `first_guard` and `last_guard`
            # (when merging multiple guards) is either a `tid0_only` decl or another `tid == 0` guard
            can_sink = True
            for k in range(min(group_decls) + 1, first_guard):
                if k in group_decls:
                    continue
                if _stmt_is_barrier_or_side_effect(res[k], all_init_vars):
                    can_sink = False
                    break
            if can_sink and last_guard > first_guard:
                for k in range(first_guard + 1, last_guard):
                    if k in group_decls or k in group_guards or _is_tid0_guard(res[k]):
                        continue
                    if isinstance(res[k], KDeclScalar) and k in tid0_only:
                        group_decls.add(k)
                        continue
                    can_sink = False
                    break
            if not can_sink:
                continue

            # Build single merged `if (tid == 0)` block preserving exact relative order of sunk decls + guards!
            merged_body: List[KStmt] = []
            merged_indices: Set[int] = set(group_decls)
            for k in range(first_guard, last_guard + 1):
                if _is_tid0_guard(res[k]):
                    merged_indices.add(k)
            for k in sorted(merged_indices):
                if _is_tid0_guard(res[k]):
                    merged_body.extend(res[k].then_body)  # type: ignore[attr-defined]
                else:
                    merged_body.append(res[k])
            base_g = res[first_guard]
            new_guard = KIf(
                cond=base_g.cond,  # type: ignore[attr-defined]
                uniformity=base_g.uniformity,  # type: ignore[attr-defined]
                then_body=merged_body,
                else_body=[],
            )
            new_res: List[KStmt] = []
            inserted = False
            for k, st_k in enumerate(res):
                if k in merged_indices:
                    if k == first_guard and not inserted:
                        new_res.append(new_guard)
                        inserted = True
                    continue
                new_res.append(st_k)
            res = new_res
            changed = True
            break
    return res


def lower_typed_program(
    tp: TypedProgram,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
    hw_info: Optional[GpuHardwareInfo] = None,
    mega_envelope: Optional[Any] = None,
) -> KernelModule:
    """Lower ANY valid TypedProgram -> Executable KernelModule without operator-name dispatch.

    When optional `mega_envelope` (`MegaEnvelope`) is supplied on CUDA/ROCm, enforces
    uniform CTA geometry (`threads_per_cta == mega_envelope.block_threads`) and SMEM
    feasibility (`smem_bytes <= mega_envelope.max_smem_bytes`), falling back cleanly
    across envelope-compatible warp/tile decompositions before failing closed with a
    structured `BeanCompileError`.
    """
    if mega_envelope is not None and target in ("cuda", "rocm"):
        last_err: Optional[str] = None
        for cand_sched in _mega_envelope_sched_candidates(sched, mega_envelope):
            try:
                km = lower_typed_program(tp, target, cand_sched, q_vec, hw_info=hw_info, mega_envelope=None)
            except BeanCompileError as exc:
                last_err = str(exc)
                continue
            thr = int(km.launch.threads_per_cta)
            smem = _compute_km_envelope_smem_bytes(km)
            if thr == int(mega_envelope.block_threads) and smem <= int(mega_envelope.max_smem_bytes):
                return km
            last_err = (
                f"Infeasible under MegaEnvelope(block_threads={mega_envelope.block_threads}, "
                f"max_smem={mega_envelope.max_smem_bytes}): got threads_per_cta={thr}, smem={smem}B"
            )
        raise BeanCompileError(
            f"Cannot lower {tp.program.name!r} within MegaEnvelope: {last_err or 'no feasible schedule'}"
        )

    orig_prog = tp.program
    tp = _sanitize_reserved_user_vars(tp)
    prog = tp.program

    # Pattern 6 (Top-level 1D): `let ... = tile_scan ...; par ...` (even with `if` inside epilogue!)
    top_scan_lets = [s for s in prog.body if isinstance(s, LetStmt) and isinstance(s.rhs, ScanFoldExpr)]
    if top_scan_lets and not prog.states and not prog.oracles:
        if len(top_scan_lets) != 1 or not isinstance(prog.body[-1], ParStmt):
            raise BeanCompileError("Top-level tile_scan kernel must have 1 tile_scan followed by a par epilogue")
        km = _lower_tile_scan(tp, [], prog.body, top_scan_lets[0], target, sched, q_vec, hw_info=hw_info)
        return _finalize_km(km, orig_prog, tp, sched, target)

    # Pattern 5: Composable Algorithmic / Stateful / Oracle Programs (bounded for/if/state/RNG/pop/oracle)
    if prog.is_algorithmic:
        km = _lower_algorithmic(tp, target, sched, q_vec)
        return _finalize_km(km, orig_prog, tp, sched, target)

    # Support 0+ leading top-level `LetStmt`s (e.g. `let vw = permute(...)`, `let w = V1[:] + 2.0`) before `par`
    if (
        not prog.body
        or not isinstance(prog.body[-1], ParStmt)
        or not all(isinstance(s, LetStmt) and not isinstance(s.rhs, (TileFoldExpr, ScanFoldExpr)) for s in prog.body[:-1])
    ):
        raise BeanCompileError("Top-level Bean kernel body must be a single `par` region (or use `for`/`state`/`oracle`)")

    init_ns = _NonScalarEnv()
    leading_kstmts: List[KStmt] = []
    for lst in prog.body[:-1]:
        assert isinstance(lst, LetStmt)
        if _bind_nonscalar_let(lst.targets[0], lst.rhs, tp, init_ns):
            continue
        rhs_res = _resolve_nonscalar_expr(lst.rhs, tp, init_ns)
        leading_kstmts.append(KDeclScalar(lst.targets[0], _infer_ml_scalar_dtype(rhs_res, tp), _lower_expr(rhs_res, tp, {}, {}, False)))

    p0 = prog.body[-1]
    assert isinstance(p0, ParStmt)

    # Pattern 3: Exact 2D nested `par m { par n { ... } }` OR N-D (>= 3) leaf `par` chain with contractions
    leaf_chain = _unwrap_leaf_pars(p0)
    if leaf_chain is not None and len(leaf_chain) >= 2:
        if len(leaf_chain) == 2 or find_contracts_in_stmt(leaf_chain[-1]):
            km = _lower_par2d(tp, leaf_chain[-2], leaf_chain[-1], target, sched, q_vec, batch_pars=leaf_chain[:-2], init_ns=init_ns, hw_info=hw_info)
            if leading_kstmts:
                km.body = leading_kstmts + km.body
            return _finalize_km(km, orig_prog, tp, sched, target)

    outer_pars, inner_body = unwrap_outer_pars(p0)

    # Pattern 6 (Batched): `par ... { let ... = tile_scan ...; ... }`
    scan_lets = [st for st in inner_body if isinstance(st, LetStmt) and isinstance(st.rhs, ScanFoldExpr)]
    if scan_lets:
        if len(scan_lets) != 1:
            raise BeanCompileError(f"Expected 1 tile_scan per block, found {len(scan_lets)}")
        km = _lower_tile_scan(tp, outer_pars, inner_body, scan_lets[0], target, sched, q_vec, hw_info=hw_info)
        if leading_kstmts:
            km.body = leading_kstmts + km.body
        return _finalize_km(km, orig_prog, tp, sched, target)

    # Pattern 4: Vector-valued `tile_fold` (OnlineSoftmax(D) / SumVec(D): FlashAttention, FLCE bwd dH...)
    vec_fold_lets = [
        st for st in inner_body
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and tp.monoids[st.rhs.node_id].vec_dim is not None
    ]
    if vec_fold_lets:
        if len(vec_fold_lets) != 1:
            raise BeanCompileError(f"Expected 1 vector-valued tile_fold per block, found {len(vec_fold_lets)}")
        km = _lower_vector_fold(tp, outer_pars, inner_body, vec_fold_lets[0], target, sched, q_vec, hw_info=hw_info)
        if leading_kstmts:
            km.body = leading_kstmts + km.body
        return _finalize_km(km, orig_prog, tp, sched, target)

    contracts_all = find_contracts_in_stmt(p0)

    # Pattern 2 / Pattern 2B: 1+ outer `par` with contracting `tile_fold`(s) and optional inner `par` epilogue
    if contracts_all:
        contract_folds = [
            st.rhs for st in inner_body
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and find_contracts_in_expr(st.rhs)
        ]
        has_inner_par_in_row = any(isinstance(st, ParStmt) for st in inner_body)
        if contract_folds and (len(contract_folds) >= 2 or has_inner_par_in_row):
            km = _lower_fused_gemm_row_epilogue(tp, outer_pars, inner_body, target, sched, q_vec, init_ns=init_ns, hw_info=hw_info)
            if leading_kstmts:
                km.body = leading_kstmts + km.body
            return _finalize_km(km, orig_prog, tp, sched, target)
        if contract_folds:
            km = _lower_tiled_contract_fold(tp, outer_pars, contract_folds[0], target, sched, q_vec, hw_info=hw_info)
            if leading_kstmts:
                km.body = leading_kstmts + km.body
            return _finalize_km(km, orig_prog, tp, sched, target)

    # Pattern 1: N-D Row-Block (1+ outer `par`, 0+ scalar `tile_fold`s, 0+ inner `par`/stores)
    km = _lower_row_block(tp, outer_pars, inner_body, target, sched, q_vec, init_ns=init_ns, hw_info=hw_info)
    if leading_kstmts:
        km.body = leading_kstmts + km.body
    return _finalize_km(km, orig_prog, tp, sched, target)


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
    init_ns: Optional[_NonScalarEnv] = None,
    hw_info: Optional[GpuHardwareInfo] = None,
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
    ns = init_ns.copy() if init_ns is not None else _NonScalarEnv()

    if target in ("cuda", "rocm"):
        ws = int(sched.get(f"{p0.node_id}.wave_size", 64)) if target == "rocm" else 32
        blk = int(sched[f"{p0.node_id}.block_size"])
        rows_per_cta = int(sched.get(f"{p0.node_id}.rows_per_cta", 1))
        req_subwarp = int(sched.get(f"{p0.node_id}.subwarp_threads", 0))

        # First-class vectorised top-level 1D elementwise lowering (AdEMAMix, AdamW, Lion, SGD,
        # Adagrad, RMSProp, DPO, GRPO, PPO, Focal Loss, etc.):
        # Maps threads directly to elements (or vector chunks) with evolvable vec_width,
        # elems_per_thread, grid_mode (exact vs grid-stride), unroll, alignment guard & scalar tail!
        is_pure_1d_elemwise = (
            is_1d_outer
            and ns.is_empty()
            and not any(isinstance(st, ParStmt) for st in inner_body)
            and not any(isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) for st in inner_body)
            and not any(find_contracts_in_stmt(st) for st in inner_body)
        )
        if is_pure_1d_elemwise:
            ew_vw = int(sched.get(f"{p0.node_id}.vec_width", 1))
            ew_ept = int(sched.get(f"{p0.node_id}.elems_per_thread", 1))
            ew_grid_mode = str(sched.get(f"{p0.node_id}.grid_mode", "exact"))
            ew_unroll = int(sched.get(f"{p0.node_id}.unroll", 1))
            p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"

            # Discover contiguous 1D accesses indexed strictly by `row_var`
            in_1d_acc: List[Tuple[str, Tuple[str, ...]]] = []
            out_1d_acc: List[Tuple[str, Tuple[str, ...]]] = []
            if ew_vw in (2, 4, 8, 16):
                def _collect_1d_reads(e_in: Expr) -> None:
                    if isinstance(e_in, IndexExpr):
                        if (
                            len(e_in.indices) == 1
                            and isinstance(e_in.indices[0], VarRef)
                            and e_in.indices[0].name == row_var
                            and e_in.tensor in tp.input_map
                        ):
                            key = (e_in.tensor, (row_var,))
                            if key not in in_1d_acc:
                                in_1d_acc.append(key)
                        else:
                            for ix in e_in.indices:
                                if ix is not None:
                                    _collect_1d_reads(ix)
                    elif isinstance(e_in, UnaryOp):
                        _collect_1d_reads(e_in.arg)
                    elif isinstance(e_in, BinOp):
                        _collect_1d_reads(e_in.lhs); _collect_1d_reads(e_in.rhs)
                    elif isinstance(e_in, MaskExpr):
                        _collect_1d_reads(e_in.cond); _collect_1d_reads(e_in.true_val); _collect_1d_reads(e_in.false_val)
                    elif isinstance(e_in, ClampExpr):
                        _collect_1d_reads(e_in.expr); _collect_1d_reads(e_in.lo); _collect_1d_reads(e_in.hi)
                    elif isinstance(e_in, LetExpr):
                        for lst in e_in.stmts:
                            _collect_1d_reads(lst.rhs)
                        _collect_1d_reads(e_in.result)
                    elif isinstance(e_in, SafeIdxExpr):
                        _collect_1d_reads(e_in.expr)
                    elif isinstance(e_in, GatherExpr):
                        for ix in e_in.indices:
                            _collect_1d_reads(ix)

                for st_e in inner_body:
                    if isinstance(st_e, LetStmt):
                        _collect_1d_reads(st_e.rhs)
                    elif isinstance(st_e, StoreStmt):
                        _collect_1d_reads(st_e.rhs)
                        if (
                            not st_e.is_atomic
                            and len(st_e.indices) == 1
                            and isinstance(st_e.indices[0], VarRef)
                            and st_e.indices[0].name == row_var
                        ):
                            okey = (st_e.target, (row_var,))
                            if okey not in out_1d_acc:
                                out_1d_acc.append(okey)
                        else:
                            for ix in st_e.indices:
                                _collect_1d_reads(ix)

            # Filter to vectorisable dtypes (multi-input/multi-output with mixed non-vec i32 indices stays safe!)
            vec_in_acc = [a for a in in_1d_acc if _can_vec_width(tp, [a], ew_vw)]
            vec_out_acc = [a for a in out_1d_acc if _can_vec_width(tp, [a], ew_vw)]
            has_wt_1d = any(isinstance(st_w, (WhileTileStmt, IfStmt)) for st_w in inner_body) or _stmts_has_warp_lut(inner_body)
            can_vec_1d = (
                not has_wt_1d
                and ew_vw in (2, 4, 8, 16)
                and bool(vec_in_acc or vec_out_acc)
                and _can_vec_width(tp, vec_in_acc + vec_out_acc, ew_vw)
            )
            eff_vw = ew_vw if can_vec_1d else 1

            def _build_1d_stmts(
                stmts_in: List[Stmt],
                vmap: Dict[str, KExpr],
                vec_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
                collect_store: Optional[Dict[Tuple[str, Tuple[str, ...]], List[KExpr]]] = None,
                lane_tag: str = "",
                ivs_in: Optional[Set[str]] = None,
            ) -> List[KStmt]:
                sub: List[KStmt] = []
                lvmap = dict(vmap)
                livs = set(ivs_in) if ivs_in is not None else _collect_prog_int_vars(tp)
                for st_i in stmts_in:
                    if isinstance(st_i, LetStmt):
                        vname = f"{st_i.targets[0]}{lane_tag}"
                        dt = _infer_ml_scalar_dtype(st_i.rhs, tp, int_vars=livs)
                        krhs = (
                            _lower_int_expr(st_i.rhs, tp, lvmap, {}, p0_fast, vec_subst, livs)
                            if dt in ("i32", "u32")
                            else _lower_expr(st_i.rhs, tp, lvmap, {}, p0_fast, vec_subst, livs)
                        )
                        sub.append(KDeclScalar(vname, dt, krhs))
                        if lane_tag:
                            lvmap[st_i.targets[0]] = KVar(vname)
                        if dt in ("i32", "u32"):
                            livs.add(st_i.targets[0])
                    elif isinstance(st_i, StoreStmt):
                        op = tp.output_map[st_i.target]
                        val = (
                            _lower_int_expr(st_i.rhs, tp, lvmap, {}, p0_fast, vec_subst, livs)
                            if op.dtype in ("i32", "u32") and (_is_int_expr(st_i.rhs, tp, livs) or _exact_i32_lit(st_i.rhs) is not None)
                            else _lower_expr(st_i.rhs, tp, lvmap, {}, p0_fast, vec_subst, livs)
                        )
                        keys = tuple(_idx_key(ix) for ix in st_i.indices)
                        if collect_store is not None and not st_i.is_atomic and (st_i.target, keys) in collect_store:
                            collect_store[(st_i.target, keys)].append(val)
                        else:
                            kidxs = [_lower_index_expr(ix, tp, lvmap, {}, p0_fast, vec_subst, livs) for ix in st_i.indices]
                            sub.append(KStoreGmem(
                                tensor=st_i.target, offset_u64=_u64_offset(op.shape, kidxs),
                                val=val, dtype=op.dtype, is_atomic=st_i.is_atomic,
                                ownership=OutputOwnership("elemwise_1d", blk, 1, 1, blk, st_i.is_atomic),
                            ))
                    elif isinstance(st_i, WhileTileStmt):
                        sub.extend(_lower_while_tile_kstmts(
                            st_i, tp, lvmap, livs,
                            lambda ex, vm, iv: _lower_expr(ex, tp, vm, {}, p0_fast, vec_subst, iv),
                            lambda ex, vm, iv: _lower_int_expr(ex, tp, vm, {}, p0_fast, vec_subst, iv),
                            lambda bs, vm, iv: _build_1d_stmts(bs, vm, vec_subst, None, lane_tag, iv),
                            lane_tag=lane_tag,
                        ))
                    elif isinstance(st_i, IfStmt):
                        kcond = _lower_expr(st_i.cond, tp, lvmap, {}, p0_fast, vec_subst, livs)
                        tb = _build_1d_stmts(st_i.then_body, lvmap, vec_subst, None, lane_tag, livs)
                        eb = _build_1d_stmts(st_i.else_body, lvmap, vec_subst, None, lane_tag, livs) if st_i.else_body else []
                        sub.append(KIf(kcond, uniformity="laneVarying", then_body=tb, else_body=eb))
                return sub

            def _build_1d_iter(
                idx_expr: KExpr,
                vec_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
                collect_store: Optional[Dict[Tuple[str, Tuple[str, ...]], List[KExpr]]] = None,
                lane_tag: str = "",
            ) -> List[KStmt]:
                return _build_1d_stmts(inner_body, {row_var: idx_expr}, vec_subst, collect_store, lane_tag)

            def _build_scalar_path(tag: str) -> List[KStmt]:
                sc_stmts: List[KStmt] = []
                if ew_grid_mode == "exact":
                    if ew_ept == 1 and eff_vw == 1:
                        sc_stmts.append(KDeclScalar(row_var, "i32", KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk, "i32")), KVar("tid"))))
                        sc_stmts.append(KIf(KBinOp("<", KVar(row_var), KVar(row_bound)), uniformity="laneVarying", then_body=_build_1d_iter(KVar(row_var))))
                    else:
                        # In misaligned fallback under exact grid_mode (sized for vec_w * ept),
                        # grid-stride guarantees 100% full [0, N) coverage!
                        sc_stmts.append(KLoop(
                            var=row_var,
                            start=KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk, "i32")), KVar("tid")),
                            end=KVar(row_bound),
                            step=KBinOp("*", KVar("gridDim.x"), KLit(blk, "i32")),
                            body=_build_1d_iter(KVar(row_var)),
                            unroll=ew_unroll,
                        ))
                else:
                    if ew_ept == 1:
                        sc_stmts.append(KLoop(
                            var=row_var,
                            start=KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk, "i32")), KVar("tid")),
                            end=KVar(row_bound),
                            step=KBinOp("*", KVar("gridDim.x"), KLit(blk, "i32")),
                            body=_build_1d_iter(KVar(row_var)),
                            unroll=ew_unroll,
                        ))
                    else:
                        ebody: List[KStmt] = []
                        for ei in range(ew_ept):
                            ev = f"_ei_{tag}_{ei}"
                            ebody.append(KDeclScalar(ev, "i32", KBinOp("+", KVar(f"_base_{tag}"), KLit(ei * blk, "i32"))))
                            ebody.append(KIf(KBinOp("<", KVar(ev), KVar(row_bound)), uniformity="laneVarying", then_body=_build_1d_iter(KVar(ev))))
                        sc_stmts.append(KLoop(
                            var=f"_base_{tag}",
                            start=KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk * ew_ept, "i32")), KVar("tid")),
                            end=KVar(row_bound),
                            step=KBinOp("*", KVar("gridDim.x"), KLit(blk * ew_ept, "i32")),
                            body=ebody,
                            unroll=ew_unroll,
                        ))
                return sc_stmts

            body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))

            if can_vec_1d:
                guard_name = f"al_ew_{eff_vw}"
                vec_shift = eff_vw.bit_length() - 1
                # Pointer alignment ONLY (handles arbitrary non-multiple N via scalar tail!)
                al_cond = _build_vec_align_cond(tp, vec_in_acc + vec_out_acc, KLit(0, "u64"), row_bound, eff_vw, check_bound=False)
                body.append(KDeclScalar(guard_name, "bool", al_cond))
                body.append(KDeclScalar("_n_vecs", "i32", KBinOp(">>", KVar(row_bound), KLit(vec_shift, "i32"))))

                def _build_vec_chunk(vi_var: KExpr, vtag: str) -> List[KStmt]:
                    vb: List[KStmt] = []
                    lmaps: List[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = [{} for _ in range(eff_vw)]
                    for a_idx, (tname, keys) in enumerate(vec_in_acc):
                        dnames = [f"ve_{vtag}_{a_idx}_{l}" for l in range(eff_vw)]
                        vb.append(KVecLoadPack(
                            tensor=tname, base_offset_u64=KLit(0, "u64"), vec_idx=vi_var,
                            vec_width=eff_vw, dst_vars=dnames, aligned_guard=guard_name,
                            dtype=_tensor_dtype(tname, tp),
                        ))
                        for l in range(eff_vw):
                            lmaps[l][(tname, keys)] = KVar(dnames[l])
                    out_coll: Dict[Tuple[str, Tuple[str, ...]], List[KExpr]] = {k: [] for k in vec_out_acc}
                    for l in range(eff_vw):
                        idx_l = KBinOp("+", KBinOp("<<", vi_var, KLit(vec_shift, "i32")), KLit(l, "i32"))
                        vb.extend(_build_1d_iter(idx_l, lmaps[l], out_coll, lane_tag=f"_{vtag}_l{l}"))
                    for (tname, keys), vals in out_coll.items():
                        vb.append(KVecStorePack(
                            tensor=tname, base_offset_u64=KLit(0, "u64"), vec_idx=vi_var,
                            vec_width=eff_vw, vals=vals, aligned_guard=guard_name,
                            ownership=OutputOwnership("elemwise_1d_vec", blk, eff_vw, 1, blk * eff_vw, False),
                            dtype=_tensor_dtype(tname, tp),
                        ))
                    return vb

                vec_branch: List[KStmt] = []
                if ew_grid_mode == "exact":
                    if ew_ept == 1:
                        vec_branch.append(KDeclScalar("_vi", "i32", KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk, "i32")), KVar("tid"))))
                        vec_branch.append(KIf(KBinOp("<", KVar("_vi"), KVar("_n_vecs")), uniformity="laneVarying", then_body=_build_vec_chunk(KVar("_vi"), "v0")))
                    else:
                        vec_branch.append(KDeclScalar("_vbase", "i32", KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk * ew_ept, "i32")), KVar("tid"))))
                        for ei in range(ew_ept):
                            vi_n = f"_vi_{ei}"
                            vec_branch.append(KDeclScalar(vi_n, "i32", KBinOp("+", KVar("_vbase"), KLit(ei * blk, "i32"))))
                            vec_branch.append(KIf(KBinOp("<", KVar(vi_n), KVar("_n_vecs")), uniformity="laneVarying", then_body=_build_vec_chunk(KVar(vi_n), f"v{ei}")))
                else:
                    if ew_ept == 1:
                        vec_branch.append(KLoop(
                            var="_vi",
                            start=KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk, "i32")), KVar("tid")),
                            end=KVar("_n_vecs"),
                            step=KBinOp("*", KVar("gridDim.x"), KLit(blk, "i32")),
                            body=_build_vec_chunk(KVar("_vi"), "vg"),
                            unroll=ew_unroll,
                        ))
                    else:
                        vgb: List[KStmt] = []
                        for ei in range(ew_ept):
                            vi_n = f"_vi_{ei}"
                            vgb.append(KDeclScalar(vi_n, "i32", KBinOp("+", KVar("_vbase"), KLit(ei * blk, "i32"))))
                            vgb.append(KIf(KBinOp("<", KVar(vi_n), KVar("_n_vecs")), uniformity="laneVarying", then_body=_build_vec_chunk(KVar(vi_n), f"vg{ei}")))
                        vec_branch.append(KLoop(
                            var="_vbase",
                            start=KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk * ew_ept, "i32")), KVar("tid")),
                            end=KVar("_n_vecs"),
                            step=KBinOp("*", KVar("gridDim.x"), KLit(blk * ew_ept, "i32")),
                            body=vgb,
                            unroll=ew_unroll,
                        ))
                # Exact scalar tail for `[(_n_vecs << vec_shift), N)` (N % eff_vw < eff_vw <= 16 < blk!)
                vec_branch.append(KDeclScalar("_tail_i", "i32", KBinOp("+", KBinOp("<<", KVar("_n_vecs"), KLit(vec_shift, "i32")), KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk, "i32")), KVar("tid")))))
                vec_branch.append(KIf(KBinOp("<", KVar("_tail_i"), KVar(row_bound)), uniformity="laneVarying", then_body=_build_1d_iter(KVar("_tail_i"), lane_tag="_tail")))
                body.append(KIf(KVar(guard_name), uniformity="ctaUniform", then_body=vec_branch, else_body=_build_scalar_path("mis")))
            else:
                if ew_grid_mode == "exact" and ew_ept > 1:
                    body.append(KDeclScalar("_ebase", "i32", KBinOp("+", KBinOp("*", KVar("blockIdx.x"), KLit(blk * ew_ept, "i32")), KVar("tid"))))
                    for ei in range(ew_ept):
                        iv = f"_i_{ei}"
                        body.append(KDeclScalar(iv, "i32", KBinOp("+", KVar("_ebase"), KLit(ei * blk, "i32"))))
                        body.append(KIf(KBinOp("<", KVar(iv), KVar(row_bound)), uniformity="laneVarying", then_body=_build_1d_iter(KVar(iv), lane_tag=f"_e{ei}")))
                else:
                    body.extend(_build_scalar_path("sc"))

            if ew_grid_mode == "grid_stride_sm":
                ew_grid_x = str(_resolve_grid_stride_ctas(target, hw_info, blk, regs_per_thread=48, wave_mult=1))
            elif ew_grid_mode == "grid_stride_2x":
                ew_grid_x = str(_resolve_grid_stride_ctas(target, hw_info, blk, regs_per_thread=48, wave_mult=2))
            elif ew_grid_mode == "grid_stride_4x":
                ew_grid_x = str(_resolve_grid_stride_ctas(target, hw_info, blk, regs_per_thread=48, wave_mult=4))
            else:
                elems_per_cta = blk * eff_vw * ew_ept
                ew_grid_x = f"({row_bound} + {elems_per_cta - 1}) / {elems_per_cta}"

            launch = LaunchMeta(
                target=target, grid_expr=(ew_grid_x, "1", "1"), block_dims=(blk, 1, 1),
                dynamic_smem_bytes=0, threads_per_cta=blk, uses_atomic=uses_atomic,
                atomic_outputs=atomic_outputs, warp_size=ws,
            )
            return KernelModule(
                name=prog.name, target=target, program=prog,
                params=prog.all_params(), dim_args=tp.dims, launch=launch,
                body=body, sched_dict=sched, q_vec=list(q_vec),
                output_ast_exprs=_collect_output_ast_exprs(tp),
            )

        # Determine if grid-stride row-blocked partial atomic accumulation (`rows_per_cta > 1`) applies
        first_par_idx = next((i for i, st in enumerate(inner_body) if isinstance(st, ParStmt)), len(inner_body))
        phase_a_stmts = inner_body[:first_par_idx]
        phase_b_stmts = inner_body[first_par_idx:]
        phase_a_defs: Set[str] = {
            t for st in phase_a_stmts if isinstance(st, LetStmt) for t in st.targets
        }
        def _expr_has_index(e_chk: Expr) -> bool:
            if isinstance(e_chk, (IndexExpr, GatherExpr)):
                return True
            if isinstance(e_chk, UnaryOp):
                return _expr_has_index(e_chk.arg)
            if isinstance(e_chk, BinOp):
                return _expr_has_index(e_chk.lhs) or _expr_has_index(e_chk.rhs)
            if isinstance(e_chk, MaskExpr):
                return _expr_has_index(e_chk.cond) or _expr_has_index(e_chk.true_val) or _expr_has_index(e_chk.false_val)
            if isinstance(e_chk, SafeIdxExpr):
                return _expr_has_index(e_chk.expr)
            if isinstance(e_chk, ClampExpr):
                return _expr_has_index(e_chk.expr) or _expr_has_index(e_chk.lo) or _expr_has_index(e_chk.hi)
            if isinstance(e_chk, LetExpr):
                return any(_expr_has_index(ls.rhs) for ls in e_chk.stmts) or _expr_has_index(e_chk.result)
            return False

        can_row_block = (
            is_1d_outer
            and rows_per_cta > 1
            and uses_atomic
            and ns.is_empty()
            and len(phase_b_stmts) >= 1
            and all(isinstance(st, ParStmt) for st in phase_b_stmts)
            and not any(
                find_contracts_in_expr(ist.rhs)
                for st in phase_b_stmts if isinstance(st, ParStmt)
                for ist in st.body if isinstance(ist, (LetStmt, StoreStmt))
            )
            and any(
                isinstance(ist, StoreStmt) and ist.is_atomic
                for st in phase_b_stmts if isinstance(st, ParStmt)
                for ist in st.body
            )
            and all(
                row_var not in _free_vars_expr(ix)
                and not (_free_vars_expr(ix) & phase_a_defs)
                and not _expr_has_index(ix)
                for st in phase_b_stmts if isinstance(st, ParStmt)
                for ist in st.body if isinstance(ist, StoreStmt) and ist.is_atomic
                for ix in ist.indices
            )
        )

        _subwarp_monoids = {"Sum", "Max", "Min", "OnlineLSE", "Welford", "ArgMin", "ArgMax", "Entropy"}
        scalar_folds_p1 = [
            st.rhs for st in inner_body
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and tp.monoids[st.rhs.node_id].vec_dim is None
        ]
        can_subwarp = (
            (not can_row_block)
            and (not _stmts_has_warp_lut(inner_body))
            and ns.is_empty()
            and req_subwarp in (4, 8, 16, 32)
            and (ws % req_subwarp == 0)
            and (blk % req_subwarp == 0)
            and len(scalar_folds_p1) >= 1
            and all(
                all(comp in _subwarp_monoids for comp in tp.monoids[sf.node_id].components)
                for sf in scalar_folds_p1
            )
        )
        outer_var_set: Set[str] = {op.var for op in outer_pars}
        rows_per_block_sw = (blk // req_subwarp) if can_subwarp else 1

        if can_subwarp:
            sub_shift = req_subwarp.bit_length() - 1
            sub_mask = req_subwarp - 1
            if is_1d_outer:
                tot_rows_k: KExpr = KVar(row_bound)
                grid_x_expr = f"({row_bound} + {rows_per_block_sw - 1}) / {rows_per_block_sw}"
            else:
                tot_rows_k = KVar(outer_pars[0].bound)
                for opar in outer_pars[1:]:
                    tot_rows_k = KBinOp("*", tot_rows_k, KVar(opar.bound))
                tot_str = " * ".join(op.bound for op in outer_pars)
                grid_x_expr = f"(({tot_str}) + {rows_per_block_sw - 1}) / {rows_per_block_sw}"
            body.append(KDeclScalar("_total_rows", "i32", tot_rows_k))
            body.append(KDeclScalar("_row_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(rows_per_block_sw, "i32"))))
            body.append(KEarlyReturn(KBinOp(">=", KVar("_row_base"), KVar("_total_rows")), uniformity="ctaUniform"))
            body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
            body.append(KDeclScalar("_sub_id", "i32", KBinOp(">>", KVar("tid"), KLit(sub_shift, "i32"))))
            body.append(KDeclScalar("_sub_lane", "i32", KBinOp("&", KVar("tid"), KLit(sub_mask, "i32"))))
            body.append(KDeclScalar("_flat_row", "i32", KBinOp("+", KVar("_row_base"), KVar("_sub_id"))))
            body.append(KDeclScalar("_row_valid", "bool", KBinOp("<", KVar("_flat_row"), KVar("_total_rows"))))
            if is_1d_outer:
                body.append(KDeclScalar(row_var, "i32", KVar("_flat_row")))
            else:
                body.append(KDeclScalar("_rem_row", "i32", KVar("_flat_row")))
                for opar in reversed(outer_pars[1:]):
                    body.append(KDeclScalar(opar.var, "i32", KBinOp("%", KVar("_rem_row"), KVar(opar.bound))))
                    body.append(KAssign(KVar("_rem_row"), KBinOp("/", KVar("_rem_row"), KVar(opar.bound))))
                body.append(KDeclScalar(outer_pars[0].var, "i32", KVar("_rem_row")))
        elif can_row_block:
            body.append(KDeclScalar("_r_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(rows_per_cta, "i32"))))
            body.append(KEarlyReturn(KBinOp(">=", KVar("_r_base"), KVar(row_bound)), uniformity="ctaUniform"))
            body.append(KDeclScalar("_r_len", "i32", KSelect(
                KBinOp("<", KBinOp("+", KVar("_r_base"), KLit(rows_per_cta, "i32")), KVar(row_bound)),
                KLit(rows_per_cta, "i32"),
                KBinOp("-", KVar(row_bound), KVar("_r_base")),
            )))
            grid_x_expr = f"({row_bound} + {rows_per_cta - 1}) / {rows_per_cta}"
            body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
        elif is_1d_outer:
            body.append(KDeclScalar(row_var, "i32", KVar("blockIdx.x")))
            body.append(KEarlyReturn(KBinOp(">=", KVar(row_var), KVar(row_bound)), uniformity="ctaUniform"))
            grid_x_expr = row_bound
            body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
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

        # Check max state width needed for block reductions (zero SMEM needed for sub-warp butterfly!)
        max_monoid_slots = 0
        if not can_subwarp:
            for st in inner_body:
                if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                    minfo = tp.monoids[st.rhs.node_id]
                    max_monoid_slots = max(max_monoid_slots, minfo.state_arity)
            if max_monoid_slots > 0:
                body.append(KDeclSmem("sm_red", "f32", elems_per_stage=blk * max_monoid_slots, stages=1, dynamic=False))
                smem_bytes = blk * max_monoid_slots * 4

        def _emit_fold_stmt(st: LetStmt, out_list: List[KStmt]) -> None:
            f = st.rhs
            assert isinstance(f, TileFoldExpr)
            minfo = tp.monoids[f.node_id]
            fast_math = sched.get(f"{f.node_id}.math_mode", "ieee") == "fast"
            red_mode = sched.get(f"{f.node_id}.reduce_mode", "warp_shfl")
            vec_w = int(sched.get(f"{f.node_id}.vec_width", 1))
            unroll = int(sched.get(f"{f.node_id}.unroll", 1))

            state_vars = [KVar(t) for t in st.targets]
            for i_t, t in enumerate(st.targets):
                st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
                out_list.append(KDeclScalar(t, st_dt))
            out_list.append(KMonoidInit(minfo, state_vars))

            lse_fast = fast_math and ("OnlineLSE" in minfo.components)
            absent_lets_p1: Dict[str, Expr] = {
                bst.targets[0]: bst.rhs
                for bst in f.body_stmts
                if isinstance(bst, LetStmt) and len(bst.targets) == 1 and _expr_has_absent(bst.rhs)
            }
            whole_act_p1, res_unwrapped_p1 = _unwrap_absent_mask(f.result, absent_lets_p1)

            def build_fold_iter(
                idx_expr: KExpr,
                vec_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
                lane_tag: str = "",
            ) -> List[KStmt]:
                sub: List[KStmt] = []
                vmap: Dict[str, KExpr] = {f.var: idx_expr}
                f_ns = ns.copy()
                for bst in f.body_stmts:
                    assert isinstance(bst, LetStmt)
                    if bst.targets[0] in absent_lets_p1:
                        continue
                    if _bind_nonscalar_let(bst.targets[0], bst.rhs, tp, f_ns):
                        continue
                    brhs = _resolve_nonscalar_expr(bst.rhs, tp, f_ns)
                    vname = f"{bst.targets[0]}{lane_tag}"
                    sub.append(KDeclScalar(vname, _infer_ml_scalar_dtype(brhs, tp),
                                           _lower_expr(brhs, tp, vmap, {}, fast_math, vec_subst)))
                    if lane_tag:
                        vmap[bst.targets[0]] = KVar(vname)
                comp_exprs = _monoid_component_inputs(res_unwrapped_p1, minfo)
                comp_guards: List[Tuple[Optional[Expr], Expr]] = [
                    _unwrap_absent_mask(ce, absent_lets_p1) for ce in comp_exprs
                ]
                if whole_act_p1 is None and all(cg is None for cg, _ in comp_guards):
                    src_vars: List[KExpr] = []
                    for comp, (_, ce_in) in zip(minfo.components, comp_guards):
                        kv = _lower_expr(_resolve_nonscalar_expr(ce_in, tp, f_ns), tp, vmap, {}, fast_math, vec_subst)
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
                        kv = _lower_expr(_resolve_nonscalar_expr(ce_in, tp, f_ns), tp, vmap, {}, fast_math, vec_subst)
                        c_src = _monoid_comp_src_kexprs(comp, kv, idx_expr)
                        comb_st = KMonoidCombine(c_minfo, c_sv, c_src, fast_math=lse_fast)
                        if eff_c is not None:
                            sub.append(KIf(_lower_expr(_resolve_nonscalar_expr(eff_c, tp, f_ns), tp, vmap, {}, fast_math, vec_subst), uniformity="laneVarying", then_body=[comb_st]))
                        else:
                            sub.append(comb_st)
                return sub

            lane_start_k = KVar("_sub_lane") if can_subwarp else KVar("tid")
            lane_step_n = req_subwarp if can_subwarp else blk
            fold_work: List[KStmt] = []

            skip_plan = extract_fold_active_interval(f, minfo, tp, [op.var for op in outer_pars])
            if skip_plan is not None:
                rg_k = (
                    _lower_expr(skip_plan.runtime_full_guard, tp, {}, {}, False)
                    if skip_plan.runtime_full_guard is not None else None
                )
                seg_stmts, seg_bounds = skip_plan.lower_union_bounds_kstmts(1, guard_k=rg_k, prefix=f"_fs_{f.node_id}")
                fold_work.extend(seg_stmts)
                for seg_s, seg_e in seg_bounds:
                    fold_work.append(KLoop(
                        var=f.var, start=KBinOp("+", seg_s, lane_start_k), end=seg_e, step=KLit(lane_step_n, "i32"),
                        body=build_fold_iter(KVar(f.var)), unroll=unroll,
                        fold_monoid=minfo.name, fold_chunk_size=lane_step_n,
                    ))
                if can_subwarp:
                    out_list.append(KIf(KVar("_row_valid"), uniformity="laneVarying", then_body=fold_work))
                    out_list.append(KWarpReduce(
                        monoid=minfo, state_vars=state_vars, active_mask=0xFFFFFFFF,
                        fast_math=lse_fast, warp_size=ws, subwarp_width=req_subwarp,
                    ))
                else:
                    out_list.extend(fold_work)
                    out_list.append(KBlockReduce(
                        monoid=minfo, state_vars=state_vars, smem_buf="sm_red",
                        blk_size=blk, reduce_mode=red_mode, fast_math=lse_fast,
                        warp_size=ws,
                    ))
                return

            # Check if cleanly vectorizable along f.bound (contiguous f32/bf16/f16 accesses, including N-D sub-warp!)
            vec_accesses: Optional[List[Tuple[str, Tuple[str, ...]]]] = None
            if (
                (is_1d_outer or can_subwarp)
                and vec_w in (2, 4, 8)
                and ns.is_empty()
                and not absent_lets_p1
                and whole_act_p1 is None
                and all(comp not in ("ArgMin", "ArgMax") for comp in minfo.components)
            ):
                ok_v = True
                acc_v: List[Tuple[str, Tuple[str, ...]]] = []
                dummy_ns = _NonScalarEnv()
                for bst in f.body_stmts:
                    if not isinstance(bst, LetStmt) or len(bst.targets) != 1 or _bind_nonscalar_let(bst.targets[0], bst.rhs, tp, dummy_ns):
                        ok_v = False
                        break
                    res_b = (
                        _collect_contiguous_accesses_nd(bst.rhs, outer_var_set, f.var, tp)
                        if can_subwarp else _collect_contiguous_accesses(bst.rhs, row_var, f.var, tp)
                    )
                    if res_b is None:
                        ok_v = False
                        break
                    for item in res_b:
                        if item not in acc_v:
                            acc_v.append(item)
                if ok_v:
                    for ce in _monoid_component_inputs(res_unwrapped_p1, minfo):
                        res_c = (
                            _collect_contiguous_accesses_nd(ce, outer_var_set, f.var, tp)
                            if can_subwarp else _collect_contiguous_accesses(ce, row_var, f.var, tp)
                        )
                        if res_c is None:
                            ok_v = False
                            break
                        for item in res_c:
                            if item not in acc_v:
                                acc_v.append(item)
                if ok_v and _can_vec_width(tp, acc_v, vec_w):
                    vec_accesses = acc_v

            if vec_accesses is not None and len(vec_accesses) > 0:
                guard_name = f"al_{f.node_id}_{vec_w}"
                vec_shift = vec_w.bit_length() - 1
                al_cond = (
                    _build_vec_align_cond_nd(tp, vec_accesses, f.bound, vec_w)
                    if can_subwarp else _build_vec_align_cond(tp, vec_accesses, KVar(f"(u64){row_var}"), f.bound, vec_w)
                )
                out_list.append(KDeclScalar(guard_name, "bool", al_cond))

                vec_loop_body: List[KStmt] = []
                lane_maps: List[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = [{} for _ in range(vec_w)]
                for a_idx, (tname, keys) in enumerate(vec_accesses):
                    base_off = (
                        _tensor_row_base_u64_nd(tname, keys, tp)
                        if can_subwarp else _tensor_row_base_u64(tname, keys, row_var, f.bound)
                    )
                    dst_names = [f"v_{f.node_id}_{a_idx}_{l}" for l in range(vec_w)]
                    vec_loop_body.append(KVecLoadPack(
                        tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vi_{f.node_id}"),
                        vec_width=vec_w, dst_vars=dst_names, aligned_guard=guard_name,
                        dtype=_tensor_dtype(tname, tp),
                    ))
                    for l in range(vec_w):
                        lane_maps[l][(tname, keys)] = KVar(dst_names[l])
                for l in range(vec_w):
                    idx_l = KBinOp("+", KBinOp("*", KVar(f"vi_{f.node_id}"), KLit(vec_w, "i32")), KLit(l, "i32"))
                    vec_loop_body.extend(build_fold_iter(idx_l, lane_maps[l], lane_tag=f"_l{l}"))

                vec_loop = KLoop(
                    var=f"vi_{f.node_id}", start=lane_start_k,
                    end=KBinOp(">>", KVar(f.bound), KLit(vec_shift, "i32")),
                    step=KLit(lane_step_n, "i32"), body=vec_loop_body, unroll=unroll,
                    fold_monoid=minfo.name, fold_chunk_size=lane_step_n * vec_w,
                )
                scalar_loop = KLoop(
                    var=f.var, start=lane_start_k, end=KVar(f.bound), step=KLit(lane_step_n, "i32"),
                    body=build_fold_iter(KVar(f.var)), unroll=unroll,
                    fold_monoid=minfo.name, fold_chunk_size=lane_step_n,
                )
                fold_work.append(KIf(KVar(guard_name), uniformity="ctaUniform", then_body=[vec_loop], else_body=[scalar_loop]))
            else:
                fold_work.append(KLoop(
                    var=f.var, start=lane_start_k, end=KVar(f.bound), step=KLit(lane_step_n, "i32"),
                    body=build_fold_iter(KVar(f.var)), unroll=unroll,
                    fold_monoid=minfo.name, fold_chunk_size=lane_step_n,
                ))

            if can_subwarp:
                # Guard GMEM loads inside `_row_valid`; keep `KWarpReduce` strictly OUTSIDE for warp-uniform 0xFFFFFFFFu shuffles!
                out_list.append(KIf(KVar("_row_valid"), uniformity="laneVarying", then_body=fold_work))
                out_list.append(KWarpReduce(
                    monoid=minfo, state_vars=state_vars, active_mask=0xFFFFFFFF,
                    fast_math=lse_fast, warp_size=ws, subwarp_width=req_subwarp,
                ))
            else:
                out_list.extend(fold_work)
                out_list.append(KBlockReduce(
                    monoid=minfo, state_vars=state_vars, smem_buf="sm_red",
                    blk_size=blk, reduce_mode=red_mode, fast_math=lse_fast,
                    warp_size=ws,
                ))

        if can_row_block:
            # Discover Phase-A scalar variables referenced in Phase B
            phase_b_free: Set[str] = set()
            for pst in phase_b_stmts:
                assert isinstance(pst, ParStmt)
                for ist in pst.body:
                    if isinstance(ist, LetStmt):
                        phase_b_free |= _free_vars_expr(ist.rhs)
                    elif isinstance(ist, StoreStmt):
                        phase_b_free |= _free_vars_expr(ist.rhs)
                        for ix in ist.indices:
                            phase_b_free |= _free_vars_expr(ix)

            saved_vars: List[Tuple[str, str]] = []
            for st in phase_a_stmts:
                if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                    minfo = tp.monoids[st.rhs.node_id]
                    for i_t, t in enumerate(st.targets):
                        if t in phase_b_free:
                            st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
                            saved_vars.append((t, st_dt))
                elif isinstance(st, LetStmt):
                    if st.targets[0] in phase_b_free:
                        saved_vars.append((st.targets[0], _infer_ml_scalar_dtype(st.rhs, tp)))

            for v, dt in saved_vars:
                body.append(KDeclSmem(f"_rb_{v}", dt, elems_per_stage=rows_per_cta, stages=1, dynamic=False))

            # Phase A: compute row-level folds & scalar lets for `_rk = 0 .. _r_len`
            if phase_a_stmts:
                phase_a_body: List[KStmt] = [
                    KDeclScalar(row_var, "i32", KBinOp("+", KVar("_r_base"), KVar("_rk"))),
                ]
                for st in phase_a_stmts:
                    if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                        _emit_fold_stmt(st, phase_a_body)
                    elif isinstance(st, LetStmt):
                        p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                        dt = _infer_ml_scalar_dtype(st.rhs, tp)
                        phase_a_body.append(KDeclScalar(st.targets[0], dt, _lower_expr(st.rhs, tp, {}, {}, p0_fast)))
                    elif isinstance(st, StoreStmt):
                        p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                        op = tp.output_map[st.target]
                        kidxs = [_lower_index_expr(ix, tp, {}, {}, p0_fast) for ix in st.indices]
                        sval = (
                            _lower_int_expr(st.rhs, tp, {}, {}, p0_fast)
                            if op.dtype == "i32" and (_is_int_expr(st.rhs, tp) or _exact_i32_lit(st.rhs) is not None)
                            else _lower_expr(st.rhs, tp, {}, {}, p0_fast)
                        )
                        phase_a_body.append(KIf(
                            KBinOp("==", KVar("tid"), KLit(0, "i32")),
                            uniformity="laneVarying",
                            then_body=[KStoreGmem(
                                tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                                val=sval, dtype=op.dtype, is_atomic=st.is_atomic,
                                ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                            )],
                        ))
                phase_a_body = _sink_tid0_only_loads(phase_a_body)
                if saved_vars:
                    phase_a_body.append(KIf(
                        KBinOp("==", KVar("tid"), KLit(0, "i32")),
                        uniformity="laneVarying",
                        then_body=[KStoreSmem(f"_rb_{v}", None, KVar("_rk"), KVar(v)) for v, _ in saved_vars],
                    ))
                phase_a_body.append(KCtaBarrier())
                body.append(KLoop("_rk", KLit(0, "i32"), KVar("_r_len"), KLit(1, "i32"), phase_a_body))

            # Phase B: column-outer, `_rk`-inner loop accumulating atomic outputs in registers!
            for st in phase_b_stmts:
                assert isinstance(st, ParStmt)
                col_var = st.var
                col_bound = st.bound
                vec_w = int(sched.get(f"{st.node_id}.vec_width", 1))
                unroll = int(sched.get(f"{st.node_id}.unroll", 1))
                fast_math = sched.get(f"{st.node_id}.math_mode", "ieee") == "fast"

                atomic_stores: List[Tuple[int, StoreStmt]] = [
                    (i_s, ist) for i_s, ist in enumerate(st.body)
                    if isinstance(ist, StoreStmt) and ist.is_atomic
                ]
                atomic_idx_map: Dict[int, int] = {i_s: ai for ai, (i_s, _) in enumerate(atomic_stores)}

                def build_rb_iter(
                    idx_expr: KExpr,
                    acc_prefix: str,
                    vec_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
                    collect_store: Optional[Dict[Tuple[str, Tuple[str, ...]], List[KExpr]]] = None,
                    lane_tag: str = "",
                ) -> List[KStmt]:
                    sub: List[KStmt] = []
                    vmap: Dict[str, KExpr] = {col_var: idx_expr}
                    for i_s, ist in enumerate(st.body):
                        if isinstance(ist, LetStmt):
                            vname = f"{ist.targets[0]}{lane_tag}"
                            dt = _infer_ml_scalar_dtype(ist.rhs, tp)
                            sub.append(KDeclScalar(vname, dt, _lower_expr(ist.rhs, tp, vmap, {}, fast_math, vec_subst)))
                            if lane_tag:
                                vmap[ist.targets[0]] = KVar(vname)
                        elif isinstance(ist, StoreStmt):
                            op = tp.output_map[ist.target]
                            val = (
                                _lower_int_expr(ist.rhs, tp, vmap, {}, fast_math, vec_subst)
                                if op.dtype == "i32" and (_is_int_expr(ist.rhs, tp) or _exact_i32_lit(ist.rhs) is not None)
                                else _lower_expr(ist.rhs, tp, vmap, {}, fast_math, vec_subst)
                            )
                            if ist.is_atomic:
                                ai = atomic_idx_map[i_s]
                                acc_nm = f"{acc_prefix}_{ai}{lane_tag}"
                                sub.append(KAssign(KVar(acc_nm), KBinOp("+", KVar(acc_nm), val)))
                            else:
                                keys = tuple(_idx_key(ix) for ix in ist.indices)
                                if collect_store is not None and (ist.target, keys) in collect_store:
                                    collect_store[(ist.target, keys)].append(val)
                                else:
                                    kidxs = [_lower_index_expr(ix, tp, vmap, {}, fast_math, vec_subst) for ix in ist.indices]
                                    sub.append(KStoreGmem(
                                        tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                                        val=val, dtype=op.dtype, is_atomic=False,
                                        ownership=OutputOwnership("row_1d_threads", blk, 1, 1, blk, False),
                                    ))
                    return sub

                def build_rb_scalar_loop() -> KLoop:
                    sc_body: List[KStmt] = []
                    for ai, _ in enumerate(atomic_stores):
                        sc_body.append(KDeclScalar(f"_acc_{st.node_id}_{ai}", "f32", KLit(0.0, "f32")))
                    rk_body: List[KStmt] = [
                        KDeclScalar(row_var, "i32", KBinOp("+", KVar("_r_base"), KVar("_rk"))),
                    ]
                    for v, dt in saved_vars:
                        rk_body.append(KDeclScalar(v, dt, KLoadSmem(f"_rb_{v}", None, KVar("_rk"))))
                    rk_body.extend(build_rb_iter(KVar(col_var), f"_acc_{st.node_id}"))
                    sc_body.append(KLoop("_rk", KLit(0, "i32"), KVar("_r_len"), KLit(1, "i32"), rk_body))
                    for ai, (_, ast) in enumerate(atomic_stores):
                        op = tp.output_map[ast.target]
                        kidxs = [_lower_index_expr(ix, tp, {col_var: KVar(col_var)}, {}, fast_math) for ix in ast.indices]
                        sc_body.append(KStoreGmem(
                            tensor=ast.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=KVar(f"_acc_{st.node_id}_{ai}"), dtype=op.dtype, is_atomic=True,
                            ownership=OutputOwnership("row_1d_threads", blk, 1, 1, blk, True),
                        ))
                    return KLoop(
                        var=col_var, start=KVar("tid"), end=KVar(col_bound), step=KLit(blk, "i32"),
                        body=sc_body, unroll=unroll,
                    )

                vec_info = _collect_stmts_contiguous_accesses(st.body, row_var, col_var, tp) if vec_w in (2, 4, 8) else None
                if vec_info is not None and (vec_info[0] or vec_info[1]) and _can_vec_width(tp, vec_info[0] + vec_info[1], vec_w):
                    in_acc, out_acc = vec_info
                    in_acc_1d = [(t, k) for t, k in in_acc if len(k) == 1]
                    in_acc_2d = [(t, k) for t, k in in_acc if len(k) == 2]
                    guard_name = f"al_{st.node_id}_{vec_w}"
                    vec_shift = vec_w.bit_length() - 1
                    al_cond = _build_vec_align_cond(tp, in_acc + out_acc, KVar("(u64)_r_base"), col_bound, vec_w)
                    body.append(KDeclScalar(guard_name, "bool", al_cond))

                    vec_body: List[KStmt] = []
                    lane_maps_1d: List[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = [{} for _ in range(vec_w)]
                    for a_idx, (tname, keys) in enumerate(in_acc_1d):
                        dst_names = [f"v1d_{st.node_id}_{a_idx}_{l}" for l in range(vec_w)]
                        vec_body.append(KVecLoadPack(
                            tensor=tname, base_offset_u64=KLit(0, "u64"), vec_idx=KVar(f"vidx_{st.node_id}"),
                            vec_width=vec_w, dst_vars=dst_names, aligned_guard=guard_name,
                            dtype=_tensor_dtype(tname, tp),
                        ))
                        for l in range(vec_w):
                            lane_maps_1d[l][(tname, keys)] = KVar(dst_names[l])
                    for ai, _ in enumerate(atomic_stores):
                        for l in range(vec_w):
                            vec_body.append(KDeclScalar(f"_acc_{st.node_id}_{ai}_l{l}", "f32", KLit(0.0, "f32")))

                    rk_vec_body: List[KStmt] = [
                        KDeclScalar(row_var, "i32", KBinOp("+", KVar("_r_base"), KVar("_rk"))),
                    ]
                    for v, dt in saved_vars:
                        rk_vec_body.append(KDeclScalar(v, dt, KLoadSmem(f"_rb_{v}", None, KVar("_rk"))))
                    lane_maps_2d: List[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = [dict(lane_maps_1d[l]) for l in range(vec_w)]
                    for a_idx, (tname, keys) in enumerate(in_acc_2d):
                        base_off = _tensor_row_base_u64(tname, keys, row_var, col_bound)
                        dst_names = [f"v2d_{st.node_id}_{a_idx}_{l}" for l in range(vec_w)]
                        rk_vec_body.append(KVecLoadPack(
                            tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vidx_{st.node_id}"),
                            vec_width=vec_w, dst_vars=dst_names, aligned_guard=guard_name,
                            dtype=_tensor_dtype(tname, tp),
                        ))
                        for l in range(vec_w):
                            lane_maps_2d[l][(tname, keys)] = KVar(dst_names[l])
                    out_collect: Dict[Tuple[str, Tuple[str, ...]], List[KExpr]] = {k: [] for k in out_acc}
                    for l in range(vec_w):
                        idx_l = KBinOp("+", KBinOp("*", KVar(f"vidx_{st.node_id}"), KLit(vec_w, "i32")), KLit(l, "i32"))
                        rk_vec_body.extend(build_rb_iter(idx_l, f"_acc_{st.node_id}", lane_maps_2d[l], out_collect, lane_tag=f"_l{l}"))
                    for (tname, keys), vals in out_collect.items():
                        base_off = _tensor_row_base_u64(tname, keys, row_var, col_bound)
                        rk_vec_body.append(KVecStorePack(
                            tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vidx_{st.node_id}"),
                            vec_width=vec_w, vals=vals, aligned_guard=guard_name,
                            ownership=OutputOwnership("row_1d_threads", blk, vec_w, 1, blk * vec_w, False),
                            dtype=_tensor_dtype(tname, tp),
                        ))
                    vec_body.append(KLoop("_rk", KLit(0, "i32"), KVar("_r_len"), KLit(1, "i32"), rk_vec_body))

                    for ai, (_, ast) in enumerate(atomic_stores):
                        op = tp.output_map[ast.target]
                        for l in range(vec_w):
                            idx_l = KBinOp("+", KBinOp("*", KVar(f"vidx_{st.node_id}"), KLit(vec_w, "i32")), KLit(l, "i32"))
                            kidxs = [_lower_index_expr(ix, tp, {col_var: idx_l}, {}, fast_math) for ix in ast.indices]
                            vec_body.append(KStoreGmem(
                                tensor=ast.target, offset_u64=_u64_offset(op.shape, kidxs),
                                val=KVar(f"_acc_{st.node_id}_{ai}_l{l}"), dtype=op.dtype, is_atomic=True,
                                ownership=OutputOwnership("row_1d_threads", blk, vec_w, 1, blk * vec_w, True),
                            ))

                    vec_loop = KLoop(
                        var=f"vidx_{st.node_id}", start=KVar("tid"),
                        end=KBinOp(">>", KVar(col_bound), KLit(vec_shift, "i32")),
                        step=KLit(blk, "i32"), body=vec_body, unroll=unroll,
                    )
                    body.append(KIf(KVar(guard_name), uniformity="ctaUniform", then_body=[vec_loop], else_body=[build_rb_scalar_loop()]))
                else:
                    body.append(build_rb_scalar_loop())

        else:
            p0_fast_default = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
            _gpu_ic_seq = [0]

            def _next_gpu_ic_tag(prefix: str) -> str:
                _gpu_ic_seq[0] += 1
                return f"_{prefix}{_gpu_ic_seq[0]}"

            def _lower_inline_contracts(
                expr_in: Expr,
                vmap_in: Dict[str, KExpr],
                out_s: List[KStmt],
                fast_m: bool = p0_fast_default,
                tag: str = "",
                ns_in: Optional[_NonScalarEnv] = None,
            ) -> Dict[str, KExpr]:
                cmap_out: Dict[str, KExpr] = {}
                for c_e in find_contracts_in_expr(expr_in):
                    if c_e.node_id in cmap_out:
                        continue
                    ci_c = tp.contracts[c_e.node_id]
                    d_nm = f"_dot_{c_e.node_id}{tag}"
                    if ci_c.is_sp24 or ci_c.has_operand_view or ci_c.has_sub_k or ci_c.has_k_gather:
                        out_s.extend(_emit_v052_scalar_contract_stmts(
                            c_e, ci_c, tp, vmap_in, d_nm, fast_m, ns=ns_in, loop_suffix=tag,
                        ))
                        cmap_out[c_e.node_id] = KVar(d_nm)
                        continue
                    out_s.append(KDeclScalar(d_nm, "f32", KLit(0.0, "f32")))
                    l_pref_e = [_resolve_nonscalar_expr(ix, tp, ns_in) for ix in ci_c.lhs_prefix_exprs] if ns_in is not None else ci_c.lhs_prefix_exprs
                    r_pref_e = [_resolve_nonscalar_expr(ix, tp, ns_in) for ix in ci_c.rhs_prefix_exprs] if ns_in is not None else ci_c.rhs_prefix_exprs
                    l_pref = _lower_prefix_kexprs(l_pref_e, tp, vmap_in, fast_m)
                    r_pref = _lower_prefix_kexprs(r_pref_e, tp, vmap_in, fast_m)
                    kk_v = f"_kk_{c_e.node_id}{tag}"
                    l_off = _u64_offset_with_k(tp.input_map[ci_c.lhs_tensor].shape, l_pref, ci_c.lhs_k_axis_resolved, KVar(kk_v))
                    r_off = _u64_offset_with_k(tp.input_map[ci_c.rhs_tensor].shape, r_pref, ci_c.rhs_k_axis_resolved, KVar(kk_v))
                    out_s.append(KLoop(kk_v, KLit(0, "i32"), _k_dim_kexpr(ci_c.k_dim), KLit(1, "i32"), [
                        KAssign(KVar(d_nm), KFma(
                            KLoadGmem(ci_c.lhs_tensor, l_off, dtype=tp.input_map[ci_c.lhs_tensor].dtype),
                            KLoadGmem(ci_c.rhs_tensor, r_off, dtype=tp.input_map[ci_c.rhs_tensor].dtype),
                            KVar(d_nm),
                        )),
                    ], unroll=4, dot_k_chunk=1))
                    cmap_out[c_e.node_id] = KVar(d_nm)
                return cmap_out

            def _lower_outer_stmts_gpu(stmts_in: List[Stmt], out_s: List[KStmt], in_row_valid_guard: bool = False) -> None:
                for st in stmts_in:
                    if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                        _emit_fold_stmt(st, out_s)

                    elif isinstance(st, LetStmt):
                        if _bind_nonscalar_let(st.targets[0], st.rhs, tp, ns):
                            continue
                        p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                        rhs_res = _resolve_nonscalar_expr(st.rhs, tp, ns)
                        dt = _infer_ml_scalar_dtype(rhs_res, tp)
                        has_c_let = bool(find_contracts_in_expr(rhs_res))
                        if can_subwarp and not in_row_valid_guard and (_expr_has_index(rhs_res) or has_c_let):
                            def_lit = (
                                KLit(0, "i32") if dt == "i32"
                                else (KLit(0, "u32") if dt == "u32" else (KLit(False, "bool") if dt == "bool" else KLit(0.0, "f32")))
                            )
                            out_s.append(KDeclScalar(st.targets[0], dt, def_lit))
                            let_then: List[KStmt] = []
                            cmap_o = _lower_inline_contracts(rhs_res, {}, let_then, p0_fast, tag=_next_gpu_ic_tag("o"), ns_in=ns)
                            rhs_k = (
                                _lower_int_expr(rhs_res, tp, {}, cmap_o, p0_fast)
                                if dt in ("i32", "u32") and (_is_int_expr(rhs_res, tp) or _exact_i32_lit(rhs_res) is not None)
                                else _lower_expr(rhs_res, tp, {}, cmap_o, p0_fast)
                            )
                            let_then.append(KAssign(KVar(st.targets[0]), rhs_k))
                            out_s.append(KIf(
                                KVar("_row_valid"), uniformity="laneVarying",
                                then_body=let_then,
                            ))
                        else:
                            cmap_o = _lower_inline_contracts(rhs_res, {}, out_s, p0_fast, tag=_next_gpu_ic_tag("o"), ns_in=ns)
                            rhs_k = (
                                _lower_int_expr(rhs_res, tp, {}, cmap_o, p0_fast)
                                if dt in ("i32", "u32") and (_is_int_expr(rhs_res, tp) or _exact_i32_lit(rhs_res) is not None)
                                else _lower_expr(rhs_res, tp, {}, cmap_o, p0_fast)
                            )
                            out_s.append(KDeclScalar(st.targets[0], dt, rhs_k))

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
                            in_ns = ns.copy()

                            def _emit_inner_stmts(ist_list: List[Stmt], dst_s: List[KStmt], cur_vmap: Dict[str, KExpr]) -> None:
                                for ist in ist_list:
                                    if isinstance(ist, LetStmt):
                                        if _bind_nonscalar_let(ist.targets[0], ist.rhs, tp, in_ns):
                                            continue
                                        irhs = _resolve_nonscalar_expr(ist.rhs, tp, in_ns)
                                        cmap_i = _lower_inline_contracts(irhs, cur_vmap, dst_s, fast_math, lane_tag + _next_gpu_ic_tag("il"), ns_in=in_ns)
                                        vname = f"{ist.targets[0]}{lane_tag}"
                                        dt = _infer_ml_scalar_dtype(irhs, tp)
                                        dst_s.append(KDeclScalar(vname, dt,
                                                               _lower_expr(irhs, tp, cur_vmap, cmap_i, fast_math, vec_subst)))
                                        if lane_tag:
                                            cur_vmap[ist.targets[0]] = KVar(vname)
                                    elif isinstance(ist, StoreStmt):
                                        irhs = _resolve_nonscalar_expr(ist.rhs, tp, in_ns)
                                        cmap_i = _lower_inline_contracts(irhs, cur_vmap, dst_s, fast_math, lane_tag + _next_gpu_ic_tag("is"), ns_in=in_ns)
                                        op = tp.output_map[ist.target]
                                        val = (
                                            _lower_int_expr(irhs, tp, cur_vmap, cmap_i, fast_math, vec_subst)
                                            if op.dtype in ("i32", "u32") and (_is_int_expr(irhs, tp) or _exact_i32_lit(irhs) is not None)
                                            else _lower_expr(irhs, tp, cur_vmap, cmap_i, fast_math, vec_subst)
                                        )
                                        keys = tuple(_idx_key(ix) for ix in ist.indices)
                                        if collect_store is not None and not ist.is_atomic and (ist.target, keys) in collect_store:
                                            collect_store[(ist.target, keys)].append(val)
                                        else:
                                            kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, in_ns), tp, cur_vmap, cmap_i, fast_math, vec_subst) for ix in ist.indices]
                                            dst_s.append(KStoreGmem(
                                                tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                                                val=val, dtype=op.dtype, is_atomic=ist.is_atomic,
                                                ownership=OutputOwnership("row_1d_threads", blk, 1, 1, blk, ist.is_atomic),
                                            ))
                                    elif isinstance(ist, IfStmt):
                                        icond_r = _resolve_nonscalar_expr(ist.cond, tp, in_ns)
                                        cmap_ic = _lower_inline_contracts(icond_r, cur_vmap, dst_s, fast_math, lane_tag + _next_gpu_ic_tag("iif"), ns_in=in_ns)
                                        icond_k = _lower_expr(icond_r, tp, cur_vmap, cmap_ic, fast_math, vec_subst)
                                        t_sub: List[KStmt] = []
                                        e_sub: List[KStmt] = []
                                        _emit_inner_stmts(ist.then_body, t_sub, dict(cur_vmap))
                                        _emit_inner_stmts(ist.else_body, e_sub, dict(cur_vmap))
                                        dst_s.append(KIf(icond_k, uniformity="laneVarying", then_body=t_sub, else_body=e_sub))
                                    elif isinstance(ist, ParStmt):
                                        p_sub: List[KStmt] = []
                                        p_vm = dict(cur_vmap)
                                        p_vm[ist.var] = KVar(ist.var)
                                        _emit_inner_stmts(ist.body, p_sub, p_vm)
                                        dst_s.append(KLoop(
                                            var=ist.var, start=KLit(0, "i32"), end=KVar(ist.bound), step=KLit(1, "i32"),
                                            body=p_sub, unroll=1,
                                        ))

                            _emit_inner_stmts(st.body, sub, vmap)
                            return sub

                        has_in_contracts = bool(find_contracts_in_stmt(st))
                        has_in_wlut = _stmts_has_warp_lut(st.body) or any(isinstance(x, (WhileTileStmt, IfStmt)) for x in st.body)
                        par_start_k = KVar("_sub_lane") if can_subwarp else KVar("tid")
                        par_step_n = req_subwarp if can_subwarp else blk
                        vec_info = (
                            (
                                _collect_stmts_contiguous_accesses_nd(st.body, outer_var_set, col_var, tp)
                                if can_subwarp else _collect_stmts_contiguous_accesses(st.body, row_var, col_var, tp)
                            )
                            if ((is_1d_outer or can_subwarp) and vec_w in (2, 4, 8) and ns.is_empty() and not has_in_contracts and not has_in_wlut)
                            else None
                        )
                        par_work: List[KStmt] = []
                        if vec_info is not None and (vec_info[0] or vec_info[1]) and _can_vec_width(tp, vec_info[0] + vec_info[1], vec_w):
                            in_acc, out_acc = vec_info
                            guard_name = f"al_{st.node_id}_{vec_w}"
                            vec_shift = vec_w.bit_length() - 1
                            al_cond = (
                                _build_vec_align_cond_nd(tp, in_acc + out_acc, col_bound, vec_w)
                                if can_subwarp else _build_vec_align_cond(tp, in_acc + out_acc, KVar(f"(u64){row_var}"), col_bound, vec_w)
                            )
                            out_s.append(KDeclScalar(guard_name, "bool", al_cond))

                            vec_body: List[KStmt] = []
                            lane_maps = [{} for _ in range(vec_w)]
                            for a_idx, (tname, keys) in enumerate(in_acc):
                                base_off = (
                                    _tensor_row_base_u64_nd(tname, keys, tp)
                                    if can_subwarp else _tensor_row_base_u64(tname, keys, row_var, col_bound)
                                )
                                dst_names = [f"vi_{st.node_id}_{a_idx}_{l}" for l in range(vec_w)]
                                vec_body.append(KVecLoadPack(
                                    tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vidx_{st.node_id}"),
                                    vec_width=vec_w, dst_vars=dst_names, aligned_guard=guard_name,
                                    dtype=_tensor_dtype(tname, tp),
                                ))
                                for l in range(vec_w):
                                    lane_maps[l][(tname, keys)] = KVar(dst_names[l])

                            out_collect: Dict[Tuple[str, Tuple[str, ...]], List[KExpr]] = {k: [] for k in out_acc}
                            for l in range(vec_w):
                                idx_l = KBinOp("+", KBinOp("*", KVar(f"vidx_{st.node_id}"), KLit(vec_w, "i32")), KLit(l, "i32"))
                                vec_body.extend(build_inner_iter(idx_l, lane_maps[l], out_collect, lane_tag=f"_l{l}"))
                            for (tname, keys), vals in out_collect.items():
                                base_off = (
                                    _tensor_row_base_u64_nd(tname, keys, tp)
                                    if can_subwarp else _tensor_row_base_u64(tname, keys, row_var, col_bound)
                                )
                                vec_body.append(KVecStorePack(
                                    tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vidx_{st.node_id}"),
                                    vec_width=vec_w, vals=vals, aligned_guard=guard_name,
                                    ownership=OutputOwnership("row_1d_threads", par_step_n, vec_w, 1, par_step_n * vec_w, False),
                                    dtype=_tensor_dtype(tname, tp),
                                ))

                            vec_loop = KLoop(
                                var=f"vidx_{st.node_id}", start=par_start_k,
                                end=KBinOp(">>", KVar(col_bound), KLit(vec_shift, "i32")),
                                step=KLit(par_step_n, "i32"), body=vec_body, unroll=unroll,
                            )
                            scalar_loop = KLoop(
                                var=col_var, start=par_start_k, end=KVar(col_bound), step=KLit(par_step_n, "i32"),
                                body=build_inner_iter(KVar(col_var)), unroll=unroll,
                            )
                            par_work.append(KIf(KVar(guard_name), uniformity="ctaUniform", then_body=[vec_loop], else_body=[scalar_loop]))
                        else:
                            par_work.append(KLoop(
                                var=col_var, start=par_start_k, end=KVar(col_bound), step=KLit(par_step_n, "i32"),
                                body=build_inner_iter(KVar(col_var)), unroll=unroll,
                            ))
                        if can_subwarp and not in_row_valid_guard:
                            out_s.append(KIf(KVar("_row_valid"), uniformity="laneVarying", then_body=par_work))
                        else:
                            out_s.extend(par_work)

                    elif isinstance(st, StoreStmt):
                        p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                        op = tp.output_map[st.target]
                        srhs = _resolve_nonscalar_expr(st.rhs, tp, ns)
                        store_work: List[KStmt] = []
                        cmap_s = _lower_inline_contracts(srhs, {}, store_work, p0_fast, tag=_next_gpu_ic_tag("s"), ns_in=ns)
                        kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, ns), tp, {}, cmap_s, p0_fast) for ix in st.indices]
                        sval = (
                            _lower_int_expr(srhs, tp, {}, cmap_s, p0_fast)
                            if op.dtype in ("i32", "u32") and (_is_int_expr(srhs, tp) or _exact_i32_lit(srhs) is not None)
                            else _lower_expr(srhs, tp, {}, cmap_s, p0_fast)
                        )
                        store_work.append(KStoreGmem(
                            tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=sval,
                            dtype=op.dtype, is_atomic=st.is_atomic,
                            ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                        ))
                        if can_subwarp:
                            leader_c = (
                                KBinOp("==", KVar("_sub_lane"), KLit(0, "i32"))
                                if in_row_valid_guard
                                else KBinOp("&&", KVar("_row_valid"), KBinOp("==", KVar("_sub_lane"), KLit(0, "i32")))
                            )
                            out_s.append(KIf(leader_c, uniformity="laneVarying", then_body=store_work))
                        else:
                            out_s.append(KIf(KBinOp("==", KVar("tid"), KLit(0, "i32")), uniformity="laneVarying", then_body=store_work))

                    elif isinstance(st, IfStmt):
                        p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                        cond_res = _resolve_nonscalar_expr(st.cond, tp, ns)
                        if_work: List[KStmt] = []
                        cmap_c = _lower_inline_contracts(cond_res, {}, if_work, p0_fast, tag=_next_gpu_ic_tag("if"), ns_in=ns)
                        cond_k = _lower_expr(cond_res, tp, {}, cmap_c, p0_fast)
                        then_s: List[KStmt] = []
                        else_s: List[KStmt] = []
                        will_guard = bool(can_subwarp and not in_row_valid_guard)
                        _lower_outer_stmts_gpu(st.then_body, then_s, in_row_valid_guard=(in_row_valid_guard or will_guard))
                        _lower_outer_stmts_gpu(st.else_body, else_s, in_row_valid_guard=(in_row_valid_guard or will_guard))
                        if_work.append(KIf(cond_k, uniformity="laneVarying", then_body=then_s, else_body=else_s))
                        if will_guard:
                            out_s.append(KIf(KVar("_row_valid"), uniformity="laneVarying", then_body=if_work))
                        else:
                            out_s.extend(if_work)

                    elif isinstance(st, WhileTileStmt):
                        p0_fast = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
                        leader_cond = (
                            (
                                KBinOp("==", KVar("_sub_lane"), KLit(0, "i32"))
                                if in_row_valid_guard
                                else KBinOp("&&", KVar("_row_valid"), KBinOp("==", KVar("_sub_lane"), KLit(0, "i32")))
                            )
                            if can_subwarp
                            else KBinOp("==", KVar("tid"), KLit(0, "i32"))
                        )
                        def _lower_row_wt_stmts(wst_list: List[Stmt], vm: Dict[str, KExpr], ivs_w: Set[str]) -> List[KStmt]:
                            wout: List[KStmt] = []
                            wvm = dict(vm)
                            wivs = set(ivs_w)
                            for wst in wst_list:
                                if isinstance(wst, LetStmt):
                                    wrhs = _resolve_nonscalar_expr(wst.rhs, tp, ns)
                                    cmap_w = _lower_inline_contracts(wrhs, wvm, wout, p0_fast, tag=_next_gpu_ic_tag("w"), ns_in=ns)
                                    wdt = _infer_ml_scalar_dtype(wrhs, tp, int_vars=wivs)
                                    kw = (
                                        _lower_int_expr(wrhs, tp, wvm, cmap_w, p0_fast, int_vars=wivs)
                                        if wdt in ("i32", "u32")
                                        else _lower_expr(wrhs, tp, wvm, cmap_w, p0_fast, int_vars=wivs)
                                    )
                                    wout.append(KDeclScalar(wst.targets[0], wdt, kw))
                                    if wdt in ("i32", "u32"):
                                        wivs.add(wst.targets[0])
                                elif isinstance(wst, StoreStmt):
                                    op = tp.output_map[wst.target]
                                    wrhs = _resolve_nonscalar_expr(wst.rhs, tp, ns)
                                    wstore_b: List[KStmt] = []
                                    cmap_w = _lower_inline_contracts(wrhs, wvm, wstore_b, p0_fast, tag=_next_gpu_ic_tag("ws"), ns_in=ns)
                                    kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, ns), tp, wvm, cmap_w, p0_fast, int_vars=wivs) for ix in wst.indices]
                                    wval = (
                                        _lower_int_expr(wrhs, tp, wvm, cmap_w, p0_fast, int_vars=wivs)
                                        if op.dtype in ("i32", "u32") and (_is_int_expr(wrhs, tp, wivs) or _exact_i32_lit(wrhs) is not None)
                                        else _lower_expr(wrhs, tp, wvm, cmap_w, p0_fast, int_vars=wivs)
                                    )
                                    wstore_b.append(KStoreGmem(
                                        tensor=wst.target, offset_u64=_u64_offset(op.shape, kidxs),
                                        val=wval, dtype=op.dtype, is_atomic=wst.is_atomic,
                                        ownership=OutputOwnership("row_leader", 1, 1, 1, 1, wst.is_atomic),
                                    ))
                                    wout.append(KIf(leader_cond, uniformity="laneVarying", then_body=wstore_b))
                                elif isinstance(wst, WhileTileStmt):
                                    wout.extend(_lower_while_tile_kstmts(
                                        wst, tp, wvm, wivs,
                                        lambda ex, v_m, i_v: _lower_expr(_resolve_nonscalar_expr(ex, tp, ns), tp, v_m, {}, p0_fast, int_vars=i_v),
                                        lambda ex, v_m, i_v: _lower_int_expr(_resolve_nonscalar_expr(ex, tp, ns), tp, v_m, {}, p0_fast, int_vars=i_v),
                                        _lower_row_wt_stmts,
                                    ))
                                elif isinstance(wst, IfStmt):
                                    wcond_r = _resolve_nonscalar_expr(wst.cond, tp, ns)
                                    cmap_wc = _lower_inline_contracts(wcond_r, wvm, wout, p0_fast, tag=_next_gpu_ic_tag("wif"), ns_in=ns)
                                    wcond = _lower_expr(wcond_r, tp, wvm, cmap_wc, p0_fast, int_vars=wivs)
                                    wout.append(KIf(
                                        wcond, uniformity="laneVarying",
                                        then_body=_lower_row_wt_stmts(wst.then_body, wvm, wivs),
                                        else_body=_lower_row_wt_stmts(wst.else_body, wvm, wivs),
                                    ))
                            return wout
                        wt_stmts = _lower_while_tile_kstmts(
                            st, tp, {}, _collect_prog_int_vars(tp),
                            lambda ex, v_m, i_v: _lower_expr(_resolve_nonscalar_expr(ex, tp, ns), tp, v_m, {}, p0_fast, int_vars=i_v),
                            lambda ex, v_m, i_v: _lower_int_expr(_resolve_nonscalar_expr(ex, tp, ns), tp, v_m, {}, p0_fast, int_vars=i_v),
                            _lower_row_wt_stmts,
                        )
                        if st.carry_inits:
                            if can_subwarp and not in_row_valid_guard:
                                out_s.append(KIf(KVar("_row_valid"), uniformity="laneVarying", then_body=wt_stmts))
                            else:
                                out_s.extend(wt_stmts)
                        else:
                            out_s.append(KIf(leader_cond, uniformity="laneVarying", then_body=wt_stmts))

            _lower_outer_stmts_gpu(inner_body, body)

        body = _sink_tid0_only_loads(body)

        launch = LaunchMeta(
            target=target, grid_expr=(grid_x_expr, "1", "1"), block_dims=(blk, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=blk, uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs, warp_size=ws,
        )

    else:
        # CPU: OpenMP parallel over outer `par` loop(s)
        threads = int(sched.get(f"{p0.node_id}.threads", 16))
        if (
            not any(isinstance(st, ParStmt) for st in inner_body)
            and not any(isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) for st in inner_body)
            and _stmts_has_warp_lut(inner_body)
        ):
            innermost_par = outer_pars[-1]
            cur_loop_body = _lower_cpu_warp_lut_par(
                innermost_par.var, innermost_par.bound, inner_body, tp,
                ns=ns, is_omp=(len(outer_pars) == 1), omp_threads=threads if len(outer_pars) == 1 else 1,
            )
            for idx_op in range(len(outer_pars) - 2, -1, -1):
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
        row_body: List[KStmt] = []
        local_arr_subst: Dict[Tuple[str, Tuple[str, ...]], KExpr] = {}
        _cpu_ic_seq = [0]

        def _next_cpu_ic_tag(prefix: str) -> str:
            _cpu_ic_seq[0] += 1
            return f"_{prefix}{_cpu_ic_seq[0]}"

        def _lower_inline_contracts_cpu(
            expr_in: Expr,
            out_s: List[KStmt],
            vmap_in: Optional[Dict[str, KExpr]] = None,
            ns_in: Optional[_NonScalarEnv] = None,
            tag: str = "",
        ) -> Dict[str, KExpr]:
            vm = vmap_in if vmap_in is not None else {}
            cmap_out: Dict[str, KExpr] = {}
            for c_e in find_contracts_in_expr(expr_in):
                if c_e.node_id in cmap_out:
                    continue
                ci_c = tp.contracts[c_e.node_id]
                d_nm = f"_dot_{c_e.node_id}{tag}"
                if ci_c.is_sp24 or ci_c.has_operand_view or ci_c.has_sub_k or ci_c.has_k_gather:
                    out_s.extend(_emit_v052_scalar_contract_stmts(
                        c_e, ci_c, tp, vm, d_nm, False, ns=ns_in, loop_suffix=tag,
                    ))
                    cmap_out[c_e.node_id] = KVar(d_nm)
                    continue
                out_s.append(KDeclScalar(d_nm, "f32", KLit(0.0, "f32")))
                l_pref_e = [_resolve_nonscalar_expr(ix, tp, ns_in) for ix in ci_c.lhs_prefix_exprs] if ns_in is not None else ci_c.lhs_prefix_exprs
                r_pref_e = [_resolve_nonscalar_expr(ix, tp, ns_in) for ix in ci_c.rhs_prefix_exprs] if ns_in is not None else ci_c.rhs_prefix_exprs
                l_pref = _lower_prefix_kexprs(l_pref_e, tp, vm, False)
                r_pref = _lower_prefix_kexprs(r_pref_e, tp, vm, False)
                out_s.extend(_build_strided_dot_cpu_stmts(
                    acc_var=KVar(d_nm),
                    ci=ci_c,
                    tp=tp,
                    lhs_pref_k=l_pref,
                    rhs_pref_k=r_pref,
                    k_start_expr=KLit(0, "i32"),
                    k_len_expr=_k_dim_kexpr(ci_c.k_dim),
                    simd_width=8,
                    loop_var=f"_dk_{c_e.node_id}{tag}",
                ))
                cmap_out[c_e.node_id] = KVar(d_nm)
            return cmap_out

        def _lower_nonfold_outer_cpu(st: Stmt, out_s: List[KStmt]) -> None:
            if isinstance(st, LetStmt):
                if _bind_nonscalar_let(st.targets[0], st.rhs, tp, ns):
                    return
                rhs_res = _resolve_nonscalar_expr(st.rhs, tp, ns)
                cmap_o = _lower_inline_contracts_cpu(rhs_res, out_s, ns_in=ns, tag=_next_cpu_ic_tag("o"))
                dt_o = _infer_ml_scalar_dtype(rhs_res, tp)
                rhs_k = (
                    _lower_int_expr(rhs_res, tp, {}, cmap_o, False, local_arr_subst)
                    if dt_o in ("i32", "u32") and (_is_int_expr(rhs_res, tp) or _exact_i32_lit(rhs_res) is not None)
                    else _lower_expr(rhs_res, tp, {}, cmap_o, False, local_arr_subst)
                )
                out_s.append(KDeclScalar(st.targets[0], dt_o, rhs_k))
            elif isinstance(st, ParStmt):
                if _stmts_has_warp_lut(st.body) and not _has_nested_par_with_warp_lut(st.body):
                    out_s.extend(_lower_cpu_warp_lut_par(
                        st.var, st.bound, st.body, tp, ns=ns, local_arr_subst=local_arr_subst,
                    ))
                    return
                inner: List[KStmt] = []
                in_ns = ns.copy()

                def _emit_inner_cpu(ist_list: List[Stmt], dst_s: List[KStmt]) -> None:
                    for ist in ist_list:
                        if isinstance(ist, LetStmt):
                            if _bind_nonscalar_let(ist.targets[0], ist.rhs, tp, in_ns):
                                continue
                            irhs = _resolve_nonscalar_expr(ist.rhs, tp, in_ns)
                            cmap_i = _lower_inline_contracts_cpu(irhs, dst_s, ns_in=in_ns, tag=_next_cpu_ic_tag("i"))
                            dst_s.append(KDeclScalar(ist.targets[0], _infer_ml_scalar_dtype(irhs, tp), _lower_expr(irhs, tp, {}, cmap_i, False, local_arr_subst)))
                        elif isinstance(ist, StoreStmt):
                            op = tp.output_map[ist.target]
                            irhs = _resolve_nonscalar_expr(ist.rhs, tp, in_ns)
                            cmap_i = _lower_inline_contracts_cpu(irhs, dst_s, ns_in=in_ns, tag=_next_cpu_ic_tag("i"))
                            kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, in_ns), tp, {}, cmap_i, False, local_arr_subst) for ix in ist.indices]
                            ival = (
                                _lower_int_expr(irhs, tp, {}, cmap_i, False, local_arr_subst)
                                if op.dtype in ("i32", "u32") and (_is_int_expr(irhs, tp) or _exact_i32_lit(irhs) is not None)
                                else _lower_expr(irhs, tp, {}, cmap_i, False, local_arr_subst)
                            )
                            dst_s.append(KStoreGmem(
                                tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                                val=ival,
                                dtype=op.dtype, is_atomic=ist.is_atomic,
                                ownership=OutputOwnership("row_1d_threads", 1, 1, 1, 1, ist.is_atomic),
                            ))
                        elif isinstance(ist, IfStmt):
                            icond_r = _resolve_nonscalar_expr(ist.cond, tp, in_ns)
                            cmap_ic = _lower_inline_contracts_cpu(icond_r, dst_s, ns_in=in_ns, tag=_next_cpu_ic_tag("iif"))
                            icond_k = _lower_expr(icond_r, tp, {}, cmap_ic, False, local_arr_subst)
                            t_sub: List[KStmt] = []
                            e_sub: List[KStmt] = []
                            _emit_inner_cpu(ist.then_body, t_sub)
                            _emit_inner_cpu(ist.else_body, e_sub)
                            dst_s.append(KIf(icond_k, uniformity="laneVarying", then_body=t_sub, else_body=e_sub))
                        elif isinstance(ist, ParStmt):
                            p_sub: List[KStmt] = []
                            _emit_inner_cpu(ist.body, p_sub)
                            dst_s.append(KLoop(
                                var=ist.var, start=KLit(0, "i32"), end=KVar(ist.bound), step=KLit(1, "i32"),
                                body=p_sub, unroll=1,
                            ))

                _emit_inner_cpu(st.body, inner)
                out_s.append(KLoop(
                    var=st.var, start=KLit(0, "i32"), end=KVar(st.bound), step=KLit(1, "i32"),
                    body=inner, unroll=1,
                ))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                srhs = _resolve_nonscalar_expr(st.rhs, tp, ns)
                cmap_s = _lower_inline_contracts_cpu(srhs, out_s, ns_in=ns, tag=_next_cpu_ic_tag("s"))
                kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, ns), tp, {}, cmap_s, False, local_arr_subst) for ix in st.indices]
                sval = (
                    _lower_int_expr(srhs, tp, {}, cmap_s, False, local_arr_subst)
                    if op.dtype in ("i32", "u32") and (_is_int_expr(srhs, tp) or _exact_i32_lit(srhs) is not None)
                    else _lower_expr(srhs, tp, {}, cmap_s, False, local_arr_subst)
                )
                out_s.append(KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=sval,
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                ))
            elif isinstance(st, IfStmt):
                cond_res = _resolve_nonscalar_expr(st.cond, tp, ns)
                cmap_c = _lower_inline_contracts_cpu(cond_res, out_s, ns_in=ns, tag=_next_cpu_ic_tag("if"))
                cond_k = _lower_expr(cond_res, tp, {}, cmap_c, False, local_arr_subst)
                then_s: List[KStmt] = []
                else_s: List[KStmt] = []
                for tst in st.then_body:
                    _lower_nonfold_outer_cpu(tst, then_s)
                for est in st.else_body:
                    _lower_nonfold_outer_cpu(est, else_s)
                out_s.append(KIf(cond_k, uniformity="laneVarying", then_body=then_s, else_body=else_s))
            elif isinstance(st, WhileTileStmt):
                def _lower_cpu_row_wt(wst_list: List[Stmt], vm: Dict[str, KExpr], ivs_w: Set[str]) -> List[KStmt]:
                    wout: List[KStmt] = []
                    wvm = dict(vm)
                    wivs = set(ivs_w)
                    for wst in wst_list:
                        if isinstance(wst, LetStmt):
                            wrhs = _resolve_nonscalar_expr(wst.rhs, tp, ns)
                            cmap_w = _lower_inline_contracts_cpu(wrhs, wout, vmap_in=wvm, ns_in=ns, tag=_next_cpu_ic_tag("w"))
                            wdt = _infer_ml_scalar_dtype(wrhs, tp, int_vars=wivs)
                            kw = (
                                _lower_int_expr(wrhs, tp, wvm, cmap_w, False, local_arr_subst, wivs)
                                if wdt in ("i32", "u32")
                                else _lower_expr(wrhs, tp, wvm, cmap_w, False, local_arr_subst, wivs)
                            )
                            wout.append(KDeclScalar(wst.targets[0], wdt, kw))
                            if wdt in ("i32", "u32"):
                                wivs.add(wst.targets[0])
                        elif isinstance(wst, StoreStmt):
                            op = tp.output_map[wst.target]
                            wrhs = _resolve_nonscalar_expr(wst.rhs, tp, ns)
                            cmap_w = _lower_inline_contracts_cpu(wrhs, wout, vmap_in=wvm, ns_in=ns, tag=_next_cpu_ic_tag("ws"))
                            kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, ns), tp, wvm, cmap_w, False, local_arr_subst, wivs) for ix in wst.indices]
                            wval = (
                                _lower_int_expr(wrhs, tp, wvm, cmap_w, False, local_arr_subst, wivs)
                                if op.dtype in ("i32", "u32") and (_is_int_expr(wrhs, tp, wivs) or _exact_i32_lit(wrhs) is not None)
                                else _lower_expr(wrhs, tp, wvm, cmap_w, False, local_arr_subst, wivs)
                            )
                            wout.append(KStoreGmem(
                                tensor=wst.target, offset_u64=_u64_offset(op.shape, kidxs),
                                val=wval, dtype=op.dtype, is_atomic=wst.is_atomic,
                                ownership=OutputOwnership("row_leader", 1, 1, 1, 1, wst.is_atomic),
                            ))
                        elif isinstance(wst, WhileTileStmt):
                            wout.extend(_lower_while_tile_kstmts(
                                wst, tp, wvm, wivs,
                                lambda ex, v_m, i_v: _lower_expr(_resolve_nonscalar_expr(ex, tp, ns), tp, v_m, {}, False, local_arr_subst, i_v),
                                lambda ex, v_m, i_v: _lower_int_expr(_resolve_nonscalar_expr(ex, tp, ns), tp, v_m, {}, False, local_arr_subst, i_v),
                                _lower_cpu_row_wt,
                            ))
                        elif isinstance(wst, IfStmt):
                            wcond_r = _resolve_nonscalar_expr(wst.cond, tp, ns)
                            cmap_wc = _lower_inline_contracts_cpu(wcond_r, wout, vmap_in=wvm, ns_in=ns, tag=_next_cpu_ic_tag("wif"))
                            wcond = _lower_expr(wcond_r, tp, wvm, cmap_wc, False, local_arr_subst, wivs)
                            wout.append(KIf(
                                wcond, uniformity="laneVarying",
                                then_body=_lower_cpu_row_wt(wst.then_body, wvm, wivs),
                                else_body=_lower_cpu_row_wt(wst.else_body, wvm, wivs),
                            ))
                    return wout
                out_s.extend(_lower_while_tile_kstmts(
                    st, tp, {}, _collect_prog_int_vars(tp),
                    lambda ex, v_m, i_v: _lower_expr(_resolve_nonscalar_expr(ex, tp, ns), tp, v_m, {}, False, local_arr_subst, i_v),
                    lambda ex, v_m, i_v: _lower_int_expr(_resolve_nonscalar_expr(ex, tp, ns), tp, v_m, {}, False, local_arr_subst, i_v),
                    _lower_cpu_row_wt,
                ))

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
                    tk_ns = ns.copy()
                    for bst in f.body_stmts:
                        assert isinstance(bst, LetStmt)
                        if bst.targets[0] in absent_lets_tk:
                            continue
                        if _bind_nonscalar_let(bst.targets[0], bst.rhs, tp, tk_ns):
                            continue
                        brhs = _resolve_nonscalar_expr(bst.rhs, tp, tk_ns)
                        tk_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(brhs, tp), _lower_expr(brhs, tp, {}, {}, fast_math, local_arr_subst)))
                    ins_stmts: List[KStmt] = [
                        KDeclScalar("_tk_v", "f32", _lower_expr(_resolve_nonscalar_expr(tk_res, tp, tk_ns), tp, {}, {}, fast_math, local_arr_subst)),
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
                f_ns = ns.copy()
                for bst in f.body_stmts:
                    assert isinstance(bst, LetStmt)
                    if bst.targets[0] in absent_lets_cpu1:
                        continue
                    if _bind_nonscalar_let(bst.targets[0], bst.rhs, tp, f_ns):
                        continue
                    brhs = _resolve_nonscalar_expr(bst.rhs, tp, f_ns)
                    fbody.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(brhs, tp), _lower_expr(brhs, tp, {}, {}, fast_math, local_arr_subst)))
                comp_exprs = _monoid_component_inputs(res_unwrapped_cpu1, minfo)
                comp_guards_c = [_unwrap_absent_mask(ce, absent_lets_cpu1) for ce in comp_exprs]
                if whole_act_cpu1 is None and all(cg is None for cg, _ in comp_guards_c):
                    src_vars: List[KExpr] = []
                    for comp, (_, ce_in) in zip(minfo.components, comp_guards_c):
                        kv = _lower_expr(_resolve_nonscalar_expr(ce_in, tp, f_ns), tp, {}, {}, fast_math, local_arr_subst)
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
                        kv = _lower_expr(_resolve_nonscalar_expr(ce_in, tp, f_ns), tp, {}, {}, fast_math, local_arr_subst)
                        c_src = _monoid_comp_src_kexprs(comp, kv, KVar(f.var))
                        comb_st = KMonoidCombine(c_minfo, c_sv, c_src, fast_math=False)
                        if eff_c is not None:
                            fbody.append(KIf(_lower_expr(_resolve_nonscalar_expr(eff_c, tp, f_ns), tp, {}, {}, fast_math, local_arr_subst), uniformity="laneVarying", then_body=[comb_st]))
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
            else:
                _lower_nonfold_outer_cpu(st, row_body)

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
    elif isinstance(e, BitOpExpr):
        for a in e.args:
            out.update(_free_vars_expr(a))
    elif isinstance(e, BinOp):
        out.update(_free_vars_expr(e.lhs))
        out.update(_free_vars_expr(e.rhs))
    elif isinstance(e, MaskExpr):
        out.update(_free_vars_expr(e.cond))
        out.update(_free_vars_expr(e.true_val))
        out.update(_free_vars_expr(e.false_val))
    elif isinstance(e, LetExpr):
        bound_l: Set[str] = set()
        for st in e.stmts:
            out.update(_free_vars_expr(st.rhs) - bound_l)
            bound_l.update(st.targets)
        out.update(_free_vars_expr(e.result) - bound_l)
    elif isinstance(e, ClampExpr):
        out.update(_free_vars_expr(e.expr))
        out.update(_free_vars_expr(e.lo))
        out.update(_free_vars_expr(e.hi))
    elif isinstance(e, SafeIdxExpr):
        out.update(_free_vars_expr(e.expr))
    elif isinstance(e, GatherExpr):
        for ix in e.indices:
            out.update(_free_vars_expr(ix))
    elif isinstance(e, RandExpr):
        out.update(_free_vars_expr(e.seed))
        out.update(_free_vars_expr(e.stream))
        out.update(_free_vars_expr(e.step))
    elif isinstance(e, PopOpExpr):
        if e.arg is not None:
            out.update(_free_vars_expr(e.arg))
    elif isinstance(e, OracleCallExpr):
        out.update(_free_vars_expr(e.arg))
    elif isinstance(e, (ContractExpr, OuterExpr)):
        out.update(_free_vars_expr(e.lhs))
        out.update(_free_vars_expr(e.rhs))
    elif isinstance(e, ContractSp24Expr):
        out.update(_free_vars_expr(e.a_nz))
        out.update(_free_vars_expr(e.a_meta))
        out.update(_free_vars_expr(e.b))
    elif isinstance(e, BlockScaleExpr):
        out.update(_free_vars_expr(e.expr))
        out.update(_free_vars_expr(e.scale))
    elif isinstance(e, SliceRange):
        if e.start is not None:
            out.update(_free_vars_expr(e.start))
        if e.stop is not None:
            out.update(_free_vars_expr(e.stop))
        if e.step is not None:
            out.update(_free_vars_expr(e.step))
    elif isinstance(e, SortExpr):
        out.update(_free_vars_expr(e.expr))
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            out.update(_free_vars_expr(el))
    return out


def _resolve_2axis_contract(
    ci: ContractInfo,
    axis0_var: str,
    axis1_var: str,
    local_dep_vars: Optional[Dict[str, Set[str]]] = None,
    unhoisted_locals: Optional[Set[str]] = None,
) -> Tuple[bool, bool, str, List[Expr], str, List[Expr]]:
    """Classify how a typed `ContractInfo` (rank >= 2) maps onto two tiled axes `(axis0_var, axis1_var)`.

    Returns `(separable, swapped, a_tensor, a_prefix_exprs, b_tensor, b_prefix_exprs)` where:
      - `a_*` depends at most on `axis0_var` (and batch vars), tiled along `sA`,
      - `b_*` depends at most on `axis1_var` (and batch vars), tiled along `sB`,
      - `swapped=True` means `a_*` came from `ci.rhs_*` and `b_*` came from `ci.lhs_*`.
    Expands transitive dependencies of local `let` bindings (e.g., MoE `let e = clamp_idx(expert_ids[t], E)`)
    and marks any contraction referencing an unhoisted per-element local variable as non-separable!
    """
    raw_lhs: Set[str] = set()
    for ix in ci.lhs_prefix_exprs:
        raw_lhs.update(_free_vars_expr(ix))
    raw_rhs: Set[str] = set()
    for ix in ci.rhs_prefix_exprs:
        raw_rhs.update(_free_vars_expr(ix))
    if unhoisted_locals and ((raw_lhs & unhoisted_locals) or (raw_rhs & unhoisted_locals)):
        return False, False, ci.lhs_tensor, ci.lhs_prefix_exprs, ci.rhs_tensor, ci.rhs_prefix_exprs
    lhs_vars: Set[str] = set(raw_lhs)
    rhs_vars: Set[str] = set(raw_rhs)
    if local_dep_vars:
        for v in list(raw_lhs):
            lhs_vars.update(local_dep_vars.get(v, ()))
        for v in list(raw_rhs):
            rhs_vars.update(local_dep_vars.get(v, ()))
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
        elif isinstance(e, LetExpr):
            for st in e.stmts:
                visit_e(st.rhs)
            visit_e(e.result)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                visit_e(el)

    for st in stmts:
        if isinstance(st, LetStmt):
            visit_e(st.rhs)
    visit_e(result)
    return found


def _canonical_contract_key(
    c: ContractExpr, ci: ContractInfo, col_var: str
) -> Tuple[str, Tuple[str, ...], str, Tuple[str, ...], str]:
    """Canonical key for deduplicating identical `contract(A[...], B[...]^T)` across folds & inner `par`s."""
    def _norm_idx(ix: Optional[Expr]) -> str:
        if ix is None:
            return ":"
        if isinstance(ix, VarRef):
            return "__COL__" if ix.name == col_var else f"v:{ix.name}"
        return repr(ix)
    return (
        ci.lhs_tensor,
        tuple(_norm_idx(ix) for ix in c.lhs.indices),
        ci.rhs_tensor,
        tuple(_norm_idx(ix) for ix in c.rhs.indices),
        ci.k_dim,
    )


def _emit_inline_contract_stmts(
    c: ContractExpr,
    ci: ContractInfo,
    tp: TypedProgram,
    vmap: Dict[str, KExpr],
    target: str,
    acc_name: str,
    fast_math: bool,
    simd_w: int = 8,
    unroll_k: int = 4,
) -> List[KStmt]:
    """Lower a single `contract(A[..., :, ...], B[..., :, ...])` into `acc_name` (f32 scalar)."""
    if ci.is_sp24 or ci.has_operand_view or ci.has_sub_k or ci.has_k_gather:
        return _emit_v052_scalar_contract_stmts(
            c, ci, tp, vmap, acc_name, fast_math if target != "cpu" else False, loop_suffix=f"_{acc_name}",
        )
    lhs_p = tp.input_map[ci.lhs_tensor]
    rhs_p = tp.input_map[ci.rhs_tensor]
    lhs_pref = [_lower_index_expr(ix, tp, vmap, {}, fast_math) for ix in ci.lhs_prefix_exprs]
    rhs_pref = [_lower_index_expr(ix, tp, vmap, {}, fast_math) for ix in ci.rhs_prefix_exprs]
    k_dim_e = _k_dim_kexpr(ci.k_dim)
    stmts: List[KStmt] = [KDeclScalar(acc_name, "f32", KLit(0.0, "f32"))]
    if target == "cpu":
        stmts.extend(_build_strided_dot_cpu_stmts(
            acc_var=KVar(acc_name),
            ci=ci,
            tp=tp,
            lhs_pref_k=lhs_pref,
            rhs_pref_k=rhs_pref,
            k_start_expr=KLit(0, "i32"),
            k_len_expr=k_dim_e,
            simd_width=simd_w,
            loop_var=f"_ck_{acc_name}",
        ))
    else:
        kv = f"_ck_{acc_name}"
        la_off = _u64_offset_with_k(lhs_p.shape, lhs_pref, ci.lhs_k_axis_resolved, KVar(kv))
        rb_off = _u64_offset_with_k(rhs_p.shape, rhs_pref, ci.rhs_k_axis_resolved, KVar(kv))
        ld_a: KExpr = KLoadGmem(ci.lhs_tensor, la_off, dtype=lhs_p.dtype)
        ld_b: KExpr = KLoadGmem(ci.rhs_tensor, rb_off, dtype=rhs_p.dtype)
        if lhs_p.dtype in ("i8", "u8"):
            ld_a = KUnOp("f32", ld_a)
        if rhs_p.dtype in ("i8", "u8"):
            ld_b = KUnOp("f32", ld_b)
        stmts.append(KLoop(
            var=kv, start=KLit(0, "i32"), end=k_dim_e, step=KLit(1, "i32"),
            body=[KAssign(KVar(acc_name), KFma(ld_a, ld_b, KVar(acc_name)))],
            unroll=unroll_k,
        ))
    return stmts


def _lower_fused_gemm_row_epilogue(
    tp: TypedProgram,
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
    init_ns: Optional[_NonScalarEnv] = None,
    hw_info: Optional[GpuHardwareInfo] = None,
) -> KernelModule:
    """Pattern 2B: Generic Fused GEMM + Row-Reduction & Quantisation Epilogue.

    Supports any AST with 1+ outer `par` loops containing 1+ contracting `tile_fold`s
    (e.g. RMSNorm `Sum`, LayerNorm `Welford`/`Product`, per-token FP8/INT8 `Max` absmax
    scale, or combinations thereof) plus scalar epilogue stores (`Scale[m]`, `Rstd[m]`)
    and 0+ inner `par` epilogue loops (`Y[m, n] := ...`) over the same column dimension.

    Deduplicates identical contractions and uses a single-pass SMEM/stack row cache when
    `N <= cache_max_n` (1× GEMM FLOPs, zero global `[M, N]` intermediate), with automatic
    arbitrary-`N` streaming fallback and single-CTA row ownership (zero cross-CTA races).
    """
    prog = tp.program
    p0 = outer_pars[0]
    row_var = outer_pars[-1].var
    fast_math = sched.get(f"{p0.node_id}.math_mode", "ieee") == "fast"
    cache_max_n = int(sched.get(f"{p0.node_id}.cache_max_n", 4096))
    uses_atomic = any(
        isinstance(st, StoreStmt) and st.is_atomic
        for st in inner_body
    ) or any(
        isinstance(ist, StoreStmt) and ist.is_atomic
        for st in inner_body if isinstance(st, ParStmt) for ist in st.body
    )
    atomic_outputs = _collect_atomic_outputs(p0)

    # Identify the primary column dimension shared by contracting folds / inner `par`s
    col_bound: Optional[str] = None
    col_var_canon: str = "__col"
    for st in inner_body:
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and find_contracts_in_expr(st.rhs):
            col_bound = st.rhs.bound
            col_var_canon = st.rhs.var
            break
    if col_bound is None:
        raise BeanCompileError("Fused GEMM row-epilogue lowering requires at least one contracting tile_fold")

    # Collect unique canonical contractions whose column axis matches `col_bound`
    canon_contracts: List[Tuple[Tuple[str, Tuple[str, ...], str, Tuple[str, ...], str], ContractExpr, str]] = []
    canon_key_to_slot: Dict[Tuple[str, Tuple[str, ...], str, Tuple[str, ...], str], int] = {}
    contract_id_to_slot: Dict[str, int] = {}

    def _register_contracts_in(expr: Expr, cvar: str, cbound: str) -> None:
        if cbound != col_bound:
            return
        for c in find_contracts_in_expr(expr):
            ci = tp.contracts[c.node_id]
            key = _canonical_contract_key(c, ci, cvar)
            if key not in canon_key_to_slot:
                slot = len(canon_contracts)
                canon_key_to_slot[key] = slot
                canon_contracts.append((key, c, cvar))
            contract_id_to_slot[c.node_id] = canon_key_to_slot[key]

    for st in inner_body:
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            _register_contracts_in(st.rhs, st.rhs.var, st.rhs.bound)
        elif isinstance(st, ParStmt):
            for ist in st.body:
                if isinstance(ist, (LetStmt, StoreStmt)):
                    _register_contracts_in(ist.rhs, st.var, st.bound)

    n_unique_c = len(canon_contracts)
    # Cap per-contract SMEM cache so total dynamic SMEM stays well within hardware limits (<= 32 KiB)
    eff_cache_n = cache_max_n
    if target in ("cuda", "rocm") and eff_cache_n > 0 and n_unique_c > 0:
        max_elems_total = 8192  # 32 KiB f32 fits comfortably even on 48 KiB sm_61 Pascal!
        eff_cache_n = min(eff_cache_n, max_elems_total // n_unique_c)

    def _build_inner_stmts(
        use_cache: bool,
        is_gpu: bool,
        blk: int,
        ws: int,
        unroll: int,
        simd_w: int,
        tag: str,
    ) -> List[KStmt]:
        out: List[KStmt] = []
        # Step 0: If cached, cooperatively compute each unique contract ONCE across 0..col_bound
        if use_cache and eff_cache_n > 0:
            for slot, (_, c_rep, c_var_rep) in enumerate(canon_contracts):
                ci = tp.contracts[c_rep.node_id]
                nv = f"_cn_{slot}_{tag}"
                acc_nm = f"_cg_{slot}_{tag}"
                vmap_c = {c_var_rep: KVar(nv)}
                c_body = _emit_inline_contract_stmts(
                    c_rep, ci, tp, vmap_c, target, acc_nm, fast_math, simd_w=simd_w, unroll_k=unroll,
                )
                if is_gpu:
                    c_body.append(KStoreSmem(
                        f"sGemm_{slot}", None, KVar(nv), KVar(acc_nm),
                        coop_threads=blk, coop_elems=eff_cache_n, dtype="f32",
                    ))
                    out.append(KLoop(nv, KVar("tid"), _k_dim_kexpr(col_bound), KLit(blk, "i32"), c_body, unroll=1))
                else:
                    c_body.append(KAssign(KArrayRef(f"_ybuf_{slot}", [KVar(nv)]), KVar(acc_nm)))
                    out.append(KLoop(nv, KLit(0, "i32"), _k_dim_kexpr(col_bound), KLit(1, "i32"), c_body, unroll=1))
            if is_gpu:
                out.append(KCtaBarrier())

        # Step 1: Execute `inner_body` in exact program order
        for st_idx, st in enumerate(inner_body):
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                minfo = tp.monoids[f.node_id]
                lse_fast = fast_math and ("OnlineLSE" in minfo.components)
                state_vars = [KVar(t) for t in st.targets]
                for i_t, tnm in enumerate(st.targets):
                    sdt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
                    out.append(KDeclScalar(tnm, sdt, None))
                out.append(KMonoidInit(minfo, state_vars))

                # Build fold iteration body
                f_body: List[KStmt] = []
                cmap_f: Dict[str, KExpr] = {}
                f_contracts = find_contracts_in_expr(f)
                for ci_idx, fc in enumerate(f_contracts):
                    if use_cache and fc.node_id in contract_id_to_slot:
                        sl = contract_id_to_slot[fc.node_id]
                        cmap_f[fc.node_id] = (
                            KLoadSmem(f"sGemm_{sl}", None, KVar(f.var), dtype="f32")
                            if is_gpu else KArrayRef(f"_ybuf_{sl}", [KVar(f.var)])
                        )
                    else:
                        acc_nm = f"_fc_{st_idx}_{ci_idx}_{tag}"
                        f_body.extend(_emit_inline_contract_stmts(
                            fc, tp.contracts[fc.node_id], tp, {}, target, acc_nm, fast_math, simd_w=simd_w, unroll_k=unroll,
                        ))
                        cmap_f[fc.node_id] = KVar(acc_nm)

                absent_lets_f = _collect_absent_lets(f.body_stmts)
                for bst in f.body_stmts:
                    assert isinstance(bst, LetStmt)
                    if bst.targets[0] in absent_lets_f:
                        continue
                    f_body.append(KDeclScalar(
                        bst.targets[0],
                        _infer_ml_scalar_dtype(bst.rhs, tp),
                        _lower_expr(bst.rhs, tp, {}, cmap_f, fast_math),
                    ))
                whole_act, res_unwrapped = _unwrap_absent_mask(f.result, absent_lets_f)
                comp_exprs = _monoid_component_inputs(res_unwrapped, minfo)
                comp_guards = [_unwrap_absent_mask(ce, absent_lets_f) for ce in comp_exprs]
                if whole_act is None and all(cg is None for cg, _ in comp_guards):
                    src_vars: List[KExpr] = []
                    for comp, (_, ce_in) in zip(minfo.components, comp_guards):
                        kv = _lower_expr(ce_in, tp, {}, cmap_f, fast_math)
                        src_vars.extend(_monoid_comp_src_kexprs(comp, kv, KVar(f.var)))
                    f_body.append(KMonoidCombine(minfo, state_vars, src_vars, fast_math=lse_fast))
                else:
                    pos_s = 0
                    for comp, (cg, ce_in) in zip(minfo.components, comp_guards):
                        eff_c = whole_act if cg is None else (cg if whole_act is None else BinOp("&&", whole_act, cg))
                        c_ar = _monoid_comp_state_arity(comp)
                        c_minfo = MonoidInfo(comp, (comp,), c_ar, 1)
                        c_sv = state_vars[pos_s : pos_s + c_ar]
                        pos_s += c_ar
                        kv = _lower_expr(ce_in, tp, {}, cmap_f, fast_math)
                        c_src = _monoid_comp_src_kexprs(comp, kv, KVar(f.var))
                        comb_st = KMonoidCombine(c_minfo, c_sv, c_src, fast_math=lse_fast)
                        if eff_c is not None:
                            f_body.append(KIf(_lower_expr(eff_c, tp, {}, cmap_f, fast_math), uniformity="laneVarying", then_body=[comb_st]))
                        else:
                            f_body.append(comb_st)

                if is_gpu:
                    red_mode_p2b = "warp_shfl" if blk <= ws else "smem_tree"
                    out.append(KLoop(
                        var=f.var, start=KVar("tid"), end=_k_dim_kexpr(f.bound), step=KLit(blk, "i32"),
                        body=f_body, unroll=1, fold_monoid=minfo.name, fold_chunk_size=blk,
                    ))
                    out.append(KBlockReduce(
                        monoid=minfo, state_vars=state_vars, smem_buf="sm_red",
                        blk_size=blk, reduce_mode=red_mode_p2b, fast_math=lse_fast, warp_size=ws,
                    ))
                else:
                    out.append(KLoop(
                        var=f.var, start=KLit(0, "i32"), end=_k_dim_kexpr(f.bound), step=KLit(1, "i32"),
                        body=f_body, unroll=1, fold_monoid=minfo.name, fold_chunk_size=1,
                    ))
            elif isinstance(st, LetStmt):
                out.append(KDeclScalar(
                    st.targets[0],
                    _infer_ml_scalar_dtype(st.rhs, tp),
                    _lower_expr(st.rhs, tp, {}, {}, fast_math),
                ))
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kidxs = [_lower_index_expr(ix, tp, {}, {}, fast_math) for ix in st.indices]
                st_k = KStoreGmem(
                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(st.rhs, tp, {}, {}, fast_math),
                    dtype=op.dtype, is_atomic=st.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, st.is_atomic),
                )
                if is_gpu:
                    out.append(KIf(KBinOp("==", KVar("tid"), KLit(0, "i32")), uniformity="laneVarying", then_body=[st_k]))
                else:
                    out.append(st_k)
            elif isinstance(st, ParStmt):
                p_body: List[KStmt] = []
                cmap_p: Dict[str, KExpr] = {}
                p_contracts: List[ContractExpr] = []
                for ist in st.body:
                    if isinstance(ist, (LetStmt, StoreStmt)):
                        p_contracts.extend(find_contracts_in_expr(ist.rhs))
                for ci_idx, pc in enumerate(p_contracts):
                    if pc.node_id in cmap_p:
                        continue
                    if use_cache and pc.node_id in contract_id_to_slot:
                        sl = contract_id_to_slot[pc.node_id]
                        cmap_p[pc.node_id] = (
                            KLoadSmem(f"sGemm_{sl}", None, KVar(st.var), dtype="f32")
                            if is_gpu else KArrayRef(f"_ybuf_{sl}", [KVar(st.var)])
                        )
                    else:
                        acc_nm = f"_pc_{st_idx}_{ci_idx}_{tag}"
                        p_body.extend(_emit_inline_contract_stmts(
                            pc, tp.contracts[pc.node_id], tp, {}, target, acc_nm, fast_math, simd_w=simd_w, unroll_k=unroll,
                        ))
                        cmap_p[pc.node_id] = KVar(acc_nm)
                for ist in st.body:
                    if isinstance(ist, LetStmt):
                        p_body.append(KDeclScalar(
                            ist.targets[0],
                            _infer_ml_scalar_dtype(ist.rhs, tp),
                            _lower_expr(ist.rhs, tp, {}, cmap_p, fast_math),
                        ))
                    elif isinstance(ist, StoreStmt):
                        op = tp.output_map[ist.target]
                        kidxs = [_lower_index_expr(ix, tp, {}, cmap_p, fast_math) for ix in ist.indices]
                        p_body.append(KStoreGmem(
                            tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=_lower_expr(ist.rhs, tp, {}, cmap_p, fast_math),
                            dtype=op.dtype, is_atomic=ist.is_atomic,
                            ownership=OutputOwnership("row_block_cols", blk if is_gpu else 1, 1, 1, blk if is_gpu else 1, ist.is_atomic),
                        ))
                if is_gpu:
                    out.append(KLoop(
                        var=st.var, start=KVar("tid"), end=_k_dim_kexpr(st.bound), step=KLit(blk, "i32"),
                        body=p_body, unroll=1,
                    ))
                else:
                    out.append(KLoop(
                        var=st.var, start=KLit(0, "i32"), end=_k_dim_kexpr(st.bound), step=KLit(1, "i32"),
                        body=p_body, unroll=1,
                    ))
        return out

    body: List[KStmt] = []
    if target in ("cuda", "rocm"):
        ws = int(sched.get(f"{p0.node_id}.wave_size", 64)) if target == "rocm" else 32
        default_blk_p2b = ws if (col_bound.isdigit() and int(col_bound) <= 128) else 256
        blk = int(sched.get(f"{p0.node_id}.block_size", default_blk_p2b))
        if col_bound.isdigit() and int(col_bound) <= 128 and f"{p0.node_id}.block_size" not in sched:
            blk = ws
        unroll = int(sched.get(f"{p0.node_id}.unroll", 4))
        max_ar = max(
            (tp.monoids[st.rhs.node_id].state_arity for st in inner_body if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr)),
            default=1,
        )
        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
        body.append(KDeclSmem("sm_red", "f32", elems_per_stage=max(1, max_ar * max(1, blk)), stages=1, dynamic=False))
        if eff_cache_n > 0:
            for slot in range(n_unique_c):
                body.append(KDeclSmem(f"sGemm_{slot}", "f32", elems_per_stage=eff_cache_n, stages=1, dynamic=True))

        if len(outer_pars) == 1:
            body.append(KDeclScalar(outer_pars[0].var, "i32", KVar("blockIdx.x")))
            body.append(KEarlyReturn(KBinOp(">=", KVar(outer_pars[0].var), _k_dim_kexpr(outer_pars[0].bound)), uniformity="ctaUniform"))
            grid_x_expr = outer_pars[0].bound
        else:
            tot_kexpr: KExpr = _k_dim_kexpr(outer_pars[0].bound)
            for opar in outer_pars[1:]:
                tot_kexpr = KBinOp("*", tot_kexpr, _k_dim_kexpr(opar.bound))
            body.append(KDeclScalar("_flat_bid", "i32", KVar("blockIdx.x")))
            body.append(KDeclScalar("_total_blks", "i32", tot_kexpr))
            body.append(KEarlyReturn(KBinOp(">=", KVar("_flat_bid"), KVar("_total_blks")), uniformity="ctaUniform"))
            body.append(KDeclScalar("_rem", "i32", KVar("_flat_bid")))
            for opar in reversed(outer_pars[1:]):
                body.append(KDeclScalar(opar.var, "i32", KBinOp("%", KVar("_rem"), _k_dim_kexpr(opar.bound))))
                body.append(KAssign(KVar("_rem"), KBinOp("/", KVar("_rem"), _k_dim_kexpr(opar.bound))))
            body.append(KDeclScalar(outer_pars[0].var, "i32", KVar("_rem")))
            grid_x_expr = " * ".join(opar.bound for opar in outer_pars)

        if eff_cache_n > 0:
            body.append(KIf(
                KBinOp("<=", _k_dim_kexpr(col_bound), KLit(eff_cache_n, "i32")),
                uniformity="ctaUniform",
                then_body=_build_inner_stmts(True, True, blk, ws, unroll, 1, "c"),
                else_body=_build_inner_stmts(False, True, blk, ws, unroll, 1, "s"),
            ))
        else:
            body.extend(_build_inner_stmts(False, True, blk, ws, unroll, 1, "s"))

        launch = LaunchMeta(
            target=target, grid_expr=(grid_x_expr, "1", "1"), block_dims=(blk, 1, 1),
            dynamic_smem_bytes=_compute_dyn_smem_bytes(body), threads_per_cta=blk,
            uses_atomic=uses_atomic, atomic_outputs=atomic_outputs, warp_size=ws,
        )
    else:
        threads = int(sched.get(f"{p0.node_id}.threads", 16))
        simd_w = int(sched.get(f"{p0.node_id}.simd_width", 8))
        row_body: List[KStmt] = []
        if eff_cache_n > 0:
            for slot in range(n_unique_c):
                row_body.append(KDeclArray(f"_ybuf_{slot}", "f32", [eff_cache_n]))
            row_body.append(KIf(
                KBinOp("<=", _k_dim_kexpr(col_bound), KLit(eff_cache_n, "i32")),
                uniformity="ctaUniform",
                then_body=_build_inner_stmts(True, False, 1, 32, 1, simd_w, "c"),
                else_body=_build_inner_stmts(False, False, 1, 32, 1, simd_w, "s"),
            ))
        else:
            row_body.extend(_build_inner_stmts(False, False, 1, 32, 1, simd_w, "s"))
        cur = row_body
        for idx_o, opar in enumerate(reversed(outer_pars)):
            is_outermost = (idx_o == len(outer_pars) - 1)
            cur = [KLoop(opar.var, KLit(0, "i32"), KVar(opar.bound), KLit(1, "i32"), cur, is_omp=is_outermost, omp_threads=threads if is_outermost else 1)]
        body.extend(cur)
        launch = LaunchMeta(
            target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=threads,
            uses_atomic=uses_atomic, atomic_outputs=atomic_outputs, warp_size=32,
        )

    return KernelModule(
        name=prog.name, target=target, program=prog,
        params=prog.all_params(), dim_args=tp.dims, launch=launch,
        body=body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )


def _lower_tiled_contract_fold(
    tp: TypedProgram,
    outer_pars: List[ParStmt],
    fold: TileFoldExpr,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
    hw_info: Optional[GpuHardwareInfo] = None,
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
    if minfo.topk_k is not None:
        raise BeanCompileError(f"TopK monoid {minfo.name!r} inside contracting tile_fold is not supported in native lowering")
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
        warps = int(sched.get(f"{p0.node_id}.warps", 4))
        thr = warps * ws
        bt = int(sched.get(f"{p0.node_id}.tile_m", 16))
        bv = int(sched.get(f"{fold.node_id}.tile_chunk", 32))
        stages = int(sched.get(f"{fold.node_id}.pipe_stages", 1))
        fast_math = sched.get(f"{fold.node_id}.math_mode", "ieee") == "fast"
        lse_fast = fast_math and ("OnlineLSE" in minfo.components)
        rpw = (bt + warps - 1) // warps
        vpl = (bv + ws - 1) // ws
        exact_bt = (bt % warps == 0)

        # General LICM: hoist read-only 1D loads indexed solely by `row_var` out of the `v0` loop!
        hoisted_1d = _collect_row_invariant_1d_loads(fold.body_stmts, fold.result, row_var, tp)

        # Check v0.3 Tensor Core MMA eligibility for Pattern 2 low-precision contracting folds
        # (supports arbitrary compatible tuple folds including softcap, Z-loss, ignore_index,
        # row-dependent pre-lets, auxiliary outputs, and BF16/FP16/FP8/INT8 contractions!)
        _p2_tc_1b = ("i8", "f8e4m3", "f8e5m2")
        _p2_tc_all = ("bf16", "f16", "i8", "f8e4m3", "f8e5m2")
        def _p2_tc_pair(la: str, rb: str) -> bool:
            return (la in _p2_tc_all and la == rb) or ({la, rb} <= {"f8e4m3", "f8e5m2"})

        p2_c0_id = contracts[0].node_id if contracts else ""
        p2_mma_mode = str(sched.get(f"{p2_c0_id}.mma_mode", "fma")) if p2_c0_id else "fma"
        p2_smem_prec = str(sched.get(f"{p2_c0_id}.smem_prec", "f32")) if p2_c0_id else "f32"
        p2_cta_order = str(sched.get(f"{p0.node_id}.cta_order", "row"))
        has_p2_1b = len(contracts) > 0 and any(tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype in _p2_tc_1b for c in contracts)
        has_p2_v052 = any(
            tp.contracts[c.node_id].is_sp24
            or tp.contracts[c.node_id].has_operand_view
            or tp.contracts[c.node_id].has_sub_k
            or tp.contracts[c.node_id].has_k_gather
            for c in contracts
        )
        use_tc_p2 = (
            p2_mma_mode == "tc_mma"
            and not has_p2_v052
            and len(contracts) > 0
            and all(
                _p2_tc_pair(
                    tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype,
                    tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype,
                )
                for c in contracts
            )
            and all(_resolve_2axis_contract(tp.contracts[c.node_id], row_var, col_var)[0] for c in contracts)
        )

        if use_tc_p2:
            # Split `pre_lets` into CTA-uniform `batch_pre_lets` and per-row `row_pre_lets`
            # (handling `let tgt = target[t]`, `let valid = tgt >= 0`, softcap, Z-loss, etc.!)
            row_pre_names: Set[str] = {row_var}
            batch_pre_lets: List[LetStmt] = []
            row_pre_lets: List[LetStmt] = []
            for pl in pre_lets:
                if _free_vars_expr(pl.rhs) & row_pre_names:
                    row_pre_lets.append(pl)
                    row_pre_names.update(pl.targets)
                else:
                    batch_pre_lets.append(pl)

            # v0.3 Multi-Warp Tensor Core MMA + Split-V for Pattern 2 Contracting Folds:
            # Each warp owns `wm_tiles * 16` rows and `bv_tc` columns (`wn_tiles = bv_tc // 8`),
            # enabling ZERO-SMEM 4-lane sub-warp butterfly reduction across `mt = 0..3`.
            # With `split_v > 1`, `warps_v = split_v` warps share `sA` (cutting H traffic by split_v)
            # and stream `bv_tot = bv_tc * warps_v` vocab columns in parallel before an exact SMEM monoid combine!
            p2_mma_k = 32 if has_p2_1b else 16
            bt_tc = max(16, (bt // 16) * 16)
            bv_tc = max(16, (bv // 16) * 16)
            warps_m = _snap_divisor(bt_tc // 16, warps)
            req_split_v = max(1, min(4, int(sched.get(f"{fold.node_id}.split_v", 1))))
            warps_v = req_split_v if (warps_m * req_split_v <= 16 and not has_p2_1b) else 1
            bv_tot = bv_tc * warps_v
            wm_tiles = bt_tc // (warps_m * 16)
            wn_tiles = bv_tc // 8
            thr_tc = warps_m * warps_v * 32
            wm_dim = wm_tiles * 16
            rpw_tc = wm_tiles * 2  # 2 rows per lane per tm (mg and mg + 8)
            stages_tc = max(1, min(4, stages))
            use_native_p2 = (p2_smem_prec == "native") or has_p2_1b
            use_cdna_p2 = (target == "rocm") and (hw_info is not None) and hw_info.supports_mfma and (ws == 64)

            if batch_pars:
                if len(batch_pars) == 1:
                    body.append(KDeclScalar(batch_pars[0].var, "i32", KVar("blockIdx.y")))
                    body.append(KEarlyReturn(KBinOp(">=", KVar(batch_pars[0].var), KVar(batch_pars[0].bound)), uniformity="ctaUniform"))
                    grid_y_expr = batch_pars[0].bound
                else:
                    tot_b = KVar(batch_pars[0].bound)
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

            body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
            body.append(KDeclScalar("wid", "i32", KBinOp(">>", KVar("tid"), KLit(5, "i32"))))
            if warps_v > 1:
                body.append(KDeclScalar("wm_p2", "i32", KBinOp("/", KVar("wid"), KLit(warps_v, "i32"))))
                body.append(KDeclScalar("wv_p2", "i32", KBinOp("%", KVar("wid"), KLit(warps_v, "i32"))))
            body.append(KDeclScalar("lane", "i32", KBinOp("&", KVar("tid"), KLit(31, "i32"))))
            body.append(KDeclScalar("mg", "i32", KBinOp(">>", KVar("lane"), KLit(2, "i32"))))
            body.append(KDeclScalar("mt", "i32", KBinOp("&", KVar("lane"), KLit(3, "i32"))))
            for pl in batch_pre_lets:
                body.append(KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, {}, {}, fast_math)))

            c_tc_specs: List[Tuple[ContractExpr, str, str, str, int, int, int, int, int, str, List[Expr], str, List[Expr], Optional[SwizzleSpec], Optional[SwizzleSpec], int, int]] = []
            for c in contracts:
                ci = tp.contracts[c.node_id]
                _, swp_p2, a_t, a_pref, b_t, b_pref = _resolve_2axis_contract(ci, row_var, col_var)
                a_k_ax, b_k_ax = _resolve_contract_k_axes(ci, swp_p2)
                dt_a = tp.input_map[a_t].dtype
                dt_b = tp.input_map[b_t].dtype
                is_1b = dt_a in _p2_tc_1b
                smem_dt_a = dt_a if use_native_p2 else "f32"
                smem_dt_b = dt_b if use_native_p2 else "f32"
                bk = max(p2_mma_k, (int(sched[f"{c.node_id}.tile_k"]) // p2_mma_k) * p2_mma_k)
                elems16_c = 16 if is_1b else 8
                shift16_c = 4 if is_1b else 3
                k_chunks = bk // elems16_c
                log2_kc = k_chunks.bit_length() - 1
                swz_B = int(sched[f"{c.node_id}.swz_B"])
                eff_B = min(swz_B, log2_kc) if use_native_p2 else 0
                swz_mask = ((1 << eff_B) - 1) if eff_B > 0 else 0
                swz_a = SwizzleSpec(B=eff_B, M=shift16_c, S=log2_kc, slab_elems=bt_tc * bk, width_bytes=16, active_lanes=min(8, bt_tc), row_stride=bk) if eff_B > 0 else None
                swz_b = SwizzleSpec(B=eff_B, M=shift16_c, S=log2_kc, slab_elems=bv_tot * bk, width_bytes=16, active_lanes=min(8, bv_tot), row_stride=bk) if eff_B > 0 else None
                body.append(KDeclSmem(f"sA_{c.node_id}", smem_dt_a, elems_per_stage=bt_tc * bk, stages=stages_tc, swizzle=swz_a, dynamic=True))
                body.append(KDeclSmem(f"sB_{c.node_id}", smem_dt_b, elems_per_stage=bv_tot * bk, stages=stages_tc, swizzle=swz_b, dynamic=True))
                c_tc_specs.append((c, dt_a, dt_b, smem_dt_a, bk, k_chunks, shift16_c, swz_mask, int(sched[f"{c.node_id}.unroll"]), a_t, a_pref, b_t, b_pref, swz_a, swz_b, a_k_ax, b_k_ax))
            if warps_v > 1:
                n_st_p2 = len(fold_let.targets)
                body.append(KDeclSmem("sV_red", "f32", elems_per_stage=warps_m * warps_v * 8 * rpw_tc * n_st_p2, stages=1, dynamic=True))

            if use_native_p2:
                for c, dt_a, dt_b, smem_dt_a, bk, k_chunks, shift16_c, swz_mask, unroll_c, a_t, a_pref, b_t, b_pref, swz_a, swz_b, a_k_ax, b_k_ax in c_tc_specs:
                    ci = tp.contracts[c.node_id]
                    al_km = (1 << shift16_c) - 1
                    k_dim_e = _k_dim_kexpr(ci.k_dim)
                    if a_k_ax == len(tp.input_map[a_t].shape) - 1:
                        body.append(KDeclScalar(
                            f"al_a_{c.node_id}", "bool",
                            KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){a_t}"), KLit(15, "u64")), KLit(0, "u64")),
                                   KBinOp("==", KBinOp("&", k_dim_e, KLit(al_km, "i32")), KLit(0, "i32"))),
                        ))
                    if b_k_ax == len(tp.input_map[b_t].shape) - 1:
                        body.append(KDeclScalar(
                            f"al_b_{c.node_id}", "bool",
                            KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){b_t}"), KLit(15, "u64")), KLit(0, "u64")),
                                   KBinOp("==", KBinOp("&", k_dim_e, KLit(al_km, "i32")), KLit(0, "i32"))),
                        ))

            def _build_p2_tc_block() -> List[KStmt]:
                bstmts: List[KStmt] = []
                bstmts.append(KDeclArray("t_idx", "i32", [rpw_tc]))
                for hname in hoisted_1d:
                    hdt = tp.input_map[hname].dtype
                    h_arr_dt = "i32" if hdt in ("i32", "i8", "u8", "i4x2") else "f32"
                    bstmts.append(KDeclArray(f"hoist_{hname}", h_arr_dt, [rpw_tc]))
                for pl in row_pre_lets:
                    pdt = _infer_ml_scalar_dtype(pl.rhs, tp)
                    p_def = KLit(False, "bool") if pdt == "bool" else (KLit(0, "i32") if pdt == "i32" else KLit(0.0, "f32"))
                    bstmts.append(KDeclArray(f"_pre_{pl.targets[0]}", pdt, [rpw_tc], init_val=p_def))
                for i_t, tname in enumerate(fold_let.targets):
                    st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
                    bstmts.append(KDeclArray(f"run_{tname}", st_dt, [rpw_tc]))

                for tm_i in range(wm_tiles):
                    for half_i in range(2):
                        ri = tm_i * 2 + half_i
                        wm_var_e = KVar("wm_p2") if warps_v > 1 else KVar("wid")
                        lr_e = KBinOp("+", KBinOp("*", wm_var_e, KLit(wm_dim, "i32")), KBinOp("+", KLit(tm_i * 16 + half_i * 8, "i32"), KVar("mg")))
                        gr_e = KBinOp("+", KVar("t_base"), lr_e)
                        bstmts.append(KAssign(
                            KArrayRef("t_idx", [KLit(ri, "i32")]),
                            KSelect(KBinOp("<", gr_e, KVar(row_bound)), gr_e, KLit(-1, "i32")),
                        ))
                        bstmts.append(KMonoidInit(minfo, [KArrayRef(f"run_{t}", [KLit(ri, "i32")]) for t in fold_let.targets]))
                        for hname in hoisted_1d:
                            hdt = tp.input_map[hname].dtype
                            def_v = KLit(-1, "i32") if hdt in ("i32", "i8", "u8", "i4x2") else KLit(0.0, "f32")
                            bstmts.append(KAssign(
                                KArrayRef(f"hoist_{hname}", [KLit(ri, "i32")]),
                                KSelect(
                                    KBinOp(">=", KArrayRef("t_idx", [KLit(ri, "i32")]), KLit(0, "i32")),
                                    KLoadGmem(hname, KArrayRef("t_idx", [KLit(ri, "i32")]), dtype=hdt),
                                    def_v,
                                ),
                            ))
                        if row_pre_lets:
                            pre_vmap: Dict[str, KExpr] = {row_var: KArrayRef("t_idx", [KLit(ri, "i32")])}
                            pre_hsub = {(hn, (row_var,)): KArrayRef(f"hoist_{hn}", [KLit(ri, "i32")]) for hn in hoisted_1d}
                            pre_init_body: List[KStmt] = []
                            for pl in row_pre_lets:
                                pre_init_body.append(KAssign(
                                    KArrayRef(f"_pre_{pl.targets[0]}", [KLit(ri, "i32")]),
                                    _lower_expr(pl.rhs, tp, pre_vmap, {}, fast_math, pre_hsub),
                                ))
                                pre_vmap[pl.targets[0]] = KArrayRef(f"_pre_{pl.targets[0]}", [KLit(ri, "i32")])
                            bstmts.append(KIf(
                                KBinOp(">=", KArrayRef("t_idx", [KLit(ri, "i32")]), KLit(0, "i32")),
                                uniformity="laneVarying", then_body=pre_init_body,
                            ))

                chunk_b: List[KStmt] = []
                for c, dt_a, dt_b, smem_dt_a, bk, k_chunks, shift16_c, swz_mask, unroll_c, a_t, a_pref, b_t, b_pref, swz_a, swz_b, a_k_ax, b_k_ax in c_tc_specs:
                    ci = tp.contracts[c.node_id]
                    a_pref_k = _lower_prefix_kexprs(a_pref, tp, {row_var: KVar("gr")}, fast_math)
                    b_pref_k = _lower_prefix_kexprs(b_pref, tp, {col_var: KVar("gv")}, fast_math)
                    a_shape = tp.input_map[a_t].shape
                    b_shape = tp.input_map[b_t].shape
                    smem_dt_b_c = dt_b if use_native_p2 else "f32"
                    uses_async_p2 = use_native_p2 and (a_k_ax == len(a_shape) - 1 or b_k_ax == len(b_shape) - 1)
                    acc_name = f"acc_{c.node_id}"
                    acc_dt_p2 = "i32" if dt_a == "i8" else "f32"
                    acc_z_p2 = KLit(0, "i32") if dt_a == "i8" else KLit(0.0, "f32")
                    chunk_b.append(KDeclArray(acc_name, acc_dt_p2, [wm_tiles, wn_tiles, 4], init_val=acc_z_p2))
                    chunk_b.append(KDeclScalar(
                        f"nk_{c.node_id}", "i32",
                        KBinOp("/", KBinOp("+", _k_dim_kexpr(ci.k_dim), KLit(bk - 1, "i32")), KLit(bk, "i32")),
                    ))

                    def _p2_stage_ld(tk_e: KExpr, sl_e: KExpr) -> List[KStmt]:
                        k0_e = KBinOp("*", tk_e, KLit(bk, "i32"))
                        return (
                            _build_smem_tile_load_gpu(
                                buf_name=f"sA_{c.node_id}", slot_expr=sl_e,
                                tensor_name=a_t, tensor_shape=a_shape, tensor_dtype=dt_a,
                                pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bt_tc, bk=bk, thr=thr_tc,
                                row_base_var="t_base", row_bound=row_bound, g_row_var="gr",
                                k0_expr=k0_e, k_dim=ci.k_dim, swz=swz_a, smem_dtype=smem_dt_a,
                                use_native_smem=use_native_p2, k_chunks=k_chunks, shift16_c=shift16_c,
                                swz_mask=swz_mask, aligned_guard=f"al_a_{c.node_id}",
                                use_fast_unpred=False, row_idx_var="r_i",
                            )
                            + _build_smem_tile_load_gpu(
                                buf_name=f"sB_{c.node_id}", slot_expr=sl_e,
                                tensor_name=b_t, tensor_shape=b_shape, tensor_dtype=dt_b,
                                pref_k=b_pref_k, k_axis=b_k_ax, tile_rows=bv_tot, bk=bk, thr=thr_tc,
                                row_base_var="v0", row_bound=col_bound, g_row_var="gv",
                                k0_expr=k0_e, k_dim=ci.k_dim, swz=swz_b, smem_dtype=smem_dt_b_c,
                                use_native_smem=use_native_p2, k_chunks=k_chunks, shift16_c=shift16_c,
                                swz_mask=swz_mask, aligned_guard=f"al_b_{c.node_id}",
                                use_fast_unpred=False, row_idx_var="c_i",
                            )
                        )

                    def _p2_slot(ix: KExpr) -> KExpr:
                        if stages_tc == 1:
                            return KLit(0, "i32")
                        if (stages_tc & (stages_tc - 1)) == 0:
                            return KBinOp("&", ix, KLit(stages_tc - 1, "i32"))
                        return KBinOp("%", ix, KLit(stages_tc, "i32"))

                    def _p2_mma(sl_e: KExpr) -> KStmt:
                        return KTcMmaGrid(
                            acc_array=acc_name, smem_a=f"sA_{c.node_id}", smem_b=f"sB_{c.node_id}",
                            dtype=dt_a, smem_dtype=smem_dt_a, bm=bt_tc, bn=bv_tot, bk=bk,
                            wm_tiles=wm_tiles, wn_tiles=wn_tiles,
                            warp_m_off=KBinOp("*", KVar("wm_p2") if warps_v > 1 else KVar("wid"), KLit(wm_dim, "i32")),
                            warp_n_off=KBinOp("*", KVar("wv_p2"), KLit(bv_tc, "i32")) if warps_v > 1 else KLit(0, "i32"),
                            slot_a=sl_e, slot_b=sl_e,
                            mma_k=p2_mma_k,
                            swz_mask_a=swz_mask, swz_mask_b=swz_mask,
                            use_ldmatrix=use_native_p2, unroll_k=unroll_c,
                            warp_size=(64 if use_cdna_p2 else 32), warps_m=warps_m, warps_n=warps_v,
                            dtype_b=(dt_b if dt_b != dt_a else None),
                            use_cdna_mfma=use_cdna_p2,
                        )

                    if stages_tc == 1:
                        kb1: List[KStmt] = []
                        kb1.extend(_p2_stage_ld(KVar("_ks"), KLit(0, "i32")))
                        if uses_async_p2:
                            kb1.extend([KAsyncCommit(), KAsyncWait(0)])
                        kb1.extend([KCtaBarrier(), _p2_mma(KLit(0, "i32")), KCtaBarrier()])
                        chunk_b.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_{c.node_id}"), KLit(1, "i32"), kb1, dot_k_chunk=bk))
                    else:
                        pstmts: List[KStmt] = []
                        for ps in range(stages_tc - 1):
                            pstmts.append(KIf(KBinOp("<", KLit(ps, "i32"), KVar(f"nk_{c.node_id}")), uniformity="ctaUniform", then_body=_p2_stage_ld(KLit(ps, "i32"), KLit(ps, "i32"))))
                            if uses_async_p2:
                                pstmts.append(KAsyncCommit())
                        kloop_b: List[KStmt] = [
                            KDeclScalar("_nxt", "i32", KBinOp("+", KVar("_ks"), KLit(stages_tc - 1, "i32"))),
                            KIf(KBinOp("<", KVar("_nxt"), KVar(f"nk_{c.node_id}")), uniformity="ctaUniform", then_body=_p2_stage_ld(KVar("_nxt"), _p2_slot(KVar("_nxt")))),
                        ]
                        if uses_async_p2:
                            kloop_b.extend([KAsyncCommit(), KAsyncWait(stages_tc - 1)])
                        kloop_b.extend([KCtaBarrier(), _p2_mma(_p2_slot(KVar("_ks"))), KCtaBarrier()])
                        pstmts.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_{c.node_id}"), KLit(1, "i32"), kloop_b, dot_k_chunk=bk))
                        if uses_async_p2:
                            pstmts.append(KAsyncWait(0))
                            pstmts.append(KCtaBarrier())
                        chunk_b.append(KIf(KBinOp(">", KVar(f"nk_{c.node_id}"), KLit(0, "i32")), uniformity="ctaUniform", then_body=pstmts))

                # Evaluate arbitrary AST fold body + 4-lane sub-warp butterfly reduction for each row
                absent_lets_tc = _collect_absent_lets(fold.body_stmts)
                whole_act_tc, res_unwrapped_tc = _unwrap_absent_mask(fold.result, absent_lets_tc)
                comp_exprs_tc = _monoid_component_inputs(res_unwrapped_tc, minfo)
                comp_guards_tc = [_unwrap_absent_mask(ce, absent_lets_tc) for ce in comp_exprs_tc]

                for tm_i in range(wm_tiles):
                    for half_i in range(2):
                        ri = tm_i * 2 + half_i
                        r_red: List[KStmt] = [KDeclScalar("gr_row", "i32", KArrayRef("t_idx", [KLit(ri, "i32")]))]
                        loc_vars = [KVar(f"loc_{t}") for t in fold_let.targets]
                        for i_t, t in enumerate(fold_let.targets):
                            st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
                            r_red.append(KDeclScalar(f"loc_{t}", st_dt))
                        r_red.append(KMonoidInit(minfo, loc_vars))
                        hoist_subst = {(hn, (row_var,)): KArrayRef(f"hoist_{hn}", [KLit(ri, "i32")]) for hn in hoisted_1d}
                        pre_row_vmap = {pl.targets[0]: KArrayRef(f"_pre_{pl.targets[0]}", [KLit(ri, "i32")]) for pl in row_pre_lets}
                        for sc_i in range(2):
                            slot_i = half_i * 2 + sc_i
                            vc_e = KBinOp("+", KBinOp("*", KVar("_tn"), KLit(8, "i32")), KBinOp("+", KBinOp("*", KVar("mt"), KLit(2, "i32")), KLit(sc_i, "i32")))
                            gv_e = KBinOp("+", KBinOp("+", KVar("v0"), KBinOp("*", KVar("wv_p2"), KLit(bv_tc, "i32"))), vc_e) if warps_v > 1 else KBinOp("+", KVar("v0"), vc_e)
                            vmap = {row_var: KVar("gr_row"), col_var: gv_e, **pre_row_vmap}
                            cmap = {c.node_id: KArrayRef(f"acc_{c.node_id}", [KLit(tm_i, "i32"), KVar("_tn"), KLit(slot_i, "i32")]) for c, *_ in c_tc_specs}
                            el_body: List[KStmt] = []
                            for bst in fold.body_stmts:
                                assert isinstance(bst, LetStmt)
                                if bst.targets[0] in absent_lets_tc:
                                    continue
                                el_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, vmap, cmap, fast_math, hoist_subst)))
                            if whole_act_tc is None and all(cg is None for cg, _ in comp_guards_tc):
                                s_vars: List[KExpr] = []
                                for comp, (_, ce_in) in zip(minfo.components, comp_guards_tc):
                                    kv = _lower_expr(ce_in, tp, vmap, cmap, fast_math, hoist_subst)
                                    s_vars.extend(_monoid_comp_src_kexprs(comp, kv, gv_e))
                                el_body.append(KMonoidCombine(minfo, loc_vars, s_vars, fast_math=lse_fast))
                            else:
                                pos_s = 0
                                for comp, (cg, ce_in) in zip(minfo.components, comp_guards_tc):
                                    eff_c = whole_act_tc if cg is None else (cg if whole_act_tc is None else BinOp("&&", whole_act_tc, cg))
                                    c_ar = _monoid_comp_state_arity(comp)
                                    c_minfo = MonoidInfo(comp, (comp,), c_ar, 1)
                                    c_sv = loc_vars[pos_s : pos_s + c_ar]
                                    pos_s += c_ar
                                    kv = _lower_expr(ce_in, tp, vmap, cmap, fast_math, hoist_subst)
                                    c_src = _monoid_comp_src_kexprs(comp, kv, gv_e)
                                    comb = KMonoidCombine(c_minfo, c_sv, c_src, fast_math=lse_fast)
                                    if eff_c is not None:
                                        el_body.append(KIf(_lower_expr(eff_c, tp, vmap, cmap, fast_math, hoist_subst), uniformity="laneVarying", then_body=[comb]))
                                    else:
                                        el_body.append(comb)
                            r_red.append(KLoop("_tn", KLit(0, "i32"), KLit(wn_tiles, "i32"), KLit(1, "i32"), [
                                KIf(KBinOp("&&", KBinOp(">=", KVar("gr_row"), KLit(0, "i32")), KBinOp("<", gv_e, KVar(col_bound))),
                                    uniformity="laneVarying", then_body=el_body),
                            ], unroll=wn_tiles))
                        # 4-lane sub-warp butterfly reduction across mt = 0..3!
                        r_red.append(KWarpReduce(minfo, loc_vars, active_mask=0xFFFFFFFF, fast_math=lse_fast, warp_size=4))
                        r_red.append(KMonoidCombine(minfo, [KArrayRef(f"run_{t}", [KLit(ri, "i32")]) for t in fold_let.targets], loc_vars, fast_math=lse_fast))
                        chunk_b.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=r_red))

                bstmts.append(KLoop("v0", KLit(0, "i32"), KVar(col_bound), KLit(bv_tot, "i32"), chunk_b, fold_monoid=minfo.name, fold_chunk_size=bv_tot))

                # Split-V cross-warp exact monoid combine in SMEM when warps_v > 1!
                if warps_v > 1:
                    n_st_p2 = len(fold_let.targets)
                    row_stride_sv = rpw_tc * n_st_p2
                    wv_stride_sv = 8 * row_stride_sv
                    wm_stride_sv = warps_v * wv_stride_sv
                    sv_store_b: List[KStmt] = []
                    sv_base_w = KBinOp("+", KBinOp("*", KVar("wm_p2"), KLit(wm_stride_sv, "i32")),
                                       KBinOp("+", KBinOp("*", KVar("wv_p2"), KLit(wv_stride_sv, "i32")),
                                              KBinOp("*", KVar("mg"), KLit(row_stride_sv, "i32"))))
                    for ri in range(rpw_tc):
                        for ti, tname in enumerate(fold_let.targets):
                            st_v = KArrayRef(f"run_{tname}", [KLit(ri, "i32")])
                            st_dt = "i32" if (ti < len(minfo.state_types) and minfo.state_types[ti] == "i32") else "f32"
                            sv_val = KUnOp("u32_as_f32", st_v) if st_dt == "i32" else st_v
                            sv_store_b.append(KStoreSmem("sV_red", None, KBinOp("+", sv_base_w, KLit(ri * n_st_p2 + ti, "i32")), sv_val))
                    bstmts.append(KIf(KBinOp("==", KVar("mt"), KLit(0, "i32")), uniformity="laneVarying", then_body=sv_store_b))
                    bstmts.append(KCtaBarrier())
                    sv_comb_b: List[KStmt] = []
                    for wv_k in range(1, warps_v):
                        sv_base_k = KBinOp("+", KBinOp("*", KVar("wm_p2"), KLit(wm_stride_sv, "i32")),
                                           KBinOp("+", KLit(wv_k * wv_stride_sv, "i32"),
                                                  KBinOp("*", KVar("mg"), KLit(row_stride_sv, "i32"))))
                        for ri in range(rpw_tc):
                            src_k_vars: List[KExpr] = []
                            for ti, tname in enumerate(fold_let.targets):
                                st_dt = "i32" if (ti < len(minfo.state_types) and minfo.state_types[ti] == "i32") else "f32"
                                raw_ld = KLoadSmem("sV_red", None, KBinOp("+", sv_base_k, KLit(ri * n_st_p2 + ti, "i32")))
                                src_k_vars.append(KUnOp("f32_as_u32", raw_ld) if st_dt == "i32" else raw_ld)
                            sv_comb_b.append(KMonoidCombine(
                                minfo, [KArrayRef(f"run_{t}", [KLit(ri, "i32")]) for t in fold_let.targets],
                                src_k_vars, fast_math=lse_fast,
                            ))
                    bstmts.append(KIf(
                        KBinOp("&&", KBinOp("==", KVar("wv_p2"), KLit(0, "i32")), KBinOp("==", KVar("mt"), KLit(0, "i32"))),
                        uniformity="laneVarying", then_body=sv_comb_b,
                    ))
                    bstmts.append(KCtaBarrier())

                # Post-fold epilogue written by mt == 0 (and wv_p2 == 0 when warps_v > 1 -> 1 lane per row!)
                epi_b: List[KStmt] = []
                for ri in range(rpw_tc):
                    row_epi: List[KStmt] = [KDeclScalar(row_var, "i32", KArrayRef("t_idx", [KLit(ri, "i32")]))]
                    post_s: List[KStmt] = []
                    vmap_p = {t: KArrayRef(f"run_{t}", [KLit(ri, "i32")]) for t in fold_let.targets}
                    for pl in row_pre_lets:
                        vmap_p[pl.targets[0]] = KArrayRef(f"_pre_{pl.targets[0]}", [KLit(ri, "i32")])
                    hoist_p = {(hn, (row_var,)): KArrayRef(f"hoist_{hn}", [KLit(ri, "i32")]) for hn in hoisted_1d}
                    seen_f = False
                    for st in p_row.body:
                        if st is fold_let:
                            seen_f = True
                            continue
                        if not seen_f:
                            continue
                        if isinstance(st, LetStmt):
                            post_s.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(st.rhs, tp), _lower_expr(st.rhs, tp, vmap_p, {}, fast_math, hoist_p)))
                        elif isinstance(st, StoreStmt):
                            op = tp.output_map[st.target]
                            kidxs = [_lower_index_expr(ix, tp, vmap_p, {}, fast_math, hoist_p) for ix in st.indices]
                            sval_p = (
                                _lower_int_expr(st.rhs, tp, vmap_p, {}, fast_math, hoist_p)
                                if op.dtype == "i32" and (_is_int_expr(st.rhs, tp) or _exact_i32_lit(st.rhs) is not None)
                                else _lower_expr(st.rhs, tp, vmap_p, {}, fast_math, hoist_p)
                            )
                            post_s.append(KStoreGmem(
                                tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                                val=sval_p,
                                dtype=op.dtype, is_atomic=st.is_atomic,
                                ownership=OutputOwnership("tc_p2_rows", warps_m * 8, rpw_tc, bt_tc, 1, st.is_atomic),
                            ))
                    row_epi.append(KIf(KBinOp(">=", KVar(row_var), KLit(0, "i32")), uniformity="laneVarying", then_body=post_s))
                    epi_b.append(KIf(KLit(True, "bool"), uniformity="laneVarying", then_body=row_epi))
                epi_guard = (
                    KBinOp("&&", KBinOp("==", KVar("wv_p2"), KLit(0, "i32")), KBinOp("==", KVar("mt"), KLit(0, "i32")))
                    if warps_v > 1 else KBinOp("==", KVar("mt"), KLit(0, "i32"))
                )
                bstmts.append(KIf(epi_guard, uniformity="laneVarying", then_body=epi_b))
                return bstmts

            if p2_cta_order == "persistent":
                body.append(KDeclScalar("_total_m_tiles", "i32", KBinOp("/", KBinOp("+", KVar(row_bound), KLit(bt_tc - 1, "i32")), KLit(bt_tc, "i32"))))
                p_body: List[KStmt] = [KDeclScalar("t_base", "i32", KBinOp("*", KVar("_ptile"), KLit(bt_tc, "i32")))]
                p_body.extend(_build_p2_tc_block())
                body.append(KLoop("_ptile", KVar("blockIdx.x"), KVar("_total_m_tiles"), KVar("gridDim.x"), p_body))
                grid_x_p2 = str(_resolve_grid_stride_ctas(
                    target, hw_info, thr_tc, regs_per_thread=96,
                    smem_bytes=_compute_dyn_smem_bytes(body), wave_mult=2,
                ))
            else:
                body.append(KDeclScalar("t_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bt_tc, "i32"))))
                body.append(KEarlyReturn(KBinOp(">=", KVar("t_base"), KVar(row_bound)), uniformity="ctaUniform"))
                body.extend(_build_p2_tc_block())
                grid_x_p2 = f"({row_bound} + {bt_tc - 1}) / {bt_tc}"

            launch = LaunchMeta(
                target=target,
                grid_expr=(grid_x_p2, grid_y_expr, "1"),
                block_dims=(thr_tc, 1, 1),
                dynamic_smem_bytes=_compute_dyn_smem_bytes(body),
                threads_per_cta=thr_tc,
                uses_atomic=uses_atomic,
                atomic_outputs=_collect_atomic_outputs(p0),
                warp_size=ws,
            )
            return KernelModule(
                name=prog.name, target=target, program=prog,
                params=prog.all_params(), dim_args=tp.dims, launch=launch,
                body=body, sched_dict=sched, q_vec=list(q_vec),
                output_ast_exprs=_collect_output_ast_exprs(tp),
            )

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

        # Emit batch-only pre-lets (not transitively referencing row_var) at CTA scope
        row_dep_pre_lets: List[LetStmt] = []
        row_dep_names_fma: Set[str] = {row_var}
        for pl in pre_lets:
            if _free_vars_expr(pl.rhs) & row_dep_names_fma:
                row_dep_pre_lets.append(pl)
                row_dep_names_fma.update(pl.targets)
            else:
                body.append(KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, {}, {}, fast_math)))

        # Allocate SMEM slabs for each separable contract node inside the fold
        total_smem_floats = 0
        c_specs: List[Tuple[ContractExpr, int, SwizzleSpec, int, bool, str, List[Expr], str, List[Expr]]] = []
        non_sep_contracts: List[ContractExpr] = []
        for c in contracts:
            ci = tp.contracts[c.node_id]
            if ci.is_sp24 or ci.has_operand_view or ci.has_sub_k or ci.has_k_gather:
                non_sep_contracts.append(c)
                continue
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

            a_k_ax, b_k_ax = _resolve_contract_k_axes(ci, swapped)

            chunk_body.append(KDeclArray(f"acc_{c.node_id}", "f32", [rpw, vpl], init_val=KLit(0.0, "f32")))
            chunk_body.append(KDeclScalar(f"nk_{c.node_id}", "i32",
                                          KBinOp(">>", KBinOp("+", _k_dim_kexpr(k_dim), KLit(bk - 1, "i32")), KLit(log2_bk, "i32"))))

            def emit_g2s_load(k0_expr: KExpr, slot_expr: KExpr) -> List[KStmt]:
                return (
                    _build_smem_tile_load_gpu(
                        buf_name=f"sA_{c.node_id}", slot_expr=slot_expr,
                        tensor_name=a_t, tensor_shape=tp.input_map[a_t].shape, tensor_dtype=tp.input_map[a_t].dtype,
                        pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bt, bk=bk, thr=thr,
                        row_base_var="t_base", row_bound=row_bound, g_row_var="gr",
                        k0_expr=k0_expr, k_dim=k_dim, swz=None, smem_dtype="f32",
                        use_native_smem=False, loop_unroll=a_unroll, row_idx_var="tr",
                    )
                    + _build_smem_tile_load_gpu(
                        buf_name=f"sB_{c.node_id}", slot_expr=slot_expr,
                        tensor_name=b_t, tensor_shape=tp.input_map[b_t].shape, tensor_dtype=tp.input_map[b_t].dtype,
                        pref_k=b_pref_k, k_axis=b_k_ax, tile_rows=bv, bk=bk, thr=thr,
                        row_base_var="v0", row_bound=col_bound, g_row_var="gv",
                        k0_expr=k0_expr, k_dim=k_dim, swz=swz, smem_dtype="f32",
                        use_native_smem=False, loop_unroll=b_unroll, row_idx_var="vr",
                    )
                )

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
            elif stages >= 3:
                def _p2_fma_slot(ix: KExpr) -> KExpr:
                    if (stages & (stages - 1)) == 0:
                        return KBinOp("&", ix, KLit(stages - 1, "i32"))
                    return KBinOp("%", ix, KLit(stages, "i32"))
                pipe_body = []
                for ps in range(stages - 1):
                    pipe_body.append(KIf(
                        KBinOp("<", KLit(ps, "i32"), KVar(f"nk_{c.node_id}")),
                        uniformity="ctaUniform",
                        then_body=emit_g2s_load(KLit(ps * bk, "i32"), KLit(ps, "i32")),
                    ))
                pipe_body.append(KCtaBarrier())
                ks_body = [
                    KDeclScalar("cur", "i32", _p2_fma_slot(KVar("ks"))),
                    KDeclScalar("nxt_k", "i32", KBinOp("+", KVar("ks"), KLit(stages - 1, "i32"))),
                    KIf(
                        KBinOp("<", KVar("nxt_k"), KVar(f"nk_{c.node_id}")),
                        uniformity="ctaUniform",
                        then_body=emit_g2s_load(KBinOp("<<", KVar("nxt_k"), KLit(log2_bk, "i32")), _p2_fma_slot(KVar("nxt_k"))),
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
                if nci.is_sp24 or nci.has_operand_view or nci.has_sub_k or nci.has_k_gather:
                    vp_body.extend(_emit_v052_scalar_contract_stmts(
                        nc, nci, tp, vmap, acc_nc, fast_math, loop_suffix=f"_p2_{vp}",
                    ))
                    cmap[nc.node_id] = KVar(acc_nc)
                    continue
                l_pref = _lower_prefix_kexprs(nci.lhs_prefix_exprs, tp, vmap, fast_math, hoist_subst)
                r_pref = _lower_prefix_kexprs(nci.rhs_prefix_exprs, tp, vmap, fast_math, hoist_subst)
                vp_body.append(KDeclScalar(acc_nc, "f32", KLit(0.0, "f32")))
                vp_body.append(KLoop("kk", KLit(0, "i32"), _k_dim_kexpr(nci.k_dim), KLit(1, "i32"), [
                    KAssign(
                        KVar(acc_nc),
                        KFma(
                            KLoadGmem(nci.lhs_tensor, _u64_offset_with_k(tp.input_map[nci.lhs_tensor].shape, l_pref, nci.lhs_k_axis_resolved, KVar("kk")), dtype=tp.input_map[nci.lhs_tensor].dtype),
                            KLoadGmem(nci.rhs_tensor, _u64_offset_with_k(tp.input_map[nci.rhs_tensor].shape, r_pref, nci.rhs_k_axis_resolved, KVar("kk")), dtype=tp.input_map[nci.rhs_tensor].dtype),
                            KVar(acc_nc),
                        ),
                    ),
                ], dot_k_chunk=1))
                cmap[nc.node_id] = KVar(acc_nc)
            absent_lets_p2g: Dict[str, Expr] = _collect_absent_lets(fold.body_stmts)
            whole_act_p2g, res_unwrapped_p2g = _unwrap_absent_mask(fold.result, absent_lets_p2g)
            for bst in fold.body_stmts:
                assert isinstance(bst, LetStmt)
                if bst.targets[0] in absent_lets_p2g:
                    continue
                vp_body.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, vmap, cmap, fast_math, hoist_subst)))
            comp_exprs = _monoid_component_inputs(res_unwrapped_p2g, minfo)
            comp_guards_g = [_unwrap_absent_mask(ce, absent_lets_p2g) for ce in comp_exprs]
            if whole_act_p2g is None and all(cg is None for cg, _ in comp_guards_g):
                src_vars: List[KExpr] = []
                for comp, (_, ce_in) in zip(minfo.components, comp_guards_g):
                    kv = _lower_expr(ce_in, tp, vmap, cmap, fast_math, hoist_subst)
                    src_vars.extend(_monoid_comp_src_kexprs(comp, kv, KVar("gv")))
                vp_body.append(KMonoidCombine(minfo, loc_vars, src_vars, fast_math=lse_fast))
            else:
                pos_s = 0
                for comp, (cg, ce_in) in zip(minfo.components, comp_guards_g):
                    eff_c = whole_act_p2g if cg is None else (cg if whole_act_p2g is None else BinOp("&&", whole_act_p2g, cg))
                    c_ar = _monoid_comp_state_arity(comp)
                    c_minfo = MonoidInfo(comp, (comp,), c_ar, 1)
                    c_sv = loc_vars[pos_s : pos_s + c_ar]
                    pos_s += c_ar
                    kv = _lower_expr(ce_in, tp, vmap, cmap, fast_math, hoist_subst)
                    c_src = _monoid_comp_src_kexprs(comp, kv, KVar("gv"))
                    comb_st = KMonoidCombine(c_minfo, c_sv, c_src, fast_math=lse_fast)
                    if eff_c is not None:
                        vp_body.append(KIf(_lower_expr(eff_c, tp, vmap, cmap, fast_math, hoist_subst), uniformity="laneVarying", then_body=[comb_st]))
                    else:
                        vp_body.append(comb_st)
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
        threads = int(sched.get(f"{p0.node_id}.threads", 16))
        bt = int(sched.get(f"{p0.node_id}.tile_m", 16))
        bv = int(sched.get(f"{fold.node_id}.tile_chunk", 64))
        fast_math = False  # CPU uses exact std::exp / std::sqrt

        t_body: List[KStmt] = [
            KDeclScalar("t_cnt", "i32", KSelect(
                KBinOp("<", KBinOp("+", KVar("t0"), KLit(bt, "i32")), KVar(row_bound)),
                KLit(bt, "i32"), KBinOp("-", KVar(row_bound), KVar("t0")),
            )),
        ]
        for i_t, tname in enumerate(fold_let.targets):
            st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
            t_body.append(KDeclArray(f"run_{tname}", st_dt, [bt]))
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
        row_dep_pre_cpu: List[LetStmt] = []
        batch_pre_cpu: List[LetStmt] = []
        row_dep_names_cpu: Set[str] = {row_var}
        for pl in pre_lets:
            if _free_vars_expr(pl.rhs) & row_dep_names_cpu:
                row_dep_pre_cpu.append(pl)
                row_dep_names_cpu.update(pl.targets)
            else:
                batch_pre_cpu.append(pl)
        for c in contracts:
            ci = tp.contracts[c.node_id]
            if ci.is_sp24 or ci.has_operand_view or ci.has_sub_k or ci.has_k_gather:
                v_body.append(KDeclArray(f"z_{c.node_id}", "f32", [bt, bv], init_val=KLit(0.0, "f32")))
                r_inner_pre = [
                    KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, vmap_rc, {}, False))
                    for pl in row_dep_pre_cpu
                ]
                sc_acc = f"_zsc_{c.node_id}"
                c_stmts_v052 = _emit_v052_scalar_contract_stmts(
                    c, ci, tp, vmap_rc, sc_acc, False, loop_suffix="_p2c",
                ) + [KAssign(KArrayRef(f"z_{c.node_id}", [KVar("r"), KVar("c_i")]), KVar(sc_acc))]
                v_body.append(KLoop("r", KLit(0, "i32"), KVar("t_cnt"), KLit(1, "i32"), r_inner_pre + [
                    KLoop("c_i", KLit(0, "i32"), KVar("v_cnt"), KLit(1, "i32"), c_stmts_v052),
                ]))
                continue
            bk = int(sched.get(f"{c.node_id}.tile_k", 16))
            simd = int(sched.get(f"{c.node_id}.simd_width", 8))
            prefetch = int(sched.get(f"{c.node_id}.prefetch", 0))
            lhs_pref_k = _lower_prefix_kexprs(ci.lhs_prefix_exprs, tp, vmap_rc, False)
            rhs_pref_k = _lower_prefix_kexprs(ci.rhs_prefix_exprs, tp, vmap_rc, False)
            can_prefetch_rhs = (
                prefetch
                and ci.lhs_is_k_trailing
                and ci.rhs_is_k_trailing
                and len(ci.rhs_prefix_exprs) == 1
                and isinstance(ci.rhs_row_expr, VarRef)
                and ci.rhs_row_expr.name == col_var
            )
            v_body.append(KDeclArray(f"z_{c.node_id}", "f32", [bt, bv], init_val=KLit(0.0, "f32")))
            r_inner_pre = [
                KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, vmap_rc, {}, False))
                for pl in row_dep_pre_cpu
            ]
            k_dim_e_cpu = _k_dim_kexpr(ci.k_dim)
            k_body: List[KStmt] = [
                KDeclScalar("k_len", "i32", KSelect(
                    KBinOp("<", KBinOp("+", KVar("k0"), KLit(bk, "i32")), k_dim_e_cpu),
                    KLit(bk, "i32"), KBinOp("-", k_dim_e_cpu, KVar("k0")),
                )),
                KLoop("r", KLit(0, "i32"), KVar("t_cnt"), KLit(1, "i32"), r_inner_pre + [
                    KLoop("c_i", KLit(0, "i32"), KVar("v_cnt"), KLit(1, "i32"), _build_strided_dot_cpu_stmts(
                        acc_var=KArrayRef(f"z_{c.node_id}", [KVar("r"), KVar("c_i")]),
                        ci=ci,
                        tp=tp,
                        lhs_pref_k=lhs_pref_k,
                        rhs_pref_k=rhs_pref_k,
                        k_start_expr=KVar("k0"),
                        k_len_expr=KVar("k_len"),
                        simd_width=simd,
                        prefetch_rhs_next=(
                            KBinOp("+", KBinOp("*", KBinOp("+", KVar("v0"), KBinOp("+", KVar("c_i"), KLit(1, "i32"))), k_dim_e_cpu), KVar("k0"))
                            if can_prefetch_rhs else None
                        ),
                        loop_var=f"_dk_{c.node_id}",
                    )),
                ]),
            ]
            v_body.append(KLoop("k0", KLit(0, "i32"), k_dim_e_cpu, KLit(bk, "i32"), k_body, dot_k_chunk=bk))

        # Reduce chunk using actual AST `fold_stmts` + `fold_res`
        rc_body: List[KStmt] = []
        loc_vars = [KVar(f"mc_{t}") for t in fold_let.targets]
        for i_t, t in enumerate(fold_let.targets):
            st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
            rc_body.append(KDeclScalar(f"mc_{t}", st_dt))
        rc_body.append(KMonoidInit(minfo, loc_vars))

        vmap_c = {row_var: KBinOp("+", KVar("t0"), KVar("r")), col_var: KBinOp("+", KVar("v0"), KVar("c_i"))}
        cmap_c = {c.node_id: KArrayRef(f"z_{c.node_id}", [KVar("r"), KVar("c_i")]) for c in contracts}
        absent_lets_p2c: Dict[str, Expr] = _collect_absent_lets(fold.body_stmts)
        whole_act_p2c, res_unwrapped_p2c = _unwrap_absent_mask(fold.result, absent_lets_p2c)
        inner_c: List[KStmt] = []
        for pl in row_dep_pre_cpu:
            inner_c.append(KDeclScalar(pl.targets[0], _infer_ml_scalar_dtype(pl.rhs, tp), _lower_expr(pl.rhs, tp, vmap_c, {}, fast_math)))
        for bst in fold.body_stmts:
            assert isinstance(bst, LetStmt)
            if bst.targets[0] in absent_lets_p2c:
                continue
            inner_c.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, vmap_c, cmap_c, fast_math)))
        comp_exprs = _monoid_component_inputs(res_unwrapped_p2c, minfo)
        comp_guards_p2c = [_unwrap_absent_mask(ce, absent_lets_p2c) for ce in comp_exprs]
        if whole_act_p2c is None and all(cg is None for cg, _ in comp_guards_p2c):
            src_vars = []
            for comp, (_, ce_in) in zip(minfo.components, comp_guards_p2c):
                kv = _lower_expr(ce_in, tp, vmap_c, cmap_c, fast_math)
                src_vars.extend(_monoid_comp_src_kexprs(comp, kv, vmap_c[col_var]))
            inner_c.append(KMonoidCombine(minfo, loc_vars, src_vars, fast_math=fast_math))
        else:
            pos_s = 0
            for comp, (cg, ce_in) in zip(minfo.components, comp_guards_p2c):
                eff_c = whole_act_p2c if cg is None else (cg if whole_act_p2c is None else BinOp("&&", whole_act_p2c, cg))
                c_ar = _monoid_comp_state_arity(comp)
                c_minfo = MonoidInfo(comp, (comp,), c_ar, 1)
                c_sv = loc_vars[pos_s : pos_s + c_ar]
                pos_s += c_ar
                kv = _lower_expr(ce_in, tp, vmap_c, cmap_c, fast_math)
                c_src = _monoid_comp_src_kexprs(comp, kv, vmap_c[col_var])
                comb_st = KMonoidCombine(c_minfo, c_sv, c_src, fast_math=fast_math)
                if eff_c is not None:
                    inner_c.append(KIf(_lower_expr(eff_c, tp, vmap_c, cmap_c, fast_math), uniformity="laneVarying", then_body=[comb_st]))
                else:
                    inner_c.append(comb_st)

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


def _compute_dyn_smem_bytes(stmts: List[KStmt]) -> int:
    """Compute exact dynamic shared-memory bytes matching `bean_emit._emit_gpu`."""
    dyn_decls = [st for st in stmts if isinstance(st, KDeclSmem) and st.dynamic]
    if not dyn_decls:
        return 0
    _lp1 = ("f8e4m3", "f8e5m2", "i8", "u8", "i4x2", "f4e2m1x2")
    uses_typed = any(
        st.dtype in ("bf16", "f16", "u32")
        or st.dtype in _lp1
        or getattr(st, "alias_byte_offset", None) is not None
        for st in dyn_decls
    )
    if not uses_typed:
        seq_f = sum(st.stages * st.elems_per_stage for st in dyn_decls if not getattr(st, "alias_offset_zero", False))
        ov_f = max((st.stages * st.elems_per_stage for st in dyn_decls if getattr(st, "alias_offset_zero", False)), default=0)
        return max(seq_f, ov_f) * 4
    cur = 0
    max_b = 0
    for st in dyn_decls:
        eb = 1 if st.dtype in _lp1 else (2 if st.dtype in ("bf16", "f16") else 4)
        slab_b = st.stages * st.elems_per_stage * eb
        if getattr(st, "alias_byte_offset", None) is not None:
            ao = int(st.alias_byte_offset)
            max_b = max(max_b, ao + slab_b)
        elif getattr(st, "alias_offset_zero", False):
            max_b = max(max_b, slab_b)
        else:
            cur = (cur + 15) & ~15
            cur += slab_b
            max_b = max(max_b, cur)
    return max_b


# ============================================================================
# Bean v0.5.2: Operand-View, Sub-K Slice, k_gather & K-Mask KExpr Lowering
# ============================================================================

def _expr_has_slice_v052(x: Expr) -> bool:
    if isinstance(x, IndexExpr):
        return x.is_slice
    if isinstance(x, UnaryOp):
        return _expr_has_slice_v052(x.arg)
    if isinstance(x, ClampExpr):
        return _expr_has_slice_v052(x.expr)
    if isinstance(x, BinOp):
        return _expr_has_slice_v052(x.lhs) or _expr_has_slice_v052(x.rhs)
    if isinstance(x, BlockScaleExpr):
        return _expr_has_slice_v052(x.expr)
    if isinstance(x, MaskExpr):
        return _expr_has_slice_v052(x.true_val) or _expr_has_slice_v052(x.false_val)
    return False


def _lower_contract_operand_at_k(
    op_e: Expr,
    tp: TypedProgram,
    vmap: Dict[str, KExpr],
    k_pos_k: KExpr,
    fast_math: bool,
    *,
    k_gather_smem: Optional[str] = None,
    k_gather_slot: Optional[KExpr] = None,
    k_tile_local_k: Optional[KExpr] = None,
    skip_block_scale: bool = False,
    skip_cast: bool = False,
    ns: Optional[_NonScalarEnv] = None,
) -> KExpr:
    """Lower an explicit contraction operand view (IndexExpr, SliceRange, k_gather,
    cast view, ClampExpr, BlockScaleExpr, linear K-fold BinOp, or MaskExpr(..., absent))
    at logical contraction step `k_pos_k` to a pure scalar `KExpr` with exact `bean_interp`
    semantics and clamped/bounds-guarded leaf slice loads."""
    if isinstance(op_e, MaskExpr) and isinstance(op_e.false_val, AbsentExpr):
        return _lower_contract_operand_at_k(
            op_e.true_val, tp, vmap, k_pos_k, fast_math,
            k_gather_smem=k_gather_smem, k_gather_slot=k_gather_slot, k_tile_local_k=k_tile_local_k,
            skip_block_scale=skip_block_scale, skip_cast=skip_cast, ns=ns,
        )
    if isinstance(op_e, BlockScaleExpr):
        inner_k = _lower_contract_operand_at_k(
            op_e.expr, tp, vmap, k_pos_k, fast_math,
            k_gather_smem=k_gather_smem, k_gather_slot=k_gather_slot, k_tile_local_k=k_tile_local_k,
            skip_block_scale=skip_block_scale, skip_cast=skip_cast, ns=ns,
        )
        if skip_block_scale:
            return inner_k
        assert isinstance(op_e.scale, IndexExpr)
        sc_p = tp.input_map[op_e.scale.tensor]
        sc_k_ax = op_e.scale.slice_axes[0]
        sc_k_dim_k = _k_dim_kexpr(sc_p.shape[sc_k_ax])
        blk_raw = KBinOp("/", k_pos_k, KLit(int(op_e.block_size), "i32"))
        blk_cl = KSelect(
            KBinOp("<", blk_raw, KLit(0, "i32")),
            KLit(0, "i32"),
            KSelect(KBinOp(">=", blk_raw, sc_k_dim_k), KBinOp("-", sc_k_dim_k, KLit(1, "i32")), blk_raw),
        )
        sc_idxs = [
            blk_cl if ax == sc_k_ax else _lower_index_expr(ix, tp, vmap, {}, fast_math)
            for ax, ix in enumerate(op_e.scale.indices)
        ]
        sc_ld = KLoadGmem(op_e.scale.tensor, _u64_offset(sc_p.shape, sc_idxs), dtype=sc_p.dtype)
        return KBinOp("*", inner_k, sc_ld)
    if isinstance(op_e, ClampExpr):
        xv = _lower_contract_operand_at_k(
            op_e.expr, tp, vmap, k_pos_k, fast_math,
            k_gather_smem=k_gather_smem, k_gather_slot=k_gather_slot, k_tile_local_k=k_tile_local_k,
            skip_block_scale=skip_block_scale, skip_cast=skip_cast, ns=ns,
        )
        lov = _lower_expr(op_e.lo, tp, vmap, {}, fast_math)
        hiv = _lower_expr(op_e.hi, tp, vmap, {}, fast_math)
        return KBinOp("min", KBinOp("max", xv, lov), hiv)
    if isinstance(op_e, UnaryOp) and op_e.op in ("f8e4m3", "f8e5m2", "i8", "bf16", "f16"):
        inner_k = _lower_contract_operand_at_k(
            op_e.arg, tp, vmap, k_pos_k, fast_math,
            k_gather_smem=k_gather_smem, k_gather_slot=k_gather_slot, k_tile_local_k=k_tile_local_k,
            skip_block_scale=skip_block_scale, skip_cast=False, ns=ns,
        )
        if skip_cast:
            return inner_k
        return KUnOp(op_e.op, inner_k)
    if isinstance(op_e, BinOp) and op_e.op in ("+", "-", "*") and _expr_has_slice_v052(op_e):
        lk = (
            _lower_contract_operand_at_k(
                op_e.lhs, tp, vmap, k_pos_k, fast_math,
                k_gather_smem=k_gather_smem, k_gather_slot=k_gather_slot, k_tile_local_k=k_tile_local_k,
                skip_block_scale=skip_block_scale, skip_cast=skip_cast, ns=ns,
            )
            if _expr_has_slice_v052(op_e.lhs)
            else _lower_expr(op_e.lhs, tp, vmap, {}, fast_math)
        )
        rk = (
            _lower_contract_operand_at_k(
                op_e.rhs, tp, vmap, k_pos_k, fast_math,
                k_gather_smem=k_gather_smem, k_gather_slot=k_gather_slot, k_tile_local_k=k_tile_local_k,
                skip_block_scale=skip_block_scale, skip_cast=skip_cast, ns=ns,
            )
            if _expr_has_slice_v052(op_e.rhs)
            else _lower_expr(op_e.rhs, tp, vmap, {}, fast_math)
        )
        return KBinOp(op_e.op, lk, rk)
    if isinstance(op_e, IndexExpr) and op_e.is_slice:
        t_nm = op_e.tensor
        s_ax = op_e.slice_axes[0]
        k_ix = op_e.indices[s_ax]
        if ns is not None and t_nm in ns.views:
            base_tn, perm = ns.views[t_nm]
            p_p = tp.input_map[base_tn]
            leaf_k_dim_k = _k_dim_kexpr(p_p.shape[perm[s_ax]])
        else:
            base_tn = t_nm
            perm = None
            p_p = tp.input_map[t_nm]
            leaf_k_dim_k = _k_dim_kexpr(p_p.shape[s_ax])

        hi_bound_k: KExpr = leaf_k_dim_k
        kg_valid_k: Optional[KExpr] = None
        if isinstance(k_ix, SliceRange):
            lo_raw = _lower_index_expr(k_ix.start, tp, vmap, {}, fast_math) if k_ix.start is not None else KLit(0, "i32")
            hi_raw = _lower_index_expr(k_ix.stop, tp, vmap, {}, fast_math) if k_ix.stop is not None else leaf_k_dim_k
            st_raw = _lower_index_expr(k_ix.step, tp, vmap, {}, fast_math) if k_ix.step is not None else KLit(1, "i32")
            lo_cl = KSelect(KBinOp("<", lo_raw, KLit(0, "i32")), KLit(0, "i32"), lo_raw)
            hi_bound_k = KSelect(KBinOp(">", hi_raw, leaf_k_dim_k), leaf_k_dim_k, hi_raw)
            st_cl = KSelect(KBinOp("<", st_raw, KLit(1, "i32")), KLit(1, "i32"), st_raw)
            eff_k: KExpr = KBinOp("+", lo_cl, KBinOp("*", k_pos_k, st_cl))
        elif isinstance(k_ix, SafeIdxExpr) and k_ix.op == "clamp_idx" and isinstance(k_ix.expr, IndexExpr):
            if k_gather_smem is not None and k_tile_local_k is not None:
                eff_k = KLoadSmem(k_gather_smem, k_gather_slot, k_tile_local_k, dtype="i32")
            else:
                kg_t = k_ix.expr.tensor
                kg_len_k = _k_dim_kexpr(tp.input_map[kg_t].shape[0])
                kg_bnd_k = _k_dim_kexpr(k_ix.bound_dim)
                kg_valid_k = KBinOp("&&", KBinOp("&&", KBinOp(">=", k_pos_k, KLit(0, "i32")), KBinOp("<", k_pos_k, kg_len_k)), KBinOp(">", kg_bnd_k, KLit(0, "i32")))
                safe_kp = KSelect(kg_valid_k, k_pos_k, KLit(0, "i32"))
                raw_kg = KLoadGmem(kg_t, safe_kp, dtype="i32")
                eff_k = KSelect(
                    KBinOp("<", raw_kg, KLit(0, "i32")),
                    KLit(0, "i32"),
                    KSelect(KBinOp(">=", raw_kg, kg_bnd_k), KBinOp("-", kg_bnd_k, KLit(1, "i32")), raw_kg),
                )
        else:
            eff_k = k_pos_k

        inb_k: KExpr = KBinOp(
            "&&",
            KBinOp(">=", eff_k, KLit(0, "i32")),
            KBinOp("&&", KBinOp("<", eff_k, hi_bound_k), KBinOp("<", eff_k, leaf_k_dim_k)),
        )
        if kg_valid_k is not None:
            inb_k = KBinOp("&&", kg_valid_k, inb_k)

        if perm is not None:
            view_kidxs = [
                eff_k if ax == s_ax else _lower_index_expr(ix, tp, vmap, {}, fast_math)
                for ax, ix in enumerate(op_e.indices)
            ]
            orig_kidxs: List[KExpr] = [KLit(0, "i32")] * len(perm)
            for p_ax, ki_e in enumerate(view_kidxs):
                orig_kidxs[perm[p_ax]] = ki_e
            ld_e: KExpr = KLoadGmem(base_tn, _u64_offset(p_p.shape, orig_kidxs), dtype=p_p.dtype)
        else:
            full_kidxs = [
                eff_k if ax == s_ax else _lower_index_expr(ix, tp, vmap, {}, fast_math)
                for ax, ix in enumerate(op_e.indices)
            ]
            ld_e = KLoadGmem(t_nm, _u64_offset(p_p.shape, full_kidxs), dtype=p_p.dtype)
        ld_f: KExpr = KUnOp("f32", ld_e) if p_p.dtype in ("i8", "u8") else ld_e
        return KSelect(inb_k, ld_f, KLit(0.0, "f32"))
    return _lower_expr(op_e, tp, vmap, {}, fast_math)


def _build_contract_k_steps_expr(
    ci: ContractInfo,
    tp: TypedProgram,
    vmap: Dict[str, KExpr],
    fast_math: bool,
) -> KExpr:
    """Compute the intersected logical contraction step count across ALL leaf SliceRange slices
    in LHS & RHS (exact match with `bean_interp`), clamping `lo >= 0`, `hi <= k_dim`, `step >= 1`."""
    cur: KExpr = _k_dim_kexpr(ci.k_dim)
    all_sr = list(ci.all_slice_ranges)
    if not all_sr:
        if ci.lhs_slice_range is not None:
            all_sr.append((ci.lhs_slice_range, ci.k_dim))
        if ci.rhs_slice_range is not None:
            all_sr.append((ci.rhs_slice_range, ci.k_dim))
    for sr_i, sr_kdim in all_sr:
        dk_e = _k_dim_kexpr(sr_kdim)
        lo_e = _lower_index_expr(sr_i.start, tp, vmap, {}, fast_math) if sr_i.start is not None else KLit(0, "i32")
        hi_e = _lower_index_expr(sr_i.stop, tp, vmap, {}, fast_math) if sr_i.stop is not None else dk_e
        st_e = _lower_index_expr(sr_i.step, tp, vmap, {}, fast_math) if sr_i.step is not None else KLit(1, "i32")
        lo_cl = KSelect(KBinOp("<", lo_e, KLit(0, "i32")), KLit(0, "i32"), lo_e)
        hi_cl = KSelect(KBinOp(">", hi_e, dk_e), dk_e, hi_e)
        st_cl = KSelect(KBinOp("<", st_e, KLit(1, "i32")), KLit(1, "i32"), st_e)
        st_i = KSelect(
            KBinOp(">", hi_cl, lo_cl),
            KBinOp("/", KBinOp("+", KBinOp("-", hi_cl, lo_cl), KBinOp("-", st_cl, KLit(1, "i32"))), st_cl),
            KLit(0, "i32"),
        )
        cur = KSelect(KBinOp("<", st_i, cur), st_i, cur)
    return cur


def _build_sp24_ngroups_expr(ci: ContractInfo) -> KExpr:
    """Compute exact 2:4 group count `min(K // 4, KH // 2, KM * 8)` identically across all targets."""
    g_k = KBinOp(">>", _k_dim_kexpr(ci.k_dim), KLit(2, "i32"))
    g_kh = KBinOp(">>", _k_dim_kexpr(ci.sp24_k_half_dim or ci.k_dim), KLit(1, "i32"))
    g_km = KBinOp("<<", _k_dim_kexpr(ci.sp24_k_meta_dim or "0"), KLit(3, "i32"))
    m1 = KSelect(KBinOp("<", g_k, g_kh), g_k, g_kh)
    return KSelect(KBinOp("<", m1, g_km), m1, g_km)


def _emit_v052_scalar_contract_stmts(
    c_e: Any,
    ci: ContractInfo,
    tp: TypedProgram,
    vmap: Dict[str, KExpr],
    acc_name: str,
    fast_math: bool,
    *,
    ns: Optional[_NonScalarEnv] = None,
    loop_suffix: str = "",
    warp_strided: Optional[Tuple[KExpr, int, MonoidInfo, int]] = None,
) -> List[KStmt]:
    """Unified exact scalar lowering for v0.5.2 contractions (`is_sp24`, `has_operand_view`,
    `has_sub_k`, `has_k_gather`) across CPU, GPU `par1d`, Pattern 2B, Pattern 3 FMA, and Pattern 4 `tile_fold`."""
    stmts: List[KStmt] = []
    lstart: KExpr = warp_strided[0] if warp_strided is not None else KLit(0, "i32")
    lstep: KExpr = KLit(warp_strided[1], "i32") if warp_strided is not None else KLit(1, "i32")
    lchunk: int = warp_strided[1] if warp_strided is not None else 1

    if ci.is_sp24:
        anz_p = tp.input_map[ci.lhs_tensor]
        am_t = ci.sp24_meta_tensor
        assert am_t is not None
        am_p = tp.input_map[am_t]
        b_p = tp.input_map[ci.rhs_tensor]
        anz_pref_e = [_resolve_nonscalar_expr(ix, tp, ns) for ix in ci.lhs_prefix_exprs] if ns is not None else ci.lhs_prefix_exprs
        am_pref_e = [_resolve_nonscalar_expr(ix, tp, ns) for ix in ci.sp24_meta_prefix_exprs] if ns is not None else ci.sp24_meta_prefix_exprs
        b_pref_e = [_resolve_nonscalar_expr(ix, tp, ns) for ix in ci.rhs_prefix_exprs] if ns is not None else ci.rhs_prefix_exprs
        anz_pref_k = _lower_prefix_kexprs(anz_pref_e, tp, vmap, fast_math)
        am_pref_k = _lower_prefix_kexprs(am_pref_e, tp, vmap, fast_math)
        b_pref_k = _lower_prefix_kexprs(b_pref_e, tp, vmap, fast_math)
        ng_e = _build_sp24_ngroups_expr(ci)
        gv = f"_g_sp_{c_e.node_id}{loop_suffix}"
        stmts.append(KDeclScalar(acc_name, "f32", KLit(0.0, "f32")))
        a0_ld: KExpr = KLoadGmem(ci.lhs_tensor, _u64_offset_with_k(anz_p.shape, anz_pref_k, ci.lhs_k_axis_resolved, KBinOp("<<", KVar(gv), KLit(1, "i32"))), dtype=anz_p.dtype)
        a1_ld: KExpr = KLoadGmem(ci.lhs_tensor, _u64_offset_with_k(anz_p.shape, anz_pref_k, ci.lhs_k_axis_resolved, KBinOp("+", KBinOp("<<", KVar(gv), KLit(1, "i32")), KLit(1, "i32"))), dtype=anz_p.dtype)
        b0_ld: KExpr = KLoadGmem(ci.rhs_tensor, _u64_offset_with_k(b_p.shape, b_pref_k, ci.rhs_k_axis_resolved, KVar(f"_k0_{gv}")), dtype=b_p.dtype)
        b1_ld: KExpr = KLoadGmem(ci.rhs_tensor, _u64_offset_with_k(b_p.shape, b_pref_k, ci.rhs_k_axis_resolved, KVar(f"_k1_{gv}")), dtype=b_p.dtype)
        if anz_p.dtype in ("i8", "u8"):
            a0_ld = KUnOp("f32", a0_ld); a1_ld = KUnOp("f32", a1_ld)
        if b_p.dtype in ("i8", "u8"):
            b0_ld = KUnOp("f32", b0_ld); b1_ld = KUnOp("f32", b1_ld)
        stmts.append(KLoop(gv, lstart, ng_e, lstep, [
            KDeclScalar(f"_mw_{gv}", "u32", KLoadGmem(am_t, _u64_offset_with_k(am_p.shape, am_pref_k, ci.sp24_meta_k_axis, KBinOp(">>", KVar(gv), KLit(3, "i32"))), dtype="u32")),
            KDeclScalar(f"_sh_{gv}", "i32", KBinOp("<<", KBinOp("&", KVar(gv), KLit(7, "i32")), KLit(2, "i32"))),
            KDeclScalar(f"_k0_{gv}", "i32", KBinOp("+", KBinOp("<<", KVar(gv), KLit(2, "i32")), KUnOp("i32", KBinOp("&", KBinOp(">>", KVar(f"_mw_{gv}"), KVar(f"_sh_{gv}")), KLit(3, "u32"))))),
            KDeclScalar(f"_k1_{gv}", "i32", KBinOp("+", KBinOp("<<", KVar(gv), KLit(2, "i32")), KUnOp("i32", KBinOp("&", KBinOp(">>", KVar(f"_mw_{gv}"), KBinOp("+", KVar(f"_sh_{gv}"), KLit(2, "i32"))), KLit(3, "u32"))))),
            KAssign(KVar(acc_name), KFma(a0_ld, b0_ld, KVar(acc_name))),
            KAssign(KVar(acc_name), KFma(a1_ld, b1_ld, KVar(acc_name))),
        ], dot_k_chunk=lchunk))
    else:
        assert isinstance(c_e, ContractExpr)
        n_st_e = _build_contract_k_steps_expr(ci, tp, vmap, fast_math)
        kv = f"_kv_{c_e.node_id}{loop_suffix}"
        stmts.append(KDeclScalar(acc_name, "f32", KLit(0.0, "f32")))
        step_b: List[KStmt] = [
            KAssign(KVar(acc_name), KFma(
                _lower_contract_operand_at_k(c_e.lhs, tp, vmap, KVar(kv), fast_math, ns=ns),
                _lower_contract_operand_at_k(c_e.rhs, tp, vmap, KVar(kv), fast_math, ns=ns),
                KVar(acc_name),
            )),
        ]
        if ci.k_mask_pred is not None:
            step_b = [KIf(
                _lower_k_mask_pred_at_k(ci.k_mask_pred, n_st_e, tp, vmap, KVar(kv), fast_math),
                uniformity="laneVarying",
                then_body=step_b,
            )]
        stmts.append(KLoop(kv, lstart, n_st_e, lstep, step_b, dot_k_chunk=lchunk))

    if warp_strided is not None:
        _, ws_w, sum_m_w, wmask_w = warp_strided
        stmts.append(KWarpReduce(sum_m_w, [KVar(acc_name)], wmask_w, fast_math=False, warp_size=ws_w))
    return stmts


def _lower_k_mask_pred_at_k(
    cond_e: Expr,
    k_len_k: KExpr,
    tp: TypedProgram,
    vmap: Dict[str, KExpr],
    k_pos_k: KExpr,
    fast_math: bool,
) -> KExpr:
    """Lower `mask(k_pred, ..., absent)` condition at logical K index `k_pos_k`."""
    def _ev(x: Expr) -> KExpr:
        if isinstance(x, IndexExpr) and x.is_slice:
            mp = tp.input_map[x.tensor]
            s_ax = x.slice_axes[0]
            mk_dim_k = _k_dim_kexpr(mp.shape[s_ax])
            # Support both element-level KMask[K] and block-level KBlockMask[K_blk] (blk_k = K / K_blk)
            blk_sz = KSelect(
                KBinOp("&&", KBinOp(">", mk_dim_k, KLit(0, "i32")), KBinOp("<", mk_dim_k, k_len_k)),
                KBinOp("/", k_len_k, mk_dim_k),
                KLit(1, "i32"),
            )
            eff_mk_raw = KBinOp("/", k_pos_k, KSelect(KBinOp(">", blk_sz, KLit(0, "i32")), blk_sz, KLit(1, "i32")))
            eff_mk = KSelect(
                KBinOp("<", eff_mk_raw, KLit(0, "i32")),
                KLit(0, "i32"),
                KSelect(KBinOp(">=", eff_mk_raw, mk_dim_k), KBinOp("-", mk_dim_k, KLit(1, "i32")), eff_mk_raw),
            )
            idxs = [eff_mk if ax == s_ax else _lower_index_expr(ix, tp, vmap, {}, fast_math) for ax, ix in enumerate(x.indices)]
            return KLoadGmem(x.tensor, _u64_offset(mp.shape, idxs), dtype=mp.dtype)
        if isinstance(x, BinOp):
            return KBinOp(x.op, _ev(x.lhs), _ev(x.rhs))
        if isinstance(x, UnaryOp):
            return KUnOp(x.op, _ev(x.arg))
        return _lower_expr(x, tp, vmap, {}, fast_math)
    return _ev(cond_e)


def _snap_divisor(n: int, req: int) -> int:
    """Return the largest positive divisor of `n` that is `<= req` (at least 1)."""
    req = max(1, min(req, n))
    for d in range(req, 0, -1):
        if n % d == 0:
            return d
    return 1


def _is_expr_homogeneous_linear_in(e: Expr, target_cid: str, lin_vars: Set[str]) -> bool:
    """True iff `e` is strictly linear (zero constant offset) in contraction `target_cid`,
    making K-splitting with `atomicAdd` mathematically exact (up to FP associativity)."""
    if isinstance(e, (ContractExpr, ContractSp24Expr)):
        return e.node_id == target_cid
    if isinstance(e, VarRef):
        return e.name in lin_vars
    if isinstance(e, UnaryOp):
        return e.op == "-" and _is_expr_homogeneous_linear_in(e.arg, target_cid, lin_vars)
    if isinstance(e, BinOp):
        if e.op in ("+", "-"):
            return (
                _is_expr_homogeneous_linear_in(e.lhs, target_cid, lin_vars)
                and _is_expr_homogeneous_linear_in(e.rhs, target_cid, lin_vars)
            )
        if e.op == "*":
            l_lin = _is_expr_homogeneous_linear_in(e.lhs, target_cid, lin_vars)
            r_lin = _is_expr_homogeneous_linear_in(e.rhs, target_cid, lin_vars)
            l_has = bool(find_contracts_in_expr(e.lhs)) or bool(_free_vars_expr(e.lhs) & lin_vars)
            r_has = bool(find_contracts_in_expr(e.rhs)) or bool(_free_vars_expr(e.rhs) & lin_vars)
            return (l_lin and not r_has) or (r_lin and not l_has)
        if e.op == "/":
            l_lin = _is_expr_homogeneous_linear_in(e.lhs, target_cid, lin_vars)
            r_has = bool(find_contracts_in_expr(e.rhs)) or bool(_free_vars_expr(e.rhs) & lin_vars)
            return l_lin and not r_has
    return False


def _is_split_k_eligible(
    tp: TypedProgram,
    p1: ParStmt,
    contracts: List[ContractExpr],
    bpars: List[ParStmt],
    hoisted_batch_lets: List[LetStmt],
    *,
    split_k_mode: str = "atomic",
) -> bool:
    """Check whether Split-K via `blockIdx.z` is mathematically exact and portable.
    - `atomic` mode: single-kernel atomicAdd for homogeneous-linear epilogues (`f32`/`bf16`/`f16`, 2D or batched).
    - `workspace` mode: 2-phase deterministic FP32 workspace reduction + arbitrary epilogue (`bf16`/`f16`/`f32`,
      bias, residual, SiLU, GELU, activation grads, multi-output, 2D or batched!)."""
    if len(contracts) != 1:
        return False
    if split_k_mode == "workspace":
        stores_ws = [st for st in p1.body if isinstance(st, StoreStmt)]
        return len(stores_ws) > 0 and all(not st.is_atomic for st in stores_ws)
    cid = contracts[0].node_id
    lin_vars: Set[str] = set()
    stores: List[StoreStmt] = []
    for st in p1.body:
        if st in hoisted_batch_lets:
            continue
        if isinstance(st, LetStmt):
            if len(st.targets) == 1 and _is_expr_homogeneous_linear_in(st.rhs, cid, lin_vars):
                lin_vars.add(st.targets[0])
            elif find_contracts_in_expr(st.rhs) or (_free_vars_expr(st.rhs) & lin_vars):
                return False
        elif isinstance(st, StoreStmt):
            op = tp.output_map[st.target]
            if op.dtype not in ("f32", "bf16", "f16", "i32") or st.is_atomic:
                return False
            if not _is_expr_homogeneous_linear_in(st.rhs, cid, lin_vars):
                return False
            stores.append(st)
        else:
            return False
    return len(stores) > 0


# ============================================================================
# Pattern 3: 2D Nested `par m { par n { ... } }` with 0..K Independent Contractions
# ============================================================================

def _substitute_expr_vars(e: Expr, subst: Dict[str, Expr], depth: int = 0) -> Expr:
    if depth > 8 or not subst:
        return e
    if isinstance(e, VarRef):
        if e.name in subst:
            return _substitute_expr_vars(subst[e.name], subst, depth + 1)
        return e
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _substitute_expr_vars(e.expr, subst, depth + 1), e.bound_dim)
    if isinstance(e, IndexExpr):
        return IndexExpr(
            e.tensor,
            [None if ix is None else _substitute_expr_vars(ix, subst, depth + 1) for ix in e.indices],
        )
    if isinstance(e, BinOp):
        return BinOp(
            e.op,
            _substitute_expr_vars(e.lhs, subst, depth + 1),
            _substitute_expr_vars(e.rhs, subst, depth + 1),
        )
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _substitute_expr_vars(e.arg, subst, depth + 1))
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _substitute_expr_vars(e.expr, subst, depth + 1),
            _substitute_expr_vars(e.lo, subst, depth + 1),
            _substitute_expr_vars(e.hi, subst, depth + 1),
        )
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _substitute_expr_vars(e.cond, subst, depth + 1),
            _substitute_expr_vars(e.true_val, subst, depth + 1),
            _substitute_expr_vars(e.false_val, subst, depth + 1),
        )
    return e


def _extract_m_gather_from_pref(
    pref: List[Expr],
    m_var: str,
    tp: TypedProgram,
) -> Optional[Tuple[int, str, str]]:
    """If `pref[i]` is `clamp_idx(idx_buf[m_var], BoundDim)`, return `(i, idx_buf, BoundDim)`."""
    for i, ix in enumerate(pref):
        if isinstance(ix, SafeIdxExpr) and ix.op == "clamp_idx":
            inner = ix.expr
            if (
                isinstance(inner, IndexExpr)
                and inner.tensor in tp.input_map
                and len(inner.indices) == 1
                and isinstance(inner.indices[0], VarRef)
                and inner.indices[0].name == m_var
            ):
                return (i, inner.tensor, ix.bound_dim)
    return None


def _detect_ragged_csr_in_par2d(
    tp: TypedProgram,
    bpars: List[ParStmt],
    p0: ParStmt,
    p1: ParStmt,
) -> Optional[Tuple[str, str, str, IfStmt, List[Stmt]]]:
    """Detect P1-5 ragged CSR segment contraction in `_lower_par2d`:
      `par e in 0..E { par m in 0..TotalTokens { par n in 0..N { ... if m >= offsets[e] && m < offsets[e+1] { ... } } } }`
    Returns `(offsets_buf, seg_var, seg_bound, if_stmt, unwrapped_body)` or `None`.
    """
    if len(bpars) != 1:
        return None
    seg_par = bpars[0]
    tok_var = p0.var
    let_map: Dict[str, Expr] = {}
    for st in p1.body:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            let_map[st.targets[0]] = st.rhs

    def _acc_off(e: Expr) -> Optional[Tuple[str, int]]:
        e = _substitute_expr_vars(e, let_map)
        if isinstance(e, (ClampExpr, SafeIdxExpr)):
            return _acc_off(e.expr)
        if isinstance(e, IndexExpr) and e.tensor in tp.input_map and len(e.indices) == 1:
            if tp.input_map[e.tensor].dtype != "i32":
                return None
            ix0 = e.indices[0]
            if isinstance(ix0, SafeIdxExpr):
                ix0 = ix0.expr
            if isinstance(ix0, VarRef) and ix0.name == seg_par.var:
                return (e.tensor, 0)
            if isinstance(ix0, BinOp) and ix0.op == "+":
                if isinstance(ix0.lhs, VarRef) and ix0.lhs.name == seg_par.var and isinstance(ix0.rhs, NumLit) and int(ix0.rhs.value) == 1:
                    return (e.tensor, 1)
                if isinstance(ix0.rhs, VarRef) and ix0.rhs.name == seg_par.var and isinstance(ix0.lhs, NumLit) and int(ix0.lhs.value) == 1:
                    return (e.tensor, 1)
        return None

    def _match_csr_cond(cond: Expr) -> Optional[str]:
        parts: List[Expr] = []
        def _flat(x: Expr) -> None:
            if isinstance(x, BinOp) and x.op == "&&":
                _flat(x.lhs); _flat(x.rhs)
            else:
                parts.append(x)
        _flat(cond)
        lo_b: Optional[str] = None
        hi_b: Optional[str] = None
        for pt in parts:
            if not isinstance(pt, BinOp):
                continue
            if pt.op == ">=" and isinstance(pt.lhs, VarRef) and pt.lhs.name == tok_var:
                a = _acc_off(pt.rhs)
                if a is not None and a[1] == 0:
                    lo_b = a[0]
            elif pt.op == "<=" and isinstance(pt.rhs, VarRef) and pt.rhs.name == tok_var:
                a = _acc_off(pt.lhs)
                if a is not None and a[1] == 0:
                    lo_b = a[0]
            elif pt.op == "<" and isinstance(pt.lhs, VarRef) and pt.lhs.name == tok_var:
                a = _acc_off(pt.rhs)
                if a is not None and a[1] == 1:
                    hi_b = a[0]
            elif pt.op == ">" and isinstance(pt.rhs, VarRef) and pt.rhs.name == tok_var:
                a = _acc_off(pt.lhs)
                if a is not None and a[1] == 1:
                    hi_b = a[0]
        if lo_b is not None and lo_b == hi_b:
            return lo_b
        return None

    for idx_s, st in enumerate(p1.body):
        if isinstance(st, IfStmt) and not st.else_body:
            ob = _match_csr_cond(st.cond)
            if ob is not None:
                unwrapped = list(p1.body[:idx_s]) + list(st.then_body) + list(p1.body[idx_s + 1:])
                return (ob, seg_par.var, seg_par.bound, st, unwrapped)
    return None


def _lower_par2d(
    tp: TypedProgram,
    p0: ParStmt,
    p1: ParStmt,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
    batch_pars: Optional[List[ParStmt]] = None,
    init_ns: Optional[_NonScalarEnv] = None,
    hw_info: Optional[GpuHardwareInfo] = None,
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
    ns = init_ns.copy() if init_ns is not None else _NonScalarEnv()
    splitk_reduce_km: Optional[KernelModule] = None
    splitk_workspace_elems_expr: Optional[str] = None
    extra_output_params: List[Param] = []

    # Avoid shadowing user parameter/dim named `idx` inside cooperative SMEM load loops!
    _all_user_names = set(tp.input_map.keys()) | set(tp.output_map.keys()) | set(tp.dims)
    coop_idx_var = "_ld_i" if "idx" in _all_user_names else "idx"

    # P1-5: Detect ragged CSR segment contractions on GPU and unwrap the segment range `IfStmt`
    ragged_info = _detect_ragged_csr_in_par2d(tp, bpars, p0, p1) if target in ("cuda", "rocm") else None
    if ragged_info is not None:
        rag_offsets_buf, rag_seg_var, rag_seg_bound, _rag_if_st, rag_unwrapped_body = ragged_info
        p1 = ParStmt(node_id=p1.node_id, var=p1.var, bound=p1.bound, body=rag_unwrapped_body)
        contracts = find_contracts_in_stmt(p1)
    else:
        rag_offsets_buf = ""
        rag_seg_var = ""
        rag_seg_bound = ""

    def _has_if_stmt(stmts: Sequence[Stmt]) -> bool:
        for s in stmts:
            if isinstance(s, IfStmt):
                return True
        return False

    has_if_in_p1 = _has_if_stmt(p1.body)

    # Identify batch-only pre-lets AND axis-only pure `let` bindings (e.g. `let row = clamp_idx(idx[m], M_src)`)
    # so gathered contract operands remain separable for Tensor Core MMA lowering!
    hoisted_batch_lets: List[LetStmt] = []
    hoisted_batch_names: Set[str] = set()
    local_dep_vars: Dict[str, Set[str]] = {}
    contract_dep_lets: Set[str] = set()
    pre_contract_lets: List[LetStmt] = []
    unhoisted_locals: Set[str] = set()
    axis_let_subst: Dict[str, Expr] = {}
    for st in p1.body:
        if isinstance(st, LetStmt):
            fv = _free_vars_expr(st.rhs)
            exp_fv: Set[str] = set(fv)
            for v in fv:
                exp_fv.update(local_dep_vars.get(v, ()))
            for tgt_nm in st.targets:
                local_dep_vars[tgt_nm] = set(exp_fv)
            uses_c = bool(find_contracts_in_expr(st.rhs)) or bool(fv & contract_dep_lets)
            if uses_c:
                contract_dep_lets.update(st.targets)
                unhoisted_locals.update(st.targets)
            elif m_var not in exp_fv and n_var not in exp_fv and not (exp_fv - set(tp.dims) - set(tp.input_map.keys()) - {bp.var for bp in bpars} - hoisted_batch_names):
                hoisted_batch_lets.append(st)
                hoisted_batch_names.update(st.targets)
            elif len(st.targets) == 1 and ((m_var in exp_fv) ^ (n_var in exp_fv)):
                # Pure single-axis let (e.g. `let row = clamp_idx(idx[m], M_src)`): inlineable into contract prefixes!
                axis_let_subst[st.targets[0]] = _substitute_expr_vars(st.rhs, axis_let_subst)
                pre_contract_lets.append(st)
            else:
                pre_contract_lets.append(st)
                unhoisted_locals.update(st.targets)

    def _resolve_2axis_c(ci: ContractInfo) -> Tuple[bool, bool, str, List[Expr], str, List[Expr]]:
        if axis_let_subst:
            from dataclasses import replace as _dc_replace
            ci_sub = _dc_replace(
                ci,
                lhs_prefix_exprs=[_substitute_expr_vars(ix, axis_let_subst) for ix in ci.lhs_prefix_exprs],
                rhs_prefix_exprs=[_substitute_expr_vars(ix, axis_let_subst) for ix in ci.rhs_prefix_exprs],
            )
            return _resolve_2axis_contract(ci_sub, m_var, n_var, local_dep_vars, unhoisted_locals)
        return _resolve_2axis_contract(ci, m_var, n_var, local_dep_vars, unhoisted_locals)

    def _emit_ragged_cta_prelude(bm_r: int) -> None:
        """Emit O(E) prefix-tile CTA-to-(seg_e, m_base, m_stop) resolver in SMEM (`sRagMeta[4]`).
        Skips `seg_len == 0` empty experts in O(1), clamps `s0`/`s1` to `[0, m_bound]` even on
        adversarial/unsorted `offsets`, and exits excess CTAs immediately.
        """
        off_p = tp.input_map[rag_offsets_buf]
        off_len_k = _k_dim_kexpr(off_p.shape[0])
        m_bnd_k = KVar(m_bound)
        body.append(KDeclSmem("sRagMeta", "i32", elems_per_stage=4, stages=1, dynamic=False))
        def _clamp_0_m(e_k: KExpr) -> KExpr:
            return KSelect(
                KBinOp("<", e_k, KLit(0, "i32")),
                KLit(0, "i32"),
                KSelect(KBinOp(">", e_k, m_bnd_k), m_bnd_k, e_k),
            )
        def _clamp_off_idx(i_k: KExpr) -> KExpr:
            return KSelect(
                KBinOp("<", i_k, KLit(0, "i32")),
                KLit(0, "i32"),
                KSelect(KBinOp(">=", i_k, off_len_k), KBinOp("-", off_len_k, KLit(1, "i32")), i_k),
            )
        scan_body: List[KStmt] = [
            KDeclScalar("_r_cum", "i32", KLit(0, "i32")),
            KDeclScalar("_r_seg", "i32", KLit(-1, "i32")),
            KDeclScalar("_r_mb", "i32", KLit(0, "i32")),
            KDeclScalar("_r_me", "i32", KLit(0, "i32")),
            KLoop("_rs", KLit(0, "i32"), KVar(rag_seg_bound), KLit(1, "i32"), [
                KIf(KBinOp("<", KVar("_r_seg"), KLit(0, "i32")), uniformity="laneVarying", then_body=[
                    KDeclScalar("_rs0", "i32", _clamp_0_m(KLoadGmem(rag_offsets_buf, _clamp_off_idx(KVar("_rs")), dtype="i32"))),
                    KDeclScalar("_rs1", "i32", _clamp_0_m(KLoadGmem(rag_offsets_buf, _clamp_off_idx(KBinOp("+", KVar("_rs"), KLit(1, "i32"))), dtype="i32"))),
                    KDeclScalar("_rlen", "i32", KSelect(KBinOp(">", KVar("_rs1"), KVar("_rs0")), KBinOp("-", KVar("_rs1"), KVar("_rs0")), KLit(0, "i32"))),
                    KDeclScalar("_rnt", "i32", KSelect(KBinOp(">", KVar("_rlen"), KLit(0, "i32")), KBinOp("/", KBinOp("+", KVar("_rlen"), KLit(bm_r - 1, "i32")), KLit(bm_r, "i32")), KLit(0, "i32"))),
                    KIf(
                        KBinOp("&&", KBinOp(">", KVar("_rnt"), KLit(0, "i32")), KBinOp("<", KVar("blockIdx.y"), KBinOp("+", KVar("_r_cum"), KVar("_rnt")))),
                        uniformity="laneVarying",
                        then_body=[
                            KAssign(KVar("_r_seg"), KVar("_rs")),
                            KAssign(KVar("_r_mb"), KBinOp("+", KVar("_rs0"), KBinOp("*", KBinOp("-", KVar("blockIdx.y"), KVar("_r_cum")), KLit(bm_r, "i32")))),
                            KAssign(KVar("_r_me"), KVar("_rs1")),
                        ],
                    ),
                    KAssign(KVar("_r_cum"), KBinOp("+", KVar("_r_cum"), KVar("_rnt"))),
                ]),
            ]),
            KStoreSmem("sRagMeta", None, KLit(0, "i32"), KVar("_r_seg"), dtype="i32"),
            KStoreSmem("sRagMeta", None, KLit(1, "i32"), KVar("_r_mb"), dtype="i32"),
            KStoreSmem("sRagMeta", None, KLit(2, "i32"), KVar("_r_me"), dtype="i32"),
        ]
        body.append(KIf(KBinOp("==", KVar("threadIdx.x"), KLit(0, "i32")), uniformity="laneVarying", then_body=scan_body))
        body.append(KCtaBarrier())
        body.append(KDeclScalar(rag_seg_var, "i32", KLoadSmem("sRagMeta", None, KLit(0, "i32"), dtype="i32")))
        body.append(KEarlyReturn(KBinOp("<", KVar(rag_seg_var), KLit(0, "i32")), uniformity="ctaUniform"))
        body.append(KDeclScalar("m_base", "i32", KLoadSmem("sRagMeta", None, KLit(1, "i32"), dtype="i32")))
        body.append(KDeclScalar("_rag_m_stop", "i32", KLoadSmem("sRagMeta", None, KLit(2, "i32"), dtype="i32")))

    def _emit_epilogue_stmts_rec(
        stmts: Sequence[Stmt],
        vmap_e: Dict[str, KExpr],
        cmap_e: Dict[str, KExpr],
        slot_sfx: str,
        ownership_fn: Any,
        *,
        skip_stmts: Optional[Set[int]] = None,
        smem_epi_coords: Optional[Tuple[str, str, int]] = None,
        is_atomic_override: bool = False,
        ep_ns: Optional[_NonScalarEnv] = None,
    ) -> List[KStmt]:
        out_e: List[KStmt] = []
        loc_vmap = dict(vmap_e)
        for st in stmts:
            if skip_stmts is not None and id(st) in skip_stmts:
                continue
            if isinstance(st, LetStmt):
                if ep_ns is not None and _bind_nonscalar_let(st.targets[0], st.rhs, tp, ep_ns):
                    continue
                srhs = _resolve_nonscalar_expr(st.rhs, tp, ep_ns) if ep_ns is not None else st.rhs
                vname = f"{st.targets[0]}{slot_sfx}"
                out_e.append(KDeclScalar(vname, _infer_ml_scalar_dtype(srhs, tp), _lower_expr(srhs, tp, loc_vmap, cmap_e, fast_math)))
                if slot_sfx:
                    loc_vmap[st.targets[0]] = KVar(vname)
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                srhs = _resolve_nonscalar_expr(st.rhs, tp, ep_ns) if ep_ns is not None else st.rhs
                val_k = (
                    _lower_int_expr(srhs, tp, loc_vmap, cmap_e, fast_math)
                    if op.dtype == "i32" and (_is_int_expr(srhs, tp) or _exact_i32_lit(srhs) is not None)
                    else _lower_expr(srhs, tp, loc_vmap, cmap_e, fast_math)
                )
                if smem_epi_coords is not None:
                    lm_v, ln_v, bn_v = smem_epi_coords
                    out_e.append(KStoreSmem(
                        "sEpi", None,
                        KBinOp("+", KBinOp("*", KVar(lm_v), KLit(bn_v, "i32")), KVar(ln_v)),
                        val_k, dtype=op.dtype,
                    ))
                else:
                    kidxs = [
                        _lower_index_expr(_resolve_nonscalar_expr(ix, tp, ep_ns) if ep_ns is not None else ix, tp, loc_vmap, cmap_e, fast_math)
                        for ix in st.indices
                    ]
                    is_at = st.is_atomic or is_atomic_override
                    out_e.append(KStoreGmem(
                        tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                        val=val_k, dtype=op.dtype, is_atomic=is_at,
                        ownership=ownership_fn(is_at),
                    ))
            elif isinstance(st, IfStmt):
                cond_e = _resolve_nonscalar_expr(st.cond, tp, ep_ns) if ep_ns is not None else st.cond
                tb = _emit_epilogue_stmts_rec(
                    st.then_body, loc_vmap, cmap_e, slot_sfx, ownership_fn,
                    skip_stmts=None, smem_epi_coords=smem_epi_coords, is_atomic_override=is_atomic_override, ep_ns=ep_ns,
                )
                eb = _emit_epilogue_stmts_rec(
                    st.else_body, loc_vmap, cmap_e, slot_sfx, ownership_fn,
                    skip_stmts=None, smem_epi_coords=smem_epi_coords, is_atomic_override=is_atomic_override, ep_ns=ep_ns,
                ) if st.else_body else []
                out_e.append(KIf(_lower_expr(cond_e, tp, loc_vmap, cmap_e, fast_math), uniformity="laneVarying", then_body=tb, else_body=eb))
            elif isinstance(st, WhileTileStmt):
                out_e.extend(_lower_while_tile_kstmts(
                    st, tp, loc_vmap, _collect_prog_int_vars(tp),
                    lambda ex, v_m, i_v: _lower_expr(_resolve_nonscalar_expr(ex, tp, ep_ns) if ep_ns is not None else ex, tp, v_m, cmap_e, fast_math, int_vars=i_v),
                    lambda ex, v_m, i_v: _lower_int_expr(_resolve_nonscalar_expr(ex, tp, ep_ns) if ep_ns is not None else ex, tp, v_m, cmap_e, fast_math, int_vars=i_v),
                    lambda bs, v_m, _iv: _emit_epilogue_stmts_rec(
                        bs, v_m, cmap_e, slot_sfx, ownership_fn,
                        skip_stmts=None, smem_epi_coords=smem_epi_coords, is_atomic_override=is_atomic_override, ep_ns=ep_ns,
                    ),
                    lane_tag=slot_sfx,
                ))
        return out_e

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

    _tc_1b_dtypes = ("i8", "f8e4m3", "f8e5m2")
    _tc_all_dtypes = ("bf16", "f16", "i8", "f8e4m3", "f8e5m2")

    def _eff_c_dt(c_node) -> Tuple[str, str]:
        ci_c = tp.contracts[c_node.node_id]
        la = ci_c.lhs_cast_dtype or tp.input_map[ci_c.lhs_tensor].dtype
        rb = ci_c.rhs_cast_dtype or tp.input_map[ci_c.rhs_tensor].dtype
        return la, rb

    def _is_tc_contract_pair(la: str, rb: str) -> bool:
        if la in _tc_all_dtypes and la == rb:
            return True
        if {la, rb} <= {"f8e4m3", "f8e5m2"}:
            return True
        return False

    has_v052_contract_feat = any(
        tp.contracts[c.node_id].is_sp24
        or tp.contracts[c.node_id].has_operand_view
        or tp.contracts[c.node_id].has_sub_k
        or tp.contracts[c.node_id].has_k_gather
        for c in contracts
    )
    has_1b_tc_contract = (
        len(contracts) > 0
        and any(_eff_c_dt(c)[0] in _tc_1b_dtypes for c in contracts)
    )
    has_mixed_tc_dtypes = (
        len(contracts) >= 2
        and len({_eff_c_dt(c) for c in contracts}) > 1
    )
    has_sp24_contract = any(tp.contracts[c.node_id].is_sp24 for c in contracts)

    # Item 1: Check whether any SliceRange bound/step depends on per-cell m_var/n_var/unhoisted_locals
    # (non-separable for CTA-level TC-MMA -> fall back to per-cell FMA where loop vars are in scope).
    def _has_axis_dep_slice_range(ci_c: ContractInfo) -> bool:
        srs = [sr for sr, _ in ci_c.all_slice_ranges]
        if not srs:
            if ci_c.lhs_slice_range is not None:
                srs.append(ci_c.lhs_slice_range)
            if ci_c.rhs_slice_range is not None:
                srs.append(ci_c.rhs_slice_range)
        bad_vars = {m_var, n_var} | unhoisted_locals
        for sr in srs:
            for part in (sr.start, sr.stop, sr.step):
                if part is None:
                    continue
                p_sub = _substitute_expr_vars(part, axis_let_subst) if axis_let_subst else part
                if _free_vars_expr(p_sub) & bad_vars:
                    return True
        return False

    # Item 2A: Detect hoistable top-level `IfStmt` in `p1.body` whose `then_body` holds all contractions
    hoisted_if_stmt: Optional[IfStmt] = None
    hoisted_if_plan: Optional[Par2dTileSkipPlan] = None
    if target in ("cuda", "rocm") and has_if_in_p1 and ragged_info is None and len(contracts) > 0:
        top_ifs = [st for st in p1.body if isinstance(st, IfStmt)]
        if len(top_ifs) == 1:
            cand_if = top_ifs[0]
            then_cs = [c for st in cand_if.then_body for c in find_contracts_in_stmt(st)]
            else_cs = [c for st in cand_if.else_body for c in find_contracts_in_stmt(st)]
            if len(then_cs) == len(contracts) and len(else_cs) == 0:
                cond_sub = _substitute_expr_vars(cand_if.cond, axis_let_subst) if axis_let_subst else cand_if.cond
                if not (_free_vars_expr(cond_sub) & unhoisted_locals):
                    unif_vars = set(tp.dims) | {bp.var for bp in bpars} | hoisted_batch_names
                    hoisted_if_stmt = cand_if
                    hoisted_if_plan = analyze_par2d_if_tile_skip(cond_sub, m_var, n_var, unif_vars)

    use_skinny_gemv = (
        target in ("cuda", "rocm")
        and not has_if_in_p1
        and not has_v052_contract_feat
        and ragged_info is None
        and len(contracts) > 0
        and int(sched.get(f"{contracts[0].node_id}.skinny_gemv", 0)) == 1
        and all(
            tp.contracts[c.node_id].lhs_is_k_trailing and tp.contracts[c.node_id].rhs_is_k_trailing
            for c in contracts
        )
        and all(
            _resolve_2axis_c(tp.contracts[c.node_id])[0]
            for c in contracts
        )
    )
    use_tc_mma = (
        not use_skinny_gemv
        and target in ("cuda", "rocm")
        and len(contracts) > 0
        and all(
            _is_tc_contract_pair(*_eff_c_dt(c))
            for c in contracts
        )
        and all(
            _resolve_2axis_c(tp.contracts[c.node_id])[0]
            and (not tp.contracts[c.node_id].is_sp24 or not _resolve_2axis_c(tp.contracts[c.node_id])[1])
            and (not _has_axis_dep_slice_range(tp.contracts[c.node_id]))
            for c in contracts
        )
        and sched.get(f"{contracts[0].node_id}.mma_mode", "fma") == "tc_mma"
    )

    if target in ("cuda", "rocm") and use_skinny_gemv:
        # v0.4 High-Bandwidth Decode GEMV / Skinny GEMM (M = 1..16) with Optional Split-K:
        #   - Warp-specialized column ownership: each warp computes 1 output column `n = n_base + wid`
        #     across up to `m_tile = 4` activation rows in registers (4x weight reuse for M >= 4,
        #     zero-waste exact tail loop for M = 1, 2, 3 and non-multiples of 4).
        #   - 128-bit vectorized `KVecLoadPack` loads along K (FP32 float4, BF16/FP16 uint4x8,
        #     FP8/INT8 uint4x16) with in-register dequantization and clean scalar tail handling
        #     for irregular K or unaligned row starts.
        #   - Zero SMEM, zero CTA barriers: warp-butterfly `KWarpReduce(Sum)` reduction across K,
        #     optional Split-K (`blockIdx.z`) + `atomicAdd` when mathematically eligible.
        c0_id = contracts[0].node_id
        ws_sg = ws_p3
        log2_ws_sg = ws_sg.bit_length() - 1
        wmask_sg = 0xFFFFFFFFFFFFFFFF if ws_sg == 64 else 0xFFFFFFFF
        if f"{p0.node_id}.warps_m" in sched and f"{p1.node_id}.warps_n" in sched:
            n_warps = max(1, min(16, int(sched[f"{p0.node_id}.warps_m"]) * int(sched[f"{p1.node_id}.warps_n"])))
        else:
            bm_sg = int(sched.get(f"{p0.node_id}.tile_m", 16))
            bn_sg = int(sched.get(f"{p1.node_id}.tile_n", 16))
            n_warps = max(1, min(16, (bm_sg * bn_sg) // ws_sg))
        thr_sg = n_warps * ws_sg
        m_tile_sg = 4 if len(contracts) == 1 else (2 if len(contracts) == 2 else 1)
        req_split_k = int(sched.get(f"{c0_id}.split_k", 1))
        split_k_ok = _is_split_k_eligible(tp, p1, contracts, bpars, hoisted_batch_lets)
        split_k = req_split_k if (req_split_k > 1 and split_k_ok) else 1
        sum_monoid_sg = MonoidInfo("Sum", ("Sum",), state_arity=1, input_arity=1)

        if split_k > 1:
            grid_z_expr = str(split_k)
            body.append(KDeclScalar("_sk_id", "i32", KVar("blockIdx.z")))
        else:
            grid_z_expr = _emit_batch_z_prelude()

        body.append(KDeclScalar("m_base", "i32", KBinOp("*", KVar("blockIdx.y"), KLit(m_tile_sg, "i32"))))
        body.append(KDeclScalar("n_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(n_warps, "i32"))))
        body.append(KEarlyReturn(
            KBinOp("||", KBinOp(">=", KVar("m_base"), KVar(m_bound)), KBinOp(">=", KVar("n_base"), KVar(n_bound))),
            uniformity="ctaUniform",
        ))
        body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
        body.append(KDeclScalar("wid", "i32", KBinOp(">>", KVar("tid"), KLit(log2_ws_sg, "i32"))))
        body.append(KDeclScalar("lane", "i32", KBinOp("&", KVar("tid"), KLit(ws_sg - 1, "i32"))))
        body.append(KDeclScalar(n_var, "i32", KBinOp("+", KVar("n_base"), KVar("wid"))))
        for hbl in hoisted_batch_lets:
            body.append(KDeclScalar(hbl.targets[0], _infer_ml_scalar_dtype(hbl.rhs, tp), _lower_expr(hbl.rhs, tp, {}, {}, fast_math)))

        def _row_base_i32_mod(shape: List[str], prefix_k: List[KExpr]) -> KExpr:
            acc_m = prefix_k[0]
            for dim_s, idx_e in zip(shape[1:-1], prefix_k[1:]):
                dk: KExpr = KLit(int(dim_s), "i32") if dim_s.isdigit() else KVar(dim_s)
                acc_m = KBinOp("+", KBinOp("*", acc_m, dk), idx_e)
            ld: KExpr = KLit(int(shape[-1]), "i32") if shape[-1].isdigit() else KVar(shape[-1])
            return KBinOp("*", acc_m, ld)

        def _f32_cast_if_int(expr_k: KExpr, dt: str) -> KExpr:
            return KUnOp("f32", expr_k) if dt in ("i8", "u8") else expr_k

        def _build_skinny_rows(row_vars: List[str], tag: str) -> List[KStmt]:
            n_rows = len(row_vars)
            stmts_r: List[KStmt] = []
            sk_active_var: Optional[str] = None
            for c in contracts:
                ci = tp.contracts[c.node_id]
                _, swapped, a_t, a_pref, b_t, b_pref = _resolve_2axis_contract(
                    ci, m_var, n_var, local_dep_vars, unhoisted_locals
                )
                dt_a = tp.input_map[a_t].dtype
                dt_b = tp.input_map[b_t].dtype
                a_shape = tp.input_map[a_t].shape
                b_shape = tp.input_map[b_t].shape
                eb_a = 1 if dt_a in ("f8e4m3", "f8e5m2", "i8", "u8") else (2 if dt_a in ("bf16", "f16") else 4)
                eb_b = 1 if dt_b in ("f8e4m3", "f8e5m2", "i8", "u8") else (2 if dt_b in ("bf16", "f16") else 4)
                vw_a = 16 // eb_a
                vw_b = 16 // eb_b
                vec_w = max(vw_a, vw_b)
                vec_shift = vec_w.bit_length() - 1
                n_packs_a = vec_w // vw_a
                n_packs_b = vec_w // vw_b
                unroll_c = int(sched.get(f"{c.node_id}.unroll", 1))
                eff_unroll_c = min(2, unroll_c) if n_rows >= 2 else unroll_c
                cid = f"{c.node_id}_{tag}"
                acc_arr = f"acc_{cid}"

                stmts_r.append(KDeclArray(acc_arr, "f32", [n_rows], init_val=KLit(0.0, "f32")))

                b_pref_k = _lower_prefix_kexprs(b_pref, tp, {n_var: KVar(n_var)}, fast_math)
                b_row_u64 = _u64_row_base_offset(b_shape, b_pref_k)
                a_rows_u64: List[KExpr] = []
                a_rows_mod: List[KExpr] = []
                for rv in row_vars:
                    ap_k = _lower_prefix_kexprs(a_pref, tp, {m_var: KVar(rv)}, fast_math)
                    a_rows_u64.append(_u64_row_base_offset(a_shape, ap_k))
                    a_rows_mod.append(_row_base_i32_mod(a_shape, ap_k))
                b_row_mod = _row_base_i32_mod(b_shape, b_pref_k)

                # 16-byte alignment guard (warp-uniform): base ptrs 16B-aligned AND every row base multiple of vec_w
                al_mask = vec_w - 1
                al_cond: KExpr = KBinOp(
                    "&&",
                    KBinOp("==", KBinOp("&", KVar(f"(u64){a_t}"), KLit(15, "u64")), KLit(0, "u64")),
                    KBinOp("==", KBinOp("&", KVar(f"(u64){b_t}"), KLit(15, "u64")), KLit(0, "u64")),
                )
                al_cond = KBinOp("&&", al_cond, KBinOp("==", KBinOp("&", b_row_mod, KLit(al_mask, "i32")), KLit(0, "i32")))
                for am in a_rows_mod:
                    al_cond = KBinOp("&&", al_cond, KBinOp("==", KBinOp("&", am, KLit(al_mask, "i32")), KLit(0, "i32")))
                if split_k == 1:
                    al_cond = KBinOp("&&", al_cond, KBinOp("==", KBinOp("&", KVar(ci.k_dim), KLit(al_mask, "i32")), KLit(0, "i32")))
                guard_nm = f"_al_{cid}"
                stmts_r.append(KDeclScalar(guard_nm, "bool", al_cond))

                # 128-bit vectorized K loop body (loads weight vector ONCE and reuses across all n_rows in registers!)
                vec_loop_body: List[KStmt] = []
                b_vars: List[str] = []
                for pk in range(n_packs_b):
                    dst_b = [f"_vb_{cid}_{pk}_{l}" for l in range(vw_b)]
                    b_vars.extend(dst_b)
                    vidx_b: KExpr = (
                        KVar(f"_vi_{cid}") if n_packs_b == 1
                        else KBinOp("+", KBinOp("*", KVar(f"_vi_{cid}"), KLit(n_packs_b, "i32")), KLit(pk, "i32"))
                    )
                    vec_loop_body.append(KVecLoadPack(
                        tensor=b_t, base_offset_u64=b_row_u64, vec_idx=vidx_b,
                        vec_width=vw_b, dst_vars=dst_b, aligned_guard=guard_nm, dtype=dt_b,
                    ))
                for rm in range(n_rows):
                    a_vars: List[str] = []
                    for pk in range(n_packs_a):
                        dst_a = [f"_va_{cid}_{rm}_{pk}_{l}" for l in range(vw_a)]
                        a_vars.extend(dst_a)
                        vidx_a: KExpr = (
                            KVar(f"_vi_{cid}") if n_packs_a == 1
                            else KBinOp("+", KBinOp("*", KVar(f"_vi_{cid}"), KLit(n_packs_a, "i32")), KLit(pk, "i32"))
                        )
                        vec_loop_body.append(KVecLoadPack(
                            tensor=a_t, base_offset_u64=a_rows_u64[rm], vec_idx=vidx_a,
                            vec_width=vw_a, dst_vars=dst_a, aligned_guard=guard_nm, dtype=dt_a,
                        ))
                    acc_ref = KArrayRef(acc_arr, [KLit(rm, "i32")])
                    for l in range(vec_w):
                        va_k = _f32_cast_if_int(KVar(a_vars[l]), dt_a)
                        vb_k = _f32_cast_if_int(KVar(b_vars[l]), dt_b)
                        flhs, frhs = (vb_k, va_k) if swapped else (va_k, vb_k)
                        vec_loop_body.append(KAssign(acc_ref, KFma(flhs, frhs, acc_ref)))

                scalar_loop_body: List[KStmt] = [
                    KDeclScalar(f"_sb_{cid}", "f32", _f32_cast_if_int(KLoadGmem(b_t, KBinOp("+", b_row_u64, KVar(f"_ks_{cid}")), dtype=dt_b), dt_b)),
                ]
                for rm in range(n_rows):
                    sa_k = _f32_cast_if_int(KLoadGmem(a_t, KBinOp("+", a_rows_u64[rm], KVar(f"_ks_{cid}")), dtype=dt_a), dt_a)
                    sb_k = KVar(f"_sb_{cid}")
                    flhs, frhs = (sb_k, sa_k) if swapped else (sa_k, sb_k)
                    acc_ref = KArrayRef(acc_arr, [KLit(rm, "i32")])
                    scalar_loop_body.append(KAssign(acc_ref, KFma(flhs, frhs, acc_ref)))

                if split_k == 1:
                    vec_branch: List[KStmt] = [
                        KLoop(
                            f"_vi_{cid}",
                            KVar("lane"),
                            KBinOp(">>", KVar(ci.k_dim), KLit(vec_shift, "i32")),
                            KLit(ws_sg, "i32"),
                            vec_loop_body,
                            unroll=eff_unroll_c,
                            dot_k_chunk=vec_w,
                        ),
                    ]
                    scalar_branch: List[KStmt] = [
                        KLoop(
                            f"_ks_{cid}",
                            KVar("lane"),
                            KVar(ci.k_dim),
                            KLit(ws_sg, "i32"),
                            scalar_loop_body,
                            unroll=eff_unroll_c,
                            dot_k_chunk=1,
                        ),
                    ]
                    stmts_r.append(KIf(KVar(guard_nm), uniformity="warpUniform", then_body=vec_branch, else_body=scalar_branch))
                else:
                    # Exact disjoint vec_w-aligned Split-K partition of [0, k_dim) across blockIdx.z in 0..split_k-1
                    stmts_r.append(KDeclScalar(
                        f"_kper_raw_{cid}", "i32",
                        KBinOp("/", KBinOp("+", KVar(ci.k_dim), KLit(split_k - 1, "i32")), KLit(split_k, "i32")),
                    ))
                    stmts_r.append(KDeclScalar(
                        f"_kper_{cid}", "i32",
                        KBinOp("*", KBinOp("/", KBinOp("+", KVar(f"_kper_raw_{cid}"), KLit(vec_w - 1, "i32")), KLit(vec_w, "i32")), KLit(vec_w, "i32")),
                    ))
                    stmts_r.append(KDeclScalar(f"_kbeg_{cid}", "i32", KBinOp("*", KVar("_sk_id"), KVar(f"_kper_{cid}"))))
                    stmts_r.append(KDeclScalar(
                        f"_kend_{cid}", "i32",
                        KSelect(
                            KBinOp("<", KBinOp("+", KVar(f"_kbeg_{cid}"), KVar(f"_kper_{cid}")), KVar(ci.k_dim)),
                            KBinOp("+", KVar(f"_kbeg_{cid}"), KVar(f"_kper_{cid}")),
                            KVar(ci.k_dim),
                        ),
                    ))
                    kbeg_k: KExpr = KVar(f"_kbeg_{cid}")
                    kend_k: KExpr = KVar(f"_kend_{cid}")
                    sk_active_var = f"_sk_act_{cid}"
                    stmts_r.append(KDeclScalar(sk_active_var, "bool", KBinOp("<", kbeg_k, kend_k)))

                    vbeg_k = KBinOp(">>", kbeg_k, KLit(vec_shift, "i32"))
                    vend_nm = f"_vend_{cid}"
                    ktail_nm = f"_ktail_{cid}"
                    tail_loop_body: List[KStmt] = [
                        KDeclScalar(f"_sb_{cid}", "f32", _f32_cast_if_int(KLoadGmem(b_t, KBinOp("+", b_row_u64, KVar(f"_kt_{cid}")), dtype=dt_b), dt_b)),
                    ]
                    for rm in range(n_rows):
                        sa_k = _f32_cast_if_int(KLoadGmem(a_t, KBinOp("+", a_rows_u64[rm], KVar(f"_kt_{cid}")), dtype=dt_a), dt_a)
                        sb_k = KVar(f"_sb_{cid}")
                        flhs, frhs = (sb_k, sa_k) if swapped else (sa_k, sb_k)
                        acc_ref = KArrayRef(acc_arr, [KLit(rm, "i32")])
                        tail_loop_body.append(KAssign(acc_ref, KFma(flhs, frhs, acc_ref)))

                    vec_branch_sk: List[KStmt] = [
                        KDeclScalar(vend_nm, "i32", KBinOp(">>", kend_k, KLit(vec_shift, "i32"))),
                        KLoop(
                            f"_vi_{cid}",
                            KBinOp("+", vbeg_k, KVar("lane")),
                            KVar(vend_nm),
                            KLit(ws_sg, "i32"),
                            vec_loop_body,
                            unroll=eff_unroll_c,
                            dot_k_chunk=vec_w,
                        ),
                        KDeclScalar(ktail_nm, "i32", KBinOp("<<", KVar(vend_nm), KLit(vec_shift, "i32"))),
                        KLoop(
                            f"_kt_{cid}",
                            KBinOp("+", KVar(ktail_nm), KVar("lane")),
                            kend_k,
                            KLit(ws_sg, "i32"),
                            tail_loop_body,
                            dot_k_chunk=1,
                        ),
                    ]
                    scalar_branch_sk: List[KStmt] = [
                        KLoop(
                            f"_ks_{cid}",
                            KBinOp("+", kbeg_k, KVar("lane")),
                            kend_k,
                            KLit(ws_sg, "i32"),
                            scalar_loop_body,
                            unroll=eff_unroll_c,
                            dot_k_chunk=1,
                        ),
                    ]
                    stmts_r.append(KIf(
                        KVar(sk_active_var),
                        uniformity="ctaUniform",
                        then_body=[KIf(KVar(guard_nm), uniformity="warpUniform", then_body=vec_branch_sk, else_body=scalar_branch_sk)],
                    ))

                # Warp-butterfly Sum reduction across all lanes of the warp (warp-uniform scope!)
                for rm in range(n_rows):
                    stmts_r.append(KWarpReduce(
                        monoid=sum_monoid_sg,
                        state_vars=[KArrayRef(acc_arr, [KLit(rm, "i32")])],
                        active_mask=wmask_sg,
                        fast_math=False,
                        warp_size=ws_sg,
                    ))

            # Lane-0 Epilogue for each owned row `rm` (supports residual add, bias, activations, multi-contract SwiGLU/QKV!)
            epi_lane0: List[KStmt] = []
            for rm, rv in enumerate(row_vars):
                sfx = f"_{tag}_r{rm}"
                vmap_r: Dict[str, KExpr] = {m_var: KVar(rv), n_var: KVar(n_var)}
                cmap_r: Dict[str, KExpr] = {c.node_id: KArrayRef(f"acc_{c.node_id}_{tag}", [KLit(rm, "i32")]) for c in contracts}
                epi_ns = ns.copy()
                for st in pre_contract_lets:
                    if _bind_nonscalar_let(st.targets[0], st.rhs, tp, epi_ns):
                        continue
                    srhs = _resolve_nonscalar_expr(st.rhs, tp, epi_ns)
                    vnm = f"{st.targets[0]}{sfx}"
                    epi_lane0.append(KDeclScalar(vnm, _infer_ml_scalar_dtype(srhs, tp), _lower_expr(srhs, tp, vmap_r, cmap_r, fast_math)))
                    vmap_r[st.targets[0]] = KVar(vnm)
                for st in p1.body:
                    if st in hoisted_batch_lets or st in pre_contract_lets:
                        continue
                    if isinstance(st, LetStmt):
                        if _bind_nonscalar_let(st.targets[0], st.rhs, tp, epi_ns):
                            continue
                        srhs = _resolve_nonscalar_expr(st.rhs, tp, epi_ns)
                        vnm = f"{st.targets[0]}{sfx}"
                        epi_lane0.append(KDeclScalar(vnm, _infer_ml_scalar_dtype(srhs, tp), _lower_expr(srhs, tp, vmap_r, cmap_r, fast_math)))
                        vmap_r[st.targets[0]] = KVar(vnm)
                    elif isinstance(st, StoreStmt):
                        op = tp.output_map[st.target]
                        kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, epi_ns), tp, vmap_r, cmap_r, fast_math) for ix in st.indices]
                        srhs = _resolve_nonscalar_expr(st.rhs, tp, epi_ns)
                        sval = (
                            _lower_int_expr(srhs, tp, vmap_r, cmap_r, fast_math)
                            if op.dtype == "i32" and (_is_int_expr(srhs, tp) or _exact_i32_lit(srhs) is not None)
                            else _lower_expr(srhs, tp, vmap_r, cmap_r, fast_math)
                        )
                        is_at = st.is_atomic or (split_k > 1)
                        epi_lane0.append(KStoreGmem(
                            tensor=st.target,
                            offset_u64=_u64_offset(op.shape, kidxs),
                            val=sval,
                            dtype=op.dtype,
                            is_atomic=is_at,
                            ownership=OutputOwnership("skinny_gemv_warp", n_warps, n_rows, n_rows, n_warps, is_at),
                        ))

            if split_k > 1 and sk_active_var is not None:
                stmts_r.append(KIf(
                    KBinOp("&&", KBinOp("==", KVar("lane"), KLit(0, "i32")), KVar(sk_active_var)),
                    uniformity="laneVarying",
                    then_body=epi_lane0,
                ))
            else:
                stmts_r.append(KIf(
                    KBinOp("==", KVar("lane"), KLit(0, "i32")),
                    uniformity="laneVarying",
                    then_body=epi_lane0,
                ))
            return stmts_r

        # Full 4-row register-blocked fast path vs exact tail loop (M = 1, 2, 3 or M % 4 != 0)
        full_row_vars = [f"_gm_f{rm}" for rm in range(m_tile_sg)]
        full_body: List[KStmt] = [
            KDeclScalar(rv, "i32", KBinOp("+", KVar("m_base"), KLit(rm, "i32")))
            for rm, rv in enumerate(full_row_vars)
        ]
        full_body.extend(_build_skinny_rows(full_row_vars, "f"))

        tail_body: List[KStmt] = [
            KDeclScalar("_m_len", "i32", KSelect(
                KBinOp("<", KBinOp("+", KVar("m_base"), KLit(m_tile_sg, "i32")), KVar(m_bound)),
                KLit(m_tile_sg, "i32"),
                KBinOp("-", KVar(m_bound), KVar("m_base")),
            )),
            KLoop("_rm", KLit(0, "i32"), KVar("_m_len"), KLit(1, "i32"), [
                KDeclScalar("_gm_t0", "i32", KBinOp("+", KVar("m_base"), KVar("_rm"))),
                *_build_skinny_rows(["_gm_t0"], "t"),
            ]),
        ]

        body.append(KIf(
            KBinOp("<", KVar(n_var), KVar(n_bound)),
            uniformity="warpUniform",
            then_body=[
                KIf(
                    KBinOp("<=", KBinOp("+", KVar("m_base"), KLit(m_tile_sg, "i32")), KVar(m_bound)),
                    uniformity="ctaUniform",
                    then_body=full_body,
                    else_body=tail_body,
                ),
            ],
        ))

        eff_uses_atomic = uses_atomic or (split_k > 1)
        eff_atomic_outs = list(atomic_outputs)
        if split_k > 1:
            for st in p1.body:
                if isinstance(st, StoreStmt) and st.target not in eff_atomic_outs:
                    eff_atomic_outs.append(st.target)

        launch = LaunchMeta(
            target=target,
            grid_expr=(
                f"({n_bound} + {n_warps - 1}) / {n_warps}",
                f"({m_bound} + {m_tile_sg - 1}) / {m_tile_sg}",
                grid_z_expr,
            ),
            block_dims=(thr_sg, 1, 1),
            dynamic_smem_bytes=0,
            threads_per_cta=thr_sg,
            uses_atomic=eff_uses_atomic,
            atomic_outputs=eff_atomic_outs,
            warp_size=ws_sg,
        )

    elif target in ("cuda", "rocm") and use_tc_mma:
        c0_id = contracts[0].node_id
        req_bm = int(sched.get(f"{p0.node_id}.tile_m", 16))
        req_bn = int(sched.get(f"{p1.node_id}.tile_n", 16))
        req_wm = int(sched.get(f"{p0.node_id}.warps_m", 1))
        req_wn = int(sched.get(f"{p1.node_id}.warps_n", 2))
        smem_prec = (
            "native"
            if (has_1b_tc_contract or has_mixed_tc_dtypes or has_sp24_contract or has_v052_contract_feat)
            else str(sched.get(f"{c0_id}.smem_prec", "f32"))
        )
        pipe_stages = int(sched.get(f"{c0_id}.pipe_stages", 1))
        mma_shape = "m16n8k32" if (has_1b_tc_contract or has_sp24_contract) else str(sched.get(f"{c0_id}.mma_shape", "m16n8k16"))
        frag_reuse = str(sched.get(f"{c0_id}.frag_reuse", "mn"))
        cta_order = str(sched.get(f"{p0.node_id}.cta_order", "row"))
        epilogue_mode = str(sched.get(f"{p1.node_id}.epilogue_mode", "direct"))
        req_split_k = int(sched.get(f"{c0_id}.split_k", 1))
        split_k_mode = str(sched.get(f"{c0_id}.split_k_mode", "atomic"))
        split_k_ok = _is_split_k_eligible(tp, p1, contracts, bpars, hoisted_batch_lets, split_k_mode=split_k_mode)
        split_k = req_split_k if (req_split_k > 1 and split_k_ok) else 1
        use_splitk_ws = (split_k > 1 and split_k_mode == "workspace")

        has_m_gather_tc = any(
            _extract_m_gather_from_pref(_resolve_2axis_c(tp.contracts[c.node_id])[3], m_var, tp) is not None
            for c in contracts
        )
        use_legacy_16x16 = (
            not has_1b_tc_contract
            and not has_mixed_tc_dtypes
            and not has_sp24_contract
            and not has_v052_contract_feat
            and not has_if_in_p1
            and ragged_info is None
            and not has_m_gather_tc
            and not axis_let_subst
            and req_bm <= 16
            and req_bn <= 16
            and req_wm == 1
            and req_wn == 2
            and smem_prec == "f32"
            and pipe_stages == 1
            and mma_shape == "m16n8k16"
            and frag_reuse == "mn"
            and cta_order == "row"
            and epilogue_mode == "direct"
            and split_k == 1
        )

        if use_legacy_16x16:
            # Legacy v0.2 single-tile Tensor Core MMA (m16n8k16): 2 warps (64 threads) per 16x16 CTA tile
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
                _, swp_leg, a_t, a_pref, b_t, b_pref = _resolve_2axis_contract(ci, m_var, n_var)
                a_k_ax, b_k_ax = _resolve_contract_k_axes(ci, swp_leg)
                a_pref_k = _lower_prefix_kexprs(a_pref, tp, {m_var: KVar("gm")}, fast_math)
                b_pref_k = _lower_prefix_kexprs(b_pref, tp, {n_var: KVar("gn")}, fast_math)
                dt = tp.input_map[a_t].dtype
                bk = max(16, (int(sched.get(f"{c.node_id}.tile_k", 16)) // 16) * 16)
                a_slab = bm * bk
                b_slab = bn * bk
                body.append(KDeclSmem(f"sA_{c.node_id}", "f32", elems_per_stage=a_slab, stages=1, dynamic=True))
                body.append(KDeclSmem(f"sB_{c.node_id}", "f32", elems_per_stage=b_slab, stages=1, dynamic=True))
                total_smem_floats += a_slab + b_slab

                acc_vars = [f"acc_{c.node_id}_{s}" for s in range(4)]
                for av in acc_vars:
                    body.append(KDeclScalar(av, "f32", KLit(0.0, "f32")))

                k_body: List[KStmt] = (
                    _build_smem_tile_load_gpu(
                        buf_name=f"sA_{c.node_id}", slot_expr=KLit(0, "i32"),
                        tensor_name=a_t, tensor_shape=tp.input_map[a_t].shape, tensor_dtype=dt,
                        pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bm, bk=bk, thr=thr,
                        row_base_var="m_base", row_bound=m_bound, g_row_var="gm",
                        k0_expr=KVar("k0"), k_dim=ci.k_dim, swz=None, smem_dtype="f32",
                        use_native_smem=False, row_idx_var="r_i",
                    )
                    + _build_smem_tile_load_gpu(
                        buf_name=f"sB_{c.node_id}", slot_expr=KLit(0, "i32"),
                        tensor_name=b_t, tensor_shape=tp.input_map[b_t].shape, tensor_dtype=tp.input_map[b_t].dtype,
                        pref_k=b_pref_k, k_axis=b_k_ax, tile_rows=bn, bk=bk, thr=thr,
                        row_base_var="n_base", row_bound=n_bound, g_row_var="gn",
                        k0_expr=KVar("k0"), k_dim=ci.k_dim, swz=None, smem_dtype="f32",
                        use_native_smem=False, row_idx_var="c_i",
                    )
                    + [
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
                )
                body.append(KLoop("k0", KLit(0, "i32"), _k_dim_kexpr(ci.k_dim), KLit(bk, "i32"), k_body, dot_k_chunk=bk))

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
        else:
            # v0.3 Multi-Warp High-Performance Tensor Core CTA Tiling:
            # Configurable BM x BN x BK (up to 128x128), warps_m x warps_n, native BF16/FP16/FP8/INT8 SMEM,
            # XOR swizzle, 1..4 stage cp.async ring buffer, ldmatrix, m16n8k32/m16n8k16/m16n8k8, fragment reuse,
            # L2 CTA swizzle / persistent scheduling, smem_vec 128-bit epilogue, and Split-K!
            mma_m, mma_n, mma_k = (
                (16, 8, 32) if mma_shape == "m16n8k32" else
                ((16, 8, 16) if mma_shape == "m16n8k16" else (16, 8, 8))
            )
            bm = max(16, (req_bm // 16) * 16)
            bn = max(16, (req_bn // 16) * 16)
            warps_m = _snap_divisor(bm // mma_m, req_wm)
            warps_n = _snap_divisor(bn // mma_n, req_wn)
            wm_tiles = bm // (warps_m * mma_m)
            wn_tiles = bn // (warps_n * mma_n)
            warps = warps_m * warps_n
            thr = warps * 32
            wm_dim = wm_tiles * mma_m
            wn_dim = wn_tiles * mma_n
            stages = max(1, min(4, pipe_stages))
            use_native_smem = (smem_prec == "native") or has_1b_tc_contract

            if ragged_info is not None:
                grid_z_expr = "1"
                batch_prod_k = KLit(1, "i32")
                batch_lin_k = KLit(0, "i32")
                batch_prod_str = "1"
            elif split_k > 1:
                if len(bpars) == 0:
                    grid_z_expr = str(split_k)
                    body.append(KDeclScalar("_sk_id", "i32", KVar("blockIdx.z")))
                    batch_prod_k = KLit(1, "i32")
                    batch_lin_k = KLit(0, "i32")
                    batch_prod_str = "1"
                else:
                    tot_bz: KExpr = KVar(bpars[0].bound)
                    for bp in bpars[1:]:
                        tot_bz = KBinOp("*", tot_bz, KVar(bp.bound))
                    batch_prod_k = tot_bz
                    batch_prod_str = " * ".join(bp.bound for bp in bpars)
                    grid_z_expr = f"({batch_prod_str}) * {split_k}"
                    body.append(KDeclScalar("_bz_tot", "i32", KBinOp("*", tot_bz, KLit(split_k, "i32"))))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("blockIdx.z"), KVar("_bz_tot")), uniformity="ctaUniform"))
                    body.append(KDeclScalar("_sk_id", "i32", KBinOp("%", KVar("blockIdx.z"), KLit(split_k, "i32"))))
                    body.append(KDeclScalar("_b_lin", "i32", KBinOp("/", KVar("blockIdx.z"), KLit(split_k, "i32"))))
                    batch_lin_k = KVar("_b_lin")
                    if len(bpars) == 1:
                        body.append(KDeclScalar(bpars[0].var, "i32", KVar("_b_lin")))
                    else:
                        body.append(KDeclScalar("_rem_bz", "i32", KVar("_b_lin")))
                        for bp in reversed(bpars[1:]):
                            body.append(KDeclScalar(bp.var, "i32", KBinOp("%", KVar("_rem_bz"), KVar(bp.bound))))
                            body.append(KAssign(KVar("_rem_bz"), KBinOp("/", KVar("_rem_bz"), KVar(bp.bound))))
                        body.append(KDeclScalar(bpars[0].var, "i32", KVar("_rem_bz")))
            else:
                grid_z_expr = _emit_batch_z_prelude()
                batch_prod_k = KLit(1, "i32")
                batch_lin_k = KLit(0, "i32")
                batch_prod_str = "1"

            body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
            body.append(KDeclScalar("wid", "i32", KBinOp(">>", KVar("tid"), KLit(5, "i32"))))
            body.append(KDeclScalar("lane", "i32", KBinOp("&", KVar("tid"), KLit(31, "i32"))))
            body.append(KDeclScalar("mg", "i32", KBinOp(">>", KVar("lane"), KLit(2, "i32"))))
            body.append(KDeclScalar("mt", "i32", KBinOp("&", KVar("lane"), KLit(3, "i32"))))
            body.append(KDeclScalar("wm_id", "i32", KBinOp("/", KVar("wid"), KLit(warps_n, "i32"))))
            body.append(KDeclScalar("wn_id", "i32", KBinOp("%", KVar("wid"), KLit(warps_n, "i32"))))
            if ragged_info is not None:
                _emit_ragged_cta_prelude(bm)
            for hbl in hoisted_batch_lets:
                body.append(KDeclScalar(hbl.targets[0], _infer_ml_scalar_dtype(hbl.rhs, tp), _lower_expr(hbl.rhs, tp, {}, {}, fast_math)))

            # Check if smem_vec (128-bit coalesced, 2D or batched) or reg_pack (32-bit bf16x2/f16x2 register-fused,
            # zero SMEM, multi-output/residual/bias/SiLU/GELU/grad-ready!) applies cleanly!
            p1_stores = [st for st in p1.body if isinstance(st, StoreStmt)]
            can_smem_vec_epi = (
                epilogue_mode == "smem_vec"
                and not has_if_in_p1
                and ragged_info is None
                and split_k == 1
                and not uses_atomic
                and len(p1_stores) == 1
                and tp.output_map[p1_stores[0].target].dtype in ("f32", "bf16", "f16")
                and len(p1_stores[0].indices) == len(bpars) + 2
                and isinstance(p1_stores[0].indices[-2], VarRef) and p1_stores[0].indices[-2].name == m_var
                and isinstance(p1_stores[0].indices[-1], VarRef) and p1_stores[0].indices[-1].name == n_var
                and all(m_var not in _free_vars_expr(ix) and n_var not in _free_vars_expr(ix) for ix in p1_stores[0].indices[:-2])
            )
            can_reg_pack_epi = (
                epilogue_mode == "reg_pack"
                and not has_if_in_p1
                and ragged_info is None
                and split_k == 1
                and not uses_atomic
                and len(p1_stores) >= 1
                and all(
                    tp.output_map[st.target].dtype in ("bf16", "f16")
                    and not st.is_atomic
                    and len(st.indices) >= 2
                    and isinstance(st.indices[-2], VarRef) and st.indices[-2].name == m_var
                    and isinstance(st.indices[-1], VarRef) and st.indices[-1].name == n_var
                    and all(m_var not in _free_vars_expr(ix) and n_var not in _free_vars_expr(ix) for ix in st.indices[:-2])
                    for st in p1_stores
                )
            )
            epi_out_dt = tp.output_map[p1_stores[0].target].dtype if can_smem_vec_epi else "f32"

            # Declare all dynamic SMEM slabs at top-level `km.body`
            c_grid_specs: List[Tuple[ContractExpr, str, str, str, int, int, int, int, int, int, int, str, List[Expr], str, List[Expr], Optional[SwizzleSpec], Optional[SwizzleSpec], int, int, bool, bool]] = []
            c_gather_map: Dict[str, Tuple[int, str, str]] = {}
            c_v052_meta: Dict[str, Dict[str, Any]] = {}
            for c in contracts:
                ci = tp.contracts[c.node_id]
                _, swp_mw, a_t, a_pref, b_t, b_pref = _resolve_2axis_c(ci)
                mg_info = _extract_m_gather_from_pref(a_pref, m_var, tp)
                if mg_info is not None:
                    c_gather_map[c.node_id] = mg_info
                    g_pos, _g_buf, _g_bnd = mg_info
                    a_pref = list(a_pref)
                    a_pref[g_pos] = VarRef(m_var)
                a_k_ax, b_k_ax = _resolve_contract_k_axes(ci, swp_mw)
                a_shape_c = tp.input_map[a_t].shape
                b_shape_c = tp.input_map[b_t].shape
                dt_a_raw = tp.input_map[a_t].dtype
                dt_b_raw = tp.input_map[b_t].dtype
                dt_a = (ci.rhs_cast_dtype if swp_mw else ci.lhs_cast_dtype) or dt_a_raw
                dt_b = (ci.lhs_cast_dtype if swp_mw else ci.rhs_cast_dtype) or dt_b_raw
                is_sp24_c = bool(ci.is_sp24)
                is_1b = dt_a in _tc_1b_dtypes
                # Per-contract MMA K-step (supports mixed i8 IMMA.16832 + f8 QMMA.16832 + bf16/f16 HMMA.16816 + sp24!)
                is_fp8_sp_c = is_sp24_c and dt_a in ("f8e4m3", "f8e5m2")
                if is_sp24_c:
                    mma_k_c = 64 if is_fp8_sp_c else 32
                elif is_1b:
                    mma_k_c = 32
                else:
                    mma_k_c = 8 if mma_shape == "m16n8k8" else 16
                smem_dt_a = dt_a if (use_native_smem or is_1b or is_sp24_c) else "f32"
                smem_dt_b = dt_b if (use_native_smem or is_1b or is_sp24_c) else "f32"
                def_bk_c = 64 if (is_sp24_c and dt_a in ("f8e4m3", "f8e5m2", "i8")) else (32 if (is_1b or is_sp24_c) else 16)
                bk = max(mma_k_c, (int(sched.get(f"{c.node_id}.tile_k", def_bk_c)) // mma_k_c) * mma_k_c)
                a_bs = ci.rhs_block_scale if swp_mw else ci.lhs_block_scale
                b_bs = ci.lhs_block_scale if swp_mw else ci.rhs_block_scale
                # If block_scale is present, align bk so block_size % bk == 0 whenever >= mma_k_c
                bs_sizes = [bs[3] for bs in (a_bs, b_bs) if bs is not None]
                if bs_sizes:
                    bs_gcd = bs_sizes[0]
                    for bsz in bs_sizes[1:]:
                        bs_gcd = math.gcd(bs_gcd, bsz)
                    if bs_gcd >= mma_k_c and (bs_gcd % mma_k_c == 0) and (bk > bs_gcd or bs_gcd % bk != 0):
                        bk = bs_gcd
                tile_blk_scale = bool(bs_sizes) and all((bsz % bk == 0) for bsz in bs_sizes)
                a_kg = ci.rhs_k_gather if swp_mw else ci.lhs_k_gather
                b_kg = ci.lhs_k_gather if swp_mw else ci.rhs_k_gather
                a_cast = ci.rhs_cast_dtype if swp_mw else ci.lhs_cast_dtype
                b_cast = ci.lhs_cast_dtype if swp_mw else ci.rhs_cast_dtype
                a_lin = ci.rhs_linear_view if swp_mw else ci.lhs_linear_view
                b_lin = ci.lhs_linear_view if swp_mw else ci.rhs_linear_view
                a_sl = ci.rhs_slice_range if swp_mw else ci.lhs_slice_range
                b_sl = ci.lhs_slice_range if swp_mw else ci.rhs_slice_range
                sl_r = ci.lhs_slice_range or ci.rhs_slice_range
                km_uses_n_c = (ci.k_mask_pred is not None) and (n_var in _free_vars_expr(ci.k_mask_pred))
                a_expr_c = (c.rhs if swp_mw else c.lhs) if isinstance(c, ContractExpr) else c.a_nz
                b_expr_c = (c.lhs if swp_mw else c.rhs) if isinstance(c, ContractExpr) else c.b
                a_reg_view = bool(
                    a_cast or a_lin is not None or a_kg is not None or a_sl is not None
                    or (ci.k_mask_pred is not None and not km_uses_n_c)
                    or (a_bs is not None and not tile_blk_scale)
                )
                b_reg_view = bool(
                    b_cast or b_lin is not None or b_kg is not None or b_sl is not None
                    or (ci.k_mask_pred is not None and km_uses_n_c)
                    or (b_bs is not None and not tile_blk_scale)
                )
                # Item 6: Lift stages_c = 1 clamp; clamp stages_c = 1 ONLY when k_mask_pred uses in-loop __syncthreads_or!
                stages_c_val = 1 if (ci.k_mask_pred is not None) else stages
                c_v052_meta[c.node_id] = {
                    "swapped": swp_mw,
                    "mma_k_c": mma_k_c,
                    "is_sp24": is_sp24_c,
                    "is_1b": is_1b,
                    "a_expr": a_expr_c,
                    "b_expr": b_expr_c,
                    "a_kg": a_kg,
                    "b_kg": b_kg,
                    "a_bs": a_bs,
                    "b_bs": b_bs,
                    "tile_blk_scale": tile_blk_scale,
                    "a_reg_view": a_reg_view,
                    "b_reg_view": b_reg_view,
                    "sl_range": sl_r,
                    "k_mask_pred": ci.k_mask_pred,
                    "smem_dt_b": smem_dt_b,
                    "stages_c": stages_c_val,
                }
                elems16_c = 16 if is_1b else 8
                shift16_c = 4 if is_1b else 3
                k_chunks = bk // elems16_c
                log2_kc = max(0, k_chunks.bit_length() - 1)
                swz_B = 0 if is_sp24_c else int(sched.get(f"{c.node_id}.swz_B", 0))
                eff_B = min(swz_B, log2_kc) if (use_native_smem and not is_sp24_c) else 0
                swz_mask = ((1 << eff_B) - 1) if eff_B > 0 else 0

                # Detect 128-bit cp.async + ldmatrix.trans fast path for transposed BF16/FP16 operands (NN/TN/TT/multi-contract):
                a_trans_smem = (
                    target == "cuda"
                    and use_native_smem
                    and not is_sp24_c
                    and not a_reg_view
                    and dt_a in ("bf16", "f16")
                    and a_k_ax == len(a_shape_c) - 2
                    and len(a_pref) >= 1
                    and isinstance(a_pref[-1], VarRef) and a_pref[-1].name == m_var
                    and all(m_var not in _free_vars_expr(px) for px in a_pref[:-1])
                    and (bm % 8 == 0)
                )
                b_trans_smem = (
                    target == "cuda"
                    and use_native_smem
                    and not is_sp24_c
                    and not b_reg_view
                    and dt_b in ("bf16", "f16")
                    and b_k_ax == len(b_shape_c) - 2
                    and len(b_pref) >= 1
                    and isinstance(b_pref[-1], VarRef) and b_pref[-1].name == n_var
                    and all(n_var not in _free_vars_expr(px) for px in b_pref[:-1])
                    and (bn % 8 == 0)
                )
                a_rchunks = bm // 8
                b_rchunks = bn // 8
                if a_trans_smem:
                    log2_ac = a_rchunks.bit_length() - 1
                    eff_Ba = min(swz_B, log2_ac)
                    swz_mask_a = ((1 << eff_Ba) - 1) if eff_Ba > 0 else 0
                    swz_a_spec = (
                        SwizzleSpec(B=eff_Ba, M=3, S=log2_ac, slab_elems=bk * bm, width_bytes=16, active_lanes=min(8, bk), row_stride=bm)
                        if eff_Ba > 0 else None
                    )
                else:
                    swz_mask_a = swz_mask
                    swz_a_spec = (
                        SwizzleSpec(B=eff_B, M=shift16_c, S=log2_kc, slab_elems=bm * bk, width_bytes=16, active_lanes=min(8, bm), row_stride=bk)
                        if eff_B > 0 else None
                    )
                if b_trans_smem:
                    log2_bc = b_rchunks.bit_length() - 1
                    eff_Bb = min(swz_B, log2_bc)
                    swz_mask_b = ((1 << eff_Bb) - 1) if eff_Bb > 0 else 0
                    swz_b_spec = (
                        SwizzleSpec(B=eff_Bb, M=3, S=log2_bc, slab_elems=bk * bn, width_bytes=16, active_lanes=min(8, bk), row_stride=bn)
                        if eff_Bb > 0 else None
                    )
                else:
                    swz_mask_b = swz_mask
                    swz_b_spec = (
                        SwizzleSpec(B=eff_B, M=shift16_c, S=log2_kc, slab_elems=bn * bk, width_bytes=16, active_lanes=min(8, bn), row_stride=bk)
                        if eff_B > 0 else None
                    )
                a_slab = bm * bk
                b_slab = bn * bk
                c_grid_specs.append((c, dt_a, dt_b, smem_dt_a, bk, k_chunks, shift16_c, swz_mask_a, swz_mask_b, a_rchunks, b_rchunks, a_t, a_pref, b_t, b_pref, swz_a_spec, swz_b_spec, a_k_ax, b_k_ax, a_trans_smem, b_trans_smem))

            # P0-4: Determine whether 2..3 contractions qualify for shared-A single-loop fusion OR
            # barrier-separated sequential `(sA_shared, sB_shared)` dynamic SMEM reuse!
            req_dual_fuse = str(sched.get(f"{contracts[0].node_id}.dual_contract_fuse", "auto")) if contracts else "off"

            def _free_axis_exact_bound(tname_chk: str, pref_chk: List[Expr], k_ax_chk: int, axis_var: str, expected_bound: str) -> bool:
                t_shape = tp.input_map[tname_chk].shape
                if len(pref_chk) + 1 != len(t_shape):
                    return False
                # Map prefix position i to tensor axis (skipping k_ax_chk)
                matched = False
                for pi, px in enumerate(pref_chk):
                    t_ax = pi if pi < k_ax_chk else (pi + 1)
                    if isinstance(px, VarRef) and px.name == axis_var:
                        if t_shape[t_ax] != expected_bound:
                            return False
                        matched = True
                    elif axis_var in _free_vars_expr(px):
                        # Guarded/clamped/offset slice (e.g. GQA `clamp_idx(n, NKV)`): do NOT fuse!
                        return False
                return matched

            use_dual_fuse = False
            if req_dual_fuse != "off" and not has_v052_contract_feat and not has_mixed_tc_dtypes and 2 <= len(c_grid_specs) <= 3 and split_k == 1:
                s0 = c_grid_specs[0]
                c0_ci = tp.contracts[s0[0].node_id]
                smem_dt_b0 = s0[2] if use_native_smem else "f32"
                same_a_and_geom = all(
                    tp.contracts[sj[0].node_id].k_dim == c0_ci.k_dim
                    and sj[1] == s0[1]       # dt_a
                    and sj[3] == s0[3]       # smem_dt_a
                    and (sj[2] if use_native_smem else "f32") == smem_dt_b0
                    and sj[4] == s0[4]       # bk
                    and sj[7] == s0[7]       # swz_mask_a
                    and sj[11] == s0[11]     # a_t
                    and sj[12] == s0[12]     # a_pref (structural AST equality)
                    and sj[17] == s0[17]     # a_k_ax
                    and sj[19] == s0[19]     # a_trans_smem
                    for sj in c_grid_specs[1:]
                )
                exact_extents_ok = same_a_and_geom and all(
                    _free_axis_exact_bound(sj[11], sj[12], sj[17], m_var, m_bound)
                    and _free_axis_exact_bound(sj[13], sj[14], sj[18], n_var, n_bound)
                    for sj in c_grid_specs
                )
                if exact_extents_ok:
                    eb_a_f = 1 if s0[3] in _tc_1b_dtypes else (2 if s0[3] in ("bf16", "f16") else 4)
                    eb_b_f = 1 if smem_dt_b0 in _tc_1b_dtypes else (2 if smem_dt_b0 in ("bf16", "f16") else 4)
                    bk0 = s0[4]
                    fused_smem_b = ((stages * bm * bk0 * eb_a_f + 15) & ~15) + len(c_grid_specs) * ((stages * bn * bk0 * eb_b_f + 15) & ~15)
                    hw_smem_cap = 49152
                    if hw_info is not None and hw_info.max_smem_per_block > 0:
                        hw_smem_cap = min(hw_smem_cap, hw_info.max_smem_per_block)
                    est_acc_regs = len(c_grid_specs) * wm_tiles * wn_tiles * 4 + wm_tiles * 4 + 48
                    if fused_smem_b <= hw_smem_cap and est_acc_regs <= 200:
                        use_dual_fuse = True

            use_seq_smem_reuse = (
                (not use_dual_fuse)
                and not has_sp24_contract
                and len(c_grid_specs) >= 2
                and len({s[3] for s in c_grid_specs}) == 1
                and len({c_v052_meta[s[0].node_id]["smem_dt_b"] for s in c_grid_specs}) == 1
                and len({c_v052_meta[s[0].node_id]["stages_c"] for s in c_grid_specs}) == 1
            )
            use_mixed_seq_smem_alias = (not use_dual_fuse) and (not use_seq_smem_reuse) and len(c_grid_specs) >= 2

            def _eb_smem(dt_s: str) -> int:
                return 1 if dt_s in _tc_1b_dtypes else (2 if dt_s in ("bf16", "f16") else 4)

            if use_dual_fuse:
                s0 = c_grid_specs[0]
                body.append(KDeclSmem("sA_shared", s0[3], elems_per_stage=bm * s0[4], stages=stages, swizzle=s0[15], dynamic=True))
                for sj in c_grid_specs:
                    smem_dt_bj = c_v052_meta[sj[0].node_id]["smem_dt_b"]
                    body.append(KDeclSmem(f"sB_{sj[0].node_id}", smem_dt_bj, elems_per_stage=bn * sj[4], stages=stages, swizzle=sj[16], dynamic=True))
            elif use_seq_smem_reuse:
                s0 = c_grid_specs[0]
                st_sh = c_v052_meta[s0[0].node_id]["stages_c"]
                max_a_slab = max(bm * sj[4] for sj in c_grid_specs)
                max_b_slab = max(bn * sj[4] for sj in c_grid_specs)
                smem_dt_b0 = c_v052_meta[s0[0].node_id]["smem_dt_b"]
                sh_swz_a = s0[15] if all(sj[15] == s0[15] for sj in c_grid_specs) else None
                sh_swz_b = s0[16] if all(sj[16] == s0[16] for sj in c_grid_specs) else None
                body.append(KDeclSmem("sA_shared", s0[3], elems_per_stage=max_a_slab, stages=st_sh, swizzle=sh_swz_a, dynamic=True))
                body.append(KDeclSmem("sB_shared", smem_dt_b0, elems_per_stage=max_b_slab, stages=st_sh, swizzle=sh_swz_b, dynamic=True))
            else:
                for sj in c_grid_specs:
                    cid_j = sj[0].node_id
                    meta_j = c_v052_meta[cid_j]
                    smem_dt_bj = meta_j["smem_dt_b"]
                    st_j = meta_j["stages_c"]
                    a_elems_j = (bm * (sj[4] // 2)) if meta_j["is_sp24"] else (bm * sj[4])
                    b_elems_j = bn * sj[4]
                    if use_mixed_seq_smem_alias:
                        # Sequential dynamic SMEM reuse across mixed-dtype K-loops (alias from byte 0!)
                        a_bytes_j = st_j * a_elems_j * _eb_smem(sj[3])
                        off_b_j = (a_bytes_j + 15) & ~15
                        body.append(KDeclSmem(f"sA_{cid_j}", sj[3], elems_per_stage=a_elems_j, stages=st_j, swizzle=sj[15], dynamic=True, alias_byte_offset=0))
                        body.append(KDeclSmem(f"sB_{cid_j}", smem_dt_bj, elems_per_stage=b_elems_j, stages=st_j, swizzle=sj[16], dynamic=True, alias_byte_offset=off_b_j))
                        if meta_j["is_sp24"]:
                            b_bytes_j = st_j * b_elems_j * _eb_smem(smem_dt_bj)
                            off_m_j = (off_b_j + b_bytes_j + 15) & ~15
                            body.append(KDeclSmem(f"sM_{cid_j}", "u32", elems_per_stage=bm * max(1, sj[4] // 32), stages=st_j, dynamic=True, alias_byte_offset=off_m_j))
                    else:
                        body.append(KDeclSmem(f"sA_{cid_j}", sj[3], elems_per_stage=a_elems_j, stages=st_j, swizzle=sj[15], dynamic=True))
                        body.append(KDeclSmem(f"sB_{cid_j}", smem_dt_bj, elems_per_stage=b_elems_j, stages=st_j, swizzle=sj[16], dynamic=True))
                        if meta_j["is_sp24"]:
                            body.append(KDeclSmem(f"sM_{cid_j}", "u32", elems_per_stage=bm * max(1, sj[4] // 32), stages=st_j, dynamic=True))

            if c_gather_map:
                body.append(KDeclSmem("sIdx_m", "i32", elems_per_stage=bm, stages=1, dynamic=False))
            for sj in c_grid_specs:
                cid_j = sj[0].node_id
                mj = c_v052_meta[cid_j]
                st_j = int(mj["stages_c"])
                if mj["a_kg"] is not None:
                    body.append(KDeclSmem(f"sIdx_ka_{cid_j}", "i32", elems_per_stage=sj[4], stages=st_j, dynamic=False))
                if mj["b_kg"] is not None and mj["b_kg"] != mj["a_kg"]:
                    body.append(KDeclSmem(f"sIdx_kb_{cid_j}", "i32", elems_per_stage=sj[4], stages=st_j, dynamic=False))
            if can_smem_vec_epi:
                body.append(KDeclSmem("sEpi", epi_out_dt, elems_per_stage=bm * bn, stages=1, dynamic=True, alias_offset_zero=True))

            # Precompute CTA-uniform alignment guards for 16B cp.async & 16B epilogue stores
            if use_native_smem:
                for idx_al, (c, dt_a, dt_b, smem_dt_a, bk, k_chunks, shift16_c, swz_mask_a, swz_mask_b, a_rchunks, b_rchunks, a_t, a_pref, b_t, b_pref, swz_a_spec, swz_b_spec, a_k_ax, b_k_ax, a_trans_smem, b_trans_smem) in enumerate(c_grid_specs):
                    ci = tp.contracts[c.node_id]
                    al_k_mask = (1 << shift16_c) - 1
                    k_dim_e = _k_dim_kexpr(ci.k_dim)
                    a_row_stride_e = _k_dim_kexpr(ci.sp24_k_half_dim or ci.k_dim) if ci.is_sp24 else k_dim_e
                    if not (use_dual_fuse and idx_al > 0):
                        if a_k_ax == len(tp.input_map[a_t].shape) - 1:
                            body.append(KDeclScalar(
                                f"al_a_{c.node_id}", "bool",
                                KBinOp(
                                    "&&",
                                    KBinOp("==", KBinOp("&", KVar(f"(u64){a_t}"), KLit(15, "u64")), KLit(0, "u64")),
                                    KBinOp("==", KBinOp("&", a_row_stride_e, KLit(al_k_mask, "i32")), KLit(0, "i32")),
                                ),
                            ))
                        elif a_trans_smem:
                            body.append(KDeclScalar(
                                f"al_a_{c.node_id}", "bool",
                                KBinOp(
                                    "&&",
                                    KBinOp("==", KBinOp("&", KVar(f"(u64){a_t}"), KLit(15, "u64")), KLit(0, "u64")),
                                    KBinOp("==", KBinOp("&", KVar(m_bound), KLit(al_k_mask, "i32")), KLit(0, "i32")),
                                ),
                            ))
                    if ci.is_sp24 and ci.sp24_meta_tensor is not None:
                        am_t_al = ci.sp24_meta_tensor
                        km_dim_al = _k_dim_kexpr(ci.sp24_k_meta_dim or "1")
                        body.append(KDeclScalar(
                            f"al_m_{c.node_id}", "bool",
                            KBinOp(
                                "&&",
                                KBinOp("==", KBinOp("&", KVar(f"(u64){am_t_al}"), KLit(15, "u64")), KLit(0, "u64")),
                                KBinOp("==", KBinOp("&", km_dim_al, KLit(3, "i32")), KLit(0, "i32")),
                            ),
                        ))
                    if b_k_ax == len(tp.input_map[b_t].shape) - 1:
                        body.append(KDeclScalar(
                            f"al_b_{c.node_id}", "bool",
                            KBinOp(
                                "&&",
                                KBinOp("==", KBinOp("&", KVar(f"(u64){b_t}"), KLit(15, "u64")), KLit(0, "u64")),
                                KBinOp("==", KBinOp("&", k_dim_e, KLit(al_k_mask, "i32")), KLit(0, "i32")),
                            ),
                        ))
                    elif b_trans_smem:
                        body.append(KDeclScalar(
                            f"al_b_{c.node_id}", "bool",
                            KBinOp(
                                "&&",
                                KBinOp("==", KBinOp("&", KVar(f"(u64){b_t}"), KLit(15, "u64")), KLit(0, "u64")),
                                KBinOp("==", KBinOp("&", KVar(n_bound), KLit(al_k_mask, "i32")), KLit(0, "i32")),
                            ),
                        ))
            if can_reg_pack_epi:
                for st_i, st_rp in enumerate(p1_stores):
                    body.append(KDeclScalar(
                        f"al_rp_{st_i}", "bool",
                        KBinOp(
                            "&&",
                            KBinOp("==", KBinOp("&", KVar(f"(u64){st_rp.target}"), KLit(3, "u64")), KLit(0, "u64")),
                            KBinOp("==", KBinOp("&", KVar(n_bound), KLit(1, "i32")), KLit(0, "i32")),
                        ),
                    ))
            if can_smem_vec_epi:
                epi_vw = 8 if epi_out_dt in ("bf16", "f16") else 4
                epi_t = p1_stores[0].target
                body.append(KDeclScalar(
                    "al_epi", "bool",
                    KBinOp(
                        "&&",
                        KBinOp("==", KBinOp("&", KVar(f"(u64){epi_t}"), KLit(15, "u64")), KLit(0, "u64")),
                        KBinOp("==", KBinOp("&", KVar(n_bound), KLit(epi_vw - 1, "i32")), KLit(0, "i32")),
                    ),
                ))

            # Build per-tile execution body (reused directly for row/swizzle or inside persistent loop)
            def _build_tile_exec() -> List[KStmt]:
                tstmts: List[KStmt] = []

                def _slot_mod(idx_e: KExpr) -> KExpr:
                    if stages == 1:
                        return KLit(0, "i32")
                    if (stages & (stages - 1)) == 0:
                        return KBinOp("&", idx_e, KLit(stages - 1, "i32"))
                    return KBinOp("%", idx_e, KLit(stages, "i32"))

                if use_dual_fuse:
                    # P0-4.2: Single-loop shared-A dual/multi-contract fusion (1x sA_shared cp.async + 1x ldmatrix!)
                    s0 = c_grid_specs[0]
                    c0, dt_a, dt_b0, smem_dt_a, bk, k_chunks, shift16_c, swz_mask_a, swz_mask_b0, a_rchunks, b_rchunks0, a_t, a_pref, b_t0, b_pref0, swz_a_spec, swz_b_spec0, a_k_ax, b_k_ax0, a_trans_smem, b_trans_smem0 = s0
                    ci0 = tp.contracts[c0.node_id]
                    unroll_c0 = int(sched.get(f"{c0.node_id}.unroll", 1))
                    a_pref_k = _lower_prefix_kexprs(a_pref, tp, {m_var: KVar("gm")}, fast_math)
                    a_shape = tp.input_map[a_t].shape
                    elems16_f = 1 << shift16_c
                    k_div_tile_f = _dim_divisible_by(tp, ci0.k_dim, bk) and _dim_divisible_by(tp, ci0.k_dim, elems16_f)
                    k_div_e16_f = _dim_divisible_by(tp, ci0.k_dim, elems16_f)
                    m_div_bm_f = _dim_divisible_by(tp, m_bound, bm)
                    m_div_e16_f = _dim_divisible_by(tp, m_bound, elems16_f)
                    n_div_bn_f = _dim_divisible_by(tp, n_bound, bn)
                    n_div_e16_f = _dim_divisible_by(tp, n_bound, elems16_f)
                    acc_dt = "i32" if dt_a == "i8" else "f32"
                    acc_zero = KLit(0, "i32") if dt_a == "i8" else KLit(0.0, "f32")
                    uses_async_f = use_native_smem and (
                        a_k_ax == len(a_shape) - 1 or a_trans_smem
                        or any(sj[18] == len(tp.input_map[sj[13]].shape) - 1 or sj[20] for sj in c_grid_specs)
                    )
                    for sj in c_grid_specs:
                        tstmts.append(KDeclArray(f"acc_{sj[0].node_id}", acc_dt, [wm_tiles, wn_tiles, 4], init_val=acc_zero))
                    tstmts.append(KDeclScalar(
                        f"nk_tot_{c0.node_id}", "i32",
                        KBinOp("/", KBinOp("+", _k_dim_kexpr(ci0.k_dim), KLit(bk - 1, "i32")), KLit(bk, "i32")),
                    ))
                    tstmts.append(KDeclScalar(f"nk_cnt_{c0.node_id}", "i32", KVar(f"nk_tot_{c0.node_id}")))

                    def _emit_fused_stage_load(tile_k_expr: KExpr, slot_e: KExpr) -> List[KStmt]:
                        k0_e = KBinOp("*", tile_k_expr, KLit(bk, "i32"))
                        m_bnd_eff = KVar("_rag_m_stop") if ragged_info is not None else None
                        out_ld = _build_smem_tile_load_gpu(
                            buf_name="sA_shared", slot_expr=slot_e,
                            tensor_name=a_t, tensor_shape=a_shape, tensor_dtype=dt_a,
                            pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bm, bk=bk, thr=thr,
                            row_base_var="m_base", row_bound=m_bound, g_row_var="gm",
                            k0_expr=k0_e, k_dim=ci0.k_dim, swz=swz_a_spec, smem_dtype=smem_dt_a,
                            use_native_smem=use_native_smem, k_chunks=k_chunks, shift16_c=shift16_c,
                            swz_mask=swz_mask_a, aligned_guard=f"al_a_{c0.node_id}",
                            use_fast_unpred=True, row_idx_var="r_i",
                            trans_smem=a_trans_smem, r_chunks=a_rchunks, swz_mask_r=swz_mask_a,
                            k_div_tile=k_div_tile_f, k_div_elems16=k_div_e16_f,
                            row_div_tile=m_div_bm_f, row_div_elems16=m_div_e16_f,
                            col_pred_safe=True,
                            coop_idx_var=coop_idx_var,
                            row_bound_expr=m_bnd_eff,
                            row_map_smem=("sIdx_m" if c0.node_id in c_gather_map else None),
                        )
                        for sj in c_grid_specs:
                            cj, _, dt_bj, _, bk_j, k_chunks_j, shift16_j, _, swz_mask_bj, _, b_rchunks_j, _, _, b_tj, b_pref_j, _, swz_b_spec_j, _, b_k_ax_j, _, b_trans_smem_j = sj
                            smem_dt_bj = dt_bj if use_native_smem else "f32"
                            b_pref_kj = _lower_prefix_kexprs(b_pref_j, tp, {n_var: KVar("gn")}, fast_math)
                            out_ld.extend(_build_smem_tile_load_gpu(
                                buf_name=f"sB_{cj.node_id}", slot_expr=slot_e,
                                tensor_name=b_tj, tensor_shape=tp.input_map[b_tj].shape, tensor_dtype=dt_bj,
                                pref_k=b_pref_kj, k_axis=b_k_ax_j, tile_rows=bn, bk=bk_j, thr=thr,
                                row_base_var="n_base", row_bound=n_bound, g_row_var="gn",
                                k0_expr=k0_e, k_dim=ci0.k_dim, swz=swz_b_spec_j, smem_dtype=smem_dt_bj,
                                use_native_smem=use_native_smem, k_chunks=k_chunks_j, shift16_c=shift16_j,
                                swz_mask=swz_mask_bj, aligned_guard=f"al_b_{cj.node_id}",
                                use_fast_unpred=True, row_idx_var="c_i",
                                trans_smem=b_trans_smem_j, r_chunks=b_rchunks_j, swz_mask_r=swz_mask_bj,
                                k_div_tile=k_div_tile_f, k_div_elems16=k_div_e16_f,
                                row_div_tile=n_div_bn_f, row_div_elems16=n_div_e16_f,
                                col_pred_safe=True,
                                coop_idx_var=coop_idx_var,
                            ))
                        return out_ld

                    extra_b_targets = tuple(
                        (
                            f"acc_{sj[0].node_id}",
                            f"sB_{sj[0].node_id}",
                            sj[8],
                            sj[20],
                            (sj[2] if sj[2] != dt_a else None),
                        )
                        for sj in c_grid_specs[1:]
                    )

                    def _fused_mma_stmt(slot_e: KExpr) -> KStmt:
                        use_cdna_p3 = (target == "rocm") and (hw_info is not None) and hw_info.supports_mfma and (ws_p3 == 64)
                        return KTcMmaGrid(
                            acc_array=f"acc_{c0.node_id}",
                            smem_a="sA_shared",
                            smem_b=f"sB_{c0.node_id}",
                            dtype=dt_a,
                            smem_dtype=smem_dt_a,
                            bm=bm, bn=bn, bk=bk,
                            wm_tiles=wm_tiles, wn_tiles=wn_tiles,
                            warp_m_off=KBinOp("*", KVar("wm_id"), KLit(wm_dim, "i32")),
                            warp_n_off=KBinOp("*", KVar("wn_id"), KLit(wn_dim, "i32")),
                            slot_a=slot_e, slot_b=slot_e,
                            mma_m=mma_m, mma_n=mma_n, mma_k=mma_k,
                            swz_mask_a=swz_mask_a, swz_mask_b=swz_mask_b0,
                            use_ldmatrix=use_native_smem,
                            frag_reuse=frag_reuse,
                            unroll_k=unroll_c0,
                            warp_size=(64 if use_cdna_p3 else 32),
                            warps_m=warps_m,
                            warps_n=warps_n,
                            trans_b=b_trans_smem0,
                            trans_a=a_trans_smem,
                            dtype_b=(dt_b0 if dt_b0 != dt_a else None),
                            use_cdna_mfma=use_cdna_p3,
                            use_ldmatrix_x4_pingpong=(
                                (target == "cuda")
                                and use_native_smem
                                and (wm_tiles == 1 or wn_tiles >= 8)
                                and wn_tiles >= 2
                                and (wn_tiles % 2 == 0)
                                and mma_k == 16
                                and dt_a in ("bf16", "f16")
                            ),
                            extra_acc_smem_b=extra_b_targets,
                        )

                    if stages == 1:
                        k_body_f1: List[KStmt] = []
                        k_body_f1.extend(_emit_fused_stage_load(KVar("_ks"), KLit(0, "i32")))
                        if uses_async_f:
                            k_body_f1.append(KAsyncCommit())
                            k_body_f1.append(KAsyncWait(0))
                        k_body_f1.append(KCtaBarrier())
                        k_body_f1.append(_fused_mma_stmt(KLit(0, "i32")))
                        k_body_f1.append(KCtaBarrier())
                        tstmts.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c0.node_id}"), KLit(1, "i32"), k_body_f1, dot_k_chunk=bk))
                    else:
                        pipe_f: List[KStmt] = []
                        for ps in range(stages - 1):
                            pipe_f.append(KIf(
                                KBinOp("<", KLit(ps, "i32"), KVar(f"nk_cnt_{c0.node_id}")),
                                uniformity="ctaUniform",
                                then_body=_emit_fused_stage_load(KLit(ps, "i32"), KLit(ps, "i32")),
                            ))
                            if uses_async_f:
                                pipe_f.append(KAsyncCommit())
                        ks_f_body: List[KStmt] = [
                            KDeclScalar("_nxt", "i32", KBinOp("+", KVar("_ks"), KLit(stages - 1, "i32"))),
                            KIf(
                                KBinOp("<", KVar("_nxt"), KVar(f"nk_cnt_{c0.node_id}")),
                                uniformity="ctaUniform",
                                then_body=_emit_fused_stage_load(KVar("_nxt"), _slot_mod(KVar("_nxt"))),
                            ),
                        ]
                        if uses_async_f:
                            ks_f_body.append(KAsyncCommit())
                            ks_f_body.append(KAsyncWait(stages - 1))
                        ks_f_body.append(KCtaBarrier())
                        ks_f_body.append(_fused_mma_stmt(_slot_mod(KVar("_ks"))))
                        ks_f_body.append(KCtaBarrier())
                        pipe_f.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c0.node_id}"), KLit(1, "i32"), ks_f_body, dot_k_chunk=bk))
                        if uses_async_f:
                            pipe_f.append(KAsyncWait(0))
                        tstmts.append(KIf(KBinOp(">", KVar(f"nk_cnt_{c0.node_id}"), KLit(0, "i32")), uniformity="ctaUniform", then_body=pipe_f))
                else:
                    k_exec_stmts: List[KStmt] = []
                    # Declare and zero-initialize all accumulators up front (outside any hoisted tile-skip guard!)
                    for sj in c_grid_specs:
                        cid_j = sj[0].node_id
                        mj = c_v052_meta[cid_j]
                        dt_aj = sj[1]
                        acc_dt_j = "f32" if mj["tile_blk_scale"] else ("i32" if dt_aj == "i8" else "f32")
                        acc_zero_j = KLit(0, "i32") if acc_dt_j == "i32" else KLit(0.0, "f32")
                        tstmts.append(KDeclArray(f"acc_{cid_j}", acc_dt_j, [wm_tiles, wn_tiles, 4], init_val=acc_zero_j))
                        if mj["tile_blk_scale"]:
                            tmp_dt_j = "i32" if dt_aj == "i8" else "f32"
                            tstmts.append(KDeclArray(f"tmp_{cid_j}", tmp_dt_j, [wm_tiles, wn_tiles, 4], init_val=KLit(0, "i32") if tmp_dt_j == "i32" else KLit(0.0, "f32")))

                    for c_seq_i, (c, dt_a, dt_b, smem_dt_a, bk, k_chunks, shift16_c, swz_mask_a, swz_mask_b, a_rchunks, b_rchunks, a_t, a_pref, b_t, b_pref, swz_a_spec, swz_b_spec, a_k_ax, b_k_ax, a_trans_smem, b_trans_smem) in enumerate(c_grid_specs):
                        ci = tp.contracts[c.node_id]
                        mc = c_v052_meta[c.node_id]
                        mma_k_c = int(mc["mma_k_c"])
                        stages_c = int(mc["stages_c"])
                        unroll_c = int(sched.get(f"{c.node_id}.unroll", 1))
                        a_pref_k = _lower_prefix_kexprs(a_pref, tp, {m_var: KVar("gm")}, fast_math)
                        b_pref_k = _lower_prefix_kexprs(b_pref, tp, {n_var: KVar("gn")}, fast_math)
                        a_shape = tp.input_map[a_t].shape
                        b_shape = tp.input_map[b_t].shape
                        smem_dt_b_c = mc["smem_dt_b"]
                        sa_nm = "sA_shared" if use_seq_smem_reuse else f"sA_{c.node_id}"
                        sb_nm = "sB_shared" if use_seq_smem_reuse else f"sB_{c.node_id}"
                        acc_name = f"acc_{c.node_id}"
                        mma_acc_name = f"tmp_{c.node_id}" if mc["tile_blk_scale"] else acc_name
                        use_cdna_p3 = (target == "rocm") and (hw_info is not None) and hw_info.supports_mfma and (ws_p3 == 64)

                        if c.node_id in c_gather_map:
                            _gp, g_buf_nm, g_bnd_nm = c_gather_map[c.node_id]
                            g_bnd_k = _k_dim_kexpr(g_bnd_nm)
                            m_bnd_pf = KVar("_rag_m_stop") if ragged_info is not None else KVar(m_bound)
                            k_exec_stmts.append(KLoop("_g_ri", KVar("tid"), KLit(bm, "i32"), KLit(thr, "i32"), [
                                KDeclScalar("_g_rm", "i32", KBinOp("+", KVar("m_base"), KVar("_g_ri"))),
                                KDeclScalar("_g_raw", "i32", KSelect(
                                    KBinOp("<", KVar("_g_rm"), m_bnd_pf),
                                    KLoadGmem(g_buf_nm, KVar("_g_rm"), dtype="i32"),
                                    KLit(0, "i32"),
                                )),
                                KDeclScalar("_g_cl", "i32", KSelect(
                                    KBinOp("<", KVar("_g_raw"), KLit(0, "i32")),
                                    KLit(0, "i32"),
                                    KSelect(
                                        KBinOp(">=", KVar("_g_raw"), g_bnd_k),
                                        KBinOp("-", g_bnd_k, KLit(1, "i32")),
                                        KVar("_g_raw"),
                                    ),
                                )),
                                KStoreSmem("sIdx_m", None, KVar("_g_ri"), KVar("_g_cl"), dtype="i32"),
                            ]))
                            k_exec_stmts.append(KCtaBarrier())

                        def _emit_blk_scale_promote(k0_e_bs: KExpr) -> List[KStmt]:
                            """Promote per-K-tile MMA fragment `tmp_{cid}` in `f32`: `acc += f32(tmp) * sA * sB`."""
                            a_bs_i = mc["a_bs"]
                            b_bs_i = mc["b_bs"]
                            frags_bs = [
                                (KVar("mg"), KBinOp("*", KVar("mt"), KLit(2, "i32"))),
                                (KVar("mg"), KBinOp("+", KBinOp("*", KVar("mt"), KLit(2, "i32")), KLit(1, "i32"))),
                                (KBinOp("+", KVar("mg"), KLit(8, "i32")), KBinOp("*", KVar("mt"), KLit(2, "i32"))),
                                (KBinOp("+", KVar("mg"), KLit(8, "i32")), KBinOp("+", KBinOp("*", KVar("mt"), KLit(2, "i32")), KLit(1, "i32"))),
                            ]
                            def _load_tile_sc(bs_tup, coord_vmap: Dict[str, KExpr]) -> KExpr:
                                st_nm, spref, sk_ax, bsz = bs_tup
                                sp_p = tp.input_map[st_nm]
                                sk_dim_k = _k_dim_kexpr(sp_p.shape[sk_ax])
                                b_idx = KBinOp("/", k0_e_bs, KLit(int(bsz), "i32"))
                                b_cl = KSelect(KBinOp(">=", b_idx, sk_dim_k), KBinOp("-", sk_dim_k, KLit(1, "i32")), b_idx)
                                sp_k = _lower_prefix_kexprs(spref, tp, coord_vmap, fast_math)
                                return KLoadGmem(st_nm, _u64_offset_with_k(sp_p.shape, sp_k, sk_ax, b_cl), dtype=sp_p.dtype)

                            pm_body: List[KStmt] = []
                            for sl_i, (dm_b, dn_b) in enumerate(frags_bs):
                                gm_b = KBinOp("+", KVar("m_base"), KBinOp("+", KBinOp("*", KVar("wm_id"), KLit(wm_dim, "i32")), KBinOp("+", KBinOp("*", KVar("_ptm"), KLit(mma_m, "i32")), dm_b)))
                                gn_b = KBinOp("+", KVar("n_base"), KBinOp("+", KBinOp("*", KVar("wn_id"), KLit(wn_dim, "i32")), KBinOp("+", KBinOp("*", KVar("_ptn"), KLit(mma_n, "i32")), dn_b)))
                                gm_cl = KSelect(KBinOp("<", gm_b, KVar(m_bound)), gm_b, KBinOp("-", KVar(m_bound), KLit(1, "i32")))
                                gn_cl = KSelect(KBinOp("<", gn_b, KVar(n_bound)), gn_b, KBinOp("-", KVar(n_bound), KLit(1, "i32")))
                                tv: KExpr = KArrayRef(mma_acc_name, [KVar("_ptm"), KVar("_ptn"), KLit(sl_i, "i32")])
                                if dt_a == "i8":
                                    tv = KUnOp("f32", tv)
                                if a_bs_i is not None:
                                    tv = KBinOp("*", tv, _load_tile_sc(a_bs_i, {m_var: gm_cl}))
                                if b_bs_i is not None:
                                    tv = KBinOp("*", tv, _load_tile_sc(b_bs_i, {n_var: gn_cl}))
                                dst_ref = KArrayRef(acc_name, [KVar("_ptm"), KVar("_ptn"), KLit(sl_i, "i32")])
                                pm_body.append(KAssign(dst_ref, KBinOp("+", dst_ref, tv)))
                            return [
                                KLoop("_ptm", KLit(0, "i32"), KLit(wm_tiles, "i32"), KLit(1, "i32"), [
                                    KLoop("_ptn", KLit(0, "i32"), KLit(wn_tiles, "i32"), KLit(1, "i32"), pm_body, unroll=wn_tiles),
                                ], unroll=wm_tiles),
                            ]

                        def _emit_zero_tmp() -> List[KStmt]:
                            zv = KLit(0, "i32") if dt_a == "i8" else KLit(0.0, "f32")
                            return [
                                KLoop("_ztm", KLit(0, "i32"), KLit(wm_tiles, "i32"), KLit(1, "i32"), [
                                    KLoop("_ztn", KLit(0, "i32"), KLit(wn_tiles, "i32"), KLit(1, "i32"), [
                                        KAssign(KArrayRef(mma_acc_name, [KVar("_ztm"), KVar("_ztn"), KLit(s_z, "i32")]), zv)
                                        for s_z in range(4)
                                    ], unroll=wn_tiles),
                                ], unroll=wm_tiles),
                            ]

                        def _slot_mod_c(idx_e: KExpr) -> KExpr:
                            if stages_c == 1:
                                return KLit(0, "i32")
                            if (stages_c & (stages_c - 1)) == 0:
                                return KBinOp("&", idx_e, KLit(stages_c - 1, "i32"))
                            return KBinOp("%", idx_e, KLit(stages_c, "i32"))

                        def _emit_splitk_tile_bounds(nk_tot_e: KExpr) -> KExpr:
                            k_exec_stmts.append(KDeclScalar(f"nk_tot_{c.node_id}", "i32", nk_tot_e))
                            if split_k > 1:
                                k_exec_stmts.append(KDeclScalar(
                                    f"nk_per_{c.node_id}", "i32",
                                    KBinOp("/", KBinOp("+", KVar(f"nk_tot_{c.node_id}"), KLit(split_k - 1, "i32")), KLit(split_k, "i32")),
                                ))
                                k_exec_stmts.append(KDeclScalar(f"ks_beg_{c.node_id}", "i32", KBinOp("*", KVar("_sk_id"), KVar(f"nk_per_{c.node_id}"))))
                                k_exec_stmts.append(KDeclScalar(
                                    f"ks_end_{c.node_id}", "i32",
                                    KSelect(
                                        KBinOp("<", KBinOp("+", KVar(f"ks_beg_{c.node_id}"), KVar(f"nk_per_{c.node_id}")), KVar(f"nk_tot_{c.node_id}")),
                                        KBinOp("+", KVar(f"ks_beg_{c.node_id}"), KVar(f"nk_per_{c.node_id}")),
                                        KVar(f"nk_tot_{c.node_id}"),
                                    ),
                                ))
                                k_exec_stmts.append(KDeclScalar(
                                    f"nk_cnt_{c.node_id}", "i32",
                                    KSelect(
                                        KBinOp("<", KVar(f"ks_beg_{c.node_id}"), KVar(f"ks_end_{c.node_id}")),
                                        KBinOp("-", KVar(f"ks_end_{c.node_id}"), KVar(f"ks_beg_{c.node_id}")),
                                        KLit(0, "i32"),
                                    ),
                                ))
                                return KVar(f"ks_beg_{c.node_id}")
                            k_exec_stmts.append(KDeclScalar(f"nk_cnt_{c.node_id}", "i32", KVar(f"nk_tot_{c.node_id}")))
                            return KLit(0, "i32")

                        if mc["is_sp24"]:
                            # Items 4 & 6: Explicit 2:4 structured-sparse contraction lowering (`mma.sp.sync.aligned`)
                            # with exact `n_groups = min(K//4, KH//2, KM*8)`, multi-stage `cp.async`, and Split-K!
                            bk_half = bk // 2
                            bk_meta = max(1, bk // 32)
                            sm_nm = f"sM_{c.node_id}"
                            am_t = ci.sp24_meta_tensor
                            assert am_t is not None
                            am_shape = tp.input_map[am_t].shape
                            am_pref_k = _lower_prefix_kexprs(ci.sp24_meta_prefix_exprs, tp, {m_var: KVar("gm")}, fast_math)
                            am_k_ax = ci.sp24_meta_k_axis
                            ng_sp_e = _build_sp24_ngroups_expr(ci)
                            k_exec_stmts.append(KDeclScalar(f"sp24_ng_{c.node_id}", "i32", ng_sp_e))
                            k_exec_stmts.append(KDeclScalar(f"sp24_kh_eff_{c.node_id}", "i32", KBinOp("<<", KVar(f"sp24_ng_{c.node_id}"), KLit(1, "i32"))))
                            k_exec_stmts.append(KDeclScalar(f"sp24_k_eff_{c.node_id}", "i32", KBinOp("<<", KVar(f"sp24_ng_{c.node_id}"), KLit(2, "i32"))))
                            km_dim_e = _k_dim_kexpr(ci.sp24_k_meta_dim or "0")
                            sp24_kh_v = KVar(f"sp24_kh_eff_{c.node_id}")
                            sp24_k_v = KVar(f"sp24_k_eff_{c.node_id}")
                            ks_beg_sp = _emit_splitk_tile_bounds(
                                KBinOp("/", KBinOp("+", sp24_k_v, KLit(bk - 1, "i32")), KLit(bk, "i32"))
                            )
                            zero_a_sp = KLit(0, "i32") if dt_a == "i8" else KLit(0.0, "f32")
                            zero_b_sp = KLit(0, "i32") if dt_b == "i8" else KLit(0.0, "f32")
                            elems16_sp = 1 << shift16_c
                            sp_a_kchunks = bk_half // elems16_sp
                            sp_a_async = (
                                target == "cuda"
                                and use_native_smem
                                and a_k_ax == len(a_shape) - 1
                                and (bk_half >= elems16_sp)
                                and (bk_half % elems16_sp == 0)
                            )
                            sp_b_async = (
                                target == "cuda"
                                and use_native_smem
                                and b_k_ax == len(b_shape) - 1
                                and (bk >= elems16_sp)
                                and (bk % elems16_sp == 0)
                            )
                            sp_m_async = (
                                target == "cuda"
                                and use_native_smem
                                and am_k_ax == len(am_shape) - 1
                                and (bk_meta >= 4)
                                and (bk_meta % 4 == 0)
                            )
                            uses_async_c = bool(sp_a_async or sp_b_async or sp_m_async)

                            def _emit_sp24_stage_load(tile_k_e: KExpr, slot_e: KExpr) -> List[KStmt]:
                                k0_e = KBinOp("*", tile_k_e, KLit(bk, "i32"))
                                kh0_e = KBinOp(">>", k0_e, KLit(1, "i32"))
                                km0_e = KBinOp(">>", k0_e, KLit(5, "i32"))
                                st_ld: List[KStmt] = []
                                if sp_a_async:
                                    st_ld.extend(_build_smem_tile_load_gpu(
                                        buf_name=sa_nm, slot_expr=slot_e,
                                        tensor_name=a_t, tensor_shape=a_shape, tensor_dtype=dt_a,
                                        pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bm, bk=bk_half, thr=thr,
                                        row_base_var="m_base", row_bound=m_bound, g_row_var="gm",
                                        k0_expr=kh0_e, k_dim=ci.sp24_k_half_dim or ci.k_dim,
                                        swz=None, smem_dtype=smem_dt_a,
                                        use_native_smem=True, k_chunks=sp_a_kchunks, shift16_c=shift16_c,
                                        swz_mask=0, aligned_guard=f"al_a_{c.node_id}",
                                        use_fast_unpred=True, row_idx_var="r_i",
                                        col_pred_safe=True, coop_idx_var=coop_idx_var,
                                        k_dim_expr=sp24_kh_v,
                                    ))
                                else:
                                    st_ld.append(KLoop(coop_idx_var, KVar("tid"), KLit(bm * bk_half, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("r_i", "i32", KBinOp("/", KVar(coop_idx_var), KLit(bk_half, "i32"))),
                                        KDeclScalar("kh_i", "i32", KBinOp("-", KVar(coop_idx_var), KBinOp("*", KVar("r_i"), KLit(bk_half, "i32")))),
                                        KDeclScalar("gm", "i32", KBinOp("+", KVar("m_base"), KVar("r_i"))),
                                        KDeclScalar("gkh", "i32", KBinOp("+", kh0_e, KVar("kh_i"))),
                                        KStoreSmem(
                                            sa_nm, slot_e, KVar(coop_idx_var),
                                            KSelect(
                                                KBinOp("&&", KBinOp("<", KVar("gm"), KVar(m_bound)), KBinOp("<", KVar("gkh"), sp24_kh_v)),
                                                KLoadGmem(a_t, _u64_offset_with_k(a_shape, a_pref_k, a_k_ax, KVar("gkh")), dtype=dt_a),
                                                zero_a_sp,
                                            ),
                                            coop_threads=thr, coop_elems=bm * bk_half, dtype=smem_dt_a,
                                        ),
                                    ]))

                                # Metadata `sM`: 128-bit cp.async when aligned interior (`bk_meta >= 4`), scalar `0x44444444u`-padded fallback otherwise!
                                m_scalar_lp = KLoop(coop_idx_var, KVar("tid"), KLit(bm * bk_meta, "i32"), KLit(thr, "i32"), [
                                    KDeclScalar("r_i", "i32", KBinOp("/", KVar(coop_idx_var), KLit(bk_meta, "i32"))),
                                    KDeclScalar("km_i", "i32", KBinOp("-", KVar(coop_idx_var), KBinOp("*", KVar("r_i"), KLit(bk_meta, "i32")))),
                                    KDeclScalar("gm", "i32", KBinOp("+", KVar("m_base"), KVar("r_i"))),
                                    KDeclScalar("gkm", "i32", KBinOp("+", km0_e, KVar("km_i"))),
                                    KStoreSmem(
                                        sm_nm, slot_e, KVar(coop_idx_var),
                                        KSelect(
                                            KBinOp("&&", KBinOp("<", KVar("gm"), KVar(m_bound)), KBinOp("<", KVar("gkm"), km_dim_e)),
                                            KLoadGmem(am_t, _u64_offset_with_k(am_shape, am_pref_k, am_k_ax, KVar("gkm")), dtype="u32"),
                                            KLit(0x44444444, "u32"),
                                        ),
                                        coop_threads=thr, coop_elems=bm * bk_meta, dtype="u32",
                                    ),
                                ])
                                if sp_m_async:
                                    m_chunks = bk_meta // 4
                                    m_fast_c = KBinOp(
                                        "&&", KVar(f"al_m_{c.node_id}"),
                                        KBinOp(
                                            "&&",
                                            KBinOp("<=", KBinOp("+", KVar("m_base"), KLit(bm, "i32")), KVar(m_bound)),
                                            KBinOp("<=", KBinOp("+", km0_e, KLit(bk_meta, "i32")), km_dim_e),
                                        ),
                                    )
                                    m_async_lp = KLoop(coop_idx_var, KVar("tid"), KLit(bm * m_chunks, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("r_i", "i32", KBinOp("/", KVar(coop_idx_var), KLit(m_chunks, "i32"))),
                                        KDeclScalar("k4_i", "i32", KBinOp("-", KVar(coop_idx_var), KBinOp("*", KVar("r_i"), KLit(m_chunks, "i32")))),
                                        KDeclScalar("gm", "i32", KBinOp("+", KVar("m_base"), KVar("r_i"))),
                                        KDeclScalar("gkm", "i32", KBinOp("+", km0_e, KBinOp("<<", KVar("k4_i"), KLit(2, "i32")))),
                                        KAsyncCopyG2S(
                                            buf_name=sm_nm, slot_expr=slot_e, row_expr=KVar("r_i"), vec_col_expr=KVar("k4_i"),
                                            gmem_tensor=am_t, gmem_offset_u64=_u64_offset(am_shape, am_pref_k + [KVar("gkm")]),
                                            row_valid=KLit(True, "bool"), col_base_expr=KVar("gkm"), col_bound_expr=km_dim_e,
                                            dtype="u32", row_stride_elems=bk_meta, swz_mask=0, aligned_guard=f"al_m_{c.node_id}",
                                            coop_threads=thr, coop_elems=bm * m_chunks, unpredicated=True,
                                        ),
                                    ])
                                    st_ld.append(KIf(m_fast_c, uniformity="ctaUniform", then_body=[m_async_lp], else_body=[m_scalar_lp]))
                                else:
                                    st_ld.append(m_scalar_lp)

                                if sp_b_async:
                                    st_ld.extend(_build_smem_tile_load_gpu(
                                        buf_name=sb_nm, slot_expr=slot_e,
                                        tensor_name=b_t, tensor_shape=b_shape, tensor_dtype=dt_b,
                                        pref_k=b_pref_k, k_axis=b_k_ax, tile_rows=bn, bk=bk, thr=thr,
                                        row_base_var="n_base", row_bound=n_bound, g_row_var="gn",
                                        k0_expr=k0_e, k_dim=ci.k_dim,
                                        swz=None, smem_dtype=smem_dt_b_c,
                                        use_native_smem=True, k_chunks=k_chunks, shift16_c=shift16_c,
                                        swz_mask=0, aligned_guard=f"al_b_{c.node_id}",
                                        use_fast_unpred=True, row_idx_var="c_i",
                                        col_pred_safe=True, coop_idx_var=coop_idx_var,
                                        k_dim_expr=sp24_k_v,
                                    ))
                                else:
                                    st_ld.append(KLoop(coop_idx_var, KVar("tid"), KLit(bn * bk, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("c_i", "i32", KBinOp("/", KVar(coop_idx_var), KLit(bk, "i32"))),
                                        KDeclScalar("k_i", "i32", KBinOp("-", KVar(coop_idx_var), KBinOp("*", KVar("c_i"), KLit(bk, "i32")))),
                                        KDeclScalar("gn", "i32", KBinOp("+", KVar("n_base"), KVar("c_i"))),
                                        KDeclScalar("gk", "i32", KBinOp("+", k0_e, KVar("k_i"))),
                                        KStoreSmem(
                                            sb_nm, slot_e, KVar(coop_idx_var),
                                            KSelect(
                                                KBinOp("&&", KBinOp("<", KVar("gn"), KVar(n_bound)), KBinOp("<", KVar("gk"), sp24_k_v)),
                                                KLoadGmem(b_t, _u64_offset_with_k(b_shape, b_pref_k, b_k_ax, KVar("gk")), dtype=dt_b),
                                                zero_b_sp,
                                            ),
                                            coop_threads=thr, coop_elems=bn * bk, dtype=smem_dt_b_c,
                                        ),
                                    ]))
                                return st_ld

                            def _sp24_mma_stmt(slot_e: KExpr) -> KStmt:
                                return KTcMmaGrid(
                                    acc_array=acc_name,
                                    smem_a=sa_nm,
                                    smem_b=sb_nm,
                                    dtype=dt_a,
                                    smem_dtype=smem_dt_a,
                                    bm=bm, bn=bn, bk=bk,
                                    wm_tiles=wm_tiles, wn_tiles=wn_tiles,
                                    warp_m_off=KBinOp("*", KVar("wm_id"), KLit(wm_dim, "i32")),
                                    warp_n_off=KBinOp("*", KVar("wn_id"), KLit(wn_dim, "i32")),
                                    slot_a=slot_e, slot_b=slot_e,
                                    mma_m=mma_m, mma_n=mma_n, mma_k=mma_k_c,
                                    swz_mask_a=0, swz_mask_b=0,
                                    use_ldmatrix=False,
                                    frag_reuse=frag_reuse,
                                    unroll_k=unroll_c,
                                    warp_size=32,
                                    warps_m=warps_m, warps_n=warps_n,
                                    dtype_b=(dt_b if dt_b != dt_a else None),
                                    is_sp24=True,
                                    smem_meta=sm_nm,
                                    sp24_k_meta_stride=bk_meta,
                                )

                            if stages_c == 1:
                                sp_body_1: List[KStmt] = _emit_sp24_stage_load(KBinOp("+", ks_beg_sp, KVar("_ks")), KLit(0, "i32"))
                                if uses_async_c:
                                    sp_body_1.append(KAsyncCommit())
                                    sp_body_1.append(KAsyncWait(0))
                                sp_body_1.extend([KCtaBarrier(), _sp24_mma_stmt(KLit(0, "i32")), KCtaBarrier()])
                                k_exec_stmts.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c.node_id}"), KLit(1, "i32"), sp_body_1, dot_k_chunk=bk))
                            else:
                                sp_pipe: List[KStmt] = []
                                for ps in range(stages_c - 1):
                                    sp_pipe.append(KIf(
                                        KBinOp("<", KLit(ps, "i32"), KVar(f"nk_cnt_{c.node_id}")),
                                        uniformity="ctaUniform",
                                        then_body=_emit_sp24_stage_load(KBinOp("+", ks_beg_sp, KLit(ps, "i32")), KLit(ps, "i32")),
                                    ))
                                    if uses_async_c:
                                        sp_pipe.append(KAsyncCommit())
                                sp_ks_b: List[KStmt] = [
                                    KDeclScalar("_nxt", "i32", KBinOp("+", KVar("_ks"), KLit(stages_c - 1, "i32"))),
                                    KIf(
                                        KBinOp("<", KVar("_nxt"), KVar(f"nk_cnt_{c.node_id}")),
                                        uniformity="ctaUniform",
                                        then_body=_emit_sp24_stage_load(KBinOp("+", ks_beg_sp, KVar("_nxt")), _slot_mod_c(KVar("_nxt"))),
                                    ),
                                ]
                                if uses_async_c:
                                    sp_ks_b.append(KAsyncCommit())
                                    sp_ks_b.append(KAsyncWait(stages_c - 1))
                                sp_ks_b.extend([KCtaBarrier(), _sp24_mma_stmt(_slot_mod_c(KVar("_ks"))), KCtaBarrier()])
                                sp_pipe.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c.node_id}"), KLit(1, "i32"), sp_ks_b, dot_k_chunk=bk))
                                if uses_async_c:
                                    sp_pipe.append(KAsyncWait(0))
                                k_exec_stmts.append(KIf(KBinOp(">", KVar(f"nk_cnt_{c.node_id}"), KLit(0, "i32")), uniformity="ctaUniform", then_body=sp_pipe))
                        elif mc["a_reg_view"] or mc["b_reg_view"]:
                            # Items 1, 2B, 3B, 4, 6: Sub-K SliceRange / K-mask skip / k_gather (`sIdx_k`) /
                            # Global->Reg->SMEM View Fusion with per-operand cp.async, multi-stage SMEM, and Split-K!
                            a_use_async_v = (
                                (not mc["a_reg_view"])
                                and use_native_smem
                                and (a_k_ax == len(a_shape) - 1 or a_trans_smem)
                            )
                            b_use_async_v = (
                                (not mc["b_reg_view"])
                                and use_native_smem
                                and (b_k_ax == len(b_shape) - 1 or b_trans_smem)
                            )
                            uses_async_c = bool(a_use_async_v or b_use_async_v)
                            k_steps_expr_v = _build_contract_k_steps_expr(ci, tp, {}, fast_math)
                            k_exec_stmts.append(KDeclScalar(f"k_steps_{c.node_id}", "i32", k_steps_expr_v))
                            k_steps_v = KVar(f"k_steps_{c.node_id}")
                            ks_beg_v = _emit_splitk_tile_bounds(
                                KBinOp("/", KBinOp("+", k_steps_v, KLit(bk - 1, "i32")), KLit(bk, "i32"))
                            )

                            km_pred = mc["k_mask_pred"]
                            km_uses_m = (km_pred is not None) and (m_var in _free_vars_expr(km_pred))
                            km_uses_n = (km_pred is not None) and (n_var in _free_vars_expr(km_pred))
                            zero_va = KLit(0, "i32") if dt_a == "i8" else KLit(0.0, "f32")
                            zero_vb = KLit(0, "i32") if dt_b == "i8" else KLit(0.0, "f32")
                            a_kg_buf_nm: Optional[str] = f"sIdx_ka_{c.node_id}" if mc["a_kg"] is not None else None
                            b_kg_buf_nm: Optional[str] = (
                                a_kg_buf_nm if (mc["b_kg"] is not None and mc["b_kg"] == mc["a_kg"])
                                else (f"sIdx_kb_{c.node_id}" if mc["b_kg"] is not None else None)
                            )
                            elems16_v = 1 << shift16_c
                            k_div_e16_v = (not ci.has_sub_k) and _dim_divisible_by(tp, ci.k_dim, elems16_v)
                            m_div_bm_v = _dim_divisible_by(tp, m_bound, bm)
                            m_div_e16_v = _dim_divisible_by(tp, m_bound, elems16_v)
                            n_div_bn_v = _dim_divisible_by(tp, n_bound, bn)
                            n_div_e16_v = _dim_divisible_by(tp, n_bound, elems16_v)

                            def _emit_view_stage_load(tile_k_e: KExpr, slot_e: KExpr) -> List[KStmt]:
                                k0_e = KBinOp("*", tile_k_e, KLit(bk, "i32"))
                                st_ld: List[KStmt] = []
                                # 1. Cooperative multi-stage `k_gather` (`sIdx_ka[slot]` / `sIdx_kb[slot]`) prefetch!
                                kg_slot_arg = slot_e if stages_c > 1 else None
                                if mc["a_kg"] is not None and a_kg_buf_nm is not None:
                                    kg_t, kg_bnd = mc["a_kg"]
                                    kg_bnd_k = _k_dim_kexpr(kg_bnd)
                                    st_ld.append(KLoop("_g_ki", KVar("tid"), KLit(bk, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("_g_kp", "i32", KBinOp("+", k0_e, KVar("_g_ki"))),
                                        KDeclScalar("_g_kraw", "i32", KSelect(KBinOp("<", KVar("_g_kp"), k_steps_v), KLoadGmem(kg_t, KVar("_g_kp"), dtype="i32"), KLit(0, "i32"))),
                                        KDeclScalar("_g_kcl", "i32", KSelect(KBinOp("<", KVar("_g_kraw"), KLit(0, "i32")), KLit(0, "i32"), KSelect(KBinOp(">=", KVar("_g_kraw"), kg_bnd_k), KBinOp("-", kg_bnd_k, KLit(1, "i32")), KVar("_g_kraw")))),
                                        KStoreSmem(a_kg_buf_nm, kg_slot_arg, KVar("_g_ki"), KVar("_g_kcl"), dtype="i32"),
                                    ]))
                                if mc["b_kg"] is not None and b_kg_buf_nm is not None and b_kg_buf_nm != a_kg_buf_nm:
                                    kg_tb, kg_bndb = mc["b_kg"]
                                    kg_bnd_kb = _k_dim_kexpr(kg_bndb)
                                    st_ld.append(KLoop("_g_ki", KVar("tid"), KLit(bk, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("_g_kp", "i32", KBinOp("+", k0_e, KVar("_g_ki"))),
                                        KDeclScalar("_g_kraw", "i32", KSelect(KBinOp("<", KVar("_g_kp"), k_steps_v), KLoadGmem(kg_tb, KVar("_g_kp"), dtype="i32"), KLit(0, "i32"))),
                                        KDeclScalar("_g_kcl", "i32", KSelect(KBinOp("<", KVar("_g_kraw"), KLit(0, "i32")), KLit(0, "i32"), KSelect(KBinOp(">=", KVar("_g_kraw"), kg_bnd_kb), KBinOp("-", kg_bnd_kb, KLit(1, "i32")), KVar("_g_kraw")))),
                                        KStoreSmem(b_kg_buf_nm, kg_slot_arg, KVar("_g_ki"), KVar("_g_kcl"), dtype="i32"),
                                    ]))
                                if a_kg_buf_nm is not None or b_kg_buf_nm is not None:
                                    st_ld.append(KCtaBarrier())

                                # 2A. Operand A: per-operand 128-bit cp.async when non-view, else global->reg->SMEM[slot]
                                if a_use_async_v:
                                    m_bnd_eff = KVar("_rag_m_stop") if ragged_info is not None else None
                                    st_ld.extend(_build_smem_tile_load_gpu(
                                        buf_name=sa_nm, slot_expr=slot_e,
                                        tensor_name=a_t, tensor_shape=a_shape, tensor_dtype=dt_a,
                                        pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bm, bk=bk, thr=thr,
                                        row_base_var="m_base", row_bound=m_bound, g_row_var="gm",
                                        k0_expr=k0_e, k_dim=ci.k_dim, swz=swz_a_spec, smem_dtype=smem_dt_a,
                                        use_native_smem=True, k_chunks=k_chunks, shift16_c=shift16_c,
                                        swz_mask=swz_mask_a, aligned_guard=f"al_a_{c.node_id}",
                                        use_fast_unpred=True, row_idx_var="r_i",
                                        trans_smem=a_trans_smem, r_chunks=a_rchunks, swz_mask_r=swz_mask_a,
                                        k_div_tile=False, k_div_elems16=k_div_e16_v,
                                        row_div_tile=m_div_bm_v, row_div_elems16=m_div_e16_v,
                                        col_pred_safe=True, coop_idx_var=coop_idx_var,
                                        row_bound_expr=m_bnd_eff,
                                        row_map_smem=("sIdx_m" if c.node_id in c_gather_map else None),
                                        k_dim_expr=k_steps_v,
                                    ))
                                else:
                                    a_view_val = _lower_contract_operand_at_k(
                                        mc["a_expr"], tp, {m_var: KVar("gm")}, KVar("gk"), fast_math,
                                        k_gather_smem=a_kg_buf_nm, k_gather_slot=kg_slot_arg, k_tile_local_k=KVar("k_i"),
                                        skip_block_scale=mc["tile_blk_scale"], skip_cast=True,
                                    )
                                    a_inb: KExpr = KBinOp("&&", KBinOp("<", KVar("gm"), KVar(m_bound)), KBinOp("<", KVar("gk"), k_steps_v))
                                    if km_pred is not None and not km_uses_n:
                                        km_a_k = _lower_k_mask_pred_at_k(km_pred, k_steps_v, tp, {m_var: KVar("gm")}, KVar("gk"), fast_math)
                                        a_inb = KBinOp("&&", a_inb, km_a_k)
                                    st_ld.append(KLoop(coop_idx_var, KVar("tid"), KLit(bm * bk, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("r_i", "i32", KBinOp("/", KVar(coop_idx_var), KLit(bk, "i32"))),
                                        KDeclScalar("k_i", "i32", KBinOp("-", KVar(coop_idx_var), KBinOp("*", KVar("r_i"), KLit(bk, "i32")))),
                                        KDeclScalar("gm", "i32", KLoadSmem("sIdx_m", None, KVar("r_i"), dtype="i32") if c.node_id in c_gather_map else KBinOp("+", KVar("m_base"), KVar("r_i"))),
                                        KDeclScalar("gk", "i32", KBinOp("+", k0_e, KVar("k_i"))),
                                        KStoreSmem(
                                            sa_nm, slot_e, KVar(coop_idx_var),
                                            KSelect(a_inb, a_view_val, zero_va),
                                            swizzle=swz_a_spec, coop_threads=thr, coop_elems=bm * bk, dtype=smem_dt_a,
                                        ),
                                    ]))

                                # 2B. Operand B: per-operand 128-bit cp.async when non-view, else global->reg->SMEM[slot]
                                if b_use_async_v:
                                    st_ld.extend(_build_smem_tile_load_gpu(
                                        buf_name=sb_nm, slot_expr=slot_e,
                                        tensor_name=b_t, tensor_shape=b_shape, tensor_dtype=dt_b,
                                        pref_k=b_pref_k, k_axis=b_k_ax, tile_rows=bn, bk=bk, thr=thr,
                                        row_base_var="n_base", row_bound=n_bound, g_row_var="gn",
                                        k0_expr=k0_e, k_dim=ci.k_dim, swz=swz_b_spec, smem_dtype=smem_dt_b_c,
                                        use_native_smem=True, k_chunks=k_chunks, shift16_c=shift16_c,
                                        swz_mask=swz_mask_b, aligned_guard=f"al_b_{c.node_id}",
                                        use_fast_unpred=True, row_idx_var="c_i",
                                        trans_smem=b_trans_smem, r_chunks=b_rchunks, swz_mask_r=swz_mask_b,
                                        k_div_tile=False, k_div_elems16=k_div_e16_v,
                                        row_div_tile=n_div_bn_v, row_div_elems16=n_div_e16_v,
                                        col_pred_safe=True, coop_idx_var=coop_idx_var,
                                        k_dim_expr=k_steps_v,
                                    ))
                                else:
                                    b_view_val = _lower_contract_operand_at_k(
                                        mc["b_expr"], tp, {n_var: KVar("gn")}, KVar("gk"), fast_math,
                                        k_gather_smem=b_kg_buf_nm, k_gather_slot=kg_slot_arg, k_tile_local_k=KVar("k_i"),
                                        skip_block_scale=mc["tile_blk_scale"], skip_cast=True,
                                    )
                                    b_inb: KExpr = KBinOp("&&", KBinOp("<", KVar("gn"), KVar(n_bound)), KBinOp("<", KVar("gk"), k_steps_v))
                                    if km_pred is not None and km_uses_n:
                                        km_b_k = _lower_k_mask_pred_at_k(km_pred, k_steps_v, tp, {n_var: KVar("gn")}, KVar("gk"), fast_math)
                                        b_inb = KBinOp("&&", b_inb, km_b_k)
                                    st_ld.append(KLoop(coop_idx_var, KVar("tid"), KLit(bn * bk, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("c_i", "i32", KBinOp("/", KVar(coop_idx_var), KLit(bk, "i32"))),
                                        KDeclScalar("k_i", "i32", KBinOp("-", KVar(coop_idx_var), KBinOp("*", KVar("c_i"), KLit(bk, "i32")))),
                                        KDeclScalar("gn", "i32", KBinOp("+", KVar("n_base"), KVar("c_i"))),
                                        KDeclScalar("gk", "i32", KBinOp("+", k0_e, KVar("k_i"))),
                                        KStoreSmem(
                                            sb_nm, slot_e, KVar(coop_idx_var),
                                            KSelect(b_inb, b_view_val, zero_vb),
                                            swizzle=swz_b_spec, coop_threads=thr, coop_elems=bn * bk, dtype=smem_dt_b_c,
                                        ),
                                    ]))
                                return st_ld

                            def _view_mma_stmt(slot_e: KExpr) -> KStmt:
                                return KTcMmaGrid(
                                    acc_array=mma_acc_name,
                                    smem_a=sa_nm,
                                    smem_b=sb_nm,
                                    dtype=dt_a,
                                    smem_dtype=smem_dt_a,
                                    bm=bm, bn=bn, bk=bk,
                                    wm_tiles=wm_tiles, wn_tiles=wn_tiles,
                                    warp_m_off=KBinOp("*", KVar("wm_id"), KLit(wm_dim, "i32")),
                                    warp_n_off=KBinOp("*", KVar("wn_id"), KLit(wn_dim, "i32")),
                                    slot_a=slot_e, slot_b=slot_e,
                                    mma_m=mma_m, mma_n=mma_n, mma_k=mma_k_c,
                                    swz_mask_a=swz_mask_a, swz_mask_b=swz_mask_b,
                                    use_ldmatrix=use_native_smem,
                                    frag_reuse=frag_reuse,
                                    unroll_k=unroll_c,
                                    warp_size=(64 if use_cdna_p3 else 32),
                                    warps_m=warps_m, warps_n=warps_n,
                                    trans_b=(b_trans_smem if b_use_async_v else False),
                                    trans_a=(a_trans_smem if a_use_async_v else False),
                                    dtype_b=(dt_b if dt_b != dt_a else None),
                                    use_cdna_mfma=use_cdna_p3,
                                )

                            if km_pred is not None:
                                # Item 2B: Pre-K-tile CTA-uniform ballot check -> skip global loads & mma.sync on inactive BK tiles!
                                # (stages_c == 1 here, supports Split-K via ks_beg_v!)
                                k0_v = KBinOp("*", KBinOp("+", ks_beg_v, KVar("_ks")), KLit(bk, "i32"))
                                tile_work_v: List[KStmt] = _emit_view_stage_load(KBinOp("+", ks_beg_v, KVar("_ks")), KLit(0, "i32"))
                                if uses_async_c:
                                    tile_work_v.append(KAsyncCommit())
                                    tile_work_v.append(KAsyncWait(0))
                                tile_work_v.append(KCtaBarrier())
                                if mc["tile_blk_scale"]:
                                    tile_work_v.extend(_emit_zero_tmp())
                                tile_work_v.append(_view_mma_stmt(KLit(0, "i32")))
                                if mc["tile_blk_scale"]:
                                    tile_work_v.extend(_emit_blk_scale_promote(k0_v))
                                tile_work_v.append(KCtaBarrier())
                                chk_stmts: List[KStmt] = [KDeclScalar("_kt_lane", "bool", KLit(False, "bool"))]
                                if not km_uses_m and not km_uses_n:
                                    chk_stmts.append(KLoop("_ki_chk", KVar("tid"), KLit(bk, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("_gk_chk", "i32", KBinOp("+", k0_v, KVar("_ki_chk"))),
                                        KIf(
                                            KBinOp("&&", KBinOp("<", KVar("_gk_chk"), k_steps_v), _lower_k_mask_pred_at_k(km_pred, k_steps_v, tp, {}, KVar("_gk_chk"), fast_math)),
                                            uniformity="laneVarying",
                                            then_body=[KAssign(KVar("_kt_lane"), KLit(True, "bool"))],
                                        ),
                                    ]))
                                else:
                                    chk_rows = bm if km_uses_m else bn
                                    chk_base = "m_base" if km_uses_m else "n_base"
                                    chk_bnd = m_bound if km_uses_m else n_bound
                                    chk_var = m_var if km_uses_m else n_var
                                    chk_stmts.append(KLoop("_rk_chk", KVar("tid"), KLit(chk_rows * bk, "i32"), KLit(thr, "i32"), [
                                        KDeclScalar("_r_chk", "i32", KBinOp("/", KVar("_rk_chk"), KLit(bk, "i32"))),
                                        KDeclScalar("_k_chk", "i32", KBinOp("-", KVar("_rk_chk"), KBinOp("*", KVar("_r_chk"), KLit(bk, "i32")))),
                                        KDeclScalar("_gr_chk", "i32", KBinOp("+", KVar(chk_base), KVar("_r_chk"))),
                                        KDeclScalar("_gk_chk", "i32", KBinOp("+", k0_v, KVar("_k_chk"))),
                                        KIf(
                                            KBinOp("&&", KBinOp("&&", KBinOp("<", KVar("_gr_chk"), KVar(chk_bnd)), KBinOp("<", KVar("_gk_chk"), k_steps_v)), _lower_k_mask_pred_at_k(km_pred, k_steps_v, tp, {chk_var: KVar("_gr_chk")}, KVar("_gk_chk"), fast_math)),
                                            uniformity="laneVarying",
                                            then_body=[KAssign(KVar("_kt_lane"), KLit(True, "bool"))],
                                        ),
                                    ]))
                                chk_stmts.append(KCtaAny("_kt_active", KVar("_kt_lane")))
                                chk_stmts.append(KIf(KVar("_kt_active"), uniformity="ctaUniform", then_body=tile_work_v))
                                k_exec_stmts.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c.node_id}"), KLit(1, "i32"), chk_stmts, dot_k_chunk=bk))
                            elif stages_c == 1:
                                v_body_1: List[KStmt] = _emit_view_stage_load(KBinOp("+", ks_beg_v, KVar("_ks")), KLit(0, "i32"))
                                if uses_async_c:
                                    v_body_1.append(KAsyncCommit())
                                    v_body_1.append(KAsyncWait(0))
                                v_body_1.append(KCtaBarrier())
                                if mc["tile_blk_scale"]:
                                    v_body_1.extend(_emit_zero_tmp())
                                v_body_1.append(_view_mma_stmt(KLit(0, "i32")))
                                if mc["tile_blk_scale"]:
                                    v_body_1.extend(_emit_blk_scale_promote(KBinOp("*", KBinOp("+", ks_beg_v, KVar("_ks")), KLit(bk, "i32"))))
                                v_body_1.append(KCtaBarrier())
                                k_exec_stmts.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c.node_id}"), KLit(1, "i32"), v_body_1, dot_k_chunk=bk))
                            else:
                                v_pipe: List[KStmt] = []
                                for ps in range(stages_c - 1):
                                    v_pipe.append(KIf(
                                        KBinOp("<", KLit(ps, "i32"), KVar(f"nk_cnt_{c.node_id}")),
                                        uniformity="ctaUniform",
                                        then_body=_emit_view_stage_load(KBinOp("+", ks_beg_v, KLit(ps, "i32")), KLit(ps, "i32")),
                                    ))
                                    if uses_async_c:
                                        v_pipe.append(KAsyncCommit())
                                v_ks_b: List[KStmt] = [
                                    KDeclScalar("_nxt", "i32", KBinOp("+", KVar("_ks"), KLit(stages_c - 1, "i32"))),
                                    KIf(
                                        KBinOp("<", KVar("_nxt"), KVar(f"nk_cnt_{c.node_id}")),
                                        uniformity="ctaUniform",
                                        then_body=_emit_view_stage_load(KBinOp("+", ks_beg_v, KVar("_nxt")), _slot_mod_c(KVar("_nxt"))),
                                    ),
                                ]
                                if uses_async_c:
                                    v_ks_b.append(KAsyncCommit())
                                    v_ks_b.append(KAsyncWait(stages_c - 1))
                                v_ks_b.append(KCtaBarrier())
                                if mc["tile_blk_scale"]:
                                    v_ks_b.extend(_emit_zero_tmp())
                                v_ks_b.append(_view_mma_stmt(_slot_mod_c(KVar("_ks"))))
                                if mc["tile_blk_scale"]:
                                    v_ks_b.extend(_emit_blk_scale_promote(KBinOp("*", KBinOp("+", ks_beg_v, KVar("_ks")), KLit(bk, "i32"))))
                                v_ks_b.append(KCtaBarrier())
                                v_pipe.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c.node_id}"), KLit(1, "i32"), v_ks_b, dot_k_chunk=bk))
                                if uses_async_c:
                                    v_pipe.append(KAsyncWait(0))
                                k_exec_stmts.append(KIf(KBinOp(">", KVar(f"nk_cnt_{c.node_id}"), KLit(0, "i32")), uniformity="ctaUniform", then_body=v_pipe))
                        else:
                            # Standard high-performance dense TC-MMA path (supports mixed-dtype & mixed-K contracts!)
                            uses_async_c = use_native_smem and (a_k_ax == len(a_shape) - 1 or a_trans_smem or b_k_ax == len(b_shape) - 1 or b_trans_smem)
                            elems16_c = 1 << shift16_c
                            k_div_tile_c = _dim_divisible_by(tp, ci.k_dim, bk) and _dim_divisible_by(tp, ci.k_dim, elems16_c)
                            k_div_e16_c = _dim_divisible_by(tp, ci.k_dim, elems16_c)
                            m_div_bm_c = _dim_divisible_by(tp, m_bound, bm)
                            m_div_e16_c = _dim_divisible_by(tp, m_bound, elems16_c)
                            n_div_bn_c = _dim_divisible_by(tp, n_bound, bn)
                            n_div_e16_c = _dim_divisible_by(tp, n_bound, elems16_c)

                            k_exec_stmts.append(KDeclScalar(
                                f"nk_tot_{c.node_id}", "i32",
                                KBinOp("/", KBinOp("+", _k_dim_kexpr(ci.k_dim), KLit(bk - 1, "i32")), KLit(bk, "i32")),
                            ))
                            if split_k > 1:
                                k_exec_stmts.append(KDeclScalar(
                                    f"nk_per_{c.node_id}", "i32",
                                    KBinOp("/", KBinOp("+", KVar(f"nk_tot_{c.node_id}"), KLit(split_k - 1, "i32")), KLit(split_k, "i32")),
                                ))
                                k_exec_stmts.append(KDeclScalar(f"ks_beg_{c.node_id}", "i32", KBinOp("*", KVar("_sk_id"), KVar(f"nk_per_{c.node_id}"))))
                                k_exec_stmts.append(KDeclScalar(
                                    f"ks_end_{c.node_id}", "i32",
                                    KSelect(
                                        KBinOp("<", KBinOp("+", KVar(f"ks_beg_{c.node_id}"), KVar(f"nk_per_{c.node_id}")), KVar(f"nk_tot_{c.node_id}")),
                                        KBinOp("+", KVar(f"ks_beg_{c.node_id}"), KVar(f"nk_per_{c.node_id}")),
                                        KVar(f"nk_tot_{c.node_id}"),
                                    ),
                                ))
                                k_exec_stmts.append(KDeclScalar(
                                    f"nk_cnt_{c.node_id}", "i32",
                                    KSelect(
                                        KBinOp("<", KVar(f"ks_beg_{c.node_id}"), KVar(f"ks_end_{c.node_id}")),
                                        KBinOp("-", KVar(f"ks_end_{c.node_id}"), KVar(f"ks_beg_{c.node_id}")),
                                        KLit(0, "i32"),
                                    ),
                                ))
                                ks_beg_expr: KExpr = KVar(f"ks_beg_{c.node_id}")
                            else:
                                k_exec_stmts.append(KDeclScalar(f"nk_cnt_{c.node_id}", "i32", KVar(f"nk_tot_{c.node_id}")))
                                ks_beg_expr = KLit(0, "i32")

                            def _emit_stage_load(tile_k_expr: KExpr, slot_e: KExpr) -> List[KStmt]:
                                k0_e = KBinOp("*", tile_k_expr, KLit(bk, "i32"))
                                m_bnd_eff = KVar("_rag_m_stop") if ragged_info is not None else None
                                return (
                                    _build_smem_tile_load_gpu(
                                        buf_name=sa_nm, slot_expr=slot_e,
                                        tensor_name=a_t, tensor_shape=a_shape, tensor_dtype=dt_a,
                                        pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bm, bk=bk, thr=thr,
                                        row_base_var="m_base", row_bound=m_bound, g_row_var="gm",
                                        k0_expr=k0_e, k_dim=ci.k_dim, swz=swz_a_spec, smem_dtype=smem_dt_a,
                                        use_native_smem=use_native_smem, k_chunks=k_chunks, shift16_c=shift16_c,
                                        swz_mask=swz_mask_a, aligned_guard=f"al_a_{c.node_id}",
                                        use_fast_unpred=True, row_idx_var="r_i",
                                        trans_smem=a_trans_smem, r_chunks=a_rchunks, swz_mask_r=swz_mask_a,
                                        k_div_tile=k_div_tile_c, k_div_elems16=k_div_e16_c,
                                        row_div_tile=m_div_bm_c, row_div_elems16=m_div_e16_c,
                                        col_pred_safe=True,
                                        coop_idx_var=coop_idx_var,
                                        row_bound_expr=m_bnd_eff,
                                        row_map_smem=("sIdx_m" if c.node_id in c_gather_map else None),
                                    )
                                    + _build_smem_tile_load_gpu(
                                        buf_name=sb_nm, slot_expr=slot_e,
                                        tensor_name=b_t, tensor_shape=b_shape, tensor_dtype=dt_b,
                                        pref_k=b_pref_k, k_axis=b_k_ax, tile_rows=bn, bk=bk, thr=thr,
                                        row_base_var="n_base", row_bound=n_bound, g_row_var="gn",
                                        k0_expr=k0_e, k_dim=ci.k_dim, swz=swz_b_spec, smem_dtype=smem_dt_b_c,
                                        use_native_smem=use_native_smem, k_chunks=k_chunks, shift16_c=shift16_c,
                                        swz_mask=swz_mask_b, aligned_guard=f"al_b_{c.node_id}",
                                        use_fast_unpred=True, row_idx_var="c_i",
                                        trans_smem=b_trans_smem, r_chunks=b_rchunks, swz_mask_r=swz_mask_b,
                                        k_div_tile=k_div_tile_c, k_div_elems16=k_div_e16_c,
                                        row_div_tile=n_div_bn_c, row_div_elems16=n_div_e16_c,
                                        col_pred_safe=True,
                                        coop_idx_var=coop_idx_var,
                                    )
                                )

                            def _mma_stmt(slot_e: KExpr) -> KStmt:
                                return KTcMmaGrid(
                                    acc_array=mma_acc_name,
                                    smem_a=sa_nm,
                                    smem_b=sb_nm,
                                    dtype=dt_a,
                                    smem_dtype=smem_dt_a,
                                    bm=bm, bn=bn, bk=bk,
                                    wm_tiles=wm_tiles, wn_tiles=wn_tiles,
                                    warp_m_off=KBinOp("*", KVar("wm_id"), KLit(wm_dim, "i32")),
                                    warp_n_off=KBinOp("*", KVar("wn_id"), KLit(wn_dim, "i32")),
                                    slot_a=slot_e, slot_b=slot_e,
                                    mma_m=mma_m, mma_n=mma_n, mma_k=mma_k_c,
                                    swz_mask_a=swz_mask_a, swz_mask_b=swz_mask_b,
                                    use_ldmatrix=use_native_smem,
                                    frag_reuse=frag_reuse,
                                    unroll_k=unroll_c,
                                    warp_size=(64 if use_cdna_p3 else 32),
                                    warps_m=warps_m,
                                    warps_n=warps_n,
                                    trans_b=b_trans_smem,
                                    trans_a=a_trans_smem,
                                    dtype_b=(dt_b if dt_b != dt_a else None),
                                    use_cdna_mfma=use_cdna_p3,
                                    use_ldmatrix_x4_pingpong=(
                                        (target == "cuda")
                                        and use_native_smem
                                        and (wm_tiles == 1 or wn_tiles >= 8)
                                        and wn_tiles >= 2
                                        and (wn_tiles % 2 == 0)
                                        and mma_k_c == 16
                                        and dt_a in ("bf16", "f16")
                                    ),
                                )

                            if stages_c == 1:
                                k_body_1: List[KStmt] = []
                                k_body_1.extend(_emit_stage_load(KBinOp("+", ks_beg_expr, KVar("_ks")), KLit(0, "i32")))
                                if uses_async_c:
                                    k_body_1.append(KAsyncCommit())
                                    k_body_1.append(KAsyncWait(0))
                                k_body_1.append(KCtaBarrier())
                                if mc["tile_blk_scale"]:
                                    k_body_1.extend(_emit_zero_tmp())
                                k_body_1.append(_mma_stmt(KLit(0, "i32")))
                                if mc["tile_blk_scale"]:
                                    k_body_1.extend(_emit_blk_scale_promote(KBinOp("*", KBinOp("+", ks_beg_expr, KVar("_ks")), KLit(bk, "i32"))))
                                k_body_1.append(KCtaBarrier())
                                k_exec_stmts.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c.node_id}"), KLit(1, "i32"), k_body_1, dot_k_chunk=bk))
                            else:
                                pipe_stmts: List[KStmt] = []
                                for ps in range(stages_c - 1):
                                    pipe_stmts.append(KIf(
                                        KBinOp("<", KLit(ps, "i32"), KVar(f"nk_cnt_{c.node_id}")),
                                        uniformity="ctaUniform",
                                        then_body=_emit_stage_load(KBinOp("+", ks_beg_expr, KLit(ps, "i32")), KLit(ps, "i32")),
                                    ))
                                    if uses_async_c:
                                        pipe_stmts.append(KAsyncCommit())
                                ks_loop_body: List[KStmt] = [
                                    KDeclScalar("_nxt", "i32", KBinOp("+", KVar("_ks"), KLit(stages_c - 1, "i32"))),
                                    KIf(
                                        KBinOp("<", KVar("_nxt"), KVar(f"nk_cnt_{c.node_id}")),
                                        uniformity="ctaUniform",
                                        then_body=_emit_stage_load(KBinOp("+", ks_beg_expr, KVar("_nxt")), _slot_mod(KVar("_nxt"))),
                                    ),
                                ]
                                if uses_async_c:
                                    ks_loop_body.append(KAsyncCommit())
                                    ks_loop_body.append(KAsyncWait(stages_c - 1))
                                ks_loop_body.append(KCtaBarrier())
                                if mc["tile_blk_scale"]:
                                    ks_loop_body.extend(_emit_zero_tmp())
                                ks_loop_body.append(_mma_stmt(_slot_mod(KVar("_ks"))))
                                if mc["tile_blk_scale"]:
                                    ks_loop_body.extend(_emit_blk_scale_promote(KBinOp("*", KBinOp("+", ks_beg_expr, KVar("_ks")), KLit(bk, "i32"))))
                                ks_loop_body.append(KCtaBarrier())
                                pipe_stmts.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_cnt_{c.node_id}"), KLit(1, "i32"), ks_loop_body, dot_k_chunk=bk))
                                if uses_async_c:
                                    pipe_stmts.append(KAsyncWait(0))
                                k_exec_stmts.append(KIf(KBinOp(">", KVar(f"nk_cnt_{c.node_id}"), KLit(0, "i32")), uniformity="ctaUniform", then_body=pipe_stmts))

                        # Strict barrier separation between sequential contracts reusing dynamic SMEM!
                        if (use_seq_smem_reuse or use_mixed_seq_smem_alias) and (c_seq_i + 1 < len(c_grid_specs)):
                            if uses_async_c:
                                k_exec_stmts.append(KAsyncWait(0))
                            k_exec_stmts.append(KCtaBarrier())

                    # Item 2A: Hoist `IfStmt` above TC-MMA K-loops when entire BM x BN CTA tile is provably inactive!
                    if hoisted_if_plan is not None and split_k == 1:
                        if hoisted_if_plan.mode == "affine":
                            m_hi_e = KSelect(
                                KBinOp("<", KBinOp("+", KVar("m_base"), KLit(bm - 1, "i32")), KBinOp("-", KVar(m_bound), KLit(1, "i32"))),
                                KBinOp("+", KVar("m_base"), KLit(bm - 1, "i32")),
                                KBinOp("-", KVar(m_bound), KLit(1, "i32")),
                            )
                            n_hi_e = KSelect(
                                KBinOp("<", KBinOp("+", KVar("n_base"), KLit(bn - 1, "i32")), KBinOp("-", KVar(n_bound), KLit(1, "i32"))),
                                KBinOp("+", KVar("n_base"), KLit(bn - 1, "i32")),
                                KBinOp("-", KVar(n_bound), KLit(1, "i32")),
                            )
                            tstmts.append(KDeclScalar("_m_tile_hi", "i32", m_hi_e))
                            tstmts.append(KDeclScalar("_n_tile_hi", "i32", n_hi_e))
                            act_k = hoisted_if_plan.build_cta_active_kexpr(KVar("m_base"), KVar("_m_tile_hi"), KVar("n_base"), KVar("_n_tile_hi"))
                            assert act_k is not None
                            tstmts.append(KDeclScalar("_cta_tile_active", "bool", act_k))
                        else:
                            tstmts.append(KDeclScalar("_lane_tile_act", "bool", KLit(False, "bool")))
                            tstmts.append(KLoop("_tact_i", KVar("tid"), KLit(bm * bn, "i32"), KLit(thr, "i32"), [
                                KDeclScalar("_tact_r", "i32", KBinOp("/", KVar("_tact_i"), KLit(bn, "i32"))),
                                KDeclScalar("_tact_c", "i32", KBinOp("-", KVar("_tact_i"), KBinOp("*", KVar("_tact_r"), KLit(bn, "i32")))),
                                KDeclScalar("_tact_gm", "i32", KBinOp("+", KVar("m_base"), KVar("_tact_r"))),
                                KDeclScalar("_tact_gn", "i32", KBinOp("+", KVar("n_base"), KVar("_tact_c"))),
                                KIf(
                                    KBinOp(
                                        "&&",
                                        KBinOp("&&", KBinOp("<", KVar("_tact_gm"), KVar(m_bound)), KBinOp("<", KVar("_tact_gn"), KVar(n_bound))),
                                        _lower_expr(hoisted_if_plan.cond_expr, tp, {m_var: KVar("_tact_gm"), n_var: KVar("_tact_gn")}, {}, fast_math),
                                    ),
                                    uniformity="laneVarying",
                                    then_body=[KAssign(KVar("_lane_tile_act"), KLit(True, "bool"))],
                                ),
                            ]))
                            tstmts.append(KCtaAny("_cta_tile_active", KVar("_lane_tile_act")))
                        tstmts.append(KIf(KVar("_cta_tile_active"), uniformity="ctaUniform", then_body=k_exec_stmts))
                    else:
                        tstmts.extend(k_exec_stmts)

                if can_smem_vec_epi:
                    # Ensure all warps have finished reading sA/sB and drained cp.async before reusing offset-0 SMEM for sEpi!
                    tstmts.append(KCtaBarrier())

                # Multi-warp fragment epilogue over (_tm, _tn) in [0..wm_tiles) x [0..wn_tiles)
                frag_coords = [
                    (KVar("mg"), KBinOp("*", KVar("mt"), KLit(2, "i32"))),
                    (KVar("mg"), KBinOp("+", KBinOp("*", KVar("mt"), KLit(2, "i32")), KLit(1, "i32"))),
                    (KBinOp("+", KVar("mg"), KLit(8, "i32")), KBinOp("*", KVar("mt"), KLit(2, "i32"))),
                    (KBinOp("+", KVar("mg"), KLit(8, "i32")), KBinOp("+", KBinOp("*", KVar("mt"), KLit(2, "i32")), KLit(1, "i32"))),
                ]
                tn_body: List[KStmt] = []
                if use_splitk_ws:
                    # Deterministic Split-K Phase 1: write raw FP32 partial contraction sums into __bean_sk_ws (ZERO atomics!)
                    c0_ws = contracts[0]
                    ws_slice_stride = KBinOp("*", batch_prod_k, KBinOp("*", KVar(m_bound), KVar(n_bound)))
                    ws_base_sk = KBinOp(
                        "+",
                        KBinOp("*", KVar("_sk_id"), ws_slice_stride),
                        KBinOp("*", batch_lin_k, KBinOp("*", KVar(m_bound), KVar(n_bound))),
                    )
                    for slot_i, (dm_e, dn_e) in enumerate(frag_coords):
                        lm_e = KBinOp("+", KBinOp("*", KVar("wm_id"), KLit(wm_dim, "i32")), KBinOp("+", KBinOp("*", KVar("_tm"), KLit(mma_m, "i32")), dm_e))
                        ln_e = KBinOp("+", KBinOp("*", KVar("wn_id"), KLit(wn_dim, "i32")), KBinOp("+", KBinOp("*", KVar("_tn"), KLit(mma_n, "i32")), dn_e))
                        gm_e = KBinOp("+", KVar("m_base"), lm_e)
                        gn_e = KBinOp("+", KVar("n_base"), ln_e)
                        ws_off = KBinOp("+", ws_base_sk, KBinOp("+", KBinOp("*", KVar(f"gm_s{slot_i}"), KVar(n_bound)), KVar(f"gn_s{slot_i}")))
                        tn_body.extend([
                            KDeclScalar(f"gm_s{slot_i}", "i32", gm_e),
                            KDeclScalar(f"gn_s{slot_i}", "i32", gn_e),
                            KIf(
                                KBinOp("&&", KBinOp("<", KVar(f"gm_s{slot_i}"), KVar(m_bound)), KBinOp("<", KVar(f"gn_s{slot_i}"), KVar(n_bound))),
                                uniformity="laneVarying",
                                then_body=[
                                    KStoreGmem(
                                        tensor="__bean_sk_ws",
                                        offset_u64=ws_off,
                                        val=KArrayRef(f"acc_{c0_ws.node_id}", [KVar("_tm"), KVar("_tn"), KLit(slot_i, "i32")]),
                                        dtype="f32", is_atomic=False,
                                        ownership=OutputOwnership("tc_mma_grid_splitk_ws", thr, wm_tiles * wn_tiles * 4, bm, bn, False),
                                    ),
                                ],
                            ),
                        ])
                elif can_reg_pack_epi:
                    # Register-Fused Epilogue (`reg_pack`): evaluate arbitrary epilogue (bias, residual, SiLU, GELU,
                    # activation grads, multi-output) directly on MMA accumulator registers and emit packed 32-bit
                    # bf16x2/f16x2 stores for consecutive pairs (slot 0,1) and (slot 2,3) — ZERO sEpi SMEM!
                    for pair_i, (s0_idx, s1_idx) in enumerate(((0, 1), (2, 3))):
                        dm_e, dn0_e = frag_coords[s0_idx]
                        lm_e = KBinOp("+", KBinOp("*", KVar("wm_id"), KLit(wm_dim, "i32")), KBinOp("+", KBinOp("*", KVar("_tm"), KLit(mma_m, "i32")), dm_e))
                        ln0_e = KBinOp("+", KBinOp("*", KVar("wn_id"), KLit(wn_dim, "i32")), KBinOp("+", KBinOp("*", KVar("_tn"), KLit(mma_n, "i32")), dn0_e))
                        gm_nm, gn0_nm, gn1_nm = f"gm_p{pair_i}", f"gn0_p{pair_i}", f"gn1_p{pair_i}"
                        tn_body.extend([
                            KDeclScalar(gm_nm, "i32", KBinOp("+", KVar("m_base"), lm_e)),
                            KDeclScalar(gn0_nm, "i32", KBinOp("+", KVar("n_base"), ln0_e)),
                            KDeclScalar(gn1_nm, "i32", KBinOp("+", KVar(gn0_nm), KLit(1, "i32"))),
                        ])
                        vmap0: Dict[str, KExpr] = {m_var: KVar(gm_nm), n_var: KVar(gn0_nm)}
                        vmap1: Dict[str, KExpr] = {m_var: KVar(gm_nm), n_var: KVar(gn1_nm)}
                        cmap0 = {c.node_id: KArrayRef(f"acc_{c.node_id}", [KVar("_tm"), KVar("_tn"), KLit(s0_idx, "i32")]) for c in contracts}
                        cmap1 = {c.node_id: KArrayRef(f"acc_{c.node_id}", [KVar("_tm"), KVar("_tn"), KLit(s1_idx, "i32")]) for c in contracts}
                        pair_fast_b: List[KStmt] = []
                        pair_s0_b: List[KStmt] = []
                        pair_s1_b: List[KStmt] = []
                        st_counter = 0
                        for st in p1.body:
                            if st in hoisted_batch_lets:
                                continue
                            if isinstance(st, LetStmt):
                                v0 = f"{st.targets[0]}_p{pair_i}_0"
                                v1 = f"{st.targets[0]}_p{pair_i}_1"
                                dt_l = _infer_ml_scalar_dtype(st.rhs, tp)
                                e0 = _lower_expr(st.rhs, tp, vmap0, cmap0, fast_math)
                                e1 = _lower_expr(st.rhs, tp, vmap1, cmap1, fast_math)
                                pair_fast_b.append(KDeclScalar(v0, dt_l, e0))
                                pair_fast_b.append(KDeclScalar(v1, dt_l, e1))
                                pair_s0_b.append(KDeclScalar(v0, dt_l, e0))
                                pair_s1_b.append(KDeclScalar(v1, dt_l, e1))
                                vmap0[st.targets[0]] = KVar(v0)
                                vmap1[st.targets[0]] = KVar(v1)
                            elif isinstance(st, StoreStmt):
                                op = tp.output_map[st.target]
                                val0 = _lower_expr(st.rhs, tp, vmap0, cmap0, fast_math)
                                val1 = _lower_expr(st.rhs, tp, vmap1, cmap1, fast_math)
                                pref0 = [_lower_index_expr(ix, tp, vmap0, cmap0, fast_math) for ix in st.indices[:-1]]
                                row_base_u64 = _u64_offset(op.shape, pref0 + [KLit(0, "i32")])
                                pair_fast_b.append(KVecStorePack(
                                    tensor=st.target,
                                    base_offset_u64=row_base_u64,
                                    vec_idx=KBinOp(">>", KVar(gn0_nm), KLit(1, "i32")),
                                    vec_width=2,
                                    vals=[val0, val1],
                                    aligned_guard=f"al_rp_{st_counter}",
                                    ownership=OutputOwnership("tc_mma_grid_regpack", thr, wm_tiles * wn_tiles * 4, bm, bn, False),
                                    dtype=op.dtype,
                                ))
                                kidxs0 = [_lower_index_expr(ix, tp, vmap0, cmap0, fast_math) for ix in st.indices]
                                kidxs1 = [_lower_index_expr(ix, tp, vmap1, cmap1, fast_math) for ix in st.indices]
                                pair_s0_b.append(KStoreGmem(
                                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs0),
                                    val=val0, dtype=op.dtype, is_atomic=False,
                                    ownership=OutputOwnership("tc_mma_grid", thr, wm_tiles * wn_tiles * 4, bm, bn, False),
                                ))
                                pair_s1_b.append(KStoreGmem(
                                    tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs1),
                                    val=val1, dtype=op.dtype, is_atomic=False,
                                    ownership=OutputOwnership("tc_mma_grid", thr, wm_tiles * wn_tiles * 4, bm, bn, False),
                                ))
                                st_counter += 1
                        all_al_rp: KExpr = KVar("al_rp_0")
                        for si_al in range(1, len(p1_stores)):
                            all_al_rp = KBinOp("&&", all_al_rp, KVar(f"al_rp_{si_al}"))
                        tn_body.append(KIf(
                            KBinOp("<", KVar(gm_nm), KVar(m_bound)),
                            uniformity="laneVarying",
                            then_body=[
                                KIf(
                                    KBinOp("&&", all_al_rp, KBinOp("<", KVar(gn1_nm), KVar(n_bound))),
                                    uniformity="laneVarying",
                                    then_body=pair_fast_b,
                                    else_body=[
                                        KIf(KBinOp("<", KVar(gn0_nm), KVar(n_bound)), uniformity="laneVarying", then_body=pair_s0_b),
                                        KIf(KBinOp("<", KVar(gn1_nm), KVar(n_bound)), uniformity="laneVarying", then_body=pair_s1_b),
                                    ],
                                ),
                            ],
                        ))
                else:
                    skip_hbl_ids = {id(s) for s in hoisted_batch_lets}
                    m_epi_bnd: KExpr = KVar("_rag_m_stop") if ragged_info is not None else KVar(m_bound)
                    for slot_i, (dm_e, dn_e) in enumerate(frag_coords):
                        lm_e = KBinOp("+", KBinOp("*", KVar("wm_id"), KLit(wm_dim, "i32")), KBinOp("+", KBinOp("*", KVar("_tm"), KLit(mma_m, "i32")), dm_e))
                        ln_e = KBinOp("+", KBinOp("*", KVar("wn_id"), KLit(wn_dim, "i32")), KBinOp("+", KBinOp("*", KVar("_tn"), KLit(mma_n, "i32")), dn_e))
                        gm_e = KBinOp("+", KVar("m_base"), KVar(f"lm_s{slot_i}"))
                        gn_e = KBinOp("+", KVar("n_base"), KVar(f"ln_s{slot_i}"))
                        vmap_s = {m_var: KVar(f"gm_s{slot_i}"), n_var: KVar(f"gn_s{slot_i}")}
                        cmap_s = {c.node_id: KArrayRef(f"acc_{c.node_id}", [KVar("_tm"), KVar("_tn"), KLit(slot_i, "i32")]) for c in contracts}
                        epi_s: List[KStmt] = [
                            KDeclScalar(f"lm_s{slot_i}", "i32", lm_e),
                            KDeclScalar(f"ln_s{slot_i}", "i32", ln_e),
                            KDeclScalar(f"gm_s{slot_i}", "i32", gm_e),
                            KDeclScalar(f"gn_s{slot_i}", "i32", gn_e),
                        ]
                        inner_s = _emit_epilogue_stmts_rec(
                            p1.body, vmap_s, cmap_s, f"_s{slot_i}",
                            lambda is_at: OutputOwnership("tc_mma_grid", thr, wm_tiles * wn_tiles * 4, bm, bn, is_at),
                            skip_stmts=skip_hbl_ids,
                            smem_epi_coords=(f"lm_s{slot_i}", f"ln_s{slot_i}", bn) if can_smem_vec_epi else None,
                            is_atomic_override=(split_k > 1),
                        )
                        epi_s.append(KIf(
                            KBinOp("&&", KBinOp("<", KVar(f"gm_s{slot_i}"), m_epi_bnd), KBinOp("<", KVar(f"gn_s{slot_i}"), KVar(n_bound))),
                            uniformity="laneVarying", then_body=inner_s,
                        ))
                        tn_body.extend(epi_s)

                tstmts.append(KLoop("_tm", KLit(0, "i32"), KLit(wm_tiles, "i32"), KLit(1, "i32"), [
                    KLoop("_tn", KLit(0, "i32"), KLit(wn_tiles, "i32"), KLit(1, "i32"), tn_body, unroll=wn_tiles),
                ], unroll=wm_tiles))

                if can_smem_vec_epi:
                    epi_st = p1_stores[0]
                    epi_t = epi_st.target
                    epi_op = tp.output_map[epi_t]
                    epi_vw = 8 if epi_out_dt in ("bf16", "f16") else 4
                    epi_shift = 3 if epi_vw == 8 else 2
                    cols_v = bn // epi_vw
                    epi_batch_off: Optional[KExpr] = None
                    if bpars:
                        epi_b_kidxs = [_lower_index_expr(ix, tp, {}, {}, fast_math) for ix in epi_st.indices[:-2]]
                        epi_batch_off = _u64_offset(epi_op.shape, epi_b_kidxs + [KLit(0, "i32"), KLit(0, "i32")])
                    tstmts.append(KCtaBarrier())
                    vec_store_vals = [
                        KLoadSmem(
                            "sEpi", None,
                            KBinOp("+", KBinOp("*", KVar("_er"), KLit(bn, "i32")), KBinOp("+", KBinOp("<<", KVar("_ecv"), KLit(epi_shift, "i32")), KLit(l_i, "i32"))),
                            dtype=epi_out_dt,
                        )
                        for l_i in range(epi_vw)
                    ]
                    vec_row_off = KBinOp("+", KBinOp("*", KVar("(u64)_egm"), KVar(f"(u64){n_bound}")), KVar("(u64)n_base"))
                    if epi_batch_off is not None:
                        vec_row_off = KBinOp("+", epi_batch_off, vec_row_off)
                    vec_epi_loop = KLoop("_eidx", KVar("tid"), KLit(bm * cols_v, "i32"), KLit(thr, "i32"), [
                        KDeclScalar("_er", "i32", KBinOp("/", KVar("_eidx"), KLit(cols_v, "i32"))),
                        KDeclScalar("_ecv", "i32", KBinOp("-", KVar("_eidx"), KBinOp("*", KVar("_er"), KLit(cols_v, "i32")))),
                        KDeclScalar("_egm", "i32", KBinOp("+", KVar("m_base"), KVar("_er"))),
                        KIf(KBinOp("<", KVar("_egm"), KVar(m_bound)), uniformity="laneVarying", then_body=[
                            KVecStorePack(
                                tensor=epi_t,
                                base_offset_u64=vec_row_off,
                                vec_idx=KVar("_ecv"),
                                vec_width=epi_vw,
                                vals=vec_store_vals,
                                aligned_guard="al_epi",
                                ownership=OutputOwnership("tc_mma_grid_vec", thr, (bm * bn) // thr, bm, bn, False),
                                dtype=epi_out_dt,
                            ),
                        ]),
                    ])
                    sc_off = KBinOp("+", KBinOp("*", KVar("(u64)_egm"), KVar(f"(u64){n_bound}")), KVar("(u64)_egn"))
                    if epi_batch_off is not None:
                        sc_off = KBinOp("+", epi_batch_off, sc_off)
                    scalar_epi_loop = KLoop("_eidx", KVar("tid"), KLit(bm * bn, "i32"), KLit(thr, "i32"), [
                        KDeclScalar("_er", "i32", KBinOp("/", KVar("_eidx"), KLit(bn, "i32"))),
                        KDeclScalar("_ec", "i32", KBinOp("-", KVar("_eidx"), KBinOp("*", KVar("_er"), KLit(bn, "i32")))),
                        KDeclScalar("_egm", "i32", KBinOp("+", KVar("m_base"), KVar("_er"))),
                        KDeclScalar("_egn", "i32", KBinOp("+", KVar("n_base"), KVar("_ec"))),
                        KIf(
                            KBinOp("&&", KBinOp("<", KVar("_egm"), KVar(m_bound)), KBinOp("<", KVar("_egn"), KVar(n_bound))),
                            uniformity="laneVarying",
                            then_body=[
                                KStoreGmem(
                                    tensor=epi_t,
                                    offset_u64=sc_off,
                                    val=KLoadSmem("sEpi", None, KVar("_eidx"), dtype=epi_out_dt),
                                    dtype=epi_out_dt, is_atomic=False,
                                    ownership=OutputOwnership("tc_mma_grid_scalar", thr, (bm * bn) // thr, bm, bn, False),
                                ),
                            ],
                        ),
                    ])
                    tstmts.append(KIf(
                        KBinOp("&&", KVar("al_epi"), KBinOp("<=", KBinOp("+", KVar("n_base"), KLit(bn, "i32")), KVar(n_bound))),
                        uniformity="ctaUniform",
                        then_body=[vec_epi_loop],
                        else_body=[scalar_epi_loop],
                    ))

                if cta_order == "persistent" and (can_smem_vec_epi or stages > 1):
                    tstmts.append(KCtaBarrier())

                return tstmts

            if ragged_info is not None:
                body.append(KDeclScalar("n_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bn, "i32"))))
                body.append(KEarlyReturn(
                    KBinOp(">=", KVar("n_base"), KVar(n_bound)),
                    uniformity="ctaUniform",
                ))
                body.extend(_build_tile_exec())
                grid_xy = (f"({n_bound} + {bn - 1}) / {bn}", f"({m_bound} + {bm - 1}) / {bm} + {rag_seg_bound}")
            elif cta_order == "persistent":
                body.append(KDeclScalar("_grid_m", "i32", KBinOp("/", KBinOp("+", KVar(m_bound), KLit(bm - 1, "i32")), KLit(bm, "i32"))))
                body.append(KDeclScalar("_grid_n", "i32", KBinOp("/", KBinOp("+", KVar(n_bound), KLit(bn - 1, "i32")), KLit(bn, "i32"))))
                body.append(KDeclScalar("_total_tiles", "i32", KBinOp("*", KVar("_grid_m"), KVar("_grid_n"))))
                ptile_body: List[KStmt] = [
                    KDeclScalar("m_base", "i32", KBinOp("*", KBinOp("/", KVar("_ptile"), KVar("_grid_n")), KLit(bm, "i32"))),
                    KDeclScalar("n_base", "i32", KBinOp("*", KBinOp("%", KVar("_ptile"), KVar("_grid_n")), KLit(bn, "i32"))),
                ]
                ptile_body.extend(_build_tile_exec())
                body.append(KLoop("_ptile", KVar("blockIdx.x"), KVar("_total_tiles"), KVar("gridDim.x"), ptile_body))
                grid_xy = (str(_resolve_grid_stride_ctas(
                    target, hw_info, thr, regs_per_thread=96,
                    smem_bytes=_compute_dyn_smem_bytes(body), wave_mult=2,
                )), "1")
            elif cta_order in ("swizzle2", "swizzle4", "swizzle8"):
                grp_w = int(cta_order.replace("swizzle", ""))
                body.append(KDeclScalar("_grid_m", "i32", KBinOp("/", KBinOp("+", KVar(m_bound), KLit(bm - 1, "i32")), KLit(bm, "i32"))))
                body.append(KDeclScalar("_grid_n", "i32", KBinOp("/", KBinOp("+", KVar(n_bound), KLit(bn - 1, "i32")), KLit(bn, "i32"))))
                body.append(KDeclScalar("_lin", "i32", KBinOp("+", KBinOp("*", KVar("blockIdx.y"), KVar("gridDim.x")), KVar("blockIdx.x"))))
                body.append(KDeclScalar("_grp_sz", "i32", KBinOp("*", KVar("_grid_m"), KLit(grp_w, "i32"))))
                body.append(KDeclScalar("_grp_id", "i32", KBinOp("/", KVar("_lin"), KVar("_grp_sz"))))
                body.append(KDeclScalar("_first_n", "i32", KBinOp("*", KVar("_grp_id"), KLit(grp_w, "i32"))))
                body.append(KDeclScalar("_rem_n", "i32", KBinOp("-", KVar("_grid_n"), KVar("_first_n"))))
                body.append(KDeclScalar("_grp_n", "i32", KSelect(KBinOp("<", KVar("_rem_n"), KLit(grp_w, "i32")), KVar("_rem_n"), KLit(grp_w, "i32"))))
                body.append(KEarlyReturn(KBinOp("<=", KVar("_grp_n"), KLit(0, "i32")), uniformity="ctaUniform"))
                body.append(KDeclScalar("_in_grp", "i32", KBinOp("-", KVar("_lin"), KBinOp("*", KVar("_grp_id"), KVar("_grp_sz")))))
                body.append(KDeclScalar("m_base", "i32", KBinOp("*", KBinOp("/", KVar("_in_grp"), KVar("_grp_n")), KLit(bm, "i32"))))
                body.append(KDeclScalar("n_base", "i32", KBinOp("*", KBinOp("+", KVar("_first_n"), KBinOp("%", KVar("_in_grp"), KVar("_grp_n"))), KLit(bn, "i32"))))
                body.append(KEarlyReturn(
                    KBinOp("||", KBinOp(">=", KVar("m_base"), KVar(m_bound)), KBinOp(">=", KVar("n_base"), KVar(n_bound))),
                    uniformity="ctaUniform",
                ))
                body.extend(_build_tile_exec())
                grid_xy = (f"({n_bound} + {bn - 1}) / {bn}", f"({m_bound} + {bm - 1}) / {bm}")
            else:
                body.append(KDeclScalar("m_base", "i32", KBinOp("*", KVar("blockIdx.y"), KLit(bm, "i32"))))
                body.append(KDeclScalar("n_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bn, "i32"))))
                body.append(KEarlyReturn(
                    KBinOp("||", KBinOp(">=", KVar("m_base"), KVar(m_bound)), KBinOp(">=", KVar("n_base"), KVar(n_bound))),
                    uniformity="ctaUniform",
                ))
                body.extend(_build_tile_exec())
                grid_xy = (f"({n_bound} + {bn - 1}) / {bn}", f"({m_bound} + {bm - 1}) / {bm}")

            eff_uses_atomic = uses_atomic or (split_k > 1 and not use_splitk_ws)
            eff_atomic_outs = list(atomic_outputs)
            if split_k > 1 and not use_splitk_ws:
                for st in p1_stores:
                    if st.target not in eff_atomic_outs:
                        eff_atomic_outs.append(st.target)

            if use_splitk_ws:
                # Build Phase-2 deterministic reduction + epilogue KernelModule (`splitk_reduce_km`)!
                c0_ws = contracts[0]
                ws_out_param = Param("__bean_sk_ws", "f32", [m_bound, n_bound], is_output=True)
                ws_in_param = Param("__bean_sk_ws", "f32", [m_bound, n_bound], is_output=False)
                extra_output_params = [ws_out_param]
                splitk_workspace_elems_expr = (
                    f"(unsigned long long)({split_k}) * (unsigned long long)({batch_prod_str}) "
                    f"* (unsigned long long)({m_bound}) * (unsigned long long)({n_bound})"
                )
                red_thr = 256
                red_body: List[KStmt] = [
                    KDeclScalar("_mn_tot", "u64", KBinOp("*", KBinOp("*", KVar(f"(u64)({batch_prod_str})"), KVar(f"(u64){m_bound}")), KVar(f"(u64){n_bound}"))),
                    KDeclScalar("_gidx", "u64", KBinOp("+", KBinOp("*", KVar("(u64)blockIdx.x"), KLit(red_thr, "u64")), KVar("(u64)threadIdx.x"))),
                    KEarlyReturn(KBinOp(">=", KVar("_gidx"), KVar("_mn_tot")), uniformity="laneVarying"),
                    KDeclScalar("_rem_r", "u64", KVar("_gidx")),
                    KDeclScalar(n_var, "i32", KBinOp("%", KVar("_rem_r"), KVar(f"(u64){n_bound}"))),
                    KAssign(KVar("_rem_r"), KBinOp("/", KVar("_rem_r"), KVar(f"(u64){n_bound}"))),
                    KDeclScalar(m_var, "i32", KBinOp("%", KVar("_rem_r"), KVar(f"(u64){m_bound}"))),
                    KAssign(KVar("_rem_r"), KBinOp("/", KVar("_rem_r"), KVar(f"(u64){m_bound}"))),
                ]
                for bp in reversed(bpars):
                    red_body.append(KDeclScalar(bp.var, "i32", KBinOp("%", KVar("_rem_r"), KVar(f"(u64){bp.bound}"))))
                    red_body.append(KAssign(KVar("_rem_r"), KBinOp("/", KVar("_rem_r"), KVar(f"(u64){bp.bound}"))))
                for hbl in hoisted_batch_lets:
                    red_body.append(KDeclScalar(hbl.targets[0], _infer_ml_scalar_dtype(hbl.rhs, tp), _lower_expr(hbl.rhs, tp, {}, {}, fast_math)))
                red_body.append(KDeclScalar("_sk_acc", "f32", KLit(0.0, "f32")))
                red_body.append(KLoop("_sk", KLit(0, "i32"), KLit(split_k, "i32"), KLit(1, "i32"), [
                    KAssign(
                        KVar("_sk_acc"),
                        KBinOp("+", KVar("_sk_acc"), KLoadGmem(
                            "__bean_sk_ws",
                            KBinOp("+", KBinOp("*", KVar("(u64)_sk"), KVar("_mn_tot")), KVar("_gidx")),
                            dtype="f32",
                        )),
                    ),
                ], unroll=min(8, split_k)))
                cmap_red = {c0_ws.node_id: KVar("_sk_acc")}
                vmap_red: Dict[str, KExpr] = {}
                for st in p1.body:
                    if st in hoisted_batch_lets:
                        continue
                    if isinstance(st, LetStmt):
                        red_body.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(st.rhs, tp), _lower_expr(st.rhs, tp, vmap_red, cmap_red, fast_math)))
                    elif isinstance(st, StoreStmt):
                        op = tp.output_map[st.target]
                        kidxs = [_lower_index_expr(ix, tp, vmap_red, cmap_red, fast_math) for ix in st.indices]
                        red_body.append(KStoreGmem(
                            tensor=st.target, offset_u64=_u64_offset(op.shape, kidxs),
                            val=_lower_expr(st.rhs, tp, vmap_red, cmap_red, fast_math),
                            dtype=op.dtype, is_atomic=False,
                            ownership=OutputOwnership("splitk_reduce_1d", red_thr, 1, 1, red_thr, False),
                        ))
                red_grid_x = f"((unsigned long long)({batch_prod_str}) * (unsigned long long)({m_bound}) * (unsigned long long)({n_bound}) + {red_thr - 1}ULL) / {red_thr}ULL"
                splitk_reduce_km = KernelModule(
                    name=f"{prog.name}_splitk_reduce",
                    target=target,
                    program=prog,
                    params=prog.all_params() + [ws_in_param],
                    dim_args=tp.dims,
                    launch=LaunchMeta(
                        target=target,
                        grid_expr=(red_grid_x, "1", "1"),
                        block_dims=(red_thr, 1, 1),
                        dynamic_smem_bytes=0,
                        threads_per_cta=red_thr,
                        uses_atomic=False,
                        atomic_outputs=[],
                        warp_size=ws_p3,
                    ),
                    body=red_body,
                    sched_dict=sched,
                    q_vec=list(q_vec),
                    output_ast_exprs=_collect_output_ast_exprs(tp),
                )

            launch = LaunchMeta(
                target=target,
                grid_expr=(grid_xy[0], grid_xy[1], grid_z_expr),
                block_dims=(thr, 1, 1),
                dynamic_smem_bytes=_compute_dyn_smem_bytes(body),
                threads_per_cta=thr,
                uses_atomic=eff_uses_atomic,
                atomic_outputs=eff_atomic_outs,
                warp_size=ws_p3,
            )

    elif target in ("cuda", "rocm"):
        bm = min(32, int(sched.get(f"{p0.node_id}.tile_m", 16)))
        bn = min(32, int(sched.get(f"{p1.node_id}.tile_n", 16)))
        thr = bm * bn
        vec_w_p3 = int(sched.get(f"{p1.node_id}.vec_width", 1))

        # Vectorized 1D-per-row fast path for 0-contract elementwise 2D `par` (e.g. SwiGLU, GeGLU, activations)
        p3_body_no_hoist = [st for st in p1.body if st not in hoisted_batch_lets]
        vec_info_p3 = (
            _collect_stmts_contiguous_accesses(p3_body_no_hoist, m_var, n_var, tp)
            if (len(contracts) == 0 and len(bpars) == 0 and ns.is_empty() and not uses_atomic and vec_w_p3 in (2, 4, 8))
            else None
        )
        if vec_info_p3 is not None and (vec_info_p3[0] or vec_info_p3[1]) and _can_vec_width(tp, vec_info_p3[0] + vec_info_p3[1], vec_w_p3):
            in_acc_p3, out_acc_p3 = vec_info_p3
            body.append(KDeclScalar(m_var, "i32", KVar("blockIdx.x")))
            body.append(KEarlyReturn(KBinOp(">=", KVar(m_var), KVar(m_bound)), uniformity="ctaUniform"))
            body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
            for hbl in hoisted_batch_lets:
                body.append(KDeclScalar(hbl.targets[0], _infer_ml_scalar_dtype(hbl.rhs, tp), _lower_expr(hbl.rhs, tp, {}, {}, fast_math)))

            guard_name = f"al_{p1.node_id}_{vec_w_p3}"
            vec_shift = vec_w_p3.bit_length() - 1
            al_cond = _build_vec_align_cond(tp, in_acc_p3 + out_acc_p3, KVar(f"(u64){m_var}"), n_bound, vec_w_p3)
            body.append(KDeclScalar(guard_name, "bool", al_cond))

            def build_p3_iter(
                idx_expr: KExpr,
                vec_subst: Optional[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = None,
                collect_store: Optional[Dict[Tuple[str, Tuple[str, ...]], List[KExpr]]] = None,
                lane_tag: str = "",
            ) -> List[KStmt]:
                sub: List[KStmt] = []
                vmap_i: Dict[str, KExpr] = {n_var: idx_expr}
                for ist in p3_body_no_hoist:
                    if isinstance(ist, LetStmt):
                        vname = f"{ist.targets[0]}{lane_tag}"
                        dt = _infer_ml_scalar_dtype(ist.rhs, tp)
                        sub.append(KDeclScalar(vname, dt, _lower_expr(ist.rhs, tp, vmap_i, {}, fast_math, vec_subst)))
                        if lane_tag:
                            vmap_i[ist.targets[0]] = KVar(vname)
                    elif isinstance(ist, StoreStmt):
                        op = tp.output_map[ist.target]
                        val = (
                            _lower_int_expr(ist.rhs, tp, vmap_i, {}, fast_math, vec_subst)
                            if op.dtype == "i32" and (_is_int_expr(ist.rhs, tp) or _exact_i32_lit(ist.rhs) is not None)
                            else _lower_expr(ist.rhs, tp, vmap_i, {}, fast_math, vec_subst)
                        )
                        keys = tuple(_idx_key(ix) for ix in ist.indices)
                        if collect_store is not None and not ist.is_atomic and (ist.target, keys) in collect_store:
                            collect_store[(ist.target, keys)].append(val)
                        else:
                            kidxs = [_lower_index_expr(ix, tp, vmap_i, {}, fast_math, vec_subst) for ix in ist.indices]
                            sub.append(KStoreGmem(
                                tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                                val=val, dtype=op.dtype, is_atomic=ist.is_atomic,
                                ownership=OutputOwnership("row_1d_threads", thr, 1, 1, thr, ist.is_atomic),
                            ))
                return sub

            vec_body_p3: List[KStmt] = []
            lane_maps_p3: List[Dict[Tuple[str, Tuple[str, ...]], KExpr]] = [{} for _ in range(vec_w_p3)]
            for a_idx, (tname, keys) in enumerate(in_acc_p3):
                base_off = _tensor_row_base_u64(tname, keys, m_var, n_bound)
                dst_names = [f"vi_{p1.node_id}_{a_idx}_{l}" for l in range(vec_w_p3)]
                vec_body_p3.append(KVecLoadPack(
                    tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vidx_{p1.node_id}"),
                    vec_width=vec_w_p3, dst_vars=dst_names, aligned_guard=guard_name,
                    dtype=_tensor_dtype(tname, tp),
                ))
                for l in range(vec_w_p3):
                    lane_maps_p3[l][(tname, keys)] = KVar(dst_names[l])

            out_collect_p3: Dict[Tuple[str, Tuple[str, ...]], List[KExpr]] = {k: [] for k in out_acc_p3}
            for l in range(vec_w_p3):
                idx_l = KBinOp("+", KBinOp("*", KVar(f"vidx_{p1.node_id}"), KLit(vec_w_p3, "i32")), KLit(l, "i32"))
                vec_body_p3.extend(build_p3_iter(idx_l, lane_maps_p3[l], out_collect_p3, lane_tag=f"_l{l}"))
            for (tname, keys), vals in out_collect_p3.items():
                base_off = _tensor_row_base_u64(tname, keys, m_var, n_bound)
                vec_body_p3.append(KVecStorePack(
                    tensor=tname, base_offset_u64=base_off, vec_idx=KVar(f"vidx_{p1.node_id}"),
                    vec_width=vec_w_p3, vals=vals, aligned_guard=guard_name,
                    ownership=OutputOwnership("row_1d_threads", thr, vec_w_p3, 1, thr * vec_w_p3, False),
                    dtype=_tensor_dtype(tname, tp),
                ))

            vec_loop_p3 = KLoop(
                var=f"vidx_{p1.node_id}", start=KVar("tid"),
                end=KBinOp(">>", KVar(n_bound), KLit(vec_shift, "i32")),
                step=KLit(thr, "i32"), body=vec_body_p3,
            )
            scalar_loop_p3 = KLoop(
                var=n_var, start=KVar("tid"), end=KVar(n_bound), step=KLit(thr, "i32"),
                body=build_p3_iter(KVar(n_var)),
            )
            body.append(KIf(KVar(guard_name), uniformity="ctaUniform", then_body=[vec_loop_p3], else_body=[scalar_loop_p3]))
            launch = LaunchMeta(
                target=target, grid_expr=(m_bound, "1", "1"), block_dims=(thr, 1, 1),
                dynamic_smem_bytes=0, threads_per_cta=thr, uses_atomic=uses_atomic,
                atomic_outputs=atomic_outputs, warp_size=ws_p3,
            )
            return KernelModule(
                name=prog.name, target=target, program=prog,
                params=prog.all_params(), dim_args=tp.dims, launch=launch,
                body=body, sched_dict=sched, q_vec=list(q_vec),
                output_ast_exprs=_collect_output_ast_exprs(tp),
            )

        if ragged_info is not None:
            grid_z_expr = "1"
            _emit_ragged_cta_prelude(bm)
            body.append(KDeclScalar("n_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bn, "i32"))))
            body.append(KEarlyReturn(KBinOp(">=", KVar("n_base"), KVar(n_bound)), uniformity="ctaUniform"))
            fma_m_stop_e: Optional[KExpr] = KVar("_rag_m_stop")
        else:
            grid_z_expr = _emit_batch_z_prelude()
            body.append(KDeclScalar("m_base", "i32", KBinOp("*", KVar("blockIdx.y"), KLit(bm, "i32"))))
            body.append(KDeclScalar("n_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bn, "i32"))))
            body.append(KEarlyReturn(
                KBinOp("||", KBinOp(">=", KVar("m_base"), KVar(m_bound)), KBinOp(">=", KVar("n_base"), KVar(n_bound))),
                uniformity="ctaUniform",
            ))
            fma_m_stop_e = None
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
        fma_sidx_declared = False
        for c in contracts:
            ci = tp.contracts[c.node_id]
            if ci.is_sp24 or ci.has_operand_view or ci.has_sub_k or ci.has_k_gather:
                non_sep_p3.append(c)
                continue
            sep, swapped, a_t, a_pref, b_t, b_pref = _resolve_2axis_c(ci)
            if not sep:
                non_sep_p3.append(c)
                continue
            mg_fma = _extract_m_gather_from_pref(a_pref, m_var, tp)
            fma_row_map: Optional[str] = None
            if mg_fma is not None:
                if not fma_sidx_declared:
                    body.append(KDeclSmem("sIdx_m", "i32", elems_per_stage=bm, stages=1, dynamic=False))
                    fma_sidx_declared = True
                g_pos_f, g_buf_f, g_bnd_f = mg_fma
                g_bnd_fk = _k_dim_kexpr(g_bnd_f)
                m_bnd_pf_f = fma_m_stop_e if fma_m_stop_e is not None else KVar(m_bound)
                body.append(KLoop("_g_ri", KVar("tid"), KLit(bm, "i32"), KLit(thr, "i32"), [
                    KDeclScalar("_g_rm", "i32", KBinOp("+", KVar("m_base"), KVar("_g_ri"))),
                    KDeclScalar("_g_raw", "i32", KSelect(
                        KBinOp("<", KVar("_g_rm"), m_bnd_pf_f),
                        KLoadGmem(g_buf_f, KVar("_g_rm"), dtype="i32"),
                        KLit(0, "i32"),
                    )),
                    KDeclScalar("_g_cl", "i32", KSelect(
                        KBinOp("<", KVar("_g_raw"), KLit(0, "i32")),
                        KLit(0, "i32"),
                        KSelect(KBinOp(">=", KVar("_g_raw"), g_bnd_fk), KBinOp("-", g_bnd_fk, KLit(1, "i32")), KVar("_g_raw")),
                    )),
                    KStoreSmem("sIdx_m", None, KVar("_g_ri"), KVar("_g_cl"), dtype="i32"),
                ]))
                body.append(KCtaBarrier())
                a_pref = list(a_pref)
                a_pref[g_pos_f] = VarRef(m_var)
                fma_row_map = "sIdx_m"
            a_pref_k = _lower_prefix_kexprs(a_pref, tp, {m_var: KVar("gm")}, fast_math)
            b_pref_k = _lower_prefix_kexprs(b_pref, tp, {n_var: KVar("gn")}, fast_math)
            bk = int(sched.get(f"{c.node_id}.tile_k", 16))
            swz_B = int(sched.get(f"{c.node_id}.swz_B", 0))
            unroll = int(sched.get(f"{c.node_id}.unroll", 1))
            a_k_ax, b_k_ax = _resolve_contract_k_axes(ci, swapped)
            a_shape_f32 = tp.input_map[a_t].shape
            b_shape_f32 = tp.input_map[b_t].shape
            use_f32_async = (
                target == "cuda"
                and tp.input_map[a_t].dtype == "f32"
                and tp.input_map[b_t].dtype == "f32"
                and a_k_ax == len(a_shape_f32) - 1
                and b_k_ax == len(b_shape_f32) - 1
                and (bk >= 4) and (bk % 4 == 0)
                and _dim_divisible_by(tp, ci.k_dim, 4)
            )
            if use_f32_async:
                k_chunks_f32 = bk // 4
                log2_kcf = k_chunks_f32.bit_length() - 1
                eff_Bf = min(swz_B, log2_kcf)
                swz_mask_bf = ((1 << eff_Bf) - 1) if eff_Bf > 0 else 0
                swz_f32 = (
                    SwizzleSpec(B=eff_Bf, M=2, S=log2_kcf, slab_elems=bn * bk, width_bytes=16, active_lanes=min(8, bn), row_stride=bk)
                    if eff_Bf > 0 else None
                )
                a_slab = bm * bk
                b_slab = bn * bk
                body.append(KDeclSmem(f"sA_{c.node_id}", "f32", elems_per_stage=a_slab, stages=1, dynamic=True))
                body.append(KDeclSmem(f"sB_{c.node_id}", "f32", elems_per_stage=b_slab, stages=1, swizzle=swz_f32, dynamic=True))
                total_smem_floats += a_slab + b_slab
                k_dim_e_f32 = _k_dim_kexpr(ci.k_dim)
                body.append(KDeclScalar(
                    f"al_a_{c.node_id}", "bool",
                    KBinOp(
                        "&&",
                        KBinOp("==", KBinOp("&", KVar(f"(u64){a_t}"), KLit(15, "u64")), KLit(0, "u64")),
                        KBinOp("==", KBinOp("&", k_dim_e_f32, KLit(3, "i32")), KLit(0, "i32")),
                    ),
                ))
                body.append(KDeclScalar(
                    f"al_b_{c.node_id}", "bool",
                    KBinOp(
                        "&&",
                        KBinOp("==", KBinOp("&", KVar(f"(u64){b_t}"), KLit(15, "u64")), KLit(0, "u64")),
                        KBinOp("==", KBinOp("&", k_dim_e_f32, KLit(3, "i32")), KLit(0, "i32")),
                    ),
                ))
                acc_name = f"acc_{c.node_id}"
                body.append(KDeclScalar(acc_name, "f32", KLit(0.0, "f32")))
                cmap[c.node_id] = KVar(acc_name)
                smem_a_ld = KLoadSmem(f"sA_{c.node_id}", KLit(0, "i32"), KBinOp("+", KBinOp("*", KVar("lm"), KLit(bk, "i32")), KVar("kk")))
                smem_b_ld = KLoadSmem(f"sB_{c.node_id}", KLit(0, "i32"), KBinOp("+", KBinOp("*", KVar("ln"), KLit(bk, "i32")), KVar("kk")), swizzle=swz_f32)
                fma_lhs, fma_rhs = (smem_b_ld, smem_a_ld) if swapped else (smem_a_ld, smem_b_ld)
                k_div_tile_f32 = _dim_divisible_by(tp, ci.k_dim, bk)
                k_body = (
                    _build_smem_tile_load_gpu(
                        buf_name=f"sA_{c.node_id}", slot_expr=KLit(0, "i32"),
                        tensor_name=a_t, tensor_shape=a_shape_f32, tensor_dtype="f32",
                        pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bm, bk=bk, thr=thr,
                        row_base_var="m_base", row_bound=m_bound, g_row_var="gm",
                        k0_expr=KVar("k0"), k_dim=ci.k_dim, swz=None, smem_dtype="f32",
                        use_native_smem=True, k_chunks=k_chunks_f32, shift16_c=2,
                        swz_mask=0, aligned_guard=f"al_a_{c.node_id}",
                        use_fast_unpred=True, row_idx_var="r_i",
                        k_div_tile=k_div_tile_f32, k_div_elems16=True,
                        row_div_tile=_dim_divisible_by(tp, m_bound, bm), col_pred_safe=True,
                        coop_idx_var=coop_idx_var, row_bound_expr=fma_m_stop_e, row_map_smem=fma_row_map,
                    )
                    + _build_smem_tile_load_gpu(
                        buf_name=f"sB_{c.node_id}", slot_expr=KLit(0, "i32"),
                        tensor_name=b_t, tensor_shape=b_shape_f32, tensor_dtype="f32",
                        pref_k=b_pref_k, k_axis=b_k_ax, tile_rows=bn, bk=bk, thr=thr,
                        row_base_var="n_base", row_bound=n_bound, g_row_var="gn",
                        k0_expr=KVar("k0"), k_dim=ci.k_dim, swz=swz_f32, smem_dtype="f32",
                        coop_idx_var=coop_idx_var,
                        use_native_smem=True, k_chunks=k_chunks_f32, shift16_c=2,
                        swz_mask=swz_mask_bf, aligned_guard=f"al_b_{c.node_id}",
                        use_fast_unpred=True, row_idx_var="c_i",
                        k_div_tile=k_div_tile_f32, k_div_elems16=True,
                        row_div_tile=_dim_divisible_by(tp, n_bound, bn), col_pred_safe=True,
                    )
                    + [
                        KAsyncCommit(),
                        KAsyncWait(0),
                        KCtaBarrier(),
                        KLoop("kk", KLit(0, "i32"), KLit(bk, "i32"), KLit(1, "i32"), [
                            KAssign(KVar(acc_name), KFma(fma_lhs, fma_rhs, KVar(acc_name))),
                        ], unroll=unroll),
                        KCtaBarrier(),
                    ]
                )
            else:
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

                k_body = (
                    _build_smem_tile_load_gpu(
                        buf_name=f"sA_{c.node_id}", slot_expr=KLit(0, "i32"),
                        tensor_name=a_t, tensor_shape=a_shape_f32, tensor_dtype=tp.input_map[a_t].dtype,
                        pref_k=a_pref_k, k_axis=a_k_ax, tile_rows=bm, bk=bk, thr=thr,
                        row_base_var="m_base", row_bound=m_bound, g_row_var="gm",
                        k0_expr=KVar("k0"), k_dim=ci.k_dim, swz=None, smem_dtype="f32",
                        use_native_smem=False, row_idx_var="r_i",
                        coop_idx_var=coop_idx_var, row_bound_expr=fma_m_stop_e, row_map_smem=fma_row_map,
                    )
                    + _build_smem_tile_load_gpu(
                        buf_name=f"sB_{c.node_id}", slot_expr=KLit(0, "i32"),
                        tensor_name=b_t, tensor_shape=b_shape_f32, tensor_dtype=tp.input_map[b_t].dtype,
                        pref_k=b_pref_k, k_axis=b_k_ax, tile_rows=bn, bk=bk, thr=thr,
                        row_base_var="n_base", row_bound=n_bound, g_row_var="gn",
                        k0_expr=KVar("k0"), k_dim=ci.k_dim, swz=swz, smem_dtype="f32",
                        use_native_smem=False, row_idx_var="c_i",
                        coop_idx_var=coop_idx_var,
                    )
                    + [
                        KCtaBarrier(),
                        KLoop("kk", KLit(0, "i32"), KLit(bk, "i32"), KLit(1, "i32"), [
                            KAssign(KVar(acc_name), KFma(fma_lhs, fma_rhs, KVar(acc_name))),
                        ], unroll=unroll),
                        KCtaBarrier(),
                    ]
                )
            body.append(KLoop("k0", KLit(0, "i32"), _k_dim_kexpr(ci.k_dim), KLit(bk, "i32"), k_body, dot_k_chunk=bk))

        epi: List[KStmt] = []
        epi_ns = ns.copy()
        for st in pre_contract_lets:
            if _bind_nonscalar_let(st.targets[0], st.rhs, tp, epi_ns):
                continue
            srhs = _resolve_nonscalar_expr(st.rhs, tp, epi_ns)
            epi.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(srhs, tp), _lower_expr(srhs, tp, {}, cmap, fast_math)))
        for nc in non_sep_p3:
            nci = tp.contracts[nc.node_id]
            acc_nc = f"acc_{nc.node_id}"
            if nci.is_sp24 or nci.has_operand_view or nci.has_sub_k or nci.has_k_gather:
                epi.extend(_emit_v052_scalar_contract_stmts(
                    nc, nci, tp, {}, acc_nc, fast_math, ns=epi_ns, loop_suffix="_fma",
                ))
            else:
                l_pref = _lower_prefix_kexprs([_resolve_nonscalar_expr(ix, tp, epi_ns) for ix in nci.lhs_prefix_exprs], tp, {}, fast_math)
                r_pref = _lower_prefix_kexprs([_resolve_nonscalar_expr(ix, tp, epi_ns) for ix in nci.rhs_prefix_exprs], tp, {}, fast_math)
                epi.append(KDeclScalar(acc_nc, "f32", KLit(0.0, "f32")))
                epi.append(KLoop("kk", KLit(0, "i32"), _k_dim_kexpr(nci.k_dim), KLit(1, "i32"), [
                    KAssign(
                        KVar(acc_nc),
                        KFma(
                            KLoadGmem(nci.lhs_tensor, _u64_offset_with_k(tp.input_map[nci.lhs_tensor].shape, l_pref, nci.lhs_k_axis_resolved, KVar("kk")), dtype=tp.input_map[nci.lhs_tensor].dtype),
                            KLoadGmem(nci.rhs_tensor, _u64_offset_with_k(tp.input_map[nci.rhs_tensor].shape, r_pref, nci.rhs_k_axis_resolved, KVar("kk")), dtype=tp.input_map[nci.rhs_tensor].dtype),
                            KVar(acc_nc),
                        ),
                    ),
                ], dot_k_chunk=1))
            cmap[nc.node_id] = KVar(acc_nc)
        skip_fma_ids = {id(s) for s in hoisted_batch_lets} | {id(s) for s in pre_contract_lets}
        epi.extend(_emit_epilogue_stmts_rec(
            p1.body, {}, cmap, "",
            lambda is_at: OutputOwnership("block_2d", thr, 1, bm, bn, is_at),
            skip_stmts=skip_fma_ids, ep_ns=epi_ns,
        ))
        fma_m_chk: KExpr = fma_m_stop_e if fma_m_stop_e is not None else KVar(m_bound)
        body.append(KIf(
            KBinOp("&&", KBinOp("<", KVar(m_var), fma_m_chk), KBinOp("<", KVar(n_var), KVar(n_bound))),
            uniformity="laneVarying", then_body=epi,
        ))
        fma_grid_y = f"({m_bound} + {bm - 1}) / {bm} + {rag_seg_bound}" if ragged_info is not None else f"({m_bound} + {bm - 1}) / {bm}"
        launch = LaunchMeta(
            target=target,
            grid_expr=(f"({n_bound} + {bn - 1}) / {bn}", fma_grid_y, grid_z_expr),
            block_dims=(thr, 1, 1),
            dynamic_smem_bytes=total_smem_floats * 4,
            threads_per_cta=thr,
            uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs,
            warp_size=ws_p3,
        )

    else:
        threads = int(sched.get(f"{sched_p0.node_id}.threads", 16))
        bm = int(sched.get(f"{p0.node_id}.tile_m", 16))
        bn = int(sched.get(f"{p1.node_id}.tile_n", 16))

        cell_body: List[KStmt] = []
        cell_ns = ns.copy()
        cmap = {}
        for st in pre_contract_lets:
            if _bind_nonscalar_let(st.targets[0], st.rhs, tp, cell_ns):
                continue
            srhs = _resolve_nonscalar_expr(st.rhs, tp, cell_ns)
            cell_body.append(KDeclScalar(st.targets[0], _infer_ml_scalar_dtype(srhs, tp), _lower_expr(srhs, tp, {}, cmap, fast_math)))
        for c in contracts:
            ci = tp.contracts[c.node_id]
            bk = int(sched.get(f"{c.node_id}.tile_k", 64))
            simd = int(sched.get(f"{c.node_id}.simd_width", 8))
            acc_name = f"acc_{c.node_id}"
            k_dim_e_p3 = _k_dim_kexpr(ci.k_dim)
            if ci.is_sp24 or ci.has_operand_view or ci.has_sub_k or ci.has_k_gather:
                cell_body.extend(_emit_v052_scalar_contract_stmts(
                    c, ci, tp, {}, acc_name, False, ns=cell_ns, loop_suffix="_cpu",
                ))
                cmap[c.node_id] = KVar(acc_name)
            else:
                lhs_pref_k = _lower_prefix_kexprs([_resolve_nonscalar_expr(ix, tp, cell_ns) for ix in ci.lhs_prefix_exprs], tp, {}, False)
                rhs_pref_k = _lower_prefix_kexprs([_resolve_nonscalar_expr(ix, tp, cell_ns) for ix in ci.rhs_prefix_exprs], tp, {}, False)
                cell_body.append(KDeclScalar(acc_name, "f32", KLit(0.0, "f32")))
                cmap[c.node_id] = KVar(acc_name)
                cell_body.append(KLoop("k0", KLit(0, "i32"), k_dim_e_p3, KLit(bk, "i32"), [
                    KDeclScalar("k_len", "i32", KSelect(
                        KBinOp("<", KBinOp("+", KVar("k0"), KLit(bk, "i32")), k_dim_e_p3),
                        KLit(bk, "i32"), KBinOp("-", k_dim_e_p3, KVar("k0")),
                    )),
                    *_build_strided_dot_cpu_stmts(
                        acc_var=KVar(acc_name),
                        ci=ci,
                        tp=tp,
                        lhs_pref_k=lhs_pref_k,
                        rhs_pref_k=rhs_pref_k,
                        k_start_expr=KVar("k0"),
                        k_len_expr=KVar("k_len"),
                        simd_width=simd,
                        loop_var=f"_dk_{c.node_id}",
                    ),
                ], dot_k_chunk=bk))

        if not contracts and _stmts_has_warp_lut(p1.body):
            wl_n_body = _lower_cpu_warp_lut_par(n_var, n_bound, p1.body, tp, ns=cell_ns)
            outer_m_wl = KLoop(
                m_var, KLit(0, "i32"), KVar(m_bound), KLit(1, "i32"), wl_n_body,
                is_omp=(not bpars), omp_threads=threads if not bpars else 1,
            )
            cur_p3_wl: List[KStmt] = [outer_m_wl]
            for idx_bp in range(len(bpars) - 1, -1, -1):
                bp = bpars[idx_bp]
                cur_p3_wl = [KLoop(
                    var=bp.var, start=KLit(0, "i32"), end=KVar(bp.bound), step=KLit(1, "i32"),
                    body=cur_p3_wl, is_omp=(idx_bp == 0), omp_threads=threads if idx_bp == 0 else 1,
                )]
            body.extend(cur_p3_wl)
        else:
            skip_cpu_ids = {id(s) for s in hoisted_batch_lets} | {id(s) for s in pre_contract_lets}
            cell_body.extend(_emit_epilogue_stmts_rec(
                p1.body, {}, cmap, "",
                lambda is_at: OutputOwnership("block_2d", 1, 1, 1, 1, is_at),
                skip_stmts=skip_cpu_ids, ep_ns=cell_ns,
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

    hopper_gemm_cuda: Optional[str] = None
    if (
        target == "cuda"
        and use_tc_mma
        and len(contracts) == 1
        and tp.contracts[contracts[0].node_id].lhs_is_k_trailing
        and tp.contracts[contracts[0].node_id].rhs_is_k_trailing
        and hw_info is not None
        and hw_info.arch in ("sm_90", "sm_90a")
        and hw_info.supports_tma
    ):
        try:
            from bean_fp4 import emit_hopper_wgmma_gemm_cuda
            c0_dt = tp.input_map[tp.contracts[contracts[0].node_id].lhs_tensor].dtype
            if c0_dt in ("bf16", "f16", "f8e4m3"):
                hopper_gemm_cuda = emit_hopper_wgmma_gemm_cuda(
                    kernel_name=f"{prog.name}_hopper_wgmma_gemm",
                    bm=64, bn=64, bk=64, stages=2,
                    dtype=c0_dt, warp_specialised=True,
                    target_hw=hw_info, require_native_hw=True,
                )
        except Exception:
            hopper_gemm_cuda = None

    return KernelModule(
        name=prog.name, target=target, program=prog,
        params=prog.all_params() + extra_output_params, dim_args=tp.dims, launch=launch,
        body=body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
        hopper_wgmma_cuda=hopper_gemm_cuda,
        splitk_reduce_km=splitk_reduce_km,
        splitk_workspace_elems_expr=splitk_workspace_elems_expr,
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
    ptr_resolver: Optional[Any] = None,
) -> KExpr:
    """Lower a `vec:D` expression at column `d_kexpr`, hoisting scalar factors into `scalar_slots`."""
    if isinstance(e, VarRef) and vec_env is not None and e.name in vec_env:
        return _split_vec_expr_at(vec_env[e.name], tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env, ptr_resolver)
    if isinstance(e, IndexExpr) and len(e.indices) >= 2 and e.indices[-1] is None:
        param = tp.input_map[e.tensor]
        pref_exprs = [ix for ix in e.indices[:-1] if ix is not None]
        if ptr_resolver is not None:
            resolved = ptr_resolver(e.tensor, pref_exprs, d_kexpr, c_subst)
            if resolved is not None:
                return resolved
        prefix = [_lower_index_expr(ix, tp, c_subst, {}, False) for ix in pref_exprs]
        return KLoadGmem(e.tensor, _u64_offset(param.shape, prefix + [d_kexpr]), dtype=param.dtype)
    if isinstance(e, BinOp):
        lv = _is_vec_expr(e.lhs, tp, vec_env)
        rv = _is_vec_expr(e.rhs, tp, vec_env)
        if lv and rv:
            return KBinOp(
                e.op,
                _split_vec_expr_at(e.lhs, tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env, ptr_resolver),
                _split_vec_expr_at(e.rhs, tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env, ptr_resolver),
            )
        if lv and not rv:
            sidx = len(scalar_slots)
            scalar_slots.append(e.rhs)
            sc_k: KExpr = KLoadSmem(f"sm_sc_{sidx}", None, KVar("_tj")) if use_smem else KArrayRef(f"sc_{sidx}", [KVar("_tj")])
            return KBinOp(e.op, _split_vec_expr_at(e.lhs, tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env, ptr_resolver), sc_k)
        if rv and not lv:
            sidx = len(scalar_slots)
            scalar_slots.append(e.lhs)
            sc_k = KLoadSmem(f"sm_sc_{sidx}", None, KVar("_tj")) if use_smem else KArrayRef(f"sc_{sidx}", [KVar("_tj")])
            return KBinOp(e.op, sc_k, _split_vec_expr_at(e.rhs, tp, d_kexpr, c_subst, scalar_slots, use_smem, vec_env, ptr_resolver))
    raise BeanCompileError(f"Unsupported vector expression in vector tile_fold: {type(e).__name__}")


def _extract_p4_vec_slice(
    e: Expr,
    vec_env: Dict[str, Expr],
) -> Optional[Tuple[Optional[Expr], str, List[Expr]]]:
    """Decompose a Pattern 4 vector-valued fold result into `(optional_scalar_weight, tensor_name, prefix_indices)`
    when it is a tensor slice `T[..., :]` or scalar-weighted slice `w * T[..., :]`."""
    if isinstance(e, VarRef) and e.name in vec_env:
        return _extract_p4_vec_slice(vec_env[e.name], vec_env)
    if isinstance(e, IndexExpr):
        if e.indices and e.indices[-1] is None and all(ix is not None for ix in e.indices[:-1]):
            return (None, e.tensor, [ix for ix in e.indices[:-1] if ix is not None])
        return None
    if isinstance(e, BinOp) and e.op == "*":
        l_sl = _extract_p4_vec_slice(e.lhs, vec_env)
        r_sl = _extract_p4_vec_slice(e.rhs, vec_env)
        if l_sl is not None and r_sl is None:
            w, t, p = l_sl
            return (e.rhs if w is None else BinOp("*", w, e.rhs), t, p)
        if r_sl is not None and l_sl is None:
            w, t, p = r_sl
            return (e.lhs if w is None else BinOp("*", e.lhs, w), t, p)
    return None


def _sym_aff_var_coeff(aff: Any, var: str) -> Optional[int]:
    if aff.kind == "const":
        return 0
    if aff.kind == "var":
        return 1 if aff.name == var else 0
    if aff.kind == "neg":
        c = _sym_aff_var_coeff(aff.lhs, var)
        return None if c is None else -c
    cl = _sym_aff_var_coeff(aff.lhs, var)
    cr = _sym_aff_var_coeff(aff.rhs, var)
    if cl is None or cr is None:
        return None
    return (cl + cr) if aff.kind == "add" else (cl - cr)


def _sym_bound_monotone_nondec(b: Any, var: str) -> bool:
    if b.kind == "const":
        return True
    if b.kind == "aff":
        c = _sym_aff_var_coeff(b.aff, var)
        return c is not None and c >= 0
    return _sym_bound_monotone_nondec(b.a, var) and _sym_bound_monotone_nondec(b.b, var)


def _sym_aff_subst(aff: Any, var: str, repl: KExpr) -> KExpr:
    if aff.kind == "const":
        return KLit(int(aff.val), "i32")
    if aff.kind == "var":
        return repl if aff.name == var else KVar(aff.name)
    if aff.kind == "neg":
        return KUnOp("-", _sym_aff_subst(aff.lhs, var, repl))
    op = "+" if aff.kind == "add" else "-"
    return KBinOp(op, _sym_aff_subst(aff.lhs, var, repl), _sym_aff_subst(aff.rhs, var, repl))


def _sym_bound_subst(b: Any, var: str, repl: KExpr) -> KExpr:
    if b.kind == "const":
        return KLit(int(b.val), "i32")
    if b.kind == "aff":
        return _sym_aff_subst(b.aff, var, repl)
    la = _sym_bound_subst(b.a, var, repl)
    rb = _sym_bound_subst(b.b, var, repl)
    if b.kind == "min":
        return KSelect(KBinOp("<", la, rb), la, rb)
    return KSelect(KBinOp(">", la, rb), la, rb)


def _sym_pred_is_exact(pred: Any) -> bool:
    """True iff `pred` contains no opaque sub-predicates (so its interval union is exact)."""
    if pred.kind == "opaque":
        return False
    if pred.kind in ("and", "or"):
        return _sym_pred_is_exact(pred.a) and _sym_pred_is_exact(pred.b)
    return True


def _analyze_p4_pure_scale(
    fold: TileFoldExpr,
    score_expr: Optional[Expr],
    item_act_expr: Optional[Expr],
    contract_node_id: str,
    q_var: str,
    c_var: str,
    skip_scalar_lets: Set[str],
) -> Tuple[Optional[Expr], Optional[Expr], Optional[Expr]]:
    """Return `(scale_expr, score_mask_cond, score_mask_sentinel)` when `score_expr` is purely
    `contract * scale` / `contract / inv_scale` / `contract` (optionally wrapped in a finite
    `mask(cond, inner, sentinel)`), with `scale` and `sentinel` invariant in both `q_var` and
    `c_var` (covering scalar params, per-head `head_scale[h]` loads, `1.0 / sqrt(D)`, etc.)."""
    if score_expr is None:
        return None, None, None
    let_map: Dict[str, Expr] = {}
    for bst in fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and bst.targets[0] not in skip_scalar_lets:
            let_map[bst.targets[0]] = bst.rhs
    if item_act_expr is not None:
        act_fvs = _free_vars_expr(item_act_expr)
        if any(v in let_map for v in act_fvs) or find_contracts_in_expr(item_act_expr):
            return None, None, None

    def _subst(e: Expr, depth: int = 0) -> Expr:
        if depth > 16:
            return e
        if isinstance(e, VarRef) and e.name in let_map:
            return _subst(let_map[e.name], depth + 1)
        if isinstance(e, BinOp):
            return BinOp(e.op, _subst(e.lhs, depth + 1), _subst(e.rhs, depth + 1))
        if isinstance(e, UnaryOp):
            return UnaryOp(e.op, _subst(e.arg, depth + 1))
        if isinstance(e, MaskExpr):
            return MaskExpr(_subst(e.cond, depth + 1), _subst(e.true_val, depth + 1), _subst(e.false_val, depth + 1))
        return e

    def _is_kv_q_inv(e: Expr) -> bool:
        fvs = _free_vars_expr(e)
        if q_var in fvs or c_var in fvs or find_contracts_in_expr(e):
            return False
        if any(v in let_map for v in fvs):
            return False
        return True

    def _match_pure(ex: Expr) -> Optional[Expr]:
        if isinstance(ex, ContractExpr) and ex.node_id == contract_node_id:
            return NumLit(1.0)
        if isinstance(ex, BinOp) and ex.op == "*":
            if isinstance(ex.lhs, ContractExpr) and ex.lhs.node_id == contract_node_id and _is_kv_q_inv(ex.rhs):
                return ex.rhs
            if isinstance(ex.rhs, ContractExpr) and ex.rhs.node_id == contract_node_id and _is_kv_q_inv(ex.lhs):
                return ex.lhs
        if isinstance(ex, BinOp) and ex.op == "/":
            if isinstance(ex.lhs, ContractExpr) and ex.lhs.node_id == contract_node_id and _is_kv_q_inv(ex.rhs):
                return BinOp("/", NumLit(1.0), ex.rhs)
        return None

    ex = _subst(score_expr)
    sc = _match_pure(ex)
    if sc is not None:
        return sc, None, None
    if isinstance(ex, MaskExpr):
        cond_fvs = _free_vars_expr(ex.cond)
        if (not any(v in let_map for v in cond_fvs)) and (not find_contracts_in_expr(ex.cond)):
            sc_t = _match_pure(ex.true_val)
            if sc_t is not None and _is_kv_q_inv(ex.false_val):
                return sc_t, ex.cond, ex.false_val
    return None, None, None


def _expr_uses_var_only_via_group(
    e: Expr,
    var: str,
    group_expr: Expr,
    hkv_bound: Optional[str],
    group_aliases: Set[str],
) -> bool:
    """True iff every occurrence of `var` inside `e` appears ONLY inside
    `floordiv(var, group_expr)` or `clamp_idx(floordiv(var, group_expr), hkv_bound)`
    (or `var` does not appear at all)."""
    if isinstance(e, VarRef):
        return e.name != var
    if isinstance(e, SafeIdxExpr):
        if (
            e.op == "clamp_idx"
            and isinstance(e.expr, BinOp)
            and e.expr.op in ("floordiv", "/")
            and isinstance(e.expr.lhs, VarRef)
            and e.expr.lhs.name == var
            and e.expr.rhs == group_expr
            and (hkv_bound is None or e.bound_dim == hkv_bound)
        ):
            return True
        return _expr_uses_var_only_via_group(e.expr, var, group_expr, hkv_bound, group_aliases)
    if isinstance(e, BinOp):
        if (
            e.op in ("floordiv", "/")
            and isinstance(e.lhs, VarRef)
            and e.lhs.name == var
            and e.rhs == group_expr
        ):
            return True
        return _expr_uses_var_only_via_group(e.lhs, var, group_expr, hkv_bound, group_aliases) and _expr_uses_var_only_via_group(e.rhs, var, group_expr, hkv_bound, group_aliases)
    if isinstance(e, UnaryOp):
        return _expr_uses_var_only_via_group(e.arg, var, group_expr, hkv_bound, group_aliases)
    if isinstance(e, IndexExpr):
        return all(
            ix is None or _expr_uses_var_only_via_group(ix, var, group_expr, hkv_bound, group_aliases)
            for ix in e.indices
        )
    if isinstance(e, MaskExpr):
        return (
            _expr_uses_var_only_via_group(e.cond, var, group_expr, hkv_bound, group_aliases)
            and _expr_uses_var_only_via_group(e.true_val, var, group_expr, hkv_bound, group_aliases)
            and _expr_uses_var_only_via_group(e.false_val, var, group_expr, hkv_bound, group_aliases)
        )
    return True


def _extract_group_div_from_idx(e: Expr, var: str) -> Optional[Tuple[Expr, Optional[str]]]:
    """Match `floordiv(var, G)` or `clamp_idx(floordiv(var, G), Hkv)` and return `(G, Hkv_or_None)`."""
    if (
        isinstance(e, SafeIdxExpr)
        and e.op == "clamp_idx"
        and isinstance(e.expr, BinOp)
        and e.expr.op in ("floordiv", "/")
        and isinstance(e.expr.lhs, VarRef)
        and e.expr.lhs.name == var
        and bool(e.bound_dim)
    ):
        return (e.expr.rhs, e.bound_dim)
    if (
        isinstance(e, BinOp)
        and e.op in ("floordiv", "/")
        and isinstance(e.lhs, VarRef)
        and e.lhs.name == var
    ):
        return (e.rhs, None)
    return None


def _detect_p4_gqa_group_fold(
    tp: TypedProgram,
    batch_pars_p4: List[ParStmt],
    pre_stmts: List[Stmt],
    fold: TileFoldExpr,
    sep_contracts_p4: List[Tuple[ContractExpr, Tuple[Any, ...]]],
    post_stmts: List[Stmt],
    vec_tgts: Set[str],
    q_var: str,
    c_var: str,
) -> Optional[Tuple[int, ParStmt, Expr, Optional[str]]]:
    """Detect generic Pattern-4 SumVec head-group `scatter_add` reduction:
    when every post-fold store is `scatter_add` indexed by `floordiv(hq, G)` (or
    `clamp_idx(floordiv(hq, G), Hkv)`) and every contraction's A-tensor (`K`/`V`)
    is invariant across all `G` heads in the group, fold the `hq` group loop inside
    a single CTA per KV head `hkv` to eliminate 100% of global atomics and load
    `K`/`V` into registers once per group."""
    if not batch_pars_p4:
        return None
    all_stores: List[StoreStmt] = []
    for pst in post_stmts:
        if isinstance(pst, StoreStmt):
            all_stores.append(pst)
        elif isinstance(pst, ParStmt):
            for ist in pst.body:
                if isinstance(ist, StoreStmt):
                    all_stores.append(ist)
        elif isinstance(pst, LetStmt):
            pass
        else:
            return None
    if not all_stores or not all(st.is_atomic for st in all_stores):
        return None

    # Expand pre_stmts & fold pre-contract lets for alias resolution (e.g. `let hkv = clamp_idx(floordiv(hq, gqa_groups), Hkv)`)
    let_defs: Dict[str, Expr] = {}
    for pst in pre_stmts:
        if isinstance(pst, LetStmt) and len(pst.targets) == 1:
            let_defs[pst.targets[0]] = pst.rhs
    for bst in fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and not find_contracts_in_expr(bst.rhs):
            let_defs[bst.targets[0]] = bst.rhs

    def _subst_lets(ex: Expr, depth: int = 0) -> Expr:
        if depth > 8:
            return ex
        if isinstance(ex, VarRef) and ex.name in let_defs:
            return _subst_lets(let_defs[ex.name], depth + 1)
        if isinstance(ex, BinOp):
            return BinOp(ex.op, _subst_lets(ex.lhs, depth + 1), _subst_lets(ex.rhs, depth + 1))
        if isinstance(ex, UnaryOp):
            return UnaryOp(ex.op, _subst_lets(ex.arg, depth + 1))
        if isinstance(ex, SafeIdxExpr):
            return SafeIdxExpr(ex.op, _subst_lets(ex.expr, depth + 1), ex.bound_dim)
        return ex

    for bp_idx, bp in enumerate(batch_pars_p4):
        hv = bp.var
        found_g: Optional[Tuple[Expr, Optional[str]]] = None
        valid_stores = True
        for st in all_stores:
            # RHS must not depend directly on `hv` (only on `vec_tgts`, dims, invariant scalars)
            if hv in _free_vars_expr(st.rhs):
                valid_stores = False
                break
            # Must be a simple direct/linear store of a SumVec output (no nonlinear post-op breaking distributivity)
            if isinstance(st.rhs, IndexExpr) and st.rhs.tensor in vec_tgts:
                pass
            elif isinstance(st.rhs, BinOp) and st.rhs.op == "*" and (
                (isinstance(st.rhs.lhs, IndexExpr) and st.rhs.lhs.tensor in vec_tgts and hv not in _free_vars_expr(st.rhs.rhs))
                or (isinstance(st.rhs.rhs, IndexExpr) and st.rhs.rhs.tensor in vec_tgts and hv not in _free_vars_expr(st.rhs.lhs))
            ):
                pass
            else:
                valid_stores = False
                break
            # Find the grouped index matching `floordiv(hv, G)` / `clamp_idx(floordiv(hv, G), Hkv)`
            st_found = False
            for ix in st.indices:
                ix_s = _subst_lets(ix)
                gd = _extract_group_div_from_idx(ix_s, hv)
                if gd is not None:
                    g_e, hkv_b = gd
                    g_fvs = _free_vars_expr(g_e)
                    if hv in g_fvs or q_var in g_fvs or c_var in g_fvs:
                        valid_stores = False
                        break
                    if found_g is None:
                        found_g = (g_e, hkv_b)
                    elif found_g != (g_e, hkv_b):
                        valid_stores = False
                        break
                    st_found = True
                elif hv in _free_vars_expr(ix_s):
                    valid_stores = False
                    break
            if not valid_stores or not st_found:
                valid_stores = False
                break
        if not valid_stores or found_g is None:
            continue

        g_expr, hkv_bound = found_g
        # Verify every contraction's A-tensor prefix is invariant within the group (depends on `hv` ONLY via `g_expr`)
        a_ok = True
        for _, (_, _, _a_t, a_pref, _b_t, _b_pref) in sep_contracts_p4:
            for ax in a_pref:
                if not _expr_uses_var_only_via_group(_subst_lets(ax), hv, g_expr, hkv_bound, set()):
                    a_ok = False
                    break
            if not a_ok:
                break
        if not a_ok:
            continue
        # Verify `pre_stmts` don't break group invariance
        pre_ok = True
        for pst in pre_stmts:
            if isinstance(pst, LetStmt):
                if not _expr_uses_var_only_via_group(_subst_lets(pst.rhs), hv, g_expr, hkv_bound, set()):
                    pre_ok = False
                    break
        if not pre_ok:
            continue
        # Require `hkv_bound` (from `clamp_idx`) or exact dim `Hq` for clean grid launch expression!
        if hkv_bound is not None and hkv_bound in tp.dims:
            return (bp_idx, bp, g_expr, hkv_bound)
        if isinstance(g_expr, VarRef) and (g_expr.name in tp.dims or g_expr.name in tp.input_map):
            return (bp_idx, bp, g_expr, hkv_bound)
        if isinstance(g_expr, NumLit) and int(g_expr.value) >= 1:
            return (bp_idx, bp, g_expr, hkv_bound)
    return None


def _lower_vector_fold(
    tp: TypedProgram,
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    fold_let: LetStmt,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
    hw_info: Optional[GpuHardwareInfo] = None,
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
    is_multi_sumvec = (not is_softmax) and len(minfo.components) >= 2 and all(c == "SumVec" for c in minfo.components)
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

    vec_items: List[Tuple[str, Expr, Optional[Expr]]] = []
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
        vec_items = [(vec_tgt, vec_expr, item_act_expr)]
    elif is_multi_sumvec:
        score_expr = None
        assert isinstance(fold_res_unwrapped, TupleExpr) and len(fold_res_unwrapped.elems) == len(minfo.components)
        for vi_k, el_k in enumerate(fold_res_unwrapped.elems):
            va_k, ve_k = _unwrap_absent_mask(el_k, absent_lets_p4)
            act_k = whole_act_p4 if va_k is None else (
                va_k if whole_act_p4 is None else BinOp("&&", whole_act_p4, va_k)
            )
            vec_items.append((fold_let.targets[vi_k], ve_k, act_k))
        m_tgt, l_tgt = "", ""
        vec_tgt, vec_expr, item_act_expr = vec_items[0]
    else:
        score_expr = None
        vec_act, vec_expr = _unwrap_absent_mask(fold_res_unwrapped, absent_lets_p4)
        item_act_expr = whole_act_p4 if vec_act is None else (
            vec_act if whole_act_p4 is None else BinOp("&&", whole_act_p4, vec_act)
        )
        m_tgt, l_tgt, vec_tgt = "", "", fold_let.targets[0]
        vec_items = [(vec_tgt, vec_expr, item_act_expr)]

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

        # v0.3 Multi-Query FlashAttention-2 CTA Tiling + Tensor Core (Q@K^T & P@V) + cp.async Pipelining!
        p_q = outer_pars[-1]
        batch_pars_p4 = outer_pars[:-1]
        q_var, q_bound = p_q.var, p_q.bound
        req_bq = int(sched.get(f"{p0.node_id}.tile_q", 1))
        v_slice_info = _extract_p4_vec_slice(vec_expr, vec_lets_p4)
        all_v_slices = [_extract_p4_vec_slice(ve, vec_lets_p4) for (_, ve, _) in vec_items]
        pre_depends_on_q = any(
            isinstance(pst, LetStmt) and (q_var in _free_vars_expr(pst.rhs))
            for pst in pre_stmts
        )
        sep_contracts_p4 = [
            (c, _resolve_2axis_contract(tp.contracts[c.node_id], q_var, c_var))
            for c in contracts
        ]
        has_p4_v052 = any(
            tp.contracts[c.node_id].is_sp24
            or tp.contracts[c.node_id].has_operand_view
            or tp.contracts[c.node_id].has_sub_k
            or tp.contracts[c.node_id].has_k_gather
            for c in contracts
        )
        all_c_sep_p4 = (not has_p4_v052) and all(res[0] for _, res in sep_contracts_p4)
        v_slice_ok = (
            v_slice_info is not None
            and q_var not in set().union(*(_free_vars_expr(ix) for ix in v_slice_info[2]))
        )
        all_v_slices_ok = (
            all(
                vs is not None and q_var not in set().union(*(_free_vars_expr(ix) for ix in vs[2]))
                for vs in all_v_slices
            )
            and len({tp.input_map[vs[1]].dtype for vs in all_v_slices if vs is not None}) == 1
        )

        # Check early whether multi-SumVec (e.g. fused dK+dV) qualifies for high-perf 2c reg fast path
        _req_mma_early = str(sched.get(f"{fold.node_id}.mma_mode", "fma"))
        _req_smem_early = str(sched.get(f"{fold.node_id}.smem_prec", "f32"))
        _q_res_early = str(sched.get(f"{fold.node_id}.q_resident", "per_kv"))
        _req_hd_early = int(sched.get(f"{fold.node_id}.head_dim_tile", 64))
        _v_dt_early = tp.input_map[v_slice_info[1]].dtype if v_slice_info is not None else "f32"
        _bc_mq_early = max(16, (bc // 16) * 16)
        _can_p4_bwd_2c_reg = (
            req_bq > 1
            and all_v_slices_ok
            and not pre_depends_on_q
            and all_c_sep_p4
            and (not is_softmax)
            and (_req_mma_early == "tc_mma")
            and (_req_smem_early == "native")
            and (_q_res_early == "reg")
            and (_v_dt_early in ("bf16", "f16"))
            and all(
                tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype == _v_dt_early
                and tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype == _v_dt_early
                for c in contracts
            )
            and (len(sep_contracts_p4) in (1, 2))
            and (len(vec_items) in (1, 2))
            and (len(sep_contracts_p4) == 2 or len(vec_items) == 2)
            and all(vs is not None and vs[0] is not None for vs in all_v_slices)
            and (_bc_mq_early % 16 == 0)
            and (_req_hd_early in (16, 32, 64, 128))
            and len({tp.contracts[c.node_id].k_dim for c in contracts}) == 1
        )

        if req_bq > 1 and ((not is_multi_sumvec and v_slice_ok) or _can_p4_bwd_2c_reg) and not pre_depends_on_q and all_c_sep_p4:
            assert v_slice_info is not None
            v_scale_expr, v_tensor, v_pref_exprs = v_slice_info
            v_dt = tp.input_map[v_tensor].dtype
            bq = max(16, (req_bq // 16) * 16)
            bc_mq = max(16, (bc // 16) * 16)
            warps_mq = bq // 16
            thr_mq = warps_mq * 32
            bd_tile = 64
            wn_o = bd_tile // 8
            wn_s = bc_mq // 8
            bk_qk = 32
            k8_qk = bk_qk // 8
            k8_pv = bc_mq // 8

            req_mma_p4 = str(sched.get(f"{fold.node_id}.mma_mode", "fma"))
            req_smem_p4 = str(sched.get(f"{fold.node_id}.smem_prec", "f32"))
            stages_p4 = max(1, min(3, int(sched.get(f"{fold.node_id}.pipe_stages", 1))))
            cta_order_p4 = str(sched.get(f"{p0.node_id}.cta_order", "row"))
            q_res_p4 = str(sched.get(f"{fold.node_id}.q_resident", "per_kv"))
            p_reuse_p4 = str(sched.get(f"{fold.node_id}.p_reuse", "smem"))
            req_hd_tile = int(sched.get(f"{fold.node_id}.head_dim_tile", 64))
            kv_buf_mode = str(sched.get(f"{fold.node_id}.kv_buf_mode", "pipe_3slab"))
            req_min_ctas = int(sched.get(f"{p0.node_id}.launch_min_ctas", 0))

            is_fp8_p4 = v_dt in ("f8e4m3", "f8e5m2")
            use_tc_p4 = (
                req_mma_p4 == "tc_mma"
                and v_dt in ("bf16", "f16", "f8e4m3", "f8e5m2")
                and all(
                    tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype == v_dt
                    and tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype == v_dt
                    for c in contracts
                )
            )
            use_native_p4 = use_tc_p4 and (req_smem_p4 == "native" or is_fp8_p4)
            use_p4_bwd_2c_reg = _can_p4_bwd_2c_reg and use_native_p4
            use_q_reg_res = (
                use_native_p4
                and (q_res_p4 == "reg")
                and (len(sep_contracts_p4) == 1)
                and (not is_multi_sumvec)
                and (
                    (is_softmax and (v_scale_expr is None))
                    or ((not is_softmax) and (v_scale_expr is not None) and (not is_fp8_p4))
                )
                and (bc_mq % (32 if is_fp8_p4 else 16) == 0)
                and (req_hd_tile in ((64, 128) if is_fp8_p4 else (16, 32, 64, 128)))
            )
            use_q_smem_res = use_native_p4 and (q_res_p4 == "smem") and (not use_q_reg_res) and (not use_p4_bwd_2c_reg) and (not is_fp8_p4)
            use_reg_p_frag = use_native_p4 and (p_reuse_p4 == "reg_frag") and (bc_mq % 16 == 0) and (not is_fp8_p4)
            # The non-`q_resident="reg"` native TC path assumes 2-byte BF16/FP16 elements (`<< 3`, `mma_k=16`).
            # For FP8 without `use_q_reg_res`, fall back cleanly to exact FP32 warp-tiled FMA.
            if is_fp8_p4 and not use_q_reg_res:
                use_tc_p4 = False
                use_native_p4 = False
            elems16_p4 = 16 if is_fp8_p4 else 8
            if use_q_reg_res or use_p4_bwd_2c_reg:
                bd_tile = req_hd_tile
                wn_o = bd_tile // 8
                bk_qk = req_hd_tile
                k8_qk = bk_qk // elems16_p4
            elif use_q_smem_res:
                bk_qk = 64
                k8_qk = bk_qk // elems16_p4
            smem_dt_p4 = v_dt if use_native_p4 else "f32"
            swz_qk = (min(k8_qk, 8) - 1) if (use_native_p4 and k8_qk >= 2 and (k8_qk & (k8_qk - 1)) == 0) else 0
            swz_pv = (k8_pv - 1) if (use_native_p4 and (k8_pv & (k8_pv - 1)) == 0) else 0
            d8_v = bd_tile // elems16_p4
            swz_v_row = (min(d8_v, 8) - 1) if ((use_reg_p_frag or use_q_reg_res or use_p4_bwd_2c_reg) and d8_v >= 2 and (d8_v & (d8_v - 1)) == 0) else 0
            q_cache_stages = 2 if use_q_smem_res else stages_p4
            pack_p_op = (
                "pack_bf16x2" if v_dt == "bf16"
                else ("pack_f16x2" if v_dt == "f16" else f"pack_{v_dt}x4")
            )
            gqa_swizzle_active = (cta_order_p4 == "gqa_swizzle") and bool(batch_pars_p4)

            # Detect automatic in-kernel GQA head-group reduction (eliminates global atomics in dK+dV!)
            req_gqa_fold = str(sched.get(f"{fold.node_id}.gqa_group_fold", "on"))
            gqa_fold_info = (
                _detect_p4_gqa_group_fold(
                    tp, batch_pars_p4, pre_stmts, fold, sep_contracts_p4, post_stmts,
                    {vt for (vt, _, _) in vec_items}, q_var, c_var,
                )
                if (use_p4_bwd_2c_reg and req_gqa_fold != "off") else None
            )

            # Batch dimensions on blockIdx.y (or blockIdx.x under gqa_swizzle for L2 KV sharing!)
            batch_bidx = "blockIdx.x" if gqa_swizzle_active else "blockIdx.y"
            gqa_fold_bp_var: Optional[str] = None
            gqa_fold_bp_bound: Optional[str] = None
            gqa_fold_hkv_bound: Optional[str] = None
            gqa_fold_g_expr: Optional[Expr] = None
            if batch_pars_p4:
                eff_batch_bounds: List[Tuple[str, KExpr, str]] = []
                for bi_p4, bp in enumerate(batch_pars_p4):
                    if gqa_fold_info is not None and bi_p4 == gqa_fold_info[0]:
                        _, bp_g, g_expr_f, hkv_b_f = gqa_fold_info
                        gqa_fold_bp_var = bp_g.var
                        gqa_fold_bp_bound = bp_g.bound
                        gqa_fold_hkv_bound = hkv_b_f
                        gqa_fold_g_expr = g_expr_f
                        if hkv_b_f is not None:
                            eff_batch_bounds.append(("_gqa_grp", KVar(hkv_b_f), hkv_b_f))
                        else:
                            g_str_f = g_expr_f.name if isinstance(g_expr_f, VarRef) else str(int(g_expr_f.value))
                            g_k_f = _lower_expr(g_expr_f, tp, {}, {}, False)
                            g_pos_k = KSelect(KBinOp(">", g_k_f, KLit(0, "i32")), g_k_f, KLit(1, "i32"))
                            b_k_f = KBinOp("/", KBinOp("+", KVar(bp_g.bound), KBinOp("-", g_pos_k, KLit(1, "i32"))), g_pos_k)
                            eff_batch_bounds.append(("_gqa_grp", b_k_f, f"(({bp_g.bound} + ({g_str_f}) - 1) / ({g_str_f}))"))
                    else:
                        eff_batch_bounds.append((bp.var, KVar(bp.bound), bp.bound))
                if len(eff_batch_bounds) == 1:
                    b_vn, b_ke, b_gs = eff_batch_bounds[0]
                    body.append(KDeclScalar(b_vn, "i32", KVar(batch_bidx)))
                    body.append(KEarlyReturn(KBinOp(">=", KVar(b_vn), b_ke), uniformity="ctaUniform"))
                    batch_grid_expr = b_gs
                else:
                    tot_bp: KExpr = eff_batch_bounds[0][1]
                    for _, b_ke, _ in eff_batch_bounds[1:]:
                        tot_bp = KBinOp("*", tot_bp, b_ke)
                    body.append(KDeclScalar("_flat_by", "i32", KVar(batch_bidx)))
                    body.append(KDeclScalar("_total_by", "i32", tot_bp))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("_flat_by"), KVar("_total_by")), uniformity="ctaUniform"))
                    body.append(KDeclScalar("_rem_by", "i32", KVar("_flat_by")))
                    for b_vn, b_ke, _ in reversed(eff_batch_bounds[1:]):
                        body.append(KDeclScalar(b_vn, "i32", KBinOp("%", KVar("_rem_by"), b_ke)))
                        body.append(KAssign(KVar("_rem_by"), KBinOp("/", KVar("_rem_by"), b_ke)))
                    body.append(KDeclScalar(eff_batch_bounds[0][0], "i32", KVar("_rem_by")))
                    batch_grid_expr = " * ".join(b_gs for _, _, b_gs in eff_batch_bounds)
                if gqa_fold_info is not None:
                    assert gqa_fold_bp_var is not None and gqa_fold_bp_bound is not None and gqa_fold_g_expr is not None
                    g_raw_k = _lower_expr(gqa_fold_g_expr, tp, {}, {}, False)
                    body.append(KDeclScalar("_gqa_g", "i32", KSelect(KBinOp(">", g_raw_k, KLit(0, "i32")), g_raw_k, KLit(1, "i32"))))
                    body.append(KDeclScalar("_gqa_h_beg", "i32", KBinOp("*", KVar("_gqa_grp"), KVar("_gqa_g"))))
                    if gqa_fold_hkv_bound is not None:
                        _g_next = KBinOp("+", KVar("_gqa_h_beg"), KVar("_gqa_g"))
                        _g_clamped = KSelect(KBinOp("<", _g_next, KVar(gqa_fold_bp_bound)), _g_next, KVar(gqa_fold_bp_bound))
                        body.append(KDeclScalar(
                            "_gqa_h_end", "i32",
                            KSelect(
                                KBinOp("==", KVar("_gqa_grp"), KBinOp("-", KVar(gqa_fold_hkv_bound), KLit(1, "i32"))),
                                KVar(gqa_fold_bp_bound),
                                _g_clamped,
                            ),
                        ))
                    else:
                        _g_next = KBinOp("+", KVar("_gqa_h_beg"), KVar("_gqa_g"))
                        body.append(KDeclScalar(
                            "_gqa_h_end", "i32",
                            KSelect(KBinOp("<", _g_next, KVar(gqa_fold_bp_bound)), _g_next, KVar(gqa_fold_bp_bound)),
                        ))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("_gqa_h_beg"), KVar("_gqa_h_end")), uniformity="ctaUniform"))
                    body.append(KDeclScalar(gqa_fold_bp_var, "i32", KVar("_gqa_h_beg")))
            else:
                batch_grid_expr = "1"
            grid_y_p4 = batch_grid_expr

            body.append(KDeclScalar("tid", "i32", KVar("threadIdx.x")))
            body.append(KDeclScalar("wid", "i32", KBinOp(">>", KVar("tid"), KLit(5, "i32"))))
            body.append(KDeclScalar("lane", "i32", KBinOp("&", KVar("tid"), KLit(31, "i32"))))
            body.append(KDeclScalar("mg", "i32", KBinOp(">>", KVar("lane"), KLit(2, "i32"))))
            body.append(KDeclScalar("mt", "i32", KBinOp("&", KVar("lane"), KLit(3, "i32"))))
            for pst in pre_stmts:
                if isinstance(pst, LetStmt):
                    body.append(KDeclScalar(pst.targets[0], _infer_ml_scalar_dtype(pst.rhs, tp), _lower_expr(pst.rhs, tp, {}, {}, fast_math)))

            # ================================================================
            # P1-8 Pattern-4 High-Performance 2-Contract / Multi-SumVec(D) Fast Path
            # (`q_resident="reg"` for FlashAttention Backward dQ & Fused dK+dV!):
            #   - Register-resident A-fragments (`_q_frag_0`, `_q_frag_1`, zero sQ SMEM!)
            #   - Zero-copy SMEM aliasing when SumVec value tensor matches a contraction B-tensor
            #   - 1-stage (`sync_2slab`) or 2-stage (`pipe_3slab`/`dbl_4slab`) cp.async pipeline
            #   - Causal / sliding-window / disjoint-union IntervalSkip + per-warp bounds
            #   - Hoisted q-invariant loads (`LSE`/`Delta` in dQ) & shared c-loads (in dK+dV)
            #   - Automatic in-kernel GQA head-group reduction (ZERO global atomics!)
            #   - Packed 32-bit bf16x2/f16x2 output stores (read-add-write for folded scatter_add)
            # ================================================================
            if use_p4_bwd_2c_reg:
                num_c2 = len(sep_contracts_p4)
                num_v2 = len(vec_items)
                v_slices_2: List[Tuple[Expr, str, List[Expr]]] = [
                    (vs[0], vs[1], vs[2]) for vs in all_v_slices if vs is not None and vs[0] is not None
                ]
                # Separate pure fold-body lets that don't depend on q_var, c_var, or contracts
                # (e.g. `let hkv = clamp_idx(floordiv(hq, gqa_groups), Hkv)`), hoist before _Qh/_Kh!
                fold_c_dep_2: Set[str] = set()
                for bst in fold.body_stmts:
                    if isinstance(bst, LetStmt) and len(bst.targets) == 1:
                        if find_contracts_in_expr(bst.rhs) or (_free_vars_expr(bst.rhs) & fold_c_dep_2):
                            fold_c_dep_2.add(bst.targets[0])
                fold_qc_dep_2: Set[str] = {q_var, c_var} | fold_c_dep_2
                for _ in range(len(fold.body_stmts)):
                    for bst in fold.body_stmts:
                        if isinstance(bst, LetStmt) and len(bst.targets) == 1:
                            if _free_vars_expr(bst.rhs) & fold_qc_dep_2:
                                fold_qc_dep_2.add(bst.targets[0])
                hoisted_fold_inv_lets_2: List[LetStmt] = []
                hoisted_fold_inv_names_2: Set[str] = set()
                for bst in fold.body_stmts:
                    if (
                        isinstance(bst, LetStmt) and len(bst.targets) == 1
                        and bst.targets[0] not in skip_scalar_lets_p4
                        and bst.targets[0] not in fold_qc_dep_2
                    ):
                        hoisted_fold_inv_lets_2.append(bst)
                        hoisted_fold_inv_names_2.add(bst.targets[0])
                        body.append(KDeclScalar(
                            bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp),
                            _lower_expr(bst.rhs, tp, {}, {}, fast_math),
                        ))

                def _analyze_p4_row_hoist_2(
                    shape: List[str], pref_exprs: List[Expr], row_var: str, other_var: str, col_dim: str
                ) -> Tuple[bool, Optional[int], KExpr]:
                    match_axes = [
                        ax for ax, ix in enumerate(pref_exprs)
                        if isinstance(ix, VarRef) and ix.name == row_var
                    ]
                    if len(match_axes) != 1:
                        return False, None, KVar(col_dim)
                    r_ax = match_axes[0]
                    for ax, ix in enumerate(pref_exprs):
                        if ax == r_ax:
                            continue
                        fvs = _free_vars_expr(ix)
                        if row_var in fvs or (other_var and other_var in fvs):
                            return False, None, KVar(col_dim)
                    stride_e: KExpr = KVar(shape[r_ax + 1])
                    for d_nm in shape[r_ax + 2 :]:
                        stride_e = KBinOp("*", stride_e, KVar(d_nm))
                    return True, r_ax, stride_e

                swz_qk_b = swz_qk.bit_length() if swz_qk > 0 else 0
                swz_vr_b = swz_v_row.bit_length() if swz_v_row > 0 else 0
                swz_k_s = SwizzleSpec(B=swz_qk_b, M=3, S=swz_qk_b, slab_elems=bc_mq * bk_qk, width_bytes=16, active_lanes=8, row_stride=bk_qk) if swz_qk > 0 else None
                swz_a_s = SwizzleSpec(B=swz_qk_b, M=3, S=swz_qk_b, slab_elems=bq * bk_qk, width_bytes=16, active_lanes=8, row_stride=bk_qk) if swz_qk > 0 else None
                swz_v_s = SwizzleSpec(B=swz_vr_b, M=3, S=swz_vr_b, slab_elems=bc_mq * bd_tile, width_bytes=16, active_lanes=8, row_stride=bd_tile) if swz_v_row > 0 else None
                sk_stages_2 = 1 if kv_buf_mode == "sync_2slab" else 2
                # Register-pressure relief for fused 2-output D=128 (dK+dV): stage A_0 (K) and A_1 (V)
                # in swizzled SMEM (loaded ONCE before the KV loop, matching FA2's flash_bwd_kernel.h!)
                # -> frees 64 registers so O_acc_0 (dK) + O_acc_1 (dV) stay 100% register-resident with ZERO SPILLS!
                a_in_smem_2: List[bool] = [
                    (num_v2 >= 2 and bd_tile >= 128)
                    for _ci_idx in range(num_c2)
                ]

                # Check zero-copy SMEM aliasing: if vec_item vi's (v_tensor, v_pref) matches contract ci's (b_t, b_pref)
                # and ci.k_dim == vdim, reuse sK_{c_ci} directly (ZERO extra sV SMEM allocation & ZERO redundant cp.async!)
                v_alias_c: List[Optional[int]] = []
                for vi_idx, (_, vt_i, vp_i) in enumerate(v_slices_2):
                    matched_ci: Optional[int] = None
                    for ci_idx, (c_node_i, (_, _, _at_i, _ap_i, bt_i, bp_i)) in enumerate(sep_contracts_p4):
                        if (
                            bt_i == vt_i
                            and bp_i == vp_i
                            and tp.contracts[c_node_i.node_id].k_dim == vdim
                        ):
                            matched_ci = ci_idx
                            break
                    v_alias_c.append(matched_ci)

                # Declare SMEM slabs: sK_{c_node} for each contract, sA_{ci} for SMEM-staged A, plus sV_{vi} ONLY for unaliased vec_items!
                for ci_idx, (c_node_i, (_, _, at_i, _ap_i, bt_i, _bp_i)) in enumerate(sep_contracts_p4):
                    ci_obj = tp.contracts[c_node_i.node_id]
                    if a_in_smem_2[ci_idx]:
                        body.append(KDeclSmem(f"sA_{c_node_i.node_id}", v_dt, elems_per_stage=bq * bk_qk, stages=1, swizzle=swz_a_s, dynamic=True))
                    body.append(KDeclSmem(f"sK_{c_node_i.node_id}", v_dt, elems_per_stage=bc_mq * bk_qk, stages=sk_stages_2, swizzle=swz_k_s, dynamic=True))
                    body.append(KDeclScalar(
                        f"al_q_{ci_idx}", "bool",
                        KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){at_i}"), KLit(15, "u64")), KLit(0, "u64")),
                               KBinOp("==", KBinOp("&", KVar(ci_obj.k_dim), KLit(7, "i32")), KLit(0, "i32"))),
                    ))
                    body.append(KDeclScalar(
                        f"al_k_{ci_idx}", "bool",
                        KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){bt_i}"), KLit(15, "u64")), KLit(0, "u64")),
                               KBinOp("==", KBinOp("&", KVar(ci_obj.k_dim), KLit(7, "i32")), KLit(0, "i32"))),
                    ))
                for vi_idx, (_, vt_i, _) in enumerate(v_slices_2):
                    if v_alias_c[vi_idx] is None:
                        body.append(KDeclSmem(f"sV_{vi_idx}", v_dt, elems_per_stage=bc_mq * bd_tile, stages=sk_stages_2, swizzle=swz_v_s, dynamic=True))
                        body.append(KDeclScalar(
                            f"al_v_{vi_idx}", "bool",
                            KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){vt_i}"), KLit(15, "u64")), KLit(0, "u64")),
                                   KBinOp("==", KBinOp("&", KVar(vdim), KLit(7, "i32")), KLit(0, "i32"))),
                        ))

                # Collect packable 32-bit bf16x2/f16x2 epilogue output stores (declare `_al_o` & `_Oh` INSIDE epilogue
                # AFTER the hot KV loop so output pointers never waste registers during the inner loop!)
                packable_par_stores_2: Dict[Tuple[int, int], StoreStmt] = {}
                packable_o_hoist_meta_2: Dict[Tuple[int, int], Tuple[bool, Optional[int], KExpr]] = {}
                for pi, pst in enumerate(post_stmts):
                    if isinstance(pst, ParStmt):
                        for si_in, ist in enumerate(pst.body):
                            if not isinstance(ist, StoreStmt):
                                continue
                            op_out = tp.output_map[ist.target]
                            can_non_atomic_out = (not ist.is_atomic) or (gqa_fold_info is not None)
                            if (
                                op_out.dtype in ("bf16", "f16")
                                and can_non_atomic_out
                                and len(ist.indices) >= 1
                                and isinstance(ist.indices[-1], VarRef)
                                and ist.indices[-1].name == pst.var
                                and all(pst.var not in _free_vars_expr(ix) for ix in ist.indices[:-1])
                            ):
                                packable_par_stores_2[(pi, si_in)] = ist
                                packable_o_hoist_meta_2[(pi, si_in)] = _analyze_p4_row_hoist_2(
                                    op_out.shape, ist.indices[:-1], q_var, c_var, vdim
                                )

                # Hoist A-tensor base pointers `_Qh_{ci}` ONCE at CTA entry (invariant across GQA group too!)
                log2_k8 = k8_qk.bit_length() - 1
                log2_d8 = d8_v.bit_length() - 1
                k_unroll = min(8, max(1, (bc_mq * k8_qk) // thr_mq))
                v_unroll = min(8, max(1, (bc_mq * d8_v) // thr_mq))
                c0_kdim = tp.contracts[sep_contracts_p4[0][0].node_id].k_dim

                q_hoist_meta: List[Tuple[bool, str, KExpr, str, List[str], List[Expr]]] = []
                for ci_idx, (c_node_i, (_, _, at_i, ap_i, _bt_i, _bp_i)) in enumerate(sep_contracts_p4):
                    a_sh = tp.input_map[at_i].shape
                    q_hok, q_rax, q_rs_raw = _analyze_p4_row_hoist_2(a_sh, ap_i, q_var, c_var, c0_kdim)
                    q_pnm = f"_Qh_{ci_idx}" if q_hok else at_i
                    q_rs_e: KExpr = KVar(c0_kdim)
                    if q_hok and q_rax is not None:
                        ap_zero = _lower_prefix_kexprs(ap_i, tp, {q_var: KLit(0, "i32")}, fast_math) + [KLit(0, "i32")]
                        body.append(KDeclPtr(q_pnm, at_i, _u64_offset(a_sh, ap_zero), v_dt, is_const=True))
                        if q_rax < len(ap_i) - 1:
                            body.append(KDeclScalar(f"_q_rstride_{ci_idx}", "i32", q_rs_raw))
                            q_rs_e = KVar(f"_q_rstride_{ci_idx}")
                    q_hoist_meta.append((q_hok, q_pnm, q_rs_e, at_i, a_sh, ap_i))

                # B-tensor & unaliased V-tensor hoisting metadata (hoisted inside GQA loop if gqa_fold_info else at CTA entry!)
                k_hoist_meta: List[Tuple[bool, Optional[int], KExpr, str, List[str], List[Expr], str]] = []
                for ci_idx, (c_node_i, (_, _, _at_i, _ap_i, bt_i, bp_i)) in enumerate(sep_contracts_p4):
                    b_sh = tp.input_map[bt_i].shape
                    k_hok, k_rax, k_rs_raw = _analyze_p4_row_hoist_2(b_sh, bp_i, c_var, q_var, c0_kdim)
                    k_hoist_meta.append((k_hok, k_rax, k_rs_raw, bt_i, b_sh, bp_i, c_node_i.node_id))

                v_hoist_meta: List[Tuple[bool, Optional[int], KExpr, str, List[str], List[Expr]]] = []
                for vi_idx, (_, vt_i, vp_i) in enumerate(v_slices_2):
                    v_sh = tp.input_map[vt_i].shape
                    v_hok, v_rax, v_rs_raw = _analyze_p4_row_hoist_2(v_sh, vp_i, c_var, q_var, vdim)
                    v_hoist_meta.append((v_hok, v_rax, v_rs_raw, vt_i, v_sh, vp_i))

                def _emit_kh_vh_decls() -> List[KStmt]:
                    decls: List[KStmt] = []
                    for ci_idx, (k_hok, k_rax, k_rs_raw, bt_i, b_sh, bp_i, _) in enumerate(k_hoist_meta):
                        if k_hok and k_rax is not None:
                            bp_zero = _lower_prefix_kexprs(bp_i, tp, {c_var: KLit(0, "i32")}, fast_math) + [KLit(0, "i32")]
                            decls.append(KDeclPtr(f"_Kh_{ci_idx}", bt_i, _u64_offset(b_sh, bp_zero), v_dt, is_const=True))
                            if k_rax < len(bp_i) - 1:
                                decls.append(KDeclScalar(f"_k_rstride_{ci_idx}", "i32", k_rs_raw))
                    for vi_idx, (v_hok, v_rax, v_rs_raw, vt_i, v_sh, vp_i) in enumerate(v_hoist_meta):
                        if v_alias_c[vi_idx] is None and v_hok and v_rax is not None:
                            vp_zero = _lower_prefix_kexprs(vp_i, tp, {c_var: KLit(0, "i32")}, fast_math) + [KLit(0, "i32")]
                            decls.append(KDeclPtr(f"_Vh_{vi_idx}", vt_i, _u64_offset(v_sh, vp_zero), v_dt, is_const=True))
                            if v_rax < len(vp_i) - 1:
                                decls.append(KDeclScalar(f"_v_rstride_{vi_idx}", "i32", v_rs_raw))
                    for cl_idx, (cl_hok, ct_i, c_sh, cp_i, c_dt) in enumerate(c_load_hoist_meta):
                        if cl_hok:
                            cp_zero = _lower_prefix_kexprs(cp_i, tp, {}, fast_math) + [KLit(0, "i32")]
                            decls.append(KDeclPtr(f"_Ch_ptr_{cl_idx}", ct_i, _u64_offset(c_sh, cp_zero), c_dt, is_const=True))
                    return decls

                def _k_off_2(ci_idx: int, gkv_e: KExpr, gk_e: KExpr) -> KExpr:
                    k_hok, k_rax, _, _, b_sh, bp_i, _ = k_hoist_meta[ci_idx]
                    if k_hok and k_rax is not None:
                        rs_e = KVar(f"_k_rstride_{ci_idx}") if k_rax < len(bp_i) - 1 else KVar(c0_kdim)
                        return KBinOp("+", KBinOp("*", gkv_e, rs_e), gk_e)
                    return _u64_offset(b_sh, _lower_prefix_kexprs(bp_i, tp, {c_var: gkv_e}, fast_math) + [gk_e])

                def _v_off_2(vi_idx: int, vkv_e: KExpr, vd_e: KExpr) -> KExpr:
                    v_hok, v_rax, _, _, v_sh, vp_i = v_hoist_meta[vi_idx]
                    if v_hok and v_rax is not None:
                        rs_e = KVar(f"_v_rstride_{vi_idx}") if v_rax < len(vp_i) - 1 else KVar(vdim)
                        return KBinOp("+", KBinOp("*", vkv_e, rs_e), vd_e)
                    return _u64_offset(v_sh, _lower_prefix_kexprs(vp_i, tp, {c_var: vkv_e}, fast_math) + [vd_e])

                def _emit_load_q_reg_2(ci_idx: int) -> List[KStmt]:
                    q_hok, q_pnm, q_rs_e, _at_i, a_sh, ap_i = q_hoist_meta[ci_idx]
                    q_al_b: List[KStmt] = []
                    q_un_b: List[KStmt] = []
                    for kt_i in range(bk_qk // 16):
                        ka_e = KBinOp("+", KLit(kt_i * 16, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                        kb_e = KBinOp("+", ka_e, KLit(8, "i32"))
                        for sub_idx, (row_v, row_off_v, col_e) in enumerate((
                            ("_qr0", "_q_off0", ka_e),
                            ("_qr1", "_q_off1", ka_e),
                            ("_qr0", "_q_off0", kb_e),
                            ("_qr1", "_q_off1", kb_e),
                        )):
                            in_b = KBinOp("&&", KBinOp("<", KVar(row_v), KVar(q_bound)), KBinOp("<", col_e, KVar(c0_kdim)))
                            q_al_b.append(KAssign(
                                KArrayRef(f"_q_frag_{ci_idx}", [KLit(kt_i, "i32"), KLit(sub_idx, "i32")]),
                                KSelect(in_b, KLoadGmem(q_pnm, KBinOp("+", KVar(row_off_v), col_e), dtype="u16x2_raw", use_i32_offset=q_hok), KLit(0, "i32")),
                            ))
                            lo_v = KSelect(in_b, KLoadGmem(q_pnm, KBinOp("+", KVar(row_off_v), col_e), dtype="u16_raw", use_i32_offset=q_hok), KLit(0, "i32"))
                            hi_v = KSelect(
                                KBinOp("&&", KBinOp("<", KVar(row_v), KVar(q_bound)), KBinOp("<", KBinOp("+", col_e, KLit(1, "i32")), KVar(c0_kdim))),
                                KLoadGmem(q_pnm, KBinOp("+", KVar(row_off_v), KBinOp("+", col_e, KLit(1, "i32"))), dtype="u16_raw", use_i32_offset=q_hok),
                                KLit(0, "i32"),
                            )
                            q_un_b.append(KAssign(
                                KArrayRef(f"_q_frag_{ci_idx}", [KLit(kt_i, "i32"), KLit(sub_idx, "i32")]),
                                KBinOp("|", lo_v, KBinOp("<<", hi_v, KLit(16, "i32"))),
                            ))
                    ap_r0 = _lower_prefix_kexprs(ap_i, tp, {q_var: KVar("_qr0")}, fast_math)
                    ap_r1 = _lower_prefix_kexprs(ap_i, tp, {q_var: KVar("_qr1")}, fast_math)
                    q_off_decls = (
                        [
                            KDeclScalar("_q_off0", "i32", KBinOp("*", KVar("_qr0"), q_rs_e)),
                            KDeclScalar("_q_off1", "i32", KBinOp("*", KVar("_qr1"), q_rs_e)),
                        ] if q_hok else [
                            KDeclScalar("_q_off0", "u64", _u64_offset(a_sh, ap_r0 + [KLit(0, "i32")])),
                            KDeclScalar("_q_off1", "u64", _u64_offset(a_sh, ap_r1 + [KLit(0, "i32")])),
                        ]
                    )
                    return [KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=[
                        KDeclScalar("_qr0", "i32", KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KVar("mg")))),
                        KDeclScalar("_qr1", "i32", KBinOp("+", KVar("_qr0"), KLit(8, "i32"))),
                        *q_off_decls,
                        KIf(KVar(f"al_q_{ci_idx}"), uniformity="ctaUniform", then_body=q_al_b, else_body=q_un_b),
                    ])]

                def _emit_cp_k_2(ci_idx: int, c_base_e: KExpr, k_base_e: KExpr, sl_e: KExpr, seg_hi_e: KExpr) -> List[KStmt]:
                    k_hok, _, _, bt_i, _, _, cid_i = k_hoist_meta[ci_idx]
                    k_pnm = f"_Kh_{ci_idx}" if k_hok else bt_i
                    fast_cond = KBinOp(
                        "&&", KVar(f"al_k_{ci_idx}"),
                        KBinOp("&&", KBinOp("<=", KBinOp("+", c_base_e, KLit(bc_mq, "i32")), seg_hi_e),
                               KBinOp("<=", KBinOp("+", k_base_e, KLit(bk_qk, "i32")), KVar(c0_kdim))),
                    )
                    gk_init = KBinOp("<<", KVar("k8_i"), KLit(3, "i32")) if (isinstance(k_base_e, KLit) and k_base_e.value == 0) else KBinOp("+", k_base_e, KBinOp("<<", KVar("k8_i"), KLit(3, "i32")))
                    fast_loop = KLoop("idx", KVar("tid"), KLit(bc_mq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("c_i", "i32", KBinOp(">>", KVar("idx"), KLit(log2_k8, "i32"))),
                        KDeclScalar("k8_i", "i32", KBinOp("&", KVar("idx"), KLit(k8_qk - 1, "i32"))),
                        KDeclScalar("_gkv", "i32", KBinOp("+", c_base_e, KVar("c_i"))),
                        KDeclScalar("_gk", "i32", gk_init),
                        KAsyncCopyG2S(
                            f"sK_{cid_i}", sl_e, KVar("c_i"), KVar("k8_i"),
                            k_pnm, _k_off_2(ci_idx, KVar("_gkv"), KVar("_gk")),
                            KLit(True, "bool"), KVar("_gk"), KVar(c0_kdim),
                            v_dt, bk_qk, swz_qk, f"al_k_{ci_idx}", thr_mq, bc_mq * k8_qk, unpredicated=True, use_i32_offset=k_hok,
                        ),
                    ], unroll=k_unroll)
                    slow_loop = KLoop("idx", KVar("tid"), KLit(bc_mq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("c_i", "i32", KBinOp(">>", KVar("idx"), KLit(log2_k8, "i32"))),
                        KDeclScalar("k8_i", "i32", KBinOp("&", KVar("idx"), KLit(k8_qk - 1, "i32"))),
                        KDeclScalar("_gkv", "i32", KBinOp("+", c_base_e, KVar("c_i"))),
                        KDeclScalar("_gk", "i32", gk_init),
                        KAsyncCopyG2S(
                            f"sK_{cid_i}", sl_e, KVar("c_i"), KVar("k8_i"),
                            k_pnm, _k_off_2(ci_idx, KVar("_gkv"), KVar("_gk")),
                            KBinOp("<", KVar("_gkv"), seg_hi_e), KVar("_gk"), KVar(c0_kdim),
                            v_dt, bk_qk, swz_qk, f"al_k_{ci_idx}", thr_mq, bc_mq * k8_qk, unpredicated=False, use_i32_offset=k_hok,
                        ),
                    ])
                    return [KIf(fast_cond, uniformity="ctaUniform", then_body=[fast_loop], else_body=[slow_loop])]

                def _emit_cp_v_2(vi_idx: int, c_base_e: KExpr, d_base_e: KExpr, sl_e: KExpr, seg_hi_e: KExpr) -> List[KStmt]:
                    v_hok, _, _, vt_i, _, _ = v_hoist_meta[vi_idx]
                    v_pnm = f"_Vh_{vi_idx}" if v_hok else vt_i
                    fast_cond = KBinOp(
                        "&&", KVar(f"al_v_{vi_idx}"),
                        KBinOp("&&", KBinOp("<=", KBinOp("+", c_base_e, KLit(bc_mq, "i32")), seg_hi_e),
                               KBinOp("<=", KBinOp("+", d_base_e, KLit(bd_tile, "i32")), KVar(vdim))),
                    )
                    fast_loop = KLoop("idx", KVar("tid"), KLit(bc_mq * d8_v, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("_vj", "i32", KBinOp(">>", KVar("idx"), KLit(log2_d8, "i32"))),
                        KDeclScalar("_vd8", "i32", KBinOp("&", KVar("idx"), KLit(d8_v - 1, "i32"))),
                        KDeclScalar("_vkv", "i32", KBinOp("+", c_base_e, KVar("_vj"))),
                        KDeclScalar("_vd", "i32", KBinOp("+", d_base_e, KBinOp("<<", KVar("_vd8"), KLit(3, "i32")))),
                        KAsyncCopyG2S(
                            f"sV_{vi_idx}", sl_e, KVar("_vj"), KVar("_vd8"),
                            v_pnm, _v_off_2(vi_idx, KVar("_vkv"), KVar("_vd")),
                            KLit(True, "bool"), KVar("_vd"), KVar(vdim),
                            v_dt, bd_tile, swz_v_row, f"al_v_{vi_idx}", thr_mq, bc_mq * d8_v, unpredicated=True, use_i32_offset=v_hok,
                        ),
                    ], unroll=v_unroll)
                    slow_loop = KLoop("idx", KVar("tid"), KLit(bc_mq * d8_v, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("_vj", "i32", KBinOp(">>", KVar("idx"), KLit(log2_d8, "i32"))),
                        KDeclScalar("_vd8", "i32", KBinOp("&", KVar("idx"), KLit(d8_v - 1, "i32"))),
                        KDeclScalar("_vkv", "i32", KBinOp("+", c_base_e, KVar("_vj"))),
                        KDeclScalar("_vd", "i32", KBinOp("+", d_base_e, KBinOp("<<", KVar("_vd8"), KLit(3, "i32")))),
                        KAsyncCopyG2S(
                            f"sV_{vi_idx}", sl_e, KVar("_vj"), KVar("_vd8"),
                            v_pnm, _v_off_2(vi_idx, KVar("_vkv"), KVar("_vd")),
                            KBinOp("<", KVar("_vkv"), seg_hi_e), KVar("_vd"), KVar(vdim),
                            v_dt, bd_tile, swz_v_row, f"al_v_{vi_idx}", thr_mq, bc_mq * d8_v, unpredicated=False, use_i32_offset=v_hok,
                        ),
                    ])
                    return [KIf(fast_cond, uniformity="ctaUniform", then_body=[fast_loop], else_body=[slow_loop])]

                def _emit_cp_all_kv_2(c_base_e: KExpr, d_base_e: KExpr, sl_e: KExpr, seg_hi_e: KExpr) -> List[KStmt]:
                    cp_s: List[KStmt] = []
                    for ci_idx in range(num_c2):
                        cp_s.extend(_emit_cp_k_2(ci_idx, c_base_e, KLit(0, "i32"), sl_e, seg_hi_e))
                    for vi_idx in range(num_v2):
                        if v_alias_c[vi_idx] is None:
                            cp_s.extend(_emit_cp_v_2(vi_idx, c_base_e, d_base_e, sl_e, seg_hi_e))
                    return cp_s

                # Identify q_var-only IndexExpr loads inside fold body/scales (e.g. LSE[b,h,q], Delta[b,h,q] in dQ)
                # so they are hoisted ONCE per half_i outside the entire KV loop (32x fewer GMEM loads!)
                q_only_loads_2: List[Tuple[str, IndexExpr]] = []
                q_only_seen_2: Dict[str, str] = {}
                def _collect_q_only_loads(ex: Expr) -> None:
                    if isinstance(ex, IndexExpr) and all(ix is not None for ix in ex.indices):
                        fvs = _free_vars_expr(ex)
                        if (
                            q_var in fvs
                            and c_var not in fvs
                            and not (fvs & fold_c_dep_2)
                            and (gqa_fold_bp_var is None or gqa_fold_bp_var not in fvs)
                            and all(v not in hoisted_fold_inv_names_2 or True for v in fvs)
                            and ex.tensor in tp.input_map
                        ):
                            rk = repr(ex)
                            if rk not in q_only_seen_2:
                                nm = f"_qh_ld_{len(q_only_loads_2)}"
                                q_only_seen_2[rk] = nm
                                q_only_loads_2.append((nm, ex))
                            return
                    if isinstance(ex, BinOp):
                        _collect_q_only_loads(ex.lhs); _collect_q_only_loads(ex.rhs)
                    elif isinstance(ex, UnaryOp):
                        _collect_q_only_loads(ex.arg)
                    elif isinstance(ex, MaskExpr):
                        _collect_q_only_loads(ex.cond); _collect_q_only_loads(ex.true_val); _collect_q_only_loads(ex.false_val)

                for bst in fold.body_stmts:
                    if isinstance(bst, LetStmt) and bst.targets[0] not in skip_scalar_lets_p4 and bst.targets[0] not in hoisted_fold_inv_names_2:
                        _collect_q_only_loads(bst.rhs)
                for (vs_e, _, _) in v_slices_2:
                    _collect_q_only_loads(vs_e)

                def _subst_q_loads_expr(ex: Expr, half_idx: int) -> Expr:
                    if isinstance(ex, IndexExpr) and repr(ex) in q_only_seen_2:
                        return VarRef(f"{q_only_seen_2[repr(ex)]}_{half_idx}")
                    if isinstance(ex, BinOp):
                        return BinOp(ex.op, _subst_q_loads_expr(ex.lhs, half_idx), _subst_q_loads_expr(ex.rhs, half_idx))
                    if isinstance(ex, UnaryOp):
                        return UnaryOp(ex.op, _subst_q_loads_expr(ex.arg, half_idx))
                    if isinstance(ex, MaskExpr):
                        return MaskExpr(
                            _subst_q_loads_expr(ex.cond, half_idx),
                            _subst_q_loads_expr(ex.true_val, half_idx),
                            _subst_q_loads_expr(ex.false_val, half_idx),
                        )
                    return ex

                # Also detect c_var-only IndexExpr loads (e.g. LSE[b,hq,q], Delta[b,hq,q] in dK+dV)
                # so they are loaded ONCE per (tn_i, sc_i) and reused across BOTH half_i=0 and half_i=1!
                c_only_loads_2: List[Tuple[str, IndexExpr]] = []
                c_only_seen_2: Dict[str, str] = {}
                def _collect_c_only_loads(ex: Expr) -> None:
                    if isinstance(ex, IndexExpr) and all(ix is not None for ix in ex.indices):
                        fvs = _free_vars_expr(ex)
                        if (
                            c_var in fvs
                            and q_var not in fvs
                            and not (fvs & fold_c_dep_2)
                            and ex.tensor in tp.input_map
                        ):
                            rk = repr(ex)
                            if rk not in c_only_seen_2:
                                nm = f"_ch_ld_{len(c_only_loads_2)}"
                                c_only_seen_2[rk] = nm
                                c_only_loads_2.append((nm, ex))
                            return
                    if isinstance(ex, BinOp):
                        _collect_c_only_loads(ex.lhs); _collect_c_only_loads(ex.rhs)
                    elif isinstance(ex, UnaryOp):
                        _collect_c_only_loads(ex.arg)
                    elif isinstance(ex, MaskExpr):
                        _collect_c_only_loads(ex.cond); _collect_c_only_loads(ex.true_val); _collect_c_only_loads(ex.false_val)

                for bst in fold.body_stmts:
                    if isinstance(bst, LetStmt) and bst.targets[0] not in skip_scalar_lets_p4 and bst.targets[0] not in hoisted_fold_inv_names_2:
                        _collect_c_only_loads(bst.rhs)
                for (vs_e, _, _) in v_slices_2:
                    _collect_c_only_loads(vs_e)

                def _subst_c_loads_expr(ex: Expr) -> Expr:
                    if isinstance(ex, IndexExpr) and repr(ex) in c_only_seen_2:
                        return VarRef(c_only_seen_2[repr(ex)])
                    if isinstance(ex, BinOp):
                        return BinOp(ex.op, _subst_c_loads_expr(ex.lhs), _subst_c_loads_expr(ex.rhs))
                    if isinstance(ex, UnaryOp):
                        return UnaryOp(ex.op, _subst_c_loads_expr(ex.arg))
                    if isinstance(ex, MaskExpr):
                        return MaskExpr(
                            _subst_c_loads_expr(ex.cond),
                            _subst_c_loads_expr(ex.true_val),
                            _subst_c_loads_expr(ex.false_val),
                        )
                    return ex

                c_load_hoist_meta: List[Tuple[bool, str, List[str], List[Expr], str]] = []
                for cnm, cex in c_only_loads_2:
                    c_param = tp.input_map[cex.tensor]
                    c_ixs = [ix for ix in cex.indices if ix is not None]
                    if (
                        len(c_ixs) == len(c_param.shape)
                        and len(c_ixs) >= 2
                        and isinstance(c_ixs[-1], VarRef)
                        and c_ixs[-1].name == c_var
                        and all(c_var not in _free_vars_expr(ix) for ix in c_ixs[:-1])
                    ):
                        c_load_hoist_meta.append((True, cex.tensor, c_param.shape, c_ixs[:-1], c_param.dtype))
                    else:
                        c_load_hoist_meta.append((False, cex.tensor, c_param.shape, c_ixs, c_param.dtype))

                if gqa_fold_info is None:
                    body.extend(_emit_kh_vh_decls())

                def _emit_load_a_smem_2(ci_idx: int) -> List[KStmt]:
                    """Load A_ci [bq x bk_qk] ONCE into swizzled SMEM `sA_{cid}` before the KV loop."""
                    q_hok, q_pnm, q_rs_e, _at_i, a_sh, ap_i = q_hoist_meta[ci_idx]
                    cid_i = sep_contracts_p4[ci_idx][0].node_id
                    q_unroll = min(8, max(1, (bq * k8_qk) // thr_mq))
                    def _a_off(gq_e: KExpr, gk_e: KExpr) -> KExpr:
                        if q_hok:
                            return KBinOp("+", KBinOp("*", gq_e, q_rs_e), gk_e)
                        return _u64_offset(a_sh, _lower_prefix_kexprs(ap_i, tp, {q_var: gq_e}, fast_math) + [gk_e])
                    fast_c = KBinOp(
                        "&&", KVar(f"al_q_{ci_idx}"),
                        KBinOp("&&", KBinOp("<=", KBinOp("+", KVar("q_base"), KLit(bq, "i32")), KVar(q_bound)),
                               KBinOp("<=", KLit(bk_qk, "i32"), KVar(c0_kdim))),
                    )
                    fast_lp = KLoop("idx", KVar("tid"), KLit(bq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("r_i", "i32", KBinOp(">>", KVar("idx"), KLit(log2_k8, "i32"))),
                        KDeclScalar("k8_i", "i32", KBinOp("&", KVar("idx"), KLit(k8_qk - 1, "i32"))),
                        KDeclScalar("_gq_a", "i32", KBinOp("+", KVar("q_base"), KVar("r_i"))),
                        KDeclScalar("_gk_a", "i32", KBinOp("<<", KVar("k8_i"), KLit(3, "i32"))),
                        KAsyncCopyG2S(
                            f"sA_{cid_i}", None, KVar("r_i"), KVar("k8_i"),
                            q_pnm, _a_off(KVar("_gq_a"), KVar("_gk_a")),
                            KLit(True, "bool"), KVar("_gk_a"), KVar(c0_kdim),
                            v_dt, bk_qk, swz_qk, f"al_q_{ci_idx}", thr_mq, bq * k8_qk, unpredicated=True, use_i32_offset=q_hok,
                        ),
                    ], unroll=q_unroll)
                    slow_lp = KLoop("idx", KVar("tid"), KLit(bq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("r_i", "i32", KBinOp(">>", KVar("idx"), KLit(log2_k8, "i32"))),
                        KDeclScalar("k8_i", "i32", KBinOp("&", KVar("idx"), KLit(k8_qk - 1, "i32"))),
                        KDeclScalar("_gq_a", "i32", KBinOp("+", KVar("q_base"), KVar("r_i"))),
                        KDeclScalar("_gk_a", "i32", KBinOp("<<", KVar("k8_i"), KLit(3, "i32"))),
                        KAsyncCopyG2S(
                            f"sA_{cid_i}", None, KVar("r_i"), KVar("k8_i"),
                            q_pnm, _a_off(KVar("_gq_a"), KVar("_gk_a")),
                            KBinOp("<", KVar("_gq_a"), KVar(q_bound)), KVar("_gk_a"), KVar(c0_kdim),
                            v_dt, bk_qk, swz_qk, f"al_q_{ci_idx}", thr_mq, bq * k8_qk, unpredicated=False, use_i32_offset=q_hok,
                        ),
                    ])
                    return [KIf(fast_c, uniformity="ctaUniform", then_body=[fast_lp], else_body=[slow_lp]), KAsyncCommit(), KAsyncWait(0), KCtaBarrier()]

                def _build_p4_bwd_2c_reg_block() -> List[KStmt]:
                    qstmts: List[KStmt] = []
                    # Load A-matrices (`Q`/`dO` or `K`/`V`) ONCE into MMA A-fragment registers (or SMEM for A_1 in fused dK+dV D=128)!
                    for ci_idx in range(num_c2):
                        if a_in_smem_2[ci_idx]:
                            qstmts.extend(_emit_load_a_smem_2(ci_idx))
                        else:
                            qstmts.append(KDeclArray(f"_q_frag_{ci_idx}", "u32", [bk_qk // 16, 4]))
                            qstmts.extend(_emit_load_q_reg_2(ci_idx))

                    # Hoist q_var-only loads (e.g. LSE[b,h,q], Delta[b,h,q] in dQ) ONCE per half_i!
                    if q_only_loads_2:
                        for half_i in range(2):
                            gq_hi = KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KBinOp("+", KVar("mg"), KLit(half_i * 8, "i32"))))
                            qstmts.append(KDeclScalar(f"_gqh_inv_{half_i}", "i32", gq_hi))
                            for lnm, lex in q_only_loads_2:
                                l_dt = tp.input_map[lex.tensor].dtype
                                l_k = _lower_expr(lex, tp, {q_var: KVar(f"_gqh_inv_{half_i}")}, {}, fast_math)
                                qstmts.append(KDeclScalar(
                                    f"{lnm}_{half_i}", "f32" if l_dt in ("f32", "bf16", "f16") else l_dt,
                                    KSelect(KBinOp("<", KVar(f"_gqh_inv_{half_i}"), KVar(q_bound)), l_k, KLit(0.0, "f32")),
                                ))

                    # Symbolic interval / disjoint-union skipping (causal j<=q for dQ, causal q>=j for dK+dV, windows, sinks!)
                    skip_plan = extract_fold_active_interval(fold, minfo, tp, [op.var for op in outer_pars])
                    seg_records: List[Tuple[KExpr, KExpr, Optional[KExpr], Optional[KExpr]]] = [
                        (KLit(0, "i32"), KVar(c_bound), None, None)
                    ]
                    if skip_plan is not None:
                        act_ivs = skip_plan.active_intervals()
                        q_ok = all(
                            _sym_bound_monotone_nondec(iv.lo, q_var) and _sym_bound_monotone_nondec(iv.hi, q_var)
                            for iv in act_ivs
                        )
                        rg_ok = (
                            skip_plan.runtime_full_guard is None
                            or (
                                q_var not in _free_vars_expr(skip_plan.runtime_full_guard)
                                and (gqa_fold_bp_var is None or gqa_fold_bp_var not in _free_vars_expr(skip_plan.runtime_full_guard))
                            )
                        )
                        if q_ok and rg_ok:
                            qstmts.append(KDeclScalar("_q_min", "i32", KVar("q_base")))
                            qstmts.append(KDeclScalar(
                                "_q_max", "i32",
                                KSelect(
                                    KBinOp("<", KBinOp("+", KVar("q_base"), KLit(bq - 1, "i32")), KBinOp("-", KVar(q_bound), KLit(1, "i32"))),
                                    KBinOp("+", KVar("q_base"), KLit(bq - 1, "i32")),
                                    KBinOp("-", KVar(q_bound), KLit(1, "i32")),
                                ),
                            ))
                            qstmts.append(KDeclScalar("_qw_min", "i32", KBinOp("+", KVar("q_base"), KBinOp("*", KVar("wid"), KLit(16, "i32")))))
                            qstmts.append(KDeclScalar(
                                "_qw_max", "i32",
                                KSelect(
                                    KBinOp("<", KBinOp("+", KVar("_qw_min"), KLit(15, "i32")), KBinOp("-", KVar(q_bound), KLit(1, "i32"))),
                                    KBinOp("+", KVar("_qw_min"), KLit(15, "i32")),
                                    KBinOp("-", KVar(q_bound), KLit(1, "i32")),
                                ),
                            ))
                            rg_k = _lower_expr(skip_plan.runtime_full_guard, tp, {}, {}, False) if skip_plan.runtime_full_guard is not None else None
                            seg_records = []
                            if len(act_ivs) == 1:
                                iv = act_ivs[0]
                                raw_lo = _sym_bound_subst(iv.lo, q_var, KVar("_q_min"))
                                raw_hi = _sym_bound_subst(iv.hi, q_var, KVar("_q_max"))
                                c_lo = KSelect(KBinOp("<", raw_lo, KLit(0, "i32")), KLit(0, "i32"),
                                               KSelect(KBinOp(">", raw_lo, KVar(c_bound)), KVar(c_bound), raw_lo))
                                c_hi = KSelect(KBinOp("<", raw_hi, KLit(0, "i32")), KLit(0, "i32"),
                                               KSelect(KBinOp(">", raw_hi, KVar(c_bound)), KVar(c_bound), raw_hi))
                                if rg_k is not None:
                                    c_lo = KSelect(rg_k, KLit(0, "i32"), c_lo)
                                    c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                                c_hi = KSelect(KBinOp("<", c_hi, c_lo), c_lo, c_hi)
                                lo_nm, hi_nm = "_bseg_lo_0", "_bseg_hi_0"
                                qstmts.append(KDeclScalar(lo_nm, "i32", c_lo))
                                qstmts.append(KDeclScalar(hi_nm, "i32", c_hi))
                                w_lo_raw = _sym_bound_subst(iv.lo, q_var, KVar("_qw_min"))
                                w_lo_cl = KSelect(KBinOp("<", w_lo_raw, KVar(lo_nm)), KVar(lo_nm),
                                                  KSelect(KBinOp(">", w_lo_raw, KVar(hi_nm)), KVar(hi_nm), w_lo_raw))
                                w_hi_raw = _sym_bound_subst(iv.hi, q_var, KVar("_qw_max"))
                                w_hi_cl = KSelect(KBinOp("<", w_hi_raw, KVar(lo_nm)), KVar(lo_nm),
                                                  KSelect(KBinOp(">", w_hi_raw, KVar(hi_nm)), KVar(hi_nm), w_hi_raw))
                                if rg_k is not None:
                                    w_lo_cl = KSelect(rg_k, KVar(lo_nm), w_lo_cl)
                                    w_hi_cl = KSelect(rg_k, KVar(hi_nm), w_hi_cl)
                                w_lo_final = KSelect(KBinOp(">", KVar(c0_kdim), KLit(bk_qk, "i32")), KVar(lo_nm), w_lo_cl)
                                w_hi_final = KSelect(KBinOp(">", KVar(c0_kdim), KLit(bk_qk, "i32")), KVar(hi_nm), w_hi_cl)
                                qstmts.append(KDeclScalar("_wseg_lo_0", "i32", w_lo_final))
                                qstmts.append(KDeclScalar("_wseg_hi_0", "i32", w_hi_final))
                                seg_records.append((KVar(lo_nm), KVar(hi_nm), KVar("_wseg_lo_0"), KVar("_wseg_hi_0")))
                            else:
                                raw_segs_2: List[Tuple[str, str]] = []
                                for si, iv in enumerate(act_ivs):
                                    raw_lo = _sym_bound_subst(iv.lo, q_var, KVar("_q_min"))
                                    raw_hi = _sym_bound_subst(iv.hi, q_var, KVar("_q_max"))
                                    c_lo = KSelect(KBinOp("<", raw_lo, KLit(0, "i32")), KLit(0, "i32"),
                                                   KSelect(KBinOp(">", raw_lo, KVar(c_bound)), KVar(c_bound), raw_lo))
                                    c_hi = KSelect(KBinOp("<", raw_hi, KLit(0, "i32")), KLit(0, "i32"),
                                                   KSelect(KBinOp(">", raw_hi, KVar(c_bound)), KVar(c_bound), raw_hi))
                                    c_hi = KSelect(KBinOp("<", c_hi, c_lo), c_lo, c_hi)
                                    if rg_k is not None:
                                        if si == 0:
                                            c_lo = KSelect(rg_k, KLit(0, "i32"), c_lo)
                                            c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                                        else:
                                            c_lo = KSelect(rg_k, KVar(c_bound), c_lo)
                                            c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                                    rlo_nm, rhi_nm = f"_rseg_lo_{si}", f"_rseg_hi_{si}"
                                    qstmts.append(KDeclScalar(rlo_nm, "i32", c_lo))
                                    qstmts.append(KDeclScalar(rhi_nm, "i32", c_hi))
                                    raw_segs_2.append((rlo_nm, rhi_nm))
                                sw_id = 0
                                for i_s in range(len(raw_segs_2)):
                                    for j_s in range(i_s + 1, len(raw_segs_2)):
                                        sw_nm = f"_seg_sw_{sw_id}"
                                        li, hi = raw_segs_2[i_s]
                                        lj, hj = raw_segs_2[j_s]
                                        qstmts.append(KDeclScalar(sw_nm, "bool", KBinOp("<", KVar(lj), KVar(li))))
                                        nli, nhi = f"_sseg_lo_{sw_id}a", f"_sseg_hi_{sw_id}a"
                                        nlj, nhj = f"_sseg_lo_{sw_id}b", f"_sseg_hi_{sw_id}b"
                                        qstmts.append(KDeclScalar(nli, "i32", KSelect(KVar(sw_nm), KVar(lj), KVar(li))))
                                        qstmts.append(KDeclScalar(nhi, "i32", KSelect(KVar(sw_nm), KVar(hj), KVar(hi))))
                                        qstmts.append(KDeclScalar(nlj, "i32", KSelect(KVar(sw_nm), KVar(li), KVar(lj))))
                                        qstmts.append(KDeclScalar(nhj, "i32", KSelect(KVar(sw_nm), KVar(hi), KVar(hj))))
                                        raw_segs_2[i_s] = (nli, nhi)
                                        raw_segs_2[j_s] = (nlj, nhj)
                                        sw_id += 1
                                prev_end: Optional[KExpr] = None
                                for si, (rlo_nm, rhi_nm) in enumerate(raw_segs_2):
                                    s_lo: KExpr = KVar(rlo_nm)
                                    s_hi: KExpr = KVar(rhi_nm)
                                    if prev_end is not None:
                                        s_lo = KSelect(KBinOp("<", s_lo, prev_end), prev_end, s_lo)
                                    s_hi = KSelect(KBinOp("<", s_hi, s_lo), s_lo, s_hi)
                                    lo_nm, hi_nm = f"_bseg_lo_{si}", f"_bseg_hi_{si}"
                                    qstmts.append(KDeclScalar(lo_nm, "i32", s_lo))
                                    qstmts.append(KDeclScalar(hi_nm, "i32", s_hi))
                                    seg_records.append((KVar(lo_nm), KVar(hi_nm), None, None))
                                    prev_end = KVar(hi_nm)

                    def _build_kv_sweep_stmts(single_d_fast: bool = False) -> List[KStmt]:
                        sweep_s: List[KStmt] = []
                        for si, (seg_lo, seg_hi, w_seg_lo, w_seg_hi) in enumerate(seg_records):
                            # GEMM 1 for every contraction c0 (, c1): S_acc_i = _q_frag_i @ sK_ci^T!
                            s_acc_names = [f"S_acc_{c_node_i.node_id}" for (c_node_i, _) in sep_contracts_p4]
                            # Weight-packed target buffers: for num_v2 <= num_c2, pack directly in-place in s_acc_names[vi]!
                            # For num_v2 > num_c2 (1 contract, 2 outputs), declare one extra P_acc array.
                            p_pack_names: List[str] = [
                                s_acc_names[vi_idx] if vi_idx < num_c2 else f"P_acc_{vi_idx}"
                                for vi_idx in range(num_v2)
                            ]
                            tile_work: List[KStmt] = []
                            for ci_idx, (c_node_i, (_, _, _at_i, _ap_i, _bt_i, _bp_i)) in enumerate(sep_contracts_p4):
                                s_nm = s_acc_names[ci_idx]
                                for tn_z in range(wn_s):
                                    for sc_z in range(4):
                                        tile_work.append(KAssign(KArrayRef(s_nm, [KLit(0, "i32"), KLit(tn_z, "i32"), KLit(sc_z, "i32")]), KLit(0.0, "f32")))
                                tile_work.append(KTcMmaGrid(
                                    acc_array=s_nm,
                                    smem_a=(f"sA_{c_node_i.node_id}" if a_in_smem_2[ci_idx] else ""),
                                    smem_b=f"sK_{c_node_i.node_id}",
                                    dtype=v_dt, smem_dtype=v_dt, bm=bq, bn=bc_mq, bk=bk_qk,
                                    wm_tiles=1, wn_tiles=wn_s,
                                    warp_m_off=KBinOp("*", KVar("wid"), KLit(16, "i32")),
                                    warp_n_off=KLit(0, "i32"),
                                    slot_a=None, slot_b=KVar("_k_slot"),
                                    mma_k=16, swz_mask_a=(swz_qk if a_in_smem_2[ci_idx] else 0), swz_mask_b=swz_qk,
                                    use_ldmatrix=True, unroll_k=(1 if (num_v2 >= 2 and bd_tile >= 128) else (bk_qk // 16)),
                                    warp_size=32, warps_m=warps_mq, warps_n=1,
                                    reg_a_array=(None if a_in_smem_2[ci_idx] else f"_q_frag_{ci_idx}"),
                                    use_ldmatrix_x4_pingpong=True,
                                ))
                                if not single_d_fast:
                                    # Exact runtime tail fallback for D_qk > bk_qk (#pragma unroll 1 -> 0 spill!)
                                    q_hok, q_pnm, q_rs_e, _at_x, a_sh_x, ap_x = q_hoist_meta[ci_idx]
                                    k_hok, k_rax, _, bt_x, _, bp_x, _ = k_hoist_meta[ci_idx]
                                    k_pnm_x = f"_Kh_{ci_idx}" if k_hok else bt_x
                                    k_rs_x = KVar(f"_k_rstride_{ci_idx}") if (k_hok and k_rax is not None and k_rax < len(bp_x) - 1) else KVar(c0_kdim)
                                    _xk_r0 = KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KVar("mg")))
                                    _xk_r1 = KBinOp("+", _xk_r0, KLit(8, "i32"))
                                    _xk_q0_b = KBinOp("*", KVar("_xqr0"), q_rs_e) if q_hok else _u64_offset(a_sh_x, _lower_prefix_kexprs(ap_x, tp, {q_var: KVar("_xqr0")}, fast_math) + [KLit(0, "i32")])
                                    _xk_q1_b = KBinOp("*", KVar("_xqr1"), q_rs_e) if q_hok else _u64_offset(a_sh_x, _lower_prefix_kexprs(ap_x, tp, {q_var: KVar("_xqr1")}, fast_math) + [KLit(0, "i32")])
                                    xk_body: List[KStmt] = [
                                        KDeclScalar("_xq0", "f32", KSelect(KVar("_xq0_ok"), KLoadGmem(q_pnm, KBinOp("+", KVar("_xq0_b"), KVar("_kb")), dtype=v_dt, use_i32_offset=q_hok), KLit(0.0, "f32"))),
                                        KDeclScalar("_xq1", "f32", KSelect(KVar("_xq1_ok"), KLoadGmem(q_pnm, KBinOp("+", KVar("_xq1_b"), KVar("_kb")), dtype=v_dt, use_i32_offset=q_hok), KLit(0.0, "f32"))),
                                        KDeclScalar("_xk0", "f32", KLit(0.0, "f32")),
                                        KDeclScalar("_xk1", "f32", KLit(0.0, "f32")),
                                    ]
                                    for tn_x in range(wn_s):
                                        j0_x = KBinOp("+", KLit(tn_x * 8, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                        j1_x = KBinOp("+", j0_x, KLit(1, "i32"))
                                        if k_hok:
                                            k0_off = KBinOp("+", KVar("_xk_c0"), KBinOp("+", KBinOp("*", KLit(tn_x * 8, "i32"), k_rs_x), KVar("_kb")))
                                            k1_off = KBinOp("+", k0_off, k_rs_x)
                                        else:
                                            k0_off = _k_off_2(ci_idx, KBinOp("+", KVar("c0"), j0_x), KVar("_kb"))
                                            k1_off = _k_off_2(ci_idx, KBinOp("+", KVar("c0"), j1_x), KVar("_kb"))
                                        s00 = KArrayRef(s_nm, [KLit(0, "i32"), KLit(tn_x, "i32"), KLit(0, "i32")])
                                        s01 = KArrayRef(s_nm, [KLit(0, "i32"), KLit(tn_x, "i32"), KLit(1, "i32")])
                                        s10 = KArrayRef(s_nm, [KLit(0, "i32"), KLit(tn_x, "i32"), KLit(2, "i32")])
                                        s11 = KArrayRef(s_nm, [KLit(0, "i32"), KLit(tn_x, "i32"), KLit(3, "i32")])
                                        xk_body.extend([
                                            KAssign(KVar("_xk0"), KSelect(KBinOp("<", j0_x, KVar("c_len")), KLoadGmem(k_pnm_x, k0_off, dtype=v_dt, use_i32_offset=k_hok), KLit(0.0, "f32"))),
                                            KAssign(KVar("_xk1"), KSelect(KBinOp("<", j1_x, KVar("c_len")), KLoadGmem(k_pnm_x, k1_off, dtype=v_dt, use_i32_offset=k_hok), KLit(0.0, "f32"))),
                                            KAssign(s00, KFma(KVar("_xq0"), KVar("_xk0"), s00)),
                                            KAssign(s01, KFma(KVar("_xq0"), KVar("_xk1"), s01)),
                                            KAssign(s10, KFma(KVar("_xq1"), KVar("_xk0"), s10)),
                                            KAssign(s11, KFma(KVar("_xq1"), KVar("_xk1"), s11)),
                                        ])
                                    xk_pre: List[KStmt] = [
                                        KDeclScalar("_xqr0", "i32", _xk_r0),
                                        KDeclScalar("_xqr1", "i32", _xk_r1),
                                        KDeclScalar("_xq0_ok", "bool", KBinOp("<", KVar("_xqr0"), KVar(q_bound))),
                                        KDeclScalar("_xq1_ok", "bool", KBinOp("<", KVar("_xqr1"), KVar(q_bound))),
                                        KDeclScalar("_xq0_b", "i32" if q_hok else "u64", _xk_q0_b),
                                        KDeclScalar("_xq1_b", "i32" if q_hok else "u64", _xk_q1_b),
                                    ]
                                    if k_hok:
                                        xk_pre.append(KDeclScalar("_xk_c0", "i32", _k_off_2(ci_idx, KBinOp("+", KVar("c0"), KBinOp("*", KVar("mt"), KLit(2, "i32"))), KLit(0, "i32"))))
                                    xk_pre.append(KLoop("_kb", KLit(bk_qk, "i32"), KVar(c0_kdim), KLit(1, "i32"), xk_body, unroll=-1))
                                    tile_work.append(KIf(KBinOp(">", KVar(c0_kdim), KLit(bk_qk, "i32")), uniformity="ctaUniform", then_body=xk_pre))

                            # Elementwise score -> (dS, P) evaluation + in-place bf16x2/f16x2 packing!
                            # Share c_var-only loads (e.g. LSE[b,hq,q], Delta[b,hq,q]) across half_i=0 & half_i=1 via 32-bit _Ch_ptr!
                            ew_stmts: List[KStmt] = [
                                KDeclScalar("_gq_h0", "i32", KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KVar("mg")))),
                                KDeclScalar("_gq_h1", "i32", KBinOp("+", KVar("_gq_h0"), KLit(8, "i32"))),
                            ]
                            for tn_i in range(wn_s):
                                for sc_i in range(2):
                                    j_e = KBinOp("+", KLit(tn_i * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                    gkv_e = KBinOp("+", KVar("c0"), j_e)
                                    sc_blk: List[KStmt] = [
                                        KDeclScalar("_j_in", "bool", KBinOp("<", j_e, KVar("c_len"))),
                                        KDeclScalar("_gkv_sc", "i32", gkv_e),
                                    ]
                                    for cl_idx, (cnm, cex) in enumerate(c_only_loads_2):
                                        c_dt = tp.input_map[cex.tensor].dtype
                                        if c_load_hoist_meta[cl_idx][0]:
                                            c_k: KExpr = KLoadGmem(f"_Ch_ptr_{cl_idx}", KVar("_gkv_sc"), dtype=c_dt, use_i32_offset=True)
                                        else:
                                            c_k = _lower_expr(cex, tp, {c_var: KVar("_gkv_sc")}, {}, fast_math)
                                        sc_blk.append(KDeclScalar(
                                            cnm, "f32" if c_dt in ("f32", "bf16", "f16") else c_dt,
                                            KSelect(KVar("_j_in"), c_k, KLit(0.0, "f32")),
                                        ))
                                    for half_i in range(2):
                                        slot_i = half_i * 2 + sc_i
                                        vmap_h = {q_var: KVar(f"_gq_h{half_i}"), c_var: KVar("_gkv_sc")}
                                        cmap_h = {
                                            c_node_i.node_id: KArrayRef(s_acc_names[ci_idx], [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(slot_i, "i32")])
                                            for ci_idx, (c_node_i, _) in enumerate(sep_contracts_p4)
                                        }
                                        el_b: List[KStmt] = []
                                        for bst in fold.body_stmts:
                                            assert isinstance(bst, LetStmt)
                                            if bst.targets[0] in skip_scalar_lets_p4 or bst.targets[0] in hoisted_fold_inv_names_2:
                                                continue
                                            rhs_s = _subst_c_loads_expr(_subst_q_loads_expr(bst.rhs, half_i))
                                            el_b.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(rhs_s, tp, vmap_h, cmap_h, fast_math)))
                                        # Evaluate all vec weights BEFORE overwriting S_acc (so c1 isn't clobbered before reading!)
                                        w_tmps: List[str] = []
                                        for vi_idx in range(num_v2):
                                            vs_e = _subst_c_loads_expr(_subst_q_loads_expr(v_slices_2[vi_idx][0], half_i))
                                            wv_e = _lower_expr(vs_e, tp, vmap_h, cmap_h, fast_math)
                                            vi_act = vec_items[vi_idx][2]
                                            if vi_act is not None:
                                                act_s = _subst_c_loads_expr(_subst_q_loads_expr(vi_act, half_i))
                                                act_e = _lower_expr(act_s, tp, vmap_h, cmap_h, fast_math)
                                                wv_e = KSelect(act_e, wv_e, KLit(0.0, "f32"))
                                            wnm = f"_wv_{vi_idx}"
                                            w_tmps.append(wnm)
                                            el_b.append(KDeclScalar(wnm, "f32", wv_e))
                                        else_b: List[KStmt] = []
                                        for vi_idx in range(num_v2):
                                            p_ref = KArrayRef(p_pack_names[vi_idx], [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(slot_i, "i32")])
                                            el_b.append(KAssign(p_ref, KVar(w_tmps[vi_idx])))
                                            else_b.append(KAssign(p_ref, KLit(0.0, "f32")))
                                        sc_blk.append(KIf(
                                            KBinOp("&&", KBinOp("<", KVar(f"_gq_h{half_i}"), KVar(q_bound)), KVar("_j_in")),
                                            uniformity="laneVarying", then_body=el_b, else_body=else_b,
                                        ))
                                    ew_stmts.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=sc_blk))
                                # Pack (slot 0, slot 1) -> slot 0 and (slot 2, slot 3) -> slot 2 for every output!
                                for vi_idx in range(num_v2):
                                    p_nm = p_pack_names[vi_idx]
                                    for half_i in range(2):
                                        p0_r = KArrayRef(p_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(half_i * 2, "i32")])
                                        p1_r = KArrayRef(p_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(half_i * 2 + 1, "i32")])
                                        ew_stmts.append(KAssign(p0_r, KUnOp("u32_as_f32", KBinOp(pack_p_op, p0_r, p1_r))))
                            tile_work.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=ew_stmts))

                            # GEMM 2 for each SumVec output vi_idx: O_acc_{vi} += P_{vi} @ sK_{alias} (or sV_{vi})!
                            gemm2_list: List[KStmt] = []
                            for vi_idx in range(num_v2):
                                al_ci = v_alias_c[vi_idx]
                                sm_b_nm = f"sK_{sep_contracts_p4[al_ci][0].node_id}" if al_ci is not None else f"sV_{vi_idx}"
                                gemm2_list.append(KTcMmaGrid(
                                    acc_array=f"O_acc_{vi_idx}", smem_a="", smem_b=sm_b_nm,
                                    dtype=v_dt, smem_dtype=v_dt, bm=bq, bn=bd_tile, bk=bc_mq,
                                    wm_tiles=1, wn_tiles=wn_o,
                                    warp_m_off=KBinOp("*", KVar("wid"), KLit(16, "i32")),
                                    warp_n_off=KLit(0, "i32"),
                                    slot_a=None, slot_b=KVar("_k_slot"),
                                    mma_k=16, swz_mask_a=0, swz_mask_b=swz_v_row,
                                    use_ldmatrix=True, unroll_k=(1 if (num_v2 >= 2 and bd_tile >= 128) else (bc_mq // 16)),
                                    warp_size=32, warps_m=warps_mq, warps_n=1,
                                    reg_a_from_f32_acc=p_pack_names[vi_idx], trans_b=True,
                                    use_ldmatrix_x4_pingpong=True,
                                ))

                            # Optional per-warp active condition (handles BOTH causal dQ `c0 < w_seg_hi` AND causal dK+dV `c0 + bc_mq > w_seg_lo`!)
                            w_cond: Optional[KExpr] = None
                            if w_seg_lo is not None and w_seg_hi is not None:
                                w_cond = KBinOp("&&", KBinOp("<", KVar("c0"), w_seg_hi), KBinOp(">", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), w_seg_lo))
                            elif w_seg_hi is not None:
                                w_cond = KBinOp("<", KVar("c0"), w_seg_hi)
                            elif w_seg_lo is not None:
                                w_cond = KBinOp(">", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), w_seg_lo)

                            # Handle rare runtime d0 > 0 reload for aliased sK when D > head_dim_tile
                            d0_reload_stmts: List[KStmt] = []
                            if not single_d_fast:
                                for vi_idx in range(num_v2):
                                    al_ci = v_alias_c[vi_idx]
                                    if al_ci is not None:
                                        d0_reload_stmts.extend(_emit_cp_k_2(al_ci, KVar("c0"), KVar("d0"), KVar("_k_slot"), seg_hi))
                            if d0_reload_stmts:
                                d0_reload_wrap: List[KStmt] = [KIf(
                                    KBinOp(">", KVar("d0"), KLit(0, "i32")),
                                    uniformity="ctaUniform",
                                    then_body=[KCtaBarrier(), *d0_reload_stmts, KAsyncCommit(), KAsyncWait(0), KCtaBarrier()],
                                )]
                            else:
                                d0_reload_wrap = []

                            extra_p_decls = [
                                KDeclArray(p_pack_names[vi_idx], "f32", [1, wn_s, 4])
                                for vi_idx in range(num_v2) if vi_idx >= num_c2
                            ]
                            if sk_stages_2 == 1:
                                c_loop_b: List[KStmt] = [
                                    *[KDeclArray(s_nm, "f32", [1, wn_s, 4]) for s_nm in s_acc_names],
                                    *extra_p_decls,
                                    KDeclScalar("c_len", "i32", KSelect(
                                        KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), seg_hi),
                                        KLit(bc_mq, "i32"), KBinOp("-", seg_hi, KVar("c0")),
                                    )),
                                    *_emit_cp_all_kv_2(KVar("c0"), KVar("d0"), KLit(0, "i32"), seg_hi),
                                    KAsyncCommit(),
                                    KAsyncWait(0),
                                    KCtaBarrier(),
                                ]
                                if w_cond is not None:
                                    c_loop_b.append(KIf(w_cond, uniformity="warpUniform", then_body=tile_work))
                                else:
                                    c_loop_b.extend(tile_work)
                                c_loop_b.extend(d0_reload_wrap)
                                if w_cond is not None:
                                    c_loop_b.append(KIf(w_cond, uniformity="warpUniform", then_body=gemm2_list))
                                else:
                                    c_loop_b.extend(gemm2_list)
                                c_loop_b.append(KCtaBarrier())
                                seg_exec: List[KStmt] = [
                                    KDeclScalar("_k_slot", "i32", KLit(0, "i32")),
                                    KLoop("c0", seg_lo, seg_hi, KLit(bc_mq, "i32"), c_loop_b, fold_monoid=minfo.name, fold_chunk_size=bc_mq),
                                ]
                            else:
                                # 2-stage double-buffered cp.async pipeline: prefetches next tile's K0/K1 during GEMM1+GEMM2!
                                c_loop_b = [
                                    *[KDeclArray(s_nm, "f32", [1, wn_s, 4]) for s_nm in s_acc_names],
                                    *extra_p_decls,
                                    KDeclScalar("c_len", "i32", KSelect(
                                        KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), seg_hi),
                                        KLit(bc_mq, "i32"), KBinOp("-", seg_hi, KVar("c0")),
                                    )),
                                    KDeclScalar("_c_next", "i32", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32"))),
                                    KDeclScalar("_has_next", "bool", KBinOp("<", KVar("_c_next"), seg_hi)),
                                    KDeclScalar("_k_nxt", "i32", KBinOp("^", KVar("_k_slot"), KLit(1, "i32"))),
                                    KIf(KVar("_has_next"), uniformity="ctaUniform", then_body=[
                                        *_emit_cp_all_kv_2(KVar("_c_next"), KVar("d0"), KVar("_k_nxt"), seg_hi),
                                        KAsyncCommit(),
                                    ]),
                                ]
                                if w_cond is not None:
                                    c_loop_b.append(KIf(w_cond, uniformity="warpUniform", then_body=tile_work))
                                else:
                                    c_loop_b.extend(tile_work)
                                c_loop_b.extend(d0_reload_wrap)
                                if w_cond is not None:
                                    c_loop_b.append(KIf(w_cond, uniformity="warpUniform", then_body=gemm2_list))
                                else:
                                    c_loop_b.extend(gemm2_list)
                                c_loop_b.extend([
                                    KIf(KVar("_has_next"), uniformity="ctaUniform", then_body=[KAsyncWait(0), KCtaBarrier()]),
                                    KAssign(KVar("_k_slot"), KVar("_k_nxt")),
                                ])
                                seg_exec = [
                                    *_emit_cp_all_kv_2(seg_lo, KVar("d0"), KLit(0, "i32"), seg_hi),
                                    KAsyncCommit(),
                                    KAsyncWait(0),
                                    KCtaBarrier(),
                                    KDeclScalar("_k_slot", "i32", KLit(0, "i32")),
                                    KLoop("c0", seg_lo, seg_hi, KLit(bc_mq, "i32"), c_loop_b, fold_monoid=minfo.name, fold_chunk_size=bc_mq),
                                    KCtaBarrier(),
                                ]
                            sweep_s.append(KIf(KBinOp("<", seg_lo, seg_hi), uniformity="ctaUniform", then_body=seg_exec))
                        return sweep_s

                    def _build_d0_body_2(single_d_fast: bool) -> List[KStmt]:
                        db: List[KStmt] = [
                            KDeclArray(f"O_acc_{vi_idx}", "f32", [1, wn_o, 4], init_val=KLit(0.0, "f32"))
                            for vi_idx in range(num_v2)
                        ]
                        if gqa_fold_info is not None:
                            assert gqa_fold_bp_var is not None
                            gqa_loop_body: List[KStmt] = [
                                KAssign(KVar(gqa_fold_bp_var), KVar("_hq_cur")),
                                *_emit_kh_vh_decls(),
                                *_build_kv_sweep_stmts(single_d_fast=single_d_fast),
                            ]
                            db.append(KLoop("_hq_cur", KVar("_gqa_h_beg"), KVar("_gqa_h_end"), KLit(1, "i32"), gqa_loop_body))
                            db.append(KAssign(KVar(gqa_fold_bp_var), KVar("_gqa_h_beg")))
                        else:
                            db.extend(_build_kv_sweep_stmts(single_d_fast=single_d_fast))
                        return db

                    d0_b_fast = _build_d0_body_2(single_d_fast=True)
                    d0_b_gen = _build_d0_body_2(single_d_fast=False)

                    # Post-fold Epilogue: declare `_al_o` & `_Oh` HERE (after KV loop!) for zero inner-loop reg pressure!
                    epilogue_d0_stmts: List[KStmt] = []
                    hoisted_o_ptrs_2: Dict[Tuple[int, int], Tuple[str, KExpr]] = {}
                    for (pi_e, si_e), ist_e in packable_par_stores_2.items():
                        op_out_e = tp.output_map[ist_e.target]
                        epilogue_d0_stmts.append(KDeclScalar(
                            f"_al_o_{pi_e}_{si_e}", "bool",
                            KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){ist_e.target}"), KLit(3, "u64")), KLit(0, "u64")),
                                   KBinOp("==", KBinOp("&", KVar(vdim), KLit(1, "i32")), KLit(0, "i32"))),
                        ))
                        o_hok, o_rax, o_stride_e = packable_o_hoist_meta_2[(pi_e, si_e)]
                        if o_hok and o_rax is not None:
                            o_pref_zero = _lower_prefix_kexprs(
                                ist_e.indices[:-1], tp, {q_var: KLit(0, "i32")}, fast_math
                            ) + [KLit(0, "i32")]
                            oh_nm = f"_Oh_{pi_e}_{si_e}"
                            epilogue_d0_stmts.append(KDeclPtr(oh_nm, ist_e.target, _u64_offset(op_out_e.shape, o_pref_zero), op_out_e.dtype, is_const=False))
                            if o_rax < len(ist_e.indices) - 2:
                                os_nm = f"_o_rstride_{pi_e}_{si_e}"
                                epilogue_d0_stmts.append(KDeclScalar(os_nm, "i32", o_stride_e))
                                hoisted_o_ptrs_2[(pi_e, si_e)] = (oh_nm, KVar(os_nm))
                            else:
                                hoisted_o_ptrs_2[(pi_e, si_e)] = (oh_nm, KVar(vdim))
                    for half_i in range(2):
                        gq_e = KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KBinOp("+", KVar("mg"), KLit(half_i * 8, "i32"))))
                        vmap_p: Dict[str, KExpr] = {q_var: KVar("_gq_out")}
                        ep_in: List[KStmt] = []
                        sc_stores: List[KStmt] = []
                        for pst in post_stmts:
                            if isinstance(pst, LetStmt):
                                ep_in.append(KDeclScalar(pst.targets[0], _infer_ml_scalar_dtype(pst.rhs, tp), _lower_expr(pst.rhs, tp, vmap_p, {}, fast_math)))
                            elif isinstance(pst, StoreStmt):
                                op = tp.output_map[pst.target]
                                kidxs = [_lower_index_expr(ix, tp, vmap_p, {}, fast_math) for ix in pst.indices]
                                off_u = _u64_offset(op.shape, kidxs)
                                val_s = _lower_expr(pst.rhs, tp, vmap_p, {}, fast_math)
                                if gqa_fold_info is not None and pst.is_atomic:
                                    val_s = KBinOp("+", KLoadGmem(pst.target, off_u, dtype=op.dtype), val_s)
                                    is_at_s = False
                                else:
                                    is_at_s = pst.is_atomic
                                sc_stores.append(KStoreGmem(
                                    tensor=pst.target, offset_u64=off_u, val=val_s,
                                    dtype=op.dtype, is_atomic=is_at_s,
                                    ownership=OutputOwnership("tc_p4_row_leader", warps_mq * 8, 2, bq, 1, is_at_s),
                                ))
                        if sc_stores:
                            ep_in.append(KIf(
                                KBinOp("&&", KBinOp("==", KVar("d0"), KLit(0, "i32")), KBinOp("==", KVar("mt"), KLit(0, "i32"))),
                                uniformity="laneVarying", then_body=sc_stores,
                            ))
                        for pi, pst in enumerate(post_stmts):
                            if not isinstance(pst, ParStmt):
                                continue
                            all_packable_in_par = (
                                len(pst.body) > 0
                                and all(isinstance(ist, StoreStmt) and (pi, si_in) in packable_par_stores_2 for si_in, ist in enumerate(pst.body))
                            )
                            if all_packable_in_par:
                                for si_in, ist in enumerate(pst.body):
                                    assert isinstance(ist, StoreStmt)
                                    op = tp.output_map[ist.target]
                                    o_hoisted = (pi, si_in) in hoisted_o_ptrs_2
                                    if o_hoisted:
                                        o_tgt_nm, o_rstride_e = hoisted_o_ptrs_2[(pi, si_in)]
                                        ep_in.append(KDeclScalar(f"_o_row_{pi}_{si_in}", "i32", KBinOp("*", KVar("_gq_out"), o_rstride_e)))
                                    else:
                                        o_tgt_nm = ist.target
                                        pref_kidxs = [_lower_index_expr(ix, tp, vmap_p, {}, fast_math) for ix in ist.indices[:-1]]
                                        ep_in.append(KDeclScalar(f"_o_row_{pi}_{si_in}", "u64", _u64_offset(op.shape, pref_kidxs + [KLit(0, "i32")])))
                                    pack_b: List[KStmt] = []
                                    scalar_b: List[KStmt] = []
                                    need_rmw = (gqa_fold_info is not None and ist.is_atomic)
                                    for tn_o in range(wn_o):
                                        gd0_e = KBinOp("+", KVar("d0"), KBinOp("+", KLit(tn_o * 8, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32"))))
                                        gd1_e = KBinOp("+", gd0_e, KLit(1, "i32"))
                                        vm0 = dict(vmap_p); vm0[pst.var] = gd0_e
                                        vm1 = dict(vmap_p); vm1[pst.var] = gd1_e
                                        vs0 = {(vec_items[vi_k][0], ("*",)): KArrayRef(f"O_acc_{vi_k}", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2, "i32")]) for vi_k in range(num_v2)}
                                        vs1 = {(vec_items[vi_k][0], ("*",)): KArrayRef(f"O_acc_{vi_k}", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2 + 1, "i32")]) for vi_k in range(num_v2)}
                                        val0 = _lower_expr(ist.rhs, tp, vm0, {}, fast_math, vs0)
                                        val1 = _lower_expr(ist.rhs, tp, vm1, {}, fast_math, vs1)
                                        if need_rmw:
                                            val0 = KBinOp("+", KLoadGmem(o_tgt_nm, KBinOp("+", KVar(f"_o_row_{pi}_{si_in}"), gd0_e), dtype=op.dtype, use_i32_offset=o_hoisted), val0)
                                            val1 = KBinOp("+", KLoadGmem(o_tgt_nm, KBinOp("+", KVar(f"_o_row_{pi}_{si_in}"), gd1_e), dtype=op.dtype, use_i32_offset=o_hoisted), val1)
                                        pack_b.append(KIf(
                                            KBinOp("<", gd0_e, KVar(vdim)),
                                            uniformity="laneVarying",
                                            then_body=[KVecStorePack(
                                                tensor=o_tgt_nm, base_offset_u64=KVar(f"_o_row_{pi}_{si_in}"),
                                                vec_idx=KBinOp(">>", gd0_e, KLit(1, "i32")), vec_width=2,
                                                vals=[val0, val1], aligned_guard=f"_al_o_{pi}_{si_in}",
                                                ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, False),
                                                dtype=op.dtype, use_i32_offset=o_hoisted,
                                            )],
                                        ))
                                        scalar_b.append(KIf(
                                            KBinOp("<", gd0_e, KVar(vdim)),
                                            uniformity="laneVarying",
                                            then_body=[KStoreGmem(
                                                tensor=o_tgt_nm, offset_u64=KBinOp("+", KVar(f"_o_row_{pi}_{si_in}"), gd0_e),
                                                val=val0, dtype=op.dtype, is_atomic=False,
                                                ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, False),
                                                use_i32_offset=o_hoisted,
                                            )],
                                        ))
                                        scalar_b.append(KIf(
                                            KBinOp("<", gd1_e, KVar(vdim)),
                                            uniformity="laneVarying",
                                            then_body=[KStoreGmem(
                                                tensor=o_tgt_nm, offset_u64=KBinOp("+", KVar(f"_o_row_{pi}_{si_in}"), gd1_e),
                                                val=val1, dtype=op.dtype, is_atomic=False,
                                                ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, False),
                                                use_i32_offset=o_hoisted,
                                            )],
                                        ))
                                    ep_in.append(KIf(KVar(f"_al_o_{pi}_{si_in}"), uniformity="ctaUniform", then_body=pack_b, else_body=scalar_b))
                            else:
                                for tn_o in range(wn_o):
                                    for sc_i in range(2):
                                        gd_e = KBinOp("+", KVar("d0"), KBinOp("+", KLit(tn_o * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32"))))
                                        vec_sub_o = {
                                            (vec_items[vi_k][0], ("*",)): KArrayRef(f"O_acc_{vi_k}", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2 + sc_i, "i32")])
                                            for vi_k in range(num_v2)
                                        }
                                        vmap_in = dict(vmap_p); vmap_in[pst.var] = gd_e
                                        d_body: List[KStmt] = []
                                        for ist in pst.body:
                                            if isinstance(ist, LetStmt):
                                                d_body.append(KDeclScalar(ist.targets[0], _infer_ml_scalar_dtype(ist.rhs, tp), _lower_expr(ist.rhs, tp, vmap_in, {}, fast_math, vec_sub_o)))
                                            elif isinstance(ist, StoreStmt):
                                                op = tp.output_map[ist.target]
                                                kidxs = [_lower_index_expr(ix, tp, vmap_in, {}, fast_math, vec_sub_o) for ix in ist.indices]
                                                off_u = _u64_offset(op.shape, kidxs)
                                                val_s = _lower_expr(ist.rhs, tp, vmap_in, {}, fast_math, vec_sub_o)
                                                if gqa_fold_info is not None and ist.is_atomic:
                                                    val_s = KBinOp("+", KLoadGmem(ist.target, off_u, dtype=op.dtype), val_s)
                                                    is_at_s = False
                                                else:
                                                    is_at_s = ist.is_atomic
                                                d_body.append(KStoreGmem(
                                                    tensor=ist.target, offset_u64=off_u, val=val_s,
                                                    dtype=op.dtype, is_atomic=is_at_s,
                                                    ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, is_at_s),
                                                ))
                                        if d_body:
                                            ep_in.append(KIf(KBinOp("<", gd_e, KVar(vdim)), uniformity="laneVarying", then_body=d_body))

                        epilogue_d0_stmts.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=[
                            KDeclScalar("_gq_out", "i32", gq_e),
                            KIf(KBinOp("<", KVar("_gq_out"), KVar(q_bound)), uniformity="laneVarying", then_body=ep_in),
                        ]))

                    fast_d_cond = KBinOp(
                        "&&",
                        KBinOp("<=", KVar(vdim), KLit(bd_tile, "i32")),
                        KBinOp("<=", KVar(c0_kdim), KLit(bk_qk, "i32")),
                    )
                    qstmts.append(KIf(
                        fast_d_cond,
                        uniformity="ctaUniform",
                        then_body=[KDeclScalar("d0", "i32", KLit(0, "i32")), *d0_b_fast, *epilogue_d0_stmts],
                        else_body=[KLoop("d0", KLit(0, "i32"), KVar(vdim), KLit(bd_tile, "i32"), [*d0_b_gen, *epilogue_d0_stmts])],
                    ))
                    return qstmts

                q_tiles_expr = f"({q_bound} + {bq - 1}) / {bq}"
                if gqa_swizzle_active:
                    body.append(KDeclScalar("_q_blk", "i32", KBinOp("-", KBinOp("-", KVar("gridDim.y"), KLit(1, "i32")), KVar("blockIdx.y"))))
                    body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("_q_blk"), KLit(bq, "i32"))))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                    body.extend(_build_p4_bwd_2c_reg_block())
                    grid_x_p4 = batch_grid_expr
                    grid_y_p4 = q_tiles_expr
                elif cta_order_p4 == "rev_causal":
                    body.append(KDeclScalar("_q_blk", "i32", KBinOp("-", KBinOp("-", KVar("gridDim.x"), KLit(1, "i32")), KVar("blockIdx.x"))))
                    body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("_q_blk"), KLit(bq, "i32"))))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                    body.extend(_build_p4_bwd_2c_reg_block())
                    grid_x_p4 = q_tiles_expr
                    grid_y_p4 = batch_grid_expr
                else:
                    body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bq, "i32"))))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                    body.extend(_build_p4_bwd_2c_reg_block())
                    grid_x_p4 = q_tiles_expr
                    grid_y_p4 = batch_grid_expr

                # Smart launch_bounds to avoid register spills for 2-contract / 2-output D=128!
                if target == "cuda":
                    if req_min_ctas > 0:
                        min_ctas_2 = req_min_ctas
                    elif num_v2 >= 2 and bd_tile >= 128:
                        # dK+dV D=128 uses ~224 regs -> 128 threads * 2 CTAs = 256 th/SM (255 regs/th max!)
                        min_ctas_2 = 2 if (thr_mq <= 128 and bc_mq <= 32) else 1
                    elif bd_tile >= 128:
                        min_ctas_2 = 2 if thr_mq <= 128 else 1
                    elif bd_tile == 64:
                        min_ctas_2 = 2 if thr_mq <= 256 else 1
                    else:
                        min_ctas_2 = 0
                else:
                    min_ctas_2 = 0

                eff_uses_atomic_2 = False if gqa_fold_info is not None else uses_atomic
                eff_atomic_outs_2 = [] if gqa_fold_info is not None else atomic_outputs
                launch = LaunchMeta(
                    target=target,
                    grid_expr=(grid_x_p4, grid_y_p4, "1"),
                    block_dims=(thr_mq, 1, 1),
                    dynamic_smem_bytes=_compute_dyn_smem_bytes(body),
                    threads_per_cta=thr_mq,
                    uses_atomic=eff_uses_atomic_2,
                    atomic_outputs=eff_atomic_outs_2,
                    warp_size=ws,
                    min_blocks_per_sm=min_ctas_2,
                )
                return KernelModule(
                    name=prog.name, target=target, program=prog,
                    params=prog.all_params(), dim_args=tp.dims, launch=launch,
                    body=body, sched_dict=sched, q_vec=list(q_vec),
                    output_ast_exprs=_collect_output_ast_exprs(tp),
                )

            # ================================================================
            # Pattern-4 High-Performance 6-Lever Fast Path (`q_resident="reg"`)
            #   1. Register-resident Q (`_q_frag[BK/16][4]`, ZERO sQ SMEM!)
            #   2. 3-slab cross-KV cp.async pipeline (`sK[2]` + `sV[1]`, 24/48 KiB)
            #   3. BK = BD = head_dim_tile (64 or 128) specialisation
            #   4. ldmatrix.x4 / ldmatrix.x4.trans + 2-slot ping-pong __kv[2][4]
            #   5. Tight in-place S_acc Softmax + in-place P pack + LAZY_RESC + ex2.approx.ftz
            #   6. rev_causal / gqa_swizzle, warp guard, launch_bounds, packed 32-bit epilogue
            # ================================================================
            if use_q_reg_res:
                c0_node, (_, _, a_t, a_pref, b_t, b_pref) = sep_contracts_p4[0]
                ci0 = tp.contracts[c0_node.node_id]
                swz_qk_b = swz_qk.bit_length() if swz_qk > 0 else 0
                swz_vr_b = swz_v_row.bit_length() if swz_v_row > 0 else 0
                swz_m_bits = 4 if is_fp8_p4 else 3
                swz_k_s = SwizzleSpec(B=swz_qk_b, M=swz_m_bits, S=swz_qk_b, slab_elems=bc_mq * bk_qk, width_bytes=16, active_lanes=8, row_stride=bk_qk) if swz_qk > 0 else None
                swz_v_s = SwizzleSpec(B=swz_vr_b, M=swz_m_bits, S=swz_vr_b, slab_elems=bc_mq * bd_tile, width_bytes=16, active_lanes=8, row_stride=bd_tile) if swz_v_row > 0 else None
                # Configurable 2/3/4-slab SMEM pipeline (`sync_2slab`: sK[1]+sV[1], `pipe_3slab`: sK[2]+sV[1], `dbl_4slab`: sK[2]+sV[2])
                sk_stages = 1 if kv_buf_mode == "sync_2slab" else 2
                sv_stages = 2 if kv_buf_mode == "dbl_4slab" else 1
                body.append(KDeclSmem(f"sK_{c0_node.node_id}", v_dt, elems_per_stage=bc_mq * bk_qk, stages=sk_stages, swizzle=swz_k_s, dynamic=True))
                body.append(KDeclSmem("sV", v_dt, elems_per_stage=bc_mq * bd_tile, stages=sv_stages, swizzle=swz_v_s, dynamic=True))

                al_elem_mask = 15 if is_fp8_p4 else 7
                body.append(KDeclScalar(
                    "al_q", "bool",
                    KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){a_t}"), KLit(15, "u64")), KLit(0, "u64")),
                           KBinOp("==", KBinOp("&", KVar(ci0.k_dim), KLit(al_elem_mask, "i32")), KLit(0, "i32"))),
                ))
                body.append(KDeclScalar(
                    "al_k", "bool",
                    KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){b_t}"), KLit(15, "u64")), KLit(0, "u64")),
                           KBinOp("==", KBinOp("&", KVar(ci0.k_dim), KLit(al_elem_mask, "i32")), KLit(0, "i32"))),
                ))
                body.append(KDeclScalar(
                    "al_v", "bool",
                    KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){v_tensor}"), KLit(15, "u64")), KLit(0, "u64")),
                           KBinOp("==", KBinOp("&", KVar(vdim), KLit(al_elem_mask, "i32")), KLit(0, "i32"))),
                ))

                # Detect packable direct 32-bit bf16x2/f16x2 epilogue output stores & hoist per-head output pointers!
                # Supports BOTH BHSD [B, H, N, D] (row_stride = D) AND BSHD [B, N, H, D] / general layouts (row_stride = prod(shape[ax+1:]))!
                def _analyze_p4_row_hoist(
                    shape: Tuple[str, ...],
                    pref_exprs: Sequence[Expr],
                    row_var: str,
                    other_var: str,
                    col_dim: str,
                ) -> Tuple[bool, Optional[int], KExpr]:
                    """Return `(hoist_ok, row_axis, row_stride_kexpr)` for CTA-uniform per-head pointer hoisting."""
                    if len(pref_exprs) + 1 != len(shape) or len(pref_exprs) < 1:
                        return False, None, KVar(col_dim)
                    match_axes = [
                        ax for ax, ix in enumerate(pref_exprs)
                        if isinstance(ix, VarRef) and ix.name == row_var
                    ]
                    if len(match_axes) != 1:
                        return False, None, KVar(col_dim)
                    r_ax = match_axes[0]
                    for ax, ix in enumerate(pref_exprs):
                        if ax == r_ax:
                            continue
                        fvs = _free_vars_expr(ix)
                        if row_var in fvs or (other_var and other_var in fvs):
                            return False, None, KVar(col_dim)
                    stride_e: KExpr = KVar(shape[r_ax + 1])
                    for d_nm in shape[r_ax + 2 :]:
                        stride_e = KBinOp("*", stride_e, KVar(d_nm))
                    return True, r_ax, stride_e

                packable_par_stores: Dict[int, StoreStmt] = {}
                hoisted_o_ptrs: Dict[int, Tuple[str, KExpr]] = {}
                for pi, pst in enumerate(post_stmts):
                    if isinstance(pst, ParStmt) and len(pst.body) == 1 and isinstance(pst.body[0], StoreStmt):
                        ist = pst.body[0]
                        op_out = tp.output_map[ist.target]
                        if (
                            op_out.dtype in ("bf16", "f16")
                            and not ist.is_atomic
                            and len(ist.indices) >= 1
                            and isinstance(ist.indices[-1], VarRef)
                            and ist.indices[-1].name == pst.var
                            and all(pst.var not in _free_vars_expr(ix) for ix in ist.indices[:-1])
                        ):
                            packable_par_stores[pi] = ist
                            body.append(KDeclScalar(
                                f"_al_o_{ist.target}", "bool",
                                KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){ist.target}"), KLit(3, "u64")), KLit(0, "u64")),
                                       KBinOp("==", KBinOp("&", KVar(vdim), KLit(1, "i32")), KLit(0, "i32"))),
                            ))
                            o_hok, o_rax, o_stride_e = _analyze_p4_row_hoist(
                                op_out.shape, ist.indices[:-1], q_var, c_var, vdim
                            )
                            if o_hok and o_rax is not None:
                                o_pref_zero = _lower_prefix_kexprs(
                                    ist.indices[:-1], tp, {q_var: KLit(0, "i32")}, fast_math
                                ) + [KLit(0, "i32")]
                                oh_nm = f"_Oh_{pi}"
                                body.append(KDeclPtr(oh_nm, ist.target, _u64_offset(op_out.shape, o_pref_zero), op_out.dtype, is_const=False))
                                if o_rax < len(ist.indices) - 2:
                                    os_nm = f"_o_rstride_{pi}"
                                    body.append(KDeclScalar(os_nm, "i32", o_stride_e))
                                    hoisted_o_ptrs[pi] = (oh_nm, KVar(os_nm))
                                else:
                                    hoisted_o_ptrs[pi] = (oh_nm, KVar(vdim))

                if is_softmax:
                    pure_scale_expr, score_mask_cond, score_mask_sentinel = _analyze_p4_pure_scale(
                        fold, score_expr, item_act_expr, c0_node.node_id, q_var, c_var, skip_scalar_lets_p4,
                    )
                else:
                    pure_scale_expr, score_mask_cond, score_mask_sentinel = None, None, None
                log2e_lit = KLit(1.4426950408889634, "f32")
                body.append(KDeclScalar("_neg_inf", "f32", KUnOp("u32_as_f32", KVar("0xFF800000u"))))
                if pure_scale_expr is not None:
                    body.append(KDeclScalar("_raw_scale", "f32", _lower_expr(pure_scale_expr, tp, {}, {}, fast_math)))
                    body.append(KDeclScalar("_pos_scale", "bool", KBinOp(">", KVar("_raw_scale"), KLit(0.0, "f32"))))
                    if fast_math:
                        body.append(KDeclScalar("_s_mult", "f32", KSelect(KVar("_pos_scale"), KBinOp("*", KVar("_raw_scale"), log2e_lit), log2e_lit)))
                    else:
                        body.append(KDeclScalar("_s_mult", "f32", KSelect(KVar("_pos_scale"), KVar("_raw_scale"), KLit(1.0, "f32"))))
                    body.append(KDeclScalar("_m_ep_scale", "f32", KSelect(KVar("_pos_scale"), KVar("_raw_scale"), KLit(1.0, "f32"))))
                    if score_mask_sentinel is not None:
                        sent_k = _lower_expr(score_mask_sentinel, tp, {}, {}, fast_math)
                        body.append(KDeclScalar("_mask_sent", "f32", KSelect(KVar("_pos_scale"), KBinOp("/", sent_k, KVar("_raw_scale")), sent_k)))
                elif is_softmax:
                    body.append(KDeclScalar("_s_mult", "f32", log2e_lit if fast_math else KLit(1.0, "f32")))

                log2_k8 = k8_qk.bit_length() - 1
                log2_d8 = d8_v.bit_length() - 1
                shift16_p4 = 4 if is_fp8_p4 else 3
                k_unroll = min(8, max(1, (bc_mq * k8_qk) // thr_mq))
                v_unroll = min(8, max(1, (bc_mq * d8_v) // thr_mq))
                s_acc_nm = f"S_acc_{c0_node.node_id}"
                max_monoid = MonoidInfo("Max", ("Max",), state_arity=1, input_arity=1)
                sum_monoid = MonoidInfo("Sum", ("Sum",), state_arity=1, input_arity=1)
                a_shape = tp.input_map[a_t].shape
                b_shape = tp.input_map[b_t].shape
                v_shape = tp.input_map[v_tensor].shape
                b_pref_k = _lower_prefix_kexprs(b_pref, tp, {c_var: KVar("_gkv")}, fast_math)
                v_pref_k = _lower_prefix_kexprs(v_pref_exprs, tp, {c_var: KVar("_vkv")}, fast_math)
                a_pref_r0 = _lower_prefix_kexprs(a_pref, tp, {q_var: KVar("_qr0")}, fast_math)
                a_pref_r1 = _lower_prefix_kexprs(a_pref, tp, {q_var: KVar("_qr1")}, fast_math)

                # Universal Per-Head Base Pointer Hoisting (`_Qh`, `_Kh`, `_Vh`) once at CTA entry!
                # Supports BOTH BHSD `[B, H, N, D]` (`row_stride = D`) AND BSHD `[B, N, H, D]` (`row_stride = H * D`)
                # as well as arbitrary single-axis row-strided layouts!
                # Turns all inner-loop Q/K/V addressing into cheap 32-bit offsets (`row * row_stride + col`)
                # and eliminates 100+ 64-bit `(u64)` multiplications from the hot KV loop!
                q_hoist_ok, q_rax, q_rstride_raw = _analyze_p4_row_hoist(a_shape, a_pref, q_var, c_var, ci0.k_dim)
                k_hoist_ok, k_rax, k_rstride_raw = _analyze_p4_row_hoist(b_shape, b_pref, c_var, q_var, ci0.k_dim)
                v_hoist_ok, v_rax, v_rstride_raw = _analyze_p4_row_hoist(v_shape, v_pref_exprs, c_var, q_var, vdim)
                q_ptr_nm = "_Qh" if q_hoist_ok else a_t
                k_ptr_nm = "_Kh" if k_hoist_ok else b_t
                v_ptr_nm = "_Vh" if v_hoist_ok else v_tensor
                q_row_stride_e: KExpr = KVar(ci0.k_dim)
                k_row_stride_e: KExpr = KVar(ci0.k_dim)
                v_row_stride_e: KExpr = KVar(vdim)
                if q_hoist_ok and q_rax is not None:
                    a_pref_zero = _lower_prefix_kexprs(a_pref, tp, {q_var: KLit(0, "i32")}, fast_math) + [KLit(0, "i32")]
                    body.append(KDeclPtr("_Qh", a_t, _u64_offset(a_shape, a_pref_zero), v_dt, is_const=True))
                    if q_rax < len(a_pref) - 1:
                        body.append(KDeclScalar("_q_rstride", "i32", q_rstride_raw))
                        q_row_stride_e = KVar("_q_rstride")
                if k_hoist_ok and k_rax is not None:
                    b_pref_zero = _lower_prefix_kexprs(b_pref, tp, {c_var: KLit(0, "i32")}, fast_math) + [KLit(0, "i32")]
                    body.append(KDeclPtr("_Kh", b_t, _u64_offset(b_shape, b_pref_zero), v_dt, is_const=True))
                    if k_rax < len(b_pref) - 1:
                        body.append(KDeclScalar("_k_rstride", "i32", k_rstride_raw))
                        k_row_stride_e = KVar("_k_rstride")
                if v_hoist_ok and v_rax is not None:
                    v_pref_zero = _lower_prefix_kexprs(v_pref_exprs, tp, {c_var: KLit(0, "i32")}, fast_math) + [KLit(0, "i32")]
                    body.append(KDeclPtr("_Vh", v_tensor, _u64_offset(v_shape, v_pref_zero), v_dt, is_const=True))
                    if v_rax < len(v_pref_exprs) - 1:
                        body.append(KDeclScalar("_v_rstride", "i32", v_rstride_raw))
                        v_row_stride_e = KVar("_v_rstride")

                def _k_elem_off(gkv_e: KExpr, gk_e: KExpr) -> KExpr:
                    if k_hoist_ok:
                        return KBinOp("+", KBinOp("*", gkv_e, k_row_stride_e), gk_e)
                    # Always re-lower prefix expressions using the caller's actual `gkv_e` (never stale `_gkv`!)
                    return _u64_offset(b_shape, _lower_prefix_kexprs(b_pref, tp, {c_var: gkv_e}, fast_math) + [gk_e])

                def _v_elem_off(vkv_e: KExpr, vd_e: KExpr) -> KExpr:
                    if v_hoist_ok:
                        return KBinOp("+", KBinOp("*", vkv_e, v_row_stride_e), vd_e)
                    # Always re-lower prefix expressions using the caller's actual `vkv_e` (never stale `_vkv`!)
                    return _u64_offset(v_shape, _lower_prefix_kexprs(v_pref_exprs, tp, {c_var: vkv_e}, fast_math) + [vd_e])

                def _emit_load_q_reg(k_off_base: Optional[KExpr] = None) -> List[KStmt]:
                    """Load warp's 16 x bk_qk Q tile directly from GMEM into `_q_frag[bk_qk//mma_k][4]` (zero SMEM!).
                    Scoped locally with 32-bit head-relative offsets when `q_hoist_ok`!"""
                    q_al_b: List[KStmt] = []
                    q_un_b: List[KStmt] = []
                    q_step_k = 32 if is_fp8_p4 else 16
                    q_half_k = 16 if is_fp8_p4 else 8
                    q_lane_mul = 4 if is_fp8_p4 else 2
                    for kt_i in range(bk_qk // q_step_k):
                        base_kt = KBinOp("+", KLit(kt_i * q_step_k, "i32"), KBinOp("*", KVar("mt"), KLit(q_lane_mul, "i32")))
                        ka_e = KBinOp("+", k_off_base, base_kt) if k_off_base is not None else base_kt
                        kb_e = KBinOp("+", ka_e, KLit(q_half_k, "i32"))
                        for sub_idx, (row_v, row_off_v, col_e) in enumerate((
                            ("_qr0", "_q_off0", ka_e),
                            ("_qr1", "_q_off1", ka_e),
                            ("_qr0", "_q_off0", kb_e),
                            ("_qr1", "_q_off1", kb_e),
                        )):
                            in_b = KBinOp("&&", KBinOp("<", KVar(row_v), KVar(q_bound)), KBinOp("<", col_e, KVar(ci0.k_dim)))
                            if is_fp8_p4:
                                q_al_b.append(KAssign(
                                    KArrayRef("_q_frag", [KLit(kt_i, "i32"), KLit(sub_idx, "i32")]),
                                    KSelect(
                                        in_b,
                                        KLoadGmem(q_ptr_nm, KBinOp("+", KVar(row_off_v), col_e), dtype="u8x4_raw", use_i32_offset=q_hoist_ok),
                                        KLit(0, "i32"),
                                    ),
                                ))
                                b_parts: List[KExpr] = []
                                for bi in range(4):
                                    ce_i = col_e if bi == 0 else KBinOp("+", col_e, KLit(bi, "i32"))
                                    cond_i = in_b if bi == 0 else KBinOp("&&", KBinOp("<", KVar(row_v), KVar(q_bound)), KBinOp("<", ce_i, KVar(ci0.k_dim)))
                                    bv = KSelect(cond_i, KLoadGmem(q_ptr_nm, KBinOp("+", KVar(row_off_v), ce_i), dtype="u8_raw", use_i32_offset=q_hoist_ok), KLit(0, "i32"))
                                    b_parts.append(bv if bi == 0 else KBinOp("<<", bv, KLit(bi * 8, "i32")))
                                pk_e = KBinOp("|", KBinOp("|", b_parts[0], b_parts[1]), KBinOp("|", b_parts[2], b_parts[3]))
                                q_un_b.append(KAssign(KArrayRef("_q_frag", [KLit(kt_i, "i32"), KLit(sub_idx, "i32")]), pk_e))
                            else:
                                q_al_b.append(KAssign(
                                    KArrayRef("_q_frag", [KLit(kt_i, "i32"), KLit(sub_idx, "i32")]),
                                    KSelect(
                                        in_b,
                                        KLoadGmem(q_ptr_nm, KBinOp("+", KVar(row_off_v), col_e), dtype="u16x2_raw", use_i32_offset=q_hoist_ok),
                                        KLit(0, "i32"),
                                    ),
                                ))
                                lo_v = KSelect(
                                    in_b,
                                    KLoadGmem(q_ptr_nm, KBinOp("+", KVar(row_off_v), col_e), dtype="u16_raw", use_i32_offset=q_hoist_ok),
                                    KLit(0, "i32"),
                                )
                                hi_v = KSelect(
                                    KBinOp("&&", KBinOp("<", KVar(row_v), KVar(q_bound)), KBinOp("<", KBinOp("+", col_e, KLit(1, "i32")), KVar(ci0.k_dim))),
                                    KLoadGmem(q_ptr_nm, KBinOp("+", KVar(row_off_v), KBinOp("+", col_e, KLit(1, "i32"))), dtype="u16_raw", use_i32_offset=q_hoist_ok),
                                    KLit(0, "i32"),
                                )
                                q_un_b.append(KAssign(
                                    KArrayRef("_q_frag", [KLit(kt_i, "i32"), KLit(sub_idx, "i32")]),
                                    KBinOp("|", lo_v, KBinOp("<<", hi_v, KLit(16, "i32"))),
                                ))
                    q_off_decls = (
                        [
                            KDeclScalar("_q_off0", "i32", KBinOp("*", KVar("_qr0"), q_row_stride_e)),
                            KDeclScalar("_q_off1", "i32", KBinOp("*", KVar("_qr1"), q_row_stride_e)),
                        ]
                        if q_hoist_ok else [
                            KDeclScalar("_q_off0", "u64", _u64_offset(a_shape, a_pref_r0 + [KLit(0, "i32")])),
                            KDeclScalar("_q_off1", "u64", _u64_offset(a_shape, a_pref_r1 + [KLit(0, "i32")])),
                        ]
                    )
                    return [KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=[
                        KDeclScalar("_qr0", "i32", KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KVar("mg")))),
                        KDeclScalar("_qr1", "i32", KBinOp("+", KVar("_qr0"), KLit(8, "i32"))),
                        *q_off_decls,
                        KIf(KVar("al_q"), uniformity="ctaUniform", then_body=q_al_b, else_body=q_un_b),
                    ])]

                def _emit_cp_k_split(c_base_e: KExpr, k_base_e: KExpr, sl_e: KExpr, seg_hi_e: KExpr) -> List[KStmt]:
                    """Split unpredicated fast path + predicated tail path for K cp.async load."""
                    fast_cond = KBinOp(
                        "&&", KVar("al_k"),
                        KBinOp("&&", KBinOp("<=", KBinOp("+", c_base_e, KLit(bc_mq, "i32")), seg_hi_e),
                               KBinOp("<=", KBinOp("+", k_base_e, KLit(bk_qk, "i32")), KVar(ci0.k_dim))),
                    )
                    gk_init = KBinOp("<<", KVar("k8_i"), KLit(shift16_p4, "i32")) if (isinstance(k_base_e, KLit) and k_base_e.value == 0) else KBinOp("+", k_base_e, KBinOp("<<", KVar("k8_i"), KLit(shift16_p4, "i32")))
                    fast_loop = KLoop("idx", KVar("tid"), KLit(bc_mq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("c_i", "i32", KBinOp(">>", KVar("idx"), KLit(log2_k8, "i32"))),
                        KDeclScalar("k8_i", "i32", KBinOp("&", KVar("idx"), KLit(k8_qk - 1, "i32"))),
                        KDeclScalar("_gkv", "i32", KBinOp("+", c_base_e, KVar("c_i"))),
                        KDeclScalar("_gk", "i32", gk_init),
                        KAsyncCopyG2S(
                            f"sK_{c0_node.node_id}", sl_e, KVar("c_i"), KVar("k8_i"),
                            k_ptr_nm, _k_elem_off(KVar("_gkv"), KVar("_gk")),
                            KLit(True, "bool"), KVar("_gk"), KVar(ci0.k_dim),
                            v_dt, bk_qk, swz_qk, "al_k", thr_mq, bc_mq * k8_qk, unpredicated=True, use_i32_offset=k_hoist_ok,
                        ),
                    ], unroll=k_unroll)
                    slow_loop = KLoop("idx", KVar("tid"), KLit(bc_mq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("c_i", "i32", KBinOp(">>", KVar("idx"), KLit(log2_k8, "i32"))),
                        KDeclScalar("k8_i", "i32", KBinOp("&", KVar("idx"), KLit(k8_qk - 1, "i32"))),
                        KDeclScalar("_gkv", "i32", KBinOp("+", c_base_e, KVar("c_i"))),
                        KDeclScalar("_gk", "i32", gk_init),
                        KAsyncCopyG2S(
                            f"sK_{c0_node.node_id}", sl_e, KVar("c_i"), KVar("k8_i"),
                            k_ptr_nm, _k_elem_off(KVar("_gkv"), KVar("_gk")),
                            KBinOp("<", KVar("_gkv"), seg_hi_e), KVar("_gk"), KVar(ci0.k_dim),
                            v_dt, bk_qk, swz_qk, "al_k", thr_mq, bc_mq * k8_qk, unpredicated=False, use_i32_offset=k_hoist_ok,
                        ),
                    ])
                    return [KIf(fast_cond, uniformity="ctaUniform", then_body=[fast_loop], else_body=[slow_loop])]

                def _emit_cp_v_split(c_base_e: KExpr, d_base_e: KExpr, seg_hi_e: KExpr, v_sl_e: Optional[KExpr] = None) -> List[KStmt]:
                    """Split unpredicated fast path + predicated tail path for V cp.async load."""
                    fast_cond = KBinOp(
                        "&&", KVar("al_v"),
                        KBinOp("&&", KBinOp("<=", KBinOp("+", c_base_e, KLit(bc_mq, "i32")), seg_hi_e),
                               KBinOp("<=", KBinOp("+", d_base_e, KLit(bd_tile, "i32")), KVar(vdim))),
                    )
                    fast_loop = KLoop("idx", KVar("tid"), KLit(bc_mq * d8_v, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("_vj", "i32", KBinOp(">>", KVar("idx"), KLit(log2_d8, "i32"))),
                        KDeclScalar("_vd8", "i32", KBinOp("&", KVar("idx"), KLit(d8_v - 1, "i32"))),
                        KDeclScalar("_vkv", "i32", KBinOp("+", c_base_e, KVar("_vj"))),
                        KDeclScalar("_vd", "i32", KBinOp("+", d_base_e, KBinOp("<<", KVar("_vd8"), KLit(shift16_p4, "i32")))),
                        KAsyncCopyG2S(
                            "sV", v_sl_e, KVar("_vj"), KVar("_vd8"),
                            v_ptr_nm, _v_elem_off(KVar("_vkv"), KVar("_vd")),
                            KLit(True, "bool"), KVar("_vd"), KVar(vdim),
                            v_dt, bd_tile, swz_v_row, "al_v", thr_mq, bc_mq * d8_v, unpredicated=True, use_i32_offset=v_hoist_ok,
                        ),
                    ], unroll=v_unroll)
                    slow_loop = KLoop("idx", KVar("tid"), KLit(bc_mq * d8_v, "i32"), KLit(thr_mq, "i32"), [
                        KDeclScalar("_vj", "i32", KBinOp(">>", KVar("idx"), KLit(log2_d8, "i32"))),
                        KDeclScalar("_vd8", "i32", KBinOp("&", KVar("idx"), KLit(d8_v - 1, "i32"))),
                        KDeclScalar("_vkv", "i32", KBinOp("+", c_base_e, KVar("_vj"))),
                        KDeclScalar("_vd", "i32", KBinOp("+", d_base_e, KBinOp("<<", KVar("_vd8"), KLit(shift16_p4, "i32")))),
                        KAsyncCopyG2S(
                            "sV", v_sl_e, KVar("_vj"), KVar("_vd8"),
                            v_ptr_nm, _v_elem_off(KVar("_vkv"), KVar("_vd")),
                            KBinOp("<", KVar("_vkv"), seg_hi_e), KVar("_vd"), KVar(vdim),
                            v_dt, bd_tile, swz_v_row, "al_v", thr_mq, bc_mq * d8_v, unpredicated=False, use_i32_offset=v_hoist_ok,
                        ),
                    ])
                    return [KIf(fast_cond, uniformity="ctaUniform", then_body=[fast_loop], else_body=[slow_loop])]

                def _build_p4_reg_block() -> List[KStmt]:
                    qstmts: List[KStmt] = []
                    # Load Q ONCE into MMA A-fragment registers `_q_frag[bk_qk//mma_k][4]` before KV loop!
                    q_mma_k = 32 if is_fp8_p4 else 16
                    qstmts.append(KDeclArray("_q_frag", "u32", [bk_qk // q_mma_k, 4]))
                    qstmts.extend(_emit_load_q_reg(None))

                    # Symbolic interval / disjoint-union skipping + per-warp bounds + uniform need_mask!
                    skip_plan = extract_fold_active_interval(fold, minfo, tp, [op.var for op in outer_pars])
                    skip_exact = (skip_plan is not None) and _sym_pred_is_exact(skip_plan.pred)
                    seg_records: List[Tuple[KExpr, KExpr, Optional[KExpr], Optional[KExpr], Optional[KExpr], Optional[KExpr]]] = [
                        (KLit(0, "i32"), KVar(c_bound), None, None, None, None)
                    ]
                    if skip_plan is not None:
                        act_ivs = skip_plan.active_intervals()
                        q_ok = all(
                            _sym_bound_monotone_nondec(iv.lo, q_var) and _sym_bound_monotone_nondec(iv.hi, q_var)
                            for iv in act_ivs
                        )
                        rg_ok = (
                            skip_plan.runtime_full_guard is None
                            or q_var not in _free_vars_expr(skip_plan.runtime_full_guard)
                        )
                        if q_ok and rg_ok:
                            qstmts.append(KDeclScalar("_q_min", "i32", KVar("q_base")))
                            qstmts.append(KDeclScalar(
                                "_q_max", "i32",
                                KSelect(
                                    KBinOp("<", KBinOp("+", KVar("q_base"), KLit(bq - 1, "i32")), KBinOp("-", KVar(q_bound), KLit(1, "i32"))),
                                    KBinOp("+", KVar("q_base"), KLit(bq - 1, "i32")),
                                    KBinOp("-", KVar(q_bound), KLit(1, "i32")),
                                ),
                            ))
                            qstmts.append(KDeclScalar("_qw_min", "i32", KBinOp("+", KVar("q_base"), KBinOp("*", KVar("wid"), KLit(16, "i32")))))
                            qstmts.append(KDeclScalar(
                                "_qw_max", "i32",
                                KSelect(
                                    KBinOp("<", KBinOp("+", KVar("_qw_min"), KLit(15, "i32")), KBinOp("-", KVar(q_bound), KLit(1, "i32"))),
                                    KBinOp("+", KVar("_qw_min"), KLit(15, "i32")),
                                    KBinOp("-", KVar(q_bound), KLit(1, "i32")),
                                ),
                            ))
                            rg_k = _lower_expr(skip_plan.runtime_full_guard, tp, {}, {}, False) if skip_plan.runtime_full_guard is not None else None
                            seg_records = []
                            if len(act_ivs) == 1:
                                iv = act_ivs[0]
                                raw_lo = _sym_bound_subst(iv.lo, q_var, KVar("_q_min"))
                                raw_hi = _sym_bound_subst(iv.hi, q_var, KVar("_q_max"))
                                c_lo = KSelect(KBinOp("<", raw_lo, KLit(0, "i32")), KLit(0, "i32"),
                                               KSelect(KBinOp(">", raw_lo, KVar(c_bound)), KVar(c_bound), raw_lo))
                                c_hi = KSelect(KBinOp("<", raw_hi, KLit(0, "i32")), KLit(0, "i32"),
                                               KSelect(KBinOp(">", raw_hi, KVar(c_bound)), KVar(c_bound), raw_hi))
                                if rg_k is not None:
                                    c_lo = KSelect(rg_k, KLit(0, "i32"), c_lo)
                                    c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                                c_hi = KSelect(KBinOp("<", c_hi, c_lo), c_lo, c_hi)
                                lo_nm, hi_nm = "_bseg_lo_0", "_bseg_hi_0"
                                qstmts.append(KDeclScalar(lo_nm, "i32", c_lo))
                                qstmts.append(KDeclScalar(hi_nm, "i32", c_hi))
                                w_hi_raw = _sym_bound_subst(iv.hi, q_var, KVar("_qw_max"))
                                w_hi_cl = KSelect(KBinOp("<", w_hi_raw, KVar(lo_nm)), KVar(lo_nm),
                                                  KSelect(KBinOp(">", w_hi_raw, KVar(hi_nm)), KVar(hi_nm), w_hi_raw))
                                if rg_k is not None:
                                    w_hi_cl = KSelect(rg_k, KVar(hi_nm), w_hi_cl)
                                w_hi_final = KSelect(KBinOp(">", KVar(ci0.k_dim), KLit(bk_qk, "i32")), KVar(hi_nm), w_hi_cl)
                                whi_nm = "_wseg_hi_0"
                                qstmts.append(KDeclScalar(whi_nm, "i32", w_hi_final))
                                iv_lo_wmax = _sym_bound_subst(iv.lo, q_var, KVar("_qw_max")) if skip_exact else None
                                iv_hi_wmin = _sym_bound_subst(iv.hi, q_var, KVar("_qw_min")) if skip_exact else None
                                seg_records.append((KVar(lo_nm), KVar(hi_nm), KVar(whi_nm), iv_lo_wmax, iv_hi_wmin, rg_k))
                            else:
                                # Multi-segment disjoint union (e.g. attention sinks + sliding window in ANY order):
                                # 1) Clamp each interval to [0, c_bound] and enforce hi >= lo.
                                raw_segs: List[List[Optional[str]]] = []
                                for si, iv in enumerate(act_ivs):
                                    raw_lo = _sym_bound_subst(iv.lo, q_var, KVar("_q_min"))
                                    raw_hi = _sym_bound_subst(iv.hi, q_var, KVar("_q_max"))
                                    c_lo = KSelect(KBinOp("<", raw_lo, KLit(0, "i32")), KLit(0, "i32"),
                                                   KSelect(KBinOp(">", raw_lo, KVar(c_bound)), KVar(c_bound), raw_lo))
                                    c_hi = KSelect(KBinOp("<", raw_hi, KLit(0, "i32")), KLit(0, "i32"),
                                                   KSelect(KBinOp(">", raw_hi, KVar(c_bound)), KVar(c_bound), raw_hi))
                                    c_hi = KSelect(KBinOp("<", c_hi, c_lo), c_lo, c_hi)
                                    w_hi_raw = _sym_bound_subst(iv.hi, q_var, KVar("_qw_max"))
                                    w_hi_cl = KSelect(KBinOp("<", w_hi_raw, c_lo), c_lo,
                                                      KSelect(KBinOp(">", w_hi_raw, c_hi), c_hi, w_hi_raw))
                                    if rg_k is not None:
                                        if si == 0:
                                            c_lo = KSelect(rg_k, KLit(0, "i32"), c_lo)
                                            c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                                            w_hi_cl = KSelect(rg_k, KVar(c_bound), w_hi_cl)
                                        else:
                                            c_lo = KSelect(rg_k, KVar(c_bound), c_lo)
                                            c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                                            w_hi_cl = KSelect(rg_k, KVar(c_bound), w_hi_cl)
                                    rlo_nm, rhi_nm, rwhi_nm = f"_rseg_lo_{si}", f"_rseg_hi_{si}", f"_rseg_whi_{si}"
                                    qstmts.append(KDeclScalar(rlo_nm, "i32", c_lo))
                                    qstmts.append(KDeclScalar(rhi_nm, "i32", c_hi))
                                    qstmts.append(KDeclScalar(rwhi_nm, "i32", w_hi_cl))
                                    if skip_exact:
                                        mlo_nm, mhi_nm = f"_rseg_mlo_{si}", f"_rseg_mhi_{si}"
                                        qstmts.append(KDeclScalar(mlo_nm, "i32", _sym_bound_subst(iv.lo, q_var, KVar("_qw_max"))))
                                        qstmts.append(KDeclScalar(mhi_nm, "i32", _sym_bound_subst(iv.hi, q_var, KVar("_qw_min"))))
                                    else:
                                        mlo_nm, mhi_nm = None, None
                                    raw_segs.append([rlo_nm, rhi_nm, rwhi_nm, mlo_nm, mhi_nm])
                                # 2) Runtime compare-and-swap sorting network by ascending `lo` so `prev_end`
                                #    disjointification NEVER drops an earlier-starting segment!
                                sw_id = 0
                                for i_s in range(len(raw_segs)):
                                    for j_s in range(i_s + 1, len(raw_segs)):
                                        sw_nm = f"_seg_sw_{sw_id}"
                                        qstmts.append(KDeclScalar(
                                            sw_nm, "bool",
                                            KBinOp("<", KVar(raw_segs[j_s][0]), KVar(raw_segs[i_s][0])),  # type: ignore[arg-type]
                                        ))
                                        new_i: List[Optional[str]] = []
                                        new_j: List[Optional[str]] = []
                                        for fi, tag in enumerate(("lo", "hi", "whi", "mlo", "mhi")):
                                            vi, vj = raw_segs[i_s][fi], raw_segs[j_s][fi]
                                            if vi is None or vj is None:
                                                new_i.append(None)
                                                new_j.append(None)
                                                continue
                                            ni_nm = f"_sseg_{tag}_{sw_id}a"
                                            nj_nm = f"_sseg_{tag}_{sw_id}b"
                                            qstmts.append(KDeclScalar(ni_nm, "i32", KSelect(KVar(sw_nm), KVar(vj), KVar(vi))))
                                            qstmts.append(KDeclScalar(nj_nm, "i32", KSelect(KVar(sw_nm), KVar(vi), KVar(vj))))
                                            new_i.append(ni_nm)
                                            new_j.append(nj_nm)
                                        raw_segs[i_s] = new_i
                                        raw_segs[j_s] = new_j
                                        sw_id += 1
                                # 3) Enforce strict disjointness after sorting (`lo_i >= prev_end`) and compute
                                #    union-safe per-warp upper bound covering every original interval overlapping seg i.
                                prev_end: Optional[KExpr] = None
                                for si, rseg in enumerate(raw_segs):
                                    s_lo: KExpr = KVar(rseg[0])  # type: ignore[arg-type]
                                    s_hi: KExpr = KVar(rseg[1])  # type: ignore[arg-type]
                                    if prev_end is not None:
                                        s_lo = KSelect(KBinOp("<", s_lo, prev_end), prev_end, s_lo)
                                    s_hi = KSelect(KBinOp("<", s_hi, s_lo), s_lo, s_hi)
                                    lo_nm, hi_nm = f"_bseg_lo_{si}", f"_bseg_hi_{si}"
                                    qstmts.append(KDeclScalar(lo_nm, "i32", s_lo))
                                    qstmts.append(KDeclScalar(hi_nm, "i32", s_hi))
                                    # Union-safe warp upper bound over all sorted intervals overlapping [lo_nm, hi_nm)
                                    w_acc: KExpr = KVar(lo_nm)
                                    for rj in raw_segs:
                                        rj_lo = KVar(rj[0])   # type: ignore[arg-type]
                                        rj_hi = KVar(rj[1])   # type: ignore[arg-type]
                                        rj_wh = KVar(rj[2])   # type: ignore[arg-type]
                                        ov = KBinOp("&&", KBinOp(">", rj_hi, KVar(lo_nm)), KBinOp("<", rj_lo, KVar(hi_nm)))
                                        cl_wh = KSelect(KBinOp("<", rj_wh, KVar(lo_nm)), KVar(lo_nm),
                                                        KSelect(KBinOp(">", rj_wh, KVar(hi_nm)), KVar(hi_nm), rj_wh))
                                        cand = KSelect(ov, cl_wh, KVar(lo_nm))
                                        w_acc = KSelect(KBinOp(">", cand, w_acc), cand, w_acc)
                                    w_hi_final = KSelect(KBinOp(">", KVar(ci0.k_dim), KLit(bk_qk, "i32")), KVar(hi_nm), w_acc)
                                    whi_nm = f"_wseg_hi_{si}"
                                    qstmts.append(KDeclScalar(whi_nm, "i32", w_hi_final))
                                    iv_lo_wmax = KVar(rseg[3]) if rseg[3] is not None else None
                                    iv_hi_wmin = KVar(rseg[4]) if rseg[4] is not None else None
                                    seg_records.append((KVar(lo_nm), KVar(hi_nm), KVar(whi_nm), iv_lo_wmax, iv_hi_wmin, rg_k))
                                    prev_end = KVar(hi_nm)
                    elif score_mask_cond is not None and item_act_expr is None:
                        # Finite-sentinel mask (e.g. `mask(causal == 0 || kv <= q, s, -1e30)`):
                        # still extract exact interior-tile bounds so `_need_mask` hoists out of the 32-element score loop!
                        allowed_ints: Set[str] = set(tp.dims) | {op.var for op in outer_pars}
                        for inp in tp.program.inputs:
                            if not inp.shape and inp.dtype == "i32":
                                allowed_ints.add(inp.name)
                        sp_m, rg_m = _parse_sym_pred(score_mask_cond, c_var, allowed_ints)
                        if _sym_pred_is_exact(sp_m) and (rg_m is None or q_var not in _free_vars_expr(rg_m)):
                            m_ivs = extract_pred_union(c_bound, sp_m)
                            if len(m_ivs) == 1 and _sym_bound_monotone_nondec(m_ivs[0].lo, q_var) and _sym_bound_monotone_nondec(m_ivs[0].hi, q_var):
                                qstmts.append(KDeclScalar("_qw_min", "i32", KVar("q_base") if warps_mq == 1 else KBinOp("+", KVar("q_base"), KBinOp("*", KVar("wid"), KLit(16, "i32")))))
                                qstmts.append(KDeclScalar(
                                    "_qw_max", "i32",
                                    KSelect(
                                        KBinOp("<", KBinOp("+", KVar("_qw_min"), KLit(15, "i32")), KBinOp("-", KVar(q_bound), KLit(1, "i32"))),
                                        KBinOp("+", KVar("_qw_min"), KLit(15, "i32")),
                                        KBinOp("-", KVar(q_bound), KLit(1, "i32")),
                                    ),
                                ))
                                rg_mk = _lower_expr(rg_m, tp, {}, {}, False) if rg_m is not None else None
                                iv_lo_wmax = _sym_bound_subst(m_ivs[0].lo, q_var, KVar("_qw_max"))
                                iv_hi_wmin = _sym_bound_subst(m_ivs[0].hi, q_var, KVar("_qw_min"))
                                seg_records = [(KLit(0, "i32"), KVar(c_bound), None, iv_lo_wmax, iv_hi_wmin, rg_mk)]
                                skip_exact = True

                    d0_b: List[KStmt] = [
                        KDeclArray("O_acc", "f32", [1, wn_o, 4], init_val=KLit(0.0, "f32")),
                    ]
                    if is_softmax:
                        d0_b.extend([
                            KDeclArray("m_acc", "f32", [2], init_val=KVar("_neg_inf")),
                            KDeclArray("l_acc", "f32", [2], init_val=KLit(0.0, "f32")),
                        ])

                    for si, (seg_lo, seg_hi, w_seg_hi, iv_lo_wmax, iv_hi_wmin, rg_k) in enumerate(seg_records):
                        # Build Step B (GEMM 1 + Tight In-Place OnlineSoftmax/Backward-Weight + P Pack)
                        s_zero_stmts: List[KStmt] = [
                            KAssign(KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_z, "i32"), KLit(sc_z, "i32")]), KLit(0.0, "f32"))
                            for tn_z in range(wn_s) for sc_z in range(4)
                        ]
                        gemm1_stmts: List[KStmt] = [
                            *s_zero_stmts,
                            KTcMmaGrid(
                                acc_array=s_acc_nm, smem_a="", smem_b=f"sK_{c0_node.node_id}",
                                dtype=v_dt, smem_dtype=v_dt, bm=bq, bn=bc_mq, bk=bk_qk,
                                wm_tiles=1, wn_tiles=wn_s,
                                warp_m_off=KBinOp("*", KVar("wid"), KLit(16, "i32")),
                                warp_n_off=KLit(0, "i32"),
                                slot_a=None, slot_b=KVar("_k_slot"),
                                mma_k=(32 if is_fp8_p4 else 16),
                                swz_mask_a=0, swz_mask_b=swz_qk,
                                use_ldmatrix=True, unroll_k=bk_qk // (32 if is_fp8_p4 else 16),
                                warp_size=32, warps_m=warps_mq, warps_n=1,
                                reg_a_array="_q_frag", use_ldmatrix_x4_pingpong=(not is_fp8_p4),
                            ),
                        ]
                        # Rare runtime D_qk > bk_qk exact tail fallback (32-bit head offsets + reused scalars + #pragma unroll 1 -> 0 spill!)
                        _xk_r0 = KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KVar("mg")))
                        _xk_r1 = KBinOp("+", _xk_r0, KLit(8, "i32"))
                        _xk_q0_base = KBinOp("*", KVar("_xqr0"), q_row_stride_e) if q_hoist_ok else _u64_offset(a_shape, _lower_prefix_kexprs(a_pref, tp, {q_var: KVar("_xqr0")}, fast_math) + [KLit(0, "i32")])
                        _xk_q1_base = KBinOp("*", KVar("_xqr1"), q_row_stride_e) if q_hoist_ok else _u64_offset(a_shape, _lower_prefix_kexprs(a_pref, tp, {q_var: KVar("_xqr1")}, fast_math) + [KLit(0, "i32")])
                        xk_body: List[KStmt] = [
                            KDeclScalar("_xq0", "f32", KSelect(KVar("_xq0_ok"), KLoadGmem(q_ptr_nm, KBinOp("+", KVar("_xq0_b"), KVar("_kb")), dtype=v_dt, use_i32_offset=q_hoist_ok), KLit(0.0, "f32"))),
                            KDeclScalar("_xq1", "f32", KSelect(KVar("_xq1_ok"), KLoadGmem(q_ptr_nm, KBinOp("+", KVar("_xq1_b"), KVar("_kb")), dtype=v_dt, use_i32_offset=q_hoist_ok), KLit(0.0, "f32"))),
                            KDeclScalar("_xk0", "f32", KLit(0.0, "f32")),
                            KDeclScalar("_xk1", "f32", KLit(0.0, "f32")),
                        ]
                        for tn_x in range(wn_s):
                            j0_x = KBinOp("+", KLit(tn_x * 8, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                            j1_x = KBinOp("+", j0_x, KLit(1, "i32"))
                            if k_hoist_ok:
                                k0_off = KBinOp("+", KVar("_xk_c0"), KBinOp("+", KBinOp("*", KLit(tn_x * 8, "i32"), k_row_stride_e), KVar("_kb")))
                                k1_off = KBinOp("+", k0_off, k_row_stride_e)
                            else:
                                k0_off = _k_elem_off(KBinOp("+", KVar("c0"), j0_x), KVar("_kb"))
                                k1_off = _k_elem_off(KBinOp("+", KVar("c0"), j1_x), KVar("_kb"))
                            s00 = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_x, "i32"), KLit(0, "i32")])
                            s01 = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_x, "i32"), KLit(1, "i32")])
                            s10 = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_x, "i32"), KLit(2, "i32")])
                            s11 = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_x, "i32"), KLit(3, "i32")])
                            xk_body.extend([
                                KAssign(KVar("_xk0"), KSelect(KBinOp("<", j0_x, KVar("c_len")), KLoadGmem(k_ptr_nm, k0_off, dtype=v_dt, use_i32_offset=k_hoist_ok), KLit(0.0, "f32"))),
                                KAssign(KVar("_xk1"), KSelect(KBinOp("<", j1_x, KVar("c_len")), KLoadGmem(k_ptr_nm, k1_off, dtype=v_dt, use_i32_offset=k_hoist_ok), KLit(0.0, "f32"))),
                                KAssign(s00, KFma(KVar("_xq0"), KVar("_xk0"), s00)),
                                KAssign(s01, KFma(KVar("_xq0"), KVar("_xk1"), s01)),
                                KAssign(s10, KFma(KVar("_xq1"), KVar("_xk0"), s10)),
                                KAssign(s11, KFma(KVar("_xq1"), KVar("_xk1"), s11)),
                            ])
                        xk_pre: List[KStmt] = [
                            KDeclScalar("_xqr0", "i32", _xk_r0),
                            KDeclScalar("_xqr1", "i32", _xk_r1),
                            KDeclScalar("_xq0_ok", "bool", KBinOp("<", KVar("_xqr0"), KVar(q_bound))),
                            KDeclScalar("_xq1_ok", "bool", KBinOp("<", KVar("_xqr1"), KVar(q_bound))),
                            KDeclScalar("_xq0_b", "i32" if q_hoist_ok else "u64", _xk_q0_base),
                            KDeclScalar("_xq1_b", "i32" if q_hoist_ok else "u64", _xk_q1_base),
                        ]
                        if k_hoist_ok:
                            xk_pre.append(KDeclScalar("_xk_c0", "i32", _k_elem_off(KBinOp("+", KVar("c0"), KBinOp("*", KVar("mt"), KLit(2, "i32"))), KLit(0, "i32"))))
                        xk_pre.append(KLoop("_kb", KLit(bk_qk, "i32"), KVar(ci0.k_dim), KLit(1, "i32"), xk_body, unroll=-1))
                        gemm1_stmts.append(KIf(
                            KBinOp(">", KVar(ci0.k_dim), KLit(bk_qk, "i32")),
                            uniformity="ctaUniform",
                            then_body=xk_pre,
                        ))

                        # Hoist uniform `_need_mask` check outside inner score loop!
                        tail_k_cond = KBinOp(">", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), seg_hi)
                        has_any_mask = (item_act_expr is not None) or (score_mask_cond is not None)
                        if pure_scale_expr is not None:
                            if not has_any_mask:
                                need_mask_e: KExpr = tail_k_cond
                            elif skip_exact and iv_lo_wmax is not None and iv_hi_wmin is not None:
                                inside_iv = KBinOp(
                                    "&&",
                                    KBinOp(">=", KVar("c0"), iv_lo_wmax),
                                    KBinOp("<=", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), iv_hi_wmin),
                                )
                                full_active = KBinOp("||", rg_k, inside_iv) if rg_k is not None else inside_iv
                                need_mask_e = KBinOp("||", tail_k_cond, KUnOp("!", full_active))
                            else:
                                need_mask_e = KLit(True, "bool")
                            gemm1_stmts.append(KDeclScalar("_need_mask", "bool", need_mask_e))

                        # Tight In-Place OnlineSoftmax / Backward-Weight + P Packing!
                        if is_softmax:
                            for half_i in range(2):
                                r_loc_e = KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KBinOp("+", KVar("mg"), KLit(half_i * 8, "i32")))
                                h_stmts: List[KStmt] = []
                                if pure_scale_expr is not None:
                                    # Negative/zero scale safety guard (uniform, never taken for normal positive scale!)
                                    neg_scale_fix: List[KStmt] = []
                                    for tn_i in range(wn_s):
                                        for sc_i in range(2):
                                            s_ref = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(half_i * 2 + sc_i, "i32")])
                                            neg_scale_fix.append(KAssign(s_ref, KBinOp("*", s_ref, KVar("_raw_scale"))))
                                    h_stmts.append(KIf(KUnOp("!", KVar("_pos_scale")), uniformity="ctaUniform", then_body=neg_scale_fix))

                                    # Hoisted uniform mask check (skipped on ~95% of interior tiles!)
                                    mask_b: List[KStmt] = [KDeclScalar("_gq_h", "i32", KBinOp("+", KVar("q_base"), r_loc_e))]
                                    for tn_i in range(wn_s):
                                        for sc_i in range(2):
                                            slot_i = half_i * 2 + sc_i
                                            j_e = KBinOp("+", KLit(tn_i * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                            gkv_e = KBinOp("+", KVar("c0"), j_e)
                                            in_k = KBinOp("<", j_e, KVar("c_len"))
                                            s_ref = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(slot_i, "i32")])
                                            if score_mask_cond is not None and score_mask_sentinel is not None:
                                                # Preserve exact finite sentinel (e.g. -1e30) for in-bounds masked items, -inf for OOB tail!
                                                m_cond_e = _lower_expr(score_mask_cond, tp, {q_var: KVar("_gq_h"), c_var: gkv_e}, {}, fast_math)
                                                if item_act_expr is not None:
                                                    act_e = _lower_expr(item_act_expr, tp, {q_var: KVar("_gq_h"), c_var: gkv_e}, {}, fast_math)
                                                    in_k_act: KExpr = KBinOp("&&", in_k, act_e)
                                                else:
                                                    in_k_act = in_k
                                                mask_b.append(KIf(
                                                    KUnOp("!", in_k_act), uniformity="laneVarying",
                                                    then_body=[KAssign(s_ref, KVar("_neg_inf"))],
                                                    else_body=[KIf(KUnOp("!", m_cond_e), uniformity="laneVarying", then_body=[KAssign(s_ref, KVar("_mask_sent"))])],
                                                ))
                                            else:
                                                if item_act_expr is not None:
                                                    act_e = _lower_expr(item_act_expr, tp, {q_var: KVar("_gq_h"), c_var: gkv_e}, {}, fast_math)
                                                    keep_e: KExpr = KBinOp("&&", in_k, act_e)
                                                else:
                                                    keep_e = in_k
                                                mask_b.append(KIf(KUnOp("!", keep_e), uniformity="laneVarying", then_body=[KAssign(s_ref, KVar("_neg_inf"))]))
                                    h_stmts.append(KIf(KVar("_need_mask"), uniformity="warpUniform", then_body=mask_b))
                                else:
                                    # Arbitrary general score expression / finite mask / softcap / ALiBi — still 100% in-place on S_acc!
                                    h_stmts.append(KDeclScalar("_gq_h", "i32", KBinOp("+", KVar("q_base"), r_loc_e)))
                                    for tn_i in range(wn_s):
                                        for sc_i in range(2):
                                            slot_i = half_i * 2 + sc_i
                                            j_e = KBinOp("+", KLit(tn_i * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                            gkv_e = KBinOp("+", KVar("c0"), j_e)
                                            vmap_h = {q_var: KVar("_gq_h"), c_var: gkv_e}
                                            s_ref = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(slot_i, "i32")])
                                            cmap_h = {c0_node.node_id: s_ref}
                                            el_b: List[KStmt] = []
                                            for bst in fold.body_stmts:
                                                assert isinstance(bst, LetStmt)
                                                if bst.targets[0] in skip_scalar_lets_p4:
                                                    continue
                                                el_b.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, vmap_h, cmap_h, fast_math)))
                                            assert score_expr is not None
                                            sv_e = _lower_expr(score_expr, tp, vmap_h, cmap_h, fast_math)
                                            if item_act_expr is not None:
                                                act_e = _lower_expr(item_act_expr, tp, vmap_h, cmap_h, fast_math)
                                                el_b.append(KAssign(s_ref, KSelect(act_e, sv_e, KVar("_neg_inf"))))
                                            else:
                                                el_b.append(KAssign(s_ref, sv_e))
                                            h_stmts.append(KIf(
                                                KBinOp("&&", KBinOp("<", KVar("_gq_h"), KVar(q_bound)), KBinOp("<", j_e, KVar("c_len"))),
                                                uniformity="laneVarying", then_body=el_b, else_body=[KAssign(s_ref, KVar("_neg_inf"))],
                                            ))

                                # Row max across thread's elements in S_acc + single 4-lane warp reduction!
                                h_stmts.append(KDeclScalar("_m_loc", "f32", KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(0, "i32"), KLit(half_i * 2, "i32")])))
                                for tn_i in range(wn_s):
                                    for sc_i in range(2):
                                        if tn_i == 0 and sc_i == 0:
                                            continue
                                        s_ref = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(half_i * 2 + sc_i, "i32")])
                                        h_stmts.append(KAssign(KVar("_m_loc"), KBinOp("max", KVar("_m_loc"), s_ref)))
                                h_stmts.append(KWarpReduce(max_monoid, [KVar("_m_loc")], active_mask=0xFFFFFFFF, fast_math=False, warp_size=4))

                                # LAZY_RESC: only rescale O_acc & l_acc when m_new > m_old (skips 75-85% bit-exactly!)
                                h_stmts.append(KDeclScalar("_m_old", "f32", KArrayRef("m_acc", [KLit(half_i, "i32")])))
                                h_stmts.append(KDeclScalar("_m_new", "f32", KBinOp("max", KVar("_m_old"), KVar("_m_loc"))))
                                h_stmts.append(KDeclScalar("_m_sub", "f32", KSelect(KBinOp(">", KVar("_m_new"), KLit(-1e38, "f32")), KVar("_m_new"), KLit(0.0, "f32"))))
                                h_stmts.append(KDeclScalar("_neg_m_sc", "f32", KBinOp("*", KUnOp("-", KVar("_m_sub")), KVar("_s_mult"))))

                                resc_o_b: List[KStmt] = []
                                if fast_math:
                                    alpha_e: KExpr = KUnOp("exp2_fast", KFma(KVar("_m_old"), KVar("_s_mult"), KVar("_neg_m_sc")))
                                else:
                                    alpha_e = KUnOp("exp", KBinOp("*", KBinOp("-", KVar("_m_old"), KVar("_m_sub")), KVar("_s_mult")), precision_tag="exact")
                                resc_o_b.append(KDeclScalar("_alpha", "f32", alpha_e))
                                resc_o_b.append(KAssign(KArrayRef("l_acc", [KLit(half_i, "i32")]), KBinOp("*", KVar("_l_old"), KVar("_alpha"))))
                                for tn_o in range(wn_o):
                                    o0_r = KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2, "i32")])
                                    o1_r = KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2 + 1, "i32")])
                                    resc_o_b.append(KAssign(o0_r, KBinOp("*", o0_r, KVar("_alpha"))))
                                    resc_o_b.append(KAssign(o1_r, KBinOp("*", o1_r, KVar("_alpha"))))
                                h_stmts.append(KIf(
                                    KBinOp(">", KVar("_m_new"), KVar("_m_old")),
                                    uniformity="laneVarying",
                                    then_body=[
                                        KDeclScalar("_l_old", "f32", KArrayRef("l_acc", [KLit(half_i, "i32")])),
                                        KIf(KBinOp(">", KVar("_l_old"), KLit(0.0, "f32")), uniformity="laneVarying", then_body=resc_o_b),
                                        KAssign(KArrayRef("m_acc", [KLit(half_i, "i32")]), KVar("_m_new")),
                                    ],
                                ))

                                # Softmax exp + l_blk sum + IN-PLACE P packing (reusing 2 scalars `_p0`/`_p1`!)
                                h_stmts.append(KDeclScalar("_l_blk", "f32", KLit(0.0, "f32")))
                                h_stmts.append(KDeclScalar("_p0", "f32", KLit(0.0, "f32")))
                                h_stmts.append(KDeclScalar("_p1", "f32", KLit(0.0, "f32")))
                                for tn_i in range(wn_s):
                                    s0_r = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(half_i * 2, "i32")])
                                    s1_r = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(half_i * 2 + 1, "i32")])
                                    if fast_math:
                                        p0_e: KExpr = KUnOp("exp2_fast", KFma(s0_r, KVar("_s_mult"), KVar("_neg_m_sc")))
                                        p1_e: KExpr = KUnOp("exp2_fast", KFma(s1_r, KVar("_s_mult"), KVar("_neg_m_sc")))
                                    else:
                                        p0_e = KUnOp("exp", KBinOp("*", KBinOp("-", s0_r, KVar("_m_sub")), KVar("_s_mult")), precision_tag="exact")
                                        p1_e = KUnOp("exp", KBinOp("*", KBinOp("-", s1_r, KVar("_m_sub")), KVar("_s_mult")), precision_tag="exact")
                                    h_stmts.append(KAssign(KVar("_p0"), p0_e))
                                    h_stmts.append(KAssign(KVar("_p1"), p1_e))
                                    h_stmts.append(KAssign(KVar("_l_blk"), KBinOp("+", KVar("_l_blk"), KBinOp("+", KVar("_p0"), KVar("_p1")))))
                                    if is_fp8_p4:
                                        h_stmts.append(KAssign(s0_r, KVar("_p0")))
                                        h_stmts.append(KAssign(s1_r, KVar("_p1")))
                                    else:
                                        h_stmts.append(KAssign(s0_r, KUnOp("u32_as_f32", KBinOp(pack_p_op, KVar("_p0"), KVar("_p1")))))
                                if is_fp8_p4:
                                    q_op = "f8e4m3_u32" if v_dt == "f8e4m3" else "f8e5m2_u32"
                                    q_ptag = "cast_f8e4m3" if v_dt == "f8e4m3" else "cast_f8e5m2"
                                    for kg in range(bc_mq // 32):
                                        for hk in range(2):
                                            tn_a = kg * 4 + hk * 2
                                            tn_b = tn_a + 1
                                            p_dst = KArrayRef("_p_frag", [KLit(kg, "i32"), KLit(hk * 2 + half_i, "i32")])
                                            sa0 = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_a, "i32"), KLit(half_i * 2, "i32")])
                                            sa1 = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_a, "i32"), KLit(half_i * 2 + 1, "i32")])
                                            sb0 = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_b, "i32"), KLit(half_i * 2, "i32")])
                                            sb1 = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_b, "i32"), KLit(half_i * 2 + 1, "i32")])
                                            # Execute all 4 full-mask shuffles unconditionally across all 32 warp lanes
                                            # BEFORE lane-dependent selection (`mt < 2`) to eliminate divergent collectives!
                                            h_stmts.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=[
                                                KDeclScalar("_pa2", "u32", KBinOp("|", KUnOp(q_op, sa0, precision_tag=q_ptag), KBinOp("<<", KUnOp(q_op, sa1, precision_tag=q_ptag), KLit(8, "i32")))),
                                                KDeclScalar("_pb2", "u32", KBinOp("|", KUnOp(q_op, sb0, precision_tag=q_ptag), KBinOp("<<", KUnOp(q_op, sb1, precision_tag=q_ptag), KLit(8, "i32")))),
                                                KDeclScalar("_l_lo", "i32", KBinOp("|", KBinOp("<<", KVar("mg"), KLit(2, "i32")), KBinOp("<<", KBinOp("&", KVar("mt"), KLit(1, "i32")), KLit(1, "i32")))),
                                                KDeclScalar("_l_hi", "i32", KBinOp("+", KVar("_l_lo"), KLit(1, "i32"))),
                                                KDeclScalar("_sa_lo", "u32", KBinOp("shfl_sync_full", KVar("_pa2"), KVar("_l_lo"))),
                                                KDeclScalar("_sb_lo", "u32", KBinOp("shfl_sync_full", KVar("_pb2"), KVar("_l_lo"))),
                                                KDeclScalar("_sa_hi", "u32", KBinOp("shfl_sync_full", KVar("_pa2"), KVar("_l_hi"))),
                                                KDeclScalar("_sb_hi", "u32", KBinOp("shfl_sync_full", KVar("_pb2"), KVar("_l_hi"))),
                                                KAssign(p_dst, KBinOp(
                                                    "|",
                                                    KSelect(KBinOp("<", KVar("mt"), KLit(2, "i32")), KVar("_sa_lo"), KVar("_sb_lo")),
                                                    KBinOp("<<", KSelect(KBinOp("<", KVar("mt"), KLit(2, "i32")), KVar("_sa_hi"), KVar("_sb_hi")), KLit(16, "i32")),
                                                )),
                                            ]))
                                h_stmts.append(KWarpReduce(sum_monoid, [KVar("_l_blk")], active_mask=0xFFFFFFFF, fast_math=False, warp_size=4))
                                h_stmts.append(KAssign(KArrayRef("l_acc", [KLit(half_i, "i32")]), KBinOp("+", KArrayRef("l_acc", [KLit(half_i, "i32")]), KVar("_l_blk"))))
                                gemm1_stmts.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=h_stmts))
                        else:
                            # Pattern-4 Backward / SumVec(D) Fast Path (`O_acc += dS @ V_or_K`):
                            assert v_scale_expr is not None
                            for half_i in range(2):
                                r_loc_e = KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KBinOp("+", KVar("mg"), KLit(half_i * 8, "i32")))
                                h_stmts = [KDeclScalar("_gq_h", "i32", KBinOp("+", KVar("q_base"), r_loc_e))]
                                for tn_i in range(wn_s):
                                    for sc_i in range(2):
                                        slot_i = half_i * 2 + sc_i
                                        j_e = KBinOp("+", KLit(tn_i * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                        gkv_e = KBinOp("+", KVar("c0"), j_e)
                                        vmap_h = {q_var: KVar("_gq_h"), c_var: gkv_e}
                                        s_ref = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(slot_i, "i32")])
                                        cmap_h = {c0_node.node_id: s_ref}
                                        el_b = []
                                        for bst in fold.body_stmts:
                                            assert isinstance(bst, LetStmt)
                                            if bst.targets[0] in skip_scalar_lets_p4:
                                                continue
                                            el_b.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, vmap_h, cmap_h, fast_math)))
                                        wv_e = _lower_expr(v_scale_expr, tp, vmap_h, cmap_h, fast_math)
                                        if item_act_expr is not None:
                                            act_e = _lower_expr(item_act_expr, tp, vmap_h, cmap_h, fast_math)
                                            el_b.append(KAssign(s_ref, KSelect(act_e, wv_e, KLit(0.0, "f32"))))
                                        else:
                                            el_b.append(KAssign(s_ref, wv_e))
                                        h_stmts.append(KIf(
                                            KBinOp("&&", KBinOp("<", KVar("_gq_h"), KVar(q_bound)), KBinOp("<", j_e, KVar("c_len"))),
                                            uniformity="laneVarying", then_body=el_b, else_body=[KAssign(s_ref, KLit(0.0, "f32"))],
                                        ))
                                    s0_r = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(half_i * 2, "i32")])
                                    s1_r = KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(half_i * 2 + 1, "i32")])
                                    h_stmts.append(KAssign(s0_r, KUnOp("u32_as_f32", KBinOp(pack_p_op, s0_r, s1_r))))
                                gemm1_stmts.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=h_stmts))

                        # GEMM 2: O_acc += P (in-place in S_acc or _p_frag for FP8) @ sV!
                        gemm2_stmt = KTcMmaGrid(
                            acc_array="O_acc", smem_a="", smem_b="sV",
                            dtype=v_dt, smem_dtype=v_dt, bm=bq, bn=bd_tile, bk=bc_mq,
                            wm_tiles=1, wn_tiles=wn_o,
                            warp_m_off=KBinOp("*", KVar("wid"), KLit(16, "i32")),
                            warp_n_off=KLit(0, "i32"),
                            slot_a=None, slot_b=(KVar("_k_slot") if kv_buf_mode == "dbl_4slab" else None),
                            mma_k=(32 if is_fp8_p4 else 16),
                            swz_mask_a=0, swz_mask_b=swz_v_row,
                            use_ldmatrix=True, unroll_k=bc_mq // (32 if is_fp8_p4 else 16),
                            warp_size=32, warps_m=warps_mq, warps_n=1,
                            reg_a_array=("_p_frag" if is_fp8_p4 else None),
                            reg_a_from_f32_acc=(None if is_fp8_p4 else s_acc_nm), trans_b=True,
                            use_ldmatrix_x4_pingpong=(not is_fp8_p4),
                        )

                        if kv_buf_mode == "sync_2slab":
                            # 2-Slab Minimal-SMEM Pipeline (`sK[1]` + `sV[1]`): loads K[k] & V[k] synchronously per tile
                            c_loop_b: List[KStmt] = [
                                KDeclArray(s_acc_nm, "f32", [1, wn_s, 4]),
                                *([KDeclArray("_p_frag", "u32", [bc_mq // 32, 4], init_val=KLit(0, "i32"))] if is_fp8_p4 else []),
                                KDeclScalar("c_len", "i32", KSelect(
                                    KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), seg_hi),
                                    KLit(bc_mq, "i32"), KBinOp("-", seg_hi, KVar("c0")),
                                )),
                                *_emit_cp_k_split(KVar("c0"), KLit(0, "i32"), KLit(0, "i32"), seg_hi),
                                *_emit_cp_v_split(KVar("c0"), KVar("d0"), seg_hi, None),
                                KAsyncCommit(),
                                KAsyncWait(0),
                                KCtaBarrier(),
                            ]
                            if w_seg_hi is not None:
                                c_loop_b.append(KIf(KBinOp("<", KVar("c0"), w_seg_hi), uniformity="warpUniform", then_body=gemm1_stmts + [gemm2_stmt]))
                            else:
                                c_loop_b.extend(gemm1_stmts + [gemm2_stmt])
                            c_loop_b.append(KCtaBarrier())
                            seg_exec: List[KStmt] = [
                                KDeclScalar("_k_slot", "i32", KLit(0, "i32")),
                                KLoop("c0", seg_lo, seg_hi, KLit(bc_mq, "i32"), c_loop_b, fold_monoid=minfo.name, fold_chunk_size=bc_mq),
                            ]
                        elif kv_buf_mode == "dbl_4slab":
                            # 4-Slab Full Double-Buffered Pipeline (`sK[2]` + `sV[2]`): prefetches K[k+1] & V[k+1] together!
                            c_loop_b = [
                                KDeclArray(s_acc_nm, "f32", [1, wn_s, 4]),
                                *([KDeclArray("_p_frag", "u32", [bc_mq // 32, 4], init_val=KLit(0, "i32"))] if is_fp8_p4 else []),
                                KDeclScalar("c_len", "i32", KSelect(
                                    KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), seg_hi),
                                    KLit(bc_mq, "i32"), KBinOp("-", seg_hi, KVar("c0")),
                                )),
                                KDeclScalar("_c_next", "i32", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32"))),
                                KDeclScalar("_has_next", "bool", KBinOp("<", KVar("_c_next"), seg_hi)),
                                KDeclScalar("_k_nxt", "i32", KBinOp("^", KVar("_k_slot"), KLit(1, "i32"))),
                                KIf(KVar("_has_next"), uniformity="ctaUniform", then_body=[
                                    *_emit_cp_k_split(KVar("_c_next"), KLit(0, "i32"), KVar("_k_nxt"), seg_hi),
                                    *_emit_cp_v_split(KVar("_c_next"), KVar("d0"), seg_hi, KVar("_k_nxt")),
                                    KAsyncCommit(),
                                ]),
                            ]
                            if w_seg_hi is not None:
                                c_loop_b.append(KIf(KBinOp("<", KVar("c0"), w_seg_hi), uniformity="warpUniform", then_body=gemm1_stmts + [gemm2_stmt]))
                            else:
                                c_loop_b.extend(gemm1_stmts + [gemm2_stmt])
                            c_loop_b.extend([
                                KIf(KVar("_has_next"), uniformity="ctaUniform", then_body=[KAsyncWait(0), KCtaBarrier()]),
                                KAssign(KVar("_k_slot"), KVar("_k_nxt")),
                            ])
                            seg_exec = [
                                *_emit_cp_k_split(seg_lo, KLit(0, "i32"), KLit(0, "i32"), seg_hi),
                                *_emit_cp_v_split(seg_lo, KVar("d0"), seg_hi, KLit(0, "i32")),
                                KAsyncCommit(),
                                KAsyncWait(0),
                                KCtaBarrier(),
                                KDeclScalar("_k_slot", "i32", KLit(0, "i32")),
                                KLoop("c0", seg_lo, seg_hi, KLit(bc_mq, "i32"), c_loop_b, fold_monoid=minfo.name, fold_chunk_size=bc_mq),
                                KCtaBarrier(),
                            ]
                        else:
                            # 3-Slab Cross-KV-Block Pipeline (`sK[2]` + `sV[1]`, 2 __syncthreads() per tile!)
                            c_loop_b = [
                                KDeclArray(s_acc_nm, "f32", [1, wn_s, 4]),
                                *([KDeclArray("_p_frag", "u32", [bc_mq // 32, 4], init_val=KLit(0, "i32"))] if is_fp8_p4 else []),
                                KDeclScalar("c_len", "i32", KSelect(
                                    KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), seg_hi),
                                    KLit(bc_mq, "i32"), KBinOp("-", seg_hi, KVar("c0")),
                                )),
                                KDeclScalar("_c_next", "i32", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32"))),
                                KDeclScalar("_has_next", "bool", KBinOp("<", KVar("_c_next"), seg_hi)),
                                # Step A (CTA-uniform): Issue cp.async(V[k] -> sV) to hide V behind QK^T + Softmax!
                                *_emit_cp_v_split(KVar("c0"), KVar("d0"), seg_hi, None),
                                KAsyncCommit(),
                            ]
                            # Step B (Warp-active guarded): GEMM 1 + Tight Softmax + In-Place P Pack
                            if w_seg_hi is not None:
                                c_loop_b.append(KIf(KBinOp("<", KVar("c0"), w_seg_hi), uniformity="warpUniform", then_body=gemm1_stmts))
                            else:
                                c_loop_b.extend(gemm1_stmts)
                            # Step C (CTA-uniform): Wait V[k], barrier, issue cp.async(K[k+1] -> sK[nxt]) before PV!
                            c_loop_b.extend([
                                KAsyncWait(0),
                                KCtaBarrier(),
                                KDeclScalar("_k_nxt", "i32", KBinOp("^", KVar("_k_slot"), KLit(1, "i32"))),
                                KIf(KVar("_has_next"), uniformity="ctaUniform", then_body=[
                                    *_emit_cp_k_split(KVar("_c_next"), KLit(0, "i32"), KVar("_k_nxt"), seg_hi),
                                    KAsyncCommit(),
                                ]),
                            ])
                            # Step D (Warp-active guarded): GEMM 2 (P @ V)
                            if w_seg_hi is not None:
                                c_loop_b.append(KIf(KBinOp("<", KVar("c0"), w_seg_hi), uniformity="warpUniform", then_body=[gemm2_stmt]))
                            else:
                                c_loop_b.append(gemm2_stmt)
                            # Step E (CTA-uniform): Wait K[k+1] + barrier (ensures sV free before next V[k+1]!)
                            c_loop_b.extend([
                                KIf(KVar("_has_next"), uniformity="ctaUniform", then_body=[KAsyncWait(0), KCtaBarrier()]),
                                KAssign(KVar("_k_slot"), KVar("_k_nxt")),
                            ])

                            seg_exec = [
                                # Prologue: cp.async(K[seg_lo] -> sK[0])
                                *_emit_cp_k_split(seg_lo, KLit(0, "i32"), KLit(0, "i32"), seg_hi),
                                KAsyncCommit(),
                                KAsyncWait(0),
                                KCtaBarrier(),
                                KDeclScalar("_k_slot", "i32", KLit(0, "i32")),
                                KLoop("c0", seg_lo, seg_hi, KLit(bc_mq, "i32"), c_loop_b, fold_monoid=minfo.name, fold_chunk_size=bc_mq),
                                KCtaBarrier(),
                            ]
                        d0_b.append(KIf(KBinOp("<", seg_lo, seg_hi), uniformity="ctaUniform", then_body=seg_exec))

                    # Step 5: Direct Register-to-GMEM Packed 32-bit bf16x2/f16x2 Epilogue (with hoisted `_Oh` pointer & odd-D scalar fallback!)
                    for half_i in range(2):
                        gq_e = KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KBinOp("+", KVar("mg"), KLit(half_i * 8, "i32"))))
                        if is_softmax:
                            m_raw_r = KArrayRef("m_acc", [KLit(half_i, "i32")])
                            m_eff_e = KBinOp("*", m_raw_r, KVar("_m_ep_scale")) if pure_scale_expr is not None else m_raw_r
                            vmap_p: Dict[str, KExpr] = {
                                q_var: KVar("_gq_out"),
                                m_tgt: KSelect(KBinOp(">", KArrayRef("l_acc", [KLit(half_i, "i32")]), KLit(0.0, "f32")), m_eff_e, KLit(-1e30, "f32")),
                                l_tgt: KArrayRef("l_acc", [KLit(half_i, "i32")]),
                            }
                        else:
                            vmap_p = {q_var: KVar("_gq_out")}
                        ep_in: List[KStmt] = []
                        sc_stores: List[KStmt] = []
                        for pst in post_stmts:
                            if isinstance(pst, LetStmt):
                                ep_in.append(KDeclScalar(pst.targets[0], _infer_ml_scalar_dtype(pst.rhs, tp), _lower_expr(pst.rhs, tp, vmap_p, {}, fast_math)))
                            elif isinstance(pst, StoreStmt):
                                op = tp.output_map[pst.target]
                                kidxs = [_lower_index_expr(ix, tp, vmap_p, {}, fast_math) for ix in pst.indices]
                                sc_stores.append(KStoreGmem(
                                    tensor=pst.target, offset_u64=_u64_offset(op.shape, kidxs),
                                    val=_lower_expr(pst.rhs, tp, vmap_p, {}, fast_math),
                                    dtype=op.dtype, is_atomic=pst.is_atomic,
                                    ownership=OutputOwnership("tc_p4_row_leader", warps_mq * 8, 2, bq, 1, pst.is_atomic),
                                ))
                        if sc_stores:
                            ep_in.append(KIf(
                                KBinOp("&&", KBinOp("==", KVar("d0"), KLit(0, "i32")), KBinOp("==", KVar("mt"), KLit(0, "i32"))),
                                uniformity="laneVarying", then_body=sc_stores,
                            ))
                        for pi, pst in enumerate(post_stmts):
                            if not isinstance(pst, ParStmt):
                                continue
                            if pi in packable_par_stores:
                                ist = packable_par_stores[pi]
                                op = tp.output_map[ist.target]
                                o_hoisted = pi in hoisted_o_ptrs
                                if o_hoisted:
                                    o_tgt_nm, o_rstride_e = hoisted_o_ptrs[pi]
                                    ep_in.append(KDeclScalar(f"_o_row_{pi}", "i32", KBinOp("*", KVar("_gq_out"), o_rstride_e)))
                                else:
                                    o_tgt_nm = ist.target
                                    pref_kidxs = [_lower_index_expr(ix, tp, vmap_p, {}, fast_math) for ix in ist.indices[:-1]]
                                    row_off_e = _u64_offset(op.shape, pref_kidxs + [KLit(0, "i32")])
                                    ep_in.append(KDeclScalar(f"_o_row_{pi}", "u64", row_off_e))
                                pack_b: List[KStmt] = []
                                scalar_b: List[KStmt] = []
                                for tn_o in range(wn_o):
                                    gd0_e = KBinOp("+", KVar("d0"), KBinOp("+", KLit(tn_o * 8, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32"))))
                                    gd1_e = KBinOp("+", gd0_e, KLit(1, "i32"))
                                    vm0 = dict(vmap_p); vm0[pst.var] = gd0_e
                                    vm1 = dict(vmap_p); vm1[pst.var] = gd1_e
                                    vs0 = {(vec_tgt, ("*",)): KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2, "i32")])}
                                    vs1 = {(vec_tgt, ("*",)): KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2 + 1, "i32")])}
                                    val0 = _lower_expr(ist.rhs, tp, vm0, {}, fast_math, vs0)
                                    val1 = _lower_expr(ist.rhs, tp, vm1, {}, fast_math, vs1)
                                    pack_b.append(KIf(
                                        KBinOp("<", gd0_e, KVar(vdim)),
                                        uniformity="laneVarying",
                                        then_body=[KVecStorePack(
                                            tensor=o_tgt_nm, base_offset_u64=KVar(f"_o_row_{pi}"),
                                            vec_idx=KBinOp(">>", gd0_e, KLit(1, "i32")), vec_width=2,
                                            vals=[val0, val1], aligned_guard=f"_al_o_{ist.target}",
                                            ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, False),
                                            dtype=op.dtype, use_i32_offset=o_hoisted,
                                        )],
                                    ))
                                    scalar_b.append(KIf(
                                        KBinOp("<", gd0_e, KVar(vdim)),
                                        uniformity="laneVarying",
                                        then_body=[KStoreGmem(
                                            tensor=o_tgt_nm, offset_u64=KBinOp("+", KVar(f"_o_row_{pi}"), gd0_e),
                                            val=val0, dtype=op.dtype, is_atomic=False,
                                            ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, False),
                                            use_i32_offset=o_hoisted,
                                        )],
                                    ))
                                    scalar_b.append(KIf(
                                        KBinOp("<", gd1_e, KVar(vdim)),
                                        uniformity="laneVarying",
                                        then_body=[KStoreGmem(
                                            tensor=o_tgt_nm, offset_u64=KBinOp("+", KVar(f"_o_row_{pi}"), gd1_e),
                                            val=val1, dtype=op.dtype, is_atomic=False,
                                            ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, False),
                                            use_i32_offset=o_hoisted,
                                        )],
                                    ))
                                ep_in.append(KIf(KVar(f"_al_o_{ist.target}"), uniformity="ctaUniform", then_body=pack_b, else_body=scalar_b))
                            else:
                                for tn_o in range(wn_o):
                                    for sc_i in range(2):
                                        gd_e = KBinOp("+", KVar("d0"), KBinOp("+", KLit(tn_o * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32"))))
                                        vec_sub_o = {(vec_tgt, ("*",)): KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2 + sc_i, "i32")])}
                                        vmap_in = dict(vmap_p); vmap_in[pst.var] = gd_e
                                        d_body: List[KStmt] = []
                                        for ist in pst.body:
                                            if isinstance(ist, LetStmt):
                                                d_body.append(KDeclScalar(ist.targets[0], _infer_ml_scalar_dtype(ist.rhs, tp), _lower_expr(ist.rhs, tp, vmap_in, {}, fast_math, vec_sub_o)))
                                            elif isinstance(ist, StoreStmt):
                                                op = tp.output_map[ist.target]
                                                kidxs = [_lower_index_expr(ix, tp, vmap_in, {}, fast_math, vec_sub_o) for ix in ist.indices]
                                                d_body.append(KStoreGmem(
                                                    tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                                                    val=_lower_expr(ist.rhs, tp, vmap_in, {}, fast_math, vec_sub_o),
                                                    dtype=op.dtype, is_atomic=ist.is_atomic,
                                                    ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, ist.is_atomic),
                                                ))
                                        if d_body:
                                            ep_in.append(KIf(KBinOp("<", gd_e, KVar(vdim)), uniformity="laneVarying", then_body=d_body))

                        d0_b.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=[
                            KDeclScalar("_gq_out", "i32", gq_e),
                            KIf(KBinOp("<", KVar("_gq_out"), KVar(q_bound)), uniformity="laneVarying", then_body=ep_in),
                        ]))

                    qstmts.append(KLoop("d0", KLit(0, "i32"), KVar(vdim), KLit(bd_tile, "i32"), d0_b))
                    return qstmts

                q_tiles_expr = f"({q_bound} + {bq - 1}) / {bq}"
                if cta_order_p4 == "persistent":
                    body.append(KDeclScalar("_total_q_tiles", "i32", KBinOp("/", KBinOp("+", KVar(q_bound), KLit(bq - 1, "i32")), KLit(bq, "i32"))))
                    pq_b: List[KStmt] = [KDeclScalar("q_base", "i32", KBinOp("*", KVar("_ptile"), KLit(bq, "i32")))]
                    pq_b.extend(_build_p4_reg_block())
                    body.append(KLoop("_ptile", KVar("blockIdx.x"), KVar("_total_q_tiles"), KVar("gridDim.x"), pq_b))
                    grid_x_p4 = str(_resolve_grid_stride_ctas(
                        target, hw_info, thr_mq, regs_per_thread=128,
                        smem_bytes=_compute_dyn_smem_bytes(body), wave_mult=2,
                    ))
                    grid_y_p4 = batch_grid_expr
                elif gqa_swizzle_active:
                    body.append(KDeclScalar("_q_blk", "i32", KBinOp("-", KBinOp("-", KVar("gridDim.y"), KLit(1, "i32")), KVar("blockIdx.y"))))
                    body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("_q_blk"), KLit(bq, "i32"))))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                    body.extend(_build_p4_reg_block())
                    grid_x_p4 = batch_grid_expr
                    grid_y_p4 = q_tiles_expr
                elif cta_order_p4 in ("rev_causal", "gqa_swizzle"):
                    body.append(KDeclScalar("_q_blk", "i32", KBinOp("-", KBinOp("-", KVar("gridDim.x"), KLit(1, "i32")), KVar("blockIdx.x"))))
                    body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("_q_blk"), KLit(bq, "i32"))))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                    body.extend(_build_p4_reg_block())
                    grid_x_p4 = q_tiles_expr
                    grid_y_p4 = batch_grid_expr
                else:
                    body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bq, "i32"))))
                    body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                    body.extend(_build_p4_reg_block())
                    grid_x_p4 = q_tiles_expr
                    grid_y_p4 = batch_grid_expr

                if target == "cuda":
                    if req_min_ctas > 0:
                        min_ctas_p4 = req_min_ctas
                    elif bd_tile == 32 and thr_mq == 128:
                        min_ctas_p4 = 4
                    elif bd_tile == 64 and thr_mq == 128:
                        min_ctas_p4 = 4
                    elif bd_tile == 64 and thr_mq == 256:
                        min_ctas_p4 = 2
                    elif bd_tile == 128 and thr_mq == 128:
                        min_ctas_p4 = 2
                    elif bd_tile == 128 and thr_mq == 256:
                        # D=128 BR=128 BC=64 needs O(64)+Q(32)+S(32) > 128 regs -> min_ctas=1 avoids spills!
                        # D=128 BR=128 BC=32 fits O(64)+Q(32)+S(16)=112 <= 128 regs -> min_ctas=2!
                        min_ctas_p4 = 2 if bc_mq <= 32 else 1
                    else:
                        min_ctas_p4 = 0
                else:
                    min_ctas_p4 = 0
                launch = LaunchMeta(
                    target=target,
                    grid_expr=(grid_x_p4, grid_y_p4, "1"),
                    block_dims=(thr_mq, 1, 1),
                    dynamic_smem_bytes=_compute_dyn_smem_bytes(body),
                    threads_per_cta=thr_mq,
                    uses_atomic=uses_atomic,
                    atomic_outputs=atomic_outputs,
                    warp_size=ws,
                    min_blocks_per_sm=min_ctas_p4,
                )
                # Capability-gated Hopper sm_90a WGMMA+TMA attention hook wired into Pattern-4 lowering
                hopper_wgmma_src: Optional[str] = None
                if (
                    target == "cuda"
                    and hw_info is not None
                    and getattr(hw_info, "arch", "") in ("sm_90", "sm_90a")
                    and getattr(hw_info, "supports_tma", False)
                    and bq == 64
                    and bc_mq == 64
                    and bd_tile in (64, 128)
                ):
                    from bean_fp4 import emit_hopper_wgmma_attention_cuda
                    hopper_wgmma_src = emit_hopper_wgmma_attention_cuda(
                        kernel_name=f"bean_{prog.name}_hopper_wgmma",
                        br=bq, bc=bc_mq, head_dim=bd_tile,
                        stages=2 if kv_buf_mode != "sync_2slab" else 1,
                        warp_specialised=True,
                        target_hw=hw_info,
                    )
                return KernelModule(
                    name=prog.name, target=target, program=prog,
                    params=prog.all_params(), dim_args=tp.dims, launch=launch,
                    body=body, sched_dict=sched, q_vec=list(q_vec),
                    output_ast_exprs=_collect_output_ast_exprs(tp),
                    hopper_wgmma_cuda=hopper_wgmma_src,
                )

            # Declare dynamic SMEM slabs at top-level `km.body`
            swz_qk_b = swz_qk.bit_length() if swz_qk > 0 else 0
            for c, _ in sep_contracts_p4:
                swz_q_s = SwizzleSpec(B=swz_qk_b, M=3, S=swz_qk_b, slab_elems=bq * bk_qk, width_bytes=16, active_lanes=8, row_stride=bk_qk) if swz_qk > 0 else None
                swz_k_s = SwizzleSpec(B=swz_qk_b, M=3, S=swz_qk_b, slab_elems=bc_mq * bk_qk, width_bytes=16, active_lanes=8, row_stride=bk_qk) if swz_qk > 0 else None
                body.append(KDeclSmem(f"sQ_{c.node_id}", smem_dt_p4, elems_per_stage=bq * bk_qk, stages=q_cache_stages, swizzle=swz_q_s, dynamic=True))
                body.append(KDeclSmem(f"sK_{c.node_id}", smem_dt_p4, elems_per_stage=bc_mq * bk_qk, stages=stages_p4, swizzle=swz_k_s, dynamic=True))
            if use_reg_p_frag:
                swz_vr_b = swz_v_row.bit_length() if swz_v_row > 0 else 0
                swz_v_s = SwizzleSpec(B=swz_vr_b, M=3, S=swz_vr_b, slab_elems=bc_mq * bd_tile, width_bytes=16, active_lanes=8, row_stride=bd_tile) if swz_v_row > 0 else None
                body.append(KDeclSmem("sV", smem_dt_p4, elems_per_stage=bc_mq * bd_tile, stages=1, swizzle=swz_v_s, dynamic=True))
            else:
                swz_pv_b = swz_pv.bit_length() if swz_pv > 0 else 0
                swz_p_s = SwizzleSpec(B=swz_pv_b, M=3, S=swz_pv_b, slab_elems=bq * bc_mq, width_bytes=16, active_lanes=min(8, bq), row_stride=bc_mq) if swz_pv > 0 else None
                swz_v_s = SwizzleSpec(B=swz_pv_b, M=3, S=swz_pv_b, slab_elems=bd_tile * bc_mq, width_bytes=16, active_lanes=8, row_stride=bc_mq) if swz_pv > 0 else None
                body.append(KDeclSmem("sP", smem_dt_p4, elems_per_stage=bq * bc_mq, stages=1, swizzle=swz_p_s, dynamic=True))
                body.append(KDeclSmem("sV", smem_dt_p4, elems_per_stage=bd_tile * bc_mq, stages=1, swizzle=swz_v_s, dynamic=True))

            if use_native_p4:
                for c, (_, _, a_t, _, b_t, _) in sep_contracts_p4:
                    ci = tp.contracts[c.node_id]
                    body.append(KDeclScalar(
                        f"al_q_{c.node_id}", "bool",
                        KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){a_t}"), KLit(15, "u64")), KLit(0, "u64")),
                               KBinOp("==", KBinOp("&", KVar(ci.k_dim), KLit(7, "i32")), KLit(0, "i32"))),
                    ))
                    body.append(KDeclScalar(
                        f"al_k_{c.node_id}", "bool",
                        KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){b_t}"), KLit(15, "u64")), KLit(0, "u64")),
                               KBinOp("==", KVar(ci.k_dim), KBinOp("&", KVar(ci.k_dim), KLit(-8, "i32"))) if False else KBinOp("==", KBinOp("&", KVar(ci.k_dim), KLit(7, "i32")), KLit(0, "i32"))),
                    ))
                if use_reg_p_frag:
                    body.append(KDeclScalar(
                        "al_v", "bool",
                        KBinOp("&&", KBinOp("==", KBinOp("&", KVar(f"(u64){v_tensor}"), KLit(15, "u64")), KLit(0, "u64")),
                               KBinOp("==", KBinOp("&", KVar(vdim), KLit(7, "i32")), KLit(0, "i32"))),
                    ))

            def _swz_pv_idx_k(row_k: KExpr, col_k: KExpr) -> KExpr:
                if swz_pv > 0:
                    c8 = KBinOp(">>", col_k, KLit(3, "i32"))
                    sw_c8 = KBinOp("^", c8, KBinOp("&", row_k, KLit(swz_pv, "i32")))
                    return KBinOp("+", KBinOp("*", row_k, KLit(bc_mq, "i32")), KBinOp("+", KBinOp("<<", sw_c8, KLit(3, "i32")), KBinOp("&", col_k, KLit(7, "i32"))))
                return KBinOp("+", KBinOp("*", row_k, KLit(bc_mq, "i32")), col_k)

            def _build_p4_mq_block() -> List[KStmt]:
                qstmts: List[KStmt] = []
                # Sound block-level symbolic interval / disjoint-union skipping (causal, sliding window, sinks)
                skip_plan = extract_fold_active_interval(fold, minfo, tp, [op.var for op in outer_pars])
                block_seg_bounds: List[Tuple[KExpr, KExpr]] = [(KLit(0, "i32"), KVar(c_bound))]
                if skip_plan is not None:
                    act_ivs = skip_plan.active_intervals()
                    q_ok = all(
                        _sym_bound_monotone_nondec(iv.lo, q_var) and _sym_bound_monotone_nondec(iv.hi, q_var)
                        for iv in act_ivs
                    )
                    rg_ok = (
                        skip_plan.runtime_full_guard is None
                        or q_var not in _free_vars_expr(skip_plan.runtime_full_guard)
                    )
                    if q_ok and rg_ok:
                        qstmts.append(KDeclScalar("_q_min", "i32", KVar("q_base")))
                        qstmts.append(KDeclScalar(
                            "_q_max", "i32",
                            KSelect(
                                KBinOp("<", KBinOp("+", KVar("q_base"), KLit(bq - 1, "i32")), KBinOp("-", KVar(q_bound), KLit(1, "i32"))),
                                KBinOp("+", KVar("q_base"), KLit(bq - 1, "i32")),
                                KBinOp("-", KVar(q_bound), KLit(1, "i32")),
                            ),
                        ))
                        rg_k = _lower_expr(skip_plan.runtime_full_guard, tp, {}, {}, False) if skip_plan.runtime_full_guard is not None else None
                        block_seg_bounds = []
                        if len(act_ivs) == 1:
                            iv = act_ivs[0]
                            raw_lo = _sym_bound_subst(iv.lo, q_var, KVar("_q_min"))
                            raw_hi = _sym_bound_subst(iv.hi, q_var, KVar("_q_max"))
                            c_lo = KSelect(KBinOp("<", raw_lo, KLit(0, "i32")), KLit(0, "i32"),
                                           KSelect(KBinOp(">", raw_lo, KVar(c_bound)), KVar(c_bound), raw_lo))
                            c_hi = KSelect(KBinOp("<", raw_hi, KLit(0, "i32")), KLit(0, "i32"),
                                           KSelect(KBinOp(">", raw_hi, KVar(c_bound)), KVar(c_bound), raw_hi))
                            if rg_k is not None:
                                c_lo = KSelect(rg_k, KLit(0, "i32"), c_lo)
                                c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                            c_hi = KSelect(KBinOp("<", c_hi, c_lo), c_lo, c_hi)
                            qstmts.append(KDeclScalar("_bseg_lo_0", "i32", c_lo))
                            qstmts.append(KDeclScalar("_bseg_hi_0", "i32", c_hi))
                            block_seg_bounds.append((KVar("_bseg_lo_0"), KVar("_bseg_hi_0")))
                        else:
                            # Runtime sort multi-segment CTA intervals by ascending `lo` before `prev_end` clamping!
                            smem_rsegs: List[Tuple[str, str]] = []
                            for si, iv in enumerate(act_ivs):
                                raw_lo = _sym_bound_subst(iv.lo, q_var, KVar("_q_min"))
                                raw_hi = _sym_bound_subst(iv.hi, q_var, KVar("_q_max"))
                                c_lo = KSelect(KBinOp("<", raw_lo, KLit(0, "i32")), KLit(0, "i32"),
                                               KSelect(KBinOp(">", raw_lo, KVar(c_bound)), KVar(c_bound), raw_lo))
                                c_hi = KSelect(KBinOp("<", raw_hi, KLit(0, "i32")), KLit(0, "i32"),
                                               KSelect(KBinOp(">", raw_hi, KVar(c_bound)), KVar(c_bound), raw_hi))
                                c_hi = KSelect(KBinOp("<", c_hi, c_lo), c_lo, c_hi)
                                if rg_k is not None:
                                    if si == 0:
                                        c_lo = KSelect(rg_k, KLit(0, "i32"), c_lo)
                                        c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                                    else:
                                        c_lo = KSelect(rg_k, KVar(c_bound), c_lo)
                                        c_hi = KSelect(rg_k, KVar(c_bound), c_hi)
                                rlo_nm, rhi_nm = f"_rseg_lo_{si}", f"_rseg_hi_{si}"
                                qstmts.append(KDeclScalar(rlo_nm, "i32", c_lo))
                                qstmts.append(KDeclScalar(rhi_nm, "i32", c_hi))
                                smem_rsegs.append((rlo_nm, rhi_nm))
                            sw_id = 0
                            for i_s in range(len(smem_rsegs)):
                                for j_s in range(i_s + 1, len(smem_rsegs)):
                                    sw_nm = f"_seg_sw_{sw_id}"
                                    li, hi = smem_rsegs[i_s]
                                    lj, hj = smem_rsegs[j_s]
                                    qstmts.append(KDeclScalar(sw_nm, "bool", KBinOp("<", KVar(lj), KVar(li))))
                                    nli, nhi = f"_sseg_lo_{sw_id}a", f"_sseg_hi_{sw_id}a"
                                    nlj, nhj = f"_sseg_lo_{sw_id}b", f"_sseg_hi_{sw_id}b"
                                    qstmts.append(KDeclScalar(nli, "i32", KSelect(KVar(sw_nm), KVar(lj), KVar(li))))
                                    qstmts.append(KDeclScalar(nhi, "i32", KSelect(KVar(sw_nm), KVar(hj), KVar(hi))))
                                    qstmts.append(KDeclScalar(nlj, "i32", KSelect(KVar(sw_nm), KVar(li), KVar(lj))))
                                    qstmts.append(KDeclScalar(nhj, "i32", KSelect(KVar(sw_nm), KVar(hi), KVar(hj))))
                                    smem_rsegs[i_s] = (nli, nhi)
                                    smem_rsegs[j_s] = (nlj, nhj)
                                    sw_id += 1
                            prev_end: Optional[KExpr] = None
                            for si, (rlo_nm, rhi_nm) in enumerate(smem_rsegs):
                                s_lo: KExpr = KVar(rlo_nm)
                                s_hi: KExpr = KVar(rhi_nm)
                                if prev_end is not None:
                                    s_lo = KSelect(KBinOp("<", s_lo, prev_end), prev_end, s_lo)
                                s_hi = KSelect(KBinOp("<", s_hi, s_lo), s_lo, s_hi)
                                lo_nm, hi_nm = f"_bseg_lo_{si}", f"_bseg_hi_{si}"
                                qstmts.append(KDeclScalar(lo_nm, "i32", s_lo))
                                qstmts.append(KDeclScalar(hi_nm, "i32", s_hi))
                                block_seg_bounds.append((KVar(lo_nm), KVar(hi_nm)))
                                prev_end = KVar(hi_nm)

                exp_tag = "fast_exp" if fast_math else "exact"
                max_monoid = MonoidInfo("Max", ("Max",), state_arity=1, input_arity=1)
                sum_monoid = MonoidInfo("Sum", ("Sum",), state_arity=1, input_arity=1)

                d0_b: List[KStmt] = [
                    KDeclArray("O_acc", "f32", [1, wn_o, 4], init_val=KLit(0.0, "f32")),
                ]
                if is_softmax:
                    d0_b.append(KDeclArray("m_acc", "f32", [2], init_val=KLit(-1e30, "f32")))
                    d0_b.append(KDeclArray("l_acc", "f32", [2], init_val=KLit(0.0, "f32")))

                v_pref_k = _lower_prefix_kexprs(v_pref_exprs, tp, {c_var: KVar("_vkv")}, fast_math)

                # When q_resident == "smem", hoist Q[q_base..q_base+bq, 0..min(D, 128)] load ONCE
                # before the entire KV loop (eliminates M/B_kv redundant GMEM reads of Q!).
                if use_q_smem_res:
                    for c, (_, _, a_t, a_pref, _, _) in sep_contracts_p4:
                        ci = tp.contracts[c.node_id]
                        a_pref_k0 = _lower_prefix_kexprs(a_pref, tp, {q_var: KVar("_gq")}, fast_math)
                        d0_b.append(KDeclScalar(
                            f"_nk_q_{c.node_id}", "i32",
                            KBinOp("/", KBinOp("+", KVar(ci.k_dim), KLit(bk_qk - 1, "i32")), KLit(bk_qk, "i32")),
                        ))
                        for qs_i in range(q_cache_stages):
                            q_pre_l = [
                                KLoop("idx", KVar("tid"), KLit(bq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                                    KDeclScalar("r_i", "i32", KBinOp("/", KVar("idx"), KLit(k8_qk, "i32"))),
                                    KDeclScalar("k8_i", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("r_i"), KLit(k8_qk, "i32")))),
                                    KDeclScalar("_gq", "i32", KBinOp("+", KVar("q_base"), KVar("r_i"))),
                                    KDeclScalar("_gk", "i32", KBinOp("+", KLit(qs_i * bk_qk, "i32"), KBinOp("<<", KVar("k8_i"), KLit(3, "i32")))),
                                    KAsyncCopyG2S(
                                        f"sQ_{c.node_id}", KLit(qs_i, "i32"), KVar("r_i"), KVar("k8_i"),
                                        a_t, _u64_offset(tp.input_map[a_t].shape, a_pref_k0 + [KVar("_gk")]),
                                        KBinOp("<", KVar("_gq"), KVar(q_bound)), KVar("_gk"), KVar(ci.k_dim),
                                        v_dt, bk_qk, swz_qk, f"al_q_{c.node_id}", thr_mq, bq * k8_qk,
                                    ),
                                ])
                            ]
                            d0_b.append(KIf(KBinOp("<", KLit(qs_i, "i32"), KVar(f"_nk_q_{c.node_id}")), uniformity="ctaUniform", then_body=q_pre_l))
                    d0_b.extend([KAsyncCommit(), KAsyncWait(0), KCtaBarrier()])

                def _p4_v_async_load() -> List[KStmt]:
                    return [
                        KLoop("idx", KVar("tid"), KLit(bc_mq * d8_v, "i32"), KLit(thr_mq, "i32"), [
                            KDeclScalar("_vj", "i32", KBinOp("/", KVar("idx"), KLit(d8_v, "i32"))),
                            KDeclScalar("_vd8", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("_vj"), KLit(d8_v, "i32")))),
                            KDeclScalar("_vkv", "i32", KBinOp("+", KVar("c0"), KVar("_vj"))),
                            KDeclScalar("_vd", "i32", KBinOp("+", KVar("d0"), KBinOp("<<", KVar("_vd8"), KLit(3, "i32")))),
                            KAsyncCopyG2S(
                                "sV", None, KVar("_vj"), KVar("_vd8"),
                                v_tensor, _u64_offset(tp.input_map[v_tensor].shape, v_pref_k + [KVar("_vd")]),
                                KBinOp("<", KVar("_vj"), KVar("c_len")), KVar("_vd"), KVar(vdim),
                                v_dt, bd_tile, swz_v_row, "al_v", thr_mq, bc_mq * d8_v,
                            ),
                        ])
                    ]

                for seg_lo, seg_hi in block_seg_bounds:
                    c_loop_b: List[KStmt] = [
                        KDeclScalar("c_len", "i32", KSelect(
                            KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc_mq, "i32")), seg_hi),
                            KLit(bc_mq, "i32"), KBinOp("-", seg_hi, KVar("c0")),
                        )),
                    ]
                    v_prefetched_in_step1 = False
                    # Step 1: Score contractions S = Q @ K^T (via KTcMmaGrid on BF16/FP16 or exact warp FMA on FP32)
                    for c_idx, (c, (_, _, a_t, a_pref, b_t, b_pref)) in enumerate(sep_contracts_p4):
                        ci = tp.contracts[c.node_id]
                        a_pref_k = _lower_prefix_kexprs(a_pref, tp, {q_var: KVar("_gq")}, fast_math)
                        b_pref_k = _lower_prefix_kexprs(b_pref, tp, {c_var: KVar("_gkv")}, fast_math)
                        s_acc_nm = f"S_acc_{c.node_id}"
                        c_loop_b.append(KDeclArray(s_acc_nm, "f32", [1, wn_s, 4], init_val=KLit(0.0, "f32")))
                        c_loop_b.append(KDeclScalar(
                            f"nk_{c.node_id}", "i32",
                            KBinOp("/", KBinOp("+", KVar(ci.k_dim), KLit(bk_qk - 1, "i32")), KLit(bk_qk, "i32")),
                        ))

                        def _p4_k_only_load(tk_e: KExpr, sl_e: KExpr) -> List[KStmt]:
                            k0_e = KBinOp("*", tk_e, KLit(bk_qk, "i32"))
                            return [
                                KLoop("idx", KVar("tid"), KLit(bc_mq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                                    KDeclScalar("c_i", "i32", KBinOp("/", KVar("idx"), KLit(k8_qk, "i32"))),
                                    KDeclScalar("k8_i", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("c_i"), KLit(k8_qk, "i32")))),
                                    KDeclScalar("_gkv", "i32", KBinOp("+", KVar("c0"), KVar("c_i"))),
                                    KDeclScalar("_gk", "i32", KBinOp("+", k0_e, KBinOp("<<", KVar("k8_i"), KLit(3, "i32")))),
                                    KAsyncCopyG2S(
                                        f"sK_{c.node_id}", sl_e, KVar("c_i"), KVar("k8_i"),
                                        b_t, _u64_offset(tp.input_map[b_t].shape, b_pref_k + [KVar("_gk")]),
                                        KBinOp("<", KVar("c_i"), KVar("c_len")), KVar("_gk"), KVar(ci.k_dim),
                                        v_dt, bk_qk, swz_qk, f"al_k_{c.node_id}", thr_mq, bc_mq * k8_qk,
                                    ),
                                ]),
                            ]

                        def _p4_q_only_load(tk_e: KExpr, sl_e: KExpr) -> List[KStmt]:
                            k0_e = KBinOp("*", tk_e, KLit(bk_qk, "i32"))
                            return [
                                KLoop("idx", KVar("tid"), KLit(bq * k8_qk, "i32"), KLit(thr_mq, "i32"), [
                                    KDeclScalar("r_i", "i32", KBinOp("/", KVar("idx"), KLit(k8_qk, "i32"))),
                                    KDeclScalar("k8_i", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("r_i"), KLit(k8_qk, "i32")))),
                                    KDeclScalar("_gq", "i32", KBinOp("+", KVar("q_base"), KVar("r_i"))),
                                    KDeclScalar("_gk", "i32", KBinOp("+", k0_e, KBinOp("<<", KVar("k8_i"), KLit(3, "i32")))),
                                    KAsyncCopyG2S(
                                        f"sQ_{c.node_id}", sl_e, KVar("r_i"), KVar("k8_i"),
                                        a_t, _u64_offset(tp.input_map[a_t].shape, a_pref_k + [KVar("_gk")]),
                                        KBinOp("<", KVar("_gq"), KVar(q_bound)), KVar("_gk"), KVar(ci.k_dim),
                                        v_dt, bk_qk, swz_qk, f"al_q_{c.node_id}", thr_mq, bq * k8_qk,
                                    ),
                                ]),
                            ]

                        def _p4_qk_load(tk_e: KExpr, sl_e: KExpr, q_sl_e: Optional[KExpr] = None) -> List[KStmt]:
                            k0_e = KBinOp("*", tk_e, KLit(bk_qk, "i32"))
                            if use_native_p4:
                                if use_q_smem_res:
                                    # Q[0..127] already preloaded in sQ[0..1]; only reload Q if tk_e >= 2 (D > 128)!
                                    q_slot = q_sl_e if q_sl_e is not None else KBinOp("&", tk_e, KLit(1, "i32"))
                                    out_l: List[KStmt] = []
                                    if isinstance(tk_e, KLit) and int(tk_e.value) < q_cache_stages:
                                        pass
                                    else:
                                        out_l.append(KIf(
                                            KBinOp(">=", tk_e, KLit(q_cache_stages, "i32")),
                                            uniformity="ctaUniform",
                                            then_body=_p4_q_only_load(tk_e, q_slot),
                                        ))
                                    out_l.extend(_p4_k_only_load(tk_e, sl_e))
                                    return out_l
                                return _p4_q_only_load(tk_e, sl_e) + _p4_k_only_load(tk_e, sl_e)
                            return [
                                KLoop("idx", KVar("tid"), KLit(bq * bk_qk, "i32"), KLit(thr_mq, "i32"), [
                                    KDeclScalar("r_i", "i32", KBinOp("/", KVar("idx"), KLit(bk_qk, "i32"))),
                                    KDeclScalar("k_i", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("r_i"), KLit(bk_qk, "i32")))),
                                    KDeclScalar("_gq", "i32", KBinOp("+", KVar("q_base"), KVar("r_i"))),
                                    KDeclScalar("_gk", "i32", KBinOp("+", k0_e, KVar("k_i"))),
                                    KStoreSmem(
                                        f"sQ_{c.node_id}", sl_e, KVar("idx"),
                                        KSelect(KBinOp("&&", KBinOp("<", KVar("_gq"), KVar(q_bound)), KBinOp("<", KVar("_gk"), KVar(ci.k_dim))),
                                                KLoadGmem(a_t, _u64_offset(tp.input_map[a_t].shape, a_pref_k + [KVar("_gk")]), dtype=tp.input_map[a_t].dtype), KLit(0.0, "f32")),
                                        coop_threads=thr_mq, coop_elems=bq * bk_qk, dtype=smem_dt_p4,
                                    ),
                                ]),
                                KLoop("idx", KVar("tid"), KLit(bc_mq * bk_qk, "i32"), KLit(thr_mq, "i32"), [
                                    KDeclScalar("c_i", "i32", KBinOp("/", KVar("idx"), KLit(bk_qk, "i32"))),
                                    KDeclScalar("k_i", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("c_i"), KLit(bk_qk, "i32")))),
                                    KDeclScalar("_gkv", "i32", KBinOp("+", KVar("c0"), KVar("c_i"))),
                                    KDeclScalar("_gk", "i32", KBinOp("+", k0_e, KVar("k_i"))),
                                    KStoreSmem(
                                        f"sK_{c.node_id}", sl_e, KVar("idx"),
                                        KSelect(KBinOp("&&", KBinOp("<", KVar("c_i"), KVar("c_len")), KBinOp("<", KVar("_gk"), KVar(ci.k_dim))),
                                                KLoadGmem(b_t, _u64_offset(tp.input_map[b_t].shape, b_pref_k + [KVar("_gk")]), dtype=tp.input_map[b_t].dtype), KLit(0.0, "f32")),
                                        coop_threads=thr_mq, coop_elems=bc_mq * bk_qk, dtype=smem_dt_p4,
                                    ),
                                ]),
                            ]

                        def _p4_slot(ix: KExpr) -> KExpr:
                            if stages_p4 == 1:
                                return KLit(0, "i32")
                            if (stages_p4 & (stages_p4 - 1)) == 0:
                                return KBinOp("&", ix, KLit(stages_p4 - 1, "i32"))
                            return KBinOp("%", ix, KLit(stages_p4, "i32"))

                        def _p4_q_slot(ix: KExpr) -> KExpr:
                            if use_q_smem_res:
                                return KBinOp("&", ix, KLit(1, "i32"))
                            return _p4_slot(ix)

                        def _p4_qk_compute(sl_e: KExpr, q_sl_e: Optional[KExpr] = None) -> KStmt:
                            q_slot = q_sl_e if q_sl_e is not None else sl_e
                            if use_tc_p4:
                                return KTcMmaGrid(
                                    acc_array=s_acc_nm, smem_a=f"sQ_{c.node_id}", smem_b=f"sK_{c.node_id}",
                                    dtype=v_dt, smem_dtype=smem_dt_p4, bm=bq, bn=bc_mq, bk=bk_qk,
                                    wm_tiles=1, wn_tiles=wn_s,
                                    warp_m_off=KBinOp("*", KVar("wid"), KLit(16, "i32")),
                                    warp_n_off=KLit(0, "i32"),
                                    slot_a=q_slot, slot_b=sl_e,
                                    swz_mask_a=swz_qk, swz_mask_b=swz_qk,
                                    use_ldmatrix=use_native_p4, unroll_k=4 if bk_qk >= 64 else 2,
                                    warp_size=32, warps_m=warps_mq, warps_n=1,
                                )
                            # Exact FP32 warp-tiled FMA matching the exact same 16x8 fragment bijection!
                            r0_e = KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KVar("mg"))
                            r1_e = KBinOp("+", r0_e, KLit(8, "i32"))
                            fma_k_body: List[KStmt] = [
                                KDeclScalar("_qa0", "f32", KLoadSmem(f"sQ_{c.node_id}", q_slot, KBinOp("+", KBinOp("*", r0_e, KLit(bk_qk, "i32")), KVar("_kk")), dtype=smem_dt_p4)),
                                KDeclScalar("_qa1", "f32", KLoadSmem(f"sQ_{c.node_id}", q_slot, KBinOp("+", KBinOp("*", r1_e, KLit(bk_qk, "i32")), KVar("_kk")), dtype=smem_dt_p4)),
                            ]
                            for tn_i in range(wn_s):
                                c0_e = KBinOp("+", KLit(tn_i * 8, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                c1_e = KBinOp("+", c0_e, KLit(1, "i32"))
                                fma_k_body.extend([
                                    KDeclScalar(f"_kb0_{tn_i}", "f32", KLoadSmem(f"sK_{c.node_id}", sl_e, KBinOp("+", KBinOp("*", c0_e, KLit(bk_qk, "i32")), KVar("_kk")), dtype=smem_dt_p4)),
                                    KDeclScalar(f"_kb1_{tn_i}", "f32", KLoadSmem(f"sK_{c.node_id}", sl_e, KBinOp("+", KBinOp("*", c1_e, KLit(bk_qk, "i32")), KVar("_kk")), dtype=smem_dt_p4)),
                                    KAssign(KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(0, "i32")]), KFma(KVar("_qa0"), KVar(f"_kb0_{tn_i}"), KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(0, "i32")]))),
                                    KAssign(KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(1, "i32")]), KFma(KVar("_qa0"), KVar(f"_kb1_{tn_i}"), KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(1, "i32")]))),
                                    KAssign(KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(2, "i32")]), KFma(KVar("_qa1"), KVar(f"_kb0_{tn_i}"), KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(2, "i32")]))),
                                    KAssign(KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(3, "i32")]), KFma(KVar("_qa1"), KVar(f"_kb1_{tn_i}"), KArrayRef(s_acc_nm, [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(3, "i32")]))),
                                ])
                            return KLoop("_kk", KLit(0, "i32"), KLit(bk_qk, "i32"), KLit(1, "i32"), fma_k_body, unroll=4)

                        # Fast single-chunk overlapped K+V path when q_resident="smem", reg_frag P, and D <= bk_qk (nk == 1)!
                        if use_q_smem_res and use_reg_p_frag and len(sep_contracts_p4) == 1:
                            fast_nk1: List[KStmt] = []
                            fast_nk1.extend(_p4_k_only_load(KLit(0, "i32"), KLit(0, "i32")))
                            fast_nk1.append(KAsyncCommit())
                            fast_nk1.extend(_p4_v_async_load())
                            fast_nk1.append(KAsyncCommit())
                            # Wait ONLY for K while V transfers in the background during QK^T + Softmax!
                            fast_nk1.extend([KAsyncWait(1), KCtaBarrier(), _p4_qk_compute(KLit(0, "i32"), KLit(0, "i32"))])

                            slow_nk: List[KStmt] = []
                            if stages_p4 == 1:
                                qkb_s: List[KStmt] = []
                                qkb_s.extend(_p4_qk_load(KVar("_ks"), KLit(0, "i32"), _p4_q_slot(KVar("_ks"))))
                                qkb_s.extend([KAsyncCommit(), KAsyncWait(0), KCtaBarrier(), _p4_qk_compute(KLit(0, "i32"), _p4_q_slot(KVar("_ks"))), KCtaBarrier()])
                                slow_nk.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_{c.node_id}"), KLit(1, "i32"), qkb_s, dot_k_chunk=bk_qk))
                            else:
                                qkp_s: List[KStmt] = []
                                for ps in range(stages_p4 - 1):
                                    qkp_s.append(KIf(KBinOp("<", KLit(ps, "i32"), KVar(f"nk_{c.node_id}")), uniformity="ctaUniform", then_body=_p4_qk_load(KLit(ps, "i32"), KLit(ps, "i32"), _p4_q_slot(KLit(ps, "i32")))))
                                    qkp_s.append(KAsyncCommit())
                                qkl_s: List[KStmt] = [
                                    KDeclScalar("_nxt", "i32", KBinOp("+", KVar("_ks"), KLit(stages_p4 - 1, "i32"))),
                                    KIf(KBinOp("<", KVar("_nxt"), KVar(f"nk_{c.node_id}")), uniformity="ctaUniform", then_body=_p4_qk_load(KVar("_nxt"), _p4_slot(KVar("_nxt")), _p4_q_slot(KVar("_nxt")))),
                                    KAsyncCommit(), KAsyncWait(stages_p4 - 1), KCtaBarrier(),
                                    _p4_qk_compute(_p4_slot(KVar("_ks")), _p4_q_slot(KVar("_ks"))),
                                    KCtaBarrier(),
                                ]
                                qkp_s.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_{c.node_id}"), KLit(1, "i32"), qkl_s, dot_k_chunk=bk_qk))
                                qkp_s.append(KAsyncWait(0))
                                slow_nk.append(KIf(KBinOp(">", KVar(f"nk_{c.node_id}"), KLit(0, "i32")), uniformity="ctaUniform", then_body=qkp_s))
                            # Issue V async prefetch before Step 2 Softmax so both branches exit Step 1 with inFlight == 1 (sV)!
                            slow_nk.extend(_p4_v_async_load())
                            slow_nk.append(KAsyncCommit())
                            c_loop_b.append(KIf(
                                KBinOp("==", KVar(f"nk_{c.node_id}"), KLit(1, "i32")),
                                uniformity="ctaUniform", then_body=fast_nk1, else_body=slow_nk,
                            ))
                            v_prefetched_in_step1 = True
                        elif stages_p4 == 1:
                            qkb: List[KStmt] = []
                            qkb.extend(_p4_qk_load(KVar("_ks"), KLit(0, "i32"), _p4_q_slot(KVar("_ks"))))
                            if use_native_p4:
                                qkb.extend([KAsyncCommit(), KAsyncWait(0)])
                            qkb.extend([KCtaBarrier(), _p4_qk_compute(KLit(0, "i32"), _p4_q_slot(KVar("_ks"))), KCtaBarrier()])
                            c_loop_b.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_{c.node_id}"), KLit(1, "i32"), qkb, dot_k_chunk=bk_qk))
                        else:
                            qkp: List[KStmt] = []
                            for ps in range(stages_p4 - 1):
                                qkp.append(KIf(KBinOp("<", KLit(ps, "i32"), KVar(f"nk_{c.node_id}")), uniformity="ctaUniform", then_body=_p4_qk_load(KLit(ps, "i32"), KLit(ps, "i32"), _p4_q_slot(KLit(ps, "i32")))))
                                if use_native_p4:
                                    qkp.append(KAsyncCommit())
                            qkl: List[KStmt] = [
                                KDeclScalar("_nxt", "i32", KBinOp("+", KVar("_ks"), KLit(stages_p4 - 1, "i32"))),
                                KIf(KBinOp("<", KVar("_nxt"), KVar(f"nk_{c.node_id}")), uniformity="ctaUniform", then_body=_p4_qk_load(KVar("_nxt"), _p4_slot(KVar("_nxt")), _p4_q_slot(KVar("_nxt")))),
                            ]
                            if use_native_p4:
                                qkl.extend([KAsyncCommit(), KAsyncWait(stages_p4 - 1)])
                            qkl.extend([KCtaBarrier(), _p4_qk_compute(_p4_slot(KVar("_ks")), _p4_q_slot(KVar("_ks"))), KCtaBarrier()])
                            qkp.append(KLoop("_ks", KLit(0, "i32"), KVar(f"nk_{c.node_id}"), KLit(1, "i32"), qkl, dot_k_chunk=bk_qk))
                            if use_native_p4:
                                qkp.append(KAsyncWait(0))
                            c_loop_b.append(KIf(KBinOp(">", KVar(f"nk_{c.node_id}"), KLit(0, "i32")), uniformity="ctaUniform", then_body=qkp))

                    if use_reg_p_frag and not v_prefetched_in_step1:
                        # Overlap 128-bit cp.async of V with Step 2 (OnlineSoftmax / SumVec + register P packing)!
                        c_loop_b.extend(_p4_v_async_load())
                        c_loop_b.append(KAsyncCommit())
                        v_prefetched_in_step1 = True

                    if use_reg_p_frag:
                        c_loop_b.append(KDeclArray("_p_frag", "u32", [bc_mq // 16, 4]))

                    # Step 2: OnlineSoftmax (or SumVec) per-row weight evaluation + register O_acc rescaling + write sP (or pack _p_frag)
                    for half_i in range(2):
                        r_loc_e = KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KBinOp("+", KVar("mg"), KLit(half_i * 8, "i32")))
                        h_stmts: List[KStmt] = [
                            KDeclScalar("_rloc", "i32", r_loc_e),
                            KDeclScalar("_gq_h", "i32", KBinOp("+", KVar("q_base"), KVar("_rloc"))),
                            KDeclArray("_sc_buf", "f32", [wn_s, 2], init_val=KLit(-1e30, "f32")),
                            KDeclArray("_vw_buf", "f32", [wn_s, 2], init_val=KLit(1.0, "f32")),
                            KDeclArray("_act_buf", "i32", [wn_s, 2], init_val=KLit(0, "i32")),
                        ]
                        if is_softmax:
                            h_stmts.append(KDeclScalar("_m_loc", "f32", KLit(-1e30, "f32")))
                            h_stmts.append(KDeclScalar("_cnt_loc", "f32", KLit(0.0, "f32")))

                        for tn_i in range(wn_s):
                            for sc_i in range(2):
                                slot_i = half_i * 2 + sc_i
                                j_e = KBinOp("+", KLit(tn_i * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                gkv_e = KBinOp("+", KVar("c0"), j_e)
                                vmap_h = {q_var: KVar("_gq_h"), c_var: gkv_e}
                                cmap_h = {c.node_id: KArrayRef(f"S_acc_{c.node_id}", [KLit(0, "i32"), KLit(tn_i, "i32"), KLit(slot_i, "i32")]) for c, _ in sep_contracts_p4}
                                el_b: List[KStmt] = []
                                for bst in fold.body_stmts:
                                    assert isinstance(bst, LetStmt)
                                    if bst.targets[0] in skip_scalar_lets_p4:
                                        continue
                                    el_b.append(KDeclScalar(bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp), _lower_expr(bst.rhs, tp, vmap_h, cmap_h, fast_math)))
                                act_e: KExpr = (
                                    _lower_expr(item_act_expr, tp, vmap_h, cmap_h, fast_math)
                                    if item_act_expr is not None else KLit(True, "bool")
                                )
                                el_b.append(KDeclScalar("_is_a", "bool", act_e))
                                el_b.append(KAssign(KArrayRef("_act_buf", [KLit(tn_i, "i32"), KLit(sc_i, "i32")]), KSelect(KVar("_is_a"), KLit(1, "i32"), KLit(0, "i32"))))
                                if v_scale_expr is not None:
                                    el_b.append(KAssign(KArrayRef("_vw_buf", [KLit(tn_i, "i32"), KLit(sc_i, "i32")]), _lower_expr(v_scale_expr, tp, vmap_h, cmap_h, fast_math)))
                                if is_softmax:
                                    assert score_expr is not None
                                    el_b.append(KDeclScalar("_sv", "f32", _lower_expr(score_expr, tp, vmap_h, cmap_h, fast_math)))
                                    el_b.append(KAssign(KArrayRef("_sc_buf", [KLit(tn_i, "i32"), KLit(sc_i, "i32")]), KVar("_sv")))
                                    el_b.append(KIf(KVar("_is_a"), uniformity="laneVarying", then_body=[
                                        KAssign(KVar("_m_loc"), KSelect(KBinOp(">", KVar("_cnt_loc"), KLit(0.0, "f32")), KBinOp("max", KVar("_m_loc"), KVar("_sv")), KVar("_sv"))),
                                        KAssign(KVar("_cnt_loc"), KBinOp("+", KVar("_cnt_loc"), KLit(1.0, "f32"))),
                                    ]))
                                h_stmts.append(KIf(
                                    KBinOp("&&", KBinOp("<", KVar("_gq_h"), KVar(q_bound)), KBinOp("<", j_e, KVar("c_len"))),
                                    uniformity="laneVarying", then_body=el_b,
                                ))

                        if is_softmax:
                            # 4-lane sub-warp butterfly reduction of row max & active count across mt=0..3
                            h_stmts.append(KWarpReduce(max_monoid, [KVar("_m_loc")], active_mask=0xFFFFFFFF, fast_math=False, warp_size=4))
                            h_stmts.append(KWarpReduce(sum_monoid, [KVar("_cnt_loc")], active_mask=0xFFFFFFFF, fast_math=False, warp_size=4))
                            h_stmts.append(KDeclScalar("_has_act", "bool", KBinOp(">", KVar("_cnt_loc"), KLit(0.0, "f32"))))
                            h_stmts.append(KDeclScalar("_m_old", "f32", KArrayRef("m_acc", [KLit(half_i, "i32")])))
                            h_stmts.append(KDeclScalar("_l_old", "f32", KArrayRef("l_acc", [KLit(half_i, "i32")])))
                            h_stmts.append(KDeclScalar(
                                "_m_new", "f32",
                                KSelect(KVar("_has_act"),
                                        KSelect(KBinOp(">", KVar("_l_old"), KLit(0.0, "f32")), KBinOp("max", KVar("_m_old"), KVar("_m_loc")), KVar("_m_loc")),
                                        KVar("_m_old")),
                            ))
                            h_stmts.append(KDeclScalar(
                                "_alpha", "f32",
                                KSelect(KVar("_has_act"),
                                        KSelect(KBinOp(">", KVar("_l_old"), KLit(0.0, "f32")), KUnOp("exp", KBinOp("-", KVar("_m_old"), KVar("_m_new")), precision_tag=exp_tag), KLit(0.0, "f32")),
                                        KLit(1.0, "f32")),
                            ))
                            # Rescale O_acc for this half directly in registers!
                            for tn_o in range(wn_o):
                                h_stmts.append(KAssign(KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2, "i32")]), KBinOp("*", KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2, "i32")]), KVar("_alpha"))))
                                h_stmts.append(KAssign(KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2 + 1, "i32")]), KBinOp("*", KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2 + 1, "i32")]), KVar("_alpha"))))
                            h_stmts.append(KDeclScalar("_l_blk", "f32", KLit(0.0, "f32")))
                            for tn_i in range(wn_s):
                                for sc_i in range(2):
                                    j_e = KBinOp("+", KLit(tn_i * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                    p_exp = KUnOp("exp", KBinOp("-", KArrayRef("_sc_buf", [KLit(tn_i, "i32"), KLit(sc_i, "i32")]), KVar("_m_new")), precision_tag=exp_tag)
                                    p_val = KSelect(KBinOp("!=", KArrayRef("_act_buf", [KLit(tn_i, "i32"), KLit(sc_i, "i32")]), KLit(0, "i32")), p_exp, KLit(0.0, "f32"))
                                    h_stmts.append(KDeclScalar(f"_p_{tn_i}_{sc_i}", "f32", p_val))
                                    h_stmts.append(KAssign(KVar("_l_blk"), KBinOp("+", KVar("_l_blk"), KVar(f"_p_{tn_i}_{sc_i}"))))
                                    if not use_reg_p_frag:
                                        p_store_v = KBinOp("*", KVar(f"_p_{tn_i}_{sc_i}"), KArrayRef("_vw_buf", [KLit(tn_i, "i32"), KLit(sc_i, "i32")])) if v_scale_expr is not None else KVar(f"_p_{tn_i}_{sc_i}")
                                        h_stmts.append(KStoreSmem("sP", None, _swz_pv_idx_k(KVar("_rloc"), j_e), p_store_v, dtype=smem_dt_p4))
                                if use_reg_p_frag:
                                    p0_v = KBinOp("*", KVar(f"_p_{tn_i}_0"), KArrayRef("_vw_buf", [KLit(tn_i, "i32"), KLit(0, "i32")])) if v_scale_expr is not None else KVar(f"_p_{tn_i}_0")
                                    p1_v = KBinOp("*", KVar(f"_p_{tn_i}_1"), KArrayRef("_vw_buf", [KLit(tn_i, "i32"), KLit(1, "i32")])) if v_scale_expr is not None else KVar(f"_p_{tn_i}_1")
                                    h_stmts.append(KAssign(
                                        KArrayRef("_p_frag", [KLit(tn_i >> 1, "i32"), KLit(half_i + 2 * (tn_i & 1), "i32")]),
                                        KBinOp(pack_p_op, p0_v, p1_v),
                                    ))
                            h_stmts.append(KWarpReduce(sum_monoid, [KVar("_l_blk")], active_mask=0xFFFFFFFF, fast_math=False, warp_size=4))
                            h_stmts.append(KAssign(KArrayRef("l_acc", [KLit(half_i, "i32")]), KFma(KVar("_l_old"), KVar("_alpha"), KVar("_l_blk"))))
                            h_stmts.append(KAssign(KArrayRef("m_acc", [KLit(half_i, "i32")]), KVar("_m_new")))
                        else:
                            for tn_i in range(wn_s):
                                if use_reg_p_frag:
                                    w0_v = KSelect(KBinOp("!=", KArrayRef("_act_buf", [KLit(tn_i, "i32"), KLit(0, "i32")]), KLit(0, "i32")), KArrayRef("_vw_buf", [KLit(tn_i, "i32"), KLit(0, "i32")]), KLit(0.0, "f32"))
                                    w1_v = KSelect(KBinOp("!=", KArrayRef("_act_buf", [KLit(tn_i, "i32"), KLit(1, "i32")]), KLit(0, "i32")), KArrayRef("_vw_buf", [KLit(tn_i, "i32"), KLit(1, "i32")]), KLit(0.0, "f32"))
                                    h_stmts.append(KAssign(
                                        KArrayRef("_p_frag", [KLit(tn_i >> 1, "i32"), KLit(half_i + 2 * (tn_i & 1), "i32")]),
                                        KBinOp(pack_p_op, w0_v, w1_v),
                                    ))
                                else:
                                    for sc_i in range(2):
                                        j_e = KBinOp("+", KLit(tn_i * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                        w_val = KSelect(KBinOp("!=", KArrayRef("_act_buf", [KLit(tn_i, "i32"), KLit(sc_i, "i32")]), KLit(0, "i32")), KArrayRef("_vw_buf", [KLit(tn_i, "i32"), KLit(sc_i, "i32")]), KLit(0.0, "f32"))
                                        h_stmts.append(KStoreSmem("sP", None, _swz_pv_idx_k(KVar("_rloc"), j_e), w_val, dtype=smem_dt_p4))

                        c_loop_b.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=h_stmts))

                    # Step 3 & Step 4: Value load + contraction O_acc += P @ V
                    if use_reg_p_frag:
                        # sV was already prefetched asynchronously via 128-bit cp.async! Wait for it & execute PV via reg_frag + ldmatrix.trans!
                        c_loop_b.extend([KAsyncWait(0), KCtaBarrier()])
                        c_loop_b.append(KTcMmaGrid(
                            acc_array="O_acc", smem_a="", smem_b="sV",
                            dtype=v_dt, smem_dtype=smem_dt_p4, bm=bq, bn=bd_tile, bk=bc_mq,
                            wm_tiles=1, wn_tiles=wn_o,
                            warp_m_off=KBinOp("*", KVar("wid"), KLit(16, "i32")),
                            warp_n_off=KLit(0, "i32"),
                            slot_a=None, slot_b=None,
                            swz_mask_a=0, swz_mask_b=swz_v_row,
                            use_ldmatrix=True, unroll_k=bc_mq // 16,
                            warp_size=32, warps_m=warps_mq, warps_n=1,
                            reg_a_array="_p_frag", trans_b=True,
                        ))
                        c_loop_b.append(KCtaBarrier())
                    else:
                        # Legacy sP / transposed-sV path
                        c_loop_b.append(KLoop("idx", KVar("tid"), KLit(bd_tile * bc_mq, "i32"), KLit(thr_mq, "i32"), [
                            KDeclScalar("_dj", "i32", KBinOp("/", KVar("idx"), KLit(bd_tile, "i32"))),
                            KDeclScalar("_dl", "i32", KBinOp("-", KVar("idx"), KBinOp("*", KVar("_dj"), KLit(bd_tile, "i32")))),
                            KDeclScalar("_vkv", "i32", KBinOp("+", KVar("c0"), KVar("_dj"))),
                            KDeclScalar("_vd", "i32", KBinOp("+", KVar("d0"), KVar("_dl"))),
                            KStoreSmem(
                                "sV", None, _swz_pv_idx_k(KVar("_dl"), KVar("_dj")),
                                KSelect(
                                    KBinOp("&&", KBinOp("<", KVar("_dj"), KVar("c_len")), KBinOp("<", KVar("_vd"), KVar(vdim))),
                                    KLoadGmem(v_tensor, _u64_offset(tp.input_map[v_tensor].shape, v_pref_k + [KVar("_vd")]), dtype=v_dt),
                                    KLit(0.0, "f32"),
                                ),
                                coop_threads=thr_mq, coop_elems=bd_tile * bc_mq, dtype=smem_dt_p4,
                            ),
                        ]))
                        c_loop_b.append(KCtaBarrier())

                        if use_tc_p4:
                            c_loop_b.append(KTcMmaGrid(
                                acc_array="O_acc", smem_a="sP", smem_b="sV",
                                dtype=v_dt, smem_dtype=smem_dt_p4, bm=bq, bn=bd_tile, bk=bc_mq,
                                wm_tiles=1, wn_tiles=wn_o,
                                warp_m_off=KBinOp("*", KVar("wid"), KLit(16, "i32")),
                                warp_n_off=KLit(0, "i32"),
                                slot_a=None, slot_b=None,
                                swz_mask_a=swz_pv, swz_mask_b=swz_pv,
                                use_ldmatrix=use_native_p4, unroll_k=2,
                                warp_size=32, warps_m=warps_mq, warps_n=1,
                            ))
                        else:
                            r0_e = KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KVar("mg"))
                            r1_e = KBinOp("+", r0_e, KLit(8, "i32"))
                            pv_fma_b: List[KStmt] = [
                                KDeclScalar("_pa0", "f32", KLoadSmem("sP", None, KBinOp("+", KBinOp("*", r0_e, KLit(bc_mq, "i32")), KVar("_jj")), dtype=smem_dt_p4)),
                                KDeclScalar("_pa1", "f32", KLoadSmem("sP", None, KBinOp("+", KBinOp("*", r1_e, KLit(bc_mq, "i32")), KVar("_jj")), dtype=smem_dt_p4)),
                            ]
                            for tn_o in range(wn_o):
                                d0_c = KBinOp("+", KLit(tn_o * 8, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32")))
                                d1_c = KBinOp("+", d0_c, KLit(1, "i32"))
                                pv_fma_b.extend([
                                    KDeclScalar(f"_vb0_{tn_o}", "f32", KLoadSmem("sV", None, KBinOp("+", KBinOp("*", d0_c, KLit(bc_mq, "i32")), KVar("_jj")), dtype=smem_dt_p4)),
                                    KDeclScalar(f"_vb1_{tn_o}", "f32", KLoadSmem("sV", None, KBinOp("+", KBinOp("*", d1_c, KLit(bc_mq, "i32")), KVar("_jj")), dtype=smem_dt_p4)),
                                    KAssign(KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(0, "i32")]), KFma(KVar("_pa0"), KVar(f"_vb0_{tn_o}"), KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(0, "i32")]))),
                                    KAssign(KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(1, "i32")]), KFma(KVar("_pa0"), KVar(f"_vb1_{tn_o}"), KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(1, "i32")]))),
                                    KAssign(KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(2, "i32")]), KFma(KVar("_pa1"), KVar(f"_vb0_{tn_o}"), KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(2, "i32")]))),
                                    KAssign(KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(3, "i32")]), KFma(KVar("_pa1"), KVar(f"_vb1_{tn_o}"), KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(3, "i32")]))),
                                ])
                            c_loop_b.append(KLoop("_jj", KLit(0, "i32"), KLit(bc_mq, "i32"), KLit(1, "i32"), pv_fma_b, unroll=4))
                        c_loop_b.append(KCtaBarrier())

                    d0_b.append(KLoop("c0", seg_lo, seg_hi, KLit(bc_mq, "i32"), c_loop_b, fold_monoid=minfo.name, fold_chunk_size=bc_mq))

                # Step 5: Post-fold epilogue (O[q, d] := O_vec[d] / l, LSE[q] := m + log(l), etc.)
                for half_i in range(2):
                    gq_e = KBinOp("+", KVar("q_base"), KBinOp("+", KBinOp("*", KVar("wid"), KLit(16, "i32")), KBinOp("+", KVar("mg"), KLit(half_i * 8, "i32"))))
                    vmap_p: Dict[str, KExpr] = {q_var: KVar("_gq_out")}
                    if is_softmax:
                        vmap_p[m_tgt] = KArrayRef("m_acc", [KLit(half_i, "i32")])
                        vmap_p[l_tgt] = KArrayRef("l_acc", [KLit(half_i, "i32")])
                    ep_h: List[KStmt] = [KDeclScalar("_gq_out", "i32", gq_e)]
                    # Scalar post-fold stores (e.g. LSE) written once per row on d0 == 0 && mt == 0
                    sc_stores: List[KStmt] = []
                    for pst in post_stmts:
                        if isinstance(pst, LetStmt):
                            ep_h.append(KDeclScalar(pst.targets[0], _infer_ml_scalar_dtype(pst.rhs, tp), _lower_expr(pst.rhs, tp, vmap_p, {}, fast_math)))
                        elif isinstance(pst, StoreStmt):
                            op = tp.output_map[pst.target]
                            kidxs = [_lower_index_expr(ix, tp, vmap_p, {}, fast_math) for ix in pst.indices]
                            sc_stores.append(KStoreGmem(
                                tensor=pst.target, offset_u64=_u64_offset(op.shape, kidxs),
                                val=_lower_expr(pst.rhs, tp, vmap_p, {}, fast_math),
                                dtype=op.dtype, is_atomic=pst.is_atomic,
                                ownership=OutputOwnership("tc_p4_row_leader", warps_mq * 8, 2, bq, 1, pst.is_atomic),
                            ))
                    if sc_stores:
                        ep_h.append(KIf(
                            KBinOp("&&", KBinOp("==", KVar("d0"), KLit(0, "i32")), KBinOp("&&", KBinOp("==", KVar("mt"), KLit(0, "i32")), KBinOp("<", KVar("_gq_out"), KVar(q_bound)))),
                            uniformity="laneVarying", then_body=sc_stores,
                        ))
                    for tn_o in range(wn_o):
                        for sc_i in range(2):
                            gd_e = KBinOp("+", KVar("d0"), KBinOp("+", KLit(tn_o * 8 + sc_i, "i32"), KBinOp("*", KVar("mt"), KLit(2, "i32"))))
                            vec_sub_o = {(vec_tgt, ("*",)): KArrayRef("O_acc", [KLit(0, "i32"), KLit(tn_o, "i32"), KLit(half_i * 2 + sc_i, "i32")])}
                            d_body: List[KStmt] = []
                            for pst in post_stmts:
                                if isinstance(pst, ParStmt):
                                    vmap_in = dict(vmap_p)
                                    vmap_in[pst.var] = gd_e
                                    for ist in pst.body:
                                        if isinstance(ist, LetStmt):
                                            d_body.append(KDeclScalar(ist.targets[0], _infer_ml_scalar_dtype(ist.rhs, tp), _lower_expr(ist.rhs, tp, vmap_in, {}, fast_math, vec_sub_o)))
                                        elif isinstance(ist, StoreStmt):
                                            op = tp.output_map[ist.target]
                                            kidxs = [_lower_index_expr(ix, tp, vmap_in, {}, fast_math, vec_sub_o) for ix in ist.indices]
                                            d_body.append(KStoreGmem(
                                                tensor=ist.target, offset_u64=_u64_offset(op.shape, kidxs),
                                                val=_lower_expr(ist.rhs, tp, vmap_in, {}, fast_math, vec_sub_o),
                                                dtype=op.dtype, is_atomic=ist.is_atomic,
                                                ownership=OutputOwnership("tc_p4_grid", thr_mq, wn_o * 4, bq, bd_tile, ist.is_atomic),
                                            ))
                            if d_body:
                                ep_h.append(KIf(
                                    KBinOp("&&", KBinOp("<", KVar("_gq_out"), KVar(q_bound)), KBinOp("<", gd_e, KVar(vdim))),
                                    uniformity="laneVarying", then_body=d_body,
                                ))
                    d0_b.append(KIf(KLit(True, "bool"), uniformity="ctaUniform", then_body=ep_h))

                qstmts.append(KLoop("d0", KLit(0, "i32"), KVar(vdim), KLit(bd_tile, "i32"), d0_b))
                return qstmts

            if cta_order_p4 == "persistent":
                body.append(KDeclScalar("_total_q_tiles", "i32", KBinOp("/", KBinOp("+", KVar(q_bound), KLit(bq - 1, "i32")), KLit(bq, "i32"))))
                pq_b: List[KStmt] = [KDeclScalar("q_base", "i32", KBinOp("*", KVar("_ptile"), KLit(bq, "i32")))]
                pq_b.extend(_build_p4_mq_block())
                body.append(KLoop("_ptile", KVar("blockIdx.x"), KVar("_total_q_tiles"), KVar("gridDim.x"), pq_b))
                grid_x_p4 = str(_resolve_grid_stride_ctas(
                    target, hw_info, thr_mq, regs_per_thread=96,
                    smem_bytes=_compute_dyn_smem_bytes(body), wave_mult=2,
                ))
            elif gqa_swizzle_active:
                body.append(KDeclScalar("_q_blk", "i32", KBinOp("-", KBinOp("-", KVar("gridDim.y"), KLit(1, "i32")), KVar("blockIdx.y"))))
                body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("_q_blk"), KLit(bq, "i32"))))
                body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                body.extend(_build_p4_mq_block())
                grid_x_p4 = batch_grid_expr
                grid_y_p4 = f"({q_bound} + {bq - 1}) / {bq}"
            elif cta_order_p4 in ("rev_causal", "gqa_swizzle"):
                body.append(KDeclScalar("_q_blk", "i32", KBinOp("-", KBinOp("-", KVar("gridDim.x"), KLit(1, "i32")), KVar("blockIdx.x"))))
                body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("_q_blk"), KLit(bq, "i32"))))
                body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                body.extend(_build_p4_mq_block())
                grid_x_p4 = f"({q_bound} + {bq - 1}) / {bq}"
            else:
                body.append(KDeclScalar("q_base", "i32", KBinOp("*", KVar("blockIdx.x"), KLit(bq, "i32"))))
                body.append(KEarlyReturn(KBinOp(">=", KVar("q_base"), KVar(q_bound)), uniformity="ctaUniform"))
                body.extend(_build_p4_mq_block())
                grid_x_p4 = f"({q_bound} + {bq - 1}) / {bq}"

            min_ctas_mq = (
                (req_min_ctas if req_min_ctas > 0 else (2 if thr_mq <= 128 else 1))
                if target == "cuda"
                else 0
            )
            launch = LaunchMeta(
                target=target,
                grid_expr=(grid_x_p4, grid_y_p4, "1"),
                block_dims=(thr_mq, 1, 1),
                dynamic_smem_bytes=_compute_dyn_smem_bytes(body),
                threads_per_cta=thr_mq,
                uses_atomic=uses_atomic,
                atomic_outputs=atomic_outputs,
                warp_size=ws,
                min_blocks_per_sm=min_ctas_mq,
            )
            return KernelModule(
                name=prog.name, target=target, program=prog,
                params=prog.all_params(), dim_args=tp.dims, launch=launch,
                body=body, sched_dict=sched, q_vec=list(q_vec),
                output_ast_exprs=_collect_output_ast_exprs(tp),
            )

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

        # Hoist CTA-invariant fold-body `LetStmt`s (e.g. `hkv = clamp_idx(floordiv(hq, G), Hkv)`)
        # once before the `d0`/`c0` loops to avoid recomputing divisions & inflating register live ranges.
        def _expr_has_nonpure_or_contract(ex: Expr) -> bool:
            if isinstance(ex, (ContractExpr, RandExpr, OracleCallExpr)):
                return True
            if isinstance(ex, BinOp):
                return _expr_has_nonpure_or_contract(ex.lhs) or _expr_has_nonpure_or_contract(ex.rhs)
            if isinstance(ex, UnaryOp):
                return _expr_has_nonpure_or_contract(ex.arg)
            if isinstance(ex, MaskExpr):
                return (
                    _expr_has_nonpure_or_contract(ex.cond)
                    or _expr_has_nonpure_or_contract(ex.true_val)
                    or _expr_has_nonpure_or_contract(ex.false_val)
                )
            if isinstance(ex, SafeIdxExpr):
                return _expr_has_nonpure_or_contract(ex.expr)
            if isinstance(ex, IndexExpr):
                return any(_expr_has_nonpure_or_contract(ix) for ix in ex.indices if ix is not None)
            if isinstance(ex, TupleExpr):
                return any(_expr_has_nonpure_or_contract(el) for el in ex.elems)
            return False

        fold_noninv_vars: Set[str] = {c_var} | set(skip_scalar_lets_p4)
        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt) and len(bst.targets) == 1:
                if _expr_has_nonpure_or_contract(bst.rhs):
                    fold_noninv_vars.add(bst.targets[0])
        for _ in range(len(fold.body_stmts)):
            for bst in fold.body_stmts:
                if isinstance(bst, LetStmt) and len(bst.targets) == 1:
                    if _free_vars_expr(bst.rhs) & fold_noninv_vars:
                        fold_noninv_vars.add(bst.targets[0])

        hoisted_fold_lets_p4: Set[str] = set()
        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt) and len(bst.targets) == 1 and bst.targets[0] not in fold_noninv_vars:
                hoisted_fold_lets_p4.add(bst.targets[0])
                body.append(KDeclScalar(
                    bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp),
                    _lower_expr(bst.rhs, tp, {}, {}, fast_math),
                ))

        # Unified CTA-invariant base-pointer hoisting (`KDeclPtr` + 32-bit inner offsets) for contract
        # LHS/RHS slices & vector-accumulation slices (automatically deduplicates aliased K/V pointers
        # and eliminates 64-bit address-calculation register pressure inside the inner KV loops!).
        def _kexpr_has_checked_idiv_p4(ke: Any) -> bool:
            if isinstance(ke, KBinOp):
                return (ke.op in ("floordiv", "mod")) or _kexpr_has_checked_idiv_p4(ke.lhs) or _kexpr_has_checked_idiv_p4(ke.rhs)
            if isinstance(ke, KUnOp):
                return _kexpr_has_checked_idiv_p4(ke.arg)
            if isinstance(ke, KSelect):
                return _kexpr_has_checked_idiv_p4(ke.cond) or _kexpr_has_checked_idiv_p4(ke.true_val) or _kexpr_has_checked_idiv_p4(ke.false_val)
            if isinstance(ke, KSafeIdx):
                return _kexpr_has_checked_idiv_p4(ke.expr) or _kexpr_has_checked_idiv_p4(ke.bound_expr)
            if isinstance(ke, KLoadGmem):
                return _kexpr_has_checked_idiv_p4(ke.offset_u64)
            return False

        p4_ptr_cache: Dict[Tuple[Any, ...], str] = {}
        p4_ptr_decls: List[KStmt] = []

        def _resolve_p4_slice_load(
            tensor_name: str,
            pref_exprs: List[Expr],
            col_kexpr: KExpr,
            c_subst_map: Dict[str, KExpr],
        ) -> Optional[KLoadGmem]:
            param = tp.input_map.get(tensor_name)
            if param is None or len(param.shape) != len(pref_exprs) + 1:
                return None
            var_axes = [ax for ax, ix in enumerate(pref_exprs) if bool(_free_vars_expr(ix) & fold_noninv_vars)]
            if len(var_axes) == 0:
                pref_k = _lower_prefix_kexprs(pref_exprs, tp, {}, fast_math)
                base_off = _u64_row_base_offset(param.shape, pref_k)
                if _kexpr_has_checked_idiv_p4(base_off):
                    return None
                key = ("row", tensor_name, repr(base_off))
                if key not in p4_ptr_cache:
                    pnm = f"_p4_ptr_{len(p4_ptr_cache)}"
                    p4_ptr_cache[key] = pnm
                    p4_ptr_decls.append(KDeclPtr(pnm, tensor_name, base_off, param.dtype, is_const=True))
                return KLoadGmem(p4_ptr_cache[key], col_kexpr, dtype=param.dtype, use_i32_offset=True)
            if len(var_axes) == 1 and len(pref_exprs) >= 2:
                r_ax = var_axes[0]
                pref_zero = [
                    KLit(0, "i32") if ax == r_ax else _lower_index_expr(ix, tp, {}, {}, fast_math)
                    for ax, ix in enumerate(pref_exprs)
                ]
                base_off = _u64_offset(param.shape, pref_zero + [KLit(0, "i32")])
                if _kexpr_has_checked_idiv_p4(base_off):
                    return None
                key = ("mat", tensor_name, r_ax, repr(base_off))
                if key not in p4_ptr_cache:
                    pnm = f"_p4_ptr_{len(p4_ptr_cache)}"
                    p4_ptr_cache[key] = pnm
                    p4_ptr_decls.append(KDeclPtr(pnm, tensor_name, base_off, param.dtype, is_const=True))
                d0_s = param.shape[r_ax + 1]
                stride_e: KExpr = KLit(int(d0_s), "i32") if d0_s.isdigit() else KVar(d0_s)
                for d_s in param.shape[r_ax + 2 :]:
                    d_k: KExpr = KLit(int(d_s), "i32") if d_s.isdigit() else KVar(d_s)
                    stride_e = KBinOp("*", stride_e, d_k)
                row_e = _lower_index_expr(pref_exprs[r_ax], tp, c_subst_map, {}, fast_math)
                local_off = KBinOp("+", KBinOp("*", row_e, stride_e), col_kexpr)
                return KLoadGmem(p4_ptr_cache[key], local_off, dtype=param.dtype, use_i32_offset=True)
            return None

        # Split vec_expr(s) to discover hoisted scalar slots
        scalar_slots: List[Expr] = []
        v_el_kexprs: List[KExpr] = [
            _split_vec_expr_at(
                ve_i, tp, KVar("d_col"), {c_var: KVar("c_idx")}, scalar_slots,
                use_smem=True, vec_env=vec_lets_p4, ptr_resolver=_resolve_p4_slice_load,
            )
            for (_, ve_i, _) in vec_items
        ]
        v_el_kexpr = v_el_kexprs[0]

        # Hoist CTA-invariant scalar GMEM loads inside fold body (e.g. LSE[b,hq,q], Delta[b,hq,q], head_scale[hq])
        # so their 64-bit base pointers are dead before the `d0`/`c0` loops begin.
        inv_load_subst: Dict[Tuple[str, Tuple[str, ...]], KExpr] = {}
        inv_load_decls: List[KStmt] = []

        def _collect_inv_scalar_loads(ex: Optional[Expr]) -> None:
            if ex is None:
                return
            if isinstance(ex, IndexExpr):
                if (
                    all(ix is not None for ix in ex.indices)
                    and ex.tensor in tp.input_map
                    and not (_free_vars_expr(ex) & fold_noninv_vars)
                ):
                    sig = (ex.tensor, tuple(_idx_key(ix) for ix in ex.indices))
                    if sig not in inv_load_subst:
                        vnm = f"_p4_inv_{len(inv_load_subst)}"
                        inv_load_subst[sig] = KVar(vnm)
                        inv_load_decls.append(KDeclScalar(
                            vnm, _infer_ml_scalar_dtype(ex, tp),
                            _lower_expr(ex, tp, {}, {}, fast_math),
                        ))
                return
            if isinstance(ex, BinOp):
                _collect_inv_scalar_loads(ex.lhs)
                _collect_inv_scalar_loads(ex.rhs)
            elif isinstance(ex, UnaryOp):
                _collect_inv_scalar_loads(ex.arg)
            elif isinstance(ex, MaskExpr):
                _collect_inv_scalar_loads(ex.cond)
            elif isinstance(ex, SafeIdxExpr):
                _collect_inv_scalar_loads(ex.expr)

        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt) and len(bst.targets) == 1:
                if bst.targets[0] not in skip_scalar_lets_p4 and bst.targets[0] not in hoisted_fold_lets_p4:
                    _collect_inv_scalar_loads(bst.rhs)
        for (_, _, vact_k) in vec_items:
            _collect_inv_scalar_loads(vact_k)
        if is_softmax:
            _collect_inv_scalar_loads(score_expr)
        for sexpr in scalar_slots:
            _collect_inv_scalar_loads(sexpr)

        # Build contract dot-product loads now so any hoisted `_p4_ptr_*` decls are collected before `d0`
        sum_monoid = MonoidInfo("Sum", ("Sum",), state_arity=1, input_arity=1)
        j_var = "_vj"
        score_j_body: List[KStmt] = [
            KDeclScalar(c_var, "i32", KBinOp("+", KVar("c0"), KVar(j_var))),
        ]
        # Any non-contract LetStmt in fold.body_stmts appearing before the first contract (e.g. `let kv_idx = ...`)
        # must be evaluated by all lanes before contracts use it!
        first_contract_idx = next(
            (i for i, bst in enumerate(fold.body_stmts) if isinstance(bst, LetStmt) and find_contracts_in_expr(bst.rhs)),
            len(fold.body_stmts),
        )
        pre_c_fold_lets = fold.body_stmts[:first_contract_idx]
        post_c_fold_lets = fold.body_stmts[first_contract_idx:]
        for bst in pre_c_fold_lets:
            assert isinstance(bst, LetStmt)
            if bst.targets[0] in skip_scalar_lets_p4 or bst.targets[0] in hoisted_fold_lets_p4:
                continue
            score_j_body.append(KDeclScalar(
                bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp),
                _lower_expr(bst.rhs, tp, {}, {}, fast_math, inv_load_subst),
            ))

        cmap: Dict[str, KExpr] = {}
        for c in contracts:
            ci = tp.contracts[c.node_id]
            acc_c = f"dot_{c.node_id}"
            cmap[c.node_id] = KVar(acc_c)
            if ci.is_sp24 or ci.has_operand_view or ci.has_sub_k or ci.has_k_gather:
                score_j_body.extend(_emit_v052_scalar_contract_stmts(
                    c, ci, tp, {}, acc_c, fast_math, loop_suffix="_p4g",
                    warp_strided=(KVar("lane"), ws, sum_monoid, wmask),
                ))
                continue
            lhs_dt = tp.input_map[ci.lhs_tensor].dtype
            rhs_dt = tp.input_map[ci.rhs_tensor].dtype
            lhs_load = _resolve_p4_slice_load(ci.lhs_tensor, ci.lhs_prefix_exprs, KVar("kk"), {})
            if lhs_load is None:
                lhs_pref = _lower_prefix_kexprs(ci.lhs_prefix_exprs, tp, {}, fast_math)
                lhs_load = KLoadGmem(ci.lhs_tensor, _u64_offset(tp.input_map[ci.lhs_tensor].shape, lhs_pref + [KVar("kk")]), dtype=lhs_dt)
            rhs_load = _resolve_p4_slice_load(ci.rhs_tensor, ci.rhs_prefix_exprs, KVar("kk"), {})
            if rhs_load is None:
                rhs_pref = _lower_prefix_kexprs(ci.rhs_prefix_exprs, tp, {}, fast_math)
                rhs_load = KLoadGmem(ci.rhs_tensor, _u64_offset(tp.input_map[ci.rhs_tensor].shape, rhs_pref + [KVar("kk")]), dtype=rhs_dt)
            score_j_body.append(KDeclScalar(acc_c, "f32", KLit(0.0, "f32")))
            score_j_body.append(KLoop("kk", KVar("lane"), KVar(ci.k_dim), KLit(ws, "i32"), [
                KAssign(
                    KVar(acc_c),
                    KFma(lhs_load, rhs_load, KVar(acc_c)),
                ),
            ], dot_k_chunk=ws))
            score_j_body.append(KWarpReduce(sum_monoid, [KVar(acc_c)], wmask, fast_math=False, warp_size=ws))

        body.extend(p4_ptr_decls)
        body.extend(inv_load_decls)

        if is_softmax:
            body.append(KDeclSmem("sm_score", "f32", elems_per_stage=bc, stages=1, dynamic=False))
        for vi_k, (_, _, vact_k) in enumerate(vec_items):
            if vact_k is not None:
                sm_act_nm = "sm_act" if vi_k == 0 else f"sm_act_{vi_k}"
                body.append(KDeclSmem(sm_act_nm, "i32", elems_per_stage=bc, stages=1, dynamic=False))
        for sidx in range(len(scalar_slots)):
            body.append(KDeclSmem(f"sm_sc_{sidx}", "f32", elems_per_stage=bc, stages=1, dynamic=False))

        # Tile over vdim in steps of blk (zero spill for any runtime D!)
        d0_body: List[KStmt] = [
            KDeclScalar("d_col", "i32", KBinOp("+", KVar("d0"), KVar("tid"))),
        ]
        if is_softmax:
            d0_body.append(KDeclScalar("m_acc", "f32", KLit(-1e30, "f32")))
            d0_body.append(KDeclScalar("l_acc", "f32", KLit(0.0, "f32")))
        for vi_k in range(len(vec_items)):
            d0_body.append(KDeclScalar("o_acc" if vi_k == 0 else f"o_acc_{vi_k}", "f32", KLit(0.0, "f32")))

        lane0_body: List[KStmt] = []
        for bst in post_c_fold_lets:
            assert isinstance(bst, LetStmt)
            if bst.targets[0] in skip_scalar_lets_p4 or bst.targets[0] in hoisted_fold_lets_p4:
                continue
            lane0_body.append(KDeclScalar(
                bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp),
                _lower_expr(bst.rhs, tp, {}, cmap, fast_math, inv_load_subst),
            ))
        for vi_k, (_, _, vact_k) in enumerate(vec_items):
            if vact_k is not None:
                act_k = _lower_expr(vact_k, tp, {}, cmap, fast_math, inv_load_subst)
                sm_act_nm = "sm_act" if vi_k == 0 else f"sm_act_{vi_k}"
                lane0_body.append(KStoreSmem(sm_act_nm, None, KVar(j_var), KSelect(act_k, KLit(1, "i32"), KLit(0, "i32"))))
        if is_softmax:
            assert score_expr is not None
            lane0_body.append(KStoreSmem("sm_score", None, KVar(j_var), _lower_expr(score_expr, tp, {}, cmap, fast_math, inv_load_subst)))
        for sidx, sexpr in enumerate(scalar_slots):
            lane0_body.append(KStoreSmem(f"sm_sc_{sidx}", None, KVar(j_var), _lower_expr(sexpr, tp, {}, cmap, fast_math, inv_load_subst)))
        score_j_body.append(KIf(KBinOp("==", KVar("lane"), KLit(0, "i32")), uniformity="laneVarying", then_body=lane0_body))

        # Vector accumulate loop over _tj = 0 .. c_len
        # Re-emit only pure non-contract fold-body index lets actually referenced by the
        # lowered `v_el_kexpr` (after scalar-slot hoisting, e.g. PagedAttention/BlockSparse)!
        def _kexpr_vars(ke: Any) -> Set[str]:
            out: Set[str] = set()
            if isinstance(ke, KVar):
                out.add(ke.name)
            elif isinstance(ke, KBinOp):
                out |= _kexpr_vars(ke.lhs) | _kexpr_vars(ke.rhs)
            elif isinstance(ke, KUnOp):
                out |= _kexpr_vars(ke.arg)
            elif isinstance(ke, KSelect):
                out |= _kexpr_vars(ke.cond) | _kexpr_vars(ke.true_val) | _kexpr_vars(ke.false_val)
            elif isinstance(ke, KLoadGmem):
                out |= _kexpr_vars(ke.offset_u64)
            elif isinstance(ke, KLoadSmem):
                out |= _kexpr_vars(ke.idx_expr)
                if ke.slot_expr is not None:
                    out |= _kexpr_vars(ke.slot_expr)
            elif isinstance(ke, KArrayRef):
                for ix in ke.indices:
                    out |= _kexpr_vars(ix)
            elif isinstance(ke, KFma):
                out |= _kexpr_vars(ke.a) | _kexpr_vars(ke.b) | _kexpr_vars(ke.c)
            elif isinstance(ke, KSafeIdx):
                out |= _kexpr_vars(ke.expr) | _kexpr_vars(ke.bound_expr)
            return out

        contract_dep_vars: Set[str] = set()
        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt) and len(bst.targets) == 1:
                if find_contracts_in_expr(bst.rhs) or (_free_vars_expr(bst.rhs) & contract_dep_vars):
                    contract_dep_vars.add(bst.targets[0])

        needed_v_vars: Set[str] = set()
        for ve_ke in v_el_kexprs:
            needed_v_vars |= _kexpr_vars(ve_ke)
        for _ in range(len(fold.body_stmts)):
            for bst in fold.body_stmts:
                if (
                    isinstance(bst, LetStmt) and len(bst.targets) == 1
                    and bst.targets[0] in needed_v_vars
                    and bst.targets[0] not in contract_dep_vars
                    and bst.targets[0] not in hoisted_fold_lets_p4
                ):
                    needed_v_vars |= _free_vars_expr(bst.rhs)
        v_dep_lets: List[KStmt] = []
        for bst in fold.body_stmts:
            if (
                isinstance(bst, LetStmt) and len(bst.targets) == 1
                and bst.targets[0] in needed_v_vars
                and bst.targets[0] not in skip_scalar_lets_p4
                and bst.targets[0] not in contract_dep_vars
                and bst.targets[0] not in hoisted_fold_lets_p4
            ):
                v_dep_lets.append(KDeclScalar(
                    bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp),
                    _lower_expr(bst.rhs, tp, {c_var: KVar("c_idx")}, {}, fast_math, inv_load_subst),
                ))
        if len(vec_items) == 1:
            acc_j_inner: List[KStmt] = [
                KDeclScalar("c_idx", "i32", KBinOp("+", KVar("c0"), KVar("_tj"))),
                *v_dep_lets,
                KDeclScalar("v_el", "f32", v_el_kexpr),
            ]
            if is_softmax:
                exp_tag = "fast_exp" if fast_math else "exact"
                acc_j_inner.extend([
                    KDeclScalar("sc_j", "f32", KLoadSmem("sm_score", None, KVar("_tj"))),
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
                    KBinOp("!=", KLoadSmem("sm_act", None, KVar("_tj")), KLit(0, "i32")),
                    uniformity="laneVarying",
                    then_body=acc_j_inner,
                )]
            else:
                acc_j_body = acc_j_inner
        else:
            acc_j_body = [
                KDeclScalar("c_idx", "i32", KBinOp("+", KVar("c0"), KVar("_tj"))),
                *v_dep_lets,
            ]
            for vi_k, (_, _, vact_k) in enumerate(vec_items):
                o_nm = "o_acc" if vi_k == 0 else f"o_acc_{vi_k}"
                st_upd: List[KStmt] = [KAssign(KVar(o_nm), KBinOp("+", KVar(o_nm), v_el_kexprs[vi_k]))]
                if vact_k is not None:
                    sm_act_nm = "sm_act" if vi_k == 0 else f"sm_act_{vi_k}"
                    acc_j_body.append(KIf(KBinOp("!=", KLoadSmem(sm_act_nm, None, KVar("_tj")), KLit(0, "i32")), uniformity="laneVarying", then_body=st_upd))
                else:
                    acc_j_body.extend(st_upd)

        skip_plan = extract_fold_active_interval(fold, minfo, tp, [op.var for op in outer_pars])
        if skip_plan is not None:
            rg_k = (
                _lower_expr(skip_plan.runtime_full_guard, tp, {}, {}, False)
                if skip_plan.runtime_full_guard is not None else None
            )
            seg_stmts, seg_bounds = skip_plan.lower_union_bounds_kstmts(bc, guard_k=rg_k, prefix="_c_seg")
            body.extend(seg_stmts)
        else:
            seg_bounds = [(KLit(0, "i32"), KVar(c_bound))]

        for c_start_expr, c_end_expr in seg_bounds:
            c_loop_body: List[KStmt] = [
                KDeclScalar("c_len", "i32", KSelect(
                    KBinOp("<", KBinOp("+", KVar("c0"), KLit(bc, "i32")), c_end_expr),
                    KLit(bc, "i32"), KBinOp("-", c_end_expr, KVar("c0")),
                )),
                KLoop(j_var, KVar("wid"), KVar("c_len"), KLit(warps, "i32"), score_j_body),
                KCtaBarrier(),
                KIf(KBinOp("<", KVar("d_col"), KVar(vdim)), uniformity="laneVarying", then_body=[
                    KLoop("_tj", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"), acc_j_body),
                ]),
                KCtaBarrier(),
            ]
            d0_body.append(KLoop(
                "c0", c_start_expr, c_end_expr, KLit(bc, "i32"), c_loop_body,
                fold_monoid=minfo.name, fold_chunk_size=bc,
            ))

        # Post-fold statements: vector stores inside `if (d_col < vdim)`; scalar stores (e.g. LSE)
        # emitted AFTER the `d0` loop so their 64-bit output pointers are never kept live across `c0`!
        vmap_post: Dict[str, KExpr] = {}
        vmap_post_out: Dict[str, KExpr] = {}
        if is_softmax:
            vmap_post[m_tgt] = KVar("m_acc")
            vmap_post[l_tgt] = KVar("l_acc")
            vmap_post_out[m_tgt] = KVar("_m_out")
            vmap_post_out[l_tgt] = KVar("_l_out")
        vec_subst = {
            (vt_k, ("*",)): KVar("o_acc" if vi_k == 0 else f"o_acc_{vi_k}")
            for vi_k, (vt_k, _, _) in enumerate(vec_items)
        }

        has_post_scalar_stores = any(isinstance(pst, StoreStmt) for pst in post_stmts)
        post_d_body: List[KStmt] = []
        post_scalar_block: List[KStmt] = []
        for pst in post_stmts:
            if isinstance(pst, LetStmt):
                post_d_body.append(KDeclScalar(pst.targets[0], "f32", _lower_expr(pst.rhs, tp, vmap_post, {}, fast_math)))
                if has_post_scalar_stores:
                    post_scalar_block.append(KDeclScalar(pst.targets[0], "f32", _lower_expr(pst.rhs, tp, vmap_post_out, {}, fast_math)))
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
                kidxs = [_lower_index_expr(ix, tp, vmap_post_out, {}, fast_math) for ix in pst.indices]
                post_scalar_block.append(KStoreGmem(
                    tensor=pst.target, offset_u64=_u64_offset(op.shape, kidxs),
                    val=_lower_expr(pst.rhs, tp, vmap_post_out, {}, fast_math),
                    dtype=op.dtype, is_atomic=pst.is_atomic,
                    ownership=OutputOwnership("row_leader", 1, 1, 1, 1, pst.is_atomic),
                ))

        if post_d_body:
            d0_body.append(KIf(KBinOp("<", KVar("d_col"), KVar(vdim)), uniformity="laneVarying", then_body=post_d_body))
        if has_post_scalar_stores and is_softmax:
            body.append(KDeclScalar("_m_out", "f32", KLit(-1e30, "f32")))
            body.append(KDeclScalar("_l_out", "f32", KLit(0.0, "f32")))
            d0_body.append(KIf(
                KBinOp("==", KVar("d0"), KLit(0, "i32")),
                uniformity="ctaUniform",
                then_body=[
                    KAssign(KVar("_m_out"), KVar("m_acc")),
                    KAssign(KVar("_l_out"), KVar("l_acc")),
                ],
            ))

        body.append(KLoop("d0", KLit(0, "i32"), KVar(vdim), KLit(blk, "i32"), d0_body))
        if has_post_scalar_stores:
            body.append(KIf(
                KBinOp("==", KVar("tid"), KLit(0, "i32")),
                uniformity="laneVarying", then_body=post_scalar_block,
            ))
        req_min_ctas_s = int(sched.get(f"{p0.node_id}.launch_min_ctas", 0))
        min_ctas_s = (
            (req_min_ctas_s if req_min_ctas_s > 0 else max(1, 512 // blk))
            if target == "cuda"
            else 0
        )
        launch = LaunchMeta(
            target=target, grid_expr=(grid_x_expr, "1", "1"), block_dims=(blk, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=blk, uses_atomic=uses_atomic,
            atomic_outputs=atomic_outputs, warp_size=ws,
            min_blocks_per_sm=min_ctas_s,
        )

    else:
        # CPU: OpenMP parallel over outer `par` loop(s) with stack-tiled vector accumulators
        threads = int(sched.get(f"{p0.node_id}.threads", 16))
        bc = int(sched.get(f"{fold.node_id}.tile_chunk", 64))
        d_tile = 64

        scalar_slots = []
        v_el_kexprs_cpu: List[KExpr] = [
            _split_vec_expr_at(
                ve_i, tp, KBinOp("+", KVar("d0"), KVar("dl")), {c_var: KVar("c_idx")}, scalar_slots, use_smem=False, vec_env=vec_lets_p4
            )
            for (_, ve_i, _) in vec_items
        ]
        v_el_kexpr = v_el_kexprs_cpu[0]

        row_body: List[KStmt] = []
        for pst in pre_stmts:
            if isinstance(pst, LetStmt):
                row_body.append(KDeclScalar(pst.targets[0], _infer_ml_scalar_dtype(pst.rhs, tp), _lower_expr(pst.rhs, tp, {}, {}, False)))

        d0_body = [
            KDeclScalar("d_len", "i32", KSelect(
                KBinOp("<", KBinOp("+", KVar("d0"), KLit(d_tile, "i32")), KVar(vdim)),
                KLit(d_tile, "i32"), KBinOp("-", KVar(vdim), KVar("d0")),
            )),
            *[KDeclArray("o_acc" if vi_k == 0 else f"o_acc_{vi_k}", "f32", [d_tile], init_val=KLit(0.0, "f32")) for vi_k in range(len(vec_items))],
        ]
        if is_softmax:
            d0_body.append(KDeclScalar("m_acc", "f32", KLit(-1e30, "f32")))
            d0_body.append(KDeclScalar("l_acc", "f32", KLit(0.0, "f32")))
            d0_body.append(KDeclArray("sc_score", "f32", [bc]))
        for vi_k, (_, _, vact_k) in enumerate(vec_items):
            if vact_k is not None:
                d0_body.append(KDeclArray("sc_act" if vi_k == 0 else f"sc_act_{vi_k}", "i32", [bc]))
        for sidx in range(len(scalar_slots)):
            d0_body.append(KDeclArray(f"sc_{sidx}", "f32", [bc]))

        # Score computation loop _vj = 0 .. c_len
        j_cpu = "_vj"
        sj_body: List[KStmt] = [KDeclScalar(c_var, "i32", KBinOp("+", KVar("c0"), KVar(j_cpu)))]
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
            if ci.is_sp24 or ci.has_operand_view or ci.has_sub_k or ci.has_k_gather:
                sj_body.extend(_emit_v052_scalar_contract_stmts(
                    c, ci, tp, {}, acc_c, False, loop_suffix="_p4c",
                ))
                continue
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
        for vi_k, (_, _, vact_k) in enumerate(vec_items):
            if vact_k is not None:
                act_k_cpu = _lower_expr(vact_k, tp, {}, cmap, False)
                sc_act_nm = "sc_act" if vi_k == 0 else f"sc_act_{vi_k}"
                sj_body.append(KAssign(KArrayRef(sc_act_nm, [KVar(j_cpu)]), KSelect(act_k_cpu, KLit(1, "i32"), KLit(0, "i32"))))
        if is_softmax:
            assert score_expr is not None
            sj_body.append(KAssign(KArrayRef("sc_score", [KVar(j_cpu)]), _lower_expr(score_expr, tp, {}, cmap, False)))
        for sidx, sexpr in enumerate(scalar_slots):
            sj_body.append(KAssign(KArrayRef(f"sc_{sidx}", [KVar(j_cpu)]), _lower_expr(sexpr, tp, {}, cmap, False)))

        # Vector combine over _tj = 0 .. c_len (only pure non-contract index lets referenced by v_el_cpu!)
        def _kexpr_vars_cpu(ke: Any) -> Set[str]:
            out: Set[str] = set()
            if isinstance(ke, KVar):
                out.add(ke.name)
            elif isinstance(ke, KBinOp):
                out |= _kexpr_vars_cpu(ke.lhs) | _kexpr_vars_cpu(ke.rhs)
            elif isinstance(ke, KUnOp):
                out |= _kexpr_vars_cpu(ke.arg)
            elif isinstance(ke, KSelect):
                out |= _kexpr_vars_cpu(ke.cond) | _kexpr_vars_cpu(ke.true_val) | _kexpr_vars_cpu(ke.false_val)
            elif isinstance(ke, KLoadGmem):
                out |= _kexpr_vars_cpu(ke.offset_u64)
            elif isinstance(ke, KArrayRef):
                for ix in ke.indices:
                    out |= _kexpr_vars_cpu(ix)
            elif isinstance(ke, KFma):
                out |= _kexpr_vars_cpu(ke.a) | _kexpr_vars_cpu(ke.b) | _kexpr_vars_cpu(ke.c)
            elif isinstance(ke, KSafeIdx):
                out |= _kexpr_vars_cpu(ke.expr) | _kexpr_vars_cpu(ke.bound_expr)
            return out

        contract_dep_cpu: Set[str] = set()
        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt) and len(bst.targets) == 1:
                if find_contracts_in_expr(bst.rhs) or (_free_vars_expr(bst.rhs) & contract_dep_cpu):
                    contract_dep_cpu.add(bst.targets[0])

        needed_v_vars_cpu: Set[str] = set()
        for ve_ke in v_el_kexprs_cpu:
            needed_v_vars_cpu |= _kexpr_vars_cpu(ve_ke)
        for _ in range(len(fold.body_stmts)):
            for bst in fold.body_stmts:
                if (
                    isinstance(bst, LetStmt) and len(bst.targets) == 1
                    and bst.targets[0] in needed_v_vars_cpu
                    and bst.targets[0] not in contract_dep_cpu
                ):
                    needed_v_vars_cpu |= _free_vars_expr(bst.rhs)
        v_dep_lets_cpu: List[KStmt] = []
        for bst in fold.body_stmts:
            if (
                isinstance(bst, LetStmt) and len(bst.targets) == 1
                and bst.targets[0] in needed_v_vars_cpu
                and bst.targets[0] not in skip_scalar_lets_p4
                and bst.targets[0] not in contract_dep_cpu
            ):
                v_dep_lets_cpu.append(KDeclScalar(
                    bst.targets[0], _infer_ml_scalar_dtype(bst.rhs, tp),
                    _lower_expr(bst.rhs, tp, {c_var: KVar("c_idx")}, {}, False),
                ))
        if len(vec_items) == 1:
            vj_inner: List[KStmt] = [
                KDeclScalar("c_idx", "i32", KBinOp("+", KVar("c0"), KVar("_tj"))),
                *v_dep_lets_cpu,
            ]
            if is_softmax:
                vj_inner.extend([
                    KDeclScalar("sc_j", "f32", KArrayRef("sc_score", [KVar("_tj")])),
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
                    KBinOp("!=", KArrayRef("sc_act", [KVar("_tj")]), KLit(0, "i32")),
                    uniformity="laneVarying",
                    then_body=vj_inner,
                )]
            else:
                vj_body = vj_inner
        else:
            vj_body = [
                KDeclScalar("c_idx", "i32", KBinOp("+", KVar("c0"), KVar("_tj"))),
                *v_dep_lets_cpu,
            ]
            for vi_k, (_, _, vact_k) in enumerate(vec_items):
                o_nm = "o_acc" if vi_k == 0 else f"o_acc_{vi_k}"
                dl_upd: List[KStmt] = [KLoop("dl", KLit(0, "i32"), KVar("d_len"), KLit(1, "i32"), [
                    KAssign(KArrayRef(o_nm, [KVar("dl")]), KBinOp("+", KArrayRef(o_nm, [KVar("dl")]), v_el_kexprs_cpu[vi_k])),
                ])]
                if vact_k is not None:
                    sc_act_nm = "sc_act" if vi_k == 0 else f"sc_act_{vi_k}"
                    vj_body.append(KIf(KBinOp("!=", KArrayRef(sc_act_nm, [KVar("_tj")]), KLit(0, "i32")), uniformity="laneVarying", then_body=dl_upd))
                else:
                    vj_body.extend(dl_upd)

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
                KLoop(j_cpu, KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"), sj_body),
                KLoop("_tj", KLit(0, "i32"), KVar("c_len"), KLit(1, "i32"), vj_body),
            ]
            d0_body.append(KLoop(
                "c0", c_start_cpu, c_end_cpu, KLit(bc, "i32"), c_loop_body,
                fold_monoid=minfo.name, fold_chunk_size=bc,
            ))

        vmap_post = {}
        if is_softmax:
            vmap_post[m_tgt] = KVar("m_acc")
            vmap_post[l_tgt] = KVar("l_acc")
        vec_subst = {
            (vt_k, ("*",)): KArrayRef("o_acc" if vi_k == 0 else f"o_acc_{vi_k}", [KVar("dl")])
            for vi_k, (vt_k, _, _) in enumerate(vec_items)
        }

        for pst in post_stmts:
            if isinstance(pst, LetStmt):
                d0_body.append(KDeclScalar(pst.targets[0], "f32", _lower_expr(pst.rhs, tp, vmap_post, {}, False)))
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
                kidxs = [_lower_index_expr(ix, tp, vmap_post, {}, False) for ix in pst.indices]
                d0_body.append(KIf(KBinOp("==", KVar("d0"), KLit(0, "i32")), uniformity="ctaUniform", then_body=[
                    KStoreGmem(
                        tensor=pst.target, offset_u64=_u64_offset(op.shape, kidxs),
                        val=_lower_expr(pst.rhs, tp, vmap_post, {}, False),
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
        if e.op in ("!", "isfinite", "isnan", "isinf"):
            return "bool"
        if e.op == "u32":
            return "u32"
        if e.op in ("i32", "popc", "bit_not"):
            return "i32"
        if e.op == "-" and _is_int_expr(e.arg, tp, int_vars):
            return "i32"
        return "f32"
    if isinstance(e, BitOpExpr):
        if e.op in ("bfe", "bfi", "fshl", "fshr"):
            return "u32"
        if e.op == "warp_lut":
            return "u32" if _is_int_expr(e.args[0], tp, int_vars) else "f32"
        return "i32"
    if isinstance(e, BinOp):
        if e.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"):
            return "bool"
        if e.op in ("floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr"):
            return "i32"
        if e.op in ("+", "-", "*", "max", "min") and _is_int_expr(e.lhs, tp, int_vars) and _is_int_expr(e.rhs, tp, int_vars):
            return "i32"
        return "f32"
    if isinstance(e, MaskExpr):
        if _is_int_expr(e, tp, int_vars):
            return "i32"
        return "f32"
    if isinstance(e, LetExpr):
        li = set(int_vars)
        lb = set(bool_vars)
        for st in e.stmts:
            dt = _infer_alg_scalar_dtype(st.rhs, tp, li, lb)
            if dt == "i32":
                li.add(st.targets[0])
            elif dt == "bool":
                lb.add(st.targets[0])
        return _infer_alg_scalar_dtype(e.result, tp, li, lb)
    if isinstance(e, VarRef):
        if e.name in bool_vars:
            return "bool"
        p = tp.input_map.get(e.name)
        if p is not None and not p.shape and p.dtype == "u32":
            return "u32"
        if e.name in int_vars:
            return "i32"
        return "f32"
    if isinstance(e, (IndexExpr, GatherExpr)):
        p = tp.input_map.get(e.tensor) or tp.state_map.get(e.tensor)
        if p is not None and p.dtype == "u32":
            return "u32"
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
    if isinstance(e, LetExpr):
        lenv = dict(slice_env)
        new_sts: List[LetStmt] = []
        for st in e.stmts:
            new_sts.append(LetStmt(list(st.targets), _resolve_alg_slice_aliases(st.rhs, lenv)))
            for t in st.targets:
                lenv.pop(t, None)
        return LetExpr(new_sts, _resolve_alg_slice_aliases(e.result, lenv))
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
        cur_ns: Optional[_NonScalarEnv] = None,
    ) -> List[KStmt]:
        out: List[KStmt] = []
        li = set(cur_ints)
        lb = set(cur_bools)
        ls = cur_ns.copy() if cur_ns is not None else _NonScalarEnv()
        for st in stmts:
            if isinstance(st, ForStmt):
                b_expr: KExpr = KLit(int(st.bound), "i32") if st.bound.isdigit() else KVar(st.bound)
                out.append(KLoop(
                    var=st.var, start=KLit(0, "i32"), end=b_expr, step=KLit(1, "i32"),
                    body=lower_stmts(st.body, li | {st.var}, lb, ls),
                ))
            elif isinstance(st, ParStmt):
                if target == "cpu" and _stmts_has_warp_lut(st.body) and not _has_nested_par_with_warp_lut(st.body):
                    out.extend(_lower_cpu_warp_lut_par(
                        st.var, st.bound, st.body, tp, ns=ls, write_map_override=write_map, int_vars_init=li,
                    ))
                    continue
                b_expr = KLit(int(st.bound), "i32") if st.bound.isdigit() else KVar(st.bound)
                out.append(KLoop(
                    var=st.var, start=KLit(0, "i32"), end=b_expr, step=KLit(1, "i32"),
                    body=lower_stmts(st.body, li | {st.var}, lb, ls),
                ))
            elif isinstance(st, IfStmt):
                out.append(KIf(
                    cond=_lower_expr(_resolve_nonscalar_expr(st.cond, tp, ls), tp, {}, {}, False, int_vars=li),
                    uniformity="ctaUniform",
                    then_body=lower_stmts(st.then_body, li, lb, ls),
                    else_body=lower_stmts(st.else_body, li, lb, ls),
                ))
            elif isinstance(st, WhileTileStmt):
                def _alg_wt_body(bs: List[Stmt], vm: Dict[str, KExpr], ivs_w: Set[str]) -> List[KStmt]:
                    if not vm:
                        return lower_stmts(bs, ivs_w, lb, ls)
                    # Substitute iter_var -> KVar(wt_var) via AST VarRef replacement if needed
                    b_sub: List[KStmt] = []
                    li_w = set(ivs_w)
                    lb_w = set(lb)
                    ls_w = ls.copy()
                    for bst in bs:
                        if isinstance(bst, LetStmt):
                            if _bind_nonscalar_let(bst.targets[0], bst.rhs, tp, ls_w):
                                continue
                            rhs_r = _resolve_nonscalar_expr(bst.rhs, tp, ls_w)
                            dt_w = _infer_alg_scalar_dtype(rhs_r, tp, li_w, lb_w)
                            kr_w = (
                                _lower_int_expr(rhs_r, tp, vm, {}, False, int_vars=li_w)
                                if dt_w in ("i32", "u32")
                                else _lower_expr(rhs_r, tp, vm, {}, False, int_vars=li_w)
                            )
                            b_sub.append(KDeclScalar(bst.targets[0], dt_w, kr_w))
                            if dt_w in ("i32", "u32"):
                                li_w.add(bst.targets[0])
                            elif dt_w == "bool":
                                lb_w.add(bst.targets[0])
                        elif isinstance(bst, StoreStmt):
                            wp = write_map[bst.target]
                            kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, ls_w), tp, vm, {}, False, int_vars=li_w) for ix in bst.indices]
                            if bst.is_atomic and bst.target in tp.output_map:
                                atomic_outs.add(bst.target)
                            srhs = _resolve_nonscalar_expr(bst.rhs, tp, ls_w)
                            sval = (
                                _lower_int_expr(srhs, tp, vm, {}, False, int_vars=li_w)
                                if wp.dtype in ("i32", "u32") and (_is_int_expr(srhs, tp, li_w) or _exact_i32_lit(srhs) is not None)
                                else _lower_expr(srhs, tp, vm, {}, False, int_vars=li_w)
                            )
                            b_sub.append(KStoreGmem(
                                tensor=bst.target, offset_u64=_u64_offset(wp.shape, kidxs),
                                val=sval, dtype=wp.dtype, is_atomic=bst.is_atomic,
                                ownership=OutputOwnership("row_leader", 1, 1, 1, 1, bst.is_atomic),
                            ))
                        elif isinstance(bst, IfStmt):
                            b_sub.append(KIf(
                                cond=_lower_expr(_resolve_nonscalar_expr(bst.cond, tp, ls_w), tp, vm, {}, False, int_vars=li_w),
                                uniformity="ctaUniform",
                                then_body=_alg_wt_body(bst.then_body, vm, li_w),
                                else_body=_alg_wt_body(bst.else_body, vm, li_w),
                            ))
                        elif isinstance(bst, WhileTileStmt):
                            b_sub.extend(_lower_while_tile_kstmts(
                                bst, tp, dict(vm), li_w,
                                lambda ex, v_m, i_v: _lower_expr(_resolve_nonscalar_expr(ex, tp, ls_w), tp, v_m, {}, False, int_vars=i_v),
                                lambda ex, v_m, i_v: _lower_int_expr(_resolve_nonscalar_expr(ex, tp, ls_w), tp, v_m, {}, False, int_vars=i_v),
                                _alg_wt_body,
                            ))
                        else:
                            b_sub.extend(lower_stmts([bst], li_w, lb_w, ls_w))
                    return b_sub
                out.extend(_lower_while_tile_kstmts(
                    st, tp, {}, li,
                    lambda ex, v_m, i_v: _lower_expr(_resolve_nonscalar_expr(ex, tp, ls), tp, v_m, {}, False, int_vars=i_v),
                    lambda ex, v_m, i_v: _lower_int_expr(_resolve_nonscalar_expr(ex, tp, ls), tp, v_m, {}, False, int_vars=i_v),
                    _alg_wt_body,
                ))
            elif isinstance(st, LetStmt):
                if isinstance(st.rhs, TileFoldExpr):
                    f = st.rhs
                    minfo = tp.monoids[f.node_id]
                    svars = [KVar(t) for t in st.targets]
                    for i_t, t in enumerate(st.targets):
                        st_dt = "i32" if (i_t < len(minfo.state_types) and minfo.state_types[i_t] == "i32") else "f32"
                        out.append(KDeclScalar(t, st_dt))
                        if st_dt == "i32":
                            li.add(t)
                    out.append(KMonoidInit(minfo, svars))
                    fb = lower_stmts(f.body_stmts, li | {f.var}, lb, ls)
                    comp_exprs = _monoid_component_inputs(f.result, minfo)
                    src_vars: List[KExpr] = []
                    for comp, ce in zip(minfo.components, comp_exprs):
                        kv = _lower_expr(_resolve_nonscalar_expr(ce, tp, ls), tp, {}, {}, False, int_vars=li | {f.var})
                        src_vars.extend(_monoid_comp_src_kexprs(comp, kv, KVar(f.var)))
                    fb.append(KMonoidCombine(minfo, svars, src_vars, fast_math=False))
                    out.append(KLoop(
                        var=f.var, start=KLit(0, "i32"), end=KVar(f.bound), step=KLit(1, "i32"),
                        body=fb, fold_monoid=minfo.name, fold_chunk_size=1,
                    ))
                elif _bind_nonscalar_let(st.targets[0], st.rhs, tp, ls):
                    continue
                else:
                    rhs_res = _resolve_nonscalar_expr(st.rhs, tp, ls)
                    dt = _infer_alg_scalar_dtype(rhs_res, tp, li, lb)
                    k_rhs = _lower_expr(rhs_res, tp, {}, {}, False, int_vars=li)
                    out.append(KDeclScalar(st.targets[0], dt, k_rhs))
                    if dt == "i32":
                        li.add(st.targets[0])
                    elif dt == "bool":
                        lb.add(st.targets[0])
            elif isinstance(st, StoreStmt):
                wp = write_map[st.target]
                kidxs = [_lower_index_expr(_resolve_nonscalar_expr(ix, tp, ls), tp, {}, {}, False, int_vars=li) for ix in st.indices]
                if st.is_atomic and st.target in tp.output_map:
                    atomic_outs.add(st.target)
                srhs = _resolve_nonscalar_expr(st.rhs, tp, ls)
                sval = (
                    _lower_int_expr(srhs, tp, {}, {}, False, int_vars=li)
                    if wp.dtype in ("i32", "u32") and (_is_int_expr(srhs, tp, li) or _exact_i32_lit(srhs) is not None)
                    else _lower_expr(srhs, tp, {}, {}, False, int_vars=li)
                )
                out.append(KStoreGmem(
                    tensor=st.target,
                    offset_u64=_u64_offset(wp.shape, kidxs),
                    val=sval,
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


# ============================================================================
# Pattern 6: First-Class Bounded Associative Prefix Scan (`tile_scan`)
# ============================================================================

_EXACT_IEEE_ASSOC_MONOID_COMPS = {"Max", "Min"}
_SUPPORTED_SCAN_MONOID_COMPS = {"Sum", "Prod", "Max", "Min", "LinearRecurrence", "GRNDecay"}


def _lower_tile_scan(
    tp: TypedProgram,
    outer_pars: List[ParStmt],
    inner_body: List[Stmt],
    scan_let: LetStmt,
    target: str,
    sched: Dict[str, Any],
    q_vec: List[int],
    hw_info: Optional[Any] = None,
) -> KernelModule:
    """Lower Pattern 6 (`tile_scan` / `scan_fold`) to CPU OpenMP, CUDA, or ROCm `KTileScan`.

    Enforces proven associativity or explicitly permitted numerical reassociation (`math_mode="fast"`)
    before applying parallel tree strategies (`kogge_stone`, `blelloch`), and preserves exact
    left-to-right noncommutative operand order `(left) o (right)`.
    """
    prog = tp.program
    sf = scan_let.rhs
    assert isinstance(sf, ScanFoldExpr)
    minfo = tp.monoids[sf.node_id]

    for comp in minfo.components:
        if comp not in _SUPPORTED_SCAN_MONOID_COMPS:
            raise BeanCompileError(f"tile_scan lowering unsupported monoid component {comp!r}")

    strategy = str(sched.get(f"{sf.node_id}.scan_strategy", "sequential"))
    if strategy not in ("sequential", "kogge_stone", "blelloch"):
        raise BeanCompileError(f"Unsupported tile_scan strategy {strategy!r}")
    math_mode = str(sched.get(f"{sf.node_id}.math_mode", "ieee"))
    fast_math = (math_mode == "fast")

    # Enforce proven associativity or explicitly permitted numerical reassociation for parallel scans
    is_ieee_exact_assoc = all(c in _EXACT_IEEE_ASSOC_MONOID_COMPS for c in minfo.components)
    if strategy in ("kogge_stone", "blelloch") and not is_ieee_exact_assoc and not fast_math:
        raise BeanCompileError(
            f"Parallel tile_scan strategy {strategy!r} on floating-point monoid {minfo.name!r} "
            f"requires explicitly permitted reassociation (math_mode='fast') or exact-associative monoid"
        )

    pre_stmts: List[Stmt] = []
    post_stmts: List[Stmt] = []
    seen = False
    for st in inner_body:
        if st is scan_let:
            seen = True
            continue
        (post_stmts if seen else pre_stmts).append(st)

    int_vars = _collect_prog_int_vars(tp) | {p.var for p in outer_pars} | {sf.var}
    target_names = list(scan_let.targets)
    target_set = set(target_names)

    # Lower pre-scan scalar let bindings
    pre_kstmts: List[KStmt] = []
    for st in pre_stmts:
        if not isinstance(st, LetStmt) or len(st.targets) != 1:
            raise BeanCompileError("tile_scan pre-statements must be single-target let bindings")
        dt = _infer_ml_scalar_dtype(st.rhs, tp, int_vars)
        pre_kstmts.append(KDeclScalar(st.targets[0], dt, _lower_expr(st.rhs, tp, {}, {}, fast_math, int_vars=int_vars)))
        if dt == "i32":
            int_vars.add(st.targets[0])

    # Lower scan body statements and monoid input expressions
    body_int_vars = set(int_vars)
    body_kstmts: List[KStmt] = []
    for bst in sf.body_stmts:
        if not isinstance(bst, LetStmt) or len(bst.targets) != 1:
            raise BeanCompileError("tile_scan body must contain single-target let bindings")
        dt = _infer_ml_scalar_dtype(bst.rhs, tp, body_int_vars)
        body_kstmts.append(KDeclScalar(bst.targets[0], dt, _lower_expr(bst.rhs, tp, {}, {}, fast_math, int_vars=body_int_vars)))
        if dt == "i32":
            body_int_vars.add(bst.targets[0])

    raw_res = sf.result.elems if isinstance(sf.result, TupleExpr) else [sf.result]
    if len(raw_res) != minfo.input_arity:
        raise BeanCompileError(f"tile_scan({minfo.name}) input arity mismatch: expected {minfo.input_arity}, got {len(raw_res)}")
    input_kexprs = [_lower_expr(rx, tp, {}, {}, fast_math, int_vars=body_int_vars) for rx in raw_res]
    reset_kexpr = (
        _lower_expr(sf.reset_cond, tp, {}, {}, fast_math, int_vars=body_int_vars)
        if sf.reset_cond is not None
        else None
    )

    # Determine whether post_stmts is a per-element `par ep_var in 0..bound` accessing only `tgt[ep_var]`
    def _expr_uses_scan_targets_only_at(e: Expr, allowed_var: str) -> bool:
        if isinstance(e, IndexExpr):
            if e.tensor in target_set:
                return len(e.indices) == 1 and isinstance(e.indices[0], VarRef) and e.indices[0].name == allowed_var
            return all(ix is None or _expr_uses_scan_targets_only_at(ix, allowed_var) for ix in e.indices)
        if isinstance(e, VarRef):
            return e.name not in target_set
        if isinstance(e, UnaryOp):
            return _expr_uses_scan_targets_only_at(e.arg, allowed_var)
        if isinstance(e, BinOp):
            return _expr_uses_scan_targets_only_at(e.lhs, allowed_var) and _expr_uses_scan_targets_only_at(e.rhs, allowed_var)
        if isinstance(e, MaskExpr):
            return (
                _expr_uses_scan_targets_only_at(e.cond, allowed_var)
                and _expr_uses_scan_targets_only_at(e.true_val, allowed_var)
                and _expr_uses_scan_targets_only_at(e.false_val, allowed_var)
            )
        if isinstance(e, ClampExpr):
            return (
                _expr_uses_scan_targets_only_at(e.expr, allowed_var)
                and _expr_uses_scan_targets_only_at(e.lo, allowed_var)
                and _expr_uses_scan_targets_only_at(e.hi, allowed_var)
            )
        if isinstance(e, SafeIdxExpr):
            return _expr_uses_scan_targets_only_at(e.expr, allowed_var)
        if isinstance(e, GatherExpr):
            return all(_expr_uses_scan_targets_only_at(ix, allowed_var) for ix in e.indices)
        if isinstance(e, LetExpr):
            return all(
                isinstance(s, LetStmt) and _expr_uses_scan_targets_only_at(s.rhs, allowed_var) for s in e.stmts
            ) and _expr_uses_scan_targets_only_at(e.result, allowed_var)
        return True

    def _stmts_use_scan_targets_only_at(stmts_in: List[Stmt], allowed_var: str) -> bool:
        for st in stmts_in:
            if isinstance(st, LetStmt):
                if not _expr_uses_scan_targets_only_at(st.rhs, allowed_var):
                    return False
            elif isinstance(st, StoreStmt):
                if not _expr_uses_scan_targets_only_at(st.rhs, allowed_var):
                    return False
                if not all(_expr_uses_scan_targets_only_at(ix, allowed_var) for ix in st.indices):
                    return False
            elif isinstance(st, IfStmt):
                if not _expr_uses_scan_targets_only_at(st.cond, allowed_var):
                    return False
                if not (_stmts_use_scan_targets_only_at(st.then_body, allowed_var) and _stmts_use_scan_targets_only_at(st.else_body, allowed_var)):
                    return False
            elif isinstance(st, ParStmt):
                if not _stmts_use_scan_targets_only_at(st.body, allowed_var):
                    return False
            else:
                return False
        return True

    epilogue_mode = "full_buffer"
    epilogue_var: Optional[str] = None
    ep_ast_stmts: List[Stmt] = post_stmts
    if (
        len(post_stmts) == 1
        and isinstance(post_stmts[0], ParStmt)
        and post_stmts[0].bound == sf.bound
        and _stmts_use_scan_targets_only_at(post_stmts[0].body, post_stmts[0].var)
    ):
        epilogue_mode = "per_elem"
        epilogue_var = post_stmts[0].var
        ep_ast_stmts = post_stmts[0].body

    atomic_outs: Set[str] = set()
    vec_env: Dict[str, KExpr] = {}

    def _lower_scan_ep_expr(e: Expr, ivs: Set[str]) -> KExpr:
        if isinstance(e, IndexExpr) and e.tensor in target_set:
            assert len(e.indices) == 1 and e.indices[0] is not None
            if epilogue_mode == "per_elem":
                return KVar(f"__sc_val_{e.tensor}")
            return KArrayRef(e.tensor, [_lower_scan_ep_expr(e.indices[0], ivs)])
        if isinstance(e, UnaryOp):
            return KUnOp(e.op, _lower_scan_ep_expr(e.arg, ivs))
        if isinstance(e, BinOp):
            return KBinOp(e.op, _lower_scan_ep_expr(e.lhs, ivs), _lower_scan_ep_expr(e.rhs, ivs))
        if isinstance(e, MaskExpr):
            return KSelect(
                _lower_scan_ep_expr(e.cond, ivs),
                _lower_scan_ep_expr(e.true_val, ivs),
                _lower_scan_ep_expr(e.false_val, ivs),
            )
        if isinstance(e, ClampExpr):
            return KBinOp(
                "min",
                KBinOp("max", _lower_scan_ep_expr(e.expr, ivs), _lower_scan_ep_expr(e.lo, ivs)),
                _lower_scan_ep_expr(e.hi, ivs),
            )
        if isinstance(e, SafeIdxExpr):
            return KSafeIdx(e.op, _lower_scan_ep_expr(e.expr, ivs), KVar(e.bound_dim))
        if isinstance(e, GatherExpr):
            gp = tp.input_map[e.tensor]
            kix = [_lower_scan_ep_expr(ix, ivs) for ix in e.indices]
            return KLoadGmem(e.tensor, _u64_offset(gp.shape, kix), dtype=gp.dtype)
        if isinstance(e, IndexExpr) and e.tensor in tp.input_map:
            ip = tp.input_map[e.tensor]
            kix = [_lower_scan_ep_expr(ix, ivs) for ix in e.indices if ix is not None]
            return KLoadGmem(e.tensor, _u64_offset(ip.shape, kix), dtype=ip.dtype)
        return _lower_expr(e, tp, {}, vec_env, fast_math, int_vars=ivs)

    def _lower_scan_ep_stmts(stmts_in: List[Stmt], ivs: Set[str]) -> List[KStmt]:
        out_k: List[KStmt] = []
        li = set(ivs)
        for st in stmts_in:
            if isinstance(st, LetStmt) and len(st.targets) == 1:
                dt = _infer_ml_scalar_dtype(st.rhs, tp, li)
                out_k.append(KDeclScalar(st.targets[0], dt, _lower_scan_ep_expr(st.rhs, li)))
                if dt == "i32":
                    li.add(st.targets[0])
            elif isinstance(st, StoreStmt):
                op = tp.output_map[st.target]
                kix = [_lower_scan_ep_expr(ix, li) for ix in st.indices]
                if st.is_atomic:
                    atomic_outs.add(st.target)
                out_k.append(KStoreGmem(
                    tensor=st.target,
                    offset_u64=_u64_offset(op.shape, kix),
                    val=_lower_scan_ep_expr(st.rhs, li),
                    dtype=op.dtype,
                    is_atomic=st.is_atomic,
                ))
            elif isinstance(st, IfStmt):
                out_k.append(KIf(
                    _lower_scan_ep_expr(st.cond, li), "laneVarying",
                    _lower_scan_ep_stmts(st.then_body, li),
                    _lower_scan_ep_stmts(st.else_body, li),
                ))
            elif isinstance(st, ParStmt):
                out_k.append(KLoop(
                    var=st.var, start=KLit(0, "i32"), end=KVar(st.bound), step=KLit(1, "i32"),
                    body=_lower_scan_ep_stmts(st.body, li | {st.var}),
                ))
            else:
                raise BeanCompileError(f"Unsupported stmt inside tile_scan epilogue: {type(st).__name__}")
        return out_k

    ep_ivs = set(int_vars) | ({epilogue_var} if epilogue_var else set())
    epilogue_kstmts = _lower_scan_ep_stmts(ep_ast_stmts, ep_ivs)

    threads_per_cta = int(sched.get(f"{sf.node_id}.threads_per_cta", 256)) if target in ("cuda", "rocm") else 1
    tile_scan_stmt = KTileScan(
        scan_var=sf.var,
        bound_dim=sf.bound,
        monoid=minfo,
        inclusive=sf.inclusive,
        reverse=sf.reverse,
        strategy=strategy,
        fast_math=fast_math,
        reset_expr=reset_kexpr,
        body_stmts=body_kstmts,
        input_exprs=input_kexprs,
        target_names=target_names,
        epilogue_mode=epilogue_mode,
        epilogue_var=epilogue_var,
        epilogue_stmts=epilogue_kstmts,
        threads_per_cta=threads_per_cta,
    )

    if target == "cpu":
        omp_threads = int(sched.get(f"{outer_pars[0].node_id}.threads", sched.get(f"{sf.node_id}.threads", 8))) if outer_pars else 1
        cur_body: List[KStmt] = pre_kstmts + [tile_scan_stmt]
        for idx_p in range(len(outer_pars) - 1, -1, -1):
            op = outer_pars[idx_p]
            cur_body = [KLoop(
                var=op.var, start=KLit(0, "i32"), end=KVar(op.bound), step=KLit(1, "i32"),
                body=cur_body, is_omp=(idx_p == 0), omp_threads=omp_threads,
            )]
        launch = LaunchMeta(
            target="cpu", grid_expr=("1", "1", "1"), block_dims=(1, 1, 1),
            dynamic_smem_bytes=0, threads_per_cta=1,
            uses_atomic=len(atomic_outs) > 0, atomic_outputs=sorted(atomic_outs),
        )
        return KernelModule(
            name=prog.name, target="cpu", program=prog,
            params=prog.all_params(), dim_args=tp.dims, launch=launch,
            body=cur_body, sched_dict=sched, q_vec=list(q_vec),
            output_ast_exprs=_collect_output_ast_exprs(tp),
        )

    # CUDA / ROCm: 1 CTA per outer coordinate (or 1 CTA if 0 outer pars)
    wave_size = int(sched.get(f"{outer_pars[0].node_id}.wave_size", sched.get(f"{sf.node_id}.wave_size", 64 if target == "rocm" else 32))) if outer_pars else (64 if target == "rocm" else 32)
    gpu_body: List[KStmt] = []
    if outer_pars:
        grid_x = " * ".join(p.bound for p in outer_pars)
        gpu_body.append(KDeclScalar("__row_id", "i32", KVar("blockIdx.x")))
        rem_expr: KExpr = KVar("__row_id")
        for idx_p in range(len(outer_pars) - 1, -1, -1):
            op = outer_pars[idx_p]
            if idx_p == 0:
                gpu_body.append(KDeclScalar(op.var, "i32", rem_expr))
            else:
                gpu_body.append(KDeclScalar(op.var, "i32", KBinOp("%", rem_expr, KVar(op.bound))))
                rem_expr = KBinOp("/", rem_expr, KVar(op.bound))
    else:
        grid_x = "1"
    gpu_body.extend(pre_kstmts)
    gpu_body.append(tile_scan_stmt)

    launch = LaunchMeta(
        target=target,
        grid_expr=(grid_x, "1", "1"),
        block_dims=(threads_per_cta, 1, 1),
        dynamic_smem_bytes=0,
        threads_per_cta=threads_per_cta,
        uses_atomic=len(atomic_outs) > 0,
        atomic_outputs=sorted(atomic_outs),
        warp_size=wave_size,
    )
    return KernelModule(
        name=prog.name, target=target, program=prog,
        params=prog.all_params(), dim_args=tp.dims, launch=launch,
        body=gpu_body, sched_dict=sched, q_vec=list(q_vec),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )
