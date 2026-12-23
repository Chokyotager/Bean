"""JAX Pallas (CPU Interpret / GPU Triton / Mosaic TPU) Compilation Backend for Bean.

Consumes Bean's shared structural `TileProgramIR` (`bean_tile_ir.classify_tile_program`)
with ZERO duplicate AST classification logic and ZERO operator-name hardcoding.

Design invariants:
  - Pure Python stdlib core: ZERO top-level third-party imports (`jax` / `numpy` are
    ONLY imported lazily inside `compile_pallas_callable`). Both `emit_pallas_module`
    and `verify_pallas_strict` run in pure Python stdlib.
  - Supports all 5 `TileClassKind`s plus P0/P1 structural descriptors:
      1. `elementwise`: 1D / N-D tiled `pl.pallas_call` with exact shape handling.
      2. `row_block`: 1+ outer `par` loops, scalar `tile_fold`s (`Sum`, `Prod`, `Max`,
         `Min`, `OnlineLSE`, `Welford`, `ArgMin`, `ArgMax`, `Entropy`, `Product`),
         inner `par` loops, safe indexing, `mask`, `absent`, FP8/i8 quant ops.
      3. `gemm`: 2D & batched `NN`/`NT`/`TN`/`TT`, single & shared-A dual-contract
         fusion, `P1-5` `GatherDescriptor` bounded gather & predicated scatter-write,
         `P1-5` `RaggedSegmentDescriptor` CSR segment contractions.
      4. `streaming_contract_fold`: single & shared-A dual-contract folds + post-fold
         `ParStmt` + `P1-7` `EpilogueQuantDescriptor` (per-row & `1x128` online `amax`,
         scale, saturating FP8 `f8e4m3`/`f8e5m2` requantisation, optional aux taps).
      5. `attention`: `OnlineSoftmax(D)` FlashAttention via `lax.fori_loop` over KV
         tiles, `P1-6` `BlockMaskScheduleDescriptor` two-phase interior/boundary
         execution (causal, sliding-window, prefix-LM, sink+window, doc-ID, per-Q-block
         bounds, 2D block-mask bitmap), and all-masked row zero-NaN guard.
  - Pure-Ref Pallas kernels targeting `interpret`, `gpu_triton`, and `mosaic_tpu`
    (with `pltpu.CompilerParams(dimension_semantics=...)` and `tpu_align_8x128` host
    padding/unpadding).
  - Structural AST verifier `verify_pallas_strict` (`cert_tier = "structural_dsl_v1"`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    AbsentExpr,
    BeanCompileError,
    BinOp,
    BitOpExpr,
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
    OracleCallExpr,
    OuterExpr,
    Param,
    ParStmt,
    PopOpExpr,
    RandExpr,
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
    WhileTileStmt,
)
from bean_sched_ir import ScheduleIR
from bean_tile_ir import (
    BlockMaskScheduleDescriptor,
    ContractOperandLayout,
    EpilogueQuantDescriptor,
    GatherDescriptor,
    RaggedSegmentDescriptor,
    TileProgramIR,
    classify_tile_program,
    find_contracts_in_expr,
    find_contracts_in_stmt,
    normalize_assumption_clause,
    schedule_ir_to_tile_config,
    unwrap_perfect_pars,
)
from bean_typecheck import FLOAT_DTYPES, MonoidInfo, TypedProgram, parse_monoid_info


PallasBackend = Literal["interpret", "gpu_triton", "mosaic_tpu"]
_VALID_BACKENDS = ("interpret", "gpu_triton", "mosaic_tpu")
_JAX_INSTALL_HINT = "Install jax>=0.4.35: pip install 'bean-lang[pallas]'"


# ============================================================================
# 1. Pallas Schedule & Structural Verification Report Dataclasses
# ============================================================================

@dataclass(frozen=True)
class PallasSchedule:
    """Explicit schedule knobs for Bean's JAX Pallas backend."""

    block_m: int = 64
    block_n: int = 64
    block_k: int = 32
    block_size: int = 128
    backend: PallasBackend = "interpret"
    tpu_align_8x128: bool = True
    dual_contract_fuse: int = 1
    subwarp_threads: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "block_m": int(self.block_m),
            "block_n": int(self.block_n),
            "block_k": int(self.block_k),
            "block_size": int(self.block_size),
            "backend": str(self.backend),
            "tpu_align_8x128": bool(self.tpu_align_8x128),
            "dual_contract_fuse": int(self.dual_contract_fuse),
            "subwarp_threads": int(self.subwarp_threads),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PallasSchedule":
        def _get(name: str, default: Any) -> Any:
            if name in d:
                return d[name]
            for k, v in d.items():
                if "." in k and k.rsplit(".", 1)[1] == name:
                    return v
            return default

        backend_val = str(_get("backend", "interpret"))
        if backend_val not in _VALID_BACKENDS:
            raise BeanCompileError(
                f"Unsupported Pallas backend {backend_val!r} (expected one of {_VALID_BACKENDS})"
            )
        return cls(
            block_m=max(1, int(_get("block_m", 64))),
            block_n=max(1, int(_get("block_n", 64))),
            block_k=max(1, int(_get("block_k", 32))),
            block_size=max(1, int(_get("block_size", 128))),
            backend=backend_val,  # type: ignore[arg-type]
            tpu_align_8x128=bool(_get("tpu_align_8x128", True)),
            dual_contract_fuse=int(_get("dual_contract_fuse", 1)),
            subwarp_threads=int(_get("subwarp_threads", 0)),
        )

    @classmethod
    def from_schedule_ir(
        cls,
        sched_ir: ScheduleIR,
        tile_ir: TileProgramIR,
        *,
        backend: str = "interpret",
        tpu_align_8x128: bool = True,
    ) -> "PallasSchedule":
        if backend not in _VALID_BACKENDS:
            raise BeanCompileError(
                f"Unsupported Pallas backend {backend!r} (expected one of {_VALID_BACKENDS})"
            )
        cfg = schedule_ir_to_tile_config(sched_ir, tile_ir)
        return cls(
            block_m=max(1, int(cfg.get("block_m", 64))),
            block_n=max(1, int(cfg.get("block_n", 64))),
            block_k=max(1, int(cfg.get("block_k", 32))),
            block_size=max(1, int(cfg.get("block_size", 128))),
            backend=backend,  # type: ignore[arg-type]
            tpu_align_8x128=bool(tpu_align_8x128),
            dual_contract_fuse=int(cfg.get("dual_contract_fuse", 0)),
            subwarp_threads=int(cfg.get("subwarp_threads", 0)),
        )


@dataclass(frozen=True)
class PallasVerificationReport:
    """Result of `verify_pallas_strict(tile_ir, pallas_src)`."""

    passed: bool
    cert_tier: str
    grid_arity: int
    block_specs_checked: int
    float32_accum_verified: bool
    errors: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()


# ============================================================================
# 2. Pure-Stdlib AST / Expression Analysis Helpers
# ============================================================================

_BEAN_TO_JNP_STR: Dict[str, str] = {
    "f32": "jnp.float32",
    "f16": "jnp.float16",
    "bf16": "jnp.bfloat16",
    "f8e4m3": "jnp.float8_e4m3fn",
    "f8e5m2": "jnp.float8_e5m2",
    "i8": "jnp.int8",
    "u8": "jnp.uint8",
    "i4x2": "jnp.uint8",
    "f4e2m1x2": "jnp.uint8",
    "i32": "jnp.int32",
    "u32": "jnp.uint32",
}


def _store_src_dtype_str(bean_dtype: str) -> str:
    if bean_dtype == "u32":
        return "jnp.uint32"
    if bean_dtype == "i32":
        return "jnp.int32"
    return "jnp.float32"


def _store_zero_lit(bean_dtype: str) -> str:
    if bean_dtype == "u32":
        return "jnp.uint32(0)"
    if bean_dtype == "i32":
        return "jnp.int32(0)"
    return "jnp.float32(0.0)"


def _program_uses_warp_lut(tp: TypedProgram) -> bool:
    def _e_has(e: Optional[Expr]) -> bool:
        if e is None:
            return False
        if isinstance(e, BitOpExpr):
            return e.op == "warp_lut" or any(_e_has(a) for a in e.args)
        if isinstance(e, UnaryOp):
            return _e_has(e.arg)
        if isinstance(e, BinOp):
            return _e_has(e.lhs) or _e_has(e.rhs)
        if isinstance(e, MaskExpr):
            return _e_has(e.cond) or _e_has(e.true_val) or _e_has(e.false_val)
        if isinstance(e, ClampExpr):
            return _e_has(e.expr) or _e_has(e.lo) or _e_has(e.hi)
        if isinstance(e, TupleExpr):
            return any(_e_has(el) for el in e.elems)
        if isinstance(e, LetExpr):
            return any(_e_has(st.rhs) for st in e.stmts) or _e_has(e.result)
        if isinstance(e, TileFoldExpr):
            return any(_s_has(s) for s in e.body_stmts) or _e_has(e.result)
        return False

    def _s_has(st: Stmt) -> bool:
        if isinstance(st, ParStmt):
            return any(_s_has(s) for s in st.body)
        if isinstance(st, WhileTileStmt):
            return (
                _e_has(st.cond)
                or any(_e_has(ie) for _, ie in (getattr(st, "carry_inits", ()) or ()))
                or any(_e_has(ue) for _, ue in (getattr(st, "carry_updates", ()) or ()))
                or any(_s_has(s) for s in st.body)
            )
        if isinstance(st, IfStmt):
            return _e_has(st.cond) or any(_s_has(s) for s in st.then_body) or any(_s_has(s) for s in st.else_body)
        if isinstance(st, (LetStmt, StoreStmt)):
            return _e_has(st.rhs)
        return False

    return any(_s_has(s) for s in tp.program.body)


def _collect_free_vars(e: Optional[Expr]) -> Set[str]:
    out: Set[str] = set()
    if e is None:
        return out
    if isinstance(e, VarRef):
        out.add(e.name)
    elif isinstance(e, IndexExpr):
        out.add(e.tensor)
        for ix in e.indices:
            if ix is not None:
                out.update(_collect_free_vars(ix))
    elif isinstance(e, GatherExpr):
        out.add(e.tensor)
        for ix in e.indices:
            out.update(_collect_free_vars(ix))
    elif isinstance(e, UnaryOp):
        out.update(_collect_free_vars(e.arg))
    elif isinstance(e, BitOpExpr):
        for a in e.args:
            out.update(_collect_free_vars(a))
    elif isinstance(e, BinOp):
        out.update(_collect_free_vars(e.lhs))
        out.update(_collect_free_vars(e.rhs))
    elif isinstance(e, MaskExpr):
        out.update(_collect_free_vars(e.cond))
        out.update(_collect_free_vars(e.true_val))
        out.update(_collect_free_vars(e.false_val))
    elif isinstance(e, ClampExpr):
        out.update(_collect_free_vars(e.expr))
        out.update(_collect_free_vars(e.lo))
        out.update(_collect_free_vars(e.hi))
    elif isinstance(e, SafeIdxExpr):
        out.update(_collect_free_vars(e.expr))
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            out.update(_collect_free_vars(el))
    elif isinstance(e, ContractExpr):
        out.update(_collect_free_vars(e.lhs))
        out.update(_collect_free_vars(e.rhs))
    elif isinstance(e, LetExpr):
        bound: Set[str] = set()
        for st in e.stmts:
            out.update(_collect_free_vars(st.rhs) - bound)
            bound.update(st.targets)
        out.update(_collect_free_vars(e.result) - bound)
    return out


def _collect_index_exprs_in_expr(e: Optional[Expr], out: List[IndexExpr]) -> None:
    if e is None:
        return
    if isinstance(e, IndexExpr):
        out.append(e)
        for ix in e.indices:
            if ix is not None:
                _collect_index_exprs_in_expr(ix, out)
    elif isinstance(e, GatherExpr):
        out.append(IndexExpr(e.tensor, list(e.indices)))
        for ix in e.indices:
            _collect_index_exprs_in_expr(ix, out)
    elif isinstance(e, UnaryOp):
        _collect_index_exprs_in_expr(e.arg, out)
    elif isinstance(e, BitOpExpr):
        for a in e.args:
            _collect_index_exprs_in_expr(a, out)
    elif isinstance(e, BinOp):
        _collect_index_exprs_in_expr(e.lhs, out)
        _collect_index_exprs_in_expr(e.rhs, out)
    elif isinstance(e, MaskExpr):
        _collect_index_exprs_in_expr(e.cond, out)
        _collect_index_exprs_in_expr(e.true_val, out)
        _collect_index_exprs_in_expr(e.false_val, out)
    elif isinstance(e, ClampExpr):
        _collect_index_exprs_in_expr(e.expr, out)
        _collect_index_exprs_in_expr(e.lo, out)
        _collect_index_exprs_in_expr(e.hi, out)
    elif isinstance(e, SafeIdxExpr):
        _collect_index_exprs_in_expr(e.expr, out)
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            _collect_index_exprs_in_expr(el, out)
    elif isinstance(e, ContractExpr):
        _collect_index_exprs_in_expr(e.lhs, out)
        _collect_index_exprs_in_expr(e.rhs, out)
    elif isinstance(e, LetExpr):
        for st in e.stmts:
            _collect_index_exprs_in_expr(st.rhs, out)
        _collect_index_exprs_in_expr(e.result, out)
    elif isinstance(e, TileFoldExpr):
        for st in e.body_stmts:
            _collect_index_exprs_in_stmt(st, out)
        _collect_index_exprs_in_expr(e.result, out)


def _collect_index_exprs_in_stmt(st: Stmt, out: List[IndexExpr]) -> None:
    if isinstance(st, ParStmt):
        for s in st.body:
            _collect_index_exprs_in_stmt(s, out)
    elif isinstance(st, WhileTileStmt):
        _collect_index_exprs_in_expr(st.cond, out)
        for _cn, ie in (getattr(st, "carry_inits", ()) or ()):
            _collect_index_exprs_in_expr(ie, out)
        for s in st.body:
            _collect_index_exprs_in_stmt(s, out)
        for _cn, ue in (getattr(st, "carry_updates", ()) or ()):
            _collect_index_exprs_in_expr(ue, out)
    elif isinstance(st, IfStmt):
        _collect_index_exprs_in_expr(st.cond, out)
        for s in st.then_body:
            _collect_index_exprs_in_stmt(s, out)
        for s in st.else_body:
            _collect_index_exprs_in_stmt(s, out)
    elif isinstance(st, LetStmt):
        _collect_index_exprs_in_expr(st.rhs, out)
    elif isinstance(st, StoreStmt):
        for ix in st.indices:
            _collect_index_exprs_in_expr(ix, out)
        _collect_index_exprs_in_expr(st.rhs, out)


def _find_index_exprs_for_tensor(e: Optional[Expr], tensor_name: str) -> List[IndexExpr]:
    all_ix: List[IndexExpr] = []
    _collect_index_exprs_in_expr(e, all_ix)
    return [ix for ix in all_ix if ix.tensor == tensor_name]


def _unwrap_absent_in_fold(e: Expr, absent_lets: Dict[str, Expr]) -> Tuple[Optional[Expr], Expr]:
    if isinstance(e, VarRef) and e.name in absent_lets:
        return _unwrap_absent_in_fold(absent_lets[e.name], absent_lets)
    if isinstance(e, UnaryOp) and e.op == "lift_lse":
        c, inner = _unwrap_absent_in_fold(e.arg, absent_lets)
        return c, UnaryOp("lift_lse", inner)
    if isinstance(e, AbsentExpr):
        return BinOp("==", NumLit(0.0), NumLit(1.0)), NumLit(0.0)
    if isinstance(e, MaskExpr):
        if isinstance(e.false_val, AbsentExpr):
            c_in, v_in = _unwrap_absent_in_fold(e.true_val, absent_lets)
            comb = e.cond if c_in is None else BinOp("&&", e.cond, c_in)
            return comb, v_in
        if isinstance(e.true_val, AbsentExpr):
            c_in, v_in = _unwrap_absent_in_fold(e.false_val, absent_lets)
            neg = UnaryOp("!", e.cond)
            comb = neg if c_in is None else BinOp("&&", neg, c_in)
            return comb, v_in
    return None, e


def _expr_contains_absent(e: Expr, absent_lets: Dict[str, Expr]) -> bool:
    if isinstance(e, AbsentExpr):
        return True
    if isinstance(e, VarRef):
        return e.name in absent_lets
    if isinstance(e, UnaryOp):
        return _expr_contains_absent(e.arg, absent_lets)
    if isinstance(e, BinOp):
        return _expr_contains_absent(e.lhs, absent_lets) or _expr_contains_absent(e.rhs, absent_lets)
    if isinstance(e, MaskExpr):
        return (
            _expr_contains_absent(e.cond, absent_lets)
            or _expr_contains_absent(e.true_val, absent_lets)
            or _expr_contains_absent(e.false_val, absent_lets)
        )
    if isinstance(e, TupleExpr):
        return any(_expr_contains_absent(el, absent_lets) for el in e.elems)
    return False


def _expand_lets_expr(e: Expr, env: Dict[str, Expr], depth: int = 0) -> Expr:
    if depth > 8:
        return e
    if isinstance(e, VarRef) and e.name in env:
        return _expand_lets_expr(env[e.name], env, depth + 1)
    if isinstance(e, BinOp):
        return BinOp(e.op, _expand_lets_expr(e.lhs, env, depth + 1), _expand_lets_expr(e.rhs, env, depth + 1))
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _expand_lets_expr(e.arg, env, depth + 1))
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _expand_lets_expr(e.expr, env, depth + 1), e.bound_dim)
    if isinstance(e, IndexExpr):
        return IndexExpr(e.tensor, [None if ix is None else _expand_lets_expr(ix, env, depth + 1) for ix in e.indices])
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _expand_lets_expr(e.cond, env, depth + 1),
            _expand_lets_expr(e.true_val, env, depth + 1),
            _expand_lets_expr(e.false_val, env, depth + 1),
        )
    return e


def _collect_atomic_outputs(stmts: Sequence[Stmt]) -> Set[str]:
    out: Set[str] = set()

    def _walk(ss: Sequence[Stmt]) -> None:
        for st in ss:
            if isinstance(st, ParStmt):
                _walk(st.body)
            elif isinstance(st, WhileTileStmt):
                _walk(st.body)
            elif isinstance(st, IfStmt):
                _walk(st.then_body)
                _walk(st.else_body)
            elif isinstance(st, StoreStmt):
                if st.is_atomic:
                    out.add(st.target)

    _walk(stmts)
    return out


def _is_neg_inf_sentinel(e: Expr) -> bool:
    if isinstance(e, NumLit):
        return float(e.value) <= -1e9
    if isinstance(e, UnaryOp) and e.op == "-" and isinstance(e.arg, NumLit):
        return float(e.arg.value) >= 1e9
    return False


def _extract_runtime_full_or_guard(cond: Optional[Expr], q_var: str, kv_var: str) -> Optional[Expr]:
    if cond is None:
        return None
    if isinstance(cond, BinOp) and cond.op == "||":
        for branch in (cond.lhs, cond.rhs):
            fvs = _collect_free_vars(branch)
            if q_var not in fvs and kv_var not in fvs:
                return branch
        return _extract_runtime_full_or_guard(cond.lhs, q_var, kv_var) or _extract_runtime_full_or_guard(cond.rhs, q_var, kv_var)
    return None


def _canon_expr_norm(e: Optional[Expr], var_renames: Dict[str, str], let_env: Dict[str, Expr], depth: int = 0) -> str:
    if e is None:
        return ":"
    if depth > 8:
        return repr(e)
    if isinstance(e, VarRef):
        if e.name in var_renames:
            return f"v:{var_renames[e.name]}"
        if e.name in let_env:
            return _canon_expr_norm(let_env[e.name], var_renames, let_env, depth + 1)
        return f"v:{e.name}"
    if isinstance(e, NumLit):
        return f"i:{int(e.value)}" if e.value == int(e.value) else f"f:{e.value!r}"
    if isinstance(e, UnaryOp):
        return f"u({e.op},{_canon_expr_norm(e.arg, var_renames, let_env, depth + 1)})"
    if isinstance(e, BinOp):
        return f"b({e.op},{_canon_expr_norm(e.lhs, var_renames, let_env, depth + 1)},{_canon_expr_norm(e.rhs, var_renames, let_env, depth + 1)})"
    if isinstance(e, SafeIdxExpr):
        return f"{e.op}({_canon_expr_norm(e.expr, var_renames, let_env, depth + 1)},{e.bound_dim})"
    if isinstance(e, IndexExpr):
        return f"{e.tensor}[{','.join(_canon_expr_norm(ix, var_renames, let_env, depth + 1) for ix in e.indices)}]"
    return repr(e)


def _canon_contract_keys(
    tp: TypedProgram,
    c_expr: ContractExpr,
    n_var_name: str,
    let_env: Dict[str, Expr],
) -> Tuple[str, str, str]:
    cinfo = tp.contracts[c_expr.node_id]
    ren = {n_var_name: "__N__"}
    lhs_full: List[Optional[Expr]] = (
        list(cinfo.lhs_prefix_exprs[: cinfo.lhs_k_axis_resolved])
        + [None]
        + list(cinfo.lhs_prefix_exprs[cinfo.lhs_k_axis_resolved :])
    )
    rhs_full: List[Optional[Expr]] = (
        list(cinfo.rhs_prefix_exprs[: cinfo.rhs_k_axis_resolved])
        + [None]
        + list(cinfo.rhs_prefix_exprs[cinfo.rhs_k_axis_resolved :])
    )
    lkey = f"{cinfo.lhs_tensor}[{','.join(_canon_expr_norm(ix, ren, let_env) for ix in lhs_full)}]"
    rkey = f"{cinfo.rhs_tensor}[{','.join(_canon_expr_norm(ix, ren, let_env) for ix in rhs_full)}]"
    return lkey, rkey, cinfo.k_dim


def _is_direct_var_list(indices: Sequence[Optional[Expr]], expected_vars: Sequence[str]) -> bool:
    if len(indices) != len(expected_vars):
        return False
    for ix, vn in zip(indices, expected_vars):
        if not isinstance(ix, VarRef) or ix.name != vn:
            return False
    return True


def _sanitize_name(raw: str) -> str:
    kname = re.sub(r"[^A-Za-z0-9_]", "_", raw)
    if not kname or kname[0].isdigit():
        kname = f"k_{kname}"
    return kname


# ============================================================================
# 3. Generic Bean Expr -> JAX/Pallas Expression Emitter
# ============================================================================

class _PallasExprEmitter:
    """Translates Bean AST expressions into pure JAX/Pallas expressions over Refs & arrays."""

    def __init__(
        self,
        tp: TypedProgram,
        var_map: Dict[str, str],
        *,
        direct_tensor_exprs: Optional[Dict[str, str]] = None,
        tensor_ref_exprs: Optional[Dict[str, str]] = None,
        contract_map: Optional[Dict[str, str]] = None,
        vec_var_map: Optional[Dict[str, str]] = None,
        safe_div_vars: Optional[Set[str]] = None,
        extra_lines: Optional[List[str]] = None,
        indent: str = "        ",
        warp_lut_mode: str = "none",
        warp_lut_tile_off: str = "0",
        warp_lut_r_bound: str = "0",
        warp_lut_tile_shape: Tuple[str, ...] = ("_bs",),
        active_mask_expr: Optional[str] = None,
    ):
        self.tp = tp
        self.var_map = dict(var_map)
        # tensor_name -> direct JAX expression when indexed by its canonical tiled vars
        self.direct_tensor_exprs = dict(direct_tensor_exprs or {})
        # tensor_name -> JAX array expression for general/indirect indexing (defaults to `{name}_ref[...]`)
        self.tensor_ref_exprs = dict(tensor_ref_exprs or {})
        self.contract_map = dict(contract_map or {})
        self.vec_var_map = dict(vec_var_map or {})
        self.safe_div_vars: Set[str] = set(safe_div_vars or ())
        self.extra_lines = extra_lines if extra_lines is not None else []
        self.indent = indent
        self.warp_lut_mode = warp_lut_mode
        self.warp_lut_tile_off = warp_lut_tile_off
        self.warp_lut_r_bound = warp_lut_r_bound
        self.warp_lut_tile_shape = tuple(warp_lut_tile_shape)
        self.active_mask_expr = active_mask_expr
        self._tmp = 0

    def _fresh(self, pfx: str = "_t") -> str:
        self._tmp += 1
        return f"{pfx}_{self._tmp}"

    def _emit_u32_lit_or_expr(self, arg: Expr) -> str:
        if isinstance(arg, NumLit) and arg.value == int(arg.value):
            return f"jnp.uint32({int(arg.value) & 0xFFFFFFFF})"
        return self.emit(arg)

    def _emit_i32_lit_or_expr(self, arg: Expr) -> str:
        if isinstance(arg, NumLit) and arg.value == int(arg.value):
            return f"jnp.int32({int(arg.value)})"
        return self.emit(arg)

    def _cast_loaded(self, expr_s: str, dtype: str) -> str:
        if dtype in FLOAT_DTYPES:
            return f"jnp.asarray({expr_s}, dtype=jnp.float32)"
        if dtype == "u32":
            return f"jnp.asarray({expr_s}, dtype=jnp.uint32)"
        return f"jnp.asarray({expr_s}, dtype=jnp.int32)"

    def emit(self, e: Expr) -> str:
        if isinstance(e, AbsentExpr):
            return "jnp.float32(0.0)"
        if isinstance(e, NumLit):
            v = float(e.value)
            if v == int(v) and abs(v) < 1e9:
                return f"jnp.float32({float(v)!r})"
            return f"jnp.float32({v!r})"
        if isinstance(e, VarRef):
            if e.name in self.var_map:
                return self.var_map[e.name]
            if e.name in self.tp.dims:
                return f"jnp.int32({e.name})"
            if e.name in self.tp.input_map and not self.tp.input_map[e.name].shape:
                p = self.tp.input_map[e.name]
                if p.dtype == "u32":
                    return f"jnp.uint32({e.name})"
                return f"jnp.int32({e.name})" if p.dtype == "i32" else f"jnp.float32({e.name})"
            return e.name
        if isinstance(e, ContractExpr):
            if e.node_id not in self.contract_map:
                raise BeanCompileError(f"Pallas emitter: unlowered contract {e.node_id}")
            return self.contract_map[e.node_id]
        if isinstance(e, IndexExpr):
            if e.tensor in self.vec_var_map:
                return self.vec_var_map[e.tensor]
            param = self.tp.input_map[e.tensor]
            if e.tensor in self.direct_tensor_exprs:
                return self._cast_loaded(self.direct_tensor_exprs[e.tensor], param.dtype)
            non_none = [ix for ix in e.indices if ix is not None]
            if len(non_none) != len(param.shape):
                raise BeanCompileError(f"Pallas emitter: unsupported slice indexing on {e.tensor!r}")
            arr_s = self.tensor_ref_exprs.get(e.tensor, f"{e.tensor}_ref[...]")
            idx_parts: List[str] = []
            for ix_e, dim_s in zip(non_none, param.shape):
                ic = self.emit(ix_e)
                idx_parts.append(f"jnp.clip(jnp.asarray({ic}, dtype=jnp.int32), 0, ({dim_s}) - 1)")
            return self._cast_loaded(f"({arr_s})[{', '.join(idx_parts)}]", param.dtype)
        if isinstance(e, GatherExpr):
            return self.emit(IndexExpr(e.tensor, list(e.indices)))
        if isinstance(e, SafeIdxExpr):
            ec = self.emit(e.expr)
            b = e.bound_dim
            if e.op == "clamp_idx":
                return f"jnp.clip(jnp.asarray({ec}, dtype=jnp.int32), 0, ({b}) - 1)"
            if e.op == "wrap_idx":
                return f"jnp.remainder(jnp.remainder(jnp.asarray({ec}, dtype=jnp.int32), ({b})) + ({b}), ({b}))"
            raise BeanCompileError(f"Pallas emitter: unsupported SafeIdxExpr {e.op!r}")
        if isinstance(e, ClampExpr):
            xc = self.emit(e.expr)
            lc = self.emit(e.lo)
            hc = self.emit(e.hi)
            return f"jnp.clip({xc}, {lc}, {hc})"
        if isinstance(e, UnaryOp):
            ac = self.emit(e.arg)
            op = e.op
            if op in ("lift_lse", "stop_grad"):
                return ac
            if op == "-":
                return f"(-({ac}))"
            if op == "!":
                return f"jnp.logical_not({ac})"
            if op == "bit_not":
                return f"jnp.bitwise_not(jnp.asarray({ac}, dtype=jnp.int32))"
            if op == "f32":
                return f"jnp.asarray({ac}, dtype=jnp.float32)"
            if op == "i32":
                return f"jnp.asarray({ac}, dtype=jnp.int32)"
            if op == "u32":
                if isinstance(e.arg, NumLit) and e.arg.value == int(e.arg.value):
                    return f"jnp.uint32({int(e.arg.value) & 0xFFFFFFFF})"
                return f"jnp.asarray({ac}, dtype=jnp.uint32)"
            if op == "popc":
                return f"lax.population_count(jnp.asarray({self._emit_u32_lit_or_expr(e.arg)}, dtype=jnp.uint32)).astype(jnp.int32)"
            if op == "i8":
                return f"jnp.clip(jnp.rint(jnp.asarray({ac}, dtype=jnp.float32)), -128.0, 127.0).astype(jnp.int32)"
            if op == "u8":
                return f"jnp.clip(jnp.rint(jnp.asarray({ac}, dtype=jnp.float32)), 0.0, 255.0).astype(jnp.int32)"
            if op == "f16":
                return f"jnp.asarray({ac}, dtype=jnp.float16).astype(jnp.float32)"
            if op == "bf16":
                return f"jnp.asarray({ac}, dtype=jnp.bfloat16).astype(jnp.float32)"
            if op == "f8e4m3":
                return f"_bean_sat_f8e4m3({ac}).astype(jnp.float32)"
            if op == "f8e5m2":
                return f"_bean_sat_f8e5m2({ac}).astype(jnp.float32)"
            if op == "exp":
                return f"jnp.exp(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "expm1":
                return f"jnp.expm1(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "log":
                if isinstance(e.arg, VarRef) and e.arg.name in self.safe_div_vars:
                    return f"jnp.log(jnp.where(({ac}) > 0.0, jnp.asarray({ac}, dtype=jnp.float32), jnp.float32(1.0)))"
                return f"jnp.log(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "log1p":
                return f"jnp.log1p(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "sqrt":
                return f"jnp.sqrt(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "rsqrt":
                return f"lax.rsqrt(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "abs":
                return f"jnp.abs({ac})"
            if op == "sigmoid":
                return f"jax.nn.sigmoid(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "silu":
                return f"jax.nn.silu(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "softplus":
                v = self._fresh("_sp")
                self.extra_lines.append(f"{self.indent}{v} = jnp.asarray({ac}, dtype=jnp.float32)")
                return f"jnp.where({v} >= 0.0, {v} + jnp.log1p(jnp.exp(-{v})), jnp.log1p(jnp.exp({v})))"
            if op == "logsigmoid":
                v = self._fresh("_ls")
                self.extra_lines.append(f"{self.indent}{v} = jnp.asarray({ac}, dtype=jnp.float32)")
                return f"jnp.where({v} >= 0.0, -jnp.log1p(jnp.exp(-{v})), {v} - jnp.log1p(jnp.exp({v})))"
            if op == "tanh":
                return f"jnp.tanh(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "erf":
                return f"lax.erf(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "sin":
                return f"jnp.sin(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "cos":
                return f"jnp.cos(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "floor":
                return f"jnp.floor(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "ceil":
                return f"jnp.ceil(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "round":
                return f"jnp.rint(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "trunc":
                return f"jnp.trunc(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "isfinite":
                return f"jnp.isfinite(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "isnan":
                return f"jnp.isnan(jnp.asarray({ac}, dtype=jnp.float32))"
            if op == "isinf":
                return f"jnp.isinf(jnp.asarray({ac}, dtype=jnp.float32))"
            raise BeanCompileError(f"Pallas emitter: unsupported unary op {op!r}")
        if isinstance(e, BitOpExpr):
            bop = e.op
            if bop == "bfe":
                return f"_bean_bfe_u32({self._emit_u32_lit_or_expr(e.args[0])}, {self._emit_i32_lit_or_expr(e.args[1])}, {self._emit_i32_lit_or_expr(e.args[2])})"
            if bop == "bfi":
                return f"_bean_bfi_u32({self._emit_u32_lit_or_expr(e.args[0])}, {self._emit_u32_lit_or_expr(e.args[1])}, {self._emit_i32_lit_or_expr(e.args[2])}, {self._emit_i32_lit_or_expr(e.args[3])})"
            if bop == "fshl":
                return f"_bean_fshl_u32({self._emit_u32_lit_or_expr(e.args[0])}, {self._emit_u32_lit_or_expr(e.args[1])}, {self._emit_i32_lit_or_expr(e.args[2])})"
            if bop == "fshr":
                return f"_bean_fshr_u32({self._emit_u32_lit_or_expr(e.args[0])}, {self._emit_u32_lit_or_expr(e.args[1])}, {self._emit_i32_lit_or_expr(e.args[2])})"
            if bop == "warp_lut":
                vc = self.emit(e.args[0])
                lc = self._emit_i32_lit_or_expr(e.args[1])
                am = self.active_mask_expr or "jnp.bool_(True)"
                if self.warp_lut_mode == "1d":
                    return f"_bean_warp_lut_1d({vc}, {lc}, {self.warp_lut_tile_off}, {self.warp_lut_r_bound}, {am}, {self.warp_lut_tile_shape[0]})"
                if self.warp_lut_mode == "2d":
                    return f"_bean_warp_lut_2d({vc}, {lc}, {self.warp_lut_tile_off}, {self.warp_lut_r_bound}, {am}, {self.warp_lut_tile_shape[0]}, {self.warp_lut_tile_shape[1]})"
                return vc
            raise BeanCompileError(f"Pallas emitter: unsupported BitOpExpr {bop!r}")
        if isinstance(e, BinOp):
            op = e.op
            if op == "straight_through":
                return self.emit(e.lhs)
            lc = self.emit(e.lhs)
            rc = self.emit(e.rhs)
            if op == "max":
                return f"jnp.maximum({lc}, {rc})"
            if op == "min":
                return f"jnp.minimum({lc}, {rc})"
            if op == "pow":
                return f"jnp.power(jnp.asarray({lc}, dtype=jnp.float32), jnp.asarray({rc}, dtype=jnp.float32))"
            if op == "quant_f8e4m3":
                return f"_bean_q_f8e4m3({lc}, {rc})"
            if op == "quant_f8e5m2":
                return f"_bean_q_f8e5m2({lc}, {rc})"
            if op == "quant_i8":
                return f"_bean_q_i8({lc}, {rc})"
            if op == "dequant":
                return f"(jnp.asarray({lc}, dtype=jnp.float32) * jnp.asarray({rc}, dtype=jnp.float32))"
            if op == "/" and isinstance(e.rhs, VarRef) and e.rhs.name in self.safe_div_vars:
                return (
                    f"jnp.where(({rc}) > 0.0, jnp.asarray({lc}, dtype=jnp.float32) / "
                    f"jnp.where(({rc}) > 0.0, jnp.asarray({rc}, dtype=jnp.float32), jnp.float32(1.0)), jnp.float32(0.0))"
                )
            if op == "floordiv":
                return f"jnp.floor_divide(jnp.asarray({lc}, dtype=jnp.int32), jnp.asarray({rc}, dtype=jnp.int32))"
            if op == "mod":
                return f"jnp.remainder(jnp.asarray({lc}, dtype=jnp.int32), jnp.asarray({rc}, dtype=jnp.int32))"
            if op == "&&":
                return f"jnp.logical_and({lc}, {rc})"
            if op == "||":
                return f"jnp.logical_or({lc}, {rc})"
            if op == "bit_and":
                return f"jnp.bitwise_and(jnp.asarray({lc}, dtype=jnp.int32), jnp.asarray({rc}, dtype=jnp.int32))"
            if op == "bit_or":
                return f"jnp.bitwise_or(jnp.asarray({lc}, dtype=jnp.int32), jnp.asarray({rc}, dtype=jnp.int32))"
            if op == "bit_xor":
                return f"jnp.bitwise_xor(jnp.asarray({lc}, dtype=jnp.int32), jnp.asarray({rc}, dtype=jnp.int32))"
            if op == "shl":
                return f"jnp.left_shift(jnp.asarray({lc}, dtype=jnp.int32), jnp.bitwise_and(jnp.asarray({rc}, dtype=jnp.int32), 31))"
            if op == "shr":
                return f"jnp.right_shift(jnp.asarray({lc}, dtype=jnp.int32), jnp.bitwise_and(jnp.asarray({rc}, dtype=jnp.int32), 31))"
            if op in ("==", "!=", "<", "<=", ">", ">="):
                if isinstance(e.rhs, NumLit) and e.rhs.value == int(e.rhs.value):
                    rc = f"jnp.int32({int(e.rhs.value)})"
                elif isinstance(e.lhs, NumLit) and e.lhs.value == int(e.lhs.value):
                    lc = f"jnp.int32({int(e.lhs.value)})"
                return f"(({lc}) {op} ({rc}))"
            return f"(({lc}) {op} ({rc}))"
        if isinstance(e, MaskExpr):
            cc = self.emit(e.cond)
            tc = self.emit(e.true_val)
            fc = self.emit(e.false_val)
            return f"jnp.where({cc}, {tc}, {fc})"
        if isinstance(e, LetExpr):
            saved = dict(self.var_map)
            for st in e.stmts:
                vc = self.emit(st.rhs)
                vn = self._fresh(f"_let_{st.targets[0]}")
                self.extra_lines.append(f"{self.indent}{vn} = {vc}")
                self.var_map[st.targets[0]] = vn
            res = self.emit(e.result)
            self.var_map = saved
            return res
        raise BeanCompileError(f"Pallas emitter: unsupported expression node {type(e).__name__}")


# ============================================================================
# 4. Shared Pallas Module Preamble, Host Assume Checks & Padding Helpers
# ============================================================================

def _emit_module_header(tp: TypedProgram, tile_ir: TileProgramIR, sched: PallasSchedule) -> List[str]:
    lines = [
        f'"""Bean JAX Pallas Kernel Module: `{tp.program.name}` (Class: {tile_ir.kind}, Backend: {sched.backend})."""',
        "from __future__ import annotations",
        "import math",
        "import jax",
        "import jax.numpy as jnp",
        "from jax import lax",
        "from jax.experimental import pallas as pl",
    ]
    if sched.backend == "mosaic_tpu":
        lines.append("from jax.experimental.pallas import tpu as pltpu")
    lines.extend([
        "",
        "",
        "def _cdiv(a: int, b: int) -> int:",
        "    return (a + b - 1) // b",
        "",
        "",
        "def _round_up(a: int, m: int) -> int:",
        "    if m <= 1:",
        "        return max(1, a)",
        "    return max(m, ((a + m - 1) // m) * m)",
        "",
        "",
        "def _next_pow2(x: int) -> int:",
        "    p = 1",
        "    while p < x:",
        "        p <<= 1",
        "    return p",
        "",
        "",
        "def _pad_to_shape(arr, target_shape):",
        "    if tuple(arr.shape) == tuple(target_shape):",
        "        return arr",
        "    pad_width = [(0, int(t) - int(s)) for s, t in zip(arr.shape, target_shape)]",
        "    return jnp.pad(arr, pad_width, mode='constant', constant_values=0)",
        "",
        "",
        "def _unpad_to_shape(arr, logical_shape):",
        "    if tuple(arr.shape) == tuple(logical_shape):",
        "        return arr",
        "    return arr[tuple(slice(0, int(s)) for s in logical_shape)]",
        "",
        "",
        "def _bean_sat_f8e4m3(x):",
        "    return jnp.clip(jnp.asarray(x, dtype=jnp.float32), jnp.float32(-448.0), jnp.float32(448.0)).astype(jnp.float8_e4m3fn)",
        "",
        "",
        "def _bean_sat_f8e5m2(x):",
        "    return jnp.clip(jnp.asarray(x, dtype=jnp.float32), jnp.float32(-57344.0), jnp.float32(57344.0)).astype(jnp.float8_e5m2)",
        "",
        "",
        "def _bean_q_f8e4m3(x, sc):",
        "    return _bean_sat_f8e4m3(jnp.asarray(x, dtype=jnp.float32) / jnp.asarray(sc, dtype=jnp.float32)).astype(jnp.float32)",
        "",
        "",
        "def _bean_q_f8e5m2(x, sc):",
        "    return _bean_sat_f8e5m2(jnp.asarray(x, dtype=jnp.float32) / jnp.asarray(sc, dtype=jnp.float32)).astype(jnp.float32)",
        "",
        "",
        "def _bean_q_i8(x, sc):",
        "    sf = jnp.asarray(sc, dtype=jnp.float32)",
        "    q = jnp.clip(jnp.rint(jnp.asarray(x, dtype=jnp.float32) / sf), jnp.float32(-127.0), jnp.float32(127.0))",
        "    return q * sf",
        "",
        "",
        "def _bean_store_cast(val, dtype):",
        "    if dtype == jnp.float8_e4m3fn:",
        "        return _bean_sat_f8e4m3(val)",
        "    if dtype == jnp.float8_e5m2:",
        "        return _bean_sat_f8e5m2(val)",
        "    return jnp.asarray(val, dtype=dtype)",
        "",
        "",
        "def _bean_bfe_u32(x, pos, width):",
        "    xv = jnp.asarray(x, dtype=jnp.uint32)",
        "    pv = jnp.bitwise_and(jnp.asarray(pos, dtype=jnp.uint32), jnp.uint32(31))",
        "    wc = jnp.clip(jnp.asarray(width, dtype=jnp.int32), jnp.int32(0), jnp.int32(32)).astype(jnp.uint32)",
        "    ws = jnp.minimum(wc, jnp.uint32(31))",
        "    wm = jnp.where(wc >= jnp.uint32(32), jnp.uint32(0xFFFFFFFF), jnp.left_shift(jnp.uint32(1), ws) - jnp.uint32(1))",
        "    return jnp.bitwise_and(jnp.right_shift(xv, pv), wm)",
        "",
        "",
        "def _bean_bfi_u32(dst, src, pos, width):",
        "    dv = jnp.asarray(dst, dtype=jnp.uint32)",
        "    sv = jnp.asarray(src, dtype=jnp.uint32)",
        "    pv = jnp.bitwise_and(jnp.asarray(pos, dtype=jnp.uint32), jnp.uint32(31))",
        "    wc = jnp.clip(jnp.asarray(width, dtype=jnp.int32), jnp.int32(0), jnp.int32(32)).astype(jnp.uint32)",
        "    ws = jnp.minimum(wc, jnp.uint32(31))",
        "    wm = jnp.where(wc >= jnp.uint32(32), jnp.uint32(0xFFFFFFFF), jnp.left_shift(jnp.uint32(1), ws) - jnp.uint32(1))",
        "    fm = jnp.left_shift(wm, pv)",
        "    return jnp.bitwise_or(jnp.bitwise_and(dv, jnp.bitwise_not(fm)), jnp.left_shift(jnp.bitwise_and(sv, wm), pv))",
        "",
        "",
        "def _bean_fshl_u32(hi, lo, sh):",
        "    hv = jnp.asarray(hi, dtype=jnp.uint32)",
        "    lv = jnp.asarray(lo, dtype=jnp.uint32)",
        "    sv = jnp.bitwise_and(jnp.asarray(sh, dtype=jnp.uint32), jnp.uint32(31))",
        "    si = jnp.where(sv == jnp.uint32(0), jnp.uint32(0), jnp.uint32(32) - sv)",
        "    return jnp.where(sv == jnp.uint32(0), hv, jnp.bitwise_or(jnp.left_shift(hv, sv), jnp.right_shift(lv, si)))",
        "",
        "",
        "def _bean_fshr_u32(hi, lo, sh):",
        "    hv = jnp.asarray(hi, dtype=jnp.uint32)",
        "    lv = jnp.asarray(lo, dtype=jnp.uint32)",
        "    sv = jnp.bitwise_and(jnp.asarray(sh, dtype=jnp.uint32), jnp.uint32(31))",
        "    si = jnp.where(sv == jnp.uint32(0), jnp.uint32(0), jnp.uint32(32) - sv)",
        "    return jnp.where(sv == jnp.uint32(0), lv, jnp.bitwise_or(jnp.right_shift(lv, sv), jnp.left_shift(hv, si)))",
        "",
        "",
        "def _bean_warp_lut_1d(val, lane, tile_off, r_bound, active_mask, tile_len):",
        "    val_a = jnp.broadcast_to(jnp.asarray(val), (tile_len,))",
        "    lane_a = jnp.bitwise_and(jnp.broadcast_to(jnp.asarray(lane, dtype=jnp.int32), (tile_len,)), jnp.int32(31))",
        "    act_a = jnp.broadcast_to(jnp.asarray(active_mask, dtype=jnp.bool_), (tile_len,))",
        "    local_r = jnp.arange(tile_len, dtype=jnp.int32)",
        "    wb_local = jnp.floor_divide(local_r, jnp.int32(32)) * jnp.int32(32)",
        "    src_local = wb_local + lane_a",
        "    src_global = jnp.asarray(tile_off, dtype=jnp.int32) + src_local",
        "    src_clamped = jnp.clip(src_local, jnp.int32(0), jnp.int32(tile_len - 1))",
        "    src_valid = jnp.logical_and(src_global < jnp.asarray(r_bound, dtype=jnp.int32), act_a[src_clamped])",
        "    return jnp.where(src_valid, val_a[src_clamped], val_a)",
        "",
        "",
        "def _bean_warp_lut_2d(val, lane, tile_off, r_bound, active_mask, tile_m, tile_n):",
        "    val_a = jnp.broadcast_to(jnp.asarray(val), (tile_m, tile_n))",
        "    lane_a = jnp.bitwise_and(jnp.broadcast_to(jnp.asarray(lane, dtype=jnp.int32), (tile_m, tile_n)), jnp.int32(31))",
        "    act_a = jnp.broadcast_to(jnp.asarray(active_mask, dtype=jnp.bool_), (tile_m, tile_n))",
        "    local_r = jnp.arange(tile_n, dtype=jnp.int32)[None, :]",
        "    wb_local = jnp.floor_divide(local_r, jnp.int32(32)) * jnp.int32(32)",
        "    src_local = wb_local + lane_a",
        "    src_global = jnp.asarray(tile_off, dtype=jnp.int32) + src_local",
        "    src_clamped = jnp.clip(src_local, jnp.int32(0), jnp.int32(tile_n - 1))",
        "    src_act = jnp.take_along_axis(act_a, src_clamped, axis=1)",
        "    src_val = jnp.take_along_axis(val_a, src_clamped, axis=1)",
        "    src_valid = jnp.logical_and(src_global < jnp.asarray(r_bound, dtype=jnp.int32), src_act)",
        "    return jnp.where(src_valid, src_val, val_a)",
        "",
        "",
    ])
    return lines


def _emit_run_signature_and_prolog(
    tp: TypedProgram,
    kernel_name: str,
    sched: PallasSchedule,
) -> Tuple[List[str], List[Param], List[Param]]:
    prog = tp.program
    tensor_inputs = [p for p in prog.inputs if p.shape]
    scalar_inputs = [p for p in prog.inputs if not p.shape]
    in_dims: Set[str] = set()
    sig_parts: List[str] = []
    for p in prog.inputs:
        if p.shape:
            sig_parts.append(p.name)
            for sym in p.shape:
                if not sym.isdigit():
                    in_dims.add(sym)
        else:
            sig_parts.append(p.name)
    out_only_dims = [d for d in tp.dims if not d.isdigit() and d not in in_dims]
    if out_only_dims:
        sig_parts.append("*")
        for d in out_only_dims:
            sig_parts.append(f"{d}: int = 1")
        sig_parts.append("interpret: bool = False")
    else:
        sig_parts.append("interpret: bool = False")

    lines = [
        f"def run_{kernel_name}({', '.join(sig_parts)}):",
        f'    """JAX Pallas launcher for Bean kernel `{prog.name}` (backend={sched.backend!r})."""',
    ]
    if sched.backend == "interpret":
        lines.append("    _interpret = True if interpret is False else bool(interpret)")
    else:
        lines.append("    _interpret = bool(interpret)")

    bound_dims: Set[str] = set(out_only_dims)
    for p in tensor_inputs:
        dt_s = _BEAN_TO_JNP_STR[p.dtype]
        lines.append(f"    _{p.name}_in = jnp.asarray({p.name})")
        if p.dtype in ("f8e4m3", "f8e5m2"):
            lines.append(f"    if _{p.name}_in.dtype == jnp.uint8:")
            lines.append(f"        _{p.name}_in = lax.bitcast_convert_type(_{p.name}_in, {dt_s})")
        for ax, sym in enumerate(p.shape):
            if not sym.isdigit() and sym not in bound_dims:
                lines.append(f"    {sym} = int(_{p.name}_in.shape[{ax}])")
                bound_dims.add(sym)
    for p in scalar_inputs:
        lines.append(f"    {p.name} = int({p.name})" if p.dtype in ("i32", "u32") else f"    {p.name} = float({p.name})")

    # Emit host `assume` guards on exact logical dimensions BEFORE padding or pallas_call
    valid_assume_vars = bound_dims | {p.name for p in scalar_inputs}
    for clause in tuple(getattr(prog, "assumptions", ()) or ()):
        parsed = normalize_assumption_clause(clause)
        if parsed is None:
            continue
        a_dim, a_kind, a_const = parsed
        if a_dim not in valid_assume_vars:
            continue
        if a_kind == "divisible":
            lines.append(f"    if ({a_dim}) % {a_const} != 0:")
            lines.append(
                f"        raise ValueError(f'Bean assume violated: expected {a_dim} % {a_const} == 0, got {a_dim}={{{a_dim}}}')"
            )
        elif a_kind == "ge":
            lines.append(f"    if ({a_dim}) < {a_const}:")
            lines.append(
                f"        raise ValueError(f'Bean assume violated: expected {a_dim} >= {a_const}, got {a_dim}={{{a_dim}}}')"
            )

    return lines, tensor_inputs, scalar_inputs


def _emit_empty_early_return(tp: TypedProgram, cond_expr: str) -> List[str]:
    lines = [f"    if {cond_expr}:"]
    out_exprs: List[str] = []
    for p in tp.program.outputs:
        sh = "(" + ", ".join(p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        dt = _BEAN_TO_JNP_STR[p.dtype]
        out_exprs.append(f"jnp.zeros({sh}, dtype={dt})")
    if len(out_exprs) == 1:
        lines.append(f"        return {out_exprs[0]}")
    else:
        lines.append(f"        return ({', '.join(out_exprs)})")
    return lines


def _compiler_params_arg(sched: PallasSchedule, grid_arity: int) -> str:
    if sched.backend != "mosaic_tpu":
        return ""
    sems = "(" + ", ".join('"parallel"' for _ in range(grid_arity)) + ("," if grid_arity == 1 else "") + ")"
    return f", compiler_params=pltpu.CompilerParams(dimension_semantics={sems})"


def _tile_dim_expr(
    logical_dim: str,
    sched_block: int,
    sched: PallasSchedule,
    *,
    is_row_tpu: bool = False,
    min_gpu_pow2: int = 1,
) -> str:
    """Compute host runtime tile dimension honoring backend alignment rules."""
    if sched.backend == "mosaic_tpu" and sched.tpu_align_8x128:
        align = 8 if is_row_tpu else 128
        aligned = max(align, ((int(sched_block) + align - 1) // align) * align)
        return str(aligned)
    if sched.backend == "gpu_triton" and min_gpu_pow2 > 1:
        b = max(min_gpu_pow2, int(sched_block))
        return f"max({min_gpu_pow2}, _next_pow2(min({logical_dim}, {b})))"
    return f"min({logical_dim}, {max(1, int(sched_block))})"


def _pad_dim_expr(logical_dim: str, tile_var: str, sched: PallasSchedule, *, tpu_min_align: int = 1) -> str:
    if sched.backend == "mosaic_tpu" and sched.tpu_align_8x128 and tpu_min_align > 1:
        return f"_round_up({logical_dim}, math.lcm({tile_var}, {tpu_min_align}))"
    return f"_round_up({logical_dim}, {tile_var})"


def _tpu_full_shape_expr(shape: Sequence[str], sched: PallasSchedule) -> str:
    """Pad trailing 2D dims to (8, 128) when `mosaic_tpu` + `tpu_align_8x128=True`."""
    parts = [str(s) for s in shape]
    if sched.backend == "mosaic_tpu" and sched.tpu_align_8x128:
        if len(parts) == 1:
            parts[0] = f"_round_up({parts[0]}, 128)"
        elif len(parts) >= 2:
            parts[-2] = f"_round_up({parts[-2]}, 8)"
            parts[-1] = f"_round_up({parts[-1]}, 128)"
    return "(" + ", ".join(parts) + ("," if len(parts) == 1 else "") + ")"


def _dot_operands_code(a_expr: str, a_dtype: str, b_expr: str, b_dtype: str) -> Tuple[str, str]:
    if a_dtype == b_dtype and a_dtype in ("bf16", "f16"):
        return a_expr, b_expr
    return f"jnp.asarray({a_expr}, dtype=jnp.float32)", f"jnp.asarray({b_expr}, dtype=jnp.float32)"


# ============================================================================
# 5. Class 1: 1D / N-D Elementwise Emitter
# ============================================================================

def _emit_pallas_elementwise(
    tp: TypedProgram,
    cls: TileProgramIR,
    kernel_name: str,
    sched: PallasSchedule,
) -> str:
    lines = _emit_module_header(tp, cls, sched)
    run_lines, tensor_inputs, _scalar_inputs = _emit_run_signature_and_prolog(tp, kernel_name, sched)
    lines.extend(run_lines)

    pars = cls.outer_pars
    early_cond = " or ".join(f"{p.bound} <= 0" for p in pars)
    lines.extend(_emit_empty_early_return(tp, early_cond))

    all_ix: List[IndexExpr] = []
    for st in cls.body_stmts:
        _collect_index_exprs_in_stmt(st, all_ix)
    ix_by_tensor: Dict[str, List[IndexExpr]] = {}
    for ix in all_ix:
        ix_by_tensor.setdefault(ix.tensor, []).append(ix)

    atomic_outs = _collect_atomic_outputs(cls.body_stmts)
    use_warp_lut = _program_uses_warp_lut(tp)
    stores: List[StoreStmt] = []

    def _collect_stores(ss: Sequence[Stmt]) -> None:
        for st in ss:
            if isinstance(st, StoreStmt):
                stores.append(st)
            elif isinstance(st, WhileTileStmt):
                _collect_stores(st.body)
            elif isinstance(st, IfStmt):
                _collect_stores(st.then_body)
                _collect_stores(st.else_body)

    _collect_stores(cls.body_stmts)
    stores_by_out: Dict[str, List[StoreStmt]] = {}
    for st in stores:
        stores_by_out.setdefault(st.target, []).append(st)

    is_1d = len(pars) == 1
    if is_1d:
        p0 = pars[0]
        raw_bs_expr = _tile_dim_expr(p0.bound, sched.block_size, sched, is_row_tpu=False)
        if use_warp_lut:
            lines.append(f"    _bs = _round_up({raw_bs_expr}, 32)")
        else:
            lines.append(f"    _bs = {raw_bs_expr}")
        lines.append(f"    _n_pad = {_pad_dim_expr(p0.bound, '_bs', sched, tpu_min_align=128)}")
        lines.append("    _grid = (_cdiv(_n_pad, _bs),)")
        grid_arity = 1

        in_spec_lines: List[str] = []
        in_arg_names: List[str] = []
        direct_in_exprs: Dict[str, str] = {}
        for p in tensor_inputs:
            ixs = ix_by_tensor.get(p.name, [])
            is_direct = (
                len(p.shape) == 1
                and p.shape[0] == p0.bound
                and bool(ixs)
                and all(_is_direct_var_list(ix.indices, [p0.var]) for ix in ixs)
            )
            if is_direct:
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_n_pad,))")
                in_spec_lines.append("        pl.BlockSpec((_bs,), lambda _i0: (_i0,)),")
                direct_in_exprs[p.name] = f"{p.name}_ref[...]"
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(f"        pl.BlockSpec(_{p.name}_p.shape, lambda _i0: ({zeros}{',' if len(p.shape) == 1 else ''})),")
            in_arg_names.append(f"_{p.name}_p")

        out_struct_lines: List[str] = []
        out_spec_lines: List[str] = []
        out_meta: List[Tuple[Param, str, bool]] = []  # (param, mode: 'direct'|'atomic_part'|'full', is_direct)
        for p in tp.program.outputs:
            dt_s = _BEAN_TO_JNP_STR[p.dtype]
            sts = stores_by_out.get(p.name, [])
            is_direct = (
                p.name not in atomic_outs
                and len(p.shape) == 1
                and p.shape[0] == p0.bound
                and bool(sts)
                and all(_is_direct_var_list(st.indices, [p0.var]) for st in sts)
            )
            if is_direct:
                out_struct_lines.append(f"        jax.ShapeDtypeStruct((_n_pad,), {dt_s}),")
                out_spec_lines.append("        pl.BlockSpec((_bs,), lambda _i0: (_i0,)),")
                out_meta.append((p, "direct", True))
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_full_sh = {sh_s}")
                out_struct_lines.append(f"        jax.ShapeDtypeStruct((_grid[0],) + _{p.name}_full_sh, jnp.float32),")
                zeros = ", ".join("0" for _ in p.shape)
                out_spec_lines.append(
                    f"        pl.BlockSpec((1,) + _{p.name}_full_sh, lambda _i0: (_i0, {zeros})),"
                )
                out_meta.append((p, "atomic_part", False))

        ref_params = [f"{p.name}_ref" for p in tensor_inputs] + [f"{p.name}_ref" for p in tp.program.outputs]
        lines.append(f"    def _{kernel_name}_pallas_kernel({', '.join(ref_params)}):")
        lines.append("        _pid0 = pl.program_id(0)")
        lines.append(f"        {p0.var} = _pid0 * _bs + jnp.arange(_bs, dtype=jnp.int32)")
        lines.append(f"        _mask = {p0.var} < {p0.bound}")

        em = _PallasExprEmitter(
            tp,
            {p0.var: p0.var},
            direct_tensor_exprs=direct_in_exprs,
            extra_lines=lines,
            indent="        ",
            warp_lut_mode="1d",
            warp_lut_tile_off="(_pid0 * _bs)",
            warp_lut_r_bound=p0.bound,
            warp_lut_tile_shape=("_bs",),
            active_mask_expr="_mask",
        )
        out_mode_map = {p.name: mode for p, mode, _ in out_meta}
        for p, mode, _ in out_meta:
            if mode == "atomic_part":
                lines.append(f"        _acc_out_{p.name} = jnp.zeros(_{p.name}_full_sh, dtype=jnp.float32)")

        wt_ctr_1d = [0]

        def _scan_body_stores_1d(ss: Sequence[Stmt]) -> Tuple[List[str], List[str]]:
            d_outs: List[str] = []
            a_outs: List[str] = []
            def _walk_s(sub: Sequence[Stmt]) -> None:
                for x in sub:
                    if isinstance(x, StoreStmt):
                        if out_mode_map[x.target] == "direct":
                            if x.target not in d_outs:
                                d_outs.append(x.target)
                        elif x.target not in a_outs:
                            a_outs.append(x.target)
                    elif isinstance(x, WhileTileStmt):
                        _walk_s(x.body)
                    elif isinstance(x, IfStmt):
                        _walk_s(x.then_body)
                        _walk_s(x.else_body)
            _walk_s(ss)
            return d_outs, a_outs

        def _emit_1d_stmts(
            stmts: Sequence[Stmt],
            active_pred: Optional[str],
            cur_ind: str = "        ",
            dir_carry_map: Optional[Dict[str, str]] = None,
        ) -> None:
            prev_ind = em.indent
            prev_act = em.active_mask_expr
            em.indent = cur_ind
            em.active_mask_expr = "_mask" if active_pred is None else f"jnp.logical_and(_mask, {active_pred})"
            try:
                for st in stmts:
                    if isinstance(st, LetStmt):
                        vc = em.emit(st.rhs)
                        lines.append(f"{cur_ind}_v_{st.targets[0]} = {vc}")
                        em.var_map[st.targets[0]] = f"_v_{st.targets[0]}"
                    elif isinstance(st, IfStmt):
                        cc = em.emit(st.cond)
                        cn = em._fresh("_ifc")
                        lines.append(f"{cur_ind}{cn} = ({cc})")
                        tp_p = cn if active_pred is None else f"jnp.logical_and({active_pred}, {cn})"
                        saved = dict(em.var_map)
                        _emit_1d_stmts(st.then_body, tp_p, cur_ind, dir_carry_map)
                        em.var_map = saved
                        if st.else_body:
                            ep_p = f"jnp.logical_not({cn})" if active_pred is None else f"jnp.logical_and({active_pred}, jnp.logical_not({cn}))"
                            saved2 = dict(em.var_map)
                            _emit_1d_stmts(st.else_body, ep_p, cur_ind, dir_carry_map)
                            em.var_map = saved2
                    elif isinstance(st, WhileTileStmt):
                        wt_ctr_1d[0] += 1
                        wid = wt_ctr_1d[0]
                        wt_iter_var = getattr(st, "iter_var", None)
                        wt_carry_inits = list(getattr(st, "carry_inits", ()) or ())
                        wt_carry_updates = list(getattr(st, "carry_updates", ()) or ())
                        d_outs, a_outs = _scan_body_stores_1d(st.body)
                        init_act_expr = "_mask" if active_pred is None else f"jnp.logical_and(_mask, {active_pred})"
                        lines.append(f"{cur_ind}_wt_act_init_{wid} = jnp.broadcast_to(jnp.asarray({init_act_expr}, dtype=jnp.bool_), (_bs,))")
                        init_parts: List[str] = [f"_wt_act_init_{wid}"]
                        body_unpack: List[str] = [f"_wt_act_{wid}"]
                        carry_names: List[Tuple[str, str]] = []
                        for cname, cinit in wt_carry_inits:
                            ic = em.emit(cinit)
                            ci_v = f"_wt_ci_{wid}_{cname}"
                            cv = f"_wt_c_{wid}_{cname}"
                            lines.append(f"{cur_ind}{ci_v} = jnp.broadcast_to(jnp.asarray({ic}), (_bs,))")
                            init_parts.append(ci_v)
                            body_unpack.append(cv)
                            carry_names.append((cname, cv))
                        inner_dir_map: Dict[str, str] = dict(dir_carry_map or {})
                        for do in d_outs:
                            if dir_carry_map and do in dir_carry_map:
                                init_parts.append(dir_carry_map[do])
                            else:
                                sdt = _store_src_dtype_str(tp.output_map[do].dtype)
                                lines.append(f"{cur_ind}_wt_do_init_{wid}_{do} = jnp.zeros((_bs,), dtype={sdt})")
                                init_parts.append(f"_wt_do_init_{wid}_{do}")
                            dv = f"_wt_do_{wid}_{do}"
                            body_unpack.append(dv)
                            inner_dir_map[do] = dv
                        for ao in a_outs:
                            init_parts.append(f"_acc_out_{ao}")
                            body_unpack.append(f"_acc_out_{ao}")

                        lines.append(f"{cur_ind}def _wt_body_{wid}(_wt_idx_{wid}, _wt_carry_{wid}):")
                        bind = cur_ind + "    "
                        if len(body_unpack) == 1:
                            lines.append(f"{bind}({body_unpack[0]},) = _wt_carry_{wid}")
                        else:
                            lines.append(f"{bind}{', '.join(body_unpack)} = _wt_carry_{wid}")
                        saved_vm = dict(em.var_map)
                        if wt_iter_var:
                            em.var_map[wt_iter_var] = f"jnp.asarray(_wt_idx_{wid}, dtype=jnp.int32)"
                        for cname, cv in carry_names:
                            em.var_map[cname] = cv
                        em.indent = bind
                        em.active_mask_expr = f"_wt_act_{wid}"
                        cc = em.emit(st.cond)
                        lines.append(f"{bind}_wt_cond_{wid} = jnp.broadcast_to(jnp.asarray({cc}, dtype=jnp.bool_), (_bs,))")
                        lines.append(f"{bind}_wt_act_{wid} = jnp.logical_and(_wt_act_{wid}, _wt_cond_{wid})")
                        _emit_1d_stmts(st.body, f"_wt_act_{wid}", bind, inner_dir_map)
                        em.indent = bind
                        em.active_mask_expr = f"_wt_act_{wid}"
                        upd_map = dict(wt_carry_updates)
                        nxt_pairs: List[Tuple[str, str]] = []
                        for cname, cv in carry_names:
                            if cname in upd_map:
                                uc = em.emit(upd_map[cname])
                                nv = f"_wt_u_{wid}_{cname}"
                                lines.append(f"{bind}{nv} = jnp.broadcast_to(jnp.asarray({uc}, dtype={cv}.dtype), (_bs,))")
                                nxt_pairs.append((cv, nv))
                        for cv, nv in nxt_pairs:
                            lines.append(f"{bind}{cv} = jnp.where(_wt_act_{wid}, {nv}, {cv})")
                        ret_s = "(" + ", ".join(body_unpack) + ("," if len(body_unpack) == 1 else "") + ")"
                        lines.append(f"{bind}return {ret_s}")
                        em.var_map = saved_vm
                        em.indent = cur_ind
                        em.active_mask_expr = "_mask" if active_pred is None else f"jnp.logical_and(_mask, {active_pred})"

                        init_s = "(" + ", ".join(init_parts) + ("," if len(init_parts) == 1 else "") + ")"
                        lines.append(f"{cur_ind}_wt_res_{wid} = lax.fori_loop(0, {int(st.max_iters)}, _wt_body_{wid}, {init_s})")
                        fin_unpack: List[str] = [f"_wt_act_fin_{wid}"]
                        for cname, _cv in carry_names:
                            fv = f"_wt_fin_{wid}_{cname}"
                            fin_unpack.append(fv)
                            em.var_map[cname] = fv
                        for do in d_outs:
                            if dir_carry_map and do in dir_carry_map:
                                fin_unpack.append(dir_carry_map[do])
                            else:
                                fin_unpack.append(f"_wt_do_fin_{wid}_{do}")
                        for ao in a_outs:
                            fin_unpack.append(f"_acc_out_{ao}")
                        if len(fin_unpack) == 1:
                            lines.append(f"{cur_ind}({fin_unpack[0]},) = _wt_res_{wid}")
                        else:
                            lines.append(f"{cur_ind}{', '.join(fin_unpack)} = _wt_res_{wid}")
                        for do in d_outs:
                            if not (dir_carry_map and do in dir_carry_map):
                                lines.append(f"{cur_ind}{do}_ref[...] = _bean_store_cast(_wt_do_fin_{wid}_{do}, {do}_ref.dtype)")
                    elif isinstance(st, StoreStmt):
                        out_p = tp.output_map[st.target]
                        vc = em.emit(st.rhs)
                        eff_m = "_mask" if active_pred is None else f"jnp.logical_and(_mask, {active_pred})"
                        sdt = _store_src_dtype_str(out_p.dtype)
                        zlit = _store_zero_lit(out_p.dtype)
                        if out_mode_map[st.target] == "direct":
                            val_tile = f"jnp.broadcast_to(jnp.asarray({vc}, dtype={sdt}), (_bs,))"
                            if dir_carry_map and st.target in dir_carry_map:
                                dv = dir_carry_map[st.target]
                                lines.append(f"{cur_ind}{dv} = jnp.where({eff_m}, {val_tile}, {dv})")
                            else:
                                if active_pred is not None:
                                    val_tile = f"jnp.where({eff_m}, {val_tile}, {zlit})"
                                lines.append(f"{cur_ind}{st.target}_ref[...] = _bean_store_cast({val_tile}, {st.target}_ref.dtype)")
                        else:
                            idx_cs = [
                                f"jnp.clip(jnp.asarray({em.emit(ix)}, dtype=jnp.int32), 0, ({d}) - 1)"
                                for ix, d in zip(st.indices, out_p.shape)
                            ]
                            contrib = f"jnp.where({eff_m}, jnp.asarray({vc}, dtype=jnp.float32), jnp.float32(0.0))"
                            lines.append(
                                f"{cur_ind}_acc_out_{st.target} = _acc_out_{st.target}.at[{', '.join(idx_cs)}].add({contrib})"
                            )
                    else:
                        raise BeanCompileError(f"Pallas elementwise unsupported stmt {type(st).__name__}")
            finally:
                em.indent = prev_ind
                em.active_mask_expr = prev_act

        _emit_1d_stmts(cls.body_stmts, None)
        for p, mode, _ in out_meta:
            if mode == "atomic_part":
                lines.append(f"        {p.name}_ref[0, ...] = _acc_out_{p.name}")

    else:
        # N-D Elementwise: batch_pars + 2D tiled (par_m, par_n)
        batch_pars = pars[:-2]
        par_m, par_n = pars[-2], pars[-1]
        lines.append(f"    _bm = {_tile_dim_expr(par_m.bound, min(sched.block_m, 64), sched, is_row_tpu=True)}")
        raw_bn_expr = _tile_dim_expr(par_n.bound, max(sched.block_n, 128) if sched.backend == 'mosaic_tpu' else min(sched.block_n, 128), sched, is_row_tpu=False)
        if use_warp_lut:
            lines.append(f"    _bn = _round_up({raw_bn_expr}, 32)")
        else:
            lines.append(f"    _bn = {raw_bn_expr}")
        lines.append(f"    _m_pad = {_pad_dim_expr(par_m.bound, '_bm', sched, tpu_min_align=8)}")
        lines.append(f"    _n_pad = {_pad_dim_expr(par_n.bound, '_bn', sched, tpu_min_align=128)}")
        grid_dims = [p.bound for p in batch_pars] + ["_cdiv(_m_pad, _bm)", "_cdiv(_n_pad, _bn)"]
        grid_arity = len(grid_dims)
        lines.append(f"    _grid = ({', '.join(grid_dims)})")

        lam_args = [f"_g{i}" for i in range(grid_arity)]
        lam_hdr = f"lambda {', '.join(lam_args)}"
        batch_var_to_g = {bp.var: f"_g{i}" for i, bp in enumerate(batch_pars)}
        gm_arg, gn_arg = f"_g{grid_arity - 2}", f"_g{grid_arity - 1}"

        in_spec_lines = []
        in_arg_names = []
        direct_in_exprs = {}
        for p in tensor_inputs:
            ixs = ix_by_tensor.get(p.name, [])
            b_vars = [bp.var for bp in batch_pars]
            if (
                len(p.shape) == len(pars)
                and bool(ixs)
                and all(_is_direct_var_list(ix.indices, b_vars + [par_m.var, par_n.var]) for ix in ixs)
            ):
                pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_m_pad", "_n_pad"]) + ")"
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_bm", "_bn"]) + ")"
                b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + [gm_arg, gn_arg]) + ")"
                in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                direct_in_exprs[p.name] = f"{p.name}_ref[...]"
            elif (
                len(p.shape) == 1
                and p.shape[0] == par_m.bound
                and bool(ixs)
                and all(_is_direct_var_list(ix.indices, [par_m.var]) for ix in ixs)
            ):
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_m_pad,))")
                in_spec_lines.append(f"        pl.BlockSpec((_bm,), {lam_hdr}: ({gm_arg},)),")
                direct_in_exprs[p.name] = f"{p.name}_ref[...][:, None]"
            elif (
                len(p.shape) == 1
                and p.shape[0] == par_n.bound
                and bool(ixs)
                and all(_is_direct_var_list(ix.indices, [par_n.var]) for ix in ixs)
            ):
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_n_pad,))")
                in_spec_lines.append(f"        pl.BlockSpec((_bn,), {lam_hdr}: ({gn_arg},)),")
                direct_in_exprs[p.name] = f"{p.name}_ref[...][None, :]"
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(
                    f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros}{',' if len(p.shape) == 1 else ''})),"
                )
            in_arg_names.append(f"_{p.name}_p")

        out_struct_lines = []
        out_spec_lines = []
        out_meta = []
        b_vars = [bp.var for bp in batch_pars]
        for p in tp.program.outputs:
            dt_s = _BEAN_TO_JNP_STR[p.dtype]
            sts = stores_by_out.get(p.name, [])
            is_direct = (
                p.name not in atomic_outs
                and len(p.shape) == len(pars)
                and bool(sts)
                and all(_is_direct_var_list(st.indices, b_vars + [par_m.var, par_n.var]) for st in sts)
            )
            if is_direct:
                pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_m_pad", "_n_pad"]) + ")"
                b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_bm", "_bn"]) + ")"
                b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + [gm_arg, gn_arg]) + ")"
                out_struct_lines.append(f"        jax.ShapeDtypeStruct({pad_sh}, {dt_s}),")
                out_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                out_meta.append((p, "direct", True))
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_full_sh = {sh_s}")
                g_ones = ", ".join("1" for _ in range(grid_arity))
                zeros = ", ".join("0" for _ in p.shape)
                out_struct_lines.append(f"        jax.ShapeDtypeStruct(_grid + _{p.name}_full_sh, jnp.float32),")
                out_spec_lines.append(
                    f"        pl.BlockSpec(({g_ones},) + _{p.name}_full_sh, {lam_hdr}: ({', '.join(lam_args)}, {zeros})),"
                )
                out_meta.append((p, "atomic_part", False))

        ref_params = [f"{p.name}_ref" for p in tensor_inputs] + [f"{p.name}_ref" for p in tp.program.outputs]
        lines.append(f"    def _{kernel_name}_pallas_kernel({', '.join(ref_params)}):")
        var_map: Dict[str, str] = {}
        for i, bp in enumerate(batch_pars):
            lines.append(f"        {bp.var} = jnp.asarray(pl.program_id({i}), dtype=jnp.int32)")
            var_map[bp.var] = bp.var
        lines.append(f"        _pid_m = pl.program_id({grid_arity - 2})")
        lines.append(f"        _pid_n = pl.program_id({grid_arity - 1})")
        lines.append("        _offs_m = _pid_m * _bm + jnp.arange(_bm, dtype=jnp.int32)")
        lines.append("        _offs_n = _pid_n * _bn + jnp.arange(_bn, dtype=jnp.int32)")
        lines.append(f"        _mask_mn = (_offs_m[:, None] < {par_m.bound}) & (_offs_n[None, :] < {par_n.bound})")
        var_map[par_m.var] = "_offs_m[:, None]"
        var_map[par_n.var] = "_offs_n[None, :]"

        em = _PallasExprEmitter(
            tp,
            var_map,
            direct_tensor_exprs=direct_in_exprs,
            extra_lines=lines,
            indent="        ",
            warp_lut_mode="2d",
            warp_lut_tile_off="(_pid_n * _bn)",
            warp_lut_r_bound=par_n.bound,
            warp_lut_tile_shape=("_bm", "_bn"),
            active_mask_expr="_mask_mn",
        )
        out_mode_map = {p.name: mode for p, mode, _ in out_meta}
        for p, mode, _ in out_meta:
            if mode == "atomic_part":
                lines.append(f"        _acc_out_{p.name} = jnp.zeros(_{p.name}_full_sh, dtype=jnp.float32)")

        wt_ctr_nd = [0]

        def _scan_body_stores_nd(ss: Sequence[Stmt]) -> Tuple[List[str], List[str]]:
            d_outs: List[str] = []
            a_outs: List[str] = []
            def _walk_s(sub: Sequence[Stmt]) -> None:
                for x in sub:
                    if isinstance(x, StoreStmt):
                        if out_mode_map[x.target] == "direct":
                            if x.target not in d_outs:
                                d_outs.append(x.target)
                        elif x.target not in a_outs:
                            a_outs.append(x.target)
                    elif isinstance(x, WhileTileStmt):
                        _walk_s(x.body)
                    elif isinstance(x, IfStmt):
                        _walk_s(x.then_body)
                        _walk_s(x.else_body)
            _walk_s(ss)
            return d_outs, a_outs

        def _emit_nd_stmts(
            stmts: Sequence[Stmt],
            active_pred: Optional[str],
            cur_ind: str = "        ",
            dir_carry_map: Optional[Dict[str, str]] = None,
        ) -> None:
            prev_ind = em.indent
            prev_act = em.active_mask_expr
            em.indent = cur_ind
            em.active_mask_expr = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"
            try:
                for st in stmts:
                    if isinstance(st, LetStmt):
                        vc = em.emit(st.rhs)
                        lines.append(f"{cur_ind}_v_{st.targets[0]} = {vc}")
                        em.var_map[st.targets[0]] = f"_v_{st.targets[0]}"
                    elif isinstance(st, IfStmt):
                        cc = em.emit(st.cond)
                        cn = em._fresh("_ifc")
                        lines.append(f"{cur_ind}{cn} = ({cc})")
                        tp_p = cn if active_pred is None else f"jnp.logical_and({active_pred}, {cn})"
                        saved = dict(em.var_map)
                        _emit_nd_stmts(st.then_body, tp_p, cur_ind, dir_carry_map)
                        em.var_map = saved
                        if st.else_body:
                            ep_p = f"jnp.logical_not({cn})" if active_pred is None else f"jnp.logical_and({active_pred}, jnp.logical_not({cn}))"
                            saved2 = dict(em.var_map)
                            _emit_nd_stmts(st.else_body, ep_p, cur_ind, dir_carry_map)
                            em.var_map = saved2
                    elif isinstance(st, WhileTileStmt):
                        wt_ctr_nd[0] += 1
                        wid = wt_ctr_nd[0]
                        wt_iter_var = getattr(st, "iter_var", None)
                        wt_carry_inits = list(getattr(st, "carry_inits", ()) or ())
                        wt_carry_updates = list(getattr(st, "carry_updates", ()) or ())
                        d_outs, a_outs = _scan_body_stores_nd(st.body)
                        init_act_expr = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"
                        lines.append(f"{cur_ind}_wt_act_init_{wid} = jnp.broadcast_to(jnp.asarray({init_act_expr}, dtype=jnp.bool_), (_bm, _bn))")
                        init_parts: List[str] = [f"_wt_act_init_{wid}"]
                        body_unpack: List[str] = [f"_wt_act_{wid}"]
                        carry_names: List[Tuple[str, str]] = []
                        for cname, cinit in wt_carry_inits:
                            ic = em.emit(cinit)
                            ci_v = f"_wt_ci_{wid}_{cname}"
                            cv = f"_wt_c_{wid}_{cname}"
                            lines.append(f"{cur_ind}{ci_v} = jnp.broadcast_to(jnp.asarray({ic}), (_bm, _bn))")
                            init_parts.append(ci_v)
                            body_unpack.append(cv)
                            carry_names.append((cname, cv))
                        inner_dir_map: Dict[str, str] = dict(dir_carry_map or {})
                        for do in d_outs:
                            if dir_carry_map and do in dir_carry_map:
                                init_parts.append(dir_carry_map[do])
                            else:
                                sdt = _store_src_dtype_str(tp.output_map[do].dtype)
                                lines.append(f"{cur_ind}_wt_do_init_{wid}_{do} = jnp.zeros((_bm, _bn), dtype={sdt})")
                                init_parts.append(f"_wt_do_init_{wid}_{do}")
                            dv = f"_wt_do_{wid}_{do}"
                            body_unpack.append(dv)
                            inner_dir_map[do] = dv
                        for ao in a_outs:
                            init_parts.append(f"_acc_out_{ao}")
                            body_unpack.append(f"_acc_out_{ao}")

                        lines.append(f"{cur_ind}def _wt_body_{wid}(_wt_idx_{wid}, _wt_carry_{wid}):")
                        bind = cur_ind + "    "
                        if len(body_unpack) == 1:
                            lines.append(f"{bind}({body_unpack[0]},) = _wt_carry_{wid}")
                        else:
                            lines.append(f"{bind}{', '.join(body_unpack)} = _wt_carry_{wid}")
                        saved_vm = dict(em.var_map)
                        if wt_iter_var:
                            em.var_map[wt_iter_var] = f"jnp.asarray(_wt_idx_{wid}, dtype=jnp.int32)"
                        for cname, cv in carry_names:
                            em.var_map[cname] = cv
                        em.indent = bind
                        em.active_mask_expr = f"_wt_act_{wid}"
                        cc = em.emit(st.cond)
                        lines.append(f"{bind}_wt_cond_{wid} = jnp.broadcast_to(jnp.asarray({cc}, dtype=jnp.bool_), (_bm, _bn))")
                        lines.append(f"{bind}_wt_act_{wid} = jnp.logical_and(_wt_act_{wid}, _wt_cond_{wid})")
                        _emit_nd_stmts(st.body, f"_wt_act_{wid}", bind, inner_dir_map)
                        em.indent = bind
                        em.active_mask_expr = f"_wt_act_{wid}"
                        upd_map = dict(wt_carry_updates)
                        nxt_pairs: List[Tuple[str, str]] = []
                        for cname, cv in carry_names:
                            if cname in upd_map:
                                uc = em.emit(upd_map[cname])
                                nv = f"_wt_u_{wid}_{cname}"
                                lines.append(f"{bind}{nv} = jnp.broadcast_to(jnp.asarray({uc}, dtype={cv}.dtype), (_bm, _bn))")
                                nxt_pairs.append((cv, nv))
                        for cv, nv in nxt_pairs:
                            lines.append(f"{bind}{cv} = jnp.where(_wt_act_{wid}, {nv}, {cv})")
                        ret_s = "(" + ", ".join(body_unpack) + ("," if len(body_unpack) == 1 else "") + ")"
                        lines.append(f"{bind}return {ret_s}")
                        em.var_map = saved_vm
                        em.indent = cur_ind
                        em.active_mask_expr = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"

                        init_s = "(" + ", ".join(init_parts) + ("," if len(init_parts) == 1 else "") + ")"
                        lines.append(f"{cur_ind}_wt_res_{wid} = lax.fori_loop(0, {int(st.max_iters)}, _wt_body_{wid}, {init_s})")
                        fin_unpack: List[str] = [f"_wt_act_fin_{wid}"]
                        for cname, _cv in carry_names:
                            fv = f"_wt_fin_{wid}_{cname}"
                            fin_unpack.append(fv)
                            em.var_map[cname] = fv
                        for do in d_outs:
                            if dir_carry_map and do in dir_carry_map:
                                fin_unpack.append(dir_carry_map[do])
                            else:
                                fin_unpack.append(f"_wt_do_fin_{wid}_{do}")
                        for ao in a_outs:
                            fin_unpack.append(f"_acc_out_{ao}")
                        if len(fin_unpack) == 1:
                            lines.append(f"{cur_ind}({fin_unpack[0]},) = _wt_res_{wid}")
                        else:
                            lines.append(f"{cur_ind}{', '.join(fin_unpack)} = _wt_res_{wid}")
                        for do in d_outs:
                            if not (dir_carry_map and do in dir_carry_map):
                                lines.append(f"{cur_ind}{do}_ref[...] = _bean_store_cast(_wt_do_fin_{wid}_{do}, {do}_ref.dtype)")
                    elif isinstance(st, StoreStmt):
                        out_p = tp.output_map[st.target]
                        vc = em.emit(st.rhs)
                        eff_m = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"
                        sdt = _store_src_dtype_str(out_p.dtype)
                        zlit = _store_zero_lit(out_p.dtype)
                        if out_mode_map[st.target] == "direct":
                            val_tile = f"jnp.broadcast_to(jnp.asarray({vc}, dtype={sdt}), (_bm, _bn))"
                            if dir_carry_map and st.target in dir_carry_map:
                                dv = dir_carry_map[st.target]
                                lines.append(f"{cur_ind}{dv} = jnp.where({eff_m}, {val_tile}, {dv})")
                            else:
                                if active_pred is not None:
                                    val_tile = f"jnp.where({eff_m}, {val_tile}, {zlit})"
                                lines.append(f"{cur_ind}{st.target}_ref[...] = _bean_store_cast({val_tile}, {st.target}_ref.dtype)")
                        else:
                            idx_cs = [
                                f"jnp.clip(jnp.asarray({em.emit(ix)}, dtype=jnp.int32), 0, ({d}) - 1)"
                                for ix, d in zip(st.indices, out_p.shape)
                            ]
                            contrib = f"jnp.where({eff_m}, jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm, _bn)), jnp.float32(0.0))"
                            lines.append(
                                f"{cur_ind}_acc_out_{st.target} = _acc_out_{st.target}.at[{', '.join(idx_cs)}].add({contrib})"
                            )
                    else:
                        raise BeanCompileError(f"Pallas N-D elementwise unsupported stmt {type(st).__name__}")
            finally:
                em.indent = prev_ind
                em.active_mask_expr = prev_act

        _emit_nd_stmts(cls.body_stmts, None)
        g_zeros = ", ".join("0" for _ in range(grid_arity))
        for p, mode, _ in out_meta:
            if mode == "atomic_part":
                lines.append(f"        {p.name}_ref[{g_zeros}, ...] = _acc_out_{p.name}")

    # Emit pallas_call & unpadding
    lines.append("    _in_specs = [")
    lines.extend(in_spec_lines)
    lines.append("    ]")
    lines.append("    _out_specs = [")
    lines.extend(out_spec_lines)
    lines.append("    ]")
    lines.append("    _out_shape = [")
    lines.extend(out_struct_lines)
    lines.append("    ]")
    cp_arg = _compiler_params_arg(sched, grid_arity)
    lines.append(
        f"    _raw_outs = pl.pallas_call(_{kernel_name}_pallas_kernel, "
        f"out_shape=_out_shape, grid=_grid, in_specs=_in_specs, out_specs=_out_specs, "
        f"interpret=_interpret{cp_arg})({', '.join(in_arg_names)})"
    )

    ret_names: List[str] = []
    for oi, (p, mode, _is_dir) in enumerate(out_meta):
        log_sh = "(" + ", ".join(p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        dt_s = _BEAN_TO_JNP_STR[p.dtype]
        if mode == "atomic_part":
            red_axes = "(" + ", ".join(str(a) for a in range(grid_arity)) + ("," if grid_arity == 1 else "") + ")"
            lines.append(f"    {p.name} = _bean_store_cast(_unpad_to_shape(jnp.sum(_raw_outs[{oi}], axis={red_axes}), {log_sh}), {dt_s})")
        else:
            lines.append(f"    {p.name} = _unpad_to_shape(_raw_outs[{oi}], {log_sh})")
        ret_names.append(p.name)

    if len(ret_names) == 1:
        lines.append(f"    return {ret_names[0]}")
    else:
        lines.append(f"    return ({', '.join(ret_names)})")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 6. Class 2: Row Reduction & Normalisation Emitter (`row_block`)
# ============================================================================

def _monoid_init_entries(comp: str, row_dim_s: str) -> List[Tuple[str, str]]:
    """Return list of `(init_expr, dtype_str)` pairs per state slot of monoid component `comp`."""
    if comp == "Sum":
        return [(f"jnp.zeros(({row_dim_s},), dtype=jnp.float32)", "jnp.float32")]
    if comp == "Prod":
        return [(f"jnp.ones(({row_dim_s},), dtype=jnp.float32)", "jnp.float32")]
    if comp == "Max":
        return [(f"jnp.full(({row_dim_s},), jnp.float32(-jnp.inf), dtype=jnp.float32)", "jnp.float32")]
    if comp == "Min":
        return [(f"jnp.full(({row_dim_s},), jnp.float32(jnp.inf), dtype=jnp.float32)", "jnp.float32")]
    if comp == "OnlineLSE":
        return [
            (f"jnp.full(({row_dim_s},), jnp.float32(-jnp.inf), dtype=jnp.float32)", "jnp.float32"),
            (f"jnp.zeros(({row_dim_s},), dtype=jnp.float32)", "jnp.float32"),
        ]
    if comp == "Welford":
        return [
            (f"jnp.zeros(({row_dim_s},), dtype=jnp.float32)", "jnp.float32"),
            (f"jnp.zeros(({row_dim_s},), dtype=jnp.float32)", "jnp.float32"),
            (f"jnp.zeros(({row_dim_s},), dtype=jnp.float32)", "jnp.float32"),
        ]
    if comp == "ArgMin":
        return [
            (f"jnp.full(({row_dim_s},), jnp.float32(jnp.inf), dtype=jnp.float32)", "jnp.float32"),
            (f"jnp.zeros(({row_dim_s},), dtype=jnp.int32)", "jnp.int32"),
        ]
    if comp == "ArgMax":
        return [
            (f"jnp.full(({row_dim_s},), jnp.float32(-jnp.inf), dtype=jnp.float32)", "jnp.float32"),
            (f"jnp.zeros(({row_dim_s},), dtype=jnp.int32)", "jnp.int32"),
        ]
    if comp == "Entropy":
        return [
            (f"jnp.full(({row_dim_s},), jnp.float32(-jnp.inf), dtype=jnp.float32)", "jnp.float32"),
            (f"jnp.zeros(({row_dim_s},), dtype=jnp.float32)", "jnp.float32"),
            (f"jnp.zeros(({row_dim_s},), dtype=jnp.float32)", "jnp.float32"),
        ]
    raise BeanCompileError(f"Pallas row-block emitter: unsupported monoid component {comp!r}")


def _emit_monoid_block_update(
    lines: List[str],
    ind: str,
    comp: str,
    state_vars: Sequence[str],
    val_var: str,
    eff_mask: str,
    offs_expr: str,
    tag: str,
) -> List[str]:
    """Emit axis=1 block-reduction update for monoid component `comp`; return updated var names."""
    if comp == "Sum":
        s = state_vars[0]
        lines.append(f"{ind}{s} = ({s} + jnp.sum(jnp.where({eff_mask}, {val_var}, jnp.float32(0.0)), axis=1)).astype(jnp.float32)")
        return [s]
    if comp == "Prod":
        p = state_vars[0]
        lines.append(f"{ind}{p} = ({p} * jnp.prod(jnp.where({eff_mask}, {val_var}, jnp.float32(1.0)), axis=1)).astype(jnp.float32)")
        return [p]
    if comp == "Max":
        m = state_vars[0]
        lines.append(f"{ind}{m} = jnp.maximum({m}, jnp.max(jnp.where({eff_mask}, {val_var}, jnp.float32(-jnp.inf)), axis=1)).astype(jnp.float32)")
        return [m]
    if comp == "Min":
        m = state_vars[0]
        lines.append(f"{ind}{m} = jnp.minimum({m}, jnp.min(jnp.where({eff_mask}, {val_var}, jnp.float32(jnp.inf)), axis=1)).astype(jnp.float32)")
        return [m]
    if comp == "OnlineLSE":
        mv, lv = state_vars[0], state_vars[1]
        lines.extend([
            f"{ind}_{tag}_bm = jnp.max(jnp.where({eff_mask}, {val_var}, jnp.float32(-jnp.inf)), axis=1)",
            f"{ind}_{tag}_nm = jnp.maximum({mv}, _{tag}_bm)",
            f"{ind}_{tag}_sm = jnp.where(_{tag}_nm == -jnp.inf, jnp.float32(0.0), _{tag}_nm)",
            f"{ind}_{tag}_a = jnp.where({mv} == -jnp.inf, jnp.float32(0.0), jnp.exp({mv} - _{tag}_sm))",
            f"{ind}_{tag}_bl = jnp.sum(jnp.where({eff_mask}, jnp.exp({val_var} - _{tag}_sm[:, None]), jnp.float32(0.0)), axis=1)",
            f"{ind}{lv} = ({lv} * _{tag}_a + _{tag}_bl).astype(jnp.float32)",
            f"{ind}{mv} = _{tag}_nm.astype(jnp.float32)",
        ])
        return [mv, lv]
    if comp == "Welford":
        cv, mv, qv = state_vars[0], state_vars[1], state_vars[2]
        lines.extend([
            f"{ind}_{tag}_bc = jnp.sum(jnp.where({eff_mask}, jnp.float32(1.0), jnp.float32(0.0)), axis=1)",
            f"{ind}_{tag}_bs = jnp.sum(jnp.where({eff_mask}, {val_var}, jnp.float32(0.0)), axis=1)",
            f"{ind}_{tag}_bmu = jnp.where(_{tag}_bc > 0.0, _{tag}_bs / jnp.where(_{tag}_bc > 0.0, _{tag}_bc, jnp.float32(1.0)), jnp.float32(0.0))",
            f"{ind}_{tag}_bd = {val_var} - _{tag}_bmu[:, None]",
            f"{ind}_{tag}_bq = jnp.sum(jnp.where({eff_mask}, _{tag}_bd * _{tag}_bd, jnp.float32(0.0)), axis=1)",
            f"{ind}_{tag}_nc = {cv} + _{tag}_bc",
            f"{ind}_{tag}_dd = _{tag}_bmu - {mv}",
            f"{ind}_{tag}_invnc = jnp.where(_{tag}_nc > 0.0, jnp.float32(1.0) / jnp.where(_{tag}_nc > 0.0, _{tag}_nc, jnp.float32(1.0)), jnp.float32(0.0))",
            f"{ind}{mv} = jnp.where(_{tag}_bc > 0.0, {mv} + _{tag}_dd * _{tag}_bc * _{tag}_invnc, {mv}).astype(jnp.float32)",
            f"{ind}{qv} = jnp.where(_{tag}_bc > 0.0, {qv} + _{tag}_bq + _{tag}_dd * _{tag}_dd * {cv} * _{tag}_bc * _{tag}_invnc, {qv}).astype(jnp.float32)",
            f"{ind}{cv} = _{tag}_nc.astype(jnp.float32)",
        ])
        return [cv, mv, qv]
    if comp == "ArgMin":
        vv, iv = state_vars[0], state_vars[1]
        lines.extend([
            f"{ind}_{tag}_any = jnp.any({eff_mask}, axis=1)",
            f"{ind}_{tag}_bv = jnp.min(jnp.where({eff_mask}, {val_var}, jnp.float32(jnp.inf)), axis=1)",
            f"{ind}_{tag}_bi = jnp.min(jnp.where({eff_mask} & ({val_var} == _{tag}_bv[:, None]), {offs_expr}[None, :], jnp.int32(2147483647)), axis=1)",
            f"{ind}_{tag}_tk = _{tag}_any & ((_{tag}_bv < {vv}) | ((_{tag}_bv == {vv}) & (_{tag}_bi < {iv})))",
            f"{ind}{vv} = jnp.where(_{tag}_tk, _{tag}_bv, {vv}).astype(jnp.float32)",
            f"{ind}{iv} = jnp.where(_{tag}_tk, _{tag}_bi, {iv}).astype(jnp.int32)",
        ])
        return [vv, iv]
    if comp == "ArgMax":
        vv, iv = state_vars[0], state_vars[1]
        lines.extend([
            f"{ind}_{tag}_any = jnp.any({eff_mask}, axis=1)",
            f"{ind}_{tag}_bv = jnp.max(jnp.where({eff_mask}, {val_var}, jnp.float32(-jnp.inf)), axis=1)",
            f"{ind}_{tag}_bi = jnp.min(jnp.where({eff_mask} & ({val_var} == _{tag}_bv[:, None]), {offs_expr}[None, :], jnp.int32(2147483647)), axis=1)",
            f"{ind}_{tag}_tk = _{tag}_any & ((_{tag}_bv > {vv}) | ((_{tag}_bv == {vv}) & (_{tag}_bi < {iv})))",
            f"{ind}{vv} = jnp.where(_{tag}_tk, _{tag}_bv, {vv}).astype(jnp.float32)",
            f"{ind}{iv} = jnp.where(_{tag}_tk, _{tag}_bi, {iv}).astype(jnp.int32)",
        ])
        return [vv, iv]
    if comp == "Entropy":
        mv, lv, ev = state_vars[0], state_vars[1], state_vars[2]
        lines.extend([
            f"{ind}_{tag}_bm = jnp.max(jnp.where({eff_mask}, {val_var}, jnp.float32(-jnp.inf)), axis=1)",
            f"{ind}_{tag}_nm = jnp.maximum({mv}, _{tag}_bm)",
            f"{ind}_{tag}_sm = jnp.where(_{tag}_nm == -jnp.inf, jnp.float32(0.0), _{tag}_nm)",
            f"{ind}_{tag}_a = jnp.where({mv} == -jnp.inf, jnp.float32(0.0), jnp.exp({mv} - _{tag}_sm))",
            f"{ind}_{tag}_w = jnp.where({eff_mask}, jnp.exp({val_var} - _{tag}_sm[:, None]), jnp.float32(0.0))",
            f"{ind}_{tag}_bl = jnp.sum(_{tag}_w, axis=1)",
            f"{ind}_{tag}_be = jnp.sum(jnp.where({eff_mask}, _{tag}_w * {val_var}, jnp.float32(0.0)), axis=1)",
            f"{ind}{lv} = ({lv} * _{tag}_a + _{tag}_bl).astype(jnp.float32)",
            f"{ind}{ev} = ({ev} * _{tag}_a + _{tag}_be).astype(jnp.float32)",
            f"{ind}{mv} = _{tag}_nm.astype(jnp.float32)",
        ])
        return [mv, lv, ev]
    raise BeanCompileError(f"Pallas emitter: unsupported monoid component {comp!r}")


def _emit_pallas_row_block(
    tp: TypedProgram,
    cls: TileProgramIR,
    kernel_name: str,
    sched: PallasSchedule,
) -> str:
    lines = _emit_module_header(tp, cls, sched)
    run_lines, tensor_inputs, _scalar_inputs = _emit_run_signature_and_prolog(tp, kernel_name, sched)
    lines.extend(run_lines)

    pars = cls.outer_pars
    outer_vars = [p.var for p in pars]
    outer_bounds = [p.bound for p in pars]
    host_rows = " * ".join(outer_bounds)

    # Collect inner fold & par bounds
    early_terms = [f"{p.bound} <= 0" for p in pars]
    for _st, fld, _mi in cls.folds:
        if not fld.bound.isdigit():
            early_terms.append(f"{fld.bound} <= 0")
    lines.extend(_emit_empty_early_return(tp, " or ".join(dict.fromkeys(early_terms))))

    # Determine row tile size (BM_r = 8 on mosaic_tpu with tpu_align_8x128, else 1)
    single_outer = len(pars) == 1
    use_warp_lut_rb = _program_uses_warp_lut(tp)
    if sched.backend == "mosaic_tpu" and sched.tpu_align_8x128:
        lines.append("    _bm_r = 8")
        lines.append("    _bs = " + str(max(128, ((int(sched.block_size) + 127) // 128) * 128)))
    else:
        lines.append("    _bm_r = 1")
        bs_val = max(1, int(sched.block_size))
        if use_warp_lut_rb:
            bs_val = max(32, ((bs_val + 31) // 32) * 32)
        lines.append(f"    _bs = {bs_val}")

    lines.append(f"    _num_rows = {host_rows}")
    if single_outer:
        lines.append(f"    _rows_pad = _round_up(_num_rows, _bm_r)")
        lines.append("    _grid = (_cdiv(_rows_pad, _bm_r),)")
    else:
        lines.append("    _rows_pad = _round_up(_num_rows, _bm_r)")
        lines.append("    _grid = (_cdiv(_rows_pad, _bm_r),)")
    grid_arity = 1

    # Inspect input and output access patterns
    all_ix: List[IndexExpr] = []
    for st in cls.body_stmts:
        _collect_index_exprs_in_stmt(st, all_ix)
    ix_by_tensor: Dict[str, List[IndexExpr]] = {}
    for ix in all_ix:
        ix_by_tensor.setdefault(ix.tensor, []).append(ix)

    atomic_outs = _collect_atomic_outputs(cls.body_stmts)
    all_stores: List[StoreStmt] = []

    def _gather_stores(ss: Sequence[Stmt]) -> None:
        for st in ss:
            if isinstance(st, StoreStmt):
                all_stores.append(st)
            elif isinstance(st, ParStmt):
                _gather_stores(st.body)
            elif isinstance(st, WhileTileStmt):
                _gather_stores(st.body)
            elif isinstance(st, IfStmt):
                _gather_stores(st.then_body)
                _gather_stores(st.else_body)

    _gather_stores(cls.body_stmts)
    stores_by_out: Dict[str, List[StoreStmt]] = {}
    for st in all_stores:
        stores_by_out.setdefault(st.target, []).append(st)

    # Plan input BlockSpecs:
    # - `row_2d`: 2D tensor [R, C] indexed on axis 0 by `pars[0].var` when single_outer -> BlockSpec((_bm_r, C_pad), lambda r: (r, 0))
    # - `full`: general fallback -> BlockSpec(shape, lambda r: (0, ...))
    in_spec_lines: List[str] = []
    in_arg_names: List[str] = []
    in_modes: Dict[str, str] = {}
    for p in tensor_inputs:
        ixs = ix_by_tensor.get(p.name, [])
        if (
            single_outer
            and len(p.shape) == 2
            and p.shape[0] == pars[0].bound
            and bool(ixs)
            and all(isinstance(ix.indices[0], VarRef) and ix.indices[0].name == pars[0].var for ix in ixs)
        ):
            c_dim = p.shape[1]
            c_pad_var = f"_{p.name}_c_pad"
            lines.append(f"    {c_pad_var} = _round_up({c_dim}, _bs)")
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_rows_pad, {c_pad_var}))")
            in_spec_lines.append(f"        pl.BlockSpec((_bm_r, {c_pad_var}), lambda _r: (_r, 0)),")
            in_modes[p.name] = "row_2d"
        else:
            sh_s = _tpu_full_shape_expr(p.shape, sched)
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
            zeros = ", ".join("0" for _ in p.shape)
            in_spec_lines.append(
                f"        pl.BlockSpec(_{p.name}_p.shape, lambda _r: ({zeros}{',' if len(p.shape) == 1 else ''})),"
            )
            in_modes[p.name] = "full"
        in_arg_names.append(f"_{p.name}_p")

    # Plan output BlockSpecs
    out_struct_lines: List[str] = []
    out_spec_lines: List[str] = []
    # out_meta: (param, mode: 'row_1d'|'row_2d'|'atomic_1d'|'partial_grid')
    out_meta: List[Tuple[Param, str]] = []
    for p in tp.program.outputs:
        dt_s = _BEAN_TO_JNP_STR[p.dtype]
        sts = stores_by_out.get(p.name, [])
        if (
            single_outer
            and p.name not in atomic_outs
            and len(p.shape) == 1
            and p.shape[0] == pars[0].bound
            and bool(sts)
            and all(_is_direct_var_list(st.indices, [pars[0].var]) for st in sts)
        ):
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_rows_pad,), {dt_s}),")
            out_spec_lines.append("        pl.BlockSpec((_bm_r,), lambda _r: (_r,)),")
            out_meta.append((p, "row_1d"))
        elif (
            single_outer
            and p.name not in atomic_outs
            and len(p.shape) == 2
            and p.shape[0] == pars[0].bound
            and bool(sts)
            and all(isinstance(st.indices[0], VarRef) and st.indices[0].name == pars[0].var for st in sts)
        ):
            c_pad_var = f"_{p.name}_c_pad"
            lines.append(f"    {c_pad_var} = _round_up({p.shape[1]}, _bs)")
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_rows_pad, {c_pad_var}), {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec((_bm_r, {c_pad_var}), lambda _r: (_r, 0)),")
            out_meta.append((p, "row_2d"))
        elif (
            p.name in atomic_outs
            and len(p.shape) == 1
            and bool(sts)
        ):
            d_pad_var = f"_{p.name}_d_pad"
            lines.append(f"    {d_pad_var} = _round_up({p.shape[0]}, _bs)")
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_grid[0], {d_pad_var}), jnp.float32),")
            out_spec_lines.append(f"        pl.BlockSpec((1, {d_pad_var}), lambda _r: (_r, 0)),")
            out_meta.append((p, "atomic_1d"))
        else:
            sh_s = _tpu_full_shape_expr(p.shape, sched)
            lines.append(f"    _{p.name}_full_sh = {sh_s}")
            zeros = ", ".join("0" for _ in p.shape)
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_grid[0],) + _{p.name}_full_sh, jnp.float32),")
            out_spec_lines.append(f"        pl.BlockSpec((1,) + _{p.name}_full_sh, lambda _r: (_r, {zeros})),")
            out_meta.append((p, "partial_grid"))

    out_mode_map = {p.name: mode for p, mode in out_meta}

    # Build kernel
    ref_params = [f"{p.name}_ref" for p in tensor_inputs] + [f"{p.name}_ref" for p in tp.program.outputs]
    lines.append(f"    def _{kernel_name}_pallas_kernel({', '.join(ref_params)}):")
    lines.append("        _row_blk = pl.program_id(0)")
    lines.append("        _row_ids = _row_blk * _bm_r + jnp.arange(_bm_r, dtype=jnp.int32)")
    lines.append("        _mask_row = _row_ids < _num_rows")
    lines.append("        _local_r = jnp.arange(_bm_r, dtype=jnp.int32)")

    outer_var_map: Dict[str, str] = {}
    if single_outer:
        lines.append(f"        {pars[0].var} = _row_ids")
        outer_var_map[pars[0].var] = pars[0].var
    else:
        lines.append("        _rem = _row_ids")
        for idx_i in range(len(pars) - 1, -1, -1):
            p = pars[idx_i]
            if idx_i == 0:
                lines.append(f"        {p.var} = _rem.astype(jnp.int32)")
            else:
                lines.append(f"        {p.var} = jnp.remainder(_rem, jnp.int32({p.bound})).astype(jnp.int32)")
                lines.append(f"        _rem = jnp.floor_divide(_rem, jnp.int32({p.bound})).astype(jnp.int32)")
            outer_var_map[p.var] = p.var

    # Initialize partial_grid accumulators
    for p, mode in out_meta:
        if mode == "partial_grid":
            lines.append(f"        _part_{p.name} = jnp.zeros(_{p.name}_full_sh, dtype=jnp.float32)")

    def _build_chunk_emitter(
        inner_var: str,
        inner_offs_var: str,
        chunk_start_expr: str,
        ind: str,
        use_2d_broadcast: bool = True,
    ) -> _PallasExprEmitter:
        vm: Dict[str, str] = {}
        for k_v, v_v in outer_var_map.items():
            vm[k_v] = f"({v_v})[:, None]" if use_2d_broadcast else v_v
        vm[inner_var] = f"{inner_offs_var}[None, :]"
        direct_m: Dict[str, str] = {}
        ref_m: Dict[str, str] = {}
        for p in tensor_inputs:
            if in_modes[p.name] == "row_2d":
                # Check if all accesses in this scope are direct X[r, inner_var] or need general col indexing
                ref_m[p.name] = f"{p.name}_ref[...]"
        return _PallasExprEmitter(
            tp,
            vm,
            direct_tensor_exprs=direct_m,
            tensor_ref_exprs=ref_m,
            extra_lines=lines,
            indent=ind,
        )

    def _emit_row2d_aware(
        em: _PallasExprEmitter,
        e: Expr,
        inner_var: str,
        chunk_start_expr: str,
    ) -> str:
        """Emit expression using `pl.ds` slice on `row_2d` Refs whenever col index is directly `inner_var`,
        and safe local row indexing `_local_r[:, None]` when col index is indirect (e.g. `clamp_idx`/`wrap_idx`)."""
        # Temporarily patch row_2d tensor indexing by overriding IndexExpr dispatch cleanly via helper
        orig_emit = em.emit

        def _patched_emit(node: Expr) -> str:
            if isinstance(node, IndexExpr) and node.tensor in in_modes and in_modes[node.tensor] == "row_2d":
                param = tp.input_map[node.tensor]
                col_ix = node.indices[1]
                assert col_ix is not None
                if isinstance(col_ix, VarRef) and col_ix.name == inner_var:
                    sl = f"{node.tensor}_ref[:, pl.ds({chunk_start_expr}, _bs)]"
                    return em._cast_loaded(sl, param.dtype)
                cc = _patched_emit(col_ix)
                c_dim = param.shape[1]
                arr_s = f"{node.tensor}_ref[...]"
                return em._cast_loaded(
                    f"({arr_s})[_local_r[:, None], jnp.clip(jnp.asarray({cc}, dtype=jnp.int32), 0, ({c_dim}) - 1)]",
                    param.dtype,
                )
            return orig_emit(node)

        em.emit = _patched_emit  # type: ignore[method-assign]
        try:
            return _patched_emit(e)
        finally:
            em.emit = orig_emit  # type: ignore[method-assign]

    # Emit body statements sequentially
    for s_idx, st in enumerate(cls.body_stmts):
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            fold = st.rhs
            minfo = tp.monoids.get(fold.node_id) or parse_monoid_info(fold.monoid)
            fid = f"f{s_idx}"
            init_entries: List[Tuple[str, str]] = []
            for comp in minfo.components:
                init_entries.extend(_monoid_init_entries(comp, "_bm_r"))

            init_tuple_s = "(" + ", ".join(ie for ie, _ in init_entries) + ("," if len(init_entries) == 1 else "") + ")"
            lines.append(f"        _{fid}_nblk = _cdiv({fold.bound}, _bs)")
            lines.append(f"        def _{fid}_body(_ci, _carry):")
            c_names = [f"_{fid}_s{i}" for i in range(len(st.targets))]
            if len(c_names) == 1:
                lines.append(f"            ({c_names[0]},) = _carry")
            else:
                lines.append(f"            {', '.join(c_names)} = _carry")
            lines.append("            _c0 = _ci * _bs")
            lines.append("            _offs = _c0 + jnp.arange(_bs, dtype=jnp.int32)")
            lines.append(f"            _fmask = _offs < {fold.bound}")

            f_em = _build_chunk_emitter(fold.var, "_offs", "_c0", "            ")
            absent_lets: Dict[str, Expr] = {}
            for bst in fold.body_stmts:
                if isinstance(bst, LetStmt):
                    if len(bst.targets) == 1 and _expr_contains_absent(bst.rhs, absent_lets):
                        absent_lets[bst.targets[0]] = bst.rhs
                        continue
                    vc = _emit_row2d_aware(f_em, bst.rhs, fold.var, "_c0")
                    lines.append(f"            _{fid}_{bst.targets[0]} = {vc}")
                    f_em.var_map[bst.targets[0]] = f"_{fid}_{bst.targets[0]}"

            comp_inputs: List[Expr] = (
                [fold.result] if minfo.input_arity == 1 else list(fold.result.elems)  # type: ignore[attr-defined]
            )
            pos = 0
            for ci, comp in enumerate(minfo.components):
                raw_e = comp_inputs[ci]
                act_cond, inner_e = _unwrap_absent_in_fold(raw_e, absent_lets)
                val_c = _emit_row2d_aware(f_em, inner_e, fold.var, "_c0")
                if act_cond is not None:
                    cc = _emit_row2d_aware(f_em, act_cond, fold.var, "_c0")
                    eff_m = f"(_fmask[None, :] & ({cc}))"
                else:
                    eff_m = "jnp.broadcast_to(_fmask[None, :], (_bm_r, _bs))"
                v_nm = f"_{fid}_v{ci}"
                lines.append(f"            {v_nm} = jnp.broadcast_to(jnp.asarray({val_c}, dtype=jnp.float32), (_bm_r, _bs))")
                n_slots = len(_monoid_init_entries(comp, "_bm_r"))
                _emit_monoid_block_update(
                    lines,
                    "            ",
                    comp,
                    c_names[pos : pos + n_slots],
                    v_nm,
                    eff_m,
                    "_offs",
                    f"{fid}_c{ci}",
                )
                pos += n_slots

            ret_t = "(" + ", ".join(c_names) + ("," if len(c_names) == 1 else "") + ")"
            lines.append(f"            return {ret_t}")
            lines.append(f"        _{fid}_res = lax.fori_loop(0, _{fid}_nblk, _{fid}_body, {init_tuple_s})")
            if len(st.targets) == 1:
                lines.append(f"        ({st.targets[0]},) = _{fid}_res")
            else:
                lines.append(f"        {', '.join(st.targets)} = _{fid}_res")
            for tgt in st.targets:
                outer_var_map[tgt] = tgt

        elif isinstance(st, LetStmt):
            s_em = _PallasExprEmitter(tp, outer_var_map, extra_lines=lines, indent="        ")
            vc = s_em.emit(st.rhs)
            lines.append(f"        {st.targets[0]} = {vc}")
            outer_var_map[st.targets[0]] = st.targets[0]

        elif isinstance(st, StoreStmt):
            s_em = _PallasExprEmitter(tp, outer_var_map, extra_lines=lines, indent="        ")
            out_p = tp.output_map[st.target]
            vc = s_em.emit(st.rhs)
            if out_mode_map[st.target] == "row_1d":
                lines.append(
                    f"        {st.target}_ref[...] = _bean_store_cast("
                    f"jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm_r,)), {st.target}_ref.dtype)"
                )
            else:
                idx_cs = [
                    f"jnp.clip(jnp.asarray({s_em.emit(ix)}, dtype=jnp.int32), 0, ({d}) - 1)"
                    for ix, d in zip(st.indices, out_p.shape)
                ]
                contrib = f"jnp.where(_mask_row, jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm_r,)), jnp.float32(0.0))"
                lines.append(f"        _part_{st.target} = _part_{st.target}.at[{', '.join(idx_cs)}].add({contrib})")

        elif isinstance(st, ParStmt):
            inner_pars, inner_body = unwrap_perfect_pars([st])
            pid_tag = f"p{s_idx}"
            tot_e = " * ".join(p.bound for p in inner_pars)
            lines.append(f"        _{pid_tag}_tot = {tot_e}")
            lines.append(f"        _{pid_tag}_nblk = _cdiv(_{pid_tag}_tot, _bs)")

            # Collect any partial_grid outputs modified inside this inner par
            inner_stores: List[StoreStmt] = []
            _gather_stores([st])
            for ist in inner_body:
                if isinstance(ist, StoreStmt):
                    inner_stores.append(ist)
            part_outs_in_par = [
                p.name for p, mode in out_meta
                if mode == "partial_grid" and any(ist.target == p.name for ist in inner_stores)
            ]

            if part_outs_in_par:
                c_init = "(" + ", ".join(f"_part_{nm}" for nm in part_outs_in_par) + ("," if len(part_outs_in_par) == 1 else "") + ")"
                lines.append(f"        def _{pid_tag}_body(_ci, _pcarry):")
                if len(part_outs_in_par) == 1:
                    lines.append(f"            (_part_{part_outs_in_par[0]},) = _pcarry")
                else:
                    lines.append(f"            {', '.join(f'_part_{nm}' for nm in part_outs_in_par)} = _pcarry")
            else:
                c_init = "None"
                lines.append(f"        def _{pid_tag}_body(_ci, _pcarry):")

            lines.append("            _c0 = _ci * _bs")
            lines.append("            _flat = _c0 + jnp.arange(_bs, dtype=jnp.int32)")
            lines.append(f"            _imask = _flat < _{pid_tag}_tot")

            in_vm: Dict[str, str] = {k_v: f"({v_v})[:, None]" for k_v, v_v in outer_var_map.items()}
            if len(inner_pars) == 1:
                lines.append(f"            _{pid_tag}_{inner_pars[0].var} = _flat")
                in_vm[inner_pars[0].var] = f"_{pid_tag}_{inner_pars[0].var}[None, :]"
            else:
                lines.append("            _irem = _flat")
                for ii in range(len(inner_pars) - 1, -1, -1):
                    ip = inner_pars[ii]
                    if ii == 0:
                        lines.append(f"            _{pid_tag}_{ip.var} = _irem.astype(jnp.int32)")
                    else:
                        lines.append(f"            _{pid_tag}_{ip.var} = jnp.remainder(_irem, jnp.int32({ip.bound})).astype(jnp.int32)")
                        lines.append(f"            _irem = jnp.floor_divide(_irem, jnp.int32({ip.bound})).astype(jnp.int32)")
                    in_vm[ip.var] = f"_{pid_tag}_{ip.var}[None, :]"

            in_em = _PallasExprEmitter(
                tp,
                in_vm,
                tensor_ref_exprs={p.name: f"{p.name}_ref[...]" for p in tensor_inputs if in_modes[p.name] == "row_2d"},
                extra_lines=lines,
                indent="            ",
                warp_lut_mode="2d",
                warp_lut_tile_off="_c0",
                warp_lut_r_bound=f"_{pid_tag}_tot",
                warp_lut_tile_shape=("_bm_r", "_bs"),
                active_mask_expr="(_mask_row[:, None] & _imask[None, :])",
            )
            single_inner_var = inner_pars[0].var if len(inner_pars) == 1 else ""
            in_wt_ctr = [0]

            def _emit_inner_stmts(
                istmts: Sequence[Stmt],
                active_pred: Optional[str],
                cur_ind: str = "            ",
            ) -> None:
                prev_ind = in_em.indent
                prev_act = in_em.active_mask_expr
                in_em.indent = cur_ind
                base_2d_act = "(_mask_row[:, None] & _imask[None, :])"
                in_em.active_mask_expr = base_2d_act if active_pred is None else f"({base_2d_act} & ({active_pred}))"
                try:
                    for ist in istmts:
                        if isinstance(ist, LetStmt):
                            vc = _emit_row2d_aware(in_em, ist.rhs, single_inner_var, "_c0") if single_inner_var else in_em.emit(ist.rhs)
                            lines.append(f"{cur_ind}_{pid_tag}_l_{ist.targets[0]} = {vc}")
                            in_em.var_map[ist.targets[0]] = f"_{pid_tag}_l_{ist.targets[0]}"
                        elif isinstance(ist, IfStmt):
                            cc = _emit_row2d_aware(in_em, ist.cond, single_inner_var, "_c0") if single_inner_var else in_em.emit(ist.cond)
                            cn = in_em._fresh("_iifc")
                            lines.append(f"{cur_ind}{cn} = ({cc})")
                            tp_p = cn if active_pred is None else f"jnp.logical_and({active_pred}, {cn})"
                            sv = dict(in_em.var_map)
                            _emit_inner_stmts(ist.then_body, tp_p, cur_ind)
                            in_em.var_map = sv
                            if ist.else_body:
                                ep_p = f"jnp.logical_not({cn})" if active_pred is None else f"jnp.logical_and({active_pred}, jnp.logical_not({cn}))"
                                sv2 = dict(in_em.var_map)
                                _emit_inner_stmts(ist.else_body, ep_p, cur_ind)
                                in_em.var_map = sv2
                        elif isinstance(ist, WhileTileStmt):
                            in_wt_ctr[0] += 1
                            wid = in_wt_ctr[0]
                            wt_iter_var = getattr(ist, "iter_var", None)
                            wt_carry_inits = list(getattr(ist, "carry_inits", ()) or ())
                            wt_carry_updates = list(getattr(ist, "carry_updates", ()) or ())
                            init_act_expr = base_2d_act if active_pred is None else f"jnp.logical_and({base_2d_act}, {active_pred})"
                            lines.append(f"{cur_ind}_{pid_tag}_wt_act_init_{wid} = jnp.broadcast_to(jnp.asarray({init_act_expr}, dtype=jnp.bool_), (_bm_r, _bs))")
                            init_parts: List[str] = [f"_{pid_tag}_wt_act_init_{wid}"]
                            body_unpack: List[str] = [f"_{pid_tag}_wt_act_{wid}"]
                            carry_names: List[Tuple[str, str]] = []
                            for cname, cinit in wt_carry_inits:
                                ic = _emit_row2d_aware(in_em, cinit, single_inner_var, "_c0") if single_inner_var else in_em.emit(cinit)
                                ci_v = f"_{pid_tag}_wt_ci_{wid}_{cname}"
                                cv = f"_{pid_tag}_wt_c_{wid}_{cname}"
                                lines.append(f"{cur_ind}{ci_v} = jnp.broadcast_to(jnp.asarray({ic}), (_bm_r, _bs))")
                                init_parts.append(ci_v)
                                body_unpack.append(cv)
                                carry_names.append((cname, cv))
                            for po in part_outs_in_par:
                                init_parts.append(f"_part_{po}")
                                body_unpack.append(f"_part_{po}")
                            lines.append(f"{cur_ind}def _{pid_tag}_wt_body_{wid}(_wt_idx_{wid}, _wt_carry_{wid}):")
                            bind = cur_ind + "    "
                            if len(body_unpack) == 1:
                                lines.append(f"{bind}({body_unpack[0]},) = _wt_carry_{wid}")
                            else:
                                lines.append(f"{bind}{', '.join(body_unpack)} = _wt_carry_{wid}")
                            sv = dict(in_em.var_map)
                            if wt_iter_var:
                                in_em.var_map[wt_iter_var] = f"jnp.asarray(_wt_idx_{wid}, dtype=jnp.int32)"
                            for cname, cv in carry_names:
                                in_em.var_map[cname] = cv
                            in_em.indent = bind
                            in_em.active_mask_expr = f"_{pid_tag}_wt_act_{wid}"
                            cc = _emit_row2d_aware(in_em, ist.cond, single_inner_var, "_c0") if single_inner_var else in_em.emit(ist.cond)
                            lines.append(f"{bind}_{pid_tag}_wt_cond_{wid} = jnp.broadcast_to(jnp.asarray({cc}, dtype=jnp.bool_), (_bm_r, _bs))")
                            lines.append(f"{bind}_{pid_tag}_wt_act_{wid} = jnp.logical_and(_{pid_tag}_wt_act_{wid}, _{pid_tag}_wt_cond_{wid})")
                            _emit_inner_stmts(ist.body, f"_{pid_tag}_wt_act_{wid}", bind)
                            in_em.indent = bind
                            in_em.active_mask_expr = f"_{pid_tag}_wt_act_{wid}"
                            upd_map = dict(wt_carry_updates)
                            nxt_pairs: List[Tuple[str, str]] = []
                            for cname, cv in carry_names:
                                if cname in upd_map:
                                    uc = _emit_row2d_aware(in_em, upd_map[cname], single_inner_var, "_c0") if single_inner_var else in_em.emit(upd_map[cname])
                                    nv = f"_{pid_tag}_wt_u_{wid}_{cname}"
                                    lines.append(f"{bind}{nv} = jnp.broadcast_to(jnp.asarray({uc}, dtype={cv}.dtype), (_bm_r, _bs))")
                                    nxt_pairs.append((cv, nv))
                            for cv, nv in nxt_pairs:
                                lines.append(f"{bind}{cv} = jnp.where(_{pid_tag}_wt_act_{wid}, {nv}, {cv})")
                            ret_s = "(" + ", ".join(body_unpack) + ("," if len(body_unpack) == 1 else "") + ")"
                            lines.append(f"{bind}return {ret_s}")
                            in_em.var_map = sv
                            in_em.indent = cur_ind
                            in_em.active_mask_expr = base_2d_act if active_pred is None else f"({base_2d_act} & ({active_pred}))"
                            init_s = "(" + ", ".join(init_parts) + ("," if len(init_parts) == 1 else "") + ")"
                            lines.append(f"{cur_ind}_{pid_tag}_wt_res_{wid} = lax.fori_loop(0, {int(ist.max_iters)}, _{pid_tag}_wt_body_{wid}, {init_s})")
                            fin_unpack: List[str] = [f"_{pid_tag}_wt_act_fin_{wid}"]
                            for cname, _cv in carry_names:
                                fv = f"_{pid_tag}_wt_fin_{wid}_{cname}"
                                fin_unpack.append(fv)
                                in_em.var_map[cname] = fv
                            for po in part_outs_in_par:
                                fin_unpack.append(f"_part_{po}")
                            if len(fin_unpack) == 1:
                                lines.append(f"{cur_ind}({fin_unpack[0]},) = _{pid_tag}_wt_res_{wid}")
                            else:
                                lines.append(f"{cur_ind}{', '.join(fin_unpack)} = _{pid_tag}_wt_res_{wid}")
                        elif isinstance(ist, StoreStmt):
                            out_p = tp.output_map[ist.target]
                            vc = _emit_row2d_aware(in_em, ist.rhs, single_inner_var, "_c0") if single_inner_var else in_em.emit(ist.rhs)
                            sdt = _store_src_dtype_str(out_p.dtype)
                            zlit = _store_zero_lit(out_p.dtype)
                            val_2d = f"jnp.broadcast_to(jnp.asarray({vc}, dtype={sdt}), (_bm_r, _bs))"
                            eff_2d = "(_mask_row[:, None] & _imask[None, :])"
                            if active_pred is not None:
                                eff_2d = f"({eff_2d} & ({active_pred}))"
                            omode = out_mode_map[ist.target]
                            if omode == "row_2d" and single_inner_var and isinstance(ist.indices[1], VarRef) and ist.indices[1].name == single_inner_var:
                                if active_pred is not None:
                                    val_2d = f"jnp.where({eff_2d}, {val_2d}, {zlit})"
                                lines.append(
                                    f"{cur_ind}{ist.target}_ref[:, pl.ds(_c0, _bs)] = _bean_store_cast({val_2d}, {ist.target}_ref.dtype)"
                                )
                            elif omode == "atomic_1d" and single_inner_var and isinstance(ist.indices[0], VarRef) and ist.indices[0].name == single_inner_var:
                                lines.append(
                                    f"{cur_ind}{ist.target}_ref[0, pl.ds(_c0, _bs)] = "
                                    f"jnp.sum(jnp.where({eff_2d}, jnp.asarray({val_2d}, dtype=jnp.float32), jnp.float32(0.0)), axis=0).astype(jnp.float32)"
                                )
                            else:
                                idx_cs = [
                                    f"jnp.clip(jnp.asarray({in_em.emit(ix)}, dtype=jnp.int32), 0, ({d}) - 1)"
                                    for ix, d in zip(ist.indices, out_p.shape)
                                ]
                                contrib = f"jnp.where({eff_2d}, jnp.asarray({val_2d}, dtype=jnp.float32), jnp.float32(0.0))"
                                lines.append(
                                    f"{cur_ind}_part_{ist.target} = _part_{ist.target}.at[{', '.join(idx_cs)}].add({contrib})"
                                )
                        else:
                            raise BeanCompileError(f"Pallas row-block inner par unsupported stmt {type(ist).__name__}")
                finally:
                    in_em.indent = prev_ind
                    in_em.active_mask_expr = prev_act

            _emit_inner_stmts(inner_body, None)
            if part_outs_in_par:
                lines.append(f"            return {c_init}")
                lines.append(f"        _{pid_tag}_res = lax.fori_loop(0, _{pid_tag}_nblk, _{pid_tag}_body, {c_init})")
                if len(part_outs_in_par) == 1:
                    lines.append(f"        (_part_{part_outs_in_par[0]},) = _{pid_tag}_res")
                else:
                    lines.append(f"        {', '.join(f'_part_{nm}' for nm in part_outs_in_par)} = _{pid_tag}_res")
            else:
                lines.append("            return None")
                lines.append(f"        lax.fori_loop(0, _{pid_tag}_nblk, _{pid_tag}_body, None)")
        else:
            raise BeanCompileError(f"Pallas row-block emitter unsupported stmt {type(st).__name__}")

    for p, mode in out_meta:
        if mode == "partial_grid":
            lines.append(f"        {p.name}_ref[0, ...] = _part_{p.name}")

    lines.append("    _in_specs = [")
    lines.extend(in_spec_lines)
    lines.append("    ]")
    lines.append("    _out_specs = [")
    lines.extend(out_spec_lines)
    lines.append("    ]")
    lines.append("    _out_shape = [")
    lines.extend(out_struct_lines)
    lines.append("    ]")
    cp_arg = _compiler_params_arg(sched, grid_arity)
    lines.append(
        f"    _raw_outs = pl.pallas_call(_{kernel_name}_pallas_kernel, "
        f"out_shape=_out_shape, grid=_grid, in_specs=_in_specs, out_specs=_out_specs, "
        f"interpret=_interpret{cp_arg})({', '.join(in_arg_names)})"
    )

    ret_names: List[str] = []
    for oi, (p, mode) in enumerate(out_meta):
        log_sh = "(" + ", ".join(p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        dt_s = _BEAN_TO_JNP_STR[p.dtype]
        if mode in ("atomic_1d", "partial_grid"):
            lines.append(f"    {p.name} = _bean_store_cast(_unpad_to_shape(jnp.sum(_raw_outs[{oi}], axis=0), {log_sh}), {dt_s})")
        else:
            lines.append(f"    {p.name} = _unpad_to_shape(_raw_outs[{oi}], {log_sh})")
        ret_names.append(p.name)

    if len(ret_names) == 1:
        lines.append(f"    return {ret_names[0]}")
    else:
        lines.append(f"    return ({', '.join(ret_names)})")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 7. Class 3: 2D / Batched GEMM, Dual-Contract, P1-5 Gather/Scatter & Ragged CSR
# ============================================================================

def _emit_pallas_gemm_ragged(
    tp: TypedProgram,
    cls: TileProgramIR,
    kernel_name: str,
    sched: PallasSchedule,
) -> str:
    """Emit `P1-5` Ragged CSR segment contraction in pure-Ref Pallas."""
    assert cls.ragged is not None
    rag = cls.ragged
    lines = _emit_module_header(tp, cls, sched)
    run_lines, tensor_inputs, _scalar_inputs = _emit_run_signature_and_prolog(tp, kernel_name, sched)
    lines.extend(run_lines)

    batch_pars = cls.outer_pars[:-3]
    seg_par, tok_par, n_par = cls.outer_pars[-3], cls.outer_pars[-2], cls.outer_pars[-1]
    k_dims = sorted({tp.contracts[c.node_id].k_dim for c in cls.contracts})
    k_dim0 = k_dims[0]

    early_terms = [f"{p.bound} <= 0" for p in batch_pars] + [
        f"{rag.num_segments} <= 0",
        f"{rag.total_tokens} <= 0",
        f"{n_par.bound} <= 0",
        f"{k_dim0} <= 0",
    ]
    lines.extend(_emit_empty_early_return(tp, " or ".join(dict.fromkeys(early_terms))))

    lines.append(f"    _bm = {_tile_dim_expr(rag.total_tokens, sched.block_m, sched, is_row_tpu=True, min_gpu_pow2=16)}")
    lines.append(f"    _bn = {_tile_dim_expr(n_par.bound, sched.block_n, sched, is_row_tpu=False, min_gpu_pow2=16)}")
    lines.append(f"    _bk = {_tile_dim_expr(k_dim0, sched.block_k, sched, is_row_tpu=False, min_gpu_pow2=16)}")
    lines.append(f"    _m_pad = {_pad_dim_expr(rag.total_tokens, '_bm', sched, tpu_min_align=8)}")
    lines.append(f"    _n_pad = {_pad_dim_expr(n_par.bound, '_bn', sched, tpu_min_align=128)}")
    lines.append(f"    _k_pad = {_pad_dim_expr(k_dim0, '_bk', sched, tpu_min_align=128)}")
    lines.append("    _nk = _cdiv(_k_pad, _bk)")

    grid_dims = [bp.bound for bp in batch_pars] + ["_cdiv(_m_pad, _bm)", "_cdiv(_n_pad, _bn)"]
    grid_arity = len(grid_dims)
    lines.append(f"    _grid = ({', '.join(grid_dims)})")
    lam_args = [f"_g{i}" for i in range(grid_arity)]
    lam_hdr = f"lambda {', '.join(lam_args)}"
    gm_arg, gn_arg = f"_g{grid_arity - 2}", f"_g{grid_arity - 1}"

    c0 = cls.contracts[0]
    cinfo0 = tp.contracts[c0.node_id]
    lhs_name = cinfo0.lhs_tensor
    rhs_name = cinfo0.rhs_tensor
    off_param = tp.input_map[rag.offsets_buf]
    off_len_dim = off_param.shape[0]

    # Plan input BlockSpecs
    in_spec_lines: List[str] = []
    in_arg_names: List[str] = []
    in_mode: Dict[str, str] = {}
    for p in tensor_inputs:
        if p.name == lhs_name and len(p.shape) == 2 and cinfo0.lhs_is_k_trailing:
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_m_pad, _k_pad))")
            in_spec_lines.append(f"        pl.BlockSpec((_bm, _k_pad), {lam_hdr}: ({gm_arg}, 0)),")
            in_mode[p.name] = "lhs_mk"
        elif p.name == rhs_name and rag.expert_weight_axis is not None and len(p.shape) == 3 and cinfo0.rhs_is_k_trailing:
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, ({rag.num_segments}, _n_pad, _k_pad))")
            in_spec_lines.append(f"        pl.BlockSpec(({rag.num_segments}, _bn, _k_pad), {lam_hdr}: (0, {gn_arg}, 0)),")
            in_mode[p.name] = "rhs_enk"
        elif p.name == rhs_name and rag.expert_weight_axis is None and len(p.shape) == 2 and cinfo0.rhs_is_k_trailing:
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_n_pad, _k_pad))")
            in_spec_lines.append(f"        pl.BlockSpec((_bn, _k_pad), {lam_hdr}: ({gn_arg}, 0)),")
            in_mode[p.name] = "rhs_nk"
        else:
            sh_s = _tpu_full_shape_expr(p.shape, sched)
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
            zeros = ", ".join("0" for _ in p.shape)
            in_spec_lines.append(
                f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros}{',' if len(p.shape) == 1 else ''})),"
            )
            in_mode[p.name] = "full"
        in_arg_names.append(f"_{p.name}_p")

    out_struct_lines: List[str] = []
    out_spec_lines: List[str] = []
    for p in tp.program.outputs:
        dt_s = _BEAN_TO_JNP_STR[p.dtype]
        pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_m_pad", "_n_pad"]) + ")"
        b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_bm", "_bn"]) + ")"
        b_ix = "(" + ", ".join([f"_g{i}" for i in range(len(batch_pars))] + [gm_arg, gn_arg]) + ")"
        out_struct_lines.append(f"        jax.ShapeDtypeStruct({pad_sh}, {dt_s}),")
        out_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")

    ref_params = [f"{p.name}_ref" for p in tensor_inputs] + [f"{p.name}_ref" for p in tp.program.outputs]
    lines.append(f"    def _{kernel_name}_pallas_kernel({', '.join(ref_params)}):")
    base_vm: Dict[str, str] = {}
    for i, bp in enumerate(batch_pars):
        lines.append(f"        {bp.var} = jnp.asarray(pl.program_id({i}), dtype=jnp.int32)")
        base_vm[bp.var] = bp.var
    lines.append(f"        _pid_m = pl.program_id({grid_arity - 2})")
    lines.append(f"        _pid_n = pl.program_id({grid_arity - 1})")
    lines.append("        _m_start = _pid_m * _bm")
    lines.append("        _m_end = _m_start + _bm")
    lines.append("        _offs_m = _m_start + jnp.arange(_bm, dtype=jnp.int32)")
    lines.append("        _offs_n = _pid_n * _bn + jnp.arange(_bn, dtype=jnp.int32)")
    lines.append(f"        _mask_m = _offs_m < {rag.total_tokens}")
    lines.append(f"        _mask_n = _offs_n < {n_par.bound}")
    lines.append("        _mask_mn = _mask_m[:, None] & _mask_n[None, :]")
    lines.append(f"        _offs_arr = jnp.asarray({rag.offsets_buf}_ref[...], dtype=jnp.int32)")

    n_outs = len(tp.program.outputs)
    init_outs = "(" + ", ".join("jnp.zeros((_bm, _bn), dtype=jnp.float32)" for _ in range(n_outs)) + ("," if n_outs == 1 else "") + ")"
    lines.append(f"        def _seg_body({seg_par.var}, _y_carry):")
    lines.append(f"            _raw_s0 = _offs_arr[jnp.clip({seg_par.var}, 0, ({off_len_dim}) - 1)]")
    lines.append(f"            _raw_s1 = _offs_arr[jnp.clip({seg_par.var} + 1, 0, ({off_len_dim}) - 1)]")
    lines.append(f"            _s0 = jnp.clip(_raw_s0, 0, {rag.total_tokens})")
    lines.append(f"            _s1 = jnp.clip(_raw_s1, 0, {rag.total_tokens})")
    lines.append("            _overlap = (_s1 > _s0) & (_s0 < _m_end) & (_s1 > _m_start)")
    lines.append("            def _do_seg(_yc):")
    if n_outs == 1:
        lines.append(f"                (_y_{tp.program.outputs[0].name},) = _yc")
    else:
        lines.append(f"                {', '.join(f'_y_{p.name}' for p in tp.program.outputs)} = _yc")

    # Compute each contraction for this segment `e` via lax.fori_loop over K-tiles
    c_map: Dict[str, str] = {}
    for ci, c_ex in enumerate(cls.contracts):
        cinf = tp.contracts[c_ex.node_id]
        lp = tp.input_map[cinf.lhs_tensor]
        rp = tp.input_map[cinf.rhs_tensor]
        lines.append(f"                def _k_body_{ci}(_ki, _acc):")
        lines.append("                    _k0 = _ki * _bk")
        if in_mode.get(lp.name) == "lhs_mk":
            lines.append(f"                    _a_t = {lp.name}_ref[:, pl.ds(_k0, _bk)]")
        else:
            lines.append(
                f"                    _a_t = {lp.name}_ref[...][jnp.clip(_offs_m, 0, ({rag.total_tokens}) - 1)[:, None], "
                f"jnp.clip(_k0 + jnp.arange(_bk, dtype=jnp.int32), 0, ({cinf.k_dim}) - 1)[None, :]]"
            )
        if in_mode.get(rp.name) == "rhs_enk":
            lines.append(f"                    _b_raw = {rp.name}_ref[{seg_par.var}, :, pl.ds(_k0, _bk)]")
            lines.append("                    _b_t = jnp.swapaxes(_b_raw, 0, 1)")
        elif in_mode.get(rp.name) == "rhs_nk":
            lines.append(f"                    _b_raw = {rp.name}_ref[:, pl.ds(_k0, _bk)]")
            lines.append("                    _b_t = jnp.swapaxes(_b_raw, 0, 1)")
        else:
            lines.append(
                f"                    _b_raw = {rp.name}_ref[...][{seg_par.var}, jnp.clip(_offs_n, 0, ({n_par.bound}) - 1)[:, None], "
                f"jnp.clip(_k0 + jnp.arange(_bk, dtype=jnp.int32), 0, ({cinf.k_dim}) - 1)[None, :]]"
            )
            lines.append("                    _b_t = jnp.swapaxes(_b_raw, 0, 1)")
        a_d, b_d = _dot_operands_code("_a_t", lp.dtype, "_b_t", rp.dtype)
        lines.append(f"                    return (_acc + jnp.dot({a_d}, {b_d}, preferred_element_type=jnp.float32)).astype(jnp.float32)")
        lines.append(f"                _acc_{ci} = lax.fori_loop(0, _nk, _k_body_{ci}, jnp.zeros((_bm, _bn), dtype=jnp.float32))")
        c_map[c_ex.node_id] = f"_acc_{ci}"

    # Evaluate epilogue inside segment
    ep_vm = dict(base_vm)
    ep_vm[seg_par.var] = seg_par.var
    ep_vm[tok_par.var] = "_offs_m[:, None]"
    ep_vm[n_par.var] = "_offs_n[None, :]"
    ep_em = _PallasExprEmitter(
        tp,
        ep_vm,
        contract_map=c_map,
        extra_lines=lines,
        indent="                ",
    )

    def _emit_rag_ep(stmts: Sequence[Stmt], active_pred: Optional[str]) -> None:
        for st in stmts:
            if isinstance(st, LetStmt):
                vc = ep_em.emit(st.rhs)
                lines.append(f"                _el_{st.targets[0]} = {vc}")
                ep_em.var_map[st.targets[0]] = f"_el_{st.targets[0]}"
            elif isinstance(st, IfStmt):
                cc = ep_em.emit(st.cond)
                cn = ep_em._fresh("_rifc")
                lines.append(f"                {cn} = ({cc})")
                tp_p = cn if active_pred is None else f"jnp.logical_and({active_pred}, {cn})"
                sv = dict(ep_em.var_map)
                _emit_rag_ep(st.then_body, tp_p)
                ep_em.var_map = sv
                if st.else_body:
                    ep_p = f"jnp.logical_not({cn})" if active_pred is None else f"jnp.logical_and({active_pred}, jnp.logical_not({cn}))"
                    sv2 = dict(ep_em.var_map)
                    _emit_rag_ep(st.else_body, ep_p)
                    ep_em.var_map = sv2
            elif isinstance(st, StoreStmt):
                vc = ep_em.emit(st.rhs)
                val_2d = f"jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm, _bn))"
                eff_m = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"
                lines.append(f"                _y_{st.target} = jnp.where({eff_m}, {val_2d}, _y_{st.target}).astype(jnp.float32)")
            else:
                raise BeanCompileError(f"Pallas ragged epilogue unsupported stmt {type(st).__name__}")

    _emit_rag_ep(cls.body_stmts, None)
    ret_yc = "(" + ", ".join(f"_y_{p.name}" for p in tp.program.outputs) + ("," if n_outs == 1 else "") + ")"
    lines.append(f"                return {ret_yc}")
    lines.append("            return lax.cond(_overlap, _do_seg, lambda _yc: _yc, _y_carry)")
    lines.append(f"        _y_final = lax.fori_loop(0, {rag.num_segments}, _seg_body, {init_outs})")
    if n_outs == 1:
        lines.append(f"        (_yf_{tp.program.outputs[0].name},) = _y_final")
    else:
        lines.append(f"        {', '.join(f'_yf_{p.name}' for p in tp.program.outputs)} = _y_final")
    for p in tp.program.outputs:
        lines.append(f"        {p.name}_ref[...] = _bean_store_cast(_yf_{p.name}, {p.name}_ref.dtype)")

    lines.append("    _in_specs = [")
    lines.extend(in_spec_lines)
    lines.append("    ]")
    lines.append("    _out_specs = [")
    lines.extend(out_spec_lines)
    lines.append("    ]")
    lines.append("    _out_shape = [")
    lines.extend(out_struct_lines)
    lines.append("    ]")
    cp_arg = _compiler_params_arg(sched, grid_arity)
    lines.append(
        f"    _raw_outs = pl.pallas_call(_{kernel_name}_pallas_kernel, "
        f"out_shape=_out_shape, grid=_grid, in_specs=_in_specs, out_specs=_out_specs, "
        f"interpret=_interpret{cp_arg})({', '.join(in_arg_names)})"
    )
    ret_names: List[str] = []
    for oi, p in enumerate(tp.program.outputs):
        log_sh = "(" + ", ".join(p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        lines.append(f"    {p.name} = _unpad_to_shape(_raw_outs[{oi}], {log_sh})")
        ret_names.append(p.name)
    if len(ret_names) == 1:
        lines.append(f"    return {ret_names[0]}")
    else:
        lines.append(f"    return ({', '.join(ret_names)})")
    lines.append("")
    return "\n".join(lines)


def _emit_pallas_gemm(
    tp: TypedProgram,
    cls: TileProgramIR,
    kernel_name: str,
    sched: PallasSchedule,
) -> str:
    if cls.ragged is not None:
        return _emit_pallas_gemm_ragged(tp, cls, kernel_name, sched)

    lines = _emit_module_header(tp, cls, sched)
    run_lines, tensor_inputs, _scalar_inputs = _emit_run_signature_and_prolog(tp, kernel_name, sched)
    lines.extend(run_lines)

    batch_pars = cls.outer_pars[:-2]
    par_m, par_n = cls.outer_pars[-2], cls.outer_pars[-1]
    k_dims = sorted({tp.contracts[c.node_id].k_dim for c in cls.contracts})
    k_dim0 = k_dims[0]

    # Identify gather/scatter descriptors from TileProgramIR (P1-5)
    lhs_gather_map: Dict[str, GatherDescriptor] = {g.tensor_name: g for g in cls.gathers if g.operand == "lhs"}
    rhs_gather_map: Dict[str, GatherDescriptor] = {g.tensor_name: g for g in cls.gathers if g.operand == "rhs"}
    out_scatter_map: Dict[str, GatherDescriptor] = {g.tensor_name: g for g in cls.gathers if g.operand == "out"}
    has_out_scatter = bool(out_scatter_map)

    early_terms = [f"{p.bound} <= 0" for p in batch_pars] + [f"{par_m.bound} <= 0", f"{par_n.bound} <= 0", f"{k_dim0} <= 0"]
    for g in out_scatter_map.values():
        early_terms.append(f"{g.bound_expr} <= 0")
    lines.extend(_emit_empty_early_return(tp, " or ".join(dict.fromkeys(early_terms))))

    lines.append(f"    _bm = {_tile_dim_expr(par_m.bound, sched.block_m, sched, is_row_tpu=True, min_gpu_pow2=16)}")
    lines.append(f"    _bn = {_tile_dim_expr(par_n.bound, sched.block_n, sched, is_row_tpu=False, min_gpu_pow2=16)}")
    lines.append(f"    _bk = {_tile_dim_expr(k_dim0, sched.block_k, sched, is_row_tpu=False, min_gpu_pow2=16)}")
    lines.append(f"    _m_pad = {_pad_dim_expr(par_m.bound, '_bm', sched, tpu_min_align=8)}")
    lines.append(f"    _n_pad = {_pad_dim_expr(par_n.bound, '_bn', sched, tpu_min_align=128)}")
    lines.append(f"    _k_pad = {_pad_dim_expr(k_dim0, '_bk', sched, tpu_min_align=128)}")
    lines.append("    _nm = _cdiv(_m_pad, _bm)")
    lines.append("    _nk = _cdiv(_k_pad, _bk)")

    # For predicated scatter-write outputs, loop over M-tiles inside the kernel so each pid_n owns disjoint Out[:, n_tile]
    if has_out_scatter:
        grid_dims = [bp.bound for bp in batch_pars] + ["_cdiv(_n_pad, _bn)"]
    else:
        grid_dims = [bp.bound for bp in batch_pars] + ["_nm", "_cdiv(_n_pad, _bn)"]
    grid_arity = len(grid_dims)
    lines.append(f"    _grid = ({', '.join(grid_dims)}{',' if grid_arity == 1 else ''})")
    lam_args = [f"_g{i}" for i in range(grid_arity)]
    lam_hdr = f"lambda {', '.join(lam_args)}"
    batch_var_to_g = {bp.var: f"_g{i}" for i, bp in enumerate(batch_pars)}
    gn_arg = f"_g{grid_arity - 1}"
    gm_arg = f"_g{grid_arity - 2}" if not has_out_scatter else None

    # Map contract operand layouts cleanly from TileProgramIR
    layout_by_cid: Dict[str, ContractOperandLayout] = {lo.node_id: lo for lo in cls.contract_layouts}
    lhs_tensors = {lo.lhs_tensor for lo in cls.contract_layouts}
    rhs_tensors = {lo.rhs_tensor for lo in cls.contract_layouts}

    all_ix: List[IndexExpr] = []
    for st in cls.body_stmts:
        _collect_index_exprs_in_stmt(st, all_ix)
    ix_by_tensor: Dict[str, List[IndexExpr]] = {}
    for ix in all_ix:
        ix_by_tensor.setdefault(ix.tensor, []).append(ix)

    # Plan input BlockSpecs
    in_spec_lines: List[str] = []
    in_arg_names: List[str] = []
    # in_mode[name] -> ("lhs_tiled_nk" | "lhs_tiled_kn" | "lhs_gather_mk" | "lhs_gather_km" |
    #                   "rhs_tiled_nk" | "rhs_tiled_kn" | "rhs_gather_nk" | "rhs_gather_kn" |
    #                   "bias_n" | "bias_m" | "idx_m" | "full")
    in_mode: Dict[str, str] = {}
    b_vars = [bp.var for bp in batch_pars]

    for p in tensor_inputs:
        # Check if this tensor is a contract LHS
        lhs_los = [lo for lo in cls.contract_layouts if lo.lhs_tensor == p.name]
        rhs_los = [lo for lo in cls.contract_layouts if lo.rhs_tensor == p.name]
        if lhs_los and not rhs_los:
            lo0 = lhs_los[0]
            k_tr = (lo0.lhs_k_axis == len(p.shape) - 1)
            is_batched = (len(p.shape) == len(batch_pars) + 2)
            if p.name in lhs_gather_map:
                g = lhs_gather_map[p.name]
                if is_batched and k_tr:
                    pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + [g.bound_expr, "_k_pad"]) + ")"
                    b_sh = "(" + ", ".join(["None"] * len(batch_pars) + [g.bound_expr, "_k_pad"]) + ")"
                    b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + ["0", "0"]) + ")"
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                    in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                    in_mode[p.name] = "lhs_gather_mk"
                elif is_batched and not k_tr:
                    pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_k_pad", g.bound_expr]) + ")"
                    b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_k_pad", g.bound_expr]) + ")"
                    b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + ["0", "0"]) + ")"
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                    in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                    in_mode[p.name] = "lhs_gather_km"
                else:
                    sh_s = _tpu_full_shape_expr(p.shape, sched)
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                    zeros = ", ".join("0" for _ in p.shape)
                    in_spec_lines.append(f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros})),")
                    in_mode[p.name] = "full"
            elif is_batched and not has_out_scatter and gm_arg is not None:
                if k_tr:
                    pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_m_pad", "_k_pad"]) + ")"
                    b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_bm", "_k_pad"]) + ")"
                    b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + [gm_arg, "0"]) + ")"
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                    in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                    in_mode[p.name] = "lhs_tiled_mk"
                else:
                    pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_k_pad", "_m_pad"]) + ")"
                    b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_k_pad", "_bm"]) + ")"
                    b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + ["0", gm_arg]) + ")"
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                    in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                    in_mode[p.name] = "lhs_tiled_km"
            elif is_batched and has_out_scatter:
                if k_tr:
                    pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_m_pad", "_k_pad"]) + ")"
                    b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_m_pad", "_k_pad"]) + ")"
                    b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + ["0", "0"]) + ")"
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                    in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                    in_mode[p.name] = "lhs_full_mk"
                else:
                    pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_k_pad", "_m_pad"]) + ")"
                    b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_k_pad", "_m_pad"]) + ")"
                    b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + ["0", "0"]) + ")"
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                    in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                    in_mode[p.name] = "lhs_full_km"
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros})),")
                in_mode[p.name] = "full"

        elif rhs_los and not lhs_los:
            lo0 = rhs_los[0]
            k_tr = (lo0.rhs_k_axis == len(p.shape) - 1)
            is_batched = (len(p.shape) == len(batch_pars) + 2)
            # Also handle 2D shared W in batched GEMM (len(p.shape) == 2 when batch_pars non-empty)
            is_shared_2d = (len(p.shape) == 2 and len(batch_pars) > 0)
            if p.name in rhs_gather_map:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros})),")
                in_mode[p.name] = "full"
            elif is_batched or is_shared_2d:
                lead_pad = [bp.bound for bp in batch_pars] if is_batched else []
                lead_bsh = ["None"] * len(batch_pars) if is_batched else []
                lead_bix = [batch_var_to_g[bp.var] for bp in batch_pars] if is_batched else []
                if k_tr:
                    pad_sh = "(" + ", ".join(lead_pad + ["_n_pad", "_k_pad"]) + ")"
                    b_sh = "(" + ", ".join(lead_bsh + ["_bn", "_k_pad"]) + ")"
                    b_ix = "(" + ", ".join(lead_bix + [gn_arg, "0"]) + ")"
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                    in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                    in_mode[p.name] = "rhs_tiled_nk"
                else:
                    pad_sh = "(" + ", ".join(lead_pad + ["_k_pad", "_n_pad"]) + ")"
                    b_sh = "(" + ", ".join(lead_bsh + ["_k_pad", "_bn"]) + ")"
                    b_ix = "(" + ", ".join(lead_bix + ["0", gn_arg]) + ")"
                    lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                    in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                    in_mode[p.name] = "rhs_tiled_kn"
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros})),")
                in_mode[p.name] = "full"
        else:
            ixs = ix_by_tensor.get(p.name, [])
            if (
                len(p.shape) == 1
                and p.shape[0] == par_n.bound
                and bool(ixs)
                and all(_is_direct_var_list(ix.indices, [par_n.var]) for ix in ixs)
            ):
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_n_pad,))")
                in_spec_lines.append(f"        pl.BlockSpec((_bn,), {lam_hdr}: ({gn_arg},)),")
                in_mode[p.name] = "bias_n"
            elif (
                not has_out_scatter
                and gm_arg is not None
                and len(p.shape) == 1
                and p.shape[0] == par_m.bound
                and bool(ixs)
                and all(_is_direct_var_list(ix.indices, [par_m.var]) for ix in ixs)
            ):
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_m_pad,))")
                in_spec_lines.append(f"        pl.BlockSpec((_bm,), {lam_hdr}: ({gm_arg},)),")
                in_mode[p.name] = "bias_m"
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(
                    f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros}{',' if len(p.shape) == 1 else ''})),"
                )
                in_mode[p.name] = "full"
        in_arg_names.append(f"_{p.name}_p")

    # Plan output BlockSpecs
    out_struct_lines: List[str] = []
    out_spec_lines: List[str] = []
    for p in tp.program.outputs:
        dt_s = _BEAN_TO_JNP_STR[p.dtype]
        if p.name in out_scatter_map:
            g = out_scatter_map[p.name]
            mdst_pad = f"_{p.name}_mdst_pad"
            if sched.backend == "mosaic_tpu" and sched.tpu_align_8x128:
                lines.append(f"    {mdst_pad} = _round_up({g.bound_expr}, 8)")
            else:
                lines.append(f"    {mdst_pad} = {g.bound_expr}")
            pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + [mdst_pad, "_n_pad"]) + ")"
            b_sh = "(" + ", ".join(["None"] * len(batch_pars) + [mdst_pad, "_bn"]) + ")"
            b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + ["0", gn_arg]) + ")"
            out_struct_lines.append(f"        jax.ShapeDtypeStruct({pad_sh}, {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
        elif has_out_scatter:
            pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_m_pad", "_n_pad"]) + ")"
            b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_m_pad", "_bn"]) + ")"
            b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + ["0", gn_arg]) + ")"
            out_struct_lines.append(f"        jax.ShapeDtypeStruct({pad_sh}, {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
        else:
            assert gm_arg is not None
            pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_m_pad", "_n_pad"]) + ")"
            b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_bm", "_bn"]) + ")"
            b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + [gm_arg, gn_arg]) + ")"
            out_struct_lines.append(f"        jax.ShapeDtypeStruct({pad_sh}, {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")

    # Kernel definition
    ref_params = [f"{p.name}_ref" for p in tensor_inputs] + [f"{p.name}_ref" for p in tp.program.outputs]
    lines.append(f"    def _{kernel_name}_pallas_kernel({', '.join(ref_params)}):")
    base_vm: Dict[str, str] = {}
    for i, bp in enumerate(batch_pars):
        lines.append(f"        {bp.var} = jnp.asarray(pl.program_id({i}), dtype=jnp.int32)")
        base_vm[bp.var] = bp.var
    lines.append(f"        _pid_n = pl.program_id({grid_arity - 1})")
    lines.append("        _offs_n = _pid_n * _bn + jnp.arange(_bn, dtype=jnp.int32)")
    lines.append(f"        _mask_n = _offs_n < {par_n.bound}")

    # Group contracts by shared LHS for dual_contract_fuse!
    use_fuse = bool(sched.dual_contract_fuse) and bool(cls.shared_lhs_groups)
    fused_groups: List[List[ContractExpr]] = []
    if use_fuse:
        c_by_id = {c.node_id: c for c in cls.contracts}
        used_cids: Set[str] = set()
        for grp in cls.shared_lhs_groups:
            fused_groups.append([c_by_id[cid] for cid in grp if cid in c_by_id])
            used_cids.update(grp)
        for c in cls.contracts:
            if c.node_id not in used_cids:
                fused_groups.append([c])
    else:
        fused_groups = [[c] for c in cls.contracts]

    def _emit_tile_compute_and_epilogue(ind: str, m_blk_var: str, scatter_carry_mode: bool) -> None:
        lines.append(f"{ind}_m0 = {m_blk_var} * _bm")
        lines.append(f"{ind}_offs_m = _m0 + jnp.arange(_bm, dtype=jnp.int32)")
        lines.append(f"{ind}_mask_m = _offs_m < {par_m.bound}")
        lines.append(f"{ind}_mask_mn = _mask_m[:, None] & _mask_n[None, :]")

        # Resolve gather index vectors for LHS gathers once before K-loop
        gather_idx_var: Dict[str, str] = {}
        for tname, g in lhs_gather_map.items():
            gvar = f"_gidx_{tname}"
            if in_mode.get(g.index_buf) == "bias_m":
                lines.append(f"{ind}{gvar} = jnp.clip(jnp.asarray({g.index_buf}_ref[...], dtype=jnp.int32), 0, ({g.bound_expr}) - 1)")
            else:
                lines.append(
                    f"{ind}{gvar} = jnp.clip(jnp.asarray({g.index_buf}_ref[...][jnp.clip(_offs_m, 0, ({par_m.bound}) - 1)], dtype=jnp.int32), 0, ({g.bound_expr}) - 1)"
                )
            gather_idx_var[tname] = gvar

        contract_map: Dict[str, str] = {}
        for gi, grp in enumerate(fused_groups):
            c0 = grp[0]
            ci0 = tp.contracts[c0.node_id]
            lp = tp.input_map[ci0.lhs_tensor]
            lmode = in_mode.get(lp.name, "full")
            n_g = len(grp)
            acc_init = "(" + ", ".join("jnp.zeros((_bm, _bn), dtype=jnp.float32)" for _ in range(n_g)) + ("," if n_g == 1 else "") + ")"
            lines.append(f"{ind}def _kloop_{gi}(_ki, _accs):")
            a_names = [f"_a{gi}_{j}" for j in range(n_g)]
            if n_g == 1:
                lines.append(f"{ind}    ({a_names[0]},) = _accs")
            else:
                lines.append(f"{ind}    {', '.join(a_names)} = _accs")
            lines.append(f"{ind}    _k0 = _ki * _bk")
            # Load shared LHS A tile ONCE for the entire group
            if lmode == "lhs_tiled_mk":
                lines.append(f"{ind}    _a_tile = {lp.name}_ref[:, pl.ds(_k0, _bk)]")
            elif lmode == "lhs_tiled_km":
                lines.append(f"{ind}    _a_tile = jnp.swapaxes({lp.name}_ref[pl.ds(_k0, _bk), :], 0, 1)")
            elif lmode == "lhs_full_mk":
                lines.append(f"{ind}    _a_tile = {lp.name}_ref[pl.ds(_m0, _bm), pl.ds(_k0, _bk)]")
            elif lmode == "lhs_full_km":
                lines.append(f"{ind}    _a_tile = jnp.swapaxes({lp.name}_ref[pl.ds(_k0, _bk), pl.ds(_m0, _bm)], 0, 1)")
            elif lmode == "lhs_gather_mk":
                gv = gather_idx_var[lp.name]
                lines.append(f"{ind}    _a_k = {lp.name}_ref[:, pl.ds(_k0, _bk)]")
                lines.append(f"{ind}    _a_tile = _a_k[{gv}, :]")
            elif lmode == "lhs_gather_km":
                gv = gather_idx_var[lp.name]
                lines.append(f"{ind}    _a_k = {lp.name}_ref[pl.ds(_k0, _bk), :]")
                lines.append(f"{ind}    _a_tile = jnp.swapaxes(_a_k[:, {gv}], 0, 1)")
            else:
                lines.append(f"{ind}    _ko = _k0 + jnp.arange(_bk, dtype=jnp.int32)")
                if lp.name in gather_idx_var:
                    gv = gather_idx_var[lp.name]
                    lines.append(
                        f"{ind}    _a_tile = {lp.name}_ref[...][{gv}[:, None], jnp.clip(_ko, 0, ({ci0.k_dim}) - 1)[None, :]]"
                    )
                else:
                    lines.append(
                        f"{ind}    _a_tile = {lp.name}_ref[...][jnp.clip(_offs_m, 0, ({par_m.bound}) - 1)[:, None], jnp.clip(_ko, 0, ({ci0.k_dim}) - 1)[None, :]]"
                    )

            for j, c_ex in enumerate(grp):
                cinf = tp.contracts[c_ex.node_id]
                rp = tp.input_map[cinf.rhs_tensor]
                rmode = in_mode.get(rp.name, "full")
                if rmode == "rhs_tiled_nk":
                    lines.append(f"{ind}    _b_tile_{j} = jnp.swapaxes({rp.name}_ref[:, pl.ds(_k0, _bk)], 0, 1)")
                elif rmode == "rhs_tiled_kn":
                    lines.append(f"{ind}    _b_tile_{j} = {rp.name}_ref[pl.ds(_k0, _bk), :]")
                else:
                    lines.append(f"{ind}    _ko_{j} = _k0 + jnp.arange(_bk, dtype=jnp.int32)")
                    if cinf.rhs_is_k_trailing:
                        lines.append(
                            f"{ind}    _b_raw_{j} = {rp.name}_ref[...][jnp.clip(_offs_n, 0, ({par_n.bound}) - 1)[:, None], jnp.clip(_ko_{j}, 0, ({cinf.k_dim}) - 1)[None, :]]"
                        )
                        lines.append(f"{ind}    _b_tile_{j} = jnp.swapaxes(_b_raw_{j}, 0, 1)")
                    else:
                        lines.append(
                            f"{ind}    _b_tile_{j} = {rp.name}_ref[...][jnp.clip(_ko_{j}, 0, ({cinf.k_dim}) - 1)[:, None], jnp.clip(_offs_n, 0, ({par_n.bound}) - 1)[None, :]]"
                        )
                a_d, b_d = _dot_operands_code("_a_tile", lp.dtype, f"_b_tile_{j}", rp.dtype)
                lines.append(
                    f"{ind}    {a_names[j]} = ({a_names[j]} + jnp.dot({a_d}, {b_d}, preferred_element_type=jnp.float32)).astype(jnp.float32)"
                )

            ret_a = "(" + ", ".join(a_names) + ("," if n_g == 1 else "") + ")"
            lines.append(f"{ind}    return {ret_a}")
            lines.append(f"{ind}_g_res_{gi} = lax.fori_loop(0, _nk, _kloop_{gi}, {acc_init})")
            for j, c_ex in enumerate(grp):
                cname = f"_c_{c_ex.node_id}"
                lines.append(f"{ind}{cname} = _g_res_{gi}[{j}]")
                contract_map[c_ex.node_id] = cname

        # Epilogue emitter
        ep_vm = dict(base_vm)
        ep_vm[par_m.var] = "_offs_m[:, None]"
        ep_vm[par_n.var] = "_offs_n[None, :]"
        direct_ep: Dict[str, str] = {}
        for p in tensor_inputs:
            if in_mode.get(p.name) == "bias_n":
                direct_ep[p.name] = f"{p.name}_ref[...][None, :]"
            elif in_mode.get(p.name) == "bias_m":
                direct_ep[p.name] = f"{p.name}_ref[...][:, None]"
        ep_em = _PallasExprEmitter(
            tp,
            ep_vm,
            direct_tensor_exprs=direct_ep,
            contract_map=contract_map,
            extra_lines=lines,
            indent=ind,
            warp_lut_mode="2d",
            warp_lut_tile_off="(_pid_n * _bn)",
            warp_lut_r_bound=par_n.bound,
            warp_lut_tile_shape=("_bm", "_bn"),
            active_mask_expr="_mask_mn",
        )
        ep_wt_ctr = [0]

        def _emit_ep(stmts: Sequence[Stmt], active_pred: Optional[str], cur_ind: str = ind) -> None:
            prev_ind = ep_em.indent
            prev_act = ep_em.active_mask_expr
            ep_em.indent = cur_ind
            ep_em.active_mask_expr = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"
            try:
                for st in stmts:
                    if isinstance(st, LetStmt):
                        vc = ep_em.emit(st.rhs)
                        vn = ep_em._fresh(f"_ep_{st.targets[0]}")
                        lines.append(f"{cur_ind}{vn} = {vc}")
                        ep_em.var_map[st.targets[0]] = vn
                    elif isinstance(st, IfStmt):
                        cc = ep_em.emit(st.cond)
                        cn = ep_em._fresh("_ifc")
                        lines.append(f"{cur_ind}{cn} = ({cc})")
                        tp_p = cn if active_pred is None else f"jnp.logical_and({active_pred}, {cn})"
                        sv = dict(ep_em.var_map)
                        _emit_ep(st.then_body, tp_p, cur_ind)
                        ep_em.var_map = sv
                        if st.else_body:
                            ep_p = f"jnp.logical_not({cn})" if active_pred is None else f"jnp.logical_and({active_pred}, jnp.logical_not({cn}))"
                            sv2 = dict(ep_em.var_map)
                            _emit_ep(st.else_body, ep_p, cur_ind)
                            ep_em.var_map = sv2
                    elif isinstance(st, WhileTileStmt):
                        ep_wt_ctr[0] += 1
                        wid = ep_wt_ctr[0]
                        wt_iter_var = getattr(st, "iter_var", None)
                        wt_carry_inits = list(getattr(st, "carry_inits", ()) or ())
                        wt_carry_updates = list(getattr(st, "carry_updates", ()) or ())
                        init_act_expr = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"
                        lines.append(f"{cur_ind}_ep_wt_act_init_{wid} = jnp.broadcast_to(jnp.asarray({init_act_expr}, dtype=jnp.bool_), (_bm, _bn))")
                        init_parts: List[str] = [f"_ep_wt_act_init_{wid}"]
                        body_unpack: List[str] = [f"_ep_wt_act_{wid}"]
                        carry_names: List[Tuple[str, str]] = []
                        for cname, cinit in wt_carry_inits:
                            ic = ep_em.emit(cinit)
                            ci_v = f"_ep_wt_ci_{wid}_{cname}"
                            cv = f"_ep_wt_c_{wid}_{cname}"
                            lines.append(f"{cur_ind}{ci_v} = jnp.broadcast_to(jnp.asarray({ic}), (_bm, _bn))")
                            init_parts.append(ci_v)
                            body_unpack.append(cv)
                            carry_names.append((cname, cv))
                        lines.append(f"{cur_ind}def _ep_wt_body_{wid}(_wt_idx_{wid}, _wt_carry_{wid}):")
                        bind = cur_ind + "    "
                        if len(body_unpack) == 1:
                            lines.append(f"{bind}({body_unpack[0]},) = _wt_carry_{wid}")
                        else:
                            lines.append(f"{bind}{', '.join(body_unpack)} = _wt_carry_{wid}")
                        sv = dict(ep_em.var_map)
                        if wt_iter_var:
                            ep_em.var_map[wt_iter_var] = f"jnp.asarray(_wt_idx_{wid}, dtype=jnp.int32)"
                        for cname, cv in carry_names:
                            ep_em.var_map[cname] = cv
                        ep_em.indent = bind
                        ep_em.active_mask_expr = f"_ep_wt_act_{wid}"
                        cc = ep_em.emit(st.cond)
                        lines.append(f"{bind}_ep_wt_cond_{wid} = jnp.broadcast_to(jnp.asarray({cc}, dtype=jnp.bool_), (_bm, _bn))")
                        lines.append(f"{bind}_ep_wt_act_{wid} = jnp.logical_and(_ep_wt_act_{wid}, _ep_wt_cond_{wid})")
                        _emit_ep(st.body, f"_ep_wt_act_{wid}", bind)
                        ep_em.indent = bind
                        ep_em.active_mask_expr = f"_ep_wt_act_{wid}"
                        upd_map = dict(wt_carry_updates)
                        nxt_pairs: List[Tuple[str, str]] = []
                        for cname, cv in carry_names:
                            if cname in upd_map:
                                uc = ep_em.emit(upd_map[cname])
                                nv = f"_ep_wt_u_{wid}_{cname}"
                                lines.append(f"{bind}{nv} = jnp.broadcast_to(jnp.asarray({uc}, dtype={cv}.dtype), (_bm, _bn))")
                                nxt_pairs.append((cv, nv))
                        for cv, nv in nxt_pairs:
                            lines.append(f"{bind}{cv} = jnp.where(_ep_wt_act_{wid}, {nv}, {cv})")
                        ret_s = "(" + ", ".join(body_unpack) + ("," if len(body_unpack) == 1 else "") + ")"
                        lines.append(f"{bind}return {ret_s}")
                        ep_em.var_map = sv
                        ep_em.indent = cur_ind
                        ep_em.active_mask_expr = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"
                        init_s = "(" + ", ".join(init_parts) + ("," if len(init_parts) == 1 else "") + ")"
                        lines.append(f"{cur_ind}_ep_wt_res_{wid} = lax.fori_loop(0, {int(st.max_iters)}, _ep_wt_body_{wid}, {init_s})")
                        fin_unpack: List[str] = [f"_ep_wt_act_fin_{wid}"]
                        for cname, _cv in carry_names:
                            fv = f"_ep_wt_fin_{wid}_{cname}"
                            fin_unpack.append(fv)
                            ep_em.var_map[cname] = fv
                        if len(fin_unpack) == 1:
                            lines.append(f"{cur_ind}({fin_unpack[0]},) = _ep_wt_res_{wid}")
                        else:
                            lines.append(f"{cur_ind}{', '.join(fin_unpack)} = _ep_wt_res_{wid}")
                    elif isinstance(st, StoreStmt):
                        out_p = tp.output_map[st.target]
                        vc = ep_em.emit(st.rhs)
                        sdt = _store_src_dtype_str(out_p.dtype)
                        zlit = _store_zero_lit(out_p.dtype)
                        val_2d = f"jnp.broadcast_to(jnp.asarray({vc}, dtype={sdt}), (_bm, _bn))"
                        eff_m = "_mask_mn" if active_pred is None else f"jnp.logical_and(_mask_mn, {active_pred})"
                        if scatter_carry_mode and st.target in out_scatter_map:
                            g = out_scatter_map[st.target]
                            mdst_pad = f"_{st.target}_mdst_pad"
                            raw_dst = ep_em.emit(st.indices[-2])
                            # Reduce row-level predicate (shape (_bm,)) and safe destination index
                            lines.append(f"{cur_ind}_sc_dst_{st.target} = jnp.clip(jnp.asarray({raw_dst}, dtype=jnp.int32).reshape((_bm,)), 0, ({g.bound_expr}) - 1)")
                            lines.append(f"{cur_ind}_sc_ok_{st.target} = jnp.broadcast_to({eff_m}, (_bm, _bn))")
                            lines.append(f"{cur_ind}_sc_row_ok_{st.target} = jnp.any(_sc_ok_{st.target}, axis=1)")
                            lines.append(f"{cur_ind}_sc_safe_{st.target} = jnp.where(_sc_row_ok_{st.target}, _sc_dst_{st.target}, jnp.int32({mdst_pad}))")
                            lines.append(f"{cur_ind}_sc_cur_{st.target} = _sc_buf_{st.target}[_sc_safe_{st.target}, :]")
                            lines.append(f"{cur_ind}_sc_upd_{st.target} = jnp.where(_sc_ok_{st.target}, jnp.asarray({val_2d}, dtype=jnp.float32), _sc_cur_{st.target})")
                            lines.append(f"{cur_ind}_sc_buf_{st.target} = _sc_buf_{st.target}.at[_sc_safe_{st.target}, :].set(_sc_upd_{st.target})")
                        elif scatter_carry_mode:
                            lines.append(f"{cur_ind}_sc_buf_{st.target} = lax.dynamic_update_slice(_sc_buf_{st.target}, jnp.asarray({val_2d}, dtype=jnp.float32), (_m0, 0))")
                        else:
                            if active_pred is not None:
                                val_2d = f"jnp.where({eff_m}, {val_2d}, {zlit})"
                            lines.append(f"{cur_ind}{st.target}_ref[...] = _bean_store_cast({val_2d}, {st.target}_ref.dtype)")
                    else:
                        raise BeanCompileError(f"Pallas GEMM epilogue unsupported stmt {type(st).__name__}")
            finally:
                ep_em.indent = prev_ind
                ep_em.active_mask_expr = prev_act

        _emit_ep(cls.body_stmts, None)

    if has_out_scatter:
        # Allocate per-output scatter buffers with +1 sentinel row for masked-out writes
        buf_inits: List[str] = []
        buf_names: List[str] = []
        for p in tp.program.outputs:
            buf_names.append(f"_sc_buf_{p.name}")
            if p.name in out_scatter_map:
                buf_inits.append(f"jnp.zeros((_{p.name}_mdst_pad + 1, _bn), dtype=jnp.float32)")
            else:
                buf_inits.append("jnp.zeros((_m_pad, _bn), dtype=jnp.float32)")
        init_t = "(" + ", ".join(buf_inits) + ("," if len(buf_inits) == 1 else "") + ")"
        lines.append("        def _mloop(_mi, _sc_carry):")
        if len(buf_names) == 1:
            lines.append(f"            ({buf_names[0]},) = _sc_carry")
        else:
            lines.append(f"            {', '.join(buf_names)} = _sc_carry")
        _emit_tile_compute_and_epilogue("            ", "_mi", scatter_carry_mode=True)
        ret_t = "(" + ", ".join(buf_names) + ("," if len(buf_names) == 1 else "") + ")"
        lines.append(f"            return {ret_t}")
        lines.append(f"        _sc_final = lax.fori_loop(0, _nm, _mloop, {init_t})")
        for oi, p in enumerate(tp.program.outputs):
            if p.name in out_scatter_map:
                lines.append(f"        {p.name}_ref[...] = _bean_store_cast(_sc_final[{oi}][:_{p.name}_mdst_pad, :], {p.name}_ref.dtype)")
            else:
                lines.append(f"        {p.name}_ref[...] = _bean_store_cast(_sc_final[{oi}], {p.name}_ref.dtype)")
    else:
        lines.append(f"        _pid_m = pl.program_id({grid_arity - 2})")
        _emit_tile_compute_and_epilogue("        ", "_pid_m", scatter_carry_mode=False)

    lines.append("    _in_specs = [")
    lines.extend(in_spec_lines)
    lines.append("    ]")
    lines.append("    _out_specs = [")
    lines.extend(out_spec_lines)
    lines.append("    ]")
    lines.append("    _out_shape = [")
    lines.extend(out_struct_lines)
    lines.append("    ]")
    cp_arg = _compiler_params_arg(sched, grid_arity)
    lines.append(
        f"    _raw_outs = pl.pallas_call(_{kernel_name}_pallas_kernel, "
        f"out_shape=_out_shape, grid=_grid, in_specs=_in_specs, out_specs=_out_specs, "
        f"interpret=_interpret{cp_arg})({', '.join(in_arg_names)})"
    )
    ret_names: List[str] = []
    for oi, p in enumerate(tp.program.outputs):
        log_sh = "(" + ", ".join(p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        lines.append(f"    {p.name} = _unpad_to_shape(_raw_outs[{oi}], {log_sh})")
        ret_names.append(p.name)
    if len(ret_names) == 1:
        lines.append(f"    return {ret_names[0]}")
    else:
        lines.append(f"    return ({', '.join(ret_names)})")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 8. Class 4: Streaming Contract-Fold & P1-7 Online FP8 Requantisation Emitter
# ============================================================================

def _emit_pallas_streaming_contract_fold(
    tp: TypedProgram,
    cls: TileProgramIR,
    kernel_name: str,
    sched: PallasSchedule,
) -> str:
    lines = _emit_module_header(tp, cls, sched)
    run_lines, tensor_inputs, _scalar_inputs = _emit_run_signature_and_prolog(tp, kernel_name, sched)
    lines.extend(run_lines)

    # Identify which outer `par` indexes the tiled M-axis of the LHS contraction operand!
    first_c = cls.contracts[0]
    first_cinfo = tp.contracts[first_c.node_id]
    first_lhs_vars: Set[str] = set()
    for ix in first_cinfo.lhs_prefix_exprs:
        first_lhs_vars.update(_collect_free_vars(ix))
    outer_let_env: Dict[str, Expr] = {
        st.targets[0]: st.rhs
        for st in cls.body_stmts
        if isinstance(st, LetStmt) and len(st.targets) == 1 and not isinstance(st.rhs, TileFoldExpr)
    }
    for vn in list(first_lhs_vars):
        if vn in outer_let_env:
            first_lhs_vars.update(_collect_free_vars(outer_let_env[vn]))

    par_m = cls.outer_pars[-1]
    for opar in reversed(cls.outer_pars):
        if opar.var in first_lhs_vars:
            par_m = opar
            break
    batch_pars = tuple(p for p in cls.outer_pars if p is not par_m)

    # Primary N-bound from first fold & optional SumVec(D) vector dim
    f_let0, f_node0, _f_mi0 = cls.folds[0]
    n_dim0 = f_node0.bound
    k_dim0 = first_cinfo.k_dim
    sumvec_dim: Optional[str] = None
    sumvec_vars: Set[str] = set()
    for flst, _fn, fmi in cls.folds:
        pos_sv = 0
        for comp in fmi.components:
            if comp == "SumVec":
                sumvec_dim = fmi.vec_dim
                sumvec_vars.add(flst.targets[pos_sv])
                pos_sv += 1
            else:
                pos_sv += len(_monoid_init_entries(comp, "_bm"))

    # Detect single-tile register reuse eligibility (1 fold + 1 post-fold par with matching bound & contracts)
    post_pars = [st for st in cls.body_stmts if isinstance(st, ParStmt)]
    single_tile_eligible = False
    if len(cls.folds) == 1 and len(post_pars) == 1:
        p_node0 = post_pars[0]
        if f_node0.bound == p_node0.bound and cls.body_stmts.index(f_let0) < cls.body_stmts.index(p_node0):
            f_lets0 = {st.targets[0]: st.rhs for st in f_node0.body_stmts if isinstance(st, LetStmt) and len(st.targets) == 1}
            p_lets0 = {st.targets[0]: st.rhs for st in p_node0.body if isinstance(st, LetStmt) and len(st.targets) == 1}
            f_keys0 = {_canon_contract_keys(tp, c, f_node0.var, f_lets0) for c in find_contracts_in_expr(f_node0)}
            p_cs0 = find_contracts_in_stmt(p_node0)
            p_keys0 = {_canon_contract_keys(tp, c, p_node0.var, p_lets0) for c in p_cs0}
            if f_keys0 and p_keys0 and p_keys0.issubset(f_keys0):
                single_tile_eligible = True

    early_terms = [f"{p.bound} <= 0" for p in cls.outer_pars] + [f"{n_dim0} <= 0", f"{k_dim0} <= 0"]
    lines.extend(_emit_empty_early_return(tp, " or ".join(dict.fromkeys(early_terms))))

    is_1x128 = cls.epilogue_quant is not None and cls.epilogue_quant.granularity == "block_1x128"
    bn_sched = 128 if is_1x128 else sched.block_n

    lines.append(f"    _bm = {_tile_dim_expr(par_m.bound, sched.block_m, sched, is_row_tpu=True, min_gpu_pow2=16)}")
    lines.append(f"    _bn = {_tile_dim_expr(n_dim0, bn_sched, sched, is_row_tpu=False, min_gpu_pow2=16)}")
    lines.append(f"    _bk = {_tile_dim_expr(k_dim0, sched.block_k, sched, is_row_tpu=False, min_gpu_pow2=16)}")
    lines.append(f"    _m_pad = {_pad_dim_expr(par_m.bound, '_bm', sched, tpu_min_align=8)}")
    lines.append(f"    _n_pad = {_pad_dim_expr(n_dim0, '_bn', sched, tpu_min_align=128)}")
    lines.append(f"    _k_pad = {_pad_dim_expr(k_dim0, '_bk', sched, tpu_min_align=128)}")
    if sumvec_dim is not None:
        if sumvec_dim == k_dim0:
            lines.append("    _dv_pad = _k_pad")
        elif sched.backend == "mosaic_tpu" and sched.tpu_align_8x128:
            lines.append(f"    _dv_pad = _round_up({sumvec_dim}, 128)")
        else:
            lines.append(f"    _dv_pad = {sumvec_dim}")
    lines.append("    _nn = _cdiv(_n_pad, _bn)")
    lines.append("    _nk = _cdiv(_k_pad, _bk)")

    grid_dims = [bp.bound for bp in batch_pars] + ["_cdiv(_m_pad, _bm)"]
    grid_arity = len(grid_dims)
    lines.append(f"    _grid = ({', '.join(grid_dims)}{',' if grid_arity == 1 else ''})")
    lam_args = [f"_g{i}" for i in range(grid_arity)]
    lam_hdr = f"lambda {', '.join(lam_args)}"
    batch_var_to_g = {bp.var: f"_g{i}" for i, bp in enumerate(batch_pars)}
    gm_arg = f"_g{grid_arity - 1}"

    lhs_tensors = {lo.lhs_tensor for lo in cls.contract_layouts}
    rhs_tensors = {lo.rhs_tensor for lo in cls.contract_layouts}
    all_ix: List[IndexExpr] = []
    for st in cls.body_stmts:
        _collect_index_exprs_in_stmt(st, all_ix)
    ix_by_tensor: Dict[str, List[IndexExpr]] = {}
    for ix in all_ix:
        ix_by_tensor.setdefault(ix.tensor, []).append(ix)

    # Plan input BlockSpecs
    in_spec_lines: List[str] = []
    in_arg_names: List[str] = []
    in_mode: Dict[str, str] = {}
    for p in tensor_inputs:
        if p.name in lhs_tensors:
            lo0 = next(lo for lo in cls.contract_layouts if lo.lhs_tensor == p.name)
            k_tr = (lo0.lhs_k_axis == len(p.shape) - 1)
            if len(p.shape) == 2 and k_tr and p.shape[0] == par_m.bound:
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_m_pad, _k_pad))")
                in_spec_lines.append(f"        pl.BlockSpec((_bm, _k_pad), {lam_hdr}: ({gm_arg}, 0)),")
                in_mode[p.name] = "lhs_mk"
            elif len(p.shape) == 2 and not k_tr and p.shape[1] == par_m.bound:
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_k_pad, _m_pad))")
                in_spec_lines.append(f"        pl.BlockSpec((_k_pad, _bm), {lam_hdr}: (0, {gm_arg})),")
                in_mode[p.name] = "lhs_km"
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros})),")
                in_mode[p.name] = "full"
        elif p.name in rhs_tensors:
            lo0 = next(lo for lo in cls.contract_layouts if lo.rhs_tensor == p.name)
            k_tr = (lo0.rhs_k_axis == len(p.shape) - 1)
            # Check leading batch dims on RHS (e.g. Wg[blk, c, k] in 1x128 SwiGLU)
            if len(p.shape) == len(batch_pars) + 2 and k_tr:
                pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_n_pad", "_k_pad"]) + ")"
                b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_n_pad", "_k_pad"]) + ")"
                b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + ["0", "0"]) + ")"
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
                in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
                in_mode[p.name] = "rhs_nk"
            elif len(p.shape) == 2 and k_tr:
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_n_pad, _k_pad))")
                in_spec_lines.append(f"        pl.BlockSpec((_n_pad, _k_pad), {lam_hdr}: (0, 0)),")
                in_mode[p.name] = "rhs_nk"
            elif len(p.shape) == 2 and not k_tr:
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_k_pad, _n_pad))")
                in_spec_lines.append(f"        pl.BlockSpec((_k_pad, _n_pad), {lam_hdr}: (0, 0)),")
                in_mode[p.name] = "rhs_kn"
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros})),")
                in_mode[p.name] = "full"
        else:
            ixs = ix_by_tensor.get(p.name, [])
            if (
                len(p.shape) == 1
                and p.shape[0] == par_m.bound
                and bool(ixs)
                and all(_is_direct_var_list(ix.indices, [par_m.var]) for ix in ixs)
            ):
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, (_m_pad,))")
                in_spec_lines.append(f"        pl.BlockSpec((_bm,), {lam_hdr}: ({gm_arg},)),")
                in_mode[p.name] = "row_m"
            else:
                sh_s = _tpu_full_shape_expr(p.shape, sched)
                lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
                zeros = ", ".join("0" for _ in p.shape)
                in_spec_lines.append(
                    f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros}{',' if len(p.shape) == 1 else ''})),"
                )
                in_mode[p.name] = "full"
        in_arg_names.append(f"_{p.name}_p")

    # Plan output BlockSpecs (handles 1D [M], 2D [M, N], 2D [M, N_blks], 3D [M, N_blks, B_COL])
    out_struct_lines: List[str] = []
    out_spec_lines: List[str] = []
    # out_mode[name] -> ("row_1d" | "row_mb" | "mn_2d" | "mbn_3d")
    out_mode: Dict[str, str] = {}
    batch_bounds_set = {bp.bound for bp in batch_pars}
    for p in tp.program.outputs:
        dt_s = _BEAN_TO_JNP_STR[p.dtype]
        if len(p.shape) == 1 and p.shape[0] == par_m.bound:
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_m_pad,), {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec((_bm,), {lam_hdr}: ({gm_arg},)),")
            out_mode[p.name] = "row_1d"
        elif len(p.shape) == 2 and p.shape[0] == par_m.bound and len(batch_pars) == 1 and p.shape[1] == batch_pars[0].bound:
            # e.g. Scale[M, N_blks]: use block_shape (_bm, 1) so TPU minor dim is never squeezed!
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_m_pad, {batch_pars[0].bound}), {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec((_bm, 1), {lam_hdr}: ({gm_arg}, _g0)),")
            out_mode[p.name] = "row_mb"
        elif len(p.shape) == 2 and p.shape[0] == par_m.bound and sumvec_dim is not None and p.shape[1] == sumvec_dim:
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_m_pad, _dv_pad), {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec((_bm, _dv_pad), {lam_hdr}: ({gm_arg}, 0)),")
            out_mode[p.name] = "mdv_2d"
        elif len(p.shape) == 2 and p.shape[0] == par_m.bound:
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_m_pad, _n_pad), {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec((_bm, _n_pad), {lam_hdr}: ({gm_arg}, 0)),")
            out_mode[p.name] = "mn_2d"
        elif len(p.shape) == 3 and p.shape[0] == par_m.bound and len(batch_pars) == 1 and p.shape[1] == batch_pars[0].bound:
            # e.g. Y_fp8[M, N_blks, B_COL], Tap[M, N_blks, B_COL]
            out_struct_lines.append(f"        jax.ShapeDtypeStruct((_m_pad, {batch_pars[0].bound}, _n_pad), {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec((_bm, 1, _n_pad), {lam_hdr}: ({gm_arg}, _g0, 0)),")
            out_mode[p.name] = "mbn_3d"
        else:
            # General batched output [..., M, N] or [..., M]
            pad_dims = [
                ("_m_pad" if s == par_m.bound else ("_n_pad" if s == n_dim0 else s))
                for s in p.shape
            ]
            b_dims = [
                ("_bm" if s == par_m.bound else ("_n_pad" if s == n_dim0 else "1"))
                for s in p.shape
            ]
            b_ixs = []
            for s in p.shape:
                if s == par_m.bound:
                    b_ixs.append(gm_arg)
                elif s == n_dim0:
                    b_ixs.append("0")
                else:
                    matched_g = next((f"_g{bi}" for bi, bp in enumerate(batch_pars) if bp.bound == s), "0")
                    b_ixs.append(matched_g)
            out_struct_lines.append(f"        jax.ShapeDtypeStruct(({', '.join(pad_dims)}), {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec(({', '.join(b_dims)}), {lam_hdr}: ({', '.join(b_ixs)})),")
            out_mode[p.name] = "mn_2d" if n_dim0 in p.shape else "row_1d"

    ref_params = [f"{p.name}_ref" for p in tensor_inputs] + [f"{p.name}_ref" for p in tp.program.outputs]
    lines.append(f"    def _{kernel_name}_pallas_kernel({', '.join(ref_params)}):")
    scalar_vm: Dict[str, str] = {}
    for bi, bp in enumerate(batch_pars):
        lines.append(f"        {bp.var} = jnp.asarray(pl.program_id({bi}), dtype=jnp.int32)")
        scalar_vm[bp.var] = bp.var
    lines.append(f"        _pid_m = pl.program_id({grid_arity - 1})")
    lines.append("        _offs_m = _pid_m * _bm + jnp.arange(_bm, dtype=jnp.int32)")
    lines.append(f"        _mask_m = _offs_m < {par_m.bound}")

    row_vm: Dict[str, str] = dict(scalar_vm)
    row_vm[par_m.var] = "_offs_m"
    row_vecs: Set[str] = {par_m.var}

    def _emit_contract_group_for_n_tile(
        contracts_list: Sequence[ContractExpr],
        n_var: str,
        body_stmts: Sequence[Stmt],
        ind: str,
        tag: str,
    ) -> Tuple[Dict[str, str], Dict[Tuple[str, str, str], str]]:
        """Emit shared-A K-tile `lax.fori_loop` computing `[BLOCK_M, BLOCK_N]` accumulators at `_n0`."""
        let_env_loc: Dict[str, Expr] = {
            st.targets[0]: st.rhs for st in body_stmts if isinstance(st, LetStmt) and len(st.targets) == 1
        }
        unique_key_to_acc: Dict[Tuple[str, str, str], str] = {}
        c_node_to_acc: Dict[str, str] = {}
        lhs_groups: Dict[Tuple[str, str], List[Tuple[ContractExpr, str]]] = {}

        for ci, c_ex in enumerate(contracts_list):
            ck = _canon_contract_keys(tp, c_ex, n_var, let_env_loc)
            if ck in unique_key_to_acc:
                c_node_to_acc[c_ex.node_id] = unique_key_to_acc[ck]
                continue
            acc_nm = f"_{tag}_z{ci}"
            unique_key_to_acc[ck] = acc_nm
            c_node_to_acc[c_ex.node_id] = acc_nm
            grp_key = (ck[0], ck[2]) if sched.dual_contract_fuse else (f"{ck[0]}#{ci}", ck[2])
            lhs_groups.setdefault(grp_key, []).append((c_ex, acc_nm))

        for gi, ((_lk, k_dim), grp_items) in enumerate(lhs_groups.items()):
            c0 = grp_items[0][0]
            ci0 = tp.contracts[c0.node_id]
            lp = tp.input_map[ci0.lhs_tensor]
            lmode = in_mode.get(lp.name, "full")
            n_g = len(grp_items)
            acc_init = "(" + ", ".join("jnp.zeros((_bm, _bn), dtype=jnp.float32)" for _ in range(n_g)) + ("," if n_g == 1 else "") + ")"
            lines.append(f"{ind}def _{tag}_kl{gi}(_ki, _accs):")
            anames = [f"_{tag}_a{gi}_{j}" for j in range(n_g)]
            if n_g == 1:
                lines.append(f"{ind}    ({anames[0]},) = _accs")
            else:
                lines.append(f"{ind}    {', '.join(anames)} = _accs")
            lines.append(f"{ind}    _k0 = _ki * _bk")
            if lmode == "lhs_mk":
                lines.append(f"{ind}    _a_t = {lp.name}_ref[:, pl.ds(_k0, _bk)]")
            elif lmode == "lhs_km":
                lines.append(f"{ind}    _a_t = jnp.swapaxes({lp.name}_ref[pl.ds(_k0, _bk), :], 0, 1)")
            else:
                lines.append(
                    f"{ind}    _a_t = {lp.name}_ref[...][jnp.clip(_offs_m, 0, ({par_m.bound}) - 1)[:, None], "
                    f"jnp.clip(_k0 + jnp.arange(_bk, dtype=jnp.int32), 0, ({k_dim}) - 1)[None, :]]"
                )
            for j, (c_ex, _anm) in enumerate(grp_items):
                cinf = tp.contracts[c_ex.node_id]
                rp = tp.input_map[cinf.rhs_tensor]
                rmode = in_mode.get(rp.name, "full")
                if rmode == "rhs_nk":
                    lines.append(f"{ind}    _b_t_{j} = jnp.swapaxes({rp.name}_ref[pl.ds(_n0, _bn), pl.ds(_k0, _bk)], 0, 1)")
                elif rmode == "rhs_kn":
                    lines.append(f"{ind}    _b_t_{j} = {rp.name}_ref[pl.ds(_k0, _bk), pl.ds(_n0, _bn)]")
                else:
                    lines.append(
                        f"{ind}    _b_raw_{j} = {rp.name}_ref[...][jnp.clip(_offs_n, 0, ({n_dim0}) - 1)[:, None], "
                        f"jnp.clip(_k0 + jnp.arange(_bk, dtype=jnp.int32), 0, ({k_dim}) - 1)[None, :]]"
                    )
                    lines.append(f"{ind}    _b_t_{j} = jnp.swapaxes(_b_raw_{j}, 0, 1)")
                a_d, b_d = _dot_operands_code("_a_t", lp.dtype, f"_b_t_{j}", rp.dtype)
                lines.append(
                    f"{ind}    {anames[j]} = ({anames[j]} + jnp.dot({a_d}, {b_d}, preferred_element_type=jnp.float32)).astype(jnp.float32)"
                )
            ret_a = "(" + ", ".join(anames) + ("," if n_g == 1 else "") + ")"
            lines.append(f"{ind}    return {ret_a}")
            lines.append(f"{ind}_{tag}_gr{gi} = lax.fori_loop(0, _nk, _{tag}_kl{gi}, {acc_init})")
            for j, (_cex, acc_nm) in enumerate(grp_items):
                lines.append(f"{ind}{acc_nm} = _{tag}_gr{gi}[{j}]")

        return c_node_to_acc, unique_key_to_acc

    def _emit_fold_eval(
        fold_let: LetStmt,
        fold: TileFoldExpr,
        minfo: MonoidInfo,
        c_node_to_acc: Dict[str, str],
        state_vars: Sequence[str],
        cur_vm: Dict[str, str],
        cur_vecs: Set[str],
        ind: str,
        tag: str,
    ) -> None:
        f_vm: Dict[str, str] = {}
        direct_f: Dict[str, str] = {}
        for k_v, v_v in cur_vm.items():
            f_vm[k_v] = f"({v_v})[:, None]" if k_v in cur_vecs else v_v
        f_vm[fold.var] = "_offs_n[None, :]"
        for p in tensor_inputs:
            if in_mode.get(p.name) == "row_m":
                direct_f[p.name] = f"{p.name}_ref[...][:, None]"
        f_em = _PallasExprEmitter(
            tp,
            f_vm,
            direct_tensor_exprs=direct_f,
            contract_map=c_node_to_acc,
            extra_lines=lines,
            indent=ind,
        )
        absent_lets: Dict[str, Expr] = {}
        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt):
                if len(bst.targets) == 1 and _expr_contains_absent(bst.rhs, absent_lets):
                    absent_lets[bst.targets[0]] = bst.rhs
                    continue
                vc = f_em.emit(bst.rhs)
                vn = f"_{tag}_fl_{bst.targets[0]}"
                lines.append(f"{ind}{vn} = {vc}")
                f_em.var_map[bst.targets[0]] = vn

        comp_inputs = [fold.result] if minfo.input_arity == 1 else list(fold.result.elems)  # type: ignore[attr-defined]
        pos = 0
        for ci, comp in enumerate(minfo.components):
            act_cond, inner_e = _unwrap_absent_in_fold(comp_inputs[ci], absent_lets)
            if act_cond is not None:
                eff_m = f"(_mask_n[None, :] & ({f_em.emit(act_cond)}))"
            else:
                eff_m = "jnp.broadcast_to(_mask_n[None, :], (_bm, _bn))"
            if comp == "SumVec":
                scale_e: Expr = NumLit(1.0)
                vec_ix: Optional[IndexExpr] = None
                if isinstance(inner_e, IndexExpr) and inner_e.indices[-1] is None:
                    vec_ix = inner_e
                elif isinstance(inner_e, BinOp) and inner_e.op == "*":
                    if isinstance(inner_e.rhs, IndexExpr) and inner_e.rhs.indices[-1] is None:
                        scale_e, vec_ix = inner_e.lhs, inner_e.rhs
                    elif isinstance(inner_e.lhs, IndexExpr) and inner_e.lhs.indices[-1] is None:
                        scale_e, vec_ix = inner_e.rhs, inner_e.lhs
                if vec_ix is None:
                    raise BeanCompileError("Pallas SumVec requires `weight * T[..., :]` or `T[..., :]`")
                sc_c = f_em.emit(scale_e)
                sv_nm = state_vars[pos]
                w_nm = f"_{tag}_svw{ci}"
                lines.append(f"{ind}{w_nm} = jnp.where({eff_m}, jnp.broadcast_to(jnp.asarray({sc_c}, dtype=jnp.float32), (_bm, _bn)), jnp.float32(0.0))")
                v_ref_sl = f"{vec_ix.tensor}_ref[pl.ds(_n0, _bn), :]"
                lines.append(
                    f"{ind}{sv_nm} = ({sv_nm} + jnp.dot({w_nm}, jnp.asarray({v_ref_sl}, dtype=jnp.float32), preferred_element_type=jnp.float32)).astype(jnp.float32)"
                )
                pos += 1
                continue
            vc = f_em.emit(inner_e)
            v_nm = f"_{tag}_cv{ci}"
            lines.append(f"{ind}{v_nm} = jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm, _bn))")
            n_slots = len(_monoid_init_entries(comp, "_bm"))
            _emit_monoid_block_update(
                lines,
                ind,
                comp,
                state_vars[pos : pos + n_slots],
                v_nm,
                eff_m,
                "_offs_n",
                f"{tag}_c{ci}",
            )
            pos += n_slots

    def _emit_post_par_eval(
        par_st: ParStmt,
        c_node_to_acc: Dict[str, str],
        cur_vm: Dict[str, str],
        cur_vecs: Set[str],
        ind: str,
        tag: str,
    ) -> None:
        p_vm: Dict[str, str] = {}
        direct_p: Dict[str, str] = {}
        for k_v, v_v in cur_vm.items():
            p_vm[k_v] = f"({v_v})[:, None]" if k_v in cur_vecs else v_v
        p_vm[par_st.var] = "_offs_n[None, :]"
        for p in tensor_inputs:
            if in_mode.get(p.name) == "row_m":
                direct_p[p.name] = f"{p.name}_ref[...][:, None]"
        p_em = _PallasExprEmitter(
            tp,
            p_vm,
            direct_tensor_exprs=direct_p,
            contract_map=c_node_to_acc,
            extra_lines=lines,
            indent=ind,
        )

        def _walk_p(stmts: Sequence[Stmt], active_pred: Optional[str]) -> None:
            for ist in stmts:
                if isinstance(ist, LetStmt):
                    vc = p_em.emit(ist.rhs)
                    vn = p_em._fresh(f"_{tag}_pl_{ist.targets[0]}")
                    lines.append(f"{ind}{vn} = {vc}")
                    p_em.var_map[ist.targets[0]] = vn
                elif isinstance(ist, IfStmt):
                    cc = p_em.emit(ist.cond)
                    cn = p_em._fresh(f"_{tag}_pifc")
                    lines.append(f"{ind}{cn} = ({cc})")
                    tp_p = cn if active_pred is None else f"jnp.logical_and({active_pred}, {cn})"
                    sv = dict(p_em.var_map)
                    _walk_p(ist.then_body, tp_p)
                    p_em.var_map = sv
                    if ist.else_body:
                        ep_p = f"jnp.logical_not({cn})" if active_pred is None else f"jnp.logical_and({active_pred}, jnp.logical_not({cn}))"
                        sv2 = dict(p_em.var_map)
                        _walk_p(ist.else_body, ep_p)
                        p_em.var_map = sv2
                elif isinstance(ist, StoreStmt):
                    vc = p_em.emit(ist.rhs)
                    val_2d = f"jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm, _bn))"
                    if active_pred is not None:
                        val_2d = f"jnp.where({active_pred}, {val_2d}, jnp.float32(0.0))"
                    omode = out_mode[ist.target]
                    if omode == "mbn_3d":
                        lines.append(f"{ind}{ist.target}_ref[:, 0, pl.ds(_n0, _bn)] = _bean_store_cast({val_2d}, {ist.target}_ref.dtype)")
                    else:
                        lines.append(f"{ind}{ist.target}_ref[:, pl.ds(_n0, _bn)] = _bean_store_cast({val_2d}, {ist.target}_ref.dtype)")
                else:
                    raise BeanCompileError(f"Pallas streaming contract-fold inner par unsupported stmt {type(ist).__name__}")

        _walk_p(par_st.body, None)

    def _emit_stream_sequence(ind: str, single_tile_mode: bool) -> None:
        cur_vm = dict(row_vm)
        cur_vecs = set(row_vecs)
        cached_key_to_acc: Dict[Tuple[str, str, str], str] = {}

        for s_idx, st in enumerate(cls.body_stmts):
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                fold = st.rhs
                minfo = tp.monoids.get(fold.node_id) or parse_monoid_info(fold.monoid)
                f_contracts = find_contracts_in_expr(fold)
                tag = f"sf{s_idx}_{'st' if single_tile_mode else 'ml'}"
                init_entries: List[Tuple[str, str]] = []
                for comp in minfo.components:
                    if comp == "SumVec":
                        init_entries.append(("jnp.zeros((_bm, _dv_pad), dtype=jnp.float32)", "jnp.float32"))
                    else:
                        init_entries.extend(_monoid_init_entries(comp, "_bm"))

                if single_tile_mode:
                    for tgt, (ie, _dt) in zip(st.targets, init_entries):
                        lines.append(f"{ind}{tgt} = {ie}")
                    lines.append(f"{ind}_n0 = 0")
                    lines.append(f"{ind}_offs_n = jnp.arange(_bn, dtype=jnp.int32)")
                    lines.append(f"{ind}_mask_n = _offs_n < {fold.bound}")
                    c_map, uk_map = _emit_contract_group_for_n_tile(f_contracts, fold.var, fold.body_stmts, ind, tag)
                    cached_key_to_acc = uk_map
                    _emit_fold_eval(st, fold, minfo, c_map, st.targets, cur_vm, cur_vecs, ind, tag)
                else:
                    init_t = "(" + ", ".join(ie for ie, _ in init_entries) + ("," if len(init_entries) == 1 else "") + ")"
                    lines.append(f"{ind}def _{tag}_nbody(_ni, _fcarry):")
                    c_names = [f"_{tag}_s{i}" for i in range(len(st.targets))]
                    if len(c_names) == 1:
                        lines.append(f"{ind}    ({c_names[0]},) = _fcarry")
                    else:
                        lines.append(f"{ind}    {', '.join(c_names)} = _fcarry")
                    lines.append(f"{ind}    _n0 = _ni * _bn")
                    lines.append(f"{ind}    _offs_n = _n0 + jnp.arange(_bn, dtype=jnp.int32)")
                    lines.append(f"{ind}    _mask_n = _offs_n < {fold.bound}")
                    c_map, _uk = _emit_contract_group_for_n_tile(f_contracts, fold.var, fold.body_stmts, ind + "    ", tag)
                    _emit_fold_eval(st, fold, minfo, c_map, c_names, cur_vm, cur_vecs, ind + "    ", tag)
                    ret_t = "(" + ", ".join(c_names) + ("," if len(c_names) == 1 else "") + ")"
                    lines.append(f"{ind}    return {ret_t}")
                    lines.append(f"{ind}_{tag}_res = lax.fori_loop(0, _cdiv({fold.bound}, _bn), _{tag}_nbody, {init_t})")
                    if len(st.targets) == 1:
                        lines.append(f"{ind}({st.targets[0]},) = _{tag}_res")
                    else:
                        lines.append(f"{ind}{', '.join(st.targets)} = _{tag}_res")

                for tgt in st.targets:
                    cur_vm[tgt] = tgt
                    cur_vecs.add(tgt)

            elif isinstance(st, LetStmt):
                r_direct = {p.name: f"{p.name}_ref[...]" for p in tensor_inputs if in_mode.get(p.name) == "row_m"}
                r_em = _PallasExprEmitter(tp, cur_vm, direct_tensor_exprs=r_direct, extra_lines=lines, indent=ind)
                vc = r_em.emit(st.rhs)
                lines.append(f"{ind}{st.targets[0]} = {vc}")
                cur_vm[st.targets[0]] = st.targets[0]
                if bool(_collect_free_vars(st.rhs) & cur_vecs):
                    cur_vecs.add(st.targets[0])

            elif isinstance(st, StoreStmt):
                r_direct = {p.name: f"{p.name}_ref[...]" for p in tensor_inputs if in_mode.get(p.name) == "row_m"}
                r_em = _PallasExprEmitter(tp, cur_vm, direct_tensor_exprs=r_direct, extra_lines=lines, indent=ind)
                vc = r_em.emit(st.rhs)
                val_1d = f"jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm,))"
                omode = out_mode[st.target]
                if omode == "row_mb":
                    lines.append(f"{ind}{st.target}_ref[:, 0] = _bean_store_cast({val_1d}, {st.target}_ref.dtype)")
                else:
                    lines.append(f"{ind}{st.target}_ref[...] = _bean_store_cast({val_1d}, {st.target}_ref.dtype)")

            elif isinstance(st, ParStmt):
                p_contracts = find_contracts_in_stmt(st)
                tag = f"sp{s_idx}_{'st' if single_tile_mode else 'ml'}"
                if not p_contracts and sumvec_dim is not None and st.bound == sumvec_dim:
                    # Direct vector-accumulator store over (_bm, _dv_pad) (e.g. `flce_bwd_dh`)
                    sv_vm: Dict[str, str] = {
                        k_v: (f"({v_v})[:, None]" if (k_v in cur_vecs and k_v not in sumvec_vars) else v_v)
                        for k_v, v_v in cur_vm.items()
                    }
                    sv_vm[st.var] = "jnp.arange(_dv_pad, dtype=jnp.int32)[None, :]"
                    sv_em = _PallasExprEmitter(
                        tp,
                        sv_vm,
                        vec_var_map={sv: sv for sv in sumvec_vars},
                        extra_lines=lines,
                        indent=ind,
                    )
                    for ist in st.body:
                        if isinstance(ist, LetStmt):
                            vc = sv_em.emit(ist.rhs)
                            lines.append(f"{ind}_{tag}_v_{ist.targets[0]} = {vc}")
                            sv_em.var_map[ist.targets[0]] = f"_{tag}_v_{ist.targets[0]}"
                        elif isinstance(ist, StoreStmt):
                            vc = sv_em.emit(ist.rhs)
                            lines.append(
                                f"{ind}{ist.target}_ref[...] = _bean_store_cast("
                                f"jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm, _dv_pad)), {ist.target}_ref.dtype)"
                            )
                        else:
                            raise BeanCompileError(f"Pallas streaming SumVec inner par unsupported stmt {type(ist).__name__}")
                elif single_tile_mode and cached_key_to_acc:
                    p_lets = {ist.targets[0]: ist.rhs for ist in st.body if isinstance(ist, LetStmt) and len(ist.targets) == 1}
                    reused_map = {
                        c_ex.node_id: cached_key_to_acc[_canon_contract_keys(tp, c_ex, st.var, p_lets)]
                        for c_ex in p_contracts
                    }
                    _emit_post_par_eval(st, reused_map, cur_vm, cur_vecs, ind, tag)
                else:
                    lines.append(f"{ind}def _{tag}_pbody(_ni, _unused):")
                    lines.append(f"{ind}    _n0 = _ni * _bn")
                    lines.append(f"{ind}    _offs_n = _n0 + jnp.arange(_bn, dtype=jnp.int32)")
                    lines.append(f"{ind}    _mask_n = _offs_n < {st.bound}")
                    c_map, _uk = _emit_contract_group_for_n_tile(p_contracts, st.var, st.body, ind + "    ", tag)
                    _emit_post_par_eval(st, c_map, cur_vm, cur_vecs, ind + "    ", tag)
                    lines.append(f"{ind}    return None")
                    lines.append(f"{ind}lax.fori_loop(0, _cdiv({st.bound}, _bn), _{tag}_pbody, None)")
            else:
                raise BeanCompileError(f"Pallas streaming contract-fold unsupported stmt {type(st).__name__}")

    if single_tile_eligible:
        lines.append(f"        if {n_dim0} <= _bn:")
        _emit_stream_sequence("            ", single_tile_mode=True)
        lines.append("        else:")
        _emit_stream_sequence("            ", single_tile_mode=False)
    else:
        _emit_stream_sequence("        ", single_tile_mode=False)

    lines.append("    _in_specs = [")
    lines.extend(in_spec_lines)
    lines.append("    ]")
    lines.append("    _out_specs = [")
    lines.extend(out_spec_lines)
    lines.append("    ]")
    lines.append("    _out_shape = [")
    lines.extend(out_struct_lines)
    lines.append("    ]")
    cp_arg = _compiler_params_arg(sched, grid_arity)
    lines.append(
        f"    _raw_outs = pl.pallas_call(_{kernel_name}_pallas_kernel, "
        f"out_shape=_out_shape, grid=_grid, in_specs=_in_specs, out_specs=_out_specs, "
        f"interpret=_interpret{cp_arg})({', '.join(in_arg_names)})"
    )
    ret_names: List[str] = []
    for oi, p in enumerate(tp.program.outputs):
        log_sh = "(" + ", ".join(p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        lines.append(f"    {p.name} = _unpad_to_shape(_raw_outs[{oi}], {log_sh})")
        ret_names.append(p.name)
    if len(ret_names) == 1:
        lines.append(f"    return {ret_names[0]}")
    else:
        lines.append(f"    return ({', '.join(ret_names)})")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 9. Class 5: Two-Phase FlashAttention (`OnlineSoftmax(D)` + P1-6 BlockMask)
# ============================================================================

def _emit_pallas_attention(
    tp: TypedProgram,
    cls: TileProgramIR,
    kernel_name: str,
    sched: PallasSchedule,
) -> str:
    lines = _emit_module_header(tp, cls, sched)
    run_lines, tensor_inputs, _scalar_inputs = _emit_run_signature_and_prolog(tp, kernel_name, sched)
    lines.extend(run_lines)

    batch_pars = cls.outer_pars[:-1]
    par_q = cls.outer_pars[-1]
    bm = cls.block_mask

    attn_let, attn_fold, attn_monoid = next(
        (lst, fld, mi) for (lst, fld, mi) in cls.folds if "OnlineSoftmax" in mi.components
    )
    assert attn_monoid.vec_dim is not None
    d_dim = attn_monoid.vec_dim
    m_var, l_var, ovec_var = attn_let.targets[0], attn_let.targets[1], attn_let.targets[2]

    # Unwrap outer `mask(cond, (lift_lse(score), V[..., :]), absent)`
    absent_lets: Dict[str, Expr] = {}
    fold_let_env: Dict[str, Expr] = {}
    fold_stmt_idx = cls.body_stmts.index(attn_let)
    for st in cls.body_stmts[:fold_stmt_idx]:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            fold_let_env[st.targets[0]] = st.rhs
    for bst in attn_fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1:
            fold_let_env[bst.targets[0]] = bst.rhs
            if _expr_contains_absent(bst.rhs, absent_lets):
                absent_lets[bst.targets[0]] = bst.rhs

    whole_act_cond, fold_res_unwrapped = _unwrap_absent_in_fold(attn_fold.result, absent_lets)
    if not isinstance(fold_res_unwrapped, TupleExpr) or len(fold_res_unwrapped.elems) != 2:
        raise BeanCompileError("Pallas attention emitter requires OnlineSoftmax tuple `(lift_lse(score), V[..., :])`")
    score_res_e, v_res_raw = fold_res_unwrapped.elems[0], fold_res_unwrapped.elems[1]
    v_act_cond, v_res_e = _unwrap_absent_in_fold(v_res_raw, absent_lets)
    if not isinstance(v_res_e, IndexExpr) or v_res_e.indices[-1] is not None:
        raise BeanCompileError("Pallas attention emitter requires V slice `V[..., :]` in OnlineSoftmax tuple")
    v_param = tp.input_map[v_res_e.tensor]

    score_act_cond, score_inner = _unwrap_absent_in_fold(score_res_e, absent_lets)
    act_cond = whole_act_cond
    for extra_c in (score_act_cond, v_act_cond):
        if extra_c is not None:
            act_cond = extra_c if act_cond is None else BinOp("&&", act_cond, extra_c)

    sentinel_cond: Optional[Expr] = None
    sentinel_let_unmasked: Dict[str, Expr] = {}
    for bst in attn_fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and isinstance(bst.rhs, MaskExpr):
            if _is_neg_inf_sentinel(bst.rhs.false_val):
                sentinel_cond = bst.rhs.cond
                sentinel_let_unmasked[bst.targets[0]] = bst.rhs.true_val

    eff_cond = act_cond if act_cond is not None else sentinel_cond
    eff_cond_exp = _expand_lets_expr(eff_cond, fold_let_env) if eff_cond is not None else None
    rt_full_guard = _extract_runtime_full_or_guard(eff_cond_exp, par_q.var, attn_fold.var)

    qk_contract = find_contracts_in_expr(attn_fold)[0]
    cinfo = tp.contracts[qk_contract.node_id]
    q_param = tp.input_map[cinfo.lhs_tensor]
    k_param = tp.input_map[cinfo.rhs_tensor]
    qk_d_dim = cinfo.k_dim

    early_terms = [f"{p.bound} <= 0" for p in batch_pars] + [
        f"{par_q.bound} <= 0",
        f"{attn_fold.bound} <= 0",
        f"{qk_d_dim} <= 0",
        f"{d_dim} <= 0",
    ]
    lines.extend(_emit_empty_early_return(tp, " or ".join(dict.fromkeys(early_terms))))

    exact_bm_2d = False
    bm_sched = sched.block_m
    bn_sched = sched.block_n
    if bm is not None and bm.mask_kind == "block_mask_2d" and bm.block_mask_buf is not None:
        q_t = int(bm.block_mask_q_tile)
        kv_t = int(bm.block_mask_kv_tile)
        if q_t >= 8 and kv_t >= 8:
            bm_sched = q_t
            bn_sched = kv_t
            exact_bm_2d = True

    if exact_bm_2d:
        lines.append(f"    _bm = {bm_sched}")
        lines.append(f"    _bn = {bn_sched}")
    else:
        lines.append(f"    _bm = {_tile_dim_expr(par_q.bound, bm_sched, sched, is_row_tpu=True, min_gpu_pow2=16)}")
        lines.append(f"    _bn = {_tile_dim_expr(attn_fold.bound, bn_sched, sched, is_row_tpu=False, min_gpu_pow2=16)}")
    lines.append(f"    _q_pad = {_pad_dim_expr(par_q.bound, '_bm', sched, tpu_min_align=8)}")
    lines.append(f"    _kv_pad = {_pad_dim_expr(attn_fold.bound, '_bn', sched, tpu_min_align=128)}")
    if sched.backend == "mosaic_tpu" and sched.tpu_align_8x128:
        lines.append(f"    _dk_pad = _round_up({qk_d_dim}, 128)")
        lines.append(f"    _dv_pad = _round_up({d_dim}, 128)")
    elif sched.backend == "gpu_triton":
        lines.append(f"    _dk_pad = max(16, _next_pow2({qk_d_dim}))")
        lines.append(f"    _dv_pad = max(16, _next_pow2({d_dim}))")
    else:
        lines.append(f"    _dk_pad = {qk_d_dim}")
        lines.append(f"    _dv_pad = {d_dim}")
    lines.append("    _nkv = _cdiv(_kv_pad, _bn)")

    grid_dims = [bp.bound for bp in batch_pars] + ["_cdiv(_q_pad, _bm)"]
    grid_arity = len(grid_dims)
    lines.append(f"    _grid = ({', '.join(grid_dims)}{',' if grid_arity == 1 else ''})")
    lam_args = [f"_g{i}" for i in range(grid_arity)]
    lam_hdr = f"lambda {', '.join(lam_args)}"
    batch_var_to_g = {bp.var: f"_g{i}" for i, bp in enumerate(batch_pars)}
    gm_arg = f"_g{grid_arity - 1}"

    # Helper to translate batch index expression in K/V BlockSpec `index_map` (e.g., GQA `kv_h = clamp_idx(floordiv(h, gqa_groups), H_kv)`)
    idx_em = _PallasExprEmitter(tp, dict(batch_var_to_g))

    def _emit_batch_idx_for_spec(expr: Expr) -> str:
        exp = _expand_lets_expr(expr, fold_let_env)
        return idx_em.emit(exp)

    # Plan input BlockSpecs
    in_spec_lines: List[str] = []
    in_arg_names: List[str] = []
    in_mode: Dict[str, str] = {}
    for p in tensor_inputs:
        if p.name == q_param.name:
            pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_q_pad", "_dk_pad"]) + ")"
            b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_bm", "_dk_pad"]) + ")"
            b_ix = "(" + ", ".join([_emit_batch_idx_for_spec(ix) for ix in cinfo.lhs_prefix_exprs[:-1]] + [gm_arg, "0"]) + ")"
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
            in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
            in_mode[p.name] = "q_tile"
        elif p.name == k_param.name:
            pad_sh = "(" + ", ".join(list(p.shape[:-2]) + ["_kv_pad", "_dk_pad"]) + ")"
            b_sh = "(" + ", ".join(["None"] * (len(p.shape) - 2) + ["_kv_pad", "_dk_pad"]) + ")"
            b_ix = "(" + ", ".join([_emit_batch_idx_for_spec(ix) for ix in cinfo.rhs_prefix_exprs[:-1]] + ["0", "0"]) + ")"
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
            in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
            in_mode[p.name] = "k_mat"
        elif p.name == v_param.name:
            pad_sh = "(" + ", ".join(list(p.shape[:-2]) + ["_kv_pad", "_dv_pad"]) + ")"
            b_sh = "(" + ", ".join(["None"] * (len(p.shape) - 2) + ["_kv_pad", "_dv_pad"]) + ")"
            v_pref = [ix for ix in v_res_e.indices[:-1] if ix is not None]
            b_ix = "(" + ", ".join([_emit_batch_idx_for_spec(ix) for ix in v_pref[:-1]] + ["0", "0"]) + ")"
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {pad_sh})")
            in_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
            in_mode[p.name] = "v_mat"
        else:
            sh_s = _tpu_full_shape_expr(p.shape, sched)
            lines.append(f"    _{p.name}_p = _pad_to_shape(_{p.name}_in, {sh_s})")
            zeros = ", ".join("0" for _ in p.shape)
            in_spec_lines.append(
                f"        pl.BlockSpec(_{p.name}_p.shape, {lam_hdr}: ({zeros}{',' if len(p.shape) == 1 else ''})),"
            )
            in_mode[p.name] = "full"
        in_arg_names.append(f"_{p.name}_p")

    # Plan output BlockSpecs (O[..., N, D], optional LSE[..., N])
    out_struct_lines: List[str] = []
    out_spec_lines: List[str] = []
    out_mode: Dict[str, str] = {}
    for p in tp.program.outputs:
        dt_s = _BEAN_TO_JNP_STR[p.dtype]
        if len(p.shape) == len(batch_pars) + 2:
            pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_q_pad", "_dv_pad"]) + ")"
            b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_bm", "_dv_pad"]) + ")"
            b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + [gm_arg, "0"]) + ")"
            out_struct_lines.append(f"        jax.ShapeDtypeStruct({pad_sh}, {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
            out_mode[p.name] = "o_tile"
        else:
            pad_sh = "(" + ", ".join([bp.bound for bp in batch_pars] + ["_q_pad"]) + ")"
            b_sh = "(" + ", ".join(["None"] * len(batch_pars) + ["_bm"]) + ")"
            b_ix = "(" + ", ".join([batch_var_to_g[bp.var] for bp in batch_pars] + [gm_arg]) + ")"
            out_struct_lines.append(f"        jax.ShapeDtypeStruct({pad_sh}, {dt_s}),")
            out_spec_lines.append(f"        pl.BlockSpec({b_sh}, {lam_hdr}: {b_ix}),")
            out_mode[p.name] = "row_tile"

    # Kernel definition
    ref_params = [f"{p.name}_ref" for p in tensor_inputs] + [f"{p.name}_ref" for p in tp.program.outputs]
    lines.append(f"    def _{kernel_name}_pallas_kernel({', '.join(ref_params)}):")
    pre_vm: Dict[str, str] = {}
    for bi, bp in enumerate(batch_pars):
        lines.append(f"        {bp.var} = jnp.asarray(pl.program_id({bi}), dtype=jnp.int32)")
        pre_vm[bp.var] = bp.var
    lines.append(f"        _pid_m = pl.program_id({grid_arity - 1})")
    lines.append("        _q_start = _pid_m * _bm")
    lines.append(f"        _q_end = jnp.minimum(_q_start + _bm - 1, {par_q.bound} - 1)")
    lines.append("        _offs_m = _q_start + jnp.arange(_bm, dtype=jnp.int32)")
    lines.append(f"        _mask_m = _offs_m < {par_q.bound}")
    pre_vm[par_q.var] = "_offs_m"

    # Pre-fold let statements (e.g. kv_h, hs)
    pre_em = _PallasExprEmitter(tp, pre_vm, extra_lines=lines, indent="        ")
    pre_q_vars: Set[str] = {par_q.var}
    for st in cls.body_stmts[:fold_stmt_idx]:
        if isinstance(st, LetStmt):
            vc = pre_em.emit(st.rhs)
            lines.append(f"        {st.targets[0]} = {vc}")
            pre_em.var_map[st.targets[0]] = st.targets[0]
            if bool(_collect_free_vars(st.rhs) & pre_q_vars):
                pre_q_vars.add(st.targets[0])
        else:
            raise BeanCompileError(f"Pallas attention pre-fold unsupported stmt {type(st).__name__}")

    lines.append(f"        _q_tile = {q_param.name}_ref[...]")
    lines.append(
        f"        _init_carry = ("
        f"jnp.full((_bm,), jnp.float32(-jnp.inf), dtype=jnp.float32), "
        f"jnp.zeros((_bm,), dtype=jnp.float32), "
        f"jnp.zeros((_bm, _dv_pad), dtype=jnp.float32))"
    )

    # Emit two-phase KV step helpers: `_kv_step_interior` (0 mask) and `_kv_step_boundary` (-jnp.inf mask)
    def _emit_kv_step_fn(fn_name: str, apply_mask: bool) -> None:
        lines.append(f"        def {fn_name}(_kv_blk, _carry):")
        lines.append("            _m_cur, _l_cur, _o_cur = _carry")
        lines.append("            _kv0 = _kv_blk * _bn")
        lines.append("            _offs_n = _kv0 + jnp.arange(_bn, dtype=jnp.int32)")
        if apply_mask:
            lines.append(f"            _mask_n = _offs_n < {attn_fold.bound}")
        lines.append(f"            _k_tile = {k_param.name}_ref[pl.ds(_kv0, _bn), :]")
        q_d, k_d = _dot_operands_code("_q_tile", q_param.dtype, "jnp.swapaxes(_k_tile, 0, 1)", k_param.dtype)
        lines.append(f"            _qk = jnp.dot({q_d}, {k_d}, preferred_element_type=jnp.float32)")

        f_vm = {
            k_v: (f"({v_v})[:, None]" if k_v in pre_q_vars else v_v)
            for k_v, v_v in pre_em.var_map.items()
        }
        f_vm[attn_fold.var] = "_offs_n[None, :]"
        fold_em = _PallasExprEmitter(
            tp,
            f_vm,
            contract_map={qk_contract.node_id: "_qk"},
            extra_lines=lines,
            indent="            ",
        )
        for bst in attn_fold.body_stmts:
            if isinstance(bst, LetStmt):
                if len(bst.targets) == 1 and bst.targets[0] in absent_lets:
                    continue
                rhs_e = (
                    sentinel_let_unmasked[bst.targets[0]]
                    if (not apply_mask and len(bst.targets) == 1 and bst.targets[0] in sentinel_let_unmasked)
                    else bst.rhs
                )
                vc = fold_em.emit(rhs_e)
                lines.append(f"            _fl_{bst.targets[0]} = {vc}")
                fold_em.var_map[bst.targets[0]] = f"_fl_{bst.targets[0]}"

        score_code = fold_em.emit(score_inner)
        if apply_mask:
            if act_cond is not None:
                act_c = fold_em.emit(act_cond)
                valid_mn = f"jnp.logical_and(_mask_n[None, :], {act_c})"
            else:
                valid_mn = "jnp.broadcast_to(_mask_n[None, :], (_bm, _bn))"
            lines.extend([
                f"            _s_valid = {valid_mn}",
                f"            _s_tile = jnp.where(_s_valid, jnp.asarray({score_code}, dtype=jnp.float32), jnp.float32(-jnp.inf))",
                "            _m_ij = jnp.max(_s_tile, axis=1)",
                "            _m_new = jnp.maximum(_m_cur, _m_ij)",
                "            _m_safe = jnp.where(_m_new == -jnp.inf, jnp.float32(0.0), _m_new)",
                "            _alpha = jnp.where(_m_cur == -jnp.inf, jnp.float32(0.0), jnp.exp(_m_cur - _m_safe))",
                "            _p = jnp.where(_s_valid, jnp.exp(_s_tile - _m_safe[:, None]), jnp.float32(0.0))",
            ])
        else:
            lines.extend([
                f"            _s_tile = jnp.asarray({score_code}, dtype=jnp.float32)",
                "            _m_ij = jnp.max(_s_tile, axis=1)",
                "            _m_new = jnp.maximum(_m_cur, _m_ij)",
                "            _m_safe = jnp.where(_m_new == -jnp.inf, jnp.float32(0.0), _m_new)",
                "            _alpha = jnp.where(_m_cur == -jnp.inf, jnp.float32(0.0), jnp.exp(_m_cur - _m_safe))",
                "            _p = jnp.exp(_s_tile - _m_safe[:, None])",
            ])

        lines.append(f"            _v_tile = {v_param.name}_ref[pl.ds(_kv0, _bn), :]")
        p_d, v_d = _dot_operands_code("_p", "f32", "_v_tile", v_param.dtype)
        lines.extend([
            "            _l_new = (_l_cur * _alpha + jnp.sum(_p, axis=1)).astype(jnp.float32)",
            f"            _o_new = (_o_cur * _alpha[:, None] + jnp.dot({p_d}, {v_d}, preferred_element_type=jnp.float32)).astype(jnp.float32)",
            "            return (_m_new.astype(jnp.float32), _l_new, _o_new)",
        ])

    _emit_kv_step_fn("_kv_step_interior", apply_mask=False)
    _emit_kv_step_fn("_kv_step_boundary", apply_mask=True)

    # Optional runtime-full OR guard (e.g. `causal == 0`)
    if rt_full_guard is not None:
        rt_em = _PallasExprEmitter(tp, pre_em.var_map, extra_lines=lines, indent="        ")
        lines.append(f"        _rt_full = ({rt_em.emit(rt_full_guard)})")

    # Optional per-Q-block bounds (`kv_min_buf`, `kv_max_buf`)
    has_kv_bounds = False
    if bm is not None and (bm.kv_min_buf is not None or bm.kv_max_buf is not None) and eff_cond_exp is not None:
        lines.append("        _kb_lo = jnp.int32(0)")
        lines.append(f"        _kb_hi = jnp.int32({attn_fold.bound})")
        lines.append("        _kb_full_lo = jnp.int32(0)")
        lines.append(f"        _kb_full_hi = jnp.int32({attn_fold.bound})")
        if bm.kv_min_buf is not None:
            kmin_exprs = _find_index_exprs_for_tensor(eff_cond_exp, bm.kv_min_buf)
            if kmin_exprs:
                kmin_c = pre_em.emit(kmin_exprs[0])
                lines.append(f"        _kmin_v = jnp.broadcast_to(jnp.asarray({kmin_c}, dtype=jnp.int32), (_bm,))")
                lines.append(f"        _kb_lo = jnp.clip(jnp.min(jnp.where(_mask_m, _kmin_v, jnp.int32({attn_fold.bound}))), 0, {attn_fold.bound})")
                lines.append(f"        _kb_full_lo = jnp.clip(jnp.max(jnp.where(_mask_m, _kmin_v, jnp.int32(0))), 0, {attn_fold.bound})")
                has_kv_bounds = True
        if bm.kv_max_buf is not None:
            kmax_exprs = _find_index_exprs_for_tensor(eff_cond_exp, bm.kv_max_buf)
            if kmax_exprs:
                kmax_c = pre_em.emit(kmax_exprs[0])
                lines.append(f"        _kmax_v = jnp.broadcast_to(jnp.asarray({kmax_c}, dtype=jnp.int32), (_bm,))")
                lines.append(f"        _kb_hi = jnp.clip(jnp.max(jnp.where(_mask_m, _kmax_v, jnp.int32(0))), 0, {attn_fold.bound})")
                lines.append(f"        _kb_full_hi = jnp.clip(jnp.min(jnp.where(_mask_m, _kmax_v, jnp.int32({attn_fold.bound}))), 0, {attn_fold.bound})")
                has_kv_bounds = True

    mkind = bm.mask_kind if bm is not None else "none"
    causal_off_s = bm.causal_offset_expr if bm is not None else "0"
    lines.append("        _state = _init_carry")

    # P1-6 Two-phase KV loop schedule dispatch
    if mkind == "block_mask_2d" and exact_bm_2d and bm is not None and bm.block_mask_buf is not None and eff_cond_exp is not None:
        bm_exprs = _find_index_exprs_for_tensor(eff_cond_exp, bm.block_mask_buf)
        if bm_exprs:
            lo_blk = "(_kb_lo // _bn)" if has_kv_bounds else "0"
            hi_tok = "_kb_hi" if has_kv_bounds else f"jnp.int32({attn_fold.bound})"
            if bm.causal and rt_full_guard is None:
                hi_tok = f"jnp.minimum({hi_tok}, jnp.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound}))"
            lines.append(f"        _bm_lo_blk = jnp.int32({lo_blk})")
            lines.append(f"        _bm_hi_blk = jnp.maximum((jnp.maximum({hi_tok}, 0) + _bn - 1) // _bn, _bm_lo_blk)")
            lines.append("        def _bm_loop(_kv_blk, _st):")
            lines.append("            _kv0 = _kv_blk * _bn")
            bm_em = _PallasExprEmitter(
                tp,
                {**pre_em.var_map, par_q.var: "_q_start", attn_fold.var: "_kv0"},
                extra_lines=lines,
                indent="            ",
            )
            bm_code = bm_em.emit(bm_exprs[0])
            lines.append(f"            _bm_val = jnp.asarray({bm_code}, dtype=jnp.int32)")
            full_cond = f"(_bm_val == 2) & (_kv0 + _bn <= {attn_fold.bound})"
            if bm.causal:
                c_ok = f"(_kv0 + _bn - 1 <= _q_start + ({causal_off_s}))"
                full_cond += f" & ({'_rt_full | ' if rt_full_guard is not None else ''}{c_ok})"
            if has_kv_bounds:
                full_cond += " & (_kv0 >= _kb_full_lo) & (_kv0 + _bn <= _kb_full_hi)"
            if bm.doc_id_buf is None and bm.window_expr == "0":
                lines.append("            def _bm_active(_s):")
                lines.append(
                    f"                return lax.cond({full_cond}, "
                    "lambda _x: _kv_step_interior(_kv_blk, _x), "
                    "lambda _x: _kv_step_boundary(_kv_blk, _x), _s)"
                )
            else:
                lines.append("            def _bm_active(_s):")
                lines.append("                return _kv_step_boundary(_kv_blk, _s)")
            lines.append("            return lax.cond(_bm_val != 0, _bm_active, lambda _s: _s, _st)")
            lines.append("        _state = lax.fori_loop(_bm_lo_blk, _bm_hi_blk, _bm_loop, _state)")
        else:
            lines.append("        _state = lax.fori_loop(0, _nkv, _kv_step_boundary, _state)")

    elif mkind == "doc_id" and bm is not None and bm.doc_id_buf is not None and eff_cond_exp is not None:
        doc_exprs = _find_index_exprs_for_tensor(eff_cond_exp, bm.doc_id_buf)
        q_doc_e = next((de for de in doc_exprs if par_q.var in _collect_free_vars(de)), None)
        k_doc_e = next((de for de in doc_exprs if attn_fold.var in _collect_free_vars(de)), None)
        if q_doc_e is not None and k_doc_e is not None:
            qd_c = pre_em.emit(q_doc_e)
            lines.append(f"        _q_doc = jnp.broadcast_to(jnp.asarray({qd_c}, dtype=jnp.int32), (_bm,))")
            lines.append("        _q_doc_min = jnp.min(jnp.where(_mask_m, _q_doc, jnp.int32(2147483647)))")
            lines.append("        _q_doc_max = jnp.max(jnp.where(_mask_m, _q_doc, jnp.int32(-2147483648)))")
            lo_blk = "(_kb_lo // _bn)" if has_kv_bounds else "0"
            hi_tok = "_kb_hi" if has_kv_bounds else f"jnp.int32({attn_fold.bound})"
            if bm.causal:
                c_hi = f"jnp.minimum({hi_tok}, jnp.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound}))"
                hi_tok = f"jnp.where(_rt_full, {hi_tok}, {c_hi})" if rt_full_guard is not None else c_hi
            lines.append(f"        _doc_lo_blk = jnp.int32({lo_blk})")
            lines.append(f"        _doc_hi_blk = jnp.maximum((jnp.maximum({hi_tok}, 0) + _bn - 1) // _bn, _doc_lo_blk)")
            lines.append("        def _doc_loop(_kv_blk, _st):")
            lines.append("            _kv0 = _kv_blk * _bn")
            lines.append("            _doc_on = _kv0 + jnp.arange(_bn, dtype=jnp.int32)")
            lines.append(f"            _doc_mn = _doc_on < {attn_fold.bound}")
            kd_em = _PallasExprEmitter(tp, {**pre_em.var_map, attn_fold.var: "_doc_on"}, extra_lines=lines, indent="            ")
            kd_c = kd_em.emit(k_doc_e)
            lines.append(f"            _k_doc = jnp.broadcast_to(jnp.asarray({kd_c}, dtype=jnp.int32), (_bn,))")
            lines.append("            _k_doc_min = jnp.min(jnp.where(_doc_mn, _k_doc, jnp.int32(2147483647)))")
            lines.append("            _k_doc_max = jnp.max(jnp.where(_doc_mn, _k_doc, jnp.int32(-2147483648)))")
            lines.append("            _doc_hit = (_k_doc_max >= _q_doc_min) & (_k_doc_min <= _q_doc_max)")
            full_doc = f"(_q_doc_min == _q_doc_max) & (_k_doc_min == _k_doc_max) & (_q_doc_min == _k_doc_min) & (_kv0 + _bn <= {attn_fold.bound})"
            if bm.causal:
                c_ok = f"(_kv0 + _bn - 1 <= _q_start + ({causal_off_s}))"
                full_doc += f" & ({'_rt_full | ' if rt_full_guard is not None else ''}{c_ok})"
            if has_kv_bounds:
                full_doc += " & (_kv0 >= _kb_full_lo) & (_kv0 + _bn <= _kb_full_hi)"
            lines.append("            def _doc_active(_s):")
            if bm.window_expr == "0":
                lines.append(
                    f"                return lax.cond({full_doc}, "
                    "lambda _x: _kv_step_interior(_kv_blk, _x), "
                    "lambda _x: _kv_step_boundary(_kv_blk, _x), _s)"
                )
            else:
                lines.append("                return _kv_step_boundary(_kv_blk, _s)")
            lines.append("            return lax.cond(_doc_hit, _doc_active, lambda _s: _s, _st)")
            lines.append("        _state = lax.fori_loop(_doc_lo_blk, _doc_hi_blk, _doc_loop, _state)")
        else:
            lines.append("        _state = lax.fori_loop(0, _nkv, _kv_step_boundary, _state)")

    elif mkind == "sink_window" and bm is not None and rt_full_guard is None:
        win_s, sink_s = bm.window_expr, bm.sink_expr
        lines.extend([
            f"        _sink_hi = jnp.clip(jnp.int32({sink_s}), 0, {attn_fold.bound})",
            "        _sink_full_end = _sink_hi // _bn",
            "        _sink_blk_end = (_sink_hi + _bn - 1) // _bn",
            f"        _win_lo_blk = jnp.maximum(jnp.maximum(_q_start - ({win_s}), 0) // _bn, _sink_blk_end)",
            f"        _win_hi_tok = jnp.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound})" if bm.causal else f"        _win_hi_tok = jnp.int32({attn_fold.bound})",
            "        _win_hi_blk = jnp.maximum((jnp.maximum(_win_hi_tok, 0) + _bn - 1) // _bn, _win_lo_blk)",
            f"        _win_fl_blk = (jnp.maximum(_q_end - ({win_s}) + 1, 0) + _bn - 1) // _bn",
            "        _win_full_start = jnp.minimum(jnp.maximum(_win_fl_blk, _win_lo_blk), _win_hi_blk)",
            f"        _win_fh_tok = jnp.minimum(_q_start + ({causal_off_s}) + 1, {attn_fold.bound})" if bm.causal else f"        _win_fh_tok = jnp.int32({attn_fold.bound})",
            "        _win_full_end = jnp.minimum(jnp.maximum(jnp.maximum(_win_fh_tok, 0) // _bn, _win_full_start), _win_hi_blk)",
            "        _state = lax.fori_loop(0, _sink_full_end, _kv_step_interior, _state)",
            "        _state = lax.fori_loop(_sink_full_end, _sink_blk_end, _kv_step_boundary, _state)",
            "        _state = lax.fori_loop(_win_lo_blk, _win_full_start, _kv_step_boundary, _state)",
            "        _state = lax.fori_loop(_win_full_start, _win_full_end, _kv_step_interior, _state)",
            "        _state = lax.fori_loop(_win_full_end, _win_hi_blk, _kv_step_boundary, _state)",
        ])

    elif mkind == "prefix_lm" and bm is not None:
        pfx_s = bm.prefix_len_expr
        if rt_full_guard is not None:
            lines.extend([
                f"        _kv_hi = jnp.where(_rt_full, jnp.int32({attn_fold.bound}), jnp.minimum(jnp.maximum(jnp.int32({pfx_s}), _q_end + ({causal_off_s}) + 1), {attn_fold.bound}))",
                f"        _full_hi = jnp.where(_rt_full, jnp.int32({attn_fold.bound}), jnp.minimum(jnp.maximum(jnp.int32({pfx_s}), _q_start + ({causal_off_s}) + 1), {attn_fold.bound}))",
            ])
        else:
            lines.extend([
                f"        _kv_hi = jnp.minimum(jnp.maximum(jnp.int32({pfx_s}), _q_end + ({causal_off_s}) + 1), {attn_fold.bound})",
                f"        _full_hi = jnp.minimum(jnp.maximum(jnp.int32({pfx_s}), _q_start + ({causal_off_s}) + 1), {attn_fold.bound})",
            ])
        lines.extend([
            "        _full_end_blk = jnp.maximum(_full_hi, 0) // _bn",
            "        _kv_end_blk = jnp.maximum((jnp.maximum(_kv_hi, 0) + _bn - 1) // _bn, _full_end_blk)",
            "        _state = lax.fori_loop(0, _full_end_blk, _kv_step_interior, _state)",
            "        _state = lax.fori_loop(_full_end_blk, _kv_end_blk, _kv_step_boundary, _state)",
        ])

    elif mkind == "sliding_window" and bm is not None and rt_full_guard is None:
        win_s = bm.window_expr
        lines.extend([
            f"        _kv_lo_blk = jnp.maximum(_q_start - ({win_s}), 0) // _bn",
            f"        _kv_hi_tok = jnp.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound})" if bm.causal else f"        _kv_hi_tok = jnp.int32({attn_fold.bound})",
            "        _kv_hi_blk = jnp.maximum((jnp.maximum(_kv_hi_tok, 0) + _bn - 1) // _bn, _kv_lo_blk)",
            f"        _fl_blk = (jnp.maximum(_q_end - ({win_s}) + 1, 0) + _bn - 1) // _bn",
            "        _full_start = jnp.minimum(jnp.maximum(_fl_blk, _kv_lo_blk), _kv_hi_blk)",
            f"        _fh_tok = jnp.minimum(_q_start + ({causal_off_s}) + 1, {attn_fold.bound})" if bm.causal else f"        _fh_tok = jnp.int32({attn_fold.bound})",
            "        _full_end = jnp.minimum(jnp.maximum(jnp.maximum(_fh_tok, 0) // _bn, _full_start), _kv_hi_blk)",
            "        _state = lax.fori_loop(_kv_lo_blk, _full_start, _kv_step_boundary, _state)",
            "        _state = lax.fori_loop(_full_start, _full_end, _kv_step_interior, _state)",
            "        _state = lax.fori_loop(_full_end, _kv_hi_blk, _kv_step_boundary, _state)",
        ])

    elif mkind == "causal" and bm is not None:
        if rt_full_guard is not None:
            lines.extend([
                f"        _kv_hi = jnp.where(_rt_full, jnp.int32({attn_fold.bound}), jnp.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound}))",
                f"        _full_hi = jnp.where(_rt_full, jnp.int32({attn_fold.bound}), jnp.minimum(_q_start + ({causal_off_s}) + 1, {attn_fold.bound}))",
            ])
        else:
            lines.extend([
                f"        _kv_hi = jnp.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound})",
                f"        _full_hi = jnp.minimum(_q_start + ({causal_off_s}) + 1, {attn_fold.bound})",
            ])
        if has_kv_bounds:
            lines.extend([
                "        _kv_lo_blk = _kb_lo // _bn",
                "        _kv_hi = jnp.minimum(_kv_hi, _kb_hi)",
                "        _kv_hi_blk = jnp.maximum((jnp.maximum(_kv_hi, 0) + _bn - 1) // _bn, _kv_lo_blk)",
                "        _full_start = jnp.minimum(jnp.maximum((_kb_full_lo + _bn - 1) // _bn, _kv_lo_blk), _kv_hi_blk)",
                "        _full_end = jnp.minimum(jnp.maximum(jnp.maximum(jnp.minimum(_full_hi, _kb_full_hi), 0) // _bn, _full_start), _kv_hi_blk)",
                "        _state = lax.fori_loop(_kv_lo_blk, _full_start, _kv_step_boundary, _state)",
                "        _state = lax.fori_loop(_full_start, _full_end, _kv_step_interior, _state)",
                "        _state = lax.fori_loop(_full_end, _kv_hi_blk, _kv_step_boundary, _state)",
            ])
        else:
            lines.extend([
                "        _full_end_blk = jnp.maximum(_full_hi, 0) // _bn",
                "        _kv_end_blk = jnp.maximum((jnp.maximum(_kv_hi, 0) + _bn - 1) // _bn, _full_end_blk)",
                "        _state = lax.fori_loop(0, _full_end_blk, _kv_step_interior, _state)",
                "        _state = lax.fori_loop(_full_end_blk, _kv_end_blk, _kv_step_boundary, _state)",
            ])

    elif has_kv_bounds and rt_full_guard is None:
        lines.extend([
            "        _kv_lo_blk = _kb_lo // _bn",
            "        _kv_hi_blk = jnp.maximum((jnp.maximum(_kb_hi, 0) + _bn - 1) // _bn, _kv_lo_blk)",
            "        _full_start = jnp.minimum(jnp.maximum((_kb_full_lo + _bn - 1) // _bn, _kv_lo_blk), _kv_hi_blk)",
            "        _full_end = jnp.minimum(jnp.maximum(jnp.maximum(_kb_full_hi, 0) // _bn, _full_start), _kv_hi_blk)",
            "        _state = lax.fori_loop(_kv_lo_blk, _full_start, _kv_step_boundary, _state)",
            "        _state = lax.fori_loop(_full_start, _full_end, _kv_step_interior, _state)",
            "        _state = lax.fori_loop(_full_end, _kv_hi_blk, _kv_step_boundary, _state)",
        ])

    elif mkind == "none":
        lines.extend([
            f"        _full_end_blk = jnp.int32({attn_fold.bound}) // _bn",
            "        _state = lax.fori_loop(0, _full_end_blk, _kv_step_interior, _state)",
            "        _state = lax.fori_loop(_full_end_blk, _nkv, _kv_step_boundary, _state)",
        ])

    else:
        lines.append("        _state = lax.fori_loop(0, _nkv, _kv_step_boundary, _state)")

    lines.append(f"        {m_var}, {l_var}, {ovec_var} = _state")

    # Post-fold statements with all-masked row zero-NaN guard (`safe_div_vars={l_var}`)
    post_vm = dict(pre_em.var_map)
    post_vm[par_q.var] = "_offs_m"
    post_vm[m_var] = m_var
    post_vm[l_var] = l_var
    post_row_vars: Set[str] = set(pre_q_vars) | {m_var, l_var}

    for st in cls.body_stmts[fold_stmt_idx + 1:]:
        if isinstance(st, LetStmt):
            p_em = _PallasExprEmitter(tp, post_vm, safe_div_vars={l_var}, extra_lines=lines, indent="        ")
            vc = p_em.emit(st.rhs)
            lines.append(f"        {st.targets[0]} = {vc}")
            post_vm[st.targets[0]] = st.targets[0]
            post_row_vars.add(st.targets[0])
        elif isinstance(st, StoreStmt):
            p_em = _PallasExprEmitter(tp, post_vm, safe_div_vars={l_var}, extra_lines=lines, indent="        ")
            vc = p_em.emit(st.rhs)
            lines.append(
                f"        {st.target}_ref[...] = _bean_store_cast("
                f"jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm,)), {st.target}_ref.dtype)"
            )
        elif isinstance(st, ParStmt):
            d_var = st.var
            tile_vm: Dict[str, str] = {
                k_v: (f"({v_v})[:, None]" if k_v in post_row_vars else v_v)
                for k_v, v_v in post_vm.items()
            }
            tile_vm[d_var] = "jnp.arange(_dv_pad, dtype=jnp.int32)[None, :]"
            tile_em = _PallasExprEmitter(
                tp,
                tile_vm,
                vec_var_map={ovec_var: ovec_var},
                safe_div_vars={l_var},
                extra_lines=lines,
                indent="        ",
            )
            for ist in st.body:
                if isinstance(ist, LetStmt):
                    vc = tile_em.emit(ist.rhs)
                    lines.append(f"        _o_{ist.targets[0]} = {vc}")
                    tile_em.var_map[ist.targets[0]] = f"_o_{ist.targets[0]}"
                elif isinstance(ist, StoreStmt):
                    vc = tile_em.emit(ist.rhs)
                    lines.append(
                        f"        {ist.target}_ref[...] = _bean_store_cast("
                        f"jnp.broadcast_to(jnp.asarray({vc}, dtype=jnp.float32), (_bm, _dv_pad)), {ist.target}_ref.dtype)"
                    )
                else:
                    raise BeanCompileError(f"Pallas attention inner par unsupported stmt {type(ist).__name__}")
        else:
            raise BeanCompileError(f"Pallas attention post-fold unsupported stmt {type(st).__name__}")

    lines.append("    _in_specs = [")
    lines.extend(in_spec_lines)
    lines.append("    ]")
    lines.append("    _out_specs = [")
    lines.extend(out_spec_lines)
    lines.append("    ]")
    lines.append("    _out_shape = [")
    lines.extend(out_struct_lines)
    lines.append("    ]")
    cp_arg = _compiler_params_arg(sched, grid_arity)
    lines.append(
        f"    _raw_outs = pl.pallas_call(_{kernel_name}_pallas_kernel, "
        f"out_shape=_out_shape, grid=_grid, in_specs=_in_specs, out_specs=_out_specs, "
        f"interpret=_interpret{cp_arg})({', '.join(in_arg_names)})"
    )
    ret_names: List[str] = []
    for oi, p in enumerate(tp.program.outputs):
        log_sh = "(" + ", ".join(p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        lines.append(f"    {p.name} = _unpad_to_shape(_raw_outs[{oi}], {log_sh})")
        ret_names.append(p.name)
    if len(ret_names) == 1:
        lines.append(f"    return {ret_names[0]}")
    else:
        lines.append(f"    return ({', '.join(ret_names)})")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 10. Structural Verifier: `verify_pallas_strict` (`cert_tier="structural_dsl_v1"`)
# ============================================================================

def _attr_dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _attr_dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _is_float32_node(node: ast.AST) -> bool:
    nm = _attr_dotted_name(node)
    if nm in ("jnp.float32", "jax.numpy.float32", "np.float32", "float32"):
        return True
    if isinstance(node, ast.Constant) and node.value in ("float32", "f32"):
        return True
    return False


def _expr_is_explicit_f32_cast(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        fn = _attr_dotted_name(node.func)
        if fn.endswith(".astype") and node.args and _is_float32_node(node.args[0]):
            return True
        if fn in ("jnp.asarray", "jnp.array", "jnp.float32", "lax.convert_element_type"):
            if fn == "jnp.float32":
                return True
            for kw in node.keywords:
                if kw.arg in ("dtype", "new_dtype") and _is_float32_node(kw.value):
                    return True
            if fn == "lax.convert_element_type" and len(node.args) >= 2 and _is_float32_node(node.args[1]):
                return True
    return False


def _resolve_local_bindings(fn_node: ast.FunctionDef) -> Dict[str, ast.AST]:
    """Collect simple top-level assignments in `fn_node` (excluding nested defs)."""
    env: Dict[str, ast.AST] = {}
    for st in fn_node.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            env[st.targets[0].id] = st.value
    return env


def _deref_expr(node: ast.AST, env: Dict[str, ast.AST], depth: int = 0) -> ast.AST:
    if depth > 6:
        return node
    if isinstance(node, ast.Name) and node.id in env:
        return _deref_expr(env[node.id], env, depth + 1)
    return node


def _extract_const_int(node: ast.AST) -> Optional[int]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _extract_const_int(node.operand)
        return -v if v is not None else None
    return None


def _is_block_spec_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    nm = _attr_dotted_name(node.func)
    return nm in ("pl.BlockSpec", "pallas.BlockSpec", "BlockSpec")


def _extract_sequence_elements(node: ast.AST) -> Optional[List[ast.AST]]:
    if isinstance(node, (ast.Tuple, ast.List)):
        return list(node.elts)
    return None


def _contains_assume_guard(
    launcher_fn: ast.FunctionDef,
    dim: str,
    kind: Literal["divisible", "ge"],
    const: int,
) -> bool:
    """Verify that `launcher_fn` contains a runtime guard enforcing `dim % const == 0` or `dim >= const`."""
    def _is_dim_ref(n: ast.AST) -> bool:
        return isinstance(n, ast.Name) and n.id == dim

    def _check_cmp(cmp_node: ast.Compare, is_assert: bool) -> bool:
        if len(cmp_node.ops) != 1 or len(cmp_node.comparators) != 1:
            return False
        lhs = cmp_node.left
        op = cmp_node.ops[0]
        rhs = cmp_node.comparators[0]
        if kind == "divisible":
            if isinstance(lhs, ast.BinOp) and isinstance(lhs.op, ast.Mod):
                if _is_dim_ref(lhs.left) and _extract_const_int(lhs.right) == const and _extract_const_int(rhs) == 0:
                    if is_assert and isinstance(op, ast.Eq):
                        return True
                    if not is_assert and isinstance(op, ast.NotEq):
                        return True
        elif kind == "ge":
            if _is_dim_ref(lhs) and _extract_const_int(rhs) == const:
                if is_assert and isinstance(op, ast.GtE):
                    return True
                if not is_assert and isinstance(op, ast.Lt):
                    return True
            if _is_dim_ref(lhs) and _extract_const_int(rhs) == const - 1:
                if is_assert and isinstance(op, ast.Gt):
                    return True
                if not is_assert and isinstance(op, ast.LtE):
                    return True
        return False

    for st in launcher_fn.body:
        if isinstance(st, ast.If) and isinstance(st.test, ast.Compare):
            if _check_cmp(st.test, is_assert=False):
                # Must raise an exception inside the `if` body!
                if any(isinstance(sub, ast.Raise) for sub in ast.walk(st)):
                    return True
        elif isinstance(st, ast.Assert) and isinstance(st.test, ast.Compare):
            if _check_cmp(st.test, is_assert=True):
                return True
    return False


def verify_pallas_strict(
    tile_ir: TileProgramIR,
    pallas_src: str,
) -> PallasVerificationReport:
    """Strictly verify a generated Pallas Python module against `tile_ir` via pure-stdlib AST inspection.

    Checks:
      1. Clean `ast.parse(pallas_src)`.
      2. Valid `pl.pallas_call` invocation, positive `grid` arity & bounds.
      3. `in_specs` & `out_specs` `pl.BlockSpec` counts matching tensor inputs/outputs,
         with non-empty valid `block_shape` and arity/rank-consistent non-negative `index_map`.
      4. `preferred_element_type=jnp.float32` (or explicit `jnp.float32` upcasting) on
         every contraction dot product.
      5. Pure-Ref kernel body: NO `global`/`nonlocal`, NO writes to input Refs
         (`in_ref[...] = ...`), NO impure mutations.
      6. Host `assume` guards present in `run_<op>` for every clause in `tile_ir.assumptions`.

    Stamps `cert_tier = "structural_dsl_v1"`.
    """
    cert_tier = "structural_dsl_v1"
    errors: List[str] = []
    warnings: List[str] = []

    try:
        tree = ast.parse(pallas_src)
    except SyntaxError as exc:
        return PallasVerificationReport(
            passed=False,
            cert_tier=cert_tier,
            grid_arity=0,
            block_specs_checked=0,
            float32_accum_verified=False,
            errors=(f"SyntaxError: {exc}",),
            warnings=(),
        )

    tp = tile_ir.typed_program
    expected_in_count = sum(1 for p in tp.program.inputs if p.shape)
    expected_out_count = len(tp.program.outputs)
    expected_has_contracts = len(tile_ir.contracts) > 0

    # Index all FunctionDefs by name (both top-level and nested)
    all_funcs: Dict[str, ast.FunctionDef] = {}
    launcher_fn: Optional[ast.FunctionDef] = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            all_funcs[node.name] = node
            if node.name.startswith("run_") and launcher_fn is None:
                launcher_fn = node

    # Locate all `pl.pallas_call(...)` calls along with their enclosing FunctionDef
    pallas_calls: List[Tuple[ast.Call, Optional[ast.FunctionDef]]] = []

    def _find_pallas_calls(node: ast.AST, enclosing: Optional[ast.FunctionDef]) -> None:
        cur_enc = node if isinstance(node, ast.FunctionDef) else enclosing
        if isinstance(node, ast.Call):
            fn_nm = _attr_dotted_name(node.func)
            if fn_nm in ("pl.pallas_call", "pallas.pallas_call", "pallas_call"):
                pallas_calls.append((node, cur_enc))
        for ch in ast.iter_child_nodes(node):
            _find_pallas_calls(ch, cur_enc)

    _find_pallas_calls(tree, None)

    if not pallas_calls:
        errors.append("Missing pl.pallas_call invocation in Pallas module")
        return PallasVerificationReport(
            passed=False,
            cert_tier=cert_tier,
            grid_arity=0,
            block_specs_checked=0,
            float32_accum_verified=False,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    grid_arity = 0
    block_specs_checked = 0
    kernel_fns: List[ast.FunctionDef] = []

    for call_node, enc_fn in pallas_calls:
        env = _resolve_local_bindings(enc_fn) if enc_fn is not None else {}
        kw_map = {kw.arg: kw.value for kw in call_node.keywords if kw.arg is not None}

        # 1. Resolve kernel function
        k_arg = call_node.args[0] if call_node.args else kw_map.get("kernel")
        if isinstance(k_arg, ast.Name) and k_arg.id in all_funcs:
            kernel_fns.append(all_funcs[k_arg.id])
        else:
            errors.append("pl.pallas_call does not reference a statically inspectable kernel FunctionDef")

        # 2. Verify `grid` arity & bounds
        if "grid" not in kw_map:
            errors.append("pl.pallas_call missing required `grid` keyword argument")
            cur_grid_arity = 0
        else:
            grid_node = _deref_expr(kw_map["grid"], env)
            grid_elts = _extract_sequence_elements(grid_node)
            if grid_elts is None or len(grid_elts) == 0:
                errors.append("pl.pallas_call `grid` must be a non-empty tuple/list")
                cur_grid_arity = 0
            else:
                cur_grid_arity = len(grid_elts)
                grid_arity = max(grid_arity, cur_grid_arity)
                for gi, ge in enumerate(grid_elts):
                    cval = _extract_const_int(ge)
                    if cval is not None and cval <= 0:
                        errors.append(f"pl.pallas_call `grid[{gi}]` has non-positive static bound {cval}")

        # 3. Verify `in_specs` & `out_specs` counts and each `pl.BlockSpec`
        def _validate_specs(spec_label: str, expected_cnt: int) -> None:
            nonlocal block_specs_checked
            if spec_label not in kw_map:
                errors.append(f"pl.pallas_call missing `{spec_label}` keyword argument")
                return
            spec_node = _deref_expr(kw_map[spec_label], env)
            spec_items: Optional[List[ast.AST]] = _extract_sequence_elements(spec_node)
            if spec_items is None:
                if _is_block_spec_call(spec_node):
                    spec_items = [spec_node]
                else:
                    errors.append(f"`{spec_label}` must be a list/tuple of pl.BlockSpec (or single pl.BlockSpec)")
                    return
            if len(spec_items) != expected_cnt:
                errors.append(
                    f"`{spec_label}` BlockSpec count mismatch: expected {expected_cnt}, got {len(spec_items)}"
                )
            for si, s_node in enumerate(spec_items):
                s_resolved = _deref_expr(s_node, env)
                if not _is_block_spec_call(s_resolved):
                    errors.append(f"`{spec_label}[{si}]` is not a pl.BlockSpec(...) call")
                    continue
                assert isinstance(s_resolved, ast.Call)
                block_specs_checked += 1
                bs_kw = {k.arg: k.value for k in s_resolved.keywords if k.arg is not None}
                bshape_node = s_resolved.args[0] if len(s_resolved.args) >= 1 else bs_kw.get("block_shape")
                imap_node = s_resolved.args[1] if len(s_resolved.args) >= 2 else bs_kw.get("index_map")

                bshape_rank: Optional[int] = None
                if bshape_node is None:
                    errors.append(f"`{spec_label}[{si}]` BlockSpec missing `block_shape`")
                else:
                    bshape_r = _deref_expr(bshape_node, env)
                    b_elts = _extract_sequence_elements(bshape_r)
                    if b_elts is not None:
                        if len(b_elts) == 0:
                            errors.append(f"`{spec_label}[{si}]` BlockSpec has empty `block_shape`")
                        else:
                            bshape_rank = len(b_elts)
                            all_none = True
                            for bi, be in enumerate(b_elts):
                                if not (isinstance(be, ast.Constant) and be.value is None):
                                    all_none = False
                                cval = _extract_const_int(be)
                                if cval is not None and cval <= 0:
                                    errors.append(
                                        f"`{spec_label}[{si}]` BlockSpec `block_shape[{bi}]` has non-positive dim {cval}"
                                    )
                            if all_none:
                                errors.append(f"`{spec_label}[{si}]` BlockSpec `block_shape` cannot be all None")

                if imap_node is None:
                    errors.append(f"`{spec_label}[{si}]` BlockSpec missing `index_map`")
                elif isinstance(imap_node, ast.Lambda):
                    n_pos = len(imap_node.args.args)
                    has_vararg = imap_node.args.vararg is not None
                    if cur_grid_arity > 0 and not has_vararg and n_pos != cur_grid_arity:
                        errors.append(
                            f"`{spec_label}[{si}]` index_map arity {n_pos} != grid arity {cur_grid_arity}"
                        )
                    ret_elts = _extract_sequence_elements(imap_node.body)
                    if ret_elts is not None:
                        if bshape_rank is not None and len(ret_elts) != bshape_rank:
                            errors.append(
                                f"`{spec_label}[{si}]` index_map returns {len(ret_elts)} indices for rank-{bshape_rank} block_shape"
                            )
                        for ri, re_node in enumerate(ret_elts):
                            rc = _extract_const_int(re_node)
                            if rc is not None and rc < 0:
                                errors.append(
                                    f"`{spec_label}[{si}]` index_map[{ri}] has negative OOB index literal {rc}"
                                )

        _validate_specs("in_specs", expected_in_count)
        _validate_specs("out_specs", expected_out_count)

    # 4 & 5. Inspect every kernel FunctionDef for float32 dot accumulation and pure-Ref immutability
    dot_calls_found = 0
    dot_calls_ok = True
    _IMPURE_METHODS = {"append", "extend", "pop", "clear", "update", "insert", "remove", "setdefault"}
    _IMPURE_BUILTINS = {"setattr", "delattr", "exec", "eval", "open", "print"}

    for kfn in kernel_fns:
        k_params = [a.arg for a in kfn.args.args]
        if len(k_params) < expected_in_count + expected_out_count:
            errors.append(
                f"Kernel `{kfn.name}` has {len(k_params)} Ref params, expected {expected_in_count + expected_out_count}"
            )
            input_ref_names = set(k_params[:expected_in_count])
            output_ref_names = set(k_params[expected_in_count:])
        else:
            input_ref_names = set(k_params[:expected_in_count])
            output_ref_names = set(k_params[expected_in_count : expected_in_count + expected_out_count])

        # Track simple aliases of input Refs (e.g. `alias = in_ref`)
        in_ref_aliases: Set[str] = set(input_ref_names)
        for node in ast.walk(kfn):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in in_ref_aliases:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        in_ref_aliases.add(tgt.id)

        for node in ast.walk(kfn):
            # Reject global / nonlocal
            if isinstance(node, ast.Global):
                errors.append(f"Impure `global` statement inside Pallas kernel `{kfn.name}`: {node.names}")
            elif isinstance(node, ast.Nonlocal):
                errors.append(f"Impure `nonlocal` statement inside Pallas kernel `{kfn.name}`: {node.names}")

            # Reject subscript writes to input Refs or non-output-Ref external state
            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets: List[ast.AST]
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                else:
                    targets = [node.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Subscript):
                        root = tgt.value
                        while isinstance(root, ast.Subscript):
                            root = root.value
                        if isinstance(root, ast.Name):
                            if root.id in in_ref_aliases:
                                errors.append(
                                    f"Impure write to input Ref `{root.id}[...]` inside Pallas kernel `{kfn.name}`"
                                )
                            elif root.id not in output_ref_names:
                                errors.append(
                                    f"Impure subscript mutation `{root.id}[...]` on non-output Ref inside Pallas kernel `{kfn.name}`"
                                )
                        else:
                            errors.append(f"Impure subscript mutation inside Pallas kernel `{kfn.name}`")
                    elif isinstance(tgt, ast.Attribute):
                        errors.append(f"Impure attribute mutation `{_attr_dotted_name(tgt)}` inside Pallas kernel `{kfn.name}`")

            # Check dot products & impure calls
            elif isinstance(node, ast.Call):
                fn_nm = _attr_dotted_name(node.func)
                if isinstance(node.func, ast.Attribute) and node.func.attr in _IMPURE_METHODS:
                    errors.append(f"Impure mutating call `.{node.func.attr}(...)` inside Pallas kernel `{kfn.name}`")
                if fn_nm in _IMPURE_BUILTINS:
                    errors.append(f"Impure call `{fn_nm}(...)` inside Pallas kernel `{kfn.name}`")
                if fn_nm in ("pl.atomic_add", "pl.atomic_xchg", "pl.atomic_min", "pl.atomic_max", "pl.atomic_and", "pl.atomic_or", "pl.atomic_xor"):
                    if node.args:
                        a0 = node.args[0]
                        if isinstance(a0, ast.Name) and a0.id in in_ref_aliases:
                            errors.append(f"Impure atomic write to input Ref `{a0.id}` inside Pallas kernel `{kfn.name}`")
                        elif isinstance(a0, ast.Subscript) and isinstance(a0.value, ast.Name) and a0.value.id in in_ref_aliases:
                            errors.append(f"Impure atomic write to input Ref `{a0.value.id}` inside Pallas kernel `{kfn.name}`")

                if fn_nm in ("jnp.dot", "jax.numpy.dot", "lax.dot", "lax.dot_general", "jnp.matmul", "jax.numpy.matmul"):
                    dot_calls_found += 1
                    kw_m = {k.arg: k.value for k in node.keywords if k.arg is not None}
                    pet = kw_m.get("preferred_element_type")
                    has_f32_pet = pet is not None and _is_float32_node(pet)
                    has_bad_pet = pet is not None and not _is_float32_node(pet)
                    both_f32 = (
                        len(node.args) >= 2
                        and _expr_is_explicit_f32_cast(node.args[0])
                        and _expr_is_explicit_f32_cast(node.args[1])
                    )
                    if has_bad_pet or not (has_f32_pet or both_f32):
                        dot_calls_ok = False
                        errors.append(
                            f"Contraction `{fn_nm}` in `{kfn.name}` missing `preferred_element_type=jnp.float32` "
                            f"(or explicit float32 operand upcasting)"
                        )
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                dot_calls_found += 1
                if not (_expr_is_explicit_f32_cast(node.left) and _expr_is_explicit_f32_cast(node.right)):
                    dot_calls_ok = False
                    errors.append(
                        f"Contraction `@` in `{kfn.name}` missing explicit `jnp.float32` upcasting "
                        f"(use `jnp.dot(..., preferred_element_type=jnp.float32)`)"
                    )

    if expected_has_contracts and dot_calls_found == 0:
        dot_calls_ok = False
        errors.append("Contraction TileProgramIR emitted Pallas kernel without any dot product call")

    float32_accum_verified = dot_calls_ok and (dot_calls_found > 0 or not expected_has_contracts)

    # 6. Verify host `assume` guards when `tile_ir.assumptions` is non-empty
    if tile_ir.assumptions:
        if launcher_fn is None:
            errors.append("Missing host `run_<op>` launcher function for `assume` verification")
        else:
            for clause in tile_ir.assumptions:
                parsed = normalize_assumption_clause(clause)
                if parsed is None:
                    continue
                a_dim, a_kind, a_const = parsed
                if not _contains_assume_guard(launcher_fn, a_dim, a_kind, a_const):
                    errors.append(
                        f"Missing host `assume` guard in `{launcher_fn.name}` for `{a_dim}` ({a_kind} {a_const})"
                    )

    return PallasVerificationReport(
        passed=(len(errors) == 0),
        cert_tier=cert_tier,
        grid_arity=grid_arity,
        block_specs_checked=block_specs_checked,
        float32_accum_verified=float32_accum_verified,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


# ============================================================================
# 11. Public Entrypoints: `emit_pallas_module`, `emit_pallas`, `compile_pallas_callable`
# ============================================================================

def _guard_v052_pallas_unsupported(tp: TypedProgram) -> None:
    """Fail closed on v0.5.2 sparse/view/sub-K/k_gather contractions not implemented in Pallas."""
    for cid, ci in tp.contracts.items():
        if ci.is_sp24:
            raise BeanCompileError(
                f"Pallas backend does not support 2:4 structured-sparse contraction "
                f"`contract_sp24` (node {cid!r}); use CUDA/CPU backend."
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
                f"Pallas backend does not support v0.5.2 contraction operand views "
                f"({', '.join(feats) or 'operand_view'}) on node {cid!r}; use CUDA/CPU backend."
            )
        if ci.has_sub_k:
            feats = []
            if ci.lhs_slice_range is not None or ci.rhs_slice_range is not None:
                feats.append("slice_range")
            if ci.k_mask_pred is not None:
                feats.append("k_mask")
            raise BeanCompileError(
                f"Pallas backend does not support v0.5.2 sub-K contraction slices/masks "
                f"({', '.join(feats) or 'sub_k'}) on node {cid!r}; use CUDA/CPU backend."
            )
        if ci.has_k_gather:
            raise BeanCompileError(
                f"Pallas backend does not support v0.5.2 K-axis gather (`k_gather`) "
                f"on node {cid!r}; use CUDA/CPU backend."
            )

    def _scan_expr(e: Optional[Expr]) -> None:
        if e is None:
            return
        if isinstance(e, (ContractSp24Expr, BlockScaleExpr, SliceRange)):
            raise BeanCompileError(
                f"Pallas backend does not support v0.5.2 construct {type(e).__name__} "
                f"in program {tp.program.name!r}; use CUDA/CPU backend."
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


def emit_pallas_module(
    tp: TypedProgram,
    kernel_name: Optional[str] = None,
    sched: Optional[Union[PallasSchedule, ScheduleIR, Dict[str, Any]]] = None,
    *,
    backend: str = "interpret",
    tpu_align_8x128: bool = True,
) -> str:
    """Emit a standalone JAX Pallas Python module for `tp` consuming `TileProgramIR`."""
    _guard_v052_pallas_unsupported(tp)
    if backend not in _VALID_BACKENDS:
        raise BeanCompileError(
            f"Unsupported Pallas backend {backend!r} (expected one of {_VALID_BACKENDS})"
        )
    kname = _sanitize_name(kernel_name or tp.program.name)
    tile_ir = classify_tile_program(tp)

    if sched is None:
        eff_sched = PallasSchedule(backend=backend, tpu_align_8x128=tpu_align_8x128)  # type: ignore[arg-type]
    elif isinstance(sched, PallasSchedule):
        eff_backend = backend if backend != "interpret" else sched.backend
        eff_align = sched.tpu_align_8x128 if tpu_align_8x128 else False
        eff_sched = PallasSchedule(
            block_m=sched.block_m,
            block_n=sched.block_n,
            block_k=sched.block_k,
            block_size=sched.block_size,
            backend=eff_backend,  # type: ignore[arg-type]
            tpu_align_8x128=eff_align,
            dual_contract_fuse=sched.dual_contract_fuse,
            subwarp_threads=sched.subwarp_threads,
        )
    elif isinstance(sched, ScheduleIR):
        eff_sched = PallasSchedule.from_schedule_ir(
            sched, tile_ir, backend=backend, tpu_align_8x128=tpu_align_8x128
        )
    elif isinstance(sched, dict):
        merged = dict(sched)
        if "backend" not in merged or backend != "interpret":
            merged["backend"] = backend
        if "tpu_align_8x128" not in merged or not tpu_align_8x128:
            merged["tpu_align_8x128"] = tpu_align_8x128
        eff_sched = PallasSchedule.from_dict(merged)
    else:
        raise BeanCompileError(f"Unsupported Pallas schedule type {type(sched).__name__}")

    if tile_ir.kind == "elementwise":
        return _emit_pallas_elementwise(tp, tile_ir, kname, eff_sched)
    if tile_ir.kind == "row_block":
        return _emit_pallas_row_block(tp, tile_ir, kname, eff_sched)
    if tile_ir.kind == "gemm":
        return _emit_pallas_gemm(tp, tile_ir, kname, eff_sched)
    if tile_ir.kind == "streaming_contract_fold":
        return _emit_pallas_streaming_contract_fold(tp, tile_ir, kname, eff_sched)
    if tile_ir.kind == "attention":
        return _emit_pallas_attention(tp, tile_ir, kname, eff_sched)
    raise BeanCompileError(f"Unsupported TileClassKind {tile_ir.kind!r} in Pallas backend")


emit_pallas = emit_pallas_module


_PALLAS_CALLABLE_CACHE: Dict[str, Callable[..., Any]] = {}


def compile_pallas_callable(
    tp: TypedProgram,
    kernel_name: Optional[str] = None,
    sched: Optional[Any] = None,
    *,
    backend: str = "interpret",
    interpret: bool = True,
) -> Callable[..., Any]:
    """Lazily import JAX/Pallas, emit & load the Pallas module, and return `run_<name>(...)`."""
    try:
        import jax  # noqa: F401
        from jax.experimental import pallas as pl  # noqa: F401
    except ImportError as exc:
        raise ImportError(_JAX_INSTALL_HINT) from exc

    kname = _sanitize_name(kernel_name or tp.program.name)
    src = emit_pallas_module(tp, kernel_name=kname, sched=sched, backend=backend)
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()[:20]
    cache_key = f"{kname}_{backend}_{int(bool(interpret))}_{digest}"
    if cache_key in _PALLAS_CALLABLE_CACHE:
        return _PALLAS_CALLABLE_CACHE[cache_key]

    cache_dir = Path(
        os.environ.get("BEAN_PALLAS_CACHE_DIR", str(Path(tempfile.gettempdir()) / "bean_pallas_cache"))
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"bean_pallas_{cache_key}.py"
    if not mod_path.is_file():
        tmp_path = cache_dir / f".tmp_{os.getpid()}_{cache_key}.py"
        tmp_path.write_text(src, encoding="utf-8")
        os.replace(tmp_path, mod_path)

    mod_name = f"_bean_pallas_mod_{cache_key}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise BeanCompileError(f"Failed to load generated Pallas module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    raw_fn = getattr(mod, f"run_{kname}")

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if "interpret" not in kwargs:
            kwargs["interpret"] = interpret
        return raw_fn(*args, **kwargs)

    _wrapped.__name__ = f"run_{kname}"
    _wrapped._pallas_source = src  # type: ignore[attr-defined]
    _wrapped._pallas_file = str(mod_path)  # type: ignore[attr-defined]
    _PALLAS_CALLABLE_CACHE[cache_key] = _wrapped
    return _wrapped


__all__ = [
    "PallasBackend",
    "PallasSchedule",
    "PallasVerificationReport",
    "compile_pallas_callable",
    "emit_pallas",
    "emit_pallas_module",
    "verify_pallas_strict",
]
