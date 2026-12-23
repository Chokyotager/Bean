"""Experimental Triton Compilation Backend for Bean (AST-Structure Driven).

Compiles ANY typed parallel ML `BeanProgram` directly to standalone, executable
`@triton.jit` Python source + launcher function `run_<name>(...)` without ANY
operator-name hardcoding — dispatch is 100% driven by typed AST structure:

  1. 1D/2D/ND Elementwise & Fused Optimisers (nested `par`s, 0 folds, 0 contracts)
  2. Row Reductions (`Sum`, `Max`, `Min`, `OnlineLSE`, `Welford`, `Product(...)`)
  3. Normalisations (multi-fold row reductions + inner `par` epilogues + optional atomics)
  4. 2D GEMM & Linear+Epilogue (`tl.dot` tiled `BLOCK_M x BLOCK_N x BLOCK_K`,
     native `bf16`/`f16` Tensor Cores or IEEE `f32` accumulation)
  5. Attention (`OnlineSoftmax(D)` FlashAttention-style tiled `QK^T` + online softmax +
     `PV` via `tl.dot`, supporting 2D & 4D GQA, causal masks, and multi-output LSE)
  6. Multi-Output Fused Kernels (supported uniformly across all 5 lowering classes, plus
     streaming contract-folds such as FLCE!)

IMPORTANT: The Triton backend is EXPERIMENTAL and explicitly FAILS CLOSED under
`strict_v1` verification (`verify_triton_strict`) until a Lean 4 Triton translation
validator exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    AbsentExpr, BeanCompileError, BeanProgram, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr,
    ContractExpr, ContractSp24Expr, Expr, ForStmt, GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt,
    MaskExpr, NumLit, OracleCallExpr, OuterExpr, Param, ParStmt, PopOpExpr, RandExpr, SafeIdxExpr,
    ScanFoldExpr, SliceRange, SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef,
    WhileTileStmt,
)
from bean_sched import KnobSpec, ScheduleSchema
from bean_sched_ir import ScheduleIR
from bean_tile_ir import (
    BlockMaskScheduleDescriptor,
    EpilogueQuantDescriptor,
    GatherDescriptor,
    RaggedSegmentDescriptor,
    TileProgramIR,
    classify_tile_program,
    find_contracts_in_expr,
    find_contracts_in_stmt,
    find_folds_in_stmts,
    normalize_assumption_clause,
    schedule_ir_to_tile_config,
    unwrap_perfect_pars,
)
from bean_typecheck import FLOAT_DTYPES, MonoidInfo, TypedProgram, parse_monoid_info
from bean_verify_strict import STRICT_VERIFIER_VERSION, StrictVerifyResult


# ============================================================================
# 1. Triton Schedule & Conditional Schedule Schema
# ============================================================================

@dataclass(frozen=True)
class TritonSchedule:
    """Explicit schedule knobs for the experimental Triton backend."""

    block_m: int = 64
    block_n: int = 64
    block_k: int = 32
    block_size: int = 1024
    num_warps: int = 4
    num_stages: int = 2

    def to_dict(self) -> Dict[str, int]:
        return {
            "block_m": int(self.block_m),
            "block_n": int(self.block_n),
            "block_k": int(self.block_k),
            "block_size": int(self.block_size),
            "num_warps": int(self.num_warps),
            "num_stages": int(self.num_stages),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TritonSchedule":
        def _get(name: str, default: int) -> int:
            if name in d:
                return int(d[name])
            for k, v in d.items():
                if k.endswith(f".{name}"):
                    return int(v)
            return default

        return cls(
            block_m=_get("block_m", 64),
            block_n=_get("block_n", 64),
            block_k=_get("block_k", 32),
            block_size=_get("block_size", 1024),
            num_warps=_get("num_warps", 4),
            num_stages=_get("num_stages", 2),
        )


def verify_triton_strict(*args: Any, **kwargs: Any) -> StrictVerifyResult:
    """Fail-closed `strict_v1` verification gate for the experimental Triton backend."""
    return StrictVerifyResult(
        ok=False,
        version=STRICT_VERIFIER_VERSION,
        mode="triton",
        error=(
            "Triton backend is experimental and fails closed under strict_v1 "
            "until a Lean 4 Triton translation validator exists"
        ),
    )


# ============================================================================
# 2. Pure AST-Structure Classifier (Delegated to shared `bean_tile_ir`)
# ============================================================================

# Backward-compatible aliases for callers/tests importing internal helpers
_AstClassification = TileProgramIR


def _unwrap_perfect_pars(stmts: Sequence[Stmt]) -> Tuple[List[ParStmt], List[Stmt]]:
    """Unwrap nested single-statement `par` loops into `(outer_pars, inner_body)`."""
    pars, body = unwrap_perfect_pars(stmts)
    return list(pars), list(body)


def _find_folds_in_stmts(stmts: Sequence[Stmt], tp: TypedProgram) -> List[Tuple[LetStmt, TileFoldExpr, MonoidInfo]]:
    return list(find_folds_in_stmts(stmts, tp))


def _classify_program(tp: TypedProgram) -> TileProgramIR:
    """Classify a typed ML `BeanProgram` strictly from its AST structure via `bean_tile_ir`."""
    return classify_tile_program(tp)


def _guard_v052_triton_unsupported(tp: TypedProgram) -> None:
    """Fail closed on v0.5.2 sparse/view/sub-K/k_gather contractions not implemented in Triton."""
    for cid, ci in tp.contracts.items():
        if ci.is_sp24:
            raise BeanCompileError(
                f"Triton backend does not support 2:4 structured-sparse contraction "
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
                f"Triton backend does not support v0.5.2 contraction operand views "
                f"({', '.join(feats) or 'operand_view'}) on node {cid!r}; use CUDA/CPU backend."
            )
        if ci.has_sub_k:
            feats = []
            if ci.lhs_slice_range is not None or ci.rhs_slice_range is not None:
                feats.append("slice_range")
            if ci.k_mask_pred is not None:
                feats.append("k_mask")
            raise BeanCompileError(
                f"Triton backend does not support v0.5.2 sub-K contraction slices/masks "
                f"({', '.join(feats) or 'sub_k'}) on node {cid!r}; use CUDA/CPU backend."
            )
        if ci.has_k_gather:
            raise BeanCompileError(
                f"Triton backend does not support v0.5.2 K-axis gather (`k_gather`) "
                f"on node {cid!r}; use CUDA/CPU backend."
            )

    def _scan_expr(e: Optional[Expr]) -> None:
        if e is None:
            return
        if isinstance(e, (ContractSp24Expr, BlockScaleExpr, SliceRange)):
            raise BeanCompileError(
                f"Triton backend does not support v0.5.2 construct {type(e).__name__} "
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


def derive_triton_schedule_schema(tp: TypedProgram) -> ScheduleSchema:
    """Derive conditional Triton schedule knobs purely from `tp`'s AST structure."""
    _guard_v052_triton_unsupported(tp)
    cls = classify_tile_program(tp)
    knobs: List[KnobSpec] = []
    root_id = cls.outer_pars[0].node_id

    if cls.kind == "gemm":
        cid = cls.contracts[0].node_id
        knobs.extend([
            KnobSpec(cid, "block_m", [32, 64, 128], default_idx=1, scope="triton"),
            KnobSpec(cid, "block_n", [32, 64, 128], default_idx=1, scope="triton"),
            KnobSpec(cid, "block_k", [16, 32, 64], default_idx=1, scope="triton"),
            KnobSpec(root_id, "num_warps", [2, 4, 8], default_idx=1, scope="triton"),
            KnobSpec(root_id, "num_stages", [2, 3, 4], default_idx=0, scope="triton"),
        ])
    elif cls.kind in ("attention", "streaming_contract_fold"):
        fid = cls.folds[0][1].node_id
        knobs.extend([
            KnobSpec(fid, "block_m", [32, 64, 128], default_idx=1, scope="triton"),
            KnobSpec(fid, "block_n", [32, 64], default_idx=1, scope="triton"),
            KnobSpec(root_id, "num_warps", [4, 8], default_idx=0, scope="triton"),
            KnobSpec(root_id, "num_stages", [2, 3], default_idx=0, scope="triton"),
        ])
        if cls.kind == "streaming_contract_fold":
            knobs.append(KnobSpec(fid, "block_k", [16, 32, 64], default_idx=1, scope="triton"))
    elif cls.kind == "row_block":
        fid = cls.folds[0][1].node_id if cls.folds else root_id
        knobs.extend([
            KnobSpec(fid, "block_size", [128, 256, 512, 1024], default_idx=3, scope="triton"),
            KnobSpec(root_id, "num_warps", [2, 4, 8], default_idx=1, scope="triton"),
        ])
    else:  # elementwise
        knobs.extend([
            KnobSpec(root_id, "block_size", [128, 256, 512, 1024], default_idx=3, scope="triton"),
            KnobSpec(root_id, "num_warps", [2, 4, 8], default_idx=1, scope="triton"),
        ])

    return ScheduleSchema(program_name=tp.program.name, target="triton", knobs=knobs)


# ============================================================================
# 3. Generic Triton Expression & Offset Lowering Helpers
# ============================================================================

_BEAN_TO_TORCH_STR: Dict[str, str] = {
    "f32": "torch.float32",
    "f16": "torch.float16",
    "bf16": "torch.bfloat16",
    "f8e4m3": "torch.float8_e4m3fn",
    "f8e5m2": "torch.float8_e5m2",
    "i8": "torch.int8",
    "u8": "torch.uint8",
    "i4x2": "torch.uint8",
    "i32": "torch.int32",
    "u32": "torch.uint32",
}

_BEAN_TO_TL_STR: Dict[str, str] = {
    "f32": "tl.float32",
    "f16": "tl.float16",
    "bf16": "tl.bfloat16",
    "i8": "tl.int8",
    "u8": "tl.uint8",
    "i32": "tl.int32",
    "u32": "tl.uint32",
}


def _collect_free_vars(e: Expr) -> Set[str]:
    out: Set[str] = set()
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


def _triton_flat_offset(shape: Sequence[str], idx_strs: Sequence[str]) -> str:
    """Compute exact 64-bit row-major flat element offset expression in Triton."""
    assert len(shape) == len(idx_strs)
    if len(shape) == 1:
        return f"({idx_strs[0]}).to(tl.int64)" if not idx_strs[0].isdigit() else idx_strs[0]
    acc = f"({idx_strs[0]}).to(tl.int64)" if not idx_strs[0].isdigit() else f"tl.cast({idx_strs[0]}, tl.int64)"
    for dim_s, idx_s in zip(shape[1:], idx_strs[1:]):
        d_code = dim_s if dim_s.isdigit() else f"tl.cast({dim_s}, tl.int64)"
        i_code = idx_s if idx_s.isdigit() else f"({idx_s}).to(tl.int64)"
        acc = f"(({acc}) * ({d_code}) + ({i_code}))"
    return acc


def _is_scalar_code(code: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", code.strip()))


_TRITON_FP8_HELPERS: List[str] = [
    "@triton.jit",
    "def _bean_f32_to_f8e4m3_u8(x):",
    "    xf = tl.cast(x, tl.float32)",
    "    bits = xf.to(tl.uint32, bitcast=True)",
    "    sign = (bits >> 31) & 1",
    "    abs_bits = bits & 0x7FFFFFFF",
    "    is_nan = abs_bits > 0x7F800000",
    "    is_sat = abs_bits >= 0x43E00000",
    "    f_exp = (abs_bits >> 23) & 0xFF",
    "    f_mant = abs_bits & 0x7FFFFF",
    "    e4 = f_exp - 120",
    "    rbit = (f_mant >> 19) & 1",
    "    sticky = ((f_mant & 0x7FFFF) != 0).to(tl.uint32)",
    "    lsb = (f_mant >> 20) & 1",
    "    m3 = (f_mant >> 20) + ((rbit & (sticky | lsb)) != 0).to(tl.uint32)",
    "    carry = (m3 == 8).to(tl.uint32)",
    "    m3 = tl.where(carry != 0, tl.cast(0, tl.uint32), m3)",
    "    e4 = e4 + carry",
    "    norm_sat = (e4 > 15) | ((e4 == 15) & (m3 >= 7))",
    "    norm_res = tl.where(norm_sat, tl.cast(0x7E, tl.uint32), (e4 << 3) | m3)",
    "    full_m = tl.cast(0x800000, tl.uint32) | f_mant",
    "    sh = tl.where(f_exp >= 117, 141 - f_exp, tl.cast(24, tl.uint32))",
    "    q = full_m >> sh",
    "    rem = full_m & ((tl.cast(1, tl.uint32) << sh) - 1)",
    "    half = tl.cast(1, tl.uint32) << (sh - 1)",
    "    q = q + ((rem > half) | ((rem == half) & ((q & 1) != 0))).to(tl.uint32)",
    "    sub_res = tl.where(f_exp < 117, tl.cast(0, tl.uint32), tl.where(q >= 8, tl.cast(8, tl.uint32), q))",
    "    mag = tl.where(is_nan, tl.cast(0x7F, tl.uint32), tl.where(is_sat, tl.cast(0x7E, tl.uint32), tl.where(f_exp >= 121, norm_res, sub_res)))",
    "    return tl.cast((sign << 7) | mag, tl.uint8)",
    "",
    "",
    "@triton.jit",
    "def _bean_f8e4m3_u8_to_f32(u):",
    "    u32 = tl.cast(u, tl.uint32) & 0xFF",
    "    sign = (u32 >> 7) & 1",
    "    exp = (u32 >> 3) & 0xF",
    "    mant = u32 & 0x7",
    "    is_nan = (exp == 15) & (mant == 7)",
    "    norm_bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20)",
    "    norm_f = norm_bits.to(tl.float32, bitcast=True)",
    "    sgn_f = tl.where(sign != 0, -1.0, 1.0)",
    "    sub_f = sgn_f * tl.cast(mant, tl.float32) * (1.0 / 512.0)",
    "    nan_bits = (sign << 31) | tl.cast(0x7FC00000, tl.uint32)",
    "    nan_f = nan_bits.to(tl.float32, bitcast=True)",
    "    return tl.where(is_nan, nan_f, tl.where(exp == 0, sub_f, norm_f))",
    "",
    "",
]


_TRITON_BITOP_HELPERS: List[str] = [
    "@triton.jit",
    "def _bean_popc_u32(x):",
    "    v = tl.cast(x, tl.uint32)",
    "    v = v - ((v >> tl.cast(1, tl.uint32)) & tl.cast(0x55555555, tl.uint32))",
    "    v = (v & tl.cast(0x33333333, tl.uint32)) + ((v >> tl.cast(2, tl.uint32)) & tl.cast(0x33333333, tl.uint32))",
    "    v = (v + (v >> tl.cast(4, tl.uint32))) & tl.cast(0x0F0F0F0F, tl.uint32)",
    "    return tl.cast((v * tl.cast(0x01010101, tl.uint32)) >> tl.cast(24, tl.uint32), tl.int32)",
    "",
    "",
    "@triton.jit",
    "def _bean_bfe_u32(x, pos, width):",
    "    xv = tl.cast(x, tl.uint32)",
    "    pv = tl.cast(pos, tl.uint32) & tl.cast(31, tl.uint32)",
    "    wc = tl.cast(tl.minimum(tl.maximum(tl.cast(width, tl.int32), 0), 32), tl.uint32)",
    "    ws = tl.minimum(wc, tl.cast(31, tl.uint32))",
    "    wm = tl.where(wc >= tl.cast(32, tl.uint32), tl.cast(0xFFFFFFFF, tl.uint32), (tl.cast(1, tl.uint32) << ws) - tl.cast(1, tl.uint32))",
    "    return (xv >> pv) & wm",
    "",
    "",
    "@triton.jit",
    "def _bean_bfi_u32(dst, src, pos, width):",
    "    dv = tl.cast(dst, tl.uint32)",
    "    sv = tl.cast(src, tl.uint32)",
    "    pv = tl.cast(pos, tl.uint32) & tl.cast(31, tl.uint32)",
    "    wc = tl.cast(tl.minimum(tl.maximum(tl.cast(width, tl.int32), 0), 32), tl.uint32)",
    "    ws = tl.minimum(wc, tl.cast(31, tl.uint32))",
    "    wm = tl.where(wc >= tl.cast(32, tl.uint32), tl.cast(0xFFFFFFFF, tl.uint32), (tl.cast(1, tl.uint32) << ws) - tl.cast(1, tl.uint32))",
    "    fm = wm << pv",
    "    return (dv & (~fm)) | ((sv & wm) << pv)",
    "",
    "",
    "@triton.jit",
    "def _bean_fshl_u32(hi, lo, sh):",
    "    hv = tl.cast(hi, tl.uint32)",
    "    lv = tl.cast(lo, tl.uint32)",
    "    sv = tl.cast(sh, tl.uint32) & tl.cast(31, tl.uint32)",
    "    si = tl.where(sv == tl.cast(0, tl.uint32), tl.cast(0, tl.uint32), tl.cast(32, tl.uint32) - sv)",
    "    return tl.where(sv == tl.cast(0, tl.uint32), hv, (hv << sv) | (lv >> si))",
    "",
    "",
    "@triton.jit",
    "def _bean_fshr_u32(hi, lo, sh):",
    "    hv = tl.cast(hi, tl.uint32)",
    "    lv = tl.cast(lo, tl.uint32)",
    "    sv = tl.cast(sh, tl.uint32) & tl.cast(31, tl.uint32)",
    "    si = tl.where(sv == tl.cast(0, tl.uint32), tl.cast(0, tl.uint32), tl.cast(32, tl.uint32) - sv)",
    "    return tl.where(sv == tl.cast(0, tl.uint32), lv, (lv >> sv) | (hv << si))",
    "",
    "",
    "@triton.jit",
    "def _bean_warp_lut_1d(val, lane, active_mask, BLOCK_SIZE: tl.constexpr):",
    "    _ones = tl.full([BLOCK_SIZE], True, tl.int1)",
    "    _v1d = tl.where(_ones, val, val)",
    "    if BLOCK_SIZE >= 32 and (BLOCK_SIZE % 32) == 0:",
    "        _l1d = tl.where(_ones, tl.cast(lane, tl.int32) & 31, tl.cast(lane, tl.int32) & 31)",
    "        _a1d = tl.where(_ones, tl.cast(active_mask, tl.int32), tl.cast(active_mask, tl.int32))",
    "        _wv = tl.reshape(_v1d, [BLOCK_SIZE // 32, 32])",
    "        _wl = tl.reshape(_l1d, [BLOCK_SIZE // 32, 32])",
    "        _wa = tl.reshape(_a1d, [BLOCK_SIZE // 32, 32])",
    "        _gv = tl.reshape(tl.gather(_wv, _wl, axis=1), [BLOCK_SIZE])",
    "        _ga = tl.reshape(tl.gather(_wa, _wl, axis=1), [BLOCK_SIZE]) != 0",
    "        return tl.where(_ga, _gv, _v1d)",
    "    return _v1d",
    "",
    "",
    "@triton.jit",
    "def _bean_warp_lut_2d(val, lane, active_mask, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):",
    "    _ones = tl.full([BLOCK_M, BLOCK_N], True, tl.int1)",
    "    _v2d = tl.where(_ones, val, val)",
    "    if BLOCK_N >= 32 and (BLOCK_N % 32) == 0:",
    "        _l2d = tl.where(_ones, tl.cast(lane, tl.int32) & 31, tl.cast(lane, tl.int32) & 31)",
    "        _a2d = tl.where(_ones, tl.cast(active_mask, tl.int32), tl.cast(active_mask, tl.int32))",
    "        _wv = tl.reshape(_v2d, [BLOCK_M, BLOCK_N // 32, 32])",
    "        _wl = tl.reshape(_l2d, [BLOCK_M, BLOCK_N // 32, 32])",
    "        _wa = tl.reshape(_a2d, [BLOCK_M, BLOCK_N // 32, 32])",
    "        _gv = tl.reshape(tl.gather(_wv, _wl, axis=2), [BLOCK_M, BLOCK_N])",
    "        _ga = tl.reshape(tl.gather(_wa, _wl, axis=2), [BLOCK_M, BLOCK_N]) != 0",
    "        return tl.where(_ga, _gv, _v2d)",
    "    return _v2d",
    "",
    "",
]


def _program_uses_bitops(tp: TypedProgram) -> bool:
    def _e_has(e: Expr) -> bool:
        if isinstance(e, BitOpExpr):
            return True
        if isinstance(e, UnaryOp):
            return e.op == "popc" or _e_has(e.arg)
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
            if _e_has(st.cond):
                return True
            if any(_e_has(ie) for _, ie in (getattr(st, "carry_inits", ()) or ())):
                return True
            if any(_e_has(ue) for _, ue in (getattr(st, "carry_updates", ()) or ())):
                return True
            return any(_s_has(s) for s in st.body)
        if isinstance(st, IfStmt):
            return _e_has(st.cond) or any(_s_has(s) for s in st.then_body) or any(_s_has(s) for s in st.else_body)
        if isinstance(st, (LetStmt, StoreStmt)):
            return _e_has(st.rhs)
        return False

    return any(_s_has(s) for s in tp.program.body)


def _program_uses_warp_lut(tp: TypedProgram) -> bool:
    def _e_has(e: Expr) -> bool:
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
            if _e_has(st.cond):
                return True
            if any(_e_has(ie) for _, ie in (getattr(st, "carry_inits", ()) or ())):
                return True
            if any(_e_has(ue) for _, ue in (getattr(st, "carry_updates", ()) or ())):
                return True
            return any(_s_has(s) for s in st.body)
        if isinstance(st, IfStmt):
            return _e_has(st.cond) or any(_s_has(s) for s in st.then_body) or any(_s_has(s) for s in st.else_body)
        if isinstance(st, (LetStmt, StoreStmt)):
            return _e_has(st.rhs)
        return False

    return any(_s_has(s) for s in tp.program.body)


def _program_uses_f8e4m3(tp: TypedProgram) -> bool:
    for p in list(tp.program.inputs) + list(tp.program.outputs):
        if p.dtype == "f8e4m3":
            return True

    def _e_has(e: Expr) -> bool:
        if isinstance(e, UnaryOp):
            return e.op == "f8e4m3" or _e_has(e.arg)
        if isinstance(e, BitOpExpr):
            return any(_e_has(a) for a in e.args)
        if isinstance(e, BinOp):
            return e.op == "quant_f8e4m3" or _e_has(e.lhs) or _e_has(e.rhs)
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


def _emit_triton_store_val(val_code: str, out_param: Param) -> str:
    if out_param.dtype == "f8e4m3":
        return f"_bean_f32_to_f8e4m3_u8({val_code})"
    if out_param.dtype == "f8e5m2":
        return f"tl.cast(tl.minimum(tl.maximum(tl.cast({val_code}, tl.float32), -57344.0), 57344.0), tl.float8e5)"
    return f"tl.cast({val_code}, {out_param.name}_ptr.dtype.element_ty)"


class _TritonExprEmitter:
    """Generic Bean Expr -> Triton expression translator supporting scalar, 1D, and 2D tiled contexts."""

    def __init__(
        self,
        tp: TypedProgram,
        var_map: Dict[str, str],
        *,
        mask_map: Optional[Dict[str, str]] = None,
        default_mask: Optional[str] = None,
        contract_map: Optional[Dict[str, str]] = None,
        vec_var_map: Optional[Dict[str, str]] = None,
        safe_div_vars: Optional[Set[str]] = None,
        extra_lines: Optional[List[str]] = None,
        indent: str = "    ",
        warp_lut_mode: str = "none",
        warp_lut_block_shape: Tuple[str, ...] = ("BLOCK_SIZE",),
        active_mask_expr: Optional[str] = None,
    ):
        self.tp = tp
        self.var_map = dict(var_map)
        self.mask_map = dict(mask_map or {})  # var_name -> mask expr when indexing uses that var
        self.default_mask = default_mask
        self.contract_map = dict(contract_map or {})
        self.vec_var_map = dict(vec_var_map or {})  # local vector name -> triton var
        self.safe_div_vars: Set[str] = set(safe_div_vars or ())
        self.extra_lines = extra_lines if extra_lines is not None else []
        self.indent = indent
        self.warp_lut_mode = warp_lut_mode
        self.warp_lut_block_shape = tuple(warp_lut_block_shape)
        self.active_mask_expr = active_mask_expr
        self._tmp = 0

    def _emit_u32_lit_or_expr(self, arg: Expr) -> str:
        if isinstance(arg, NumLit) and arg.value == int(arg.value):
            return f"tl.cast({int(arg.value) & 0xFFFFFFFF}, tl.uint32)"
        return self.emit(arg)

    def _emit_i32_lit_or_expr(self, arg: Expr) -> str:
        if isinstance(arg, NumLit) and arg.value == int(arg.value):
            return str(int(arg.value))
        return self.emit(arg)

    def _fresh(self, pfx: str = "_tmp") -> str:
        self._tmp += 1
        return f"{pfx}_{self._tmp}"

    def _combined_mask_for_indices(self, idx_exprs: Sequence[Expr]) -> Optional[str]:
        used_vars: Set[str] = set()
        for ix in idx_exprs:
            used_vars.update(_collect_free_vars(ix))
        masks: List[str] = []
        for vn, mv in self.mask_map.items():
            if vn in used_vars and mv not in masks:
                masks.append(mv)
        if not masks:
            return None
        if len(masks) == 1:
            return masks[0]
        return "(" + " & ".join(f"({m})" for m in masks) + ")"

    def _emit_flat_offset(self, shape: Sequence[str], idx_exprs: Sequence[Expr]) -> str:
        codes = [self.emit(ix) for ix in idx_exprs]
        if len(shape) == 1:
            return f"tl.cast({codes[0]}, tl.int64)"
        acc = f"tl.cast({codes[0]}, tl.int64)"
        for dim_s, ic in zip(shape[1:], codes[1:]):
            d_c = dim_s if dim_s.isdigit() else f"tl.cast({dim_s}, tl.int64)"
            acc = f"(({acc}) * ({d_c}) + tl.cast({ic}, tl.int64))"
        return acc

    def emit(self, e: Expr) -> str:
        if isinstance(e, AbsentExpr):
            return "0.0"
        if isinstance(e, NumLit):
            v = float(e.value)
            if v == int(v) and abs(v) < 1e9:
                return f"{float(v)!r}"
            return repr(v)
        if isinstance(e, VarRef):
            if e.name in self.var_map:
                return self.var_map[e.name]
            if e.name in self.tp.dims:
                return e.name
            if e.name in self.tp.input_map and not self.tp.input_map[e.name].shape:
                return e.name
            return e.name
        if isinstance(e, ContractExpr):
            if e.node_id not in self.contract_map:
                raise BeanCompileError(f"Triton emitter: unlowered contract {e.node_id}")
            return self.contract_map[e.node_id]
        if isinstance(e, IndexExpr):
            # Local vector accumulator (e.g., O_vec[d] in FlashAttention)
            if e.tensor in self.vec_var_map:
                return self.vec_var_map[e.tensor]
            param = self.tp.input_map[e.tensor]
            non_none = [ix for ix in e.indices if ix is not None]
            if len(non_none) != len(param.shape):
                raise BeanCompileError(f"Triton emitter: unsupported slice indexing on {e.tensor!r}")
            off = self._emit_flat_offset(param.shape, non_none)
            m = self._combined_mask_for_indices(non_none)
            other_lit = "0" if param.dtype in ("i32", "u32", "i8", "u8", "i4x2", "f8e4m3") else "0.0"
            if m is not None:
                ld = f"tl.load({e.tensor}_ptr + ({off}), mask=({m}), other={other_lit})"
            else:
                ld = f"tl.load({e.tensor}_ptr + ({off}))"
            if param.dtype == "f8e4m3":
                return f"_bean_f8e4m3_u8_to_f32({ld})"
            if param.dtype == "u32":
                return f"tl.cast({ld}, tl.uint32)"
            if param.dtype in FLOAT_DTYPES:
                return f"tl.cast({ld}, tl.float32)"
            return f"tl.cast({ld}, tl.int32)"
        if isinstance(e, GatherExpr):
            return self.emit(IndexExpr(e.tensor, list(e.indices)))
        if isinstance(e, SafeIdxExpr):
            ec = self.emit(e.expr)
            b = e.bound_dim
            if e.op == "clamp_idx":
                return f"tl.minimum(tl.maximum(tl.cast({ec}, tl.int32), 0), ({b}) - 1)"
            if e.op == "wrap_idx":
                return f"(((tl.cast({ec}, tl.int32) % ({b})) + ({b})) % ({b}))"
            raise BeanCompileError(f"Triton emitter: unsupported SafeIdxExpr {e.op!r}")
        if isinstance(e, ClampExpr):
            xc = self.emit(e.expr)
            lc = self.emit(e.lo)
            hc = self.emit(e.hi)
            return f"tl.minimum(tl.maximum({xc}, {lc}), {hc})"
        if isinstance(e, UnaryOp):
            ac = self.emit(e.arg)
            op = e.op
            if op in ("lift_lse", "stop_grad"):
                return ac
            if op == "-":
                return f"(-({ac}))"
            if op == "!":
                return f"(~({ac}))"
            if op == "bit_not":
                return f"(~(tl.cast({ac}, tl.int32)))"
            if op == "f32":
                return f"tl.cast({ac}, tl.float32)"
            if op == "i32":
                return f"tl.cast({ac}, tl.int32)"
            if op == "u32":
                if isinstance(e.arg, NumLit) and e.arg.value == int(e.arg.value):
                    return f"tl.cast({int(e.arg.value) & 0xFFFFFFFF}, tl.uint32)"
                return f"tl.cast({ac}, tl.uint32)"
            if op == "popc":
                return f"_bean_popc_u32({self._emit_u32_lit_or_expr(e.arg)})"
            if op == "f16":
                return f"tl.cast(tl.cast({ac}, tl.float16), tl.float32)"
            if op == "bf16":
                return f"tl.cast(tl.cast({ac}, tl.bfloat16), tl.float32)"
            if op == "f8e4m3":
                return f"_bean_f8e4m3_u8_to_f32(_bean_f32_to_f8e4m3_u8({ac}))"
            if op == "f8e5m2":
                return f"tl.cast(tl.cast(tl.minimum(tl.maximum(tl.cast({ac}, tl.float32), -57344.0), 57344.0), tl.float8e5), tl.float32)"
            if op == "exp":
                return f"tl.exp(tl.cast({ac}, tl.float32))"
            if op == "expm1":
                return f"_libdev.expm1(tl.cast({ac}, tl.float32))"
            if op == "log":
                return f"tl.log(tl.cast({ac}, tl.float32))"
            if op == "log1p":
                return f"_libdev.log1p(tl.cast({ac}, tl.float32))"
            if op == "sqrt":
                return f"tl.sqrt(tl.cast({ac}, tl.float32))"
            if op == "rsqrt":
                return f"tl.rsqrt(tl.cast({ac}, tl.float32))"
            if op == "abs":
                return f"tl.abs({ac})"
            if op == "sigmoid":
                return f"tl.sigmoid(tl.cast({ac}, tl.float32))"
            if op == "softplus":
                v = self._fresh("_sp")
                self.extra_lines.append(f"{self.indent}{v} = tl.cast({ac}, tl.float32)")
                return f"tl.where({v} >= 0.0, {v} + _libdev.log1p(tl.exp(-{v})), _libdev.log1p(tl.exp({v})))"
            if op == "logsigmoid":
                v = self._fresh("_ls")
                self.extra_lines.append(f"{self.indent}{v} = tl.cast({ac}, tl.float32)")
                return f"tl.where({v} >= 0.0, -_libdev.log1p(tl.exp(-{v})), {v} - _libdev.log1p(tl.exp({v})))"
            if op == "tanh":
                return f"_libdev.tanh(tl.cast({ac}, tl.float32))"
            if op == "erf":
                return f"_libdev.erf(tl.cast({ac}, tl.float32))"
            if op == "sin":
                return f"tl.sin(tl.cast({ac}, tl.float32))"
            if op == "cos":
                return f"tl.cos(tl.cast({ac}, tl.float32))"
            if op == "floor":
                return f"tl.floor(tl.cast({ac}, tl.float32))"
            if op == "ceil":
                return f"tl.ceil(tl.cast({ac}, tl.float32))"
            if op == "round":
                return f"_libdev.rint(tl.cast({ac}, tl.float32))"
            if op == "trunc":
                return f"_libdev.trunc(tl.cast({ac}, tl.float32))"
            if op == "isfinite":
                return f"(_libdev.isfinite(tl.cast({ac}, tl.float32)) != 0)"
            if op == "isnan":
                return f"(_libdev.isnan(tl.cast({ac}, tl.float32)) != 0)"
            if op == "isinf":
                return f"(_libdev.isinf(tl.cast({ac}, tl.float32)) != 0)"
            raise BeanCompileError(f"Triton emitter: unsupported unary op {op!r}")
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
                am = self.active_mask_expr or self.default_mask or "True"
                if self.warp_lut_mode == "1d":
                    return f"_bean_warp_lut_1d({vc}, {lc}, {am}, {self.warp_lut_block_shape[0]})"
                if self.warp_lut_mode == "2d":
                    return f"_bean_warp_lut_2d({vc}, {lc}, {am}, {self.warp_lut_block_shape[0]}, {self.warp_lut_block_shape[1]})"
                return vc
            raise BeanCompileError(f"Triton emitter: unsupported BitOpExpr {bop!r}")
        if isinstance(e, BinOp):
            op = e.op
            if op == "straight_through":
                return self.emit(e.lhs)
            lc = self.emit(e.lhs)
            rc = self.emit(e.rhs)
            if op == "max":
                return f"tl.maximum({lc}, {rc})"
            if op == "min":
                return f"tl.minimum({lc}, {rc})"
            if op == "pow":
                return f"_libdev.pow(tl.cast({lc}, tl.float32), tl.cast({rc}, tl.float32))"
            if op == "quant_f8e4m3":
                return f"_bean_f8e4m3_u8_to_f32(_bean_f32_to_f8e4m3_u8(tl.cast({lc}, tl.float32) / tl.cast({rc}, tl.float32)))"
            if op == "quant_f8e5m2":
                return f"tl.cast(tl.cast(tl.minimum(tl.maximum(tl.cast({lc}, tl.float32) / tl.cast({rc}, tl.float32), -57344.0), 57344.0), tl.float8e5), tl.float32)"
            if op == "quant_i8":
                return f"(tl.minimum(tl.maximum(_libdev.rint(tl.cast({lc}, tl.float32) / tl.cast({rc}, tl.float32)), -127.0), 127.0) * tl.cast({rc}, tl.float32))"
            if op == "dequant":
                return f"(tl.cast({lc}, tl.float32) * tl.cast({rc}, tl.float32))"
            if op == "/" and isinstance(e.rhs, VarRef) and e.rhs.name in self.safe_div_vars:
                return f"tl.where(({rc}) > 0.0, tl.cast({lc}, tl.float32) / tl.where(({rc}) > 0.0, tl.cast({rc}, tl.float32), 1.0), 0.0)"
            if op == "floordiv":
                # Floor division in Python/Triton matches math floor div for positive divisors;
                # handle negative cleanly:
                return f"(tl.cast({lc}, tl.int32) // tl.cast({rc}, tl.int32))"
            if op == "mod":
                return f"(tl.cast({lc}, tl.int32) % tl.cast({rc}, tl.int32))"
            if op == "&&":
                return f"(({lc}) & ({rc}))"
            if op == "||":
                return f"(({lc}) | ({rc}))"
            if op == "bit_and":
                return f"(tl.cast({lc}, tl.int32) & tl.cast({rc}, tl.int32))"
            if op == "bit_or":
                return f"(tl.cast({lc}, tl.int32) | tl.cast({rc}, tl.int32))"
            if op == "bit_xor":
                return f"(tl.cast({lc}, tl.int32) ^ tl.cast({rc}, tl.int32))"
            if op == "shl":
                return f"(tl.cast({lc}, tl.int32) << (tl.cast({rc}, tl.int32) & 31))"
            if op == "shr":
                return f"(tl.cast({lc}, tl.int32) >> (tl.cast({rc}, tl.int32) & 31))"
            if op in ("==", "!=", "<", "<=", ">", ">="):
                # Keep integer comparisons in integer domain when comparing int with whole NumLit
                if isinstance(e.rhs, NumLit) and e.rhs.value == int(e.rhs.value):
                    rc = str(int(e.rhs.value))
                elif isinstance(e.lhs, NumLit) and e.lhs.value == int(e.lhs.value):
                    lc = str(int(e.lhs.value))
                return f"(({lc}) {op} ({rc}))"
            return f"(({lc}) {op} ({rc}))"
        if isinstance(e, MaskExpr):
            cc = self.emit(e.cond)
            tc = self.emit(e.true_val)
            fc = self.emit(e.false_val)
            return f"tl.where({cc}, {tc}, {fc})"
        if isinstance(e, LetExpr):
            saved = dict(self.var_map)
            for st in e.stmts:
                val_c = self.emit(st.rhs)
                vn = self._fresh(f"_let_{st.targets[0]}")
                self.extra_lines.append(f"{self.indent}{vn} = {val_c}")
                self.var_map[st.targets[0]] = vn
            res = self.emit(e.result)
            self.var_map = saved
            return res
        raise BeanCompileError(f"Triton emitter: unsupported expression node {type(e).__name__}")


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


def _collect_atomic_output_names(stmts: Sequence[Stmt], *, include_conditional: bool = False) -> Set[str]:
    out: Set[str] = set()

    def _walk(ss: Sequence[Stmt], under_if: bool) -> None:
        for st in ss:
            if isinstance(st, ParStmt):
                _walk(st.body, under_if)
            elif isinstance(st, WhileTileStmt):
                _walk(st.body, True)
            elif isinstance(st, IfStmt):
                _walk(st.then_body, True)
                _walk(st.else_body, True)
            elif isinstance(st, StoreStmt):
                if st.is_atomic or (include_conditional and under_if):
                    out.add(st.target)

    _walk(stmts, False)
    return out


def _collect_zero_init_output_names(tp: TypedProgram, cls: TileProgramIR) -> Set[str]:
    out = _collect_atomic_output_names(tp.program.body, include_conditional=True)
    for g in cls.gathers:
        if g.operand == "out":
            out.add(g.tensor_name)
    if cls.ragged is not None:
        for p in tp.program.outputs:
            out.add(p.name)
    return out


# ============================================================================
# 4. Shared Launcher Preamble Builder
# ============================================================================

def _emit_kernel_param_list(tp: TypedProgram, constexpr_params: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Return `(kernel_sig_params, launcher_pass_args)` for inputs, outputs, dims, and constexprs."""
    k_params: List[str] = []
    l_args: List[str] = []
    for p in tp.program.inputs:
        if p.shape:
            k_params.append(f"{p.name}_ptr")
            if p.dtype == "f8e4m3":
                l_args.append(f"_{p.name}_c.view(torch.uint8)")
            elif p.dtype == "f8e5m2":
                l_args.append(f"_{p.name}_c.view(torch.float8_e5m2)")
            else:
                l_args.append(f"_{p.name}_c")
        else:
            k_params.append(p.name)
            l_args.append(f"int({p.name})" if p.dtype in ("i32", "u32") else f"float({p.name})")
    for p in tp.program.outputs:
        k_params.append(f"{p.name}_ptr")
        if p.dtype == "f8e4m3":
            l_args.append(f"{p.name}.view(torch.uint8)")
        else:
            l_args.append(p.name)
    for d in tp.dims:
        k_params.append(d)
        l_args.append(d)
    for cp in constexpr_params:
        k_params.append(f"{cp}: tl.constexpr")
    return k_params, l_args


def _emit_launcher_prolog(tp: TypedProgram, fn_name: str, zero_init_outs: Set[str]) -> List[str]:
    prog = tp.program
    sig_parts: List[str] = []
    in_dims: Set[str] = set()
    for p in prog.inputs:
        if p.shape:
            sig_parts.append(f"{p.name}: torch.Tensor")
            for sym in p.shape:
                if not sym.isdigit():
                    in_dims.add(sym)
        else:
            sig_parts.append(f"{p.name}: {'int' if p.dtype in ('i32', 'u32') else 'float'}")
    out_only_dims = [d for d in tp.dims if not d.isdigit() and d not in in_dims]
    if out_only_dims:
        sig_parts.append("*, " + ", ".join(f"{d}: int = 1" for d in out_only_dims))

    lines = [
        f"def run_{fn_name}({', '.join(sig_parts)}):",
        f'    """Experimental Triton launcher for Bean kernel `{prog.name}`."""',
    ]
    bound_dims: Set[str] = set(out_only_dims)
    first_t: Optional[str] = None
    for p in prog.inputs:
        if not p.shape:
            continue
        if first_t is None:
            first_t = p.name
        lines.append(f"    _{p.name}_c = {p.name}.contiguous()")
        for ax, sym in enumerate(p.shape):
            if not sym.isdigit() and sym not in bound_dims:
                lines.append(f"    {sym} = int(_{p.name}_c.shape[{ax}])")
                bound_dims.add(sym)

    # Runtime validation of `assume` clauses (DIM % CONST == 0 and DIM >= CONST)
    valid_assume_vars = bound_dims | {p.name for p in prog.inputs if not p.shape}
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

    lines.append(f"    _dev = _{first_t}_c.device" if first_t else "    _dev = torch.device('cuda')")

    for p in prog.outputs:
        shape_s = "(" + ", ".join(s if s.isdigit() else s for s in p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        dt_s = _BEAN_TO_TORCH_STR[p.dtype]
        if p.name in zero_init_outs:
            if p.dtype in ("f8e4m3", "f8e5m2"):
                lines.append(f"    {p.name} = torch.zeros({shape_s}, dtype=torch.uint8, device=_dev).view({dt_s})")
            else:
                lines.append(f"    {p.name} = torch.zeros({shape_s}, dtype={dt_s}, device=_dev)")
        else:
            lines.append(f"    {p.name} = torch.empty({shape_s}, dtype={dt_s}, device=_dev)")
    return lines


def _emit_launcher_return(tp: TypedProgram) -> List[str]:
    outs = [p.name for p in tp.program.outputs]
    if len(outs) == 1:
        return [f"    return {outs[0]}", ""]
    return [f"    return ({', '.join(outs)})", ""]


# ============================================================================
# 5. Class 1 & 6: Generic 1D/2D/ND Elementwise & Fused Optimiser Emitter
# ============================================================================

def _emit_triton_elementwise(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    zero_outs = _collect_zero_init_output_names(tp, cls)
    k_params, l_args = _emit_kernel_param_list(tp, ["BLOCK_SIZE"])
    pars = cls.outer_pars
    use_warp_lut = _program_uses_warp_lut(tp)
    use_2d_warp_grid = use_warp_lut and len(pars) > 1
    total_expr = " * ".join(f"tl.cast({p.bound}, tl.int64)" for p in pars)
    host_total = " * ".join(p.bound for p in pars)

    lines: List[str] = [
        f'"""Experimental Triton kernel generated by Bean (Class: ND Elementwise / Fused Optimiser)."""',
        "import torch",
        "import triton",
        "import triton.language as tl",
        "_libdev = tl.extra.cuda.libdevice",
        "",
        "",
    ]
    if _program_uses_f8e4m3(tp):
        lines.extend(_TRITON_FP8_HELPERS)
    if _program_uses_bitops(tp):
        lines.extend(_TRITON_BITOP_HELPERS)
    lines.extend([
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
    ])

    var_map: Dict[str, str] = {}
    mask_map: Dict[str, str] = {}
    if use_2d_warp_grid:
        inner_p = pars[-1]
        outer_ps = pars[:-1]
        lines.extend([
            "    pid_r = tl.program_id(0)",
            "    pid_o = tl.cast(tl.program_id(1), tl.int64)",
            f"    {inner_p.var} = tl.cast(pid_r, tl.int32) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)",
            f"    mask = {inner_p.var} < {inner_p.bound}",
            "    _rem = pid_o",
        ])
        for idx_i in range(len(outer_ps) - 1, -1, -1):
            p = outer_ps[idx_i]
            if idx_i == 0:
                lines.append(f"    {p.var} = tl.cast(_rem, tl.int32)")
            else:
                lines.append(f"    {p.var} = tl.cast(_rem % tl.cast({p.bound}, tl.int64), tl.int32)")
                lines.append(f"    _rem = _rem // tl.cast({p.bound}, tl.int64)")
            var_map[p.var] = p.var
        var_map[inner_p.var] = inner_p.var
        mask_map[inner_p.var] = "mask"
    else:
        lines.extend([
            "    pid = tl.program_id(0)",
            "    flat_idx = tl.cast(pid, tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)",
            f"    total = {total_expr}",
            "    mask = flat_idx < total",
            "    _rem = flat_idx",
        ])
        for idx_i in range(len(pars) - 1, -1, -1):
            p = pars[idx_i]
            if idx_i == 0:
                lines.append(f"    {p.var} = tl.cast(_rem, tl.int32)")
            else:
                lines.append(f"    {p.var} = tl.cast(_rem % tl.cast({p.bound}, tl.int64), tl.int32)")
                lines.append(f"    _rem = _rem // tl.cast({p.bound}, tl.int64)")
            var_map[p.var] = p.var
            mask_map[p.var] = "mask"

    em = _TritonExprEmitter(
        tp,
        var_map,
        mask_map=mask_map,
        default_mask="mask",
        extra_lines=lines,
        indent="    ",
        warp_lut_mode="1d",
        warp_lut_block_shape=("BLOCK_SIZE",),
        active_mask_expr="mask",
    )
    wt_ctr = [0]

    def _emit_ew_stmts(stmts: Sequence[Stmt], active_pred: str, ind: str) -> None:
        prev_ind = em.indent
        prev_act = em.active_mask_expr
        em.indent = ind
        em.active_mask_expr = active_pred
        try:
            for st in stmts:
                if isinstance(st, LetStmt):
                    val_c = em.emit(st.rhs)
                    lines.append(f"{ind}{st.targets[0]} = {val_c}")
                    em.var_map[st.targets[0]] = st.targets[0]
                elif isinstance(st, IfStmt):
                    wt_ctr[0] += 1
                    cid = wt_ctr[0]
                    cc = em.emit(st.cond)
                    cname = f"_if_c_{cid}"
                    lines.append(f"{ind}{cname} = ({cc})")
                    then_p = f"(({active_pred}) & ({cname}))"
                    saved_vm = dict(em.var_map)
                    _emit_ew_stmts(st.then_body, then_p, ind)
                    em.var_map = saved_vm
                    if st.else_body:
                        else_p = f"(({active_pred}) & (~({cname})))"
                        saved_vm2 = dict(em.var_map)
                        _emit_ew_stmts(st.else_body, else_p, ind)
                        em.var_map = saved_vm2
                elif isinstance(st, WhileTileStmt):
                    wt_ctr[0] += 1
                    wid = wt_ctr[0]
                    wt_iter_var = getattr(st, "iter_var", None)
                    wt_carry_inits = list(getattr(st, "carry_inits", ()) or ())
                    wt_carry_updates = list(getattr(st, "carry_updates", ()) or ())
                    ones_v = f"_wt_ones_{wid}"
                    lines.append(f"{ind}{ones_v} = tl.full([BLOCK_SIZE], True, tl.int1)")
                    carry_vars: List[Tuple[str, str]] = []
                    for cname, cinit in wt_carry_inits:
                        ic = em.emit(cinit)
                        cv = f"_wt_c_{wid}_{cname}"
                        lines.append(f"{ind}{cv} = tl.where({ones_v}, {ic}, {ic})")
                        em.var_map[cname] = cv
                        carry_vars.append((cname, cv))
                    act_v = f"_wt_act_{wid}"
                    lines.append(f"{ind}{act_v} = tl.where({ones_v}, {active_pred}, {active_pred})")
                    loop_v = f"_wt_i_{wid}"
                    lines.append(f"{ind}for {loop_v} in range(0, {int(st.max_iters)}):")
                    bind = ind + "    "
                    saved_vm = dict(em.var_map)
                    em.indent = bind
                    em.active_mask_expr = act_v
                    if wt_iter_var:
                        em.var_map[wt_iter_var] = f"tl.cast({loop_v}, tl.int32)"
                    cc = em.emit(st.cond)
                    lines.append(f"{bind}{act_v} = {act_v} & ({cc})")
                    _emit_ew_stmts(st.body, act_v, bind)
                    upd_map = dict(wt_carry_updates)
                    nxt_vars: List[Tuple[str, str]] = []
                    for cname, cv in carry_vars:
                        if cname in upd_map:
                            uc = em.emit(upd_map[cname])
                            nv = f"_wt_nxt_{wid}_{cname}"
                            lines.append(f"{bind}{nv} = {uc}")
                            nxt_vars.append((cv, nv))
                    for cv, nv in nxt_vars:
                        lines.append(f"{bind}{cv} = tl.where({act_v}, tl.cast({nv}, {cv}.dtype), {cv})")
                    em.var_map = saved_vm
                    em.indent = ind
                    em.active_mask_expr = active_pred
                elif isinstance(st, StoreStmt):
                    out_p = tp.output_map[st.target]
                    off = em._emit_flat_offset(out_p.shape, st.indices)
                    val_c = em.emit(st.rhs)
                    sv = _emit_triton_store_val(val_c, out_p)
                    if st.is_atomic:
                        lines.append(
                            f"{ind}tl.atomic_add({st.target}_ptr + ({off}), {sv}, mask=({active_pred}))"
                        )
                    else:
                        lines.append(
                            f"{ind}tl.store({st.target}_ptr + ({off}), {sv}, mask=({active_pred}))"
                        )
                else:
                    raise BeanCompileError(f"Triton elementwise emitter unsupported stmt {type(st).__name__}")
        finally:
            em.indent = prev_ind
            em.active_mask_expr = prev_act

    _emit_ew_stmts(cls.body_stmts, "mask", "    ")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, zero_outs))
    if use_2d_warp_grid:
        outer_total = " * ".join(p.bound for p in pars[:-1])
        lines.append(f"    _outer = {outer_total}")
        lines.append(f"    _inner = {pars[-1].bound}")
        lines.append("    if _outer > 0 and _inner > 0:")
        lines.append(f"        _bs = {max(32, ((int(sched.block_size) + 31) // 32) * 32)}")
        lines.append("        _grid = (triton.cdiv(_inner, _bs), _outer)")
        lines.append(
            f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
            f"BLOCK_SIZE=_bs, num_warps={int(sched.num_warps)})"
        )
    else:
        lines.append(f"    _total = {host_total}")
        lines.append("    if _total > 0:")
        lines.append(f"        _bs = {max(32, ((int(sched.block_size) + 31) // 32) * 32) if use_warp_lut else int(sched.block_size)}")
        lines.append("        _grid = (triton.cdiv(_total, _bs),)")
        lines.append(
            f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
            f"BLOCK_SIZE=_bs, num_warps={int(sched.num_warps)})"
        )
    lines.extend(_emit_launcher_return(tp))
    return "\n".join(lines)


# ============================================================================
# 6. Class 2 & 3: Generic Row Reduction & Normalisation Emitter
# ============================================================================

def _emit_triton_row_block(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    zero_outs = _collect_zero_init_output_names(tp, cls)
    k_params, l_args = _emit_kernel_param_list(tp, ["BLOCK_SIZE"])
    pars = cls.outer_pars
    host_rows = " * ".join(p.bound for p in pars)

    lines: List[str] = [
        f'"""Experimental Triton kernel generated by Bean (Class: Row Reduction / Normalisation)."""',
        "import torch",
        "import triton",
        "import triton.language as tl",
        "_libdev = tl.extra.cuda.libdevice",
        "",
        "",
    ]
    if _program_uses_f8e4m3(tp):
        lines.extend(_TRITON_FP8_HELPERS)
    if _program_uses_bitops(tp):
        lines.extend(_TRITON_BITOP_HELPERS)
    lines.extend([
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    _row_pid = tl.cast(tl.program_id(0), tl.int64)",
        "    _rem = _row_pid",
    ])

    outer_var_map: Dict[str, str] = {}
    for idx_i in range(len(pars) - 1, -1, -1):
        p = pars[idx_i]
        if idx_i == 0:
            lines.append(f"    {p.var} = tl.cast(_rem, tl.int32)")
        else:
            lines.append(f"    {p.var} = tl.cast(_rem % tl.cast({p.bound}, tl.int64), tl.int32)")
            lines.append(f"    _rem = _rem // tl.cast({p.bound}, tl.int64)")
        outer_var_map[p.var] = p.var

    def _emit_fold_monoid_loop(st: LetStmt, fold: TileFoldExpr, minfo: MonoidInfo) -> None:
        fid = fold.node_id
        # Initialize running scalar state vars per monoid component
        pos = 0
        for comp in minfo.components:
            if comp == "Sum":
                lines.append(f"    {st.targets[pos]} = tl.cast(0.0, tl.float32)")
                pos += 1
            elif comp == "Max":
                lines.append(f"    {st.targets[pos]} = tl.cast(-float('inf'), tl.float32)")
                pos += 1
            elif comp == "Min":
                lines.append(f"    {st.targets[pos]} = tl.cast(float('inf'), tl.float32)")
                pos += 1
            elif comp == "OnlineLSE":
                lines.append(f"    {st.targets[pos]} = tl.cast(-float('inf'), tl.float32)")
                lines.append(f"    {st.targets[pos + 1]} = tl.cast(0.0, tl.float32)")
                pos += 2
            elif comp == "Welford":
                lines.append(f"    {st.targets[pos]} = tl.cast(0.0, tl.float32)")
                lines.append(f"    {st.targets[pos + 1]} = tl.cast(0.0, tl.float32)")
                lines.append(f"    {st.targets[pos + 2]} = tl.cast(0.0, tl.float32)")
                pos += 3
            else:
                raise BeanCompileError(f"Triton row-block emitter: unsupported monoid component {comp!r}")

        lines.append(f"    for _{fid}_s in range(0, {fold.bound}, BLOCK_SIZE):")
        lines.append(f"        _{fid}_offs = _{fid}_s + tl.arange(0, BLOCK_SIZE)")
        lines.append(f"        _{fid}_mask = _{fid}_offs < {fold.bound}")

        f_var_map = dict(outer_var_map)
        f_var_map[fold.var] = f"_{fid}_offs"
        f_em = _TritonExprEmitter(
            tp,
            f_var_map,
            mask_map={fold.var: f"_{fid}_mask"},
            default_mask=f"_{fid}_mask",
            extra_lines=lines,
            indent="        ",
        )
        absent_lets: Dict[str, Expr] = {}
        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt):
                if len(bst.targets) == 1 and _expr_contains_absent(bst.rhs, absent_lets):
                    absent_lets[bst.targets[0]] = bst.rhs
                    continue
                vc = f_em.emit(bst.rhs)
                lines.append(f"        _{fid}_{bst.targets[0]} = {vc}")
                f_em.var_map[bst.targets[0]] = f"_{fid}_{bst.targets[0]}"

        comp_inputs: List[Expr] = (
            [fold.result] if minfo.input_arity == 1 else list(fold.result.elems)  # type: ignore[attr-defined]
        )
        pos = 0
        for ci, comp in enumerate(minfo.components):
            raw_e = comp_inputs[ci]
            act_cond, inner_e = _unwrap_absent_in_fold(raw_e, absent_lets)
            val_c = f_em.emit(inner_e)
            if act_cond is not None:
                c_c = f_em.emit(act_cond)
                eff_m = f"(_{fid}_mask & ({c_c}))"
            else:
                eff_m = f"_{fid}_mask"

            lines.append(f"        _{fid}_v{ci} = tl.cast({val_c}, tl.float32) + tl.zeros([BLOCK_SIZE], dtype=tl.float32)")
            if comp == "Sum":
                lines.append(f"        {st.targets[pos]} = {st.targets[pos]} + tl.sum(tl.where({eff_m}, _{fid}_v{ci}, 0.0), axis=0)")
                pos += 1
            elif comp == "Max":
                lines.append(f"        {st.targets[pos]} = tl.maximum({st.targets[pos]}, tl.max(tl.where({eff_m}, _{fid}_v{ci}, -float('inf')), axis=0))")
                pos += 1
            elif comp == "Min":
                lines.append(f"        {st.targets[pos]} = tl.minimum({st.targets[pos]}, tl.min(tl.where({eff_m}, _{fid}_v{ci}, float('inf')), axis=0))")
                pos += 1
            elif comp == "OnlineLSE":
                m_var, l_var = st.targets[pos], st.targets[pos + 1]
                lines.append(f"        _{fid}_bm{ci} = tl.max(tl.where({eff_m}, _{fid}_v{ci}, -float('inf')), axis=0)")
                lines.append(f"        _{fid}_nm{ci} = tl.maximum({m_var}, _{fid}_bm{ci})")
                lines.append(f"        _{fid}_sm{ci} = tl.where(_{fid}_nm{ci} == -float('inf'), 0.0, _{fid}_nm{ci})")
                lines.append(f"        _{fid}_a{ci} = tl.where({m_var} == -float('inf'), 0.0, tl.exp({m_var} - _{fid}_sm{ci}))")
                lines.append(f"        _{fid}_bl{ci} = tl.sum(tl.where({eff_m}, tl.exp(_{fid}_v{ci} - _{fid}_sm{ci}), 0.0), axis=0)")
                lines.append(f"        {l_var} = {l_var} * _{fid}_a{ci} + _{fid}_bl{ci}")
                lines.append(f"        {m_var} = _{fid}_nm{ci}")
                pos += 2
            elif comp == "Welford":
                c_var, m_var, q_var = st.targets[pos], st.targets[pos + 1], st.targets[pos + 2]
                lines.append(f"        _{fid}_bc{ci} = tl.sum(tl.where({eff_m}, 1.0, 0.0), axis=0)")
                lines.append(f"        _{fid}_bs{ci} = tl.sum(tl.where({eff_m}, _{fid}_v{ci}, 0.0), axis=0)")
                lines.append(f"        _{fid}_bmu{ci} = tl.where(_{fid}_bc{ci} > 0.0, _{fid}_bs{ci} / tl.where(_{fid}_bc{ci} > 0.0, _{fid}_bc{ci}, 1.0), 0.0)")
                lines.append(f"        _{fid}_bd{ci} = _{fid}_v{ci} - _{fid}_bmu{ci}")
                lines.append(f"        _{fid}_bq{ci} = tl.sum(tl.where({eff_m}, _{fid}_bd{ci} * _{fid}_bd{ci}, 0.0), axis=0)")
                lines.append(f"        _{fid}_nc{ci} = {c_var} + _{fid}_bc{ci}")
                lines.append(f"        _{fid}_dd{ci} = _{fid}_bmu{ci} - {m_var}")
                lines.append(f"        _{fid}_invnc{ci} = tl.where(_{fid}_nc{ci} > 0.0, 1.0 / tl.where(_{fid}_nc{ci} > 0.0, _{fid}_nc{ci}, 1.0), 0.0)")
                lines.append(f"        {m_var} = tl.where(_{fid}_bc{ci} > 0.0, {m_var} + _{fid}_dd{ci} * _{fid}_bc{ci} * _{fid}_invnc{ci}, {m_var})")
                lines.append(f"        {q_var} = tl.where(_{fid}_bc{ci} > 0.0, {q_var} + _{fid}_bq{ci} + _{fid}_dd{ci} * _{fid}_dd{ci} * {c_var} * _{fid}_bc{ci} * _{fid}_invnc{ci}, {q_var})")
                lines.append(f"        {c_var} = _{fid}_nc{ci}")
                pos += 3

        for tgt in st.targets:
            outer_var_map[tgt] = tgt

    for st in cls.body_stmts:
        if isinstance(st, LetStmt):
            if isinstance(st.rhs, TileFoldExpr):
                minfo = tp.monoids.get(st.rhs.node_id) or parse_monoid_info(st.rhs.monoid)
                _emit_fold_monoid_loop(st, st.rhs, minfo)
            else:
                s_em = _TritonExprEmitter(tp, outer_var_map, extra_lines=lines, indent="    ")
                vc = s_em.emit(st.rhs)
                lines.append(f"    {st.targets[0]} = {vc}")
                outer_var_map[st.targets[0]] = st.targets[0]
        elif isinstance(st, StoreStmt):
            s_em = _TritonExprEmitter(tp, outer_var_map, extra_lines=lines, indent="    ")
            out_p = tp.output_map[st.target]
            off = s_em._emit_flat_offset(out_p.shape, st.indices)
            vc = s_em.emit(st.rhs)
            sv = _emit_triton_store_val(vc, out_p)
            if st.is_atomic:
                lines.append(f"    tl.atomic_add({st.target}_ptr + ({off}), {sv})")
            else:
                lines.append(f"    tl.store({st.target}_ptr + ({off}), {sv})")
        elif isinstance(st, ParStmt):
            # Inner par loop (e.g. par d in 0..D { ... }) — supports nested inner pars too!
            inner_pars, inner_body = _unwrap_perfect_pars([st])
            pid_tag = st.node_id
            tot_e = " * ".join(f"tl.cast({p.bound}, tl.int64)" for p in inner_pars)
            lines.append(f"    _{pid_tag}_tot = {tot_e}")
            lines.append(f"    for _{pid_tag}_s in range(0, _{pid_tag}_tot, BLOCK_SIZE):")
            lines.append(f"        _{pid_tag}_flat = tl.cast(_{pid_tag}_s, tl.int64) + tl.arange(0, BLOCK_SIZE).to(tl.int64)")
            lines.append(f"        _{pid_tag}_mask = _{pid_tag}_flat < _{pid_tag}_tot")
            lines.append(f"        _{pid_tag}_rem = _{pid_tag}_flat")
            in_var_map = dict(outer_var_map)
            in_mask_map: Dict[str, str] = {}
            for ii in range(len(inner_pars) - 1, -1, -1):
                ip = inner_pars[ii]
                if ii == 0:
                    lines.append(f"        _{pid_tag}_{ip.var} = tl.cast(_{pid_tag}_rem, tl.int32)")
                else:
                    lines.append(f"        _{pid_tag}_{ip.var} = tl.cast(_{pid_tag}_rem % tl.cast({ip.bound}, tl.int64), tl.int32)")
                    lines.append(f"        _{pid_tag}_rem = _{pid_tag}_rem // tl.cast({ip.bound}, tl.int64)")
                in_var_map[ip.var] = f"_{pid_tag}_{ip.var}"
                in_mask_map[ip.var] = f"_{pid_tag}_mask"

            in_em = _TritonExprEmitter(
                tp,
                in_var_map,
                mask_map=in_mask_map,
                default_mask=f"_{pid_tag}_mask",
                extra_lines=lines,
                indent="        ",
                warp_lut_mode="1d",
                warp_lut_block_shape=("BLOCK_SIZE",),
                active_mask_expr=f"_{pid_tag}_mask",
            )
            in_wt_ctr = [0]

            def _emit_rb_inner_stmts(istmts: Sequence[Stmt], active_p: str, ind: str) -> None:
                prev_ind = in_em.indent
                prev_act = in_em.active_mask_expr
                in_em.indent = ind
                in_em.active_mask_expr = active_p
                try:
                    for ist in istmts:
                        if isinstance(ist, LetStmt):
                            vc = in_em.emit(ist.rhs)
                            lines.append(f"{ind}_{pid_tag}_{ist.targets[0]} = {vc}")
                            in_em.var_map[ist.targets[0]] = f"_{pid_tag}_{ist.targets[0]}"
                        elif isinstance(ist, IfStmt):
                            in_wt_ctr[0] += 1
                            cid = in_wt_ctr[0]
                            cc = in_em.emit(ist.cond)
                            cn = f"_{pid_tag}_ifc_{cid}"
                            lines.append(f"{ind}{cn} = ({cc})")
                            saved_vm = dict(in_em.var_map)
                            _emit_rb_inner_stmts(ist.then_body, f"(({active_p}) & ({cn}))", ind)
                            in_em.var_map = saved_vm
                            if ist.else_body:
                                saved_vm2 = dict(in_em.var_map)
                                _emit_rb_inner_stmts(ist.else_body, f"(({active_p}) & (~({cn})))", ind)
                                in_em.var_map = saved_vm2
                        elif isinstance(ist, WhileTileStmt):
                            in_wt_ctr[0] += 1
                            wid = in_wt_ctr[0]
                            wt_iter_var = getattr(ist, "iter_var", None)
                            wt_carry_inits = list(getattr(ist, "carry_inits", ()) or ())
                            wt_carry_updates = list(getattr(ist, "carry_updates", ()) or ())
                            ones_v = f"_{pid_tag}_wtones_{wid}"
                            lines.append(f"{ind}{ones_v} = tl.full([BLOCK_SIZE], True, tl.int1)")
                            carry_vars: List[Tuple[str, str]] = []
                            for cname, cinit in wt_carry_inits:
                                ic = in_em.emit(cinit)
                                cv = f"_{pid_tag}_wtc_{wid}_{cname}"
                                lines.append(f"{ind}{cv} = tl.where({ones_v}, {ic}, {ic})")
                                in_em.var_map[cname] = cv
                                carry_vars.append((cname, cv))
                            act_v = f"_{pid_tag}_wtact_{wid}"
                            lines.append(f"{ind}{act_v} = tl.where({ones_v}, {active_p}, {active_p})")
                            loop_v = f"_{pid_tag}_wti_{wid}"
                            lines.append(f"{ind}for {loop_v} in range(0, {int(ist.max_iters)}):")
                            bind = ind + "    "
                            saved_vm = dict(in_em.var_map)
                            in_em.indent = bind
                            in_em.active_mask_expr = act_v
                            if wt_iter_var:
                                in_em.var_map[wt_iter_var] = f"tl.cast({loop_v}, tl.int32)"
                            cc = in_em.emit(ist.cond)
                            lines.append(f"{bind}{act_v} = {act_v} & ({cc})")
                            _emit_rb_inner_stmts(ist.body, act_v, bind)
                            upd_map = dict(wt_carry_updates)
                            nxt_vars: List[Tuple[str, str]] = []
                            for cname, cv in carry_vars:
                                if cname in upd_map:
                                    uc = in_em.emit(upd_map[cname])
                                    nv = f"_{pid_tag}_wtnxt_{wid}_{cname}"
                                    lines.append(f"{bind}{nv} = {uc}")
                                    nxt_vars.append((cv, nv))
                            for cv, nv in nxt_vars:
                                lines.append(f"{bind}{cv} = tl.where({act_v}, tl.cast({nv}, {cv}.dtype), {cv})")
                            in_em.var_map = saved_vm
                            in_em.indent = ind
                            in_em.active_mask_expr = active_p
                        elif isinstance(ist, StoreStmt):
                            out_p = tp.output_map[ist.target]
                            off = in_em._emit_flat_offset(out_p.shape, ist.indices)
                            vc = in_em.emit(ist.rhs)
                            sv = _emit_triton_store_val(vc, out_p)
                            if ist.is_atomic:
                                lines.append(
                                    f"{ind}tl.atomic_add({ist.target}_ptr + ({off}), "
                                    f"{sv}, mask=({active_p}))"
                                )
                            else:
                                lines.append(
                                    f"{ind}tl.store({ist.target}_ptr + ({off}), "
                                    f"{sv}, mask=({active_p}))"
                                )
                        else:
                            raise BeanCompileError(f"Triton row-block inner par unsupported stmt {type(ist).__name__}")
                finally:
                    in_em.indent = prev_ind
                    in_em.active_mask_expr = prev_act

            _emit_rb_inner_stmts(inner_body, f"_{pid_tag}_mask", "        ")
        else:
            raise BeanCompileError(f"Triton row-block emitter unsupported stmt {type(st).__name__}")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, zero_outs))
    lines.append(f"    _rows = {host_rows}")
    lines.append("    if _rows > 0:")
    lines.append(f"        _bs = {int(sched.block_size)}")
    lines.append("        _grid = (_rows,)")
    lines.append(
        f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
        f"BLOCK_SIZE=_bs, num_warps={int(sched.num_warps)})"
    )
    lines.extend(_emit_launcher_return(tp))
    return "\n".join(lines)


# ============================================================================
# 7. Class 4: Generic 2D GEMM, Gather/Scatter & Ragged CSR Emitter (`tl.dot`)
# ============================================================================

def _emit_gemm_core_body(
    tp: TypedProgram,
    cls: _AstClassification,
    par_m: ParStmt,
    par_n: ParStmt,
    base_var_map: Dict[str, str],
    lines: List[str],
    indent: str,
) -> None:
    """Emit pre-contract gather prefetching, tiled `tl.dot` K-loops, and predicated epilogue."""
    m_var, n_var = par_m.var, par_n.var
    scalar_vars: Set[str] = set(base_var_map.keys())
    m_vars: Set[str] = {m_var}
    n_vars: Set[str] = {n_var}
    hoisted_ids: Set[int] = set()
    # var_name -> ("s" | "m" | "n", triton_var_name)
    hoisted_map: Dict[str, Tuple[str, str]] = {}

    s_em = _TritonExprEmitter(tp, dict(base_var_map), extra_lines=lines, indent=indent)
    m_em = _TritonExprEmitter(
        tp,
        {**base_var_map, m_var: "offs_m"},
        mask_map={m_var: "mask_m"},
        default_mask="mask_m",
        extra_lines=lines,
        indent=indent,
    )
    n_em = _TritonExprEmitter(
        tp,
        {**base_var_map, n_var: "offs_n"},
        mask_map={n_var: "mask_n"},
        default_mask="mask_n",
        extra_lines=lines,
        indent=indent,
    )

    known_non_local = set(tp.dims) | set(tp.input_map.keys())

    def _hoist_scan(stmts: Sequence[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, LetStmt) and len(st.targets) == 1 and not find_contracts_in_expr(st.rhs):
                tgt = st.targets[0]
                if tgt in hoisted_map:
                    continue
                fvs = _collect_free_vars(st.rhs) - known_non_local
                if not fvs.issubset(scalar_vars | m_vars | n_vars):
                    continue
                uses_m = bool(fvs & m_vars)
                uses_n = bool(fvs & n_vars)
                hname = f"_h_{tgt}"
                if not uses_m and not uses_n:
                    vc = s_em.emit(st.rhs)
                    lines.append(f"{indent}{hname} = {vc}")
                    scalar_vars.add(tgt)
                    hoisted_map[tgt] = ("s", hname)
                    s_em.var_map[tgt] = hname
                    m_em.var_map[tgt] = hname
                    n_em.var_map[tgt] = hname
                    hoisted_ids.add(id(st))
                elif uses_m and not uses_n:
                    vc = m_em.emit(st.rhs)
                    lines.append(f"{indent}{hname} = {vc}")
                    m_vars.add(tgt)
                    hoisted_map[tgt] = ("m", hname)
                    m_em.var_map[tgt] = hname
                    m_em.mask_map[tgt] = "mask_m"
                    hoisted_ids.add(id(st))
                elif uses_n and not uses_m:
                    vc = n_em.emit(st.rhs)
                    lines.append(f"{indent}{hname} = {vc}")
                    n_vars.add(tgt)
                    hoisted_map[tgt] = ("n", hname)
                    n_em.var_map[tgt] = hname
                    n_em.mask_map[tgt] = "mask_n"
                    hoisted_ids.add(id(st))
            elif isinstance(st, IfStmt):
                _hoist_scan(st.then_body)
                _hoist_scan(st.else_body)

    _hoist_scan(cls.body_stmts)

    def _bcast_var_map_for_2d(m_suffix: str, n_suffix: str) -> Dict[str, str]:
        vm = dict(base_var_map)
        vm[m_var] = f"offs_m{m_suffix}"
        vm[n_var] = f"offs_n{n_suffix}"
        for vn, (kind_h, hname) in hoisted_map.items():
            if kind_h == "s":
                vm[vn] = hname
            elif kind_h == "m":
                vm[vn] = f"{hname}{m_suffix}"
            else:
                vm[vn] = f"{hname}{n_suffix}"
        return vm

    def _prefetch_operand_indices(
        cid: str,
        side: str,
        prefix_exprs: Sequence[Expr],
        row_is_m: bool,
        k_trailing: bool,
        em_2d: _TritonExprEmitter,
    ) -> List[str]:
        row_vars = m_vars if row_is_m else n_vars
        row_em = m_em if row_is_m else n_em
        row_sfx = "[:, None]" if k_trailing else "[None, :]"
        out_codes: List[str] = []
        for ax, ix in enumerate(prefix_exprs):
            if not isinstance(ix, (VarRef, NumLit)):
                fvs = _collect_free_vars(ix) - known_non_local
                if bool(fvs & row_vars) and fvs.issubset(scalar_vars | row_vars):
                    pname = f"_pref_{cid}_{side}_{ax}"
                    vc = row_em.emit(ix)
                    lines.append(f"{indent}{pname} = {vc}")
                    out_codes.append(f"{pname}{row_sfx}")
                    continue
            out_codes.append(em_2d.emit(ix))
        return out_codes

    # Emit tiled `tl.dot` loop for EVERY ContractExpr in the body
    contract_map: Dict[str, str] = {}
    for c_expr in cls.contracts:
        cinfo = tp.contracts[c_expr.node_id]
        cid = c_expr.node_id
        lhs_p = tp.input_map[cinfo.lhs_tensor]
        rhs_p = tp.input_map[cinfo.rhs_tensor]
        k_dim = cinfo.k_dim

        lhs_vars: Set[str] = set()
        for ix in cinfo.lhs_prefix_exprs:
            lhs_vars.update(_collect_free_vars(ix))
        rhs_vars: Set[str] = set()
        for ix in cinfo.rhs_prefix_exprs:
            rhs_vars.update(_collect_free_vars(ix))

        lhs_uses_m = bool(lhs_vars & m_vars)
        lhs_uses_n = bool(lhs_vars & n_vars)
        rhs_uses_m = bool(rhs_vars & m_vars)
        rhs_uses_n = bool(rhs_vars & n_vars)
        swapped = (lhs_uses_n and rhs_uses_m and not lhs_uses_m)

        a_is_m = not swapped
        b_is_m = swapped
        a_mask_nm = "mask_m" if a_is_m else "mask_n"
        b_mask_nm = "mask_m" if b_is_m else "mask_n"
        a_blk_nm = "BLOCK_M" if a_is_m else "BLOCK_N"
        b_blk_nm = "BLOCK_M" if b_is_m else "BLOCK_N"
        acc_shape = "[BLOCK_N, BLOCK_M]" if swapped else "[BLOCK_M, BLOCK_N]"
        a_has_row = lhs_uses_n if swapped else lhs_uses_m
        b_has_row = rhs_uses_m if swapped else rhs_uses_n

        a_k_axis = cinfo.lhs_k_axis_resolved
        b_k_axis = cinfo.rhs_k_axis_resolved
        a_k_trailing = cinfo.lhs_is_k_trailing
        b_k_trailing = cinfo.rhs_is_k_trailing

        a_row_sfx = "[:, None]" if a_k_trailing else "[None, :]"
        b_row_sfx = "[:, None]" if b_k_trailing else "[None, :]"
        a_row_map = _bcast_var_map_for_2d(a_row_sfx if a_is_m else "[None, :]", a_row_sfx if not a_is_m else "[None, :]")
        b_row_map = _bcast_var_map_for_2d(b_row_sfx if b_is_m else "[None, :]", b_row_sfx if not b_is_m else "[None, :]")

        if a_k_trailing:
            a_k_expr = f"_{cid}_ok[None, :]"
            a_load_mask = f"({a_mask_nm}[:, None] & _{cid}_mk[None, :])"
            a_bcast_zero = f"tl.zeros([{a_blk_nm}, 1], dtype=tl.int64)" if not a_has_row else None
        else:
            a_k_expr = f"_{cid}_ok[:, None]"
            a_load_mask = f"(_{cid}_mk[:, None] & {a_mask_nm}[None, :])"
            a_bcast_zero = f"tl.zeros([1, {a_blk_nm}], dtype=tl.int64)" if not a_has_row else None

        if b_k_trailing:
            b_k_expr = f"_{cid}_ok[None, :]"
            b_load_mask = f"({b_mask_nm}[:, None] & _{cid}_mk[None, :])"
            b_bcast_zero = f"tl.zeros([{b_blk_nm}, 1], dtype=tl.int64)" if not b_has_row else None
        else:
            b_k_expr = f"_{cid}_ok[:, None]"
            b_load_mask = f"(_{cid}_mk[:, None] & {b_mask_nm}[None, :])"
            b_bcast_zero = f"tl.zeros([1, {b_blk_nm}], dtype=tl.int64)" if not b_has_row else None

        a_em = _TritonExprEmitter(tp, a_row_map, extra_lines=lines, indent=indent + "    ")
        b_em = _TritonExprEmitter(tp, b_row_map, extra_lines=lines, indent=indent + "    ")

        # Prefetch any inline gather index expressions (e.g. `clamp_idx(idx[m], M_src)`) ONCE before K-loop!
        a_non_k = _prefetch_operand_indices(cid, "a", cinfo.lhs_prefix_exprs, a_is_m, a_k_trailing, a_em)
        b_non_k = _prefetch_operand_indices(cid, "b", cinfo.rhs_prefix_exprs, b_is_m, b_k_trailing, b_em)

        lines.append(f"{indent}_acc_{cid} = tl.zeros({acc_shape}, dtype=tl.float32)")
        lines.append(f"{indent}for _{cid}_k0 in range(0, {k_dim}, BLOCK_K):")
        lines.append(f"{indent}    _{cid}_ok = _{cid}_k0 + tl.arange(0, BLOCK_K)")
        lines.append(f"{indent}    _{cid}_mk = _{cid}_ok < {k_dim}")

        a_idxs = a_non_k[:a_k_axis] + [a_k_expr] + a_non_k[a_k_axis:]
        b_idxs = b_non_k[:b_k_axis] + [b_k_expr] + b_non_k[b_k_axis:]
        a_off = _triton_flat_offset(lhs_p.shape, a_idxs)
        b_off = _triton_flat_offset(rhs_p.shape, b_idxs)
        if a_bcast_zero is not None:
            a_off = f"(({a_off}) + {a_bcast_zero})"
        if b_bcast_zero is not None:
            b_off = f"(({b_off}) + {b_bcast_zero})"

        a_other = "0" if lhs_p.dtype == "f8e4m3" else "0.0"
        b_other = "0" if rhs_p.dtype == "f8e4m3" else "0.0"
        lines.append(
            f"{indent}    _{cid}_a = tl.load({lhs_p.name}_ptr + ({a_off}), "
            f"mask={a_load_mask}, other={a_other})"
        )
        lines.append(
            f"{indent}    _{cid}_b = tl.load({rhs_p.name}_ptr + ({b_off}), "
            f"mask={b_load_mask}, other={b_other})"
        )
        if lhs_p.dtype == "f8e4m3":
            lines.append(f"{indent}    _{cid}_a = _bean_f8e4m3_u8_to_f32(_{cid}_a)")
        if rhs_p.dtype == "f8e4m3":
            lines.append(f"{indent}    _{cid}_b = _bean_f8e4m3_u8_to_f32(_{cid}_b)")
        a_dot_raw = f"_{cid}_a" if a_k_trailing else f"tl.trans(_{cid}_a)"
        b_dot_raw = f"tl.trans(_{cid}_b)" if b_k_trailing else f"_{cid}_b"
        if lhs_p.dtype == rhs_p.dtype and lhs_p.dtype in ("bf16", "f16"):
            lines.append(
                f"{indent}    _acc_{cid} = tl.dot({a_dot_raw}, {b_dot_raw}, acc=_acc_{cid}, out_dtype=tl.float32)"
            )
        else:
            lines.append(
                f"{indent}    _acc_{cid} = tl.dot(tl.cast({a_dot_raw}, tl.float32), "
                f"tl.cast({b_dot_raw}, tl.float32), acc=_acc_{cid}, "
                f"input_precision='ieee', out_dtype=tl.float32)"
            )

        if swapped:
            lines.append(f"{indent}_c_{cid} = tl.trans(_acc_{cid})")
            contract_map[cid] = f"_c_{cid}"
        else:
            contract_map[cid] = f"_acc_{cid}"

    # Emit epilogue statements over [BLOCK_M, BLOCK_N] tile (supporting recursive `IfStmt` predicates!)
    ep_var_map = _bcast_var_map_for_2d("[:, None]", "[None, :]")
    ep_mask_map: Dict[str, str] = {m_var: "mask_m[:, None]", n_var: "mask_n[None, :]"}
    for vn, (kind_h, _hn) in hoisted_map.items():
        if kind_h == "m":
            ep_mask_map[vn] = "mask_m[:, None]"
        elif kind_h == "n":
            ep_mask_map[vn] = "mask_n[None, :]"

    ep_em = _TritonExprEmitter(
        tp,
        ep_var_map,
        mask_map=ep_mask_map,
        default_mask="mask_mn",
        contract_map=contract_map,
        extra_lines=lines,
        indent=indent,
        warp_lut_mode="2d",
        warp_lut_block_shape=("BLOCK_M", "BLOCK_N"),
        active_mask_expr="mask_mn",
    )
    if_ctr = [0]

    def _emit_ep_stmts(stmts: Sequence[Stmt], active_pred: Optional[str], cur_ind: str = indent) -> None:
        prev_ind = ep_em.indent
        prev_act = ep_em.active_mask_expr
        ep_em.indent = cur_ind
        ep_em.active_mask_expr = "mask_mn" if active_pred is None else f"(mask_mn & ({active_pred}))"
        try:
            for st in stmts:
                if isinstance(st, LetStmt):
                    if id(st) in hoisted_ids:
                        continue
                    vc = ep_em.emit(st.rhs)
                    if_ctr[0] += 1
                    vname = f"_ep_{st.targets[0]}_{if_ctr[0]}"
                    lines.append(f"{cur_ind}{vname} = {vc}")
                    ep_em.var_map[st.targets[0]] = vname
                    used_m = ep_em._combined_mask_for_indices([st.rhs])
                    if used_m is not None:
                        ep_em.mask_map[st.targets[0]] = used_m
                elif isinstance(st, IfStmt):
                    if_ctr[0] += 1
                    cid_if = if_ctr[0]
                    cond_c = ep_em.emit(st.cond)
                    cname = f"_if_c_{cid_if}"
                    lines.append(f"{cur_ind}{cname} = ({cond_c})")
                    then_p = cname if active_pred is None else f"(({active_pred}) & ({cname}))"
                    saved_vm = dict(ep_em.var_map)
                    saved_mm = dict(ep_em.mask_map)
                    _emit_ep_stmts(st.then_body, then_p, cur_ind)
                    ep_em.var_map = saved_vm
                    ep_em.mask_map = saved_mm
                    if st.else_body:
                        else_p = f"(~({cname}))" if active_pred is None else f"(({active_pred}) & (~({cname})))"
                        saved_vm2 = dict(ep_em.var_map)
                        saved_mm2 = dict(ep_em.mask_map)
                        _emit_ep_stmts(st.else_body, else_p, cur_ind)
                        ep_em.var_map = saved_vm2
                        ep_em.mask_map = saved_mm2
                elif isinstance(st, WhileTileStmt):
                    if_ctr[0] += 1
                    wid = if_ctr[0]
                    wt_iter_var = getattr(st, "iter_var", None)
                    wt_carry_inits = list(getattr(st, "carry_inits", ()) or ())
                    wt_carry_updates = list(getattr(st, "carry_updates", ()) or ())
                    ones_v = f"_ep_wtones_{wid}"
                    lines.append(f"{cur_ind}{ones_v} = tl.full([BLOCK_M, BLOCK_N], True, tl.int1)")
                    carry_vars: List[Tuple[str, str]] = []
                    for cname, cinit in wt_carry_inits:
                        ic = ep_em.emit(cinit)
                        cv = f"_ep_wtc_{wid}_{cname}"
                        lines.append(f"{cur_ind}{cv} = tl.where({ones_v}, {ic}, {ic})")
                        ep_em.var_map[cname] = cv
                        carry_vars.append((cname, cv))
                    act_v = f"_ep_wtact_{wid}"
                    init_act = "mask_mn" if active_pred is None else f"(mask_mn & ({active_pred}))"
                    lines.append(f"{cur_ind}{act_v} = tl.where({ones_v}, {init_act}, {init_act})")
                    loop_v = f"_ep_wti_{wid}"
                    lines.append(f"{cur_ind}for {loop_v} in range(0, {int(st.max_iters)}):")
                    bind = cur_ind + "    "
                    saved_vm = dict(ep_em.var_map)
                    saved_mm = dict(ep_em.mask_map)
                    ep_em.indent = bind
                    ep_em.active_mask_expr = act_v
                    if wt_iter_var:
                        ep_em.var_map[wt_iter_var] = f"tl.cast({loop_v}, tl.int32)"
                    cc = ep_em.emit(st.cond)
                    lines.append(f"{bind}{act_v} = {act_v} & ({cc})")
                    _emit_ep_stmts(st.body, act_v, bind)
                    upd_map = dict(wt_carry_updates)
                    nxt_vars: List[Tuple[str, str]] = []
                    for cname, cv in carry_vars:
                        if cname in upd_map:
                            uc = ep_em.emit(upd_map[cname])
                            nv = f"_ep_wtnxt_{wid}_{cname}"
                            lines.append(f"{bind}{nv} = {uc}")
                            nxt_vars.append((cv, nv))
                    for cv, nv in nxt_vars:
                        lines.append(f"{bind}{cv} = tl.where({act_v}, tl.cast({nv}, {cv}.dtype), {cv})")
                    ep_em.var_map = saved_vm
                    ep_em.mask_map = saved_mm
                    ep_em.indent = cur_ind
                    ep_em.active_mask_expr = "mask_mn" if active_pred is None else f"(mask_mn & ({active_pred}))"
                elif isinstance(st, StoreStmt):
                    out_p = tp.output_map[st.target]
                    off = ep_em._emit_flat_offset(out_p.shape, st.indices)
                    vc = ep_em.emit(st.rhs)
                    if len(out_p.shape) >= 2 and _is_scalar_code(vc):
                        vc = f"(tl.cast({vc}, tl.float32) + tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32))"
                    sm = ep_em._combined_mask_for_indices(st.indices) or "mask_mn"
                    if len(out_p.shape) >= 2 and sm != "mask_mn":
                        sm = f"(mask_mn & ({sm}))"
                    if active_pred is not None:
                        sm = f"(({sm}) & ({active_pred}))"
                    sv = _emit_triton_store_val(vc, out_p)
                    if st.is_atomic:
                        lines.append(f"{cur_ind}tl.atomic_add({st.target}_ptr + ({off}), {sv}, mask=({sm}))")
                    else:
                        lines.append(f"{cur_ind}tl.store({st.target}_ptr + ({off}), {sv}, mask=({sm}))")
                else:
                    raise BeanCompileError(f"Triton GEMM epilogue unsupported stmt {type(st).__name__}")
        finally:
            ep_em.indent = prev_ind
            ep_em.active_mask_expr = prev_act

    _emit_ep_stmts(cls.body_stmts, None)


def _ragged_is_local_offset_form(cls: _AstClassification, tok_var: str) -> bool:
    """Return True if the ragged `IfStmt` uses local offset form `lm < stop - start`."""
    def _scan_cond(e: Expr) -> bool:
        if isinstance(e, BinOp):
            if e.op == "&&":
                return _scan_cond(e.lhs) or _scan_cond(e.rhs)
            if e.op == "<" and isinstance(e.lhs, VarRef) and e.lhs.name == tok_var:
                if isinstance(e.rhs, BinOp) and e.rhs.op == "-":
                    return True
        return False

    def _scan_stmts(stmts: Sequence[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, IfStmt):
                if _scan_cond(st.cond) or _scan_stmts(st.then_body) or _scan_stmts(st.else_body):
                    return True
            elif isinstance(st, ParStmt):
                if _scan_stmts(st.body):
                    return True
        return False

    return _scan_stmts(cls.body_stmts)


def _emit_triton_ragged_gemm(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    """Emit a P1-5 Ragged / `varlen` CSR segment contraction kernel via dynamic CTA-to-(e, tile_m) resolver."""
    assert cls.ragged is not None
    rag = cls.ragged
    zero_outs = _collect_zero_init_output_names(tp, cls)
    batch_pars = cls.outer_pars[:-3]
    seg_par, tok_par, n_par = cls.outer_pars[-3], cls.outer_pars[-2], cls.outer_pars[-1]
    off_param = tp.input_map[rag.offsets_buf]
    off_len_dim = off_param.shape[0]
    is_local_form = _ragged_is_local_offset_form(cls, tok_par.var)

    k_params, l_args = _emit_kernel_param_list(tp, ["BLOCK_M", "BLOCK_N", "BLOCK_K"])

    lines: List[str] = [
        f'"""Experimental Triton kernel generated by Bean (Class: P1-5 Ragged CSR Segment GEMM via tl.dot)."""',
        "import torch",
        "import triton",
        "import triton.language as tl",
        "_libdev = tl.extra.cuda.libdevice",
        "",
        "",
    ]
    if _program_uses_f8e4m3(tp):
        lines.extend(_TRITON_FP8_HELPERS)
    if _program_uses_bitops(tp):
        lines.extend(_TRITON_BITOP_HELPERS)
    lines.extend([
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    pid_tile = tl.program_id(0)",
        "    pid_n = tl.program_id(1)",
        "    pid_b = tl.cast(tl.program_id(2), tl.int64)",
    ])

    base_var_map: Dict[str, str] = {}
    if batch_pars:
        lines.append("    _brem = pid_b")
        for bi in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[bi]
            if bi == 0:
                lines.append(f"    {bp.var} = tl.cast(_brem, tl.int32)")
            else:
                lines.append(f"    {bp.var} = tl.cast(_brem % tl.cast({bp.bound}, tl.int64), tl.int32)")
                lines.append(f"    _brem = _brem // tl.cast({bp.bound}, tl.int64)")
            base_var_map[bp.var] = bp.var

    # Dynamic CTA-to-(segment_e, local_tile_m) prefix-tile resolver over offsets[0..E],
    # skipping empty/unsorted segments cleanly and clamping start/stop to [0, TotalTokens].
    lines.extend([
        f"    _off_len = tl.cast({off_len_dim}, tl.int32)",
        f"    _tot_toks = tl.cast({rag.total_tokens}, tl.int32)",
        "    _found = tl.cast(0, tl.int32)",
        "    _seg_e = tl.cast(0, tl.int32)",
        "    _seg_start = tl.cast(0, tl.int32)",
        "    _seg_stop = tl.cast(0, tl.int32)",
        "    _tile_in_seg = tl.cast(0, tl.int32)",
        "    _tile_acc = tl.cast(0, tl.int32)",
        f"    for _e_i in range(0, {rag.num_segments}):",
        "        _idx0 = tl.minimum(tl.maximum(_e_i, 0), _off_len - 1)",
        "        _idx1 = tl.minimum(tl.maximum(_e_i + 1, 0), _off_len - 1)",
        f"        _raw_s = tl.cast(tl.load({rag.offsets_buf}_ptr + tl.cast(_idx0, tl.int64)), tl.int32)",
        f"        _raw_e = tl.cast(tl.load({rag.offsets_buf}_ptr + tl.cast(_idx1, tl.int64)), tl.int32)",
        "        _cs = tl.minimum(tl.maximum(_raw_s, 0), _tot_toks)",
        "        _ce = tl.minimum(tl.maximum(_raw_e, 0), _tot_toks)",
        "        _slen = tl.maximum(_ce - _cs, 0)",
        "        _ntiles = (_slen + BLOCK_M - 1) // BLOCK_M",
        "        _is_hit = (_found == 0) & (_slen > 0) & (pid_tile >= _tile_acc) & (pid_tile < _tile_acc + _ntiles)",
        "        _seg_e = tl.where(_is_hit, _e_i, _seg_e)",
        "        _seg_start = tl.where(_is_hit, _cs, _seg_start)",
        "        _seg_stop = tl.where(_is_hit, _ce, _seg_stop)",
        "        _tile_in_seg = tl.where(_is_hit, pid_tile - _tile_acc, _tile_in_seg)",
        "        _found = tl.where(_is_hit, tl.cast(1, tl.int32), _found)",
        "        _tile_acc = _tile_acc + _ntiles",
        "    if _found != 0:",
        f"        {seg_par.var} = _seg_e",
        "        _local_m = _tile_in_seg * BLOCK_M + tl.arange(0, BLOCK_M)",
    ])
    base_var_map[seg_par.var] = seg_par.var

    if is_local_form:
        lines.extend([
            "        offs_m = _local_m",
            "        mask_m = _local_m < (_seg_stop - _seg_start)",
        ])
    else:
        lines.extend([
            "        _raw_tok = _seg_start + _local_m",
            "        mask_m = (_raw_tok < _seg_stop) & (_raw_tok >= 0) & (_raw_tok < _tot_toks)",
            "        offs_m = tl.minimum(tl.maximum(_raw_tok, 0), _tot_toks - 1)",
        ])

    lines.extend([
        "        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)",
        f"        mask_n = offs_n < {n_par.bound}",
        "        mask_mn = mask_m[:, None] & mask_n[None, :]",
    ])

    _emit_gemm_core_body(tp, cls, tok_par, n_par, base_var_map, lines, "        ")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, zero_outs))
    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    bm = max(16, int(sched.block_m))
    bn = max(16, int(sched.block_n))
    bk = max(16, int(sched.block_k))
    lines.append(f"    _batch = {host_batch}")
    lines.append(
        f"    if _batch > 0 and {rag.total_tokens} > 0 and {rag.num_segments} > 0 and {n_par.bound} > 0:"
    )
    lines.append(
        f"        _grid = (triton.cdiv({rag.total_tokens}, {bm}) + {rag.num_segments}, "
        f"triton.cdiv({n_par.bound}, {bn}), _batch)"
    )
    lines.append(
        f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
        f"BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_K={bk}, "
        f"num_warps={int(sched.num_warps)}, num_stages={int(sched.num_stages)})"
    )
    lines.extend(_emit_launcher_return(tp))
    return "\n".join(lines)


def _emit_triton_gemm(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    if cls.ragged is not None:
        return _emit_triton_ragged_gemm(tp, cls, kernel_name, sched)

    zero_outs = _collect_zero_init_output_names(tp, cls)
    batch_pars = cls.outer_pars[:-2]
    par_m, par_n = cls.outer_pars[-2], cls.outer_pars[-1]
    k_params, l_args = _emit_kernel_param_list(tp, ["BLOCK_M", "BLOCK_N", "BLOCK_K"])

    lines: List[str] = [
        f'"""Experimental Triton kernel generated by Bean (Class: 2D GEMM & Linear+Epilogue via tl.dot)."""',
        "import torch",
        "import triton",
        "import triton.language as tl",
        "_libdev = tl.extra.cuda.libdevice",
        "",
        "",
    ]
    if _program_uses_f8e4m3(tp):
        lines.extend(_TRITON_FP8_HELPERS)
    if _program_uses_bitops(tp):
        lines.extend(_TRITON_BITOP_HELPERS)
    lines.extend([
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    pid_m = tl.program_id(0)",
        "    pid_n = tl.program_id(1)",
        "    pid_b = tl.cast(tl.program_id(2), tl.int64)",
    ])

    base_var_map: Dict[str, str] = {}
    if batch_pars:
        lines.append("    _brem = pid_b")
        for bi in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[bi]
            if bi == 0:
                lines.append(f"    {bp.var} = tl.cast(_brem, tl.int32)")
            else:
                lines.append(f"    {bp.var} = tl.cast(_brem % tl.cast({bp.bound}, tl.int64), tl.int32)")
                lines.append(f"    _brem = _brem // tl.cast({bp.bound}, tl.int64)")
            base_var_map[bp.var] = bp.var

    lines.extend([
        "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)",
        "    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)",
        f"    mask_m = offs_m < {par_m.bound}",
        f"    mask_n = offs_n < {par_n.bound}",
        "    mask_mn = mask_m[:, None] & mask_n[None, :]",
    ])

    _emit_gemm_core_body(tp, cls, par_m, par_n, base_var_map, lines, "    ")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, zero_outs))
    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    bm = max(16, int(sched.block_m))
    bn = max(16, int(sched.block_n))
    bk = max(16, int(sched.block_k))
    lines.append(f"    _batch = {host_batch}")
    lines.append(f"    if _batch > 0 and {par_m.bound} > 0 and {par_n.bound} > 0:")
    lines.append(f"        _grid = (triton.cdiv({par_m.bound}, {bm}), triton.cdiv({par_n.bound}, {bn}), _batch)")
    lines.append(
        f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
        f"BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_K={bk}, "
        f"num_warps={int(sched.num_warps)}, num_stages={int(sched.num_stages)})"
    )
    lines.extend(_emit_launcher_return(tp))
    return "\n".join(lines)


# ============================================================================
# 8. Class 5: Generic Two-Phase FlashAttention (`OnlineSoftmax(D)` + `tl.dot`)
# ============================================================================

def _is_neg_inf_sentinel(e: Expr) -> bool:
    if isinstance(e, NumLit):
        return float(e.value) <= -1e9
    if isinstance(e, UnaryOp) and e.op == "-" and isinstance(e.arg, NumLit):
        return float(e.arg.value) >= 1e9
    return False


def _extract_runtime_full_or_guard(cond: Optional[Expr], q_var: str, kv_var: str) -> Optional[Expr]:
    """Extract a top-level `||` branch independent of `q_var` and `kv_var` (e.g., `causal == 0`)."""
    if cond is None:
        return None
    if isinstance(cond, BinOp) and cond.op == "||":
        for branch in (cond.lhs, cond.rhs):
            fvs = _collect_free_vars(branch)
            if q_var not in fvs and kv_var not in fvs:
                return branch
        return _extract_runtime_full_or_guard(cond.lhs, q_var, kv_var) or _extract_runtime_full_or_guard(cond.rhs, q_var, kv_var)
    return None


def _expand_fold_lets_expr(e: Expr, env: Dict[str, Expr], depth: int = 0) -> Expr:
    if depth > 8:
        return e
    if isinstance(e, VarRef) and e.name in env:
        return _expand_fold_lets_expr(env[e.name], env, depth + 1)
    if isinstance(e, BinOp):
        return BinOp(e.op, _expand_fold_lets_expr(e.lhs, env, depth + 1), _expand_fold_lets_expr(e.rhs, env, depth + 1))
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _expand_fold_lets_expr(e.arg, env, depth + 1))
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _expand_fold_lets_expr(e.expr, env, depth + 1), e.bound_dim)
    if isinstance(e, IndexExpr):
        return IndexExpr(e.tensor, [None if ix is None else _expand_fold_lets_expr(ix, env, depth + 1) for ix in e.indices])
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _expand_fold_lets_expr(e.cond, env, depth + 1),
            _expand_fold_lets_expr(e.true_val, env, depth + 1),
            _expand_fold_lets_expr(e.false_val, env, depth + 1),
        )
    return e


def _find_index_exprs_for_tensor(e: Optional[Expr], tensor_name: str) -> List[IndexExpr]:
    out: List[IndexExpr] = []
    if e is None:
        return out
    if isinstance(e, IndexExpr):
        if e.tensor == tensor_name:
            out.append(e)
        for ix in e.indices:
            if ix is not None:
                out.extend(_find_index_exprs_for_tensor(ix, tensor_name))
    elif isinstance(e, BinOp):
        out.extend(_find_index_exprs_for_tensor(e.lhs, tensor_name))
        out.extend(_find_index_exprs_for_tensor(e.rhs, tensor_name))
    elif isinstance(e, UnaryOp):
        out.extend(_find_index_exprs_for_tensor(e.arg, tensor_name))
    elif isinstance(e, SafeIdxExpr):
        out.extend(_find_index_exprs_for_tensor(e.expr, tensor_name))
    elif isinstance(e, MaskExpr):
        out.extend(_find_index_exprs_for_tensor(e.cond, tensor_name))
        out.extend(_find_index_exprs_for_tensor(e.true_val, tensor_name))
        out.extend(_find_index_exprs_for_tensor(e.false_val, tensor_name))
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            out.extend(_find_index_exprs_for_tensor(el, tensor_name))
    return out


def _emit_triton_attention(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    zero_outs = _collect_zero_init_output_names(tp, cls)
    batch_pars = cls.outer_pars[:-1]
    par_q = cls.outer_pars[-1]
    bm = cls.block_mask

    # Locate the OnlineSoftmax(D) fold
    attn_let, attn_fold, attn_monoid = next(
        (lst, fld, mi) for (lst, fld, mi) in cls.folds if "OnlineSoftmax" in mi.components
    )
    assert attn_monoid.vec_dim is not None
    d_dim = attn_monoid.vec_dim
    m_var, l_var, ovec_var = attn_let.targets[0], attn_let.targets[1], attn_let.targets[2]

    # Unwrap any outer `mask(cond, (lift_lse(score), V[..., :]), absent)` before unpacking the tuple!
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
        raise BeanCompileError("Triton attention emitter requires OnlineSoftmax tuple `(lift_lse(score), V[..., :])`")
    score_res_e, v_res_raw = fold_res_unwrapped.elems[0], fold_res_unwrapped.elems[1]
    v_act_cond, v_res_e = _unwrap_absent_in_fold(v_res_raw, absent_lets)
    if not isinstance(v_res_e, IndexExpr) or v_res_e.indices[-1] is not None:
        raise BeanCompileError("Triton attention emitter requires V slice `V[..., :]` in OnlineSoftmax tuple")
    v_param = tp.input_map[v_res_e.tensor]

    score_act_cond, score_inner = _unwrap_absent_in_fold(score_res_e, absent_lets)
    act_cond = whole_act_cond
    for extra_c in (score_act_cond, v_act_cond):
        if extra_c is not None:
            act_cond = extra_c if act_cond is None else BinOp("&&", act_cond, extra_c)

    # Detect finite -1e30 sentinel MaskExpr inside fold lets (e.g. `let s_m = mask(cond, s, -1e30)`)
    sentinel_cond: Optional[Expr] = None
    sentinel_let_unmasked: Dict[str, Expr] = {}
    for bst in attn_fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and isinstance(bst.rhs, MaskExpr):
            if _is_neg_inf_sentinel(bst.rhs.false_val):
                sentinel_cond = bst.rhs.cond
                sentinel_let_unmasked[bst.targets[0]] = bst.rhs.true_val

    eff_cond_for_analysis = act_cond if act_cond is not None else sentinel_cond
    eff_cond_expanded = (
        _expand_fold_lets_expr(eff_cond_for_analysis, fold_let_env)
        if eff_cond_for_analysis is not None
        else None
    )
    rt_full_guard = _extract_runtime_full_or_guard(eff_cond_expanded, par_q.var, attn_fold.var)

    # Primary QK^T contract inside the fold
    qk_contract = find_contracts_in_expr(attn_fold)[0]
    cinfo = tp.contracts[qk_contract.node_id]
    q_param = tp.input_map[cinfo.lhs_tensor]
    k_param = tp.input_map[cinfo.rhs_tensor]
    qk_d_dim = cinfo.k_dim

    # Determine effective BLOCK_M / BLOCK_N (pinning to block_mask tile dims when exact power-of-2 >= 16)
    bm_tile = max(16, int(sched.block_m))
    bn_tile = max(16, int(sched.block_n))
    exact_bm_2d = False
    if bm is not None and bm.mask_kind == "block_mask_2d" and bm.block_mask_buf is not None:
        q_t = int(bm.block_mask_q_tile)
        kv_t = int(bm.block_mask_kv_tile)
        if q_t >= 16 and (q_t & (q_t - 1)) == 0 and kv_t >= 16 and (kv_t & (kv_t - 1)) == 0:
            bm_tile = q_t
            bn_tile = kv_t
            exact_bm_2d = True

    k_params, l_args = _emit_kernel_param_list(tp, ["BLOCK_M", "BLOCK_N", "BLOCK_D", "BLOCK_DV"])

    lines: List[str] = [
        f'"""Experimental Triton kernel generated by Bean (Class: Two-Phase FlashAttention OnlineSoftmax via tl.dot)."""',
        "import torch",
        "import triton",
        "import triton.language as tl",
        "_libdev = tl.extra.cuda.libdevice",
        "",
        "",
    ]
    if _program_uses_f8e4m3(tp):
        lines.extend(_TRITON_FP8_HELPERS)
    if _program_uses_bitops(tp):
        lines.extend(_TRITON_BITOP_HELPERS)
    lines.extend([
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    pid_m = tl.program_id(0)",
        "    pid_b = tl.cast(tl.program_id(1), tl.int64)",
    ])

    pre_var_map: Dict[str, str] = {}
    if batch_pars:
        lines.append("    _brem = pid_b")
        for bi in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[bi]
            if bi == 0:
                lines.append(f"    {bp.var} = tl.cast(_brem, tl.int32)")
            else:
                lines.append(f"    {bp.var} = tl.cast(_brem % tl.cast({bp.bound}, tl.int64), tl.int32)")
                lines.append(f"    _brem = _brem // tl.cast({bp.bound}, tl.int64)")
            pre_var_map[bp.var] = bp.var

    lines.extend([
        "    _q_start = pid_m * BLOCK_M",
        f"    _q_end = tl.minimum(_q_start + BLOCK_M - 1, {par_q.bound} - 1)",
        "    offs_m = _q_start + tl.arange(0, BLOCK_M)",
        f"    mask_m = offs_m < {par_q.bound}",
        "    offs_dk = tl.arange(0, BLOCK_D)",
        f"    mask_dk = offs_dk < {qk_d_dim}",
        "    offs_dv = tl.arange(0, BLOCK_DV)",
        f"    mask_dv = offs_dv < {d_dim}",
    ])
    pre_var_map[par_q.var] = "offs_m"

    # Emit any pre-fold let statements (e.g. kv_h, hs, qb, lo, hi)
    pre_em = _TritonExprEmitter(
        tp,
        pre_var_map,
        mask_map={par_q.var: "mask_m"},
        extra_lines=lines,
        indent="    ",
    )
    pre_q_vars: Set[str] = {par_q.var}
    for st in cls.body_stmts[:fold_stmt_idx]:
        if isinstance(st, LetStmt):
            vc = pre_em.emit(st.rhs)
            lines.append(f"    {st.targets[0]} = {vc}")
            pre_em.var_map[st.targets[0]] = st.targets[0]
            if bool(_collect_free_vars(st.rhs) & pre_q_vars):
                pre_q_vars.add(st.targets[0])
                pre_em.mask_map[st.targets[0]] = "mask_m"
        else:
            raise BeanCompileError(f"Triton attention pre-fold unsupported stmt {type(st).__name__}")

    # Load Q tile [BLOCK_M, BLOCK_D]
    q_var_map = {
        k_v: (f"({v_v})[:, None]" if k_v in pre_q_vars else v_v)
        for k_v, v_v in pre_em.var_map.items()
    }
    q_em = _TritonExprEmitter(
        tp,
        q_var_map,
        mask_map={k_v: "mask_m[:, None]" for k_v in pre_q_vars},
        extra_lines=lines,
        indent="    ",
    )
    q_idxs = [q_em.emit(ix) for ix in cinfo.lhs_prefix_exprs] + ["offs_dk[None, :]"]
    q_off = _triton_flat_offset(q_param.shape, q_idxs)
    q_other = "0" if q_param.dtype == "f8e4m3" else "0.0"
    lines.append(
        f"    _q_tile = tl.load({q_param.name}_ptr + ({q_off}), "
        f"mask=(mask_m[:, None] & mask_dk[None, :]), other={q_other})"
    )
    if q_param.dtype == "f8e4m3":
        lines.append("    _q_tile = _bean_f8e4m3_u8_to_f32(_q_tile)")

    # Online softmax accumulators
    lines.extend([
        f"    {m_var} = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)",
        f"    {l_var} = tl.zeros([BLOCK_M], dtype=tl.float32)",
        f"    {ovec_var} = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)",
    ])

    # Helper to emit ONE KV-block update step (either Phase 1 mask-free OR Phase 2 masked)
    def _emit_kv_step(step_ind: str, apply_mask: bool) -> None:
        lines.append(f"{step_ind}offs_n = _kv0 + tl.arange(0, BLOCK_N)")
        if apply_mask:
            lines.append(f"{step_ind}mask_n = offs_n < {attn_fold.bound}")
        k_em = _TritonExprEmitter(
            tp,
            {**pre_em.var_map, attn_fold.var: "offs_n[:, None]"},
            mask_map={attn_fold.var: "mask_n[:, None]"} if apply_mask else {},
            extra_lines=lines,
            indent=step_ind,
        )
        k_idxs = [k_em.emit(ix) for ix in cinfo.rhs_prefix_exprs] + ["offs_dk[None, :]"]
        k_off = _triton_flat_offset(k_param.shape, k_idxs)
        k_other = "0" if k_param.dtype == "f8e4m3" else "0.0"
        k_mask_s = "(mask_n[:, None] & mask_dk[None, :])" if apply_mask else "mask_dk[None, :]"
        lines.append(
            f"{step_ind}_k_tile = tl.load({k_param.name}_ptr + ({k_off}), mask={k_mask_s}, other={k_other})"
        )
        if k_param.dtype == "f8e4m3":
            lines.append(f"{step_ind}_k_tile = _bean_f8e4m3_u8_to_f32(_k_tile)")

        if q_param.dtype == k_param.dtype and q_param.dtype in ("bf16", "f16"):
            lines.append(f"{step_ind}_qk = tl.dot(_q_tile, tl.trans(_k_tile), out_dtype=tl.float32)")
        else:
            lines.append(
                f"{step_ind}_qk = tl.dot(tl.cast(_q_tile, tl.float32), "
                f"tl.trans(tl.cast(_k_tile, tl.float32)), input_precision='ieee', out_dtype=tl.float32)"
            )

        fold_var_map = {
            k_v: (f"({v_v})[:, None]" if k_v in pre_q_vars else v_v)
            for k_v, v_v in pre_em.var_map.items()
        }
        fold_var_map[attn_fold.var] = "offs_n[None, :]"
        f_mask_map = {k_v: "mask_m[:, None]" for k_v in pre_q_vars}
        if apply_mask:
            f_mask_map[attn_fold.var] = "mask_n[None, :]"
        fold_em = _TritonExprEmitter(
            tp,
            fold_var_map,
            mask_map=f_mask_map,
            default_mask="(mask_m[:, None] & mask_n[None, :])" if apply_mask else "mask_m[:, None]",
            contract_map={qk_contract.node_id: "_qk"},
            extra_lines=lines,
            indent=step_ind,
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
                lines.append(f"{step_ind}_f_{bst.targets[0]} = {vc}")
                fold_em.var_map[bst.targets[0]] = f"_f_{bst.targets[0]}"

        score_code = fold_em.emit(score_inner)
        if apply_mask:
            if act_cond is not None:
                act_c = fold_em.emit(act_cond)
                valid_mn = f"(mask_n[None, :] & ({act_c}))"
            else:
                valid_mn = "mask_n[None, :]"
            lines.extend([
                f"{step_ind}_s_valid = {valid_mn}",
                f"{step_ind}_s_tile = tl.where(_s_valid, tl.cast({score_code}, tl.float32), -float('inf'))",
                f"{step_ind}_m_ij = tl.max(_s_tile, axis=1)",
                f"{step_ind}_m_new = tl.maximum({m_var}, _m_ij)",
                f"{step_ind}_m_safe = tl.where(_m_new == -float('inf'), 0.0, _m_new)",
                f"{step_ind}_alpha = tl.where({m_var} == -float('inf'), 0.0, tl.exp({m_var} - _m_safe))",
                f"{step_ind}_p = tl.where(_s_valid, tl.exp(_s_tile - _m_safe[:, None]), 0.0)",
                f"{step_ind}{l_var} = {l_var} * _alpha + tl.sum(_p, axis=1)",
                f"{step_ind}{ovec_var} = {ovec_var} * _alpha[:, None]",
            ])
        else:
            lines.extend([
                f"{step_ind}_s_tile = tl.cast({score_code}, tl.float32)",
                f"{step_ind}_m_ij = tl.max(_s_tile, axis=1)",
                f"{step_ind}_m_new = tl.maximum({m_var}, _m_ij)",
                f"{step_ind}_m_safe = tl.where(_m_new == -float('inf'), 0.0, _m_new)",
                f"{step_ind}_alpha = tl.where({m_var} == -float('inf'), 0.0, tl.exp({m_var} - _m_safe))",
                f"{step_ind}_p = tl.exp(_s_tile - _m_safe[:, None])",
                f"{step_ind}{l_var} = {l_var} * _alpha + tl.sum(_p, axis=1)",
                f"{step_ind}{ovec_var} = {ovec_var} * _alpha[:, None]",
            ])

        v_em = _TritonExprEmitter(
            tp,
            {**pre_em.var_map, attn_fold.var: "offs_n[:, None]"},
            mask_map={attn_fold.var: "mask_n[:, None]"} if apply_mask else {},
            extra_lines=lines,
            indent=step_ind,
        )
        v_idxs = [v_em.emit(ix) for ix in v_res_e.indices[:-1] if ix is not None] + ["offs_dv[None, :]"]
        v_off = _triton_flat_offset(v_param.shape, v_idxs)
        v_other = "0" if v_param.dtype == "f8e4m3" else "0.0"
        v_mask_s = "(mask_n[:, None] & mask_dv[None, :])" if apply_mask else "mask_dv[None, :]"
        lines.append(
            f"{step_ind}_v_tile = tl.load({v_param.name}_ptr + ({v_off}), mask={v_mask_s}, other={v_other})"
        )
        if v_param.dtype == "f8e4m3":
            lines.append(f"{step_ind}_v_tile = _bean_f8e4m3_u8_to_f32(_v_tile)")
        if v_param.dtype in ("bf16", "f16"):
            v_tl_dt = _BEAN_TO_TL_STR[v_param.dtype]
            lines.append(
                f"{step_ind}{ovec_var} = tl.dot(tl.cast(_p, {v_tl_dt}), _v_tile, acc={ovec_var}, out_dtype=tl.float32)"
            )
        else:
            lines.append(
                f"{step_ind}{ovec_var} = tl.dot(_p, tl.cast(_v_tile, tl.float32), acc={ovec_var}, "
                f"input_precision='ieee', out_dtype=tl.float32)"
            )
        lines.append(f"{step_ind}{m_var} = _m_new")

    # Optional runtime-full OR guard (e.g. `causal == 0 || kv <= q`)
    if rt_full_guard is not None:
        rt_em = _TritonExprEmitter(tp, pre_em.var_map, extra_lines=lines, indent="    ")
        rt_code = rt_em.emit(rt_full_guard)
        lines.append(f"    _rt_full = ({rt_code})")

    # Optional per-Q-block / per-token (kv_min, kv_max) bounds tightening
    has_kv_bounds = False
    if bm is not None and (bm.kv_min_buf is not None or bm.kv_max_buf is not None) and eff_cond_expanded is not None:
        lines.append("    _kb_lo = tl.cast(0, tl.int32)")
        lines.append(f"    _kb_hi = tl.cast({attn_fold.bound}, tl.int32)")
        lines.append("    _kb_full_lo = tl.cast(0, tl.int32)")
        lines.append(f"    _kb_full_hi = tl.cast({attn_fold.bound}, tl.int32)")
        if bm.kv_min_buf is not None:
            kmin_exprs = _find_index_exprs_for_tensor(eff_cond_expanded, bm.kv_min_buf)
            if kmin_exprs:
                kmin_c = pre_em.emit(kmin_exprs[0])
                lines.append(f"    _kmin_vec = tl.cast({kmin_c}, tl.int32) + tl.zeros([BLOCK_M], dtype=tl.int32)")
                lines.append(f"    _kb_lo = tl.minimum(tl.maximum(tl.min(tl.where(mask_m, _kmin_vec, {attn_fold.bound}), axis=0), 0), {attn_fold.bound})")
                lines.append(f"    _kb_full_lo = tl.minimum(tl.maximum(tl.max(tl.where(mask_m, _kmin_vec, 0), axis=0), 0), {attn_fold.bound})")
                has_kv_bounds = True
        if bm.kv_max_buf is not None:
            kmax_exprs = _find_index_exprs_for_tensor(eff_cond_expanded, bm.kv_max_buf)
            if kmax_exprs:
                kmax_c = pre_em.emit(kmax_exprs[0])
                lines.append(f"    _kmax_vec = tl.cast({kmax_c}, tl.int32) + tl.zeros([BLOCK_M], dtype=tl.int32)")
                lines.append(f"    _kb_hi = tl.minimum(tl.maximum(tl.max(tl.where(mask_m, _kmax_vec, 0), axis=0), 0), {attn_fold.bound})")
                lines.append(f"    _kb_full_hi = tl.minimum(tl.maximum(tl.min(tl.where(mask_m, _kmax_vec, {attn_fold.bound}), axis=0), 0), {attn_fold.bound})")
                has_kv_bounds = True

    mkind = bm.mask_kind if bm is not None else "none"
    causal_off_s = bm.causal_offset_expr if bm is not None else "0"

    # P1-6 Two-phase KV loop dispatch driven by `BlockMaskScheduleDescriptor`
    if mkind == "block_mask_2d" and exact_bm_2d and bm is not None and bm.block_mask_buf is not None and eff_cond_expanded is not None:
        bm_exprs = _find_index_exprs_for_tensor(eff_cond_expanded, bm.block_mask_buf)
        if bm_exprs:
            bm_em = _TritonExprEmitter(
                tp,
                {**pre_em.var_map, par_q.var: "_q_start", attn_fold.var: "_kv0"},
                extra_lines=lines,
                indent="        ",
            )
            lo_expr = "((_kb_lo // BLOCK_N) * BLOCK_N)" if has_kv_bounds else "0"
            hi_expr = "_kb_hi" if has_kv_bounds else attn_fold.bound
            if bm.causal and rt_full_guard is None:
                hi_expr = f"tl.minimum({hi_expr}, tl.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound}))"
            lines.append(f"    _bm_lo = {lo_expr}")
            lines.append(f"    _bm_hi = tl.maximum({hi_expr}, _bm_lo)")
            lines.append("    for _kv0 in range(_bm_lo, _bm_hi, BLOCK_N):")
            bm_code = bm_em.emit(bm_exprs[0])
            lines.append(f"        _bm_val = tl.cast({bm_code}, tl.int32)")
            lines.append("        if _bm_val != 0:")
            full_cond = f"(_bm_val == 2) & (_kv0 + BLOCK_N <= {attn_fold.bound})"
            if bm.causal:
                c_ok = f"(_kv0 + BLOCK_N - 1 <= _q_start + ({causal_off_s}))"
                full_cond += f" & ({'_rt_full | ' if rt_full_guard is not None else ''}{c_ok})"
            if has_kv_bounds:
                full_cond += " & (_kv0 >= _kb_full_lo) & (_kv0 + BLOCK_N <= _kb_full_hi)"
            if bm.doc_id_buf is None and bm.window_expr == "0":
                lines.append(f"            if {full_cond}:")
                _emit_kv_step("                ", apply_mask=False)
                lines.append("            else:")
                _emit_kv_step("                ", apply_mask=True)
            else:
                _emit_kv_step("            ", apply_mask=True)
        else:
            lines.append(f"    for _kv0 in range(0, {attn_fold.bound}, BLOCK_N):")
            _emit_kv_step("        ", apply_mask=True)

    elif mkind == "doc_id" and bm is not None and bm.doc_id_buf is not None and eff_cond_expanded is not None:
        doc_exprs = _find_index_exprs_for_tensor(eff_cond_expanded, bm.doc_id_buf)
        q_doc_e = next((de for de in doc_exprs if par_q.var in _collect_free_vars(de)), None)
        k_doc_e = next((de for de in doc_exprs if attn_fold.var in _collect_free_vars(de)), None)
        if q_doc_e is not None and k_doc_e is not None:
            qd_c = pre_em.emit(q_doc_e)
            lines.append(f"    _q_doc = tl.cast({qd_c}, tl.int32) + tl.zeros([BLOCK_M], dtype=tl.int32)")
            lines.append("    _q_doc_min = tl.min(tl.where(mask_m, _q_doc, 2147483647), axis=0)")
            lines.append("    _q_doc_max = tl.max(tl.where(mask_m, _q_doc, -2147483648), axis=0)")
            lo_s = "((_kb_lo // BLOCK_N) * BLOCK_N)" if has_kv_bounds else "0"
            hi_s = "_kb_hi" if has_kv_bounds else attn_fold.bound
            if bm.causal:
                if rt_full_guard is not None:
                    hi_s = f"tl.where(_rt_full, {hi_s}, tl.minimum({hi_s}, tl.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound})))"
                else:
                    hi_s = f"tl.minimum({hi_s}, tl.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound}))"
            lines.append(f"    _doc_lo = {lo_s}")
            lines.append(f"    _doc_hi = tl.maximum({hi_s}, _doc_lo)")
            lines.append("    for _kv0 in range(_doc_lo, _doc_hi, BLOCK_N):")
            lines.append("        _doc_offs_n = _kv0 + tl.arange(0, BLOCK_N)")
            lines.append(f"        _doc_mask_n = _doc_offs_n < {attn_fold.bound}")
            kd_em = _TritonExprEmitter(
                tp,
                {**pre_em.var_map, attn_fold.var: "_doc_offs_n"},
                mask_map={attn_fold.var: "_doc_mask_n"},
                default_mask="_doc_mask_n",
                extra_lines=lines,
                indent="        ",
            )
            kd_c = kd_em.emit(k_doc_e)
            lines.append(f"        _k_doc = tl.cast({kd_c}, tl.int32) + tl.zeros([BLOCK_N], dtype=tl.int32)")
            lines.append("        _k_doc_min = tl.min(tl.where(_doc_mask_n, _k_doc, 2147483647), axis=0)")
            lines.append("        _k_doc_max = tl.max(tl.where(_doc_mask_n, _k_doc, -2147483648), axis=0)")
            lines.append("        if (_k_doc_max >= _q_doc_min) & (_k_doc_min <= _q_doc_max):")
            full_doc = f"(_q_doc_min == _q_doc_max) & (_k_doc_min == _k_doc_max) & (_q_doc_min == _k_doc_min) & (_kv0 + BLOCK_N <= {attn_fold.bound})"
            if bm.causal:
                c_ok = f"(_kv0 + BLOCK_N - 1 <= _q_start + ({causal_off_s}))"
                full_doc += f" & ({'_rt_full | ' if rt_full_guard is not None else ''}{c_ok})"
            if has_kv_bounds:
                full_doc += " & (_kv0 >= _kb_full_lo) & (_kv0 + BLOCK_N <= _kb_full_hi)"
            if bm.window_expr == "0":
                lines.append(f"            if {full_doc}:")
                _emit_kv_step("                ", apply_mask=False)
                lines.append("            else:")
                _emit_kv_step("                ", apply_mask=True)
            else:
                _emit_kv_step("            ", apply_mask=True)
        else:
            lines.append(f"    for _kv0 in range(0, {attn_fold.bound}, BLOCK_N):")
            _emit_kv_step("        ", apply_mask=True)

    elif mkind == "sink_window" and bm is not None and rt_full_guard is None:
        win_s = bm.window_expr
        sink_s = bm.sink_expr
        lines.extend([
            f"    _sink_hi = tl.minimum(tl.maximum(tl.cast({sink_s}, tl.int32), 0), {attn_fold.bound})",
            "    _sink_full_end = (_sink_hi // BLOCK_N) * BLOCK_N",
            "    _sink_blk_end = ((_sink_hi + BLOCK_N - 1) // BLOCK_N) * BLOCK_N",
            f"    _win_lo = tl.maximum((tl.maximum(_q_start - ({win_s}), 0) // BLOCK_N) * BLOCK_N, _sink_blk_end)",
            f"    _win_hi = tl.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound})" if bm.causal else f"    _win_hi = tl.cast({attn_fold.bound}, tl.int32)",
            "    _win_hi_blk = tl.maximum(((tl.maximum(_win_hi, 0) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N, _win_lo)",
            f"    _win_fl_cand = ((tl.maximum(_q_end - ({win_s}) + 1, 0) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N",
            "    _win_full_start = tl.minimum(tl.maximum(_win_fl_cand, _win_lo), _win_hi_blk)",
            f"    _win_fh_raw = tl.minimum(_q_start + ({causal_off_s}) + 1, {attn_fold.bound})" if bm.causal else f"    _win_fh_raw = tl.cast({attn_fold.bound}, tl.int32)",
            "    _win_full_end = tl.minimum(tl.maximum((tl.maximum(_win_fh_raw, 0) // BLOCK_N) * BLOCK_N, _win_full_start), _win_hi_blk)",
            "    # Phase 1A: sink mask-free interior",
            "    for _kv0 in range(0, _sink_full_end, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=False)
        lines.extend([
            "    # Phase 2A: sink boundary (masked)",
            "    for _kv0 in range(_sink_full_end, _sink_blk_end, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=True)
        lines.extend([
            "    # Phase 2B: sliding-window left boundary (masked)",
            "    for _kv0 in range(_win_lo, _win_full_start, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=True)
        lines.extend([
            "    # Phase 1B: sliding-window mask-free interior",
            "    for _kv0 in range(_win_full_start, _win_full_end, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=False)
        lines.extend([
            "    # Phase 2C: sliding-window right/diagonal boundary (masked)",
            "    for _kv0 in range(_win_full_end, _win_hi_blk, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=True)

    elif mkind == "prefix_lm" and bm is not None:
        pfx_s = bm.prefix_len_expr
        if rt_full_guard is not None:
            lines.extend([
                f"    _kv_hi = tl.where(_rt_full, tl.cast({attn_fold.bound}, tl.int32), tl.minimum(tl.maximum(tl.cast({pfx_s}, tl.int32), _q_end + ({causal_off_s}) + 1), {attn_fold.bound}))",
                f"    _full_hi = tl.where(_rt_full, tl.cast({attn_fold.bound}, tl.int32), tl.minimum(tl.maximum(tl.cast({pfx_s}, tl.int32), _q_start + ({causal_off_s}) + 1), {attn_fold.bound}))",
            ])
        else:
            lines.extend([
                f"    _kv_hi = tl.minimum(tl.maximum(tl.cast({pfx_s}, tl.int32), _q_end + ({causal_off_s}) + 1), {attn_fold.bound})",
                f"    _full_hi = tl.minimum(tl.maximum(tl.cast({pfx_s}, tl.int32), _q_start + ({causal_off_s}) + 1), {attn_fold.bound})",
            ])
        lines.extend([
            "    _full_end = (tl.maximum(_full_hi, 0) // BLOCK_N) * BLOCK_N",
            "    _kv_hi_safe = tl.maximum(_kv_hi, _full_end)",
            "    # Phase 1: mask-free prefix + interior causal blocks",
            "    for _kv0 in range(0, _full_end, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=False)
        lines.extend([
            "    # Phase 2: masked boundary/diagonal blocks",
            "    for _kv0 in range(_full_end, _kv_hi_safe, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=True)

    elif mkind == "sliding_window" and bm is not None and rt_full_guard is None:
        win_s = bm.window_expr
        lines.extend([
            f"    _kv_lo = (tl.maximum(_q_start - ({win_s}), 0) // BLOCK_N) * BLOCK_N",
            f"    _kv_hi = tl.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound})" if bm.causal else f"    _kv_hi = tl.cast({attn_fold.bound}, tl.int32)",
            "    _kv_hi_blk = tl.maximum(((tl.maximum(_kv_hi, 0) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N, _kv_lo)",
            f"    _fl_cand = ((tl.maximum(_q_end - ({win_s}) + 1, 0) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N",
            "    _full_start = tl.minimum(tl.maximum(_fl_cand, _kv_lo), _kv_hi_blk)",
            f"    _fh_raw = tl.minimum(_q_start + ({causal_off_s}) + 1, {attn_fold.bound})" if bm.causal else f"    _fh_raw = tl.cast({attn_fold.bound}, tl.int32)",
            "    _full_end = tl.minimum(tl.maximum((tl.maximum(_fh_raw, 0) // BLOCK_N) * BLOCK_N, _full_start), _kv_hi_blk)",
            "    for _kv0 in range(_kv_lo, _full_start, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=True)
        lines.append("    for _kv0 in range(_full_start, _full_end, BLOCK_N):")
        _emit_kv_step("        ", apply_mask=False)
        lines.append("    for _kv0 in range(_full_end, _kv_hi_blk, BLOCK_N):")
        _emit_kv_step("        ", apply_mask=True)

    elif mkind == "causal" and bm is not None:
        if rt_full_guard is not None:
            lines.extend([
                f"    _kv_hi = tl.where(_rt_full, tl.cast({attn_fold.bound}, tl.int32), tl.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound}))",
                f"    _full_hi = tl.where(_rt_full, tl.cast({attn_fold.bound}, tl.int32), tl.minimum(_q_start + ({causal_off_s}) + 1, {attn_fold.bound}))",
            ])
        else:
            lines.extend([
                f"    _kv_hi = tl.minimum(_q_end + ({causal_off_s}) + 1, {attn_fold.bound})",
                f"    _full_hi = tl.minimum(_q_start + ({causal_off_s}) + 1, {attn_fold.bound})",
            ])
        if has_kv_bounds:
            lines.extend([
                "    _kv_lo = (_kb_lo // BLOCK_N) * BLOCK_N",
                "    _kv_hi = tl.minimum(_kv_hi, _kb_hi)",
                "    _kv_hi_blk = tl.maximum(((tl.maximum(_kv_hi, 0) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N, _kv_lo)",
                "    _full_start = tl.minimum(tl.maximum(((_kb_full_lo + BLOCK_N - 1) // BLOCK_N) * BLOCK_N, _kv_lo), _kv_hi_blk)",
                "    _full_end = tl.minimum(tl.maximum((tl.maximum(tl.minimum(_full_hi, _kb_full_hi), 0) // BLOCK_N) * BLOCK_N, _full_start), _kv_hi_blk)",
                "    for _kv0 in range(_kv_lo, _full_start, BLOCK_N):",
            ])
            _emit_kv_step("        ", apply_mask=True)
            lines.append("    for _kv0 in range(_full_start, _full_end, BLOCK_N):")
            _emit_kv_step("        ", apply_mask=False)
            lines.append("    for _kv0 in range(_full_end, _kv_hi_blk, BLOCK_N):")
            _emit_kv_step("        ", apply_mask=True)
        else:
            lines.extend([
                "    _full_end = (tl.maximum(_full_hi, 0) // BLOCK_N) * BLOCK_N",
                "    _kv_hi_safe = tl.maximum(_kv_hi, _full_end)",
                "    # Phase 1: mask-free causal interior blocks",
                "    for _kv0 in range(0, _full_end, BLOCK_N):",
            ])
            _emit_kv_step("        ", apply_mask=False)
            lines.extend([
                "    # Phase 2: masked diagonal/boundary blocks",
                "    for _kv0 in range(_full_end, _kv_hi_safe, BLOCK_N):",
            ])
            _emit_kv_step("        ", apply_mask=True)

    elif has_kv_bounds and rt_full_guard is None:
        lines.extend([
            "    _kv_lo = (_kb_lo // BLOCK_N) * BLOCK_N",
            "    _kv_hi_blk = tl.maximum(((tl.maximum(_kb_hi, 0) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N, _kv_lo)",
            "    _full_start = tl.minimum(tl.maximum(((_kb_full_lo + BLOCK_N - 1) // BLOCK_N) * BLOCK_N, _kv_lo), _kv_hi_blk)",
            "    _full_end = tl.minimum(tl.maximum((tl.maximum(_kb_full_hi, 0) // BLOCK_N) * BLOCK_N, _full_start), _kv_hi_blk)",
            "    for _kv0 in range(_kv_lo, _full_start, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=True)
        lines.append("    for _kv0 in range(_full_start, _full_end, BLOCK_N):")
        _emit_kv_step("        ", apply_mask=False)
        lines.append("    for _kv0 in range(_full_end, _kv_hi_blk, BLOCK_N):")
        _emit_kv_step("        ", apply_mask=True)

    elif mkind == "none":
        lines.extend([
            f"    _full_end = (tl.cast({attn_fold.bound}, tl.int32) // BLOCK_N) * BLOCK_N",
            "    for _kv0 in range(0, _full_end, BLOCK_N):",
        ])
        _emit_kv_step("        ", apply_mask=False)
        lines.append(f"    for _kv0 in range(_full_end, {attn_fold.bound}, BLOCK_N):")
        _emit_kv_step("        ", apply_mask=True)

    else:
        lines.append(f"    for _kv0 in range(0, {attn_fold.bound}, BLOCK_N):")
        _emit_kv_step("        ", apply_mask=True)

    # Post-fold statements (scalar stores like LSE[b, h, q] AND inner `par d in 0..D` output stores like O[b, h, q, d])
    # All-masked NaN guard: any division by `l_var` automatically guards `l_var > 0.0 -> acc / l_var else 0.0`!
    post_var_map = dict(pre_em.var_map)
    post_var_map[par_q.var] = "offs_m"
    post_var_map[m_var] = m_var
    post_var_map[l_var] = l_var
    post_row_vars: Set[str] = set(pre_q_vars) | {m_var, l_var}

    for st in cls.body_stmts[fold_stmt_idx + 1:]:
        if isinstance(st, LetStmt):
            p_em = _TritonExprEmitter(
                tp,
                post_var_map,
                mask_map={v: "mask_m" for v in post_row_vars},
                default_mask="mask_m",
                safe_div_vars={l_var},
                extra_lines=lines,
                indent="    ",
            )
            vc = p_em.emit(st.rhs)
            lines.append(f"    {st.targets[0]} = {vc}")
            post_var_map[st.targets[0]] = st.targets[0]
            post_row_vars.add(st.targets[0])
        elif isinstance(st, StoreStmt):
            p_em = _TritonExprEmitter(
                tp,
                post_var_map,
                mask_map={v: "mask_m" for v in post_row_vars},
                default_mask="mask_m",
                safe_div_vars={l_var},
                extra_lines=lines,
                indent="    ",
            )
            out_p = tp.output_map[st.target]
            off = p_em._emit_flat_offset(out_p.shape, st.indices)
            vc = p_em.emit(st.rhs)
            sv = _emit_triton_store_val(vc, out_p)
            lines.append(f"    tl.store({st.target}_ptr + ({off}), {sv}, mask=mask_m)")
        elif isinstance(st, ParStmt):
            d_var = st.var
            tile_var_map: Dict[str, str] = {}
            for k_v, v_v in post_var_map.items():
                if k_v in post_row_vars:
                    tile_var_map[k_v] = f"({v_v})[:, None]"
                else:
                    tile_var_map[k_v] = v_v
            tile_var_map[d_var] = "offs_dv[None, :]"
            tile_em = _TritonExprEmitter(
                tp,
                tile_var_map,
                mask_map={**{v: "mask_m[:, None]" for v in post_row_vars}, d_var: "mask_dv[None, :]"},
                default_mask="(mask_m[:, None] & mask_dv[None, :])",
                vec_var_map={ovec_var: ovec_var},
                safe_div_vars={l_var},
                extra_lines=lines,
                indent="    ",
            )
            for ist in st.body:
                if isinstance(ist, LetStmt):
                    vc = tile_em.emit(ist.rhs)
                    lines.append(f"    _o_{ist.targets[0]} = {vc}")
                    tile_em.var_map[ist.targets[0]] = f"_o_{ist.targets[0]}"
                elif isinstance(ist, StoreStmt):
                    out_p = tp.output_map[ist.target]
                    off = tile_em._emit_flat_offset(out_p.shape, ist.indices)
                    vc = tile_em.emit(ist.rhs)
                    sv = _emit_triton_store_val(vc, out_p)
                    lines.append(
                        f"    tl.store({ist.target}_ptr + ({off}), {sv}, "
                        f"mask=(mask_m[:, None] & mask_dv[None, :]))"
                    )
                else:
                    raise BeanCompileError(f"Triton attention inner par unsupported stmt {type(ist).__name__}")
        else:
            raise BeanCompileError(f"Triton attention post-fold unsupported stmt {type(st).__name__}")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, zero_outs))
    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    lines.append(f"    _batch = {host_batch}")
    lines.append(f"    if _batch > 0 and {par_q.bound} > 0:")
    lines.append(f"        _bd = max(16, triton.next_power_of_2({qk_d_dim}))")
    lines.append(f"        _bdv = max(16, triton.next_power_of_2({d_dim}))")
    lines.append(f"        _grid = (triton.cdiv({par_q.bound}, {bm_tile}), _batch)")
    lines.append(
        f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
        f"BLOCK_M={bm_tile}, BLOCK_N={bn_tile}, BLOCK_D=_bd, BLOCK_DV=_bdv, "
        f"num_warps={int(sched.num_warps)}, num_stages={int(sched.num_stages)})"
    )
    lines.extend(_emit_launcher_return(tp))
    return "\n".join(lines)


# ============================================================================
# 9. Class 6 / P1-7: Multi-Contract Shared-A Streaming Contract-Fold & FP8 Epilogue
# ============================================================================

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


def _emit_triton_streaming_contract_fold(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    zero_outs = _collect_zero_init_output_names(tp, cls)

    # Identify which outer `par` indexes the tiled M-axis of the LHS contraction operand!
    # For `1x128` block FP8 (`par m in 0..M { par blk in 0..N_blks { ... } }`), `m` is `outer_pars[0]`
    # while `blk` is a scalar batch CTA dim on axis 1!
    first_c = cls.contracts[0]
    first_cinfo = tp.contracts[first_c.node_id]
    first_lhs_vars: Set[str] = set()
    for ix in first_cinfo.lhs_prefix_exprs:
        first_lhs_vars.update(_collect_free_vars(ix))
    # Also expand any outer scalar lets in body_stmts before folds
    outer_let_env: Dict[str, Expr] = {
        st.targets[0]: st.rhs
        for st in cls.body_stmts
        if isinstance(st, LetStmt) and len(st.targets) == 1 and not isinstance(st.rhs, TileFoldExpr)
    }
    for v_nm in list(first_lhs_vars):
        if v_nm in outer_let_env:
            first_lhs_vars.update(_collect_free_vars(outer_let_env[v_nm]))

    par_m = cls.outer_pars[-1]
    for opar in reversed(cls.outer_pars):
        if opar.var in first_lhs_vars:
            par_m = opar
            break
    batch_pars = tuple(p for p in cls.outer_pars if p is not par_m)

    # Check if single-tile register-reuse fast path is eligible (1 fold + 1 post-fold par with matching bound & contracts!)
    post_pars = [st for st in cls.body_stmts if isinstance(st, ParStmt)]
    single_tile_eligible = False
    single_tile_bound: Optional[str] = None
    if len(cls.folds) == 1 and len(post_pars) == 1:
        f_let0, f_node0, _f_mi0 = cls.folds[0]
        p_node0 = post_pars[0]
        if f_node0.bound == p_node0.bound and cls.body_stmts.index(f_let0) < cls.body_stmts.index(p_node0):
            f_lets0 = {st.targets[0]: st.rhs for st in f_node0.body_stmts if isinstance(st, LetStmt) and len(st.targets) == 1}
            p_lets0 = {st.targets[0]: st.rhs for st in p_node0.body if isinstance(st, LetStmt) and len(st.targets) == 1}
            f_keys0 = {_canon_contract_keys(tp, c, f_node0.var, f_lets0) for c in find_contracts_in_expr(f_node0)}
            p_cs0 = find_contracts_in_stmt(p_node0)
            p_keys0 = {_canon_contract_keys(tp, c, p_node0.var, p_lets0) for c in p_cs0}
            if f_keys0 and p_keys0 and p_keys0.issubset(f_keys0):
                single_tile_eligible = True
                single_tile_bound = f_node0.bound

    cparams = ["BLOCK_M", "BLOCK_N", "BLOCK_K"]
    if single_tile_eligible:
        cparams.append("SINGLE_TILE")
    k_params, l_args = _emit_kernel_param_list(tp, cparams)

    lines: List[str] = [
        f'"""Experimental Triton kernel generated by Bean (Class: Streaming Contract-Fold & P1-7 FP8 Epilogue via tl.dot)."""',
        "import torch",
        "import triton",
        "import triton.language as tl",
        "_libdev = tl.extra.cuda.libdevice",
        "",
        "",
    ]
    if _program_uses_f8e4m3(tp):
        lines.extend(_TRITON_FP8_HELPERS)
    if _program_uses_bitops(tp):
        lines.extend(_TRITON_BITOP_HELPERS)
    lines.extend([
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    pid_m = tl.program_id(0)",
        "    pid_b = tl.cast(tl.program_id(1), tl.int64)",
    ])

    scalar_var_map: Dict[str, str] = {}
    if batch_pars:
        lines.append("    _brem = pid_b")
        for bi in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[bi]
            if bi == 0:
                lines.append(f"    {bp.var} = tl.cast(_brem, tl.int32)")
            else:
                lines.append(f"    {bp.var} = tl.cast(_brem % tl.cast({bp.bound}, tl.int64), tl.int32)")
                lines.append(f"    _brem = _brem // tl.cast({bp.bound}, tl.int64)")
            scalar_var_map[bp.var] = bp.var

    lines.extend([
        "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)",
        f"    mask_m = offs_m < {par_m.bound}",
    ])

    row_var_map: Dict[str, str] = dict(scalar_var_map)
    row_var_map[par_m.var] = "offs_m"
    row_vec_vars: Set[str] = {par_m.var}
    known_non_local = set(tp.dims) | set(tp.input_map.keys())
    step_ctr = [0]

    def _emit_shared_a_contract_group(
        contracts_list: Sequence[ContractExpr],
        n_var: str,
        body_stmts: Sequence[Stmt],
        cur_row_map: Dict[str, str],
        cur_row_vecs: Set[str],
        ind: str,
        tag: str,
    ) -> Tuple[Dict[str, str], Dict[Tuple[str, str, str], str], Set[int], Dict[str, Tuple[str, str]]]:
        """Hoist pre-contract 1D lets, deduplicate identical contractions, and share LHS `A` tile loads
        across shared-A dual/multi contractions (e.g., SwiGLU `g = contract(X, Wg)`, `u = contract(X, Wu)`)."""
        let_env_loc: Dict[str, Expr] = {
            st.targets[0]: st.rhs for st in body_stmts if isinstance(st, LetStmt) and len(st.targets) == 1
        }
        hoisted_ids_l: Set[int] = set()
        # var_name -> ("m" | "n" | "s", triton_var)
        hoisted_l: Dict[str, Tuple[str, str]] = {}
        n_vars_l: Set[str] = {n_var}
        m_vars_l: Set[str] = set(cur_row_vecs)
        s_vars_l: Set[str] = set(cur_row_map.keys()) - m_vars_l

        n_em = _TritonExprEmitter(
            tp,
            {**{k: v for k, v in cur_row_map.items() if k in s_vars_l}, n_var: "offs_n"},
            mask_map={n_var: "mask_n"},
            default_mask="mask_n",
            extra_lines=lines,
            indent=ind,
        )
        m_em = _TritonExprEmitter(
            tp,
            dict(cur_row_map),
            mask_map={v: "mask_m" for v in m_vars_l},
            default_mask="mask_m",
            extra_lines=lines,
            indent=ind,
        )

        for st in body_stmts:
            if isinstance(st, LetStmt) and len(st.targets) == 1 and not find_contracts_in_expr(st.rhs):
                tgt = st.targets[0]
                fvs = _collect_free_vars(st.rhs) - known_non_local
                if not fvs.issubset(s_vars_l | m_vars_l | n_vars_l):
                    continue
                uses_m = bool(fvs & m_vars_l)
                uses_n = bool(fvs & n_vars_l)
                if uses_n and not uses_m:
                    hn = f"_{tag}_nl_{tgt}"
                    vc = n_em.emit(st.rhs)
                    lines.append(f"{ind}{hn} = {vc}")
                    n_vars_l.add(tgt)
                    hoisted_l[tgt] = ("n", hn)
                    n_em.var_map[tgt] = hn
                    n_em.mask_map[tgt] = "mask_n"
                    hoisted_ids_l.add(id(st))
                elif uses_m and not uses_n:
                    hn = f"_{tag}_ml_{tgt}"
                    vc = m_em.emit(st.rhs)
                    lines.append(f"{ind}{hn} = {vc}")
                    m_vars_l.add(tgt)
                    hoisted_l[tgt] = ("m", hn)
                    m_em.var_map[tgt] = hn
                    m_em.mask_map[tgt] = "mask_m"
                    hoisted_ids_l.add(id(st))

        # Deduplicate identical contracts and group by shared LHS `(lkey, k_dim)`
        unique_key_to_acc: Dict[Tuple[str, str, str], str] = {}
        c_node_to_acc: Dict[str, str] = {}
        lhs_groups: Dict[Tuple[str, str], List[Tuple[ContractExpr, str, Tuple[str, str, str]]]] = {}

        for ci, c_ex in enumerate(contracts_list):
            ck = _canon_contract_keys(tp, c_ex, n_var, let_env_loc)
            if ck in unique_key_to_acc:
                c_node_to_acc[c_ex.node_id] = unique_key_to_acc[ck]
                continue
            acc_nm = f"_{tag}_z_{ci}"
            unique_key_to_acc[ck] = acc_nm
            c_node_to_acc[c_ex.node_id] = acc_nm
            lhs_groups.setdefault((ck[0], ck[2]), []).append((c_ex, acc_nm, ck))

        def _row_map_for_side(is_m_side: bool, k_tr: bool) -> Dict[str, str]:
            sfx = "[:, None]" if k_tr else "[None, :]"
            vm: Dict[str, str] = {}
            for k_v, v_v in cur_row_map.items():
                if k_v in cur_row_vecs:
                    vm[k_v] = f"({v_v}){sfx}" if is_m_side else f"({v_v})[None, :]"
                else:
                    vm[k_v] = v_v
            vm[n_var] = f"offs_n{sfx}" if not is_m_side else "offs_n[None, :]"
            for vn, (kh, hn) in hoisted_l.items():
                if kh == "m":
                    vm[vn] = f"{hn}{sfx}" if is_m_side else f"{hn}[None, :]"
                elif kh == "n":
                    vm[vn] = f"{hn}{sfx}" if not is_m_side else f"{hn}[None, :]"
                else:
                    vm[vn] = hn
            return vm

        for gi, ((_lkey, k_dim), grp_items) in enumerate(lhs_groups.items()):
            for _cex, acc_nm, _ck in grp_items:
                lines.append(f"{ind}{acc_nm} = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)")
            c0 = grp_items[0][0]
            ci0 = tp.contracts[c0.node_id]
            lhs_p = tp.input_map[ci0.lhs_tensor]
            a_k_ax = ci0.lhs_k_axis_resolved
            a_k_tr = ci0.lhs_is_k_trailing

            lines.append(f"{ind}for _{tag}_g{gi}_k0 in range(0, {k_dim}, BLOCK_K):")
            lines.append(f"{ind}    _{tag}_g{gi}_ok = _{tag}_g{gi}_k0 + tl.arange(0, BLOCK_K)")
            lines.append(f"{ind}    _{tag}_g{gi}_mk = _{tag}_g{gi}_ok < {k_dim}")
            ok_nm = f"_{tag}_g{gi}_ok"
            mk_nm = f"_{tag}_g{gi}_mk"

            # Load shared LHS `A` tile ONCE for the entire shared-A group!
            a_em = _TritonExprEmitter(tp, _row_map_for_side(True, a_k_tr), extra_lines=lines, indent=ind + "    ")
            a_nk = [a_em.emit(ix) for ix in ci0.lhs_prefix_exprs]
            a_idxs = a_nk[:a_k_ax] + [f"{ok_nm}[None, :]" if a_k_tr else f"{ok_nm}[:, None]"] + a_nk[a_k_ax:]
            a_off = _triton_flat_offset(lhs_p.shape, a_idxs)
            a_msk = f"(mask_m[:, None] & {mk_nm}[None, :])" if a_k_tr else f"({mk_nm}[:, None] & mask_m[None, :])"
            a_other = "0" if lhs_p.dtype == "f8e4m3" else "0.0"
            lines.append(f"{ind}    _{tag}_g{gi}_a = tl.load({lhs_p.name}_ptr + ({a_off}), mask={a_msk}, other={a_other})")
            if lhs_p.dtype == "f8e4m3":
                lines.append(f"{ind}    _{tag}_g{gi}_a = _bean_f8e4m3_u8_to_f32(_{tag}_g{gi}_a)")
            a_dot = f"_{tag}_g{gi}_a" if a_k_tr else f"tl.trans(_{tag}_g{gi}_a)"

            # Load each RHS `B` tile and accumulate with the shared `A` tile!
            for bi_c, (c_ex, acc_nm, _ck) in enumerate(grp_items):
                cinf = tp.contracts[c_ex.node_id]
                rhs_p = tp.input_map[cinf.rhs_tensor]
                b_k_ax = cinf.rhs_k_axis_resolved
                b_k_tr = cinf.rhs_is_k_trailing
                b_em = _TritonExprEmitter(tp, _row_map_for_side(False, b_k_tr), extra_lines=lines, indent=ind + "    ")
                b_nk = [b_em.emit(ix) for ix in cinf.rhs_prefix_exprs]
                b_idxs = b_nk[:b_k_ax] + [f"{ok_nm}[None, :]" if b_k_tr else f"{ok_nm}[:, None]"] + b_nk[b_k_ax:]
                b_off = _triton_flat_offset(rhs_p.shape, b_idxs)
                b_msk = f"(mask_n[:, None] & {mk_nm}[None, :])" if b_k_tr else f"({mk_nm}[:, None] & mask_n[None, :])"
                b_other = "0" if rhs_p.dtype == "f8e4m3" else "0.0"
                b_nm = f"_{tag}_g{gi}_b{bi_c}"
                lines.append(f"{ind}    {b_nm} = tl.load({rhs_p.name}_ptr + ({b_off}), mask={b_msk}, other={b_other})")
                if rhs_p.dtype == "f8e4m3":
                    lines.append(f"{ind}    {b_nm} = _bean_f8e4m3_u8_to_f32({b_nm})")
                b_dot = f"tl.trans({b_nm})" if b_k_tr else b_nm
                if lhs_p.dtype == rhs_p.dtype and lhs_p.dtype in ("bf16", "f16"):
                    lines.append(f"{ind}    {acc_nm} = tl.dot({a_dot}, {b_dot}, acc={acc_nm}, out_dtype=tl.float32)")
                else:
                    lines.append(
                        f"{ind}    {acc_nm} = tl.dot(tl.cast({a_dot}, tl.float32), tl.cast({b_dot}, tl.float32), "
                        f"acc={acc_nm}, input_precision='ieee', out_dtype=tl.float32)"
                    )

        return c_node_to_acc, unique_key_to_acc, hoisted_ids_l, hoisted_l

    def _emit_fold_body_update(
        fold_let: LetStmt,
        fold: TileFoldExpr,
        minfo: MonoidInfo,
        c_node_to_acc: Dict[str, str],
        hoisted_ids_l: Set[int],
        hoisted_l: Dict[str, Tuple[str, str]],
        cur_row_map: Dict[str, str],
        cur_row_vecs: Set[str],
        ind: str,
        tag: str,
    ) -> None:
        f_var_map: Dict[str, str] = {}
        f_mask_map: Dict[str, str] = {}
        for k_v, v_v in cur_row_map.items():
            if k_v in cur_row_vecs:
                f_var_map[k_v] = f"({v_v})[:, None]"
                f_mask_map[k_v] = "mask_m[:, None]"
            else:
                f_var_map[k_v] = v_v
        f_var_map[fold.var] = "offs_n[None, :]"
        f_mask_map[fold.var] = "mask_n[None, :]"
        for vn, (kh, hn) in hoisted_l.items():
            if kh == "m":
                f_var_map[vn] = f"{hn}[:, None]"
                f_mask_map[vn] = "mask_m[:, None]"
            elif kh == "n":
                f_var_map[vn] = f"{hn}[None, :]"
                f_mask_map[vn] = "mask_n[None, :]"
            else:
                f_var_map[vn] = hn

        absent_lets: Dict[str, Expr] = {}
        f_em = _TritonExprEmitter(
            tp,
            f_var_map,
            mask_map=f_mask_map,
            default_mask="(mask_m[:, None] & mask_n[None, :])",
            contract_map=c_node_to_acc,
            extra_lines=lines,
            indent=ind,
        )
        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt):
                if id(bst) in hoisted_ids_l:
                    continue
                if len(bst.targets) == 1 and _expr_contains_absent(bst.rhs, absent_lets):
                    absent_lets[bst.targets[0]] = bst.rhs
                    continue
                vc = f_em.emit(bst.rhs)
                vn = f"_{tag}_f_{bst.targets[0]}"
                lines.append(f"{ind}{vn} = {vc}")
                f_em.var_map[bst.targets[0]] = vn

        comp_inputs = [fold.result] if minfo.input_arity == 1 else list(fold.result.elems)  # type: ignore[attr-defined]
        pos = 0
        for ci, comp in enumerate(minfo.components):
            act_cond, inner_e = _unwrap_absent_in_fold(comp_inputs[ci], absent_lets)
            vc = f_em.emit(inner_e)
            eff_m = f"(mask_n[None, :] & ({f_em.emit(act_cond)}))" if act_cond is not None else "mask_n[None, :]"
            lines.append(f"{ind}_{tag}_cv{ci} = tl.cast({vc}, tl.float32) + tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)")
            if comp == "Sum":
                lines.append(f"{ind}{fold_let.targets[pos]} = {fold_let.targets[pos]} + tl.sum(tl.where({eff_m}, _{tag}_cv{ci}, 0.0), axis=1)")
                pos += 1
            elif comp == "Max":
                lines.append(f"{ind}{fold_let.targets[pos]} = tl.maximum({fold_let.targets[pos]}, tl.max(tl.where({eff_m}, _{tag}_cv{ci}, -float('inf')), axis=1))")
                pos += 1
            elif comp == "Min":
                lines.append(f"{ind}{fold_let.targets[pos]} = tl.minimum({fold_let.targets[pos]}, tl.min(tl.where({eff_m}, _{tag}_cv{ci}, float('inf')), axis=1))")
                pos += 1
            elif comp == "OnlineLSE":
                mv, lv = fold_let.targets[pos], fold_let.targets[pos + 1]
                lines.append(f"{ind}_{tag}_bm{ci} = tl.max(tl.where({eff_m}, _{tag}_cv{ci}, -float('inf')), axis=1)")
                lines.append(f"{ind}_{tag}_nm{ci} = tl.maximum({mv}, _{tag}_bm{ci})")
                lines.append(f"{ind}_{tag}_sm{ci} = tl.where(_{tag}_nm{ci} == -float('inf'), 0.0, _{tag}_nm{ci})")
                lines.append(f"{ind}_{tag}_al{ci} = tl.where({mv} == -float('inf'), 0.0, tl.exp({mv} - _{tag}_sm{ci}))")
                lines.append(f"{ind}_{tag}_bl{ci} = tl.sum(tl.where({eff_m}, tl.exp(_{tag}_cv{ci} - _{tag}_sm{ci}[:, None]), 0.0), axis=1)")
                lines.append(f"{ind}{lv} = {lv} * _{tag}_al{ci} + _{tag}_bl{ci}")
                lines.append(f"{ind}{mv} = _{tag}_nm{ci}")
                pos += 2
            elif comp == "Welford":
                cv, mv, qv = fold_let.targets[pos], fold_let.targets[pos + 1], fold_let.targets[pos + 2]
                lines.append(f"{ind}_{tag}_bc{ci} = tl.sum(tl.where({eff_m}, 1.0, 0.0), axis=1)")
                lines.append(f"{ind}_{tag}_bs{ci} = tl.sum(tl.where({eff_m}, _{tag}_cv{ci}, 0.0), axis=1)")
                lines.append(f"{ind}_{tag}_bmu{ci} = tl.where(_{tag}_bc{ci} > 0.0, _{tag}_bs{ci} / tl.where(_{tag}_bc{ci} > 0.0, _{tag}_bc{ci}, 1.0), 0.0)")
                lines.append(f"{ind}_{tag}_bd{ci} = _{tag}_cv{ci} - _{tag}_bmu{ci}[:, None]")
                lines.append(f"{ind}_{tag}_bq{ci} = tl.sum(tl.where({eff_m}, _{tag}_bd{ci} * _{tag}_bd{ci}, 0.0), axis=1)")
                lines.append(f"{ind}_{tag}_nc{ci} = {cv} + _{tag}_bc{ci}")
                lines.append(f"{ind}_{tag}_dd{ci} = _{tag}_bmu{ci} - {mv}")
                lines.append(f"{ind}_{tag}_invnc{ci} = tl.where(_{tag}_nc{ci} > 0.0, 1.0 / tl.where(_{tag}_nc{ci} > 0.0, _{tag}_nc{ci}, 1.0), 0.0)")
                lines.append(f"{ind}{mv} = tl.where(_{tag}_bc{ci} > 0.0, {mv} + _{tag}_dd{ci} * _{tag}_bc{ci} * _{tag}_invnc{ci}, {mv})")
                lines.append(f"{ind}{qv} = tl.where(_{tag}_bc{ci} > 0.0, {qv} + _{tag}_bq{ci} + _{tag}_dd{ci} * _{tag}_dd{ci} * {cv} * _{tag}_bc{ci} * _{tag}_invnc{ci}, {qv})")
                lines.append(f"{ind}{cv} = _{tag}_nc{ci}")
                pos += 3
            else:
                raise BeanCompileError(f"Triton streaming contract-fold unsupported monoid {comp!r}")

    def _emit_post_par_body(
        par_st: ParStmt,
        c_node_to_acc: Dict[str, str],
        hoisted_ids_l: Set[int],
        hoisted_l: Dict[str, Tuple[str, str]],
        cur_row_map: Dict[str, str],
        cur_row_vecs: Set[str],
        ind: str,
        tag: str,
    ) -> None:
        p_var_map: Dict[str, str] = {}
        p_mask_map: Dict[str, str] = {}
        for k_v, v_v in cur_row_map.items():
            if k_v in cur_row_vecs:
                p_var_map[k_v] = f"({v_v})[:, None]"
                p_mask_map[k_v] = "mask_m[:, None]"
            else:
                p_var_map[k_v] = v_v
        p_var_map[par_st.var] = "offs_n[None, :]"
        p_mask_map[par_st.var] = "mask_n[None, :]"
        for vn, (kh, hn) in hoisted_l.items():
            if kh == "m":
                p_var_map[vn] = f"{hn}[:, None]"
                p_mask_map[vn] = "mask_m[:, None]"
            elif kh == "n":
                p_var_map[vn] = f"{hn}[None, :]"
                p_mask_map[vn] = "mask_n[None, :]"
            else:
                p_var_map[vn] = hn

        p_em = _TritonExprEmitter(
            tp,
            p_var_map,
            mask_map=p_mask_map,
            default_mask="(mask_m[:, None] & mask_n[None, :])",
            contract_map=c_node_to_acc,
            extra_lines=lines,
            indent=ind,
        )

        def _walk_par(stmts: Sequence[Stmt], active_pred: Optional[str]) -> None:
            for ist in stmts:
                if isinstance(ist, LetStmt):
                    if id(ist) in hoisted_ids_l:
                        continue
                    vc = p_em.emit(ist.rhs)
                    step_ctr[0] += 1
                    vn = f"_{tag}_p_{ist.targets[0]}_{step_ctr[0]}"
                    lines.append(f"{ind}{vn} = {vc}")
                    p_em.var_map[ist.targets[0]] = vn
                    um = p_em._combined_mask_for_indices([ist.rhs])
                    if um is not None:
                        p_em.mask_map[ist.targets[0]] = um
                elif isinstance(ist, IfStmt):
                    step_ctr[0] += 1
                    cn = f"_{tag}_ifc_{step_ctr[0]}"
                    lines.append(f"{ind}{cn} = ({p_em.emit(ist.cond)})")
                    tp_p = cn if active_pred is None else f"(({active_pred}) & ({cn}))"
                    svm, smm = dict(p_em.var_map), dict(p_em.mask_map)
                    _walk_par(ist.then_body, tp_p)
                    p_em.var_map, p_em.mask_map = svm, smm
                    if ist.else_body:
                        ep_p = f"(~({cn}))" if active_pred is None else f"(({active_pred}) & (~({cn})))"
                        svm2, smm2 = dict(p_em.var_map), dict(p_em.mask_map)
                        _walk_par(ist.else_body, ep_p)
                        p_em.var_map, p_em.mask_map = svm2, smm2
                elif isinstance(ist, StoreStmt):
                    out_p = tp.output_map[ist.target]
                    off = p_em._emit_flat_offset(out_p.shape, ist.indices)
                    vc = p_em.emit(ist.rhs)
                    sm = "(mask_m[:, None] & mask_n[None, :])"
                    if active_pred is not None:
                        sm = f"({sm} & ({active_pred}))"
                    sv = _emit_triton_store_val(vc, out_p)
                    if ist.is_atomic:
                        lines.append(f"{ind}tl.atomic_add({ist.target}_ptr + ({off}), {sv}, mask={sm})")
                    else:
                        lines.append(f"{ind}tl.store({ist.target}_ptr + ({off}), {sv}, mask={sm})")
                else:
                    raise BeanCompileError(f"Triton streaming contract-fold inner par unsupported stmt {type(ist).__name__}")

        _walk_par(par_st.body, None)

    def _emit_monoid_init(fold_let: LetStmt, minfo: MonoidInfo, ind: str) -> None:
        pos = 0
        for comp in minfo.components:
            if comp == "Sum":
                lines.append(f"{ind}{fold_let.targets[pos]} = tl.zeros([BLOCK_M], dtype=tl.float32)")
                pos += 1
            elif comp == "Max":
                lines.append(f"{ind}{fold_let.targets[pos]} = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)")
                pos += 1
            elif comp == "Min":
                lines.append(f"{ind}{fold_let.targets[pos]} = tl.full([BLOCK_M], float('inf'), dtype=tl.float32)")
                pos += 1
            elif comp == "OnlineLSE":
                lines.append(f"{ind}{fold_let.targets[pos]} = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)")
                lines.append(f"{ind}{fold_let.targets[pos + 1]} = tl.zeros([BLOCK_M], dtype=tl.float32)")
                pos += 2
            elif comp == "Welford":
                lines.append(f"{ind}{fold_let.targets[pos]} = tl.zeros([BLOCK_M], dtype=tl.float32)")
                lines.append(f"{ind}{fold_let.targets[pos + 1]} = tl.zeros([BLOCK_M], dtype=tl.float32)")
                lines.append(f"{ind}{fold_let.targets[pos + 2]} = tl.zeros([BLOCK_M], dtype=tl.float32)")
                pos += 3
            else:
                raise BeanCompileError(f"Triton streaming contract-fold unsupported monoid {comp!r}")

    def _emit_sequence(ind: str, single_tile_mode: bool) -> None:
        cur_row_map = dict(row_var_map)
        cur_row_vecs = set(row_vec_vars)
        cached_key_to_acc: Dict[Tuple[str, str, str], str] = {}
        cached_hoisted_l: Dict[str, Tuple[str, str]] = {}

        for s_idx, st in enumerate(cls.body_stmts):
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                fold = st.rhs
                minfo = tp.monoids.get(fold.node_id) or parse_monoid_info(fold.monoid)
                _emit_monoid_init(st, minfo, ind)
                f_contracts = find_contracts_in_expr(fold)
                tag = f"f{s_idx}_{'st' if single_tile_mode else 'ml'}"
                if single_tile_mode:
                    lines.append(f"{ind}offs_n = tl.arange(0, BLOCK_N)")
                    lines.append(f"{ind}mask_n = offs_n < {fold.bound}")
                    c_map, uk_map, h_ids, h_l = _emit_shared_a_contract_group(
                        f_contracts, fold.var, fold.body_stmts, cur_row_map, cur_row_vecs, ind, tag
                    )
                    cached_key_to_acc = uk_map
                    cached_hoisted_l = h_l
                    _emit_fold_body_update(st, fold, minfo, c_map, h_ids, h_l, cur_row_map, cur_row_vecs, ind, tag)
                else:
                    lines.append(f"{ind}for _{tag}_n0 in range(0, {fold.bound}, BLOCK_N):")
                    lines.append(f"{ind}    offs_n = _{tag}_n0 + tl.arange(0, BLOCK_N)")
                    lines.append(f"{ind}    mask_n = offs_n < {fold.bound}")
                    c_map, _uk_map, h_ids, h_l = _emit_shared_a_contract_group(
                        f_contracts, fold.var, fold.body_stmts, cur_row_map, cur_row_vecs, ind + "    ", tag
                    )
                    _emit_fold_body_update(st, fold, minfo, c_map, h_ids, h_l, cur_row_map, cur_row_vecs, ind + "    ", tag)
                for tgt in st.targets:
                    cur_row_map[tgt] = tgt
                    cur_row_vecs.add(tgt)
            elif isinstance(st, LetStmt):
                r_em = _TritonExprEmitter(
                    tp,
                    cur_row_map,
                    mask_map={v: "mask_m" for v in cur_row_vecs},
                    default_mask="mask_m",
                    extra_lines=lines,
                    indent=ind,
                )
                vc = r_em.emit(st.rhs)
                lines.append(f"{ind}{st.targets[0]} = {vc}")
                cur_row_map[st.targets[0]] = st.targets[0]
                if bool(_collect_free_vars(st.rhs) & cur_row_vecs):
                    cur_row_vecs.add(st.targets[0])
            elif isinstance(st, StoreStmt):
                r_em = _TritonExprEmitter(
                    tp,
                    cur_row_map,
                    mask_map={v: "mask_m" for v in cur_row_vecs},
                    default_mask="mask_m",
                    extra_lines=lines,
                    indent=ind,
                )
                out_p = tp.output_map[st.target]
                off = r_em._emit_flat_offset(out_p.shape, st.indices)
                vc = r_em.emit(st.rhs)
                sv = _emit_triton_store_val(vc, out_p)
                if st.is_atomic:
                    lines.append(f"{ind}tl.atomic_add({st.target}_ptr + ({off}), {sv}, mask=mask_m)")
                else:
                    lines.append(f"{ind}tl.store({st.target}_ptr + ({off}), {sv}, mask=mask_m)")
            elif isinstance(st, ParStmt):
                p_contracts = find_contracts_in_stmt(st)
                tag = f"p{s_idx}_{'st' if single_tile_mode else 'ml'}"
                if single_tile_mode and cached_key_to_acc:
                    # Reuse the `[BLOCK_M, BLOCK_N]` contract accumulators directly from registers!
                    p_lets_loc = {ist.targets[0]: ist.rhs for ist in st.body if isinstance(ist, LetStmt) and len(ist.targets) == 1}
                    reused_c_map: Dict[str, str] = {}
                    for c_ex in p_contracts:
                        ck = _canon_contract_keys(tp, c_ex, st.var, p_lets_loc)
                        reused_c_map[c_ex.node_id] = cached_key_to_acc[ck]
                    _emit_post_par_body(st, reused_c_map, set(), {}, cur_row_map, cur_row_vecs, ind, tag)
                else:
                    lines.append(f"{ind}for _{tag}_n0 in range(0, {st.bound}, BLOCK_N):")
                    lines.append(f"{ind}    offs_n = _{tag}_n0 + tl.arange(0, BLOCK_N)")
                    lines.append(f"{ind}    mask_n = offs_n < {st.bound}")
                    c_map, _uk_map, h_ids, h_l = _emit_shared_a_contract_group(
                        p_contracts, st.var, st.body, cur_row_map, cur_row_vecs, ind + "    ", tag
                    )
                    _emit_post_par_body(st, c_map, h_ids, h_l, cur_row_map, cur_row_vecs, ind + "    ", tag)
            else:
                raise BeanCompileError(f"Triton streaming contract-fold unsupported stmt {type(st).__name__}")

    if single_tile_eligible:
        lines.append("    if SINGLE_TILE:")
        _emit_sequence("        ", single_tile_mode=True)
        lines.append("    else:")
        _emit_sequence("        ", single_tile_mode=False)
    else:
        _emit_sequence("    ", single_tile_mode=False)

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, zero_outs))
    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    bm = max(16, int(sched.block_m))
    bn = max(16, int(sched.block_n))
    bk = max(16, int(sched.block_k))
    is_1x128 = cls.epilogue_quant is not None and cls.epilogue_quant.granularity == "block_1x128"
    lines.append(f"    _batch = {host_batch}")
    lines.append(f"    if _batch > 0 and {par_m.bound} > 0:")
    if is_1x128 and single_tile_bound is not None:
        lines.append(f"        _bn = max(16, min(128, triton.next_power_of_2({single_tile_bound})))")
    else:
        lines.append(f"        _bn = {bn}")
    lines.append(f"        _grid = (triton.cdiv({par_m.bound}, {bm}), _batch)")
    st_arg = f", SINGLE_TILE=({single_tile_bound} <= _bn)" if (single_tile_eligible and single_tile_bound is not None) else ""
    lines.append(
        f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
        f"BLOCK_M={bm}, BLOCK_N=_bn, BLOCK_K={bk}{st_arg}, "
        f"num_warps={int(sched.num_warps)}, num_stages={int(sched.num_stages)})"
    )
    lines.extend(_emit_launcher_return(tp))
    return "\n".join(lines)


# ============================================================================
# 10. Public Entrypoints: `emit_triton` & `compile_triton_callable`
# ============================================================================

def emit_triton(
    tp: TypedProgram,
    kernel_name: Optional[str] = None,
    sched: Optional[Union[TritonSchedule, ScheduleIR]] = None,
) -> str:
    """Emit standalone, clean, executable `@triton.jit` Python source + launcher `run_<name>(...)`."""
    _guard_v052_triton_unsupported(tp)
    kname = re.sub(r"[^A-Za-z0-9_]", "_", kernel_name or tp.program.name)
    if not kname or kname[0].isdigit():
        kname = f"k_{kname}"
    cls = classify_tile_program(tp)
    if sched is None:
        eff_sched = TritonSchedule()
    elif isinstance(sched, ScheduleIR):
        eff_sched = TritonSchedule.from_dict(schedule_ir_to_tile_config(sched, cls))
    else:
        eff_sched = sched

    if cls.kind == "elementwise":
        return _emit_triton_elementwise(tp, cls, kname, eff_sched)
    if cls.kind == "row_block":
        return _emit_triton_row_block(tp, cls, kname, eff_sched)
    if cls.kind == "gemm":
        return _emit_triton_gemm(tp, cls, kname, eff_sched)
    if cls.kind == "attention":
        return _emit_triton_attention(tp, cls, kname, eff_sched)
    if cls.kind == "streaming_contract_fold":
        return _emit_triton_streaming_contract_fold(tp, cls, kname, eff_sched)
    raise BeanCompileError(f"Unsupported Triton classification {cls.kind!r}")


_TRITON_CALLABLE_CACHE: Dict[str, Callable[..., Any]] = {}


def compile_triton_callable(
    tp: TypedProgram,
    sched: Optional[Union[TritonSchedule, ScheduleIR]] = None,
    *,
    kernel_name: Optional[str] = None,
) -> Callable[..., Any]:
    """Emit, persist to a module file (required by Triton's `@triton.jit` source inspection),
    import, and return the executable `run_<name>(...)` launcher callable."""
    kname = re.sub(r"[^A-Za-z0-9_]", "_", kernel_name or tp.program.name)
    if not kname or kname[0].isdigit():
        kname = f"k_{kname}"
    src = emit_triton(tp, kernel_name=kname, sched=sched)
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()[:20]
    cache_key = f"{kname}_{digest}"
    if cache_key in _TRITON_CALLABLE_CACHE:
        return _TRITON_CALLABLE_CACHE[cache_key]

    cache_dir = Path(os.environ.get("BEAN_TRITON_CACHE_DIR", str(Path(tempfile.gettempdir()) / "bean_triton_cache")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"bean_triton_{cache_key}.py"
    if not mod_path.is_file():
        tmp_path = cache_dir / f".tmp_{os.getpid()}_{cache_key}.py"
        tmp_path.write_text(src, encoding="utf-8")
        os.replace(tmp_path, mod_path)

    mod_name = f"_bean_triton_mod_{cache_key}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise BeanCompileError(f"Failed to load generated Triton module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, f"run_{kname}")
    fn._triton_source = src
    fn._triton_file = str(mod_path)
    _TRITON_CALLABLE_CACHE[cache_key] = fn
    return fn


__all__ = [
    "TritonSchedule",
    "compile_triton_callable",
    "derive_triton_schedule_schema",
    "emit_triton",
    "verify_triton_strict",
]
