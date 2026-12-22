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
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from bean_ast import (
    AbsentExpr, BeanCompileError, BeanProgram, BinOp, ClampExpr, ContractExpr, Expr,
    GatherExpr, IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, Param, ParStmt,
    SafeIdxExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef,
)
from bean_lower import find_contracts_in_expr, find_contracts_in_stmt
from bean_sched import KnobSpec, ScheduleSchema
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
# 2. Pure AST-Structure Classifier (Zero Kernel-Name Checks!)
# ============================================================================

@dataclass
class _AstClassification:
    kind: str  # 'attention' | 'gemm' | 'streaming_contract_fold' | 'row_block' | 'elementwise'
    outer_pars: List[ParStmt]
    body_stmts: List[Stmt]
    folds: List[Tuple[LetStmt, TileFoldExpr, MonoidInfo]] = field(default_factory=list)
    contracts: List[ContractExpr] = field(default_factory=list)


def _unwrap_perfect_pars(stmts: List[Stmt]) -> Tuple[List[ParStmt], List[Stmt]]:
    """Unwrap nested single-statement `par` loops into `(outer_pars, inner_body)`."""
    pars: List[ParStmt] = []
    cur = stmts
    while len(cur) == 1 and isinstance(cur[0], ParStmt):
        p = cur[0]
        pars.append(p)
        cur = p.body
    return pars, cur


def _find_folds_in_stmts(stmts: Sequence[Stmt], tp: TypedProgram) -> List[Tuple[LetStmt, TileFoldExpr, MonoidInfo]]:
    out: List[Tuple[LetStmt, TileFoldExpr, MonoidInfo]] = []
    for st in stmts:
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            minfo = tp.monoids.get(st.rhs.node_id) or parse_monoid_info(st.rhs.monoid)
            out.append((st, st.rhs, minfo))
    return out


def _classify_program(tp: TypedProgram) -> _AstClassification:
    """Classify a typed ML `BeanProgram` strictly from its AST structure."""
    if tp.program.is_algorithmic:
        raise BeanCompileError("Triton backend supports parallel ML BeanPrograms (not stateful algorithmic programs)")

    outer_pars, body = _unwrap_perfect_pars(tp.program.body)
    if not outer_pars:
        raise BeanCompileError(f"Program {tp.program.name!r} must have at least one outer `par` loop for Triton lowering")

    folds = _find_folds_in_stmts(body, tp)
    contracts: List[ContractExpr] = []
    for st in body:
        contracts.extend(find_contracts_in_stmt(st))

    if folds:
        # Check if any fold is OnlineSoftmax(D) with a contract (FlashAttention pattern)
        for _lst, fold, minfo in folds:
            f_contracts = find_contracts_in_expr(fold)
            if "OnlineSoftmax" in minfo.components and f_contracts:
                return _AstClassification("attention", outer_pars, body, folds, f_contracts)
        # Check if any fold contains a contract (Streaming Contract-Fold pattern, e.g. FLCE)
        for _lst, fold, _minfo in folds:
            f_contracts = find_contracts_in_expr(fold)
            if f_contracts:
                return _AstClassification("streaming_contract_fold", outer_pars, body, folds, f_contracts)
        # Non-contract row reductions / normalisations
        return _AstClassification("row_block", outer_pars, body, folds, [])

    if contracts:
        if len(outer_pars) < 2:
            raise BeanCompileError("Contraction kernel without tile_fold requires at least 2 nested outer `par` loops")
        return _AstClassification("gemm", outer_pars, body, [], contracts)

    # Check if body contains sibling inner `par` loops -> handle via row_block
    has_inner_par = any(isinstance(st, ParStmt) for st in body)
    if has_inner_par:
        return _AstClassification("row_block", outer_pars, body, [], [])

    return _AstClassification("elementwise", outer_pars, body, [], [])


def derive_triton_schedule_schema(tp: TypedProgram) -> ScheduleSchema:
    """Derive conditional Triton schedule knobs purely from `tp`'s AST structure."""
    cls = _classify_program(tp)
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
}

_BEAN_TO_TL_STR: Dict[str, str] = {
    "f32": "tl.float32",
    "f16": "tl.float16",
    "bf16": "tl.bfloat16",
    "i8": "tl.int8",
    "u8": "tl.uint8",
    "i32": "tl.int32",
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
        extra_lines: Optional[List[str]] = None,
        indent: str = "    ",
    ):
        self.tp = tp
        self.var_map = dict(var_map)
        self.mask_map = dict(mask_map or {})  # var_name -> mask expr when indexing uses that var
        self.default_mask = default_mask
        self.contract_map = dict(contract_map or {})
        self.vec_var_map = dict(vec_var_map or {})  # local vector name -> triton var
        self.extra_lines = extra_lines if extra_lines is not None else []
        self.indent = indent
        self._tmp = 0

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
        if not masks and self.default_mask is not None:
            return self.default_mask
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
            other_lit = "0" if param.dtype in ("i32", "i8", "u8", "i4x2") else "0.0"
            if m is not None:
                ld = f"tl.load({e.tensor}_ptr + ({off}), mask=({m}), other={other_lit})"
            else:
                ld = f"tl.load({e.tensor}_ptr + ({off}))"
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
            if op == "f16":
                return f"tl.cast(tl.cast({ac}, tl.float16), tl.float32)"
            if op == "bf16":
                return f"tl.cast(tl.cast({ac}, tl.bfloat16), tl.float32)"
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


def _collect_atomic_output_names(stmts: Sequence[Stmt]) -> Set[str]:
    out: Set[str] = set()
    for st in stmts:
        if isinstance(st, ParStmt):
            out.update(_collect_atomic_output_names(st.body))
        elif isinstance(st, StoreStmt) and st.is_atomic:
            out.add(st.target)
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
            l_args.append(f"_{p.name}_c")
        else:
            k_params.append(p.name)
            l_args.append(f"int({p.name})" if p.dtype == "i32" else f"float({p.name})")
    for p in tp.program.outputs:
        k_params.append(f"{p.name}_ptr")
        l_args.append(p.name)
    for d in tp.dims:
        k_params.append(d)
        l_args.append(d)
    for cp in constexpr_params:
        k_params.append(f"{cp}: tl.constexpr")
    return k_params, l_args


def _emit_launcher_prolog(tp: TypedProgram, fn_name: str, atomic_outs: Set[str]) -> List[str]:
    prog = tp.program
    sig_parts: List[str] = []
    for p in prog.inputs:
        if p.shape:
            sig_parts.append(f"{p.name}: torch.Tensor")
        else:
            sig_parts.append(f"{p.name}: {'int' if p.dtype == 'i32' else 'float'}")
    lines = [
        f"def run_{fn_name}({', '.join(sig_parts)}):",
        f'    """Experimental Triton launcher for Bean kernel `{prog.name}`."""',
    ]
    bound_dims: Set[str] = set()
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
    lines.append(f"    _dev = _{first_t}_c.device" if first_t else "    _dev = torch.device('cuda')")

    for p in prog.outputs:
        shape_s = "(" + ", ".join(s if s.isdigit() else s for s in p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        dt_s = _BEAN_TO_TORCH_STR[p.dtype]
        alloc = "torch.zeros" if p.name in atomic_outs else "torch.empty"
        lines.append(f"    {p.name} = {alloc}({shape_s}, dtype={dt_s}, device=_dev)")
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
    atomic_outs = _collect_atomic_output_names(tp.program.body)
    k_params, l_args = _emit_kernel_param_list(tp, ["BLOCK_SIZE"])
    pars = cls.outer_pars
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
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    pid = tl.program_id(0)",
        "    flat_idx = tl.cast(pid, tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)",
        f"    total = {total_expr}",
        "    mask = flat_idx < total",
        "    _rem = flat_idx",
    ]

    # Decode multi-dimensional par indices from flat_idx (innermost first)
    var_map: Dict[str, str] = {}
    mask_map: Dict[str, str] = {}
    for idx_i in range(len(pars) - 1, -1, -1):
        p = pars[idx_i]
        if idx_i == 0:
            lines.append(f"    {p.var} = tl.cast(_rem, tl.int32)")
        else:
            lines.append(f"    {p.var} = tl.cast(_rem % tl.cast({p.bound}, tl.int64), tl.int32)")
            lines.append(f"    _rem = _rem // tl.cast({p.bound}, tl.int64)")
        var_map[p.var] = p.var
        mask_map[p.var] = "mask"

    em = _TritonExprEmitter(tp, var_map, mask_map=mask_map, default_mask="mask", extra_lines=lines, indent="    ")
    for st in cls.body_stmts:
        if isinstance(st, LetStmt):
            val_c = em.emit(st.rhs)
            lines.append(f"    {st.targets[0]} = {val_c}")
            em.var_map[st.targets[0]] = st.targets[0]
        elif isinstance(st, StoreStmt):
            out_p = tp.output_map[st.target]
            off = em._emit_flat_offset(out_p.shape, st.indices)
            val_c = em.emit(st.rhs)
            if st.is_atomic:
                lines.append(
                    f"    tl.atomic_add({st.target}_ptr + ({off}), "
                    f"tl.cast({val_c}, {st.target}_ptr.dtype.element_ty), mask=mask)"
                )
            else:
                lines.append(
                    f"    tl.store({st.target}_ptr + ({off}), "
                    f"tl.cast({val_c}, {st.target}_ptr.dtype.element_ty), mask=mask)"
                )
        else:
            raise BeanCompileError(f"Triton elementwise emitter unsupported stmt {type(st).__name__}")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, atomic_outs))
    lines.append(f"    _total = {host_total}")
    lines.append("    if _total > 0:")
    lines.append(f"        _bs = {int(sched.block_size)}")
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
    atomic_outs = _collect_atomic_output_names(tp.program.body)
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
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    _row_pid = tl.cast(tl.program_id(0), tl.int64)",
        "    _rem = _row_pid",
    ]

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
            if st.is_atomic:
                lines.append(f"    tl.atomic_add({st.target}_ptr + ({off}), tl.cast({vc}, {st.target}_ptr.dtype.element_ty))")
            else:
                lines.append(f"    tl.store({st.target}_ptr + ({off}), tl.cast({vc}, {st.target}_ptr.dtype.element_ty))")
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
            )
            for ist in inner_body:
                if isinstance(ist, LetStmt):
                    vc = in_em.emit(ist.rhs)
                    lines.append(f"        _{pid_tag}_{ist.targets[0]} = {vc}")
                    in_em.var_map[ist.targets[0]] = f"_{pid_tag}_{ist.targets[0]}"
                elif isinstance(ist, StoreStmt):
                    out_p = tp.output_map[ist.target]
                    off = in_em._emit_flat_offset(out_p.shape, ist.indices)
                    vc = in_em.emit(ist.rhs)
                    if ist.is_atomic:
                        lines.append(
                            f"        tl.atomic_add({ist.target}_ptr + ({off}), "
                            f"tl.cast({vc}, {ist.target}_ptr.dtype.element_ty), mask=_{pid_tag}_mask)"
                        )
                    else:
                        lines.append(
                            f"        tl.store({ist.target}_ptr + ({off}), "
                            f"tl.cast({vc}, {ist.target}_ptr.dtype.element_ty), mask=_{pid_tag}_mask)"
                        )
                else:
                    raise BeanCompileError(f"Triton row-block inner par unsupported stmt {type(ist).__name__}")
        else:
            raise BeanCompileError(f"Triton row-block emitter unsupported stmt {type(st).__name__}")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, atomic_outs))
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
# 7. Class 4: Generic 2D GEMM & Linear+Epilogue Emitter (`tl.dot`)
# ============================================================================

def _emit_triton_gemm(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    atomic_outs = _collect_atomic_output_names(tp.program.body)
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
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    pid_m = tl.program_id(0)",
        "    pid_n = tl.program_id(1)",
        "    pid_b = tl.cast(tl.program_id(2), tl.int64)",
    ]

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

    # Emit tiled `tl.dot` loop for EVERY ContractExpr in the body
    contract_map: Dict[str, str] = {}
    for c_expr in cls.contracts:
        cinfo = tp.contracts[c_expr.node_id]
        cid = c_expr.node_id
        lhs_p = tp.input_map[cinfo.lhs_tensor]
        rhs_p = tp.input_map[cinfo.rhs_tensor]
        k_dim = cinfo.k_dim

        # Determine which side uses par_m vs par_n
        lhs_vars: Set[str] = set()
        for ix in cinfo.lhs_prefix_exprs:
            lhs_vars.update(_collect_free_vars(ix))
        rhs_vars: Set[str] = set()
        for ix in cinfo.rhs_prefix_exprs:
            rhs_vars.update(_collect_free_vars(ix))
        swapped = (par_n.var in lhs_vars and par_m.var in rhs_vars and par_m.var not in lhs_vars)

        # Build scalar/1D index expressions for row prefix of LHS and RHS,
        # using coalesced 2D loads along the contiguous axis for BOTH trailing-K and non-trailing-K!
        a_row_var = par_n.var if swapped else par_m.var
        b_row_var = par_m.var if swapped else par_n.var
        a_offs_nm = "offs_n" if swapped else "offs_m"
        b_offs_nm = "offs_m" if swapped else "offs_n"
        a_mask_nm = "mask_n" if swapped else "mask_m"
        b_mask_nm = "mask_m" if swapped else "mask_n"
        a_blk_nm = "BLOCK_N" if swapped else "BLOCK_M"
        b_blk_nm = "BLOCK_M" if swapped else "BLOCK_N"
        acc_shape = "[BLOCK_N, BLOCK_M]" if swapped else "[BLOCK_M, BLOCK_N]"

        a_k_axis = cinfo.lhs_k_axis_resolved
        b_k_axis = cinfo.rhs_k_axis_resolved
        a_k_trailing = cinfo.lhs_is_k_trailing
        b_k_trailing = cinfo.rhs_is_k_trailing

        a_row_map = dict(base_var_map)
        b_row_map = dict(base_var_map)
        if a_k_trailing:
            a_row_map[a_row_var] = f"{a_offs_nm}[:, None]"
            a_k_expr = f"_{cid}_ok[None, :]"
            a_load_mask = f"({a_mask_nm}[:, None] & _{cid}_mk[None, :])"
            a_bcast_zero = f"tl.zeros([{a_blk_nm}, 1], dtype=tl.int64)" if a_row_var not in lhs_vars else None
        else:
            a_row_map[a_row_var] = f"{a_offs_nm}[None, :]"
            a_k_expr = f"_{cid}_ok[:, None]"
            a_load_mask = f"(_{cid}_mk[:, None] & {a_mask_nm}[None, :])"
            a_bcast_zero = f"tl.zeros([1, {a_blk_nm}], dtype=tl.int64)" if a_row_var not in lhs_vars else None

        if b_k_trailing:
            b_row_map[b_row_var] = f"{b_offs_nm}[:, None]"
            b_k_expr = f"_{cid}_ok[None, :]"
            b_load_mask = f"({b_mask_nm}[:, None] & _{cid}_mk[None, :])"
            b_bcast_zero = f"tl.zeros([{b_blk_nm}, 1], dtype=tl.int64)" if b_row_var not in rhs_vars else None
        else:
            b_row_map[b_row_var] = f"{b_offs_nm}[None, :]"
            b_k_expr = f"_{cid}_ok[:, None]"
            b_load_mask = f"(_{cid}_mk[:, None] & {b_mask_nm}[None, :])"
            b_bcast_zero = f"tl.zeros([1, {b_blk_nm}], dtype=tl.int64)" if b_row_var not in rhs_vars else None

        a_em = _TritonExprEmitter(tp, a_row_map, extra_lines=lines, indent="        ")
        b_em = _TritonExprEmitter(tp, b_row_map, extra_lines=lines, indent="        ")

        lines.append(f"    _acc_{cid} = tl.zeros({acc_shape}, dtype=tl.float32)")
        lines.append(f"    for _{cid}_k0 in range(0, {k_dim}, BLOCK_K):")
        lines.append(f"        _{cid}_ok = _{cid}_k0 + tl.arange(0, BLOCK_K)")
        lines.append(f"        _{cid}_mk = _{cid}_ok < {k_dim}")

        a_non_k = [a_em.emit(ix) for ix in cinfo.lhs_prefix_exprs]
        b_non_k = [b_em.emit(ix) for ix in cinfo.rhs_prefix_exprs]
        a_idxs = a_non_k[:a_k_axis] + [a_k_expr] + a_non_k[a_k_axis:]
        b_idxs = b_non_k[:b_k_axis] + [b_k_expr] + b_non_k[b_k_axis:]
        a_off = _triton_flat_offset(lhs_p.shape, a_idxs)
        b_off = _triton_flat_offset(rhs_p.shape, b_idxs)
        if a_bcast_zero is not None:
            a_off = f"(({a_off}) + {a_bcast_zero})"
        if b_bcast_zero is not None:
            b_off = f"(({b_off}) + {b_bcast_zero})"

        lines.append(
            f"        _{cid}_a = tl.load({lhs_p.name}_ptr + ({a_off}), "
            f"mask={a_load_mask}, other=0.0)"
        )
        lines.append(
            f"        _{cid}_b = tl.load({rhs_p.name}_ptr + ({b_off}), "
            f"mask={b_load_mask}, other=0.0)"
        )
        a_dot_raw = f"_{cid}_a" if a_k_trailing else f"tl.trans(_{cid}_a)"
        b_dot_raw = f"tl.trans(_{cid}_b)" if b_k_trailing else f"_{cid}_b"
        # Native Tensor Core bf16/f16 dot with fp32 accum, or IEEE fp32 dot
        if lhs_p.dtype == rhs_p.dtype and lhs_p.dtype in ("bf16", "f16"):
            lines.append(
                f"        _acc_{cid} = tl.dot({a_dot_raw}, {b_dot_raw}, acc=_acc_{cid}, out_dtype=tl.float32)"
            )
        else:
            lines.append(
                f"        _acc_{cid} = tl.dot(tl.cast({a_dot_raw}, tl.float32), "
                f"tl.cast({b_dot_raw}, tl.float32), acc=_acc_{cid}, "
                f"input_precision='ieee', out_dtype=tl.float32)"
            )

        if swapped:
            lines.append(f"    _c_{cid} = tl.trans(_acc_{cid})")
            contract_map[cid] = f"_c_{cid}"
        else:
            contract_map[cid] = f"_acc_{cid}"

    # Emit epilogue statements over [BLOCK_M, BLOCK_N] tile
    ep_var_map = dict(base_var_map)
    ep_var_map[par_m.var] = "offs_m[:, None]"
    ep_var_map[par_n.var] = "offs_n[None, :]"
    ep_mask_map = {
        par_m.var: "mask_m[:, None]",
        par_n.var: "mask_n[None, :]",
    }
    ep_em = _TritonExprEmitter(
        tp,
        ep_var_map,
        mask_map=ep_mask_map,
        default_mask="mask_mn",
        contract_map=contract_map,
        extra_lines=lines,
        indent="    ",
    )
    for st in cls.body_stmts:
        if isinstance(st, LetStmt):
            vc = ep_em.emit(st.rhs)
            lines.append(f"    {st.targets[0]} = {vc}")
            ep_em.var_map[st.targets[0]] = st.targets[0]
        elif isinstance(st, StoreStmt):
            out_p = tp.output_map[st.target]
            off = ep_em._emit_flat_offset(out_p.shape, st.indices)
            vc = ep_em.emit(st.rhs)
            sm = ep_em._combined_mask_for_indices(st.indices) or "mask_mn"
            if st.is_atomic:
                lines.append(
                    f"    tl.atomic_add({st.target}_ptr + ({off}), "
                    f"tl.cast({vc}, {st.target}_ptr.dtype.element_ty), mask=({sm}))"
                )
            else:
                lines.append(
                    f"    tl.store({st.target}_ptr + ({off}), "
                    f"tl.cast({vc}, {st.target}_ptr.dtype.element_ty), mask=({sm}))"
                )
        else:
            raise BeanCompileError(f"Triton GEMM epilogue unsupported stmt {type(st).__name__}")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, atomic_outs))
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
# 8. Class 5: Generic FlashAttention (`OnlineSoftmax(D)` + `tl.dot`) Emitter
# ============================================================================

def _emit_triton_attention(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    atomic_outs = _collect_atomic_output_names(tp.program.body)
    batch_pars = cls.outer_pars[:-1]
    par_q = cls.outer_pars[-1]

    # Locate the OnlineSoftmax(D) fold
    attn_let, attn_fold, attn_monoid = next(
        (lst, fld, mi) for (lst, fld, mi) in cls.folds if "OnlineSoftmax" in mi.components
    )
    assert attn_monoid.vec_dim is not None
    d_dim = attn_monoid.vec_dim
    m_var, l_var, ovec_var = attn_let.targets[0], attn_let.targets[1], attn_let.targets[2]

    # Unwrap any outer `mask(cond, (lift_lse(score), V[..., :]), absent)` before unpacking the tuple!
    absent_lets: Dict[str, Expr] = {}
    for bst in attn_fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and _expr_contains_absent(bst.rhs, absent_lets):
            absent_lets[bst.targets[0]] = bst.rhs
    whole_act_cond, fold_res_unwrapped = _unwrap_absent_in_fold(attn_fold.result, absent_lets)
    if not isinstance(fold_res_unwrapped, TupleExpr) or len(fold_res_unwrapped.elems) != 2:
        raise BeanCompileError("Triton attention emitter requires OnlineSoftmax tuple `(lift_lse(score), V[..., :])`")
    score_res_e, v_res_raw = fold_res_unwrapped.elems[0], fold_res_unwrapped.elems[1]
    v_act_cond, v_res_e = _unwrap_absent_in_fold(v_res_raw, absent_lets)
    if not isinstance(v_res_e, IndexExpr) or v_res_e.indices[-1] is not None:
        raise BeanCompileError("Triton attention emitter requires V slice `V[..., :]` in OnlineSoftmax tuple")
    v_param = tp.input_map[v_res_e.tensor]

    # Primary QK^T contract inside the fold
    qk_contract = find_contracts_in_expr(attn_fold)[0]
    cinfo = tp.contracts[qk_contract.node_id]
    q_param = tp.input_map[cinfo.lhs_tensor]
    k_param = tp.input_map[cinfo.rhs_tensor]
    qk_d_dim = cinfo.k_dim

    k_params, l_args = _emit_kernel_param_list(tp, ["BLOCK_M", "BLOCK_N", "BLOCK_D", "BLOCK_DV"])

    lines: List[str] = [
        f'"""Experimental Triton kernel generated by Bean (Class: FlashAttention OnlineSoftmax via tl.dot)."""',
        "import torch",
        "import triton",
        "import triton.language as tl",
        "_libdev = tl.extra.cuda.libdevice",
        "",
        "",
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    pid_m = tl.program_id(0)",
        "    pid_b = tl.cast(tl.program_id(1), tl.int64)",
    ]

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
        "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)",
        f"    mask_m = offs_m < {par_q.bound}",
        "    offs_dk = tl.arange(0, BLOCK_D)",
        f"    mask_dk = offs_dk < {qk_d_dim}",
        "    offs_dv = tl.arange(0, BLOCK_DV)",
        f"    mask_dv = offs_dv < {d_dim}",
    ])
    pre_var_map[par_q.var] = "offs_m"

    # Emit any pre-fold let statements (e.g. kv_h = clamp_idx(floordiv(h, gqa_groups), H_kv), hs = head_scale[h])
    pre_em = _TritonExprEmitter(
        tp,
        pre_var_map,
        mask_map={par_q.var: "mask_m"},
        extra_lines=lines,
        indent="    ",
    )
    fold_stmt_idx = cls.body_stmts.index(attn_let)
    for st in cls.body_stmts[:fold_stmt_idx]:
        if isinstance(st, LetStmt):
            vc = pre_em.emit(st.rhs)
            lines.append(f"    {st.targets[0]} = {vc}")
            pre_em.var_map[st.targets[0]] = st.targets[0]
        else:
            raise BeanCompileError(f"Triton attention pre-fold unsupported stmt {type(st).__name__}")

    # Load Q tile [BLOCK_M, BLOCK_D]
    q_em = _TritonExprEmitter(
        tp,
        {**pre_em.var_map, par_q.var: "offs_m[:, None]"},
        mask_map={par_q.var: "mask_m[:, None]"},
        extra_lines=lines,
        indent="    ",
    )
    q_idxs = [q_em.emit(ix) for ix in cinfo.lhs_prefix_exprs] + ["offs_dk[None, :]"]
    q_off = _triton_flat_offset(q_param.shape, q_idxs)
    lines.append(
        f"    _q_tile = tl.load({q_param.name}_ptr + ({q_off}), "
        f"mask=(mask_m[:, None] & mask_dk[None, :]), other=0.0)"
    )

    # Online softmax accumulators
    lines.extend([
        f"    {m_var} = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)",
        f"    {l_var} = tl.zeros([BLOCK_M], dtype=tl.float32)",
        f"    {ovec_var} = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)",
        f"    for _kv0 in range(0, {attn_fold.bound}, BLOCK_N):",
        "        offs_n = _kv0 + tl.arange(0, BLOCK_N)",
        f"        mask_n = offs_n < {attn_fold.bound}",
    ])

    # Load K tile [BLOCK_N, BLOCK_D]
    k_em = _TritonExprEmitter(
        tp,
        {**pre_em.var_map, attn_fold.var: "offs_n[:, None]"},
        mask_map={attn_fold.var: "mask_n[:, None]"},
        extra_lines=lines,
        indent="        ",
    )
    k_idxs = [k_em.emit(ix) for ix in cinfo.rhs_prefix_exprs] + ["offs_dk[None, :]"]
    k_off = _triton_flat_offset(k_param.shape, k_idxs)
    lines.append(
        f"        _k_tile = tl.load({k_param.name}_ptr + ({k_off}), "
        f"mask=(mask_n[:, None] & mask_dk[None, :]), other=0.0)"
    )

    # QK^T via tl.dot!
    if q_param.dtype == k_param.dtype and q_param.dtype in ("bf16", "f16"):
        lines.append("        _qk = tl.dot(_q_tile, tl.trans(_k_tile), out_dtype=tl.float32)")
    else:
        lines.append(
            "        _qk = tl.dot(tl.cast(_q_tile, tl.float32), "
            "tl.trans(tl.cast(_k_tile, tl.float32)), input_precision='ieee', out_dtype=tl.float32)"
        )

    # Evaluate fold body lets & score expression over [BLOCK_M, BLOCK_N]
    fold_var_map = dict(pre_em.var_map)
    fold_var_map[par_q.var] = "offs_m[:, None]"
    fold_var_map[attn_fold.var] = "offs_n[None, :]"
    fold_em = _TritonExprEmitter(
        tp,
        fold_var_map,
        mask_map={par_q.var: "mask_m[:, None]", attn_fold.var: "mask_n[None, :]"},
        default_mask="(mask_m[:, None] & mask_n[None, :])",
        contract_map={qk_contract.node_id: "_qk"},
        extra_lines=lines,
        indent="        ",
    )
    for bst in attn_fold.body_stmts:
        if isinstance(bst, LetStmt):
            if len(bst.targets) == 1 and bst.targets[0] in absent_lets:
                continue
            vc = fold_em.emit(bst.rhs)
            lines.append(f"        _f_{bst.targets[0]} = {vc}")
            fold_em.var_map[bst.targets[0]] = f"_f_{bst.targets[0]}"

    score_act_cond, score_inner = _unwrap_absent_in_fold(score_res_e, absent_lets)
    act_cond = whole_act_cond
    for extra_c in (score_act_cond, v_act_cond):
        if extra_c is not None:
            act_cond = extra_c if act_cond is None else BinOp("&&", act_cond, extra_c)
    score_code = fold_em.emit(score_inner)
    if act_cond is not None:
        act_c = fold_em.emit(act_cond)
        valid_mn = f"(mask_n[None, :] & ({act_c}))"
    else:
        valid_mn = "mask_n[None, :]"

    lines.extend([
        f"        _s_valid = {valid_mn}",
        f"        _s_tile = tl.where(_s_valid, tl.cast({score_code}, tl.float32), -float('inf'))",
        "        _m_ij = tl.max(_s_tile, axis=1)",
        f"        _m_new = tl.maximum({m_var}, _m_ij)",
        "        _m_safe = tl.where(_m_new == -float('inf'), 0.0, _m_new)",
        f"        _alpha = tl.where({m_var} == -float('inf'), 0.0, tl.exp({m_var} - _m_safe))",
        "        _p = tl.where(_s_valid, tl.exp(_s_tile - _m_safe[:, None]), 0.0)",
        f"        {l_var} = {l_var} * _alpha + tl.sum(_p, axis=1)",
        f"        {ovec_var} = {ovec_var} * _alpha[:, None]",
    ])

    # Load V tile [BLOCK_N, BLOCK_DV] and accumulate PV via tl.dot!
    v_em = _TritonExprEmitter(
        tp,
        {**pre_em.var_map, attn_fold.var: "offs_n[:, None]"},
        mask_map={attn_fold.var: "mask_n[:, None]"},
        extra_lines=lines,
        indent="        ",
    )
    v_idxs = [v_em.emit(ix) for ix in v_res_e.indices[:-1] if ix is not None] + ["offs_dv[None, :]"]
    v_off = _triton_flat_offset(v_param.shape, v_idxs)
    lines.append(
        f"        _v_tile = tl.load({v_param.name}_ptr + ({v_off}), "
        f"mask=(mask_n[:, None] & mask_dv[None, :]), other=0.0)"
    )
    if v_param.dtype in ("bf16", "f16"):
        v_tl_dt = _BEAN_TO_TL_STR[v_param.dtype]
        lines.append(
            f"        {ovec_var} = tl.dot(tl.cast(_p, {v_tl_dt}), _v_tile, acc={ovec_var}, out_dtype=tl.float32)"
        )
    else:
        lines.append(
            f"        {ovec_var} = tl.dot(_p, tl.cast(_v_tile, tl.float32), acc={ovec_var}, "
            f"input_precision='ieee', out_dtype=tl.float32)"
        )
    lines.append(f"        {m_var} = _m_new")

    # Post-fold statements (scalar stores like LSE[b, h, q] AND inner `par d in 0..D` output stores like O[b, h, q, d])
    post_var_map = dict(pre_em.var_map)
    post_var_map[par_q.var] = "offs_m"
    post_var_map[m_var] = m_var
    post_var_map[l_var] = l_var

    for st in cls.body_stmts[fold_stmt_idx + 1:]:
        if isinstance(st, LetStmt):
            p_em = _TritonExprEmitter(
                tp, post_var_map, mask_map={par_q.var: "mask_m"}, default_mask="mask_m", extra_lines=lines, indent="    "
            )
            vc = p_em.emit(st.rhs)
            lines.append(f"    {st.targets[0]} = {vc}")
            post_var_map[st.targets[0]] = st.targets[0]
        elif isinstance(st, StoreStmt):
            p_em = _TritonExprEmitter(
                tp, post_var_map, mask_map={par_q.var: "mask_m"}, default_mask="mask_m", extra_lines=lines, indent="    "
            )
            out_p = tp.output_map[st.target]
            off = p_em._emit_flat_offset(out_p.shape, st.indices)
            vc = p_em.emit(st.rhs)
            lines.append(
                f"    tl.store({st.target}_ptr + ({off}), tl.cast({vc}, {st.target}_ptr.dtype.element_ty), mask=mask_m)"
            )
        elif isinstance(st, ParStmt):
            # Inner par d in 0..D over the vectorized [BLOCK_M, BLOCK_DV] tile!
            d_var = st.var
            tile_var_map: Dict[str, str] = {}
            for k_v, v_v in post_var_map.items():
                if k_v in (par_q.var, m_var, l_var):
                    tile_var_map[k_v] = f"({v_v})[:, None]"
                else:
                    tile_var_map[k_v] = v_v
            tile_var_map[d_var] = "offs_dv[None, :]"
            tile_em = _TritonExprEmitter(
                tp,
                tile_var_map,
                mask_map={par_q.var: "mask_m[:, None]", d_var: "mask_dv[None, :]"},
                default_mask="(mask_m[:, None] & mask_dv[None, :])",
                vec_var_map={ovec_var: ovec_var},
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
                    lines.append(
                        f"    tl.store({ist.target}_ptr + ({off}), "
                        f"tl.cast({vc}, {ist.target}_ptr.dtype.element_ty), "
                        f"mask=(mask_m[:, None] & mask_dv[None, :]))"
                    )
                else:
                    raise BeanCompileError(f"Triton attention inner par unsupported stmt {type(ist).__name__}")
        else:
            raise BeanCompileError(f"Triton attention post-fold unsupported stmt {type(st).__name__}")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, atomic_outs))
    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    bm = max(16, int(sched.block_m))
    bn = max(16, int(sched.block_n))
    lines.append(f"    _batch = {host_batch}")
    lines.append(f"    if _batch > 0 and {par_q.bound} > 0:")
    lines.append(f"        _bd = max(16, triton.next_power_of_2({qk_d_dim}))")
    lines.append(f"        _bdv = max(16, triton.next_power_of_2({d_dim}))")
    lines.append(f"        _grid = (triton.cdiv({par_q.bound}, {bm}), _batch)")
    lines.append(
        f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
        f"BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_D=_bd, BLOCK_DV=_bdv, "
        f"num_warps={int(sched.num_warps)}, num_stages={int(sched.num_stages)})"
    )
    lines.extend(_emit_launcher_return(tp))
    return "\n".join(lines)


# ============================================================================
# 9. Bonus Class: Streaming Contract-Fold Emitter (e.g., FLCE)
# ============================================================================

def _emit_triton_streaming_contract_fold(
    tp: TypedProgram,
    cls: _AstClassification,
    kernel_name: str,
    sched: TritonSchedule,
) -> str:
    atomic_outs = _collect_atomic_output_names(tp.program.body)
    batch_pars = cls.outer_pars[:-1]
    par_t = cls.outer_pars[-1]
    fold_let, fold, minfo = cls.folds[0]
    c_expr = find_contracts_in_expr(fold)[0]
    cinfo = tp.contracts[c_expr.node_id]
    lhs_p = tp.input_map[cinfo.lhs_tensor]
    rhs_p = tp.input_map[cinfo.rhs_tensor]
    k_dim = cinfo.k_dim

    k_params, l_args = _emit_kernel_param_list(tp, ["BLOCK_M", "BLOCK_N", "BLOCK_K"])
    lines: List[str] = [
        f'"""Experimental Triton kernel generated by Bean (Class: Streaming Contract-Fold via tl.dot)."""',
        "import torch",
        "import triton",
        "import triton.language as tl",
        "_libdev = tl.extra.cuda.libdevice",
        "",
        "",
        "@triton.jit",
        f"def _{kernel_name}_triton_kernel({', '.join(k_params)}):",
        "    pid_m = tl.program_id(0)",
        "    pid_b = tl.cast(tl.program_id(1), tl.int64)",
    ]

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
        "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)",
        f"    mask_m = offs_m < {par_t.bound}",
    ])
    pre_var_map[par_t.var] = "offs_m"

    # Initialize monoid states as [BLOCK_M] vectors
    pos = 0
    for comp in minfo.components:
        if comp == "Sum":
            lines.append(f"    {fold_let.targets[pos]} = tl.zeros([BLOCK_M], dtype=tl.float32)")
            pos += 1
        elif comp == "Max":
            lines.append(f"    {fold_let.targets[pos]} = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)")
            pos += 1
        elif comp == "OnlineLSE":
            lines.append(f"    {fold_let.targets[pos]} = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)")
            lines.append(f"    {fold_let.targets[pos + 1]} = tl.zeros([BLOCK_M], dtype=tl.float32)")
            pos += 2
        else:
            raise BeanCompileError(f"Triton streaming contract-fold unsupported monoid {comp!r}")

    lines.extend([
        f"    for _n0 in range(0, {fold.bound}, BLOCK_N):",
        "        offs_n = _n0 + tl.arange(0, BLOCK_N)",
        f"        mask_n = offs_n < {fold.bound}",
        "        _z_tile = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)",
        f"        for _k0 in range(0, {k_dim}, BLOCK_K):",
        "            offs_k = _k0 + tl.arange(0, BLOCK_K)",
        f"            mask_k = offs_k < {k_dim}",
    ])
    a_k_ax = cinfo.lhs_k_axis_resolved
    b_k_ax = cinfo.rhs_k_axis_resolved
    a_k_tr = cinfo.lhs_is_k_trailing
    b_k_tr = cinfo.rhs_is_k_trailing
    a_em = _TritonExprEmitter(
        tp,
        {**pre_var_map, par_t.var: "offs_m[:, None]" if a_k_tr else "offs_m[None, :]"},
        extra_lines=lines,
        indent="            ",
    )
    b_em = _TritonExprEmitter(
        tp,
        {**pre_var_map, fold.var: "offs_n[:, None]" if b_k_tr else "offs_n[None, :]"},
        extra_lines=lines,
        indent="            ",
    )
    a_nk = [a_em.emit(ix) for ix in cinfo.lhs_prefix_exprs]
    b_nk = [b_em.emit(ix) for ix in cinfo.rhs_prefix_exprs]
    a_idxs = a_nk[:a_k_ax] + ["offs_k[None, :]" if a_k_tr else "offs_k[:, None]"] + a_nk[a_k_ax:]
    b_idxs = b_nk[:b_k_ax] + ["offs_k[None, :]" if b_k_tr else "offs_k[:, None]"] + b_nk[b_k_ax:]
    a_off = _triton_flat_offset(lhs_p.shape, a_idxs)
    b_off = _triton_flat_offset(rhs_p.shape, b_idxs)
    a_msk = "(mask_m[:, None] & mask_k[None, :])" if a_k_tr else "(mask_k[:, None] & mask_m[None, :])"
    b_msk = "(mask_n[:, None] & mask_k[None, :])" if b_k_tr else "(mask_k[:, None] & mask_n[None, :])"
    lines.append(f"            _a_t = tl.load({lhs_p.name}_ptr + ({a_off}), mask={a_msk}, other=0.0)")
    lines.append(f"            _b_t = tl.load({rhs_p.name}_ptr + ({b_off}), mask={b_msk}, other=0.0)")
    a_dot = "_a_t" if a_k_tr else "tl.trans(_a_t)"
    b_dot = "tl.trans(_b_t)" if b_k_tr else "_b_t"
    if lhs_p.dtype == rhs_p.dtype and lhs_p.dtype in ("bf16", "f16"):
        lines.append(f"            _z_tile = tl.dot({a_dot}, {b_dot}, acc=_z_tile, out_dtype=tl.float32)")
    else:
        lines.append(
            f"            _z_tile = tl.dot(tl.cast({a_dot}, tl.float32), tl.cast({b_dot}, tl.float32), "
            f"acc=_z_tile, input_precision='ieee', out_dtype=tl.float32)"
        )

    f_em = _TritonExprEmitter(
        tp,
        {**pre_var_map, par_t.var: "offs_m[:, None]", fold.var: "offs_n[None, :]"},
        mask_map={par_t.var: "mask_m[:, None]", fold.var: "mask_n[None, :]"},
        default_mask="(mask_m[:, None] & mask_n[None, :])",
        contract_map={c_expr.node_id: "_z_tile"},
        extra_lines=lines,
        indent="        ",
    )
    for bst in fold.body_stmts:
        if isinstance(bst, LetStmt):
            vc = f_em.emit(bst.rhs)
            lines.append(f"        _f_{bst.targets[0]} = {vc}")
            f_em.var_map[bst.targets[0]] = f"_f_{bst.targets[0]}"

    comp_inputs = [fold.result] if minfo.input_arity == 1 else list(fold.result.elems)  # type: ignore[attr-defined]
    pos = 0
    for ci, comp in enumerate(minfo.components):
        vc = f_em.emit(comp_inputs[ci])
        lines.append(f"        _cv{ci} = tl.cast({vc}, tl.float32) + tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)")
        if comp == "Sum":
            lines.append(f"        {fold_let.targets[pos]} = {fold_let.targets[pos]} + tl.sum(tl.where(mask_n[None, :], _cv{ci}, 0.0), axis=1)")
            pos += 1
        elif comp == "Max":
            lines.append(f"        {fold_let.targets[pos]} = tl.maximum({fold_let.targets[pos]}, tl.max(tl.where(mask_n[None, :], _cv{ci}, -float('inf')), axis=1))")
            pos += 1
        elif comp == "OnlineLSE":
            mv, lv = fold_let.targets[pos], fold_let.targets[pos + 1]
            lines.append(f"        _bm{ci} = tl.max(tl.where(mask_n[None, :], _cv{ci}, -float('inf')), axis=1)")
            lines.append(f"        _nm{ci} = tl.maximum({mv}, _bm{ci})")
            lines.append(f"        _sm{ci} = tl.where(_nm{ci} == -float('inf'), 0.0, _nm{ci})")
            lines.append(f"        _al{ci} = tl.where({mv} == -float('inf'), 0.0, tl.exp({mv} - _sm{ci}))")
            lines.append(f"        _bl{ci} = tl.sum(tl.where(mask_n[None, :], tl.exp(_cv{ci} - _sm{ci}[:, None]), 0.0), axis=1)")
            lines.append(f"        {lv} = {lv} * _al{ci} + _bl{ci}")
            lines.append(f"        {mv} = _nm{ci}")
            pos += 2

    post_var_map = dict(pre_var_map)
    for tgt in fold_let.targets:
        post_var_map[tgt] = tgt
    fold_idx = cls.body_stmts.index(fold_let)
    post_em = _TritonExprEmitter(
        tp, post_var_map, mask_map={par_t.var: "mask_m"}, default_mask="mask_m", extra_lines=lines, indent="    "
    )
    for st in cls.body_stmts[fold_idx + 1:]:
        if isinstance(st, LetStmt):
            vc = post_em.emit(st.rhs)
            lines.append(f"    {st.targets[0]} = {vc}")
            post_em.var_map[st.targets[0]] = st.targets[0]
        elif isinstance(st, StoreStmt):
            out_p = tp.output_map[st.target]
            off = post_em._emit_flat_offset(out_p.shape, st.indices)
            vc = post_em.emit(st.rhs)
            lines.append(
                f"    tl.store({st.target}_ptr + ({off}), tl.cast({vc}, {st.target}_ptr.dtype.element_ty), mask=mask_m)"
            )
        else:
            raise BeanCompileError(f"Triton streaming contract-fold post-fold unsupported stmt {type(st).__name__}")

    lines.extend(["", ""])
    lines.extend(_emit_launcher_prolog(tp, kernel_name, atomic_outs))
    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    bm = max(16, int(sched.block_m))
    bn = max(16, int(sched.block_n))
    bk = max(16, int(sched.block_k))
    lines.append(f"    _batch = {host_batch}")
    lines.append(f"    if _batch > 0 and {par_t.bound} > 0:")
    lines.append(f"        _grid = (triton.cdiv({par_t.bound}, {bm}), _batch)")
    lines.append(
        f"        _{kernel_name}_triton_kernel[_grid]({', '.join(l_args)}, "
        f"BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_K={bk}, "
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
    sched: Optional[TritonSchedule] = None,
) -> str:
    """Emit standalone, clean, executable `@triton.jit` Python source + launcher `run_<name>(...)`."""
    kname = re.sub(r"[^A-Za-z0-9_]", "_", kernel_name or tp.program.name)
    if not kname or kname[0].isdigit():
        kname = f"k_{kname}"
    eff_sched = sched if sched is not None else TritonSchedule()
    cls = _classify_program(tp)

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
    sched: Optional[TritonSchedule] = None,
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
