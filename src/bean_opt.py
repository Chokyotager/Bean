"""Semantics-Preserving Optimizer & Canonicaliser for Bean (Preserving Original Genomes).

Provides non-destructive, semantics-preserving:
  1. Constant Folding & Lexical Constant Propagation (preserving exact domain faults!)
  2. Unreachable Branch Elimination (capture-avoiding `if` splicing, `mask` folding, dead-branch pruning)
  3. Dead-Code Elimination (backward liveness over ML/algorithmic AST, bytecode, and KernelIR)
  4. Canonicalisation (algebraic identities, canonical comparison orientation, commutative operand
     ordering, alpha-renaming, node-ID normalization, and semantic canonical hashing)

CRITICAL INVARIANT — Original Genome Preservation:
  All passes are strictly non-destructive. Raw `.gbean` byte genomes, schedule bytes,
  original `BeanProgram` ASTs, and original `CompiledBytecode` objects are NEVER mutated
  in-place; every optimizer entry point returns a paired artifact retaining the bit-exact
  original genome alongside the optimized and canonical forms.
"""

from __future__ import annotations
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    AbsentExpr, BeanCompileError, BeanProgram, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr, ContractExpr, ContractSp24Expr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr,
    OracleDecl, OuterExpr, Param, ParStmt, PermuteExpr, PopOpExpr, RandExpr, SafeIdxExpr,
    ScanFoldExpr, SliceRange, SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef, WhileTileStmt,
)
from bean_typecheck import TypedProgram, typecheck_program
from bean_gbean import GBeanFile
from bean_kir import (
    KArrayRef, KAssign, KAvx2DotAccum, KBinOp, KBlockReduce, KCtaBarrier,
    KDeclArray, KDeclScalar, KDeclSmem, KEarlyReturn, KExpr, KFma, KIf, KLetExpr,
    KLit, KLoadGmem, KLoadSmem, KLoop, KMonoidCombine, KMonoidInit,
    KOracleCall, KPopOp, KRand, KSafeIdx, KSelect, KStmt, KStoreGmem,
    KStoreSmem, KTcMmaTile, KUnOp, KVar, KVecLoadPack, KVecStorePack,
    KWarpReduce, KernelModule,
)
from bean_alg_isa import (
    BOUND_D, BOUND_P, INIT_F_CONSTS, MAX_B_REGS, MAX_F_REGS, MAX_I_REGS,
    MAX_IDX_REGS, OP_BINOP_F, OP_CAST_CONST, OP_CMP_B, OP_ELSE, OP_END_BLOCK,
    OP_ENTER_FOR, OP_ENTER_IF, OP_GATHER, OP_LOGIC_MASK, OP_ORACLE_EVAL,
    OP_POP_OP, OP_RAND_F, OP_SAFE_IDX, OP_SCATTER, OP_STORE_OUT, OP_UNOP_F,
    T_BEST_X, T_FIT, T_INIT_POP, T_OUT_X, T_POP, T_TRIAL,
    CompiledBytecode, VMInstr, decode_algorithmic_bytecode,
)


# Canonical Bean AST boolean constants (matches bean_alg_isa & bean_typecheck)
def _make_true_expr() -> Expr:
    return BinOp("==", NumLit(0.0), NumLit(0.0))


def _make_false_expr() -> Expr:
    return BinOp("!=", NumLit(0.0), NumLit(0.0))


def _is_canonical_true(e: Expr) -> bool:
    return (
        isinstance(e, BinOp) and e.op == "=="
        and isinstance(e.lhs, NumLit) and isinstance(e.rhs, NumLit)
        and e.lhs.value == 0.0 and e.rhs.value == 0.0
    )


def _is_canonical_false(e: Expr) -> bool:
    return (
        isinstance(e, BinOp) and e.op == "!="
        and isinstance(e.lhs, NumLit) and isinstance(e.rhs, NumLit)
        and e.lhs.value == 0.0 and e.rhs.value == 0.0
    )


# ============================================================================
# Configuration, Statistics & Genome-Preserving Result Artifacts
# ============================================================================

@dataclass(frozen=True)
class OptConfig:
    """Controls semantics-preserving optimization and canonicalisation passes."""

    constant_folding: bool = True
    unreachable_branch_elim: bool = True
    dead_code_elim: bool = True
    canonicalize: bool = True
    preserve_faults: bool = True
    fold_transcendentals: bool = True
    fold_low_precision: bool = False
    max_rounds: int = 16


@dataclass
class OptimizationStats:
    """Counters summarizing transformations applied during optimization."""

    constants_folded: int = 0
    identities_simplified: int = 0
    unreachable_branches_eliminated: int = 0
    dead_lets_eliminated: int = 0
    dead_stmts_eliminated: int = 0
    dead_loops_eliminated: int = 0
    commutative_normalizations: int = 0
    comparison_normalizations: int = 0
    dead_vm_instrs_eliminated: int = 0
    unreachable_vm_branches_eliminated: int = 0
    folded_vm_instrs: int = 0
    dead_kir_decls_eliminated: int = 0
    unreachable_kir_branches_eliminated: int = 0
    folded_kir_exprs: int = 0
    rounds: int = 0

    @property
    def total_changes(self) -> int:
        return (
            self.constants_folded
            + self.identities_simplified
            + self.unreachable_branches_eliminated
            + self.dead_lets_eliminated
            + self.dead_stmts_eliminated
            + self.dead_loops_eliminated
            + self.commutative_normalizations
            + self.comparison_normalizations
            + self.dead_vm_instrs_eliminated
            + self.unreachable_vm_branches_eliminated
            + self.folded_vm_instrs
            + self.dead_kir_decls_eliminated
            + self.unreachable_kir_branches_eliminated
            + self.folded_kir_exprs
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "constants_folded": self.constants_folded,
            "identities_simplified": self.identities_simplified,
            "unreachable_branches_eliminated": self.unreachable_branches_eliminated,
            "dead_lets_eliminated": self.dead_lets_eliminated,
            "dead_stmts_eliminated": self.dead_stmts_eliminated,
            "dead_loops_eliminated": self.dead_loops_eliminated,
            "commutative_normalizations": self.commutative_normalizations,
            "comparison_normalizations": self.comparison_normalizations,
            "dead_vm_instrs_eliminated": self.dead_vm_instrs_eliminated,
            "unreachable_vm_branches_eliminated": self.unreachable_vm_branches_eliminated,
            "folded_vm_instrs": self.folded_vm_instrs,
            "dead_kir_decls_eliminated": self.dead_kir_decls_eliminated,
            "unreachable_kir_branches_eliminated": self.unreachable_kir_branches_eliminated,
            "folded_kir_exprs": self.folded_kir_exprs,
            "rounds": self.rounds,
        }


@dataclass(frozen=True)
class OptimizedProgram:
    """Non-destructive optimization result retaining original program and optional raw genome."""

    original_program: BeanProgram
    optimized_program: BeanProgram
    canonical_program: BeanProgram
    canonical_hash: str
    stats: OptimizationStats
    original_genome: Optional[Tuple[int, ...]] = None
    original_schedules: Dict[str, Tuple[int, ...]] = field(default_factory=dict)

    @property
    def genome_preserved(self) -> bool:
        return True


@dataclass(frozen=True)
class OptimizedBytecode:
    """Non-destructive bytecode optimization result retaining raw genome & original bytecode."""

    original_genes: Tuple[int, ...]
    original_bytecode: CompiledBytecode
    optimized_bytecode: CompiledBytecode
    canonical_hash: str
    stats: OptimizationStats


@dataclass(frozen=True)
class OptimizedGBean:
    """Non-destructive optimization bundle for a `.gbean` file, preserving bit-exact genes."""

    original_gbean: GBeanFile
    original_genes: Tuple[int, ...]
    original_schedules: Dict[str, Tuple[int, ...]]
    program_result: OptimizedProgram
    bytecode_result: Optional[OptimizedBytecode] = None

    @property
    def optimized_program(self) -> BeanProgram:
        return self.program_result.optimized_program

    @property
    def canonical_program(self) -> BeanProgram:
        return self.program_result.canonical_program

    @property
    def canonical_hash(self) -> str:
        return self.program_result.canonical_hash


# ============================================================================
# Purity, Totality & Static Constant Evaluation Helpers (AST)
# ============================================================================

def _norm_zero(v: float) -> float:
    return 0.0 if v == 0.0 else float(v)


def _eval_const_num(e: Expr) -> Optional[float]:
    if isinstance(e, NumLit) and math.isfinite(e.value):
        return float(e.value)
    return None


def _eval_const_int(e: Expr) -> Optional[int]:
    if isinstance(e, NumLit) and math.isfinite(e.value):
        return int(e.value)
    if isinstance(e, UnaryOp):
        if e.op == "i32":
            return _eval_const_int(e.arg)
        if e.op == "u32":
            iv = _eval_const_int(e.arg)
            return None if iv is None else (iv & 0xFFFFFFFF)
        if e.op == "-":
            iv = _eval_const_int(e.arg)
            return None if iv is None else -iv
    return None


def _eval_bitop_const(op: str, ivs: List[int]) -> Optional[int]:
    if op == "bfe" and len(ivs) == 3:
        xv = ivs[0] & 0xFFFFFFFF
        pv = ivs[1] & 31
        wv = max(0, min(32, ivs[2]))
        if wv == 0:
            return 0
        wmask = 0xFFFFFFFF if wv >= 32 else ((1 << wv) - 1)
        return (xv >> pv) & wmask
    if op == "bfi" and len(ivs) == 4:
        dv = ivs[0] & 0xFFFFFFFF
        sv = ivs[1] & 0xFFFFFFFF
        pv = ivs[2] & 31
        wv = max(0, min(32, ivs[3]))
        if wv == 0:
            return dv
        wmask = 0xFFFFFFFF if wv >= 32 else ((1 << wv) - 1)
        fmask = (wmask << pv) & 0xFFFFFFFF
        return (dv & (~fmask & 0xFFFFFFFF)) | (((sv & wmask) << pv) & 0xFFFFFFFF)
    if op == "fshl" and len(ivs) == 3:
        hi = ivs[0] & 0xFFFFFFFF
        lo = ivs[1] & 0xFFFFFFFF
        sh = ivs[2] & 31
        return ((((hi << 32) | lo) << sh) >> 32) & 0xFFFFFFFF
    if op == "fshr" and len(ivs) == 3:
        hi = ivs[0] & 0xFFFFFFFF
        lo = ivs[1] & 0xFFFFFFFF
        sh = ivs[2] & 31
        return (((hi << 32) | lo) >> sh) & 0xFFFFFFFF
    return None


def _eval_const_bool(e: Expr) -> Optional[bool]:
    if isinstance(e, UnaryOp) and e.op == "!":
        inner = _eval_const_bool(e.arg)
        return None if inner is None else (not inner)
    if isinstance(e, BinOp):
        if e.op == "&&":
            lb = _eval_const_bool(e.lhs)
            if lb is False:
                return False
            rb = _eval_const_bool(e.rhs)
            if lb is True:
                return rb
            return None
        if e.op == "||":
            lb = _eval_const_bool(e.lhs)
            if lb is True:
                return True
            rb = _eval_const_bool(e.rhs)
            if lb is False:
                return rb
            return None
        if e.op in ("==", "!=", "<", "<=", ">", ">="):
            lv = _eval_const_num(e.lhs)
            rv = _eval_const_num(e.rhs)
            if lv is not None and rv is not None:
                if e.op == "==":
                    return lv == rv
                if e.op == "!=":
                    return lv != rv
                if e.op == "<":
                    return lv < rv
                if e.op == "<=":
                    return lv <= rv
                if e.op == ">":
                    return lv > rv
                if e.op == ">=":
                    return lv >= rv
    return None


def _eval_unary_const(op: str, v: float, fold_transcendentals: bool) -> Optional[float]:
    if not math.isfinite(v):
        return None
    if op == "-":
        return _norm_zero(-v)
    if op == "abs":
        return _norm_zero(abs(v))
    if op == "f32":
        return _norm_zero(v)
    if not fold_transcendentals:
        return None
    if op == "exp":
        try:
            res = math.exp(v)
        except OverflowError:
            return None
        return _norm_zero(res) if math.isfinite(res) else None
    if op == "log":
        if v <= 0.0:
            return None
        res = math.log(v)
        return _norm_zero(res) if math.isfinite(res) else None
    if op == "sqrt":
        if v < 0.0:
            return None
        res = math.sqrt(v)
        return _norm_zero(res) if math.isfinite(res) else None
    if op == "rsqrt":
        if v <= 0.0:
            return None
        res = 1.0 / math.sqrt(v)
        return _norm_zero(res) if math.isfinite(res) else None
    if op == "tanh":
        return _norm_zero(math.tanh(v))
    if op == "erf":
        return _norm_zero(math.erf(v))
    if op == "sin":
        return _norm_zero(math.sin(v))
    if op == "cos":
        return _norm_zero(math.cos(v))
    return None


def _eval_binop_const(op: str, l: float, r: float) -> Optional[float]:
    if not (math.isfinite(l) and math.isfinite(r)):
        return None
    if op == "+":
        res = l + r
    elif op == "-":
        res = l - r
    elif op == "*":
        res = l * r
    elif op == "/":
        if r == 0.0:
            return None
        res = l / r
    elif op == "floordiv":
        ri = int(r)
        if ri == 0:
            return None
        res = float(int(l) // ri)
    elif op == "mod":
        ri = int(r)
        if ri == 0:
            return None
        res = float(int(l) % ri)
    elif op == "max":
        res = l if l >= r else r
    elif op == "min":
        res = l if l <= r else r
    else:
        return None
    return _norm_zero(res) if math.isfinite(res) else None


def is_total_pure(e: Expr, preserve_faults: bool = True) -> bool:
    """Return True iff evaluating `e` has zero side effects (no oracle) and cannot fault."""
    if isinstance(e, AbsentExpr):
        return True
    if isinstance(e, NumLit):
        return (not preserve_faults) or math.isfinite(e.value)
    if isinstance(e, VarRef):
        return True
    if isinstance(e, IndexExpr):
        return all(is_total_pure(ix, preserve_faults) for ix in e.indices if ix is not None)
    if isinstance(e, GatherExpr):
        return all(is_total_pure(ix, preserve_faults) for ix in e.indices)
    if isinstance(e, RandExpr):
        return (
            is_total_pure(e.seed, preserve_faults)
            and is_total_pure(e.stream, preserve_faults)
            and is_total_pure(e.step, preserve_faults)
        )
    if isinstance(e, SafeIdxExpr):
        return is_total_pure(e.expr, preserve_faults)
    if isinstance(e, ClampExpr):
        return (
            is_total_pure(e.expr, preserve_faults)
            and is_total_pure(e.lo, preserve_faults)
            and is_total_pure(e.hi, preserve_faults)
        )
    if isinstance(e, OuterExpr):
        return is_total_pure(e.lhs, preserve_faults) and is_total_pure(e.rhs, preserve_faults)
    if isinstance(e, PermuteExpr):
        return True
    if isinstance(e, SortExpr):
        return is_total_pure(e.expr, preserve_faults)
    if isinstance(e, ScanFoldExpr):
        if e.reset_cond is not None and not is_total_pure(e.reset_cond, preserve_faults):
            return False
        return (
            all(isinstance(s, LetStmt) and is_total_pure(s.rhs, preserve_faults) for s in e.body_stmts)
            and is_total_pure(e.result, preserve_faults)
        )
    if isinstance(e, PopOpExpr):
        return e.arg is None or is_total_pure(e.arg, preserve_faults)
    if isinstance(e, OracleCallExpr):
        return False
    if isinstance(e, UnaryOp):
        if not is_total_pure(e.arg, preserve_faults):
            return False
        if not preserve_faults:
            return True
        if e.op in (
            "-", "!", "bit_not", "abs", "tanh", "sigmoid", "softplus", "logsigmoid",
            "erf", "sin", "cos", "floor", "ceil", "round", "trunc",
            "isfinite", "isnan", "isinf", "stop_grad",
            "f32", "i32", "u32", "popc", "bf16", "f8e4m3", "f8e5m2", "f4e2m1",
            "i8", "u8", "unpack_i4_lo", "unpack_i4_hi", "unpack_f4_lo", "unpack_f4_hi",
            "lift_lse",
        ):
            return True
        if e.op in ("exp", "log", "sqrt", "rsqrt"):
            cv = _eval_const_num(e.arg)
            if cv is None:
                return False
            return _eval_unary_const(e.op, cv, True) is not None
        # f16 can overflow > 65504
        if e.op == "f16":
            cv = _eval_const_num(e.arg)
            return cv is not None and abs(cv) <= 65504.0
        return False
    if isinstance(e, BitOpExpr):
        return all(is_total_pure(a, preserve_faults) for a in e.args)
    if isinstance(e, BinOp):
        if e.op == "&&":
            if _eval_const_bool(e.lhs) is False:
                return is_total_pure(e.lhs, preserve_faults)
            return is_total_pure(e.lhs, preserve_faults) and is_total_pure(e.rhs, preserve_faults)
        if e.op == "||":
            if _eval_const_bool(e.lhs) is True:
                return is_total_pure(e.lhs, preserve_faults)
            return is_total_pure(e.lhs, preserve_faults) and is_total_pure(e.rhs, preserve_faults)
        if not (is_total_pure(e.lhs, preserve_faults) and is_total_pure(e.rhs, preserve_faults)):
            return False
        if not preserve_faults:
            return True
        if e.op in ("/", "floordiv", "mod"):
            rv = _eval_const_num(e.rhs)
            if rv is None or (rv == 0.0 if e.op == "/" else int(rv) == 0):
                return False
            lv = _eval_const_num(e.lhs)
            if lv is not None:
                return _eval_binop_const(e.op, lv, rv) is not None
            return True
        if e.op in ("+", "-", "*"):
            lv = _eval_const_num(e.lhs)
            rv = _eval_const_num(e.rhs)
            if lv is not None and rv is not None:
                return _eval_binop_const(e.op, lv, rv) is not None
            return True
        return True
    if isinstance(e, MaskExpr):
        if not is_total_pure(e.cond, preserve_faults):
            return False
        cb = _eval_const_bool(e.cond)
        if cb is True:
            return is_total_pure(e.true_val, preserve_faults)
        if cb is False:
            return is_total_pure(e.false_val, preserve_faults)
        return is_total_pure(e.true_val, preserve_faults) and is_total_pure(e.false_val, preserve_faults)
    if isinstance(e, LetExpr):
        return all(is_total_pure(st.rhs, preserve_faults) for st in e.stmts) and is_total_pure(e.result, preserve_faults)
    if isinstance(e, ContractExpr):
        return is_total_pure(e.lhs, preserve_faults) and is_total_pure(e.rhs, preserve_faults)
    if isinstance(e, ContractSp24Expr):
        return is_total_pure(e.a_nz, preserve_faults) and is_total_pure(e.a_meta, preserve_faults) and is_total_pure(e.b, preserve_faults)
    if isinstance(e, BlockScaleExpr):
        return is_total_pure(e.expr, preserve_faults) and is_total_pure(e.scale, preserve_faults)
    if isinstance(e, SliceRange):
        return (
            (e.start is None or is_total_pure(e.start, preserve_faults))
            and (e.stop is None or is_total_pure(e.stop, preserve_faults))
            and (e.step is None or is_total_pure(e.step, preserve_faults))
        )
    if isinstance(e, TupleExpr):
        return all(is_total_pure(el, preserve_faults) for el in e.elems)
    if isinstance(e, TileFoldExpr):
        for st in e.body_stmts:
            if not isinstance(st, LetStmt) or not is_total_pure(st.rhs, preserve_faults):
                return False
        return is_total_pure(e.result, preserve_faults)
    return False


def _stmt_has_side_effect_or_fault(s: Stmt, preserve_faults: bool) -> bool:
    if isinstance(s, StoreStmt):
        return True
    if isinstance(s, LetStmt):
        return not is_total_pure(s.rhs, preserve_faults)
    if isinstance(s, IfStmt):
        if not is_total_pure(s.cond, preserve_faults):
            return True
        return any(_stmt_has_side_effect_or_fault(x, preserve_faults) for x in s.then_body) or any(
            _stmt_has_side_effect_or_fault(x, preserve_faults) for x in s.else_body
        )
    if isinstance(s, (ParStmt, ForStmt)):
        return any(_stmt_has_side_effect_or_fault(x, preserve_faults) for x in s.body)
    if isinstance(s, WhileTileStmt):
        if not is_total_pure(s.cond, preserve_faults):
            return True
        if any(not is_total_pure(ce, preserve_faults) for _, ce in s.carry_inits):
            return True
        if any(not is_total_pure(ue, preserve_faults) for _, ue in s.carry_updates):
            return True
        return any(_stmt_has_side_effect_or_fault(x, preserve_faults) for x in s.body)
    return True


def _collect_free_vars_expr(e: Expr, out: Set[str]) -> None:
    if isinstance(e, (NumLit, AbsentExpr)):
        return
    if isinstance(e, VarRef):
        out.add(e.name)
    elif isinstance(e, IndexExpr):
        out.add(e.tensor)
        for ix in e.indices:
            if ix is not None:
                _collect_free_vars_expr(ix, out)
    elif isinstance(e, GatherExpr):
        out.add(e.tensor)
        for ix in e.indices:
            _collect_free_vars_expr(ix, out)
    elif isinstance(e, UnaryOp):
        _collect_free_vars_expr(e.arg, out)
    elif isinstance(e, BitOpExpr):
        for a in e.args:
            _collect_free_vars_expr(a, out)
    elif isinstance(e, BinOp):
        _collect_free_vars_expr(e.lhs, out)
        _collect_free_vars_expr(e.rhs, out)
    elif isinstance(e, MaskExpr):
        _collect_free_vars_expr(e.cond, out)
        _collect_free_vars_expr(e.true_val, out)
        _collect_free_vars_expr(e.false_val, out)
    elif isinstance(e, LetExpr):
        bound_l: Set[str] = set()
        for st in e.stmts:
            sub: Set[str] = set()
            _collect_free_vars_expr(st.rhs, sub)
            out.update(sub - bound_l)
            bound_l.update(st.targets)
        res_sub: Set[str] = set()
        _collect_free_vars_expr(e.result, res_sub)
        out.update(res_sub - bound_l)
    elif isinstance(e, ContractExpr):
        _collect_free_vars_expr(e.lhs, out)
        _collect_free_vars_expr(e.rhs, out)
    elif isinstance(e, ContractSp24Expr):
        _collect_free_vars_expr(e.a_nz, out)
        _collect_free_vars_expr(e.a_meta, out)
        _collect_free_vars_expr(e.b, out)
    elif isinstance(e, BlockScaleExpr):
        _collect_free_vars_expr(e.expr, out)
        _collect_free_vars_expr(e.scale, out)
    elif isinstance(e, SliceRange):
        if e.start is not None:
            _collect_free_vars_expr(e.start, out)
        if e.stop is not None:
            _collect_free_vars_expr(e.stop, out)
        if e.step is not None:
            _collect_free_vars_expr(e.step, out)
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            _collect_free_vars_expr(el, out)
    elif isinstance(e, TileFoldExpr):
        inner: Set[str] = set()
        _collect_free_vars_stmts(e.body_stmts, inner)
        _collect_free_vars_expr(e.result, inner)
        # Remove variables bound inside body_stmts and e.var
        bound: Set[str] = {e.var}
        for st in e.body_stmts:
            if isinstance(st, LetStmt):
                bound.update(st.targets)
        out.update(inner - bound)
    elif isinstance(e, RandExpr):
        _collect_free_vars_expr(e.seed, out)
        _collect_free_vars_expr(e.stream, out)
        _collect_free_vars_expr(e.step, out)
    elif isinstance(e, SafeIdxExpr):
        _collect_free_vars_expr(e.expr, out)
    elif isinstance(e, ClampExpr):
        _collect_free_vars_expr(e.expr, out)
        _collect_free_vars_expr(e.lo, out)
        _collect_free_vars_expr(e.hi, out)
    elif isinstance(e, OuterExpr):
        _collect_free_vars_expr(e.lhs, out)
        _collect_free_vars_expr(e.rhs, out)
    elif isinstance(e, SortExpr):
        _collect_free_vars_expr(e.expr, out)
    elif isinstance(e, ScanFoldExpr):
        inner: Set[str] = set()
        if e.reset_cond is not None:
            _collect_free_vars_expr(e.reset_cond, inner)
        _collect_free_vars_stmts(e.body_stmts, inner)
        _collect_free_vars_expr(e.result, inner)
        bound: Set[str] = {e.var}
        for st in e.body_stmts:
            if isinstance(st, LetStmt):
                bound.update(st.targets)
        out.update(inner - bound)
    elif isinstance(e, PopOpExpr):
        if e.arg is not None:
            _collect_free_vars_expr(e.arg, out)
    elif isinstance(e, OracleCallExpr):
        _collect_free_vars_expr(e.arg, out)


def _collect_free_vars_stmts(stmts: Sequence[Stmt], out: Set[str]) -> None:
    bound: Set[str] = set()
    for s in stmts:
        used: Set[str] = set()
        if isinstance(s, LetStmt):
            _collect_free_vars_expr(s.rhs, used)
            out.update(used - bound)
            bound.update(s.targets)
        elif isinstance(s, StoreStmt):
            for ix in s.indices:
                _collect_free_vars_expr(ix, used)
            _collect_free_vars_expr(s.rhs, used)
            out.update(used - bound)
        elif isinstance(s, (ParStmt, ForStmt)):
            inner: Set[str] = set()
            _collect_free_vars_stmts(s.body, inner)
            inner.discard(s.var)
            out.update(inner - bound)
        elif isinstance(s, IfStmt):
            _collect_free_vars_expr(s.cond, used)
            _collect_free_vars_stmts(s.then_body, used)
            _collect_free_vars_stmts(s.else_body, used)
            out.update(used - bound)
        elif isinstance(s, WhileTileStmt):
            for _, ce in s.carry_inits:
                _collect_free_vars_expr(ce, used)
            out.update(used - bound)
            inner_wt: Set[str] = set()
            _collect_free_vars_expr(s.cond, inner_wt)
            # Collect body + carry_updates together so body-bound lets don't appear free in carry_updates
            body_bound: Set[str] = set()
            for bst in s.body:
                bused: Set[str] = set()
                _collect_free_vars_stmts([bst], bused)
                inner_wt.update(bused - body_bound)
                if isinstance(bst, LetStmt):
                    body_bound.update(bst.targets)
                elif isinstance(bst, WhileTileStmt):
                    body_bound.update(cn for cn, _ in bst.carry_inits)
            for _, ue in s.carry_updates:
                uused: Set[str] = set()
                _collect_free_vars_expr(ue, uused)
                inner_wt.update(uused - body_bound)
            if s.iter_var is not None:
                inner_wt.discard(s.iter_var)
            for cn, _ in s.carry_inits:
                inner_wt.discard(cn)
            out.update(inner_wt - bound)
            for cn, _ in s.carry_inits:
                bound.add(cn)


def _collect_all_binders_stmts(stmts: Sequence[Stmt]) -> Set[str]:
    out: Set[str] = set()
    for s in stmts:
        if isinstance(s, LetStmt):
            out.update(s.targets)
            if isinstance(s.rhs, TileFoldExpr):
                out.add(s.rhs.var)
                out.update(_collect_all_binders_stmts(s.rhs.body_stmts))
        elif isinstance(s, (ParStmt, ForStmt)):
            out.add(s.var)
            out.update(_collect_all_binders_stmts(s.body))
        elif isinstance(s, IfStmt):
            out.update(_collect_all_binders_stmts(s.then_body))
            out.update(_collect_all_binders_stmts(s.else_body))
        elif isinstance(s, WhileTileStmt):
            if s.iter_var is not None:
                out.add(s.iter_var)
            for cn, _ in s.carry_inits:
                out.add(cn)
            out.update(_collect_all_binders_stmts(s.body))
    return out


def _collect_written_outputs_stmts(stmts: Sequence[Stmt], out_names: Set[str]) -> Set[str]:
    written: Set[str] = set()
    for s in stmts:
        if isinstance(s, StoreStmt):
            if s.target in out_names:
                written.add(s.target)
        elif isinstance(s, (ParStmt, ForStmt)):
            written.update(_collect_written_outputs_stmts(s.body, out_names))
        elif isinstance(s, IfStmt):
            written.update(_collect_written_outputs_stmts(s.then_body, out_names))
            written.update(_collect_written_outputs_stmts(s.else_body, out_names))
        elif isinstance(s, WhileTileStmt):
            written.update(_collect_written_outputs_stmts(s.body, out_names))
    return written


def _rename_expr(e: Expr, env: Dict[str, str]) -> Expr:
    if not env:
        return e
    if isinstance(e, NumLit):
        return e
    if isinstance(e, VarRef):
        return VarRef(env.get(e.name, e.name))
    if isinstance(e, IndexExpr):
        tn = env.get(e.tensor, e.tensor)
        return IndexExpr(tn, [None if ix is None else _rename_expr(ix, env) for ix in e.indices], e.transposed)
    if isinstance(e, GatherExpr):
        return GatherExpr(e.tensor, [_rename_expr(ix, env) for ix in e.indices])
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _rename_expr(e.arg, env))
    if isinstance(e, BitOpExpr):
        return BitOpExpr(e.op, [_rename_expr(a, env) for a in e.args])
    if isinstance(e, BinOp):
        return BinOp(e.op, _rename_expr(e.lhs, env), _rename_expr(e.rhs, env))
    if isinstance(e, MaskExpr):
        return MaskExpr(_rename_expr(e.cond, env), _rename_expr(e.true_val, env), _rename_expr(e.false_val, env))
    if isinstance(e, LetExpr):
        inner = dict(env)
        nb, inner2 = _rename_stmts_scoped(e.stmts, inner)
        return LetExpr([s for s in nb if isinstance(s, LetStmt)], _rename_expr(e.result, inner2))
    if isinstance(e, ContractExpr):
        return ContractExpr(e.node_id, _rename_expr(e.lhs, env), _rename_expr(e.rhs, env))
    if isinstance(e, ContractSp24Expr):
        return ContractSp24Expr(e.node_id, _rename_expr(e.a_nz, env), _rename_expr(e.a_meta, env), _rename_expr(e.b, env))
    if isinstance(e, BlockScaleExpr):
        return BlockScaleExpr(_rename_expr(e.expr, env), _rename_expr(e.scale, env), e.block_size)
    if isinstance(e, SliceRange):
        return SliceRange(
            None if e.start is None else _rename_expr(e.start, env),
            None if e.stop is None else _rename_expr(e.stop, env),
            None if e.step is None else _rename_expr(e.step, env),
        )
    if isinstance(e, TupleExpr):
        return TupleExpr([_rename_expr(el, env) for el in e.elems])
    if isinstance(e, TileFoldExpr):
        inner = dict(env)
        inner.pop(e.var, None)
        nb, inner2 = _rename_stmts_scoped(e.body_stmts, inner)
        return TileFoldExpr(e.node_id, e.var, e.bound, e.monoid, nb, _rename_expr(e.result, inner2))
    if isinstance(e, RandExpr):
        return RandExpr(e.op, _rename_expr(e.seed, env), _rename_expr(e.stream, env), _rename_expr(e.step, env), e.bound_dim)
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _rename_expr(e.expr, env), e.bound_dim)
    if isinstance(e, ClampExpr):
        return ClampExpr(_rename_expr(e.expr, env), _rename_expr(e.lo, env), _rename_expr(e.hi, env))
    if isinstance(e, OuterExpr):
        return OuterExpr(_rename_expr(e.lhs, env), _rename_expr(e.rhs, env))
    if isinstance(e, SortExpr):
        return SortExpr(e.op, _rename_expr(e.expr, env))
    if isinstance(e, ScanFoldExpr):
        inner = dict(env)
        inner.pop(e.var, None)
        nrst = None if e.reset_cond is None else _rename_expr(e.reset_cond, inner)
        nb, inner2 = _rename_stmts_scoped(e.body_stmts, inner)
        return ScanFoldExpr(e.node_id, e.var, e.bound, e.monoid, nb, _rename_expr(e.result, inner2), nrst)
    if isinstance(e, PopOpExpr):
        return PopOpExpr(e.op, e.tensor, None if e.arg is None else _rename_expr(e.arg, env))
    if isinstance(e, OracleCallExpr):
        return OracleCallExpr(e.oracle, _rename_expr(e.arg, env))
    return e


def _rename_stmts_scoped(stmts: Sequence[Stmt], env: Dict[str, str]) -> Tuple[List[Stmt], Dict[str, str]]:
    cur = dict(env)
    out: List[Stmt] = []
    for s in stmts:
        if isinstance(s, LetStmt):
            nrhs = _rename_expr(s.rhs, cur)
            for t in s.targets:
                cur.pop(t, None)
            out.append(LetStmt(list(s.targets), nrhs))
        elif isinstance(s, StoreStmt):
            out.append(StoreStmt(
                s.node_id, s.target, [_rename_expr(ix, cur) for ix in s.indices],
                _rename_expr(s.rhs, cur), s.is_atomic,
            ))
        elif isinstance(s, ParStmt):
            inner = dict(cur)
            inner.pop(s.var, None)
            nb, _ = _rename_stmts_scoped(s.body, inner)
            out.append(ParStmt(s.node_id, s.var, s.bound, nb))
        elif isinstance(s, ForStmt):
            inner = dict(cur)
            inner.pop(s.var, None)
            nb, _ = _rename_stmts_scoped(s.body, inner)
            out.append(ForStmt(s.node_id, s.var, s.bound, nb))
        elif isinstance(s, IfStmt):
            tb, _ = _rename_stmts_scoped(s.then_body, dict(cur))
            eb, _ = _rename_stmts_scoped(s.else_body, dict(cur))
            out.append(IfStmt(s.node_id, _rename_expr(s.cond, cur), tb, eb))
        elif isinstance(s, WhileTileStmt):
            new_inits = [(cn, _rename_expr(ce, cur)) for cn, ce in s.carry_inits]
            inner = dict(cur)
            if s.iter_var is not None:
                inner.pop(s.iter_var, None)
            for cn, _ in s.carry_inits:
                inner.pop(cn, None)
                cur.pop(cn, None)
            nc = _rename_expr(s.cond, inner)
            nb, inner2 = _rename_stmts_scoped(s.body, inner)
            new_upds = [(un, _rename_expr(ue, inner2)) for un, ue in s.carry_updates]
            out.append(WhileTileStmt(
                s.node_id, nc, s.max_iters, nb,
                iter_var=s.iter_var, carry_inits=new_inits, carry_updates=new_upds,
            ))
        else:
            out.append(s)
    return out, cur


def _capture_avoiding_splice(
    branch: List[Stmt],
    avoid_names: Set[str],
    fresh_counter: List[int],
) -> List[Stmt]:
    """Rename top-level `let` binders in `branch` that would shadow outer variables."""
    if not branch:
        return []
    ren: Dict[str, str] = {}
    out: List[Stmt] = []
    used_names = set(avoid_names) | _collect_all_binders_stmts(branch)
    for s in branch:
        if isinstance(s, LetStmt):
            nrhs = _rename_expr(s.rhs, ren)
            new_tgts: List[str] = []
            for t in s.targets:
                if t in avoid_names:
                    while True:
                        cand = f"{t}_s{fresh_counter[0]}"
                        fresh_counter[0] += 1
                        if cand not in used_names:
                            break
                    used_names.add(cand)
                    ren[t] = cand
                    new_tgts.append(cand)
                else:
                    ren.pop(t, None)
                    new_tgts.append(t)
            out.append(LetStmt(new_tgts, nrhs))
        elif isinstance(s, StoreStmt):
            out.append(StoreStmt(
                s.node_id, s.target, [_rename_expr(ix, ren) for ix in s.indices],
                _rename_expr(s.rhs, ren), s.is_atomic,
            ))
        elif isinstance(s, ParStmt):
            inner = dict(ren)
            inner.pop(s.var, None)
            nb, _ = _rename_stmts_scoped(s.body, inner)
            out.append(ParStmt(s.node_id, s.var, s.bound, nb))
        elif isinstance(s, ForStmt):
            inner = dict(ren)
            inner.pop(s.var, None)
            nb, _ = _rename_stmts_scoped(s.body, inner)
            out.append(ForStmt(s.node_id, s.var, s.bound, nb))
        elif isinstance(s, IfStmt):
            tb, _ = _rename_stmts_scoped(s.then_body, dict(ren))
            eb, _ = _rename_stmts_scoped(s.else_body, dict(ren))
            out.append(IfStmt(s.node_id, _rename_expr(s.cond, ren), tb, eb))
        elif isinstance(s, WhileTileStmt):
            new_inits: List[Tuple[str, Expr]] = []
            inner = dict(ren)
            if s.iter_var is not None:
                inner.pop(s.iter_var, None)
            new_cnames: List[str] = []
            for cn, ce in s.carry_inits:
                nce = _rename_expr(ce, ren)
                if cn in avoid_names:
                    while True:
                        cand = f"{cn}_s{fresh_counter[0]}"
                        fresh_counter[0] += 1
                        if cand not in used_names:
                            break
                    used_names.add(cand)
                    ren[cn] = cand
                    inner[cn] = cand
                    new_cnames.append(cand)
                    new_inits.append((cand, nce))
                else:
                    ren.pop(cn, None)
                    inner.pop(cn, None)
                    new_cnames.append(cn)
                    new_inits.append((cn, nce))
            nc = _rename_expr(s.cond, inner)
            nb, inner2 = _rename_stmts_scoped(s.body, inner)
            new_upds = [(ncn, _rename_expr(ue, inner2)) for (_, ue), ncn in zip(s.carry_updates, new_cnames)]
            out.append(WhileTileStmt(
                s.node_id, nc, s.max_iters, nb,
                iter_var=s.iter_var, carry_inits=new_inits, carry_updates=new_upds,
            ))
        else:
            out.append(s)
    return out


# ============================================================================
# Deterministic Structural Sort Key for Commutative Canonicalisation
# ============================================================================

def _expr_sort_key(e: Expr) -> str:
    if isinstance(e, AbsentExpr):
        return "0:absent"
    if isinstance(e, NumLit):
        return f"0:{_norm_zero(e.value):.17g}"
    if isinstance(e, VarRef):
        return f"1:{e.name}"
    if isinstance(e, IndexExpr):
        idxs = ",".join(":" if ix is None else _expr_sort_key(ix) for ix in e.indices)
        return f"2:{e.tensor}[{idxs}]{'^T' if e.transposed else ''}"
    if isinstance(e, GatherExpr):
        idxs = ",".join(_expr_sort_key(ix) for ix in e.indices)
        return f"3:{e.tensor}[{idxs}]"
    if isinstance(e, UnaryOp):
        return f"4:{e.op}({_expr_sort_key(e.arg)})"
    if isinstance(e, BitOpExpr):
        return f"4B:{e.op}({','.join(_expr_sort_key(a) for a in e.args)})"
    if isinstance(e, BinOp):
        return f"5:{e.op}({_expr_sort_key(e.lhs)},{_expr_sort_key(e.rhs)})"
    if isinstance(e, MaskExpr):
        return f"6:mask({_expr_sort_key(e.cond)},{_expr_sort_key(e.true_val)},{_expr_sort_key(e.false_val)})"
    if isinstance(e, LetExpr):
        sts_k = ";".join(f"{st.targets[0]}={_expr_sort_key(st.rhs)}" for st in e.stmts)
        return f"6L:let({sts_k};{_expr_sort_key(e.result)})"
    if isinstance(e, ContractExpr):
        return f"7:contract({_expr_sort_key(e.lhs)},{_expr_sort_key(e.rhs)})"
    if isinstance(e, ContractSp24Expr):
        return f"7S:contract_sp24({_expr_sort_key(e.a_nz)},{_expr_sort_key(e.a_meta)},{_expr_sort_key(e.b)})"
    if isinstance(e, BlockScaleExpr):
        return f"7B:block_scale({_expr_sort_key(e.expr)},{_expr_sort_key(e.scale)},{e.block_size})"
    if isinstance(e, SliceRange):
        ak = "" if e.start is None else _expr_sort_key(e.start)
        bk = "" if e.stop is None else _expr_sort_key(e.stop)
        sk = "" if e.step is None else _expr_sort_key(e.step)
        return f"7R:slice({ak},{bk},{sk})"
    if isinstance(e, TupleExpr):
        return f"8:({','.join(_expr_sort_key(x) for x in e.elems)})"
    if isinstance(e, RandExpr):
        return f"9:{e.op}({_expr_sort_key(e.seed)},{_expr_sort_key(e.stream)},{_expr_sort_key(e.step)},{e.bound_dim})"
    if isinstance(e, SafeIdxExpr):
        return f"A:{e.op}({_expr_sort_key(e.expr)},{e.bound_dim})"
    if isinstance(e, ClampExpr):
        return f"A1:clamp({_expr_sort_key(e.expr)},{_expr_sort_key(e.lo)},{_expr_sort_key(e.hi)})"
    if isinstance(e, OuterExpr):
        return f"A2:outer({_expr_sort_key(e.lhs)},{_expr_sort_key(e.rhs)})"
    if isinstance(e, PermuteExpr):
        return f"A3:permute({e.tensor},{e.perm})"
    if isinstance(e, SortExpr):
        return f"A4:{e.op}({_expr_sort_key(e.expr)})"
    if isinstance(e, ScanFoldExpr):
        rk = "" if e.reset_cond is None else _expr_sort_key(e.reset_cond)
        return f"D2:scan({e.monoid},{e.bound},{rk},{_expr_sort_key(e.result)})"
    if isinstance(e, PopOpExpr):
        ak = "" if e.arg is None else _expr_sort_key(e.arg)
        return f"B:{e.op}({e.tensor},{ak})"
    if isinstance(e, OracleCallExpr):
        return f"C:{e.oracle}({_expr_sort_key(e.arg)})"
    if isinstance(e, TileFoldExpr):
        return f"D:fold({e.monoid},{e.bound},{_expr_sort_key(e.result)})"
    return f"Z:{repr(e)}"


# ============================================================================
# Pass 1 & 2: Constant Folding, Algebraic Simplification & Unreachable Branch Elim
# ============================================================================

def _is_vec_like_expr(e: Expr, vec_vars: Set[str], vec_tensors: Set[str]) -> bool:
    if isinstance(e, VarRef):
        return e.name in vec_vars or e.name in vec_tensors
    if isinstance(e, IndexExpr):
        return len(e.indices) > 0 and e.indices[-1] is None
    if isinstance(e, BinOp):
        return _is_vec_like_expr(e.lhs, vec_vars, vec_tensors) or _is_vec_like_expr(e.rhs, vec_vars, vec_tensors)
    return False


def _fold_and_simplify_expr(
    e: Expr,
    const_f: Dict[str, float],
    const_b: Dict[str, bool],
    vec_vars: Set[str],
    vec_tensors: Set[str],
    cfg: OptConfig,
    stats: OptimizationStats,
    non_f32_vars: Set[str],
    copy_env: Optional[Dict[str, str]] = None,
) -> Expr:
    if isinstance(e, AbsentExpr):
        return e
    if isinstance(e, NumLit):
        nv = _norm_zero(e.value) if math.isfinite(e.value) else e.value
        return NumLit(nv)

    if isinstance(e, VarRef):
        name = e.name
        if copy_env is not None and cfg.canonicalize and name in copy_env:
            name = copy_env[name]
            stats.identities_simplified += 1
        if cfg.constant_folding:
            if name in const_f:
                stats.constants_folded += 1
                return NumLit(const_f[name])
            if name in const_b:
                stats.constants_folded += 1
                return _make_true_expr() if const_b[name] else _make_false_expr()
        return VarRef(name)

    if isinstance(e, IndexExpr):
        tn = copy_env.get(e.tensor, e.tensor) if (copy_env is not None and cfg.canonicalize) else e.tensor
        nidxs = [
            None if ix is None else _fold_and_simplify_expr(ix, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
            for ix in e.indices
        ]
        return IndexExpr(tn, nidxs, e.transposed)

    if isinstance(e, GatherExpr):
        nidxs = [_fold_and_simplify_expr(ix, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env) for ix in e.indices]
        return GatherExpr(e.tensor, nidxs)

    if isinstance(e, RandExpr):
        return RandExpr(
            e.op,
            _fold_and_simplify_expr(e.seed, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            _fold_and_simplify_expr(e.stream, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            _fold_and_simplify_expr(e.step, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            e.bound_dim,
        )

    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(
            e.op,
            _fold_and_simplify_expr(e.expr, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            e.bound_dim,
        )

    if isinstance(e, PopOpExpr):
        na = None if e.arg is None else _fold_and_simplify_expr(e.arg, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
        return PopOpExpr(e.op, e.tensor, na)

    if isinstance(e, OracleCallExpr):
        return OracleCallExpr(
            e.oracle,
            _fold_and_simplify_expr(e.arg, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
        )

    if isinstance(e, ContractExpr):
        return ContractExpr(
            e.node_id,
            _fold_and_simplify_expr(e.lhs, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            _fold_and_simplify_expr(e.rhs, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
        )

    if isinstance(e, ContractSp24Expr):
        return ContractSp24Expr(
            e.node_id,
            _fold_and_simplify_expr(e.a_nz, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            _fold_and_simplify_expr(e.a_meta, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            _fold_and_simplify_expr(e.b, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
        )

    if isinstance(e, BlockScaleExpr):
        return BlockScaleExpr(
            _fold_and_simplify_expr(e.expr, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            _fold_and_simplify_expr(e.scale, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            e.block_size,
        )

    if isinstance(e, SliceRange):
        return SliceRange(
            None if e.start is None else _fold_and_simplify_expr(e.start, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            None if e.stop is None else _fold_and_simplify_expr(e.stop, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
            None if e.step is None else _fold_and_simplify_expr(e.step, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env),
        )

    if isinstance(e, TupleExpr):
        return TupleExpr([
            _fold_and_simplify_expr(el, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
            for el in e.elems
        ])

    if isinstance(e, TileFoldExpr):
        inner_f = dict(const_f)
        inner_b = dict(const_b)
        inner_v = set(vec_vars)
        inner_nf = set(non_f32_vars)
        inner_cp = {k: v for k, v in (copy_env or {}).items() if k != e.var and v != e.var}
        inner_f.pop(e.var, None)
        inner_b.pop(e.var, None)
        inner_v.discard(e.var)
        inner_nf.add(e.var)
        new_body: List[Stmt] = []
        for st in e.body_stmts:
            if isinstance(st, LetStmt):
                nrhs = _fold_and_simplify_expr(st.rhs, inner_f, inner_b, inner_v, vec_tensors, cfg, stats, inner_nf, inner_cp)
                new_body.append(LetStmt(list(st.targets), nrhs))
                for t in st.targets:
                    inner_f.pop(t, None)
                    inner_b.pop(t, None)
                    inner_v.discard(t)
                    inner_nf.discard(t)
                    inner_cp = {k: v for k, v in inner_cp.items() if k != t and v != t}
                if len(st.targets) == 1:
                    t0 = st.targets[0]
                    cv = _eval_const_num(nrhs)
                    cb = _eval_const_bool(nrhs)
                    if cv is not None:
                        inner_f[t0] = cv
                    elif cb is not None:
                        inner_b[t0] = cb
                    elif isinstance(nrhs, VarRef) and nrhs.name != t0:
                        inner_cp[t0] = nrhs.name
                    if _is_vec_like_expr(nrhs, inner_v, vec_tensors):
                        inner_v.add(t0)
                    elif _is_non_f32_expr(nrhs, inner_nf):
                        inner_nf.add(t0)
            else:
                new_body.append(st)
        nres = _fold_and_simplify_expr(e.result, inner_f, inner_b, inner_v, vec_tensors, cfg, stats, inner_nf, inner_cp)
        return TileFoldExpr(e.node_id, e.var, e.bound, e.monoid, new_body, nres)

    if isinstance(e, UnaryOp):
        arg = _fold_and_simplify_expr(e.arg, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
        if cfg.constant_folding:
            if e.op == "!":
                cb = _eval_const_bool(arg)
                if cb is not None:
                    stats.constants_folded += 1
                    return _make_false_expr() if cb else _make_true_expr()
            elif e.op == "i32":
                # Keep explicit UnaryOp("i32", NumLit(int(v))) to preserve i32 type in typechecker & lowering!
                iv_i = _eval_const_int(arg)
                if iv_i is not None:
                    folded_i = UnaryOp("i32", NumLit(_norm_zero(float(iv_i))))
                    if UnaryOp("i32", arg) != folded_i:
                        stats.constants_folded += 1
                    return folded_i
            elif e.op == "u32":
                iv_u = _eval_const_int(arg)
                if iv_u is not None:
                    folded_u = UnaryOp("u32", NumLit(_norm_zero(float(iv_u & 0xFFFFFFFF))))
                    if UnaryOp("u32", arg) != folded_u:
                        stats.constants_folded += 1
                    return folded_u
            elif e.op == "popc":
                iv_p = _eval_const_int(arg)
                if iv_p is not None:
                    stats.constants_folded += 1
                    return UnaryOp("i32", NumLit(float(bin(iv_p & 0xFFFFFFFF).count("1"))))
            elif e.op in ("f16", "bf16") and cfg.fold_low_precision:
                cv = _eval_const_num(arg)
                if cv is not None:
                    from bean_interp import quantize_bf16, quantize_f16
                    qv = quantize_f16(cv) if e.op == "f16" else quantize_bf16(cv)
                    if math.isfinite(qv):
                        stats.constants_folded += 1
                        return NumLit(_norm_zero(qv))
            elif e.op not in ("lift_lse", "f16", "bf16"):
                cv = _eval_const_num(arg)
                if cv is not None:
                    fv = _eval_unary_const(e.op, cv, cfg.fold_transcendentals)
                    if fv is not None:
                        stats.constants_folded += 1
                        return NumLit(fv)

        if cfg.canonicalize:
            # Double negation / double logical NOT
            if e.op == "-" and isinstance(arg, UnaryOp) and arg.op == "-":
                if not _is_non_f32_expr(arg.arg, non_f32_vars):
                    stats.identities_simplified += 1
                    return arg.arg
            if e.op == "!" and isinstance(arg, UnaryOp) and arg.op == "!":
                stats.identities_simplified += 1
                return arg.arg
            # Idempotent / sign-invariant abs
            if e.op == "abs" and isinstance(arg, UnaryOp) and arg.op in ("abs", "-"):
                stats.identities_simplified += 1
                return UnaryOp("abs", arg.arg)
            # Redundant f32(f32_expr)
            if e.op == "f32" and isinstance(arg, UnaryOp) and arg.op == "f32":
                stats.identities_simplified += 1
                return arg
        return UnaryOp(e.op, arg)

    if isinstance(e, BitOpExpr):
        nargs = [
            _fold_and_simplify_expr(a, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
            for a in e.args
        ]
        if cfg.constant_folding:
            if e.op in ("bfe", "bfi", "fshl", "fshr"):
                c_ints = [_eval_const_int(a) for a in nargs]
                if all(v is not None for v in c_ints):
                    res_b = _eval_bitop_const(e.op, [int(v) for v in c_ints])  # type: ignore[arg-type]
                    if res_b is not None:
                        stats.constants_folded += 1
                        return UnaryOp("u32", NumLit(_norm_zero(float(res_b & 0xFFFFFFFF))))
            elif e.op == "warp_lut" and len(nargs) == 2:
                # NEVER constant-fold warp_lut unless `val` is provably constant AND `lane` is pure!
                val_a, lane_a = nargs[0], nargs[1]
                val_is_const = (
                    _eval_const_num(val_a) is not None
                    or (isinstance(val_a, UnaryOp) and val_a.op in ("i32", "u32") and _eval_const_num(val_a.arg) is not None)
                )
                if val_is_const and is_total_pure(lane_a, cfg.preserve_faults):
                    stats.constants_folded += 1
                    return val_a
        return BitOpExpr(e.op, nargs)

    if isinstance(e, BinOp):
        lhs = _fold_and_simplify_expr(e.lhs, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
        rhs = _fold_and_simplify_expr(e.rhs, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
        op = e.op

        # Constant folding
        if cfg.constant_folding:
            if op in ("+", "-", "*", "/", "max", "min"):
                lv = _eval_const_num(lhs)
                rv = _eval_const_num(rhs)
                if lv is not None and rv is not None:
                    fv = _eval_binop_const(op, lv, rv)
                    if fv is not None:
                        stats.constants_folded += 1
                        return NumLit(fv)
            elif op in ("floordiv", "mod"):
                lv = _eval_const_num(lhs)
                rv = _eval_const_num(rhs)
                if lv is not None and rv is not None:
                    fv = _eval_binop_const(op, lv, rv)
                    if fv is not None:
                        stats.constants_folded += 1
                        return UnaryOp("i32", NumLit(fv))
            elif op in ("==", "!=", "<", "<=", ">", ">="):
                lv = _eval_const_num(lhs)
                rv = _eval_const_num(rhs)
                if lv is not None and rv is not None:
                    res_b = _eval_const_bool(BinOp(op, lhs, rhs))
                    if res_b is not None:
                        canon_b = _make_true_expr() if res_b else _make_false_expr()
                        if BinOp(op, lhs, rhs) != canon_b:
                            stats.constants_folded += 1
                        return canon_b
            elif op == "&&":
                lb = _eval_const_bool(lhs)
                rb = _eval_const_bool(rhs)
                if lb is False:
                    stats.constants_folded += 1
                    return _make_false_expr()
                if lb is True:
                    stats.identities_simplified += 1
                    return rhs
                if rb is True:
                    stats.identities_simplified += 1
                    return lhs
                if rb is False and is_total_pure(lhs, cfg.preserve_faults):
                    stats.constants_folded += 1
                    return _make_false_expr()
            elif op == "||":
                lb = _eval_const_bool(lhs)
                rb = _eval_const_bool(rhs)
                if lb is True:
                    stats.constants_folded += 1
                    return _make_true_expr()
                if lb is False:
                    stats.identities_simplified += 1
                    return rhs
                if rb is False:
                    stats.identities_simplified += 1
                    return lhs
                if rb is True and is_total_pure(lhs, cfg.preserve_faults):
                    stats.constants_folded += 1
                    return _make_true_expr()

        # Safe algebraic identities & canonicalisation (never drop faults or change i32/idx types!)
        if cfg.canonicalize:
            lhs_is_f32_or_vec = not _is_non_f32_expr(lhs, non_f32_vars)
            rhs_is_f32_or_vec = not _is_non_f32_expr(rhs, non_f32_vars)
            lv = _eval_const_num(lhs)
            rv = _eval_const_num(rhs)

            if op == "+":
                if rv == 0.0 and lhs_is_f32_or_vec and not _is_vec_like_expr(lhs, vec_vars, vec_tensors):
                    stats.identities_simplified += 1
                    return lhs
                if lv == 0.0 and rhs_is_f32_or_vec and not _is_vec_like_expr(rhs, vec_vars, vec_tensors):
                    stats.identities_simplified += 1
                    return rhs
            elif op == "-":
                if rv == 0.0 and lhs_is_f32_or_vec and not _is_vec_like_expr(lhs, vec_vars, vec_tensors):
                    stats.identities_simplified += 1
                    return lhs
                if lv == 0.0 and rhs_is_f32_or_vec and not _is_vec_like_expr(rhs, vec_vars, vec_tensors):
                    stats.identities_simplified += 1
                    return UnaryOp("-", rhs)
            elif op == "*":
                if rv == 1.0 and lhs_is_f32_or_vec:
                    stats.identities_simplified += 1
                    return lhs
                if lv == 1.0 and rhs_is_f32_or_vec:
                    stats.identities_simplified += 1
                    return rhs
            elif op == "/":
                if rv == 1.0 and lhs_is_f32_or_vec:
                    stats.identities_simplified += 1
                    return lhs
            elif op in ("max", "min") and lhs == rhs and is_total_pure(lhs, cfg.preserve_faults) and lhs_is_f32_or_vec:
                stats.identities_simplified += 1
                return lhs
            elif op in ("&&", "||") and lhs == rhs and is_total_pure(lhs, cfg.preserve_faults):
                stats.identities_simplified += 1
                return lhs

            # Canonical comparison orientation: `a > b -> b < a`, `a >= b -> b <= a`
            if op == ">" and (is_total_pure(lhs, cfg.preserve_faults) or is_total_pure(rhs, cfg.preserve_faults)):
                stats.comparison_normalizations += 1
                return BinOp("<", rhs, lhs)
            if op == ">=" and (is_total_pure(lhs, cfg.preserve_faults) or is_total_pure(rhs, cfg.preserve_faults)):
                stats.comparison_normalizations += 1
                return BinOp("<=", rhs, lhs)

            # Commutative operand ordering (preserve short-circuiting for &&/|| unless both pure!)
            if op in ("+", "*", "max", "min", "==", "!="):
                # For vector * scalar, keep scalar * vec or consistent sort only when safe
                can_commute = (
                    (not cfg.preserve_faults)
                    or is_total_pure(lhs, cfg.preserve_faults)
                    or is_total_pure(rhs, cfg.preserve_faults)
                )
                if can_commute and _expr_sort_key(rhs) < _expr_sort_key(lhs):
                    stats.commutative_normalizations += 1
                    lhs, rhs = rhs, lhs
            elif op in ("&&", "||"):
                if is_total_pure(lhs, cfg.preserve_faults) and is_total_pure(rhs, cfg.preserve_faults):
                    if _expr_sort_key(rhs) < _expr_sort_key(lhs):
                        stats.commutative_normalizations += 1
                        lhs, rhs = rhs, lhs

        return BinOp(op, lhs, rhs)

    if isinstance(e, MaskExpr):
        cond = _fold_and_simplify_expr(e.cond, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
        cb = _eval_const_bool(cond)
        if cfg.unreachable_branch_elim:
            # MaskExpr is lazy in Bean's interpreter AND C++/CUDA ternary `c ? t : f`!
            if cb is True:
                stats.unreachable_branches_eliminated += 1
                return _fold_and_simplify_expr(e.true_val, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
            if cb is False:
                stats.unreachable_branches_eliminated += 1
                return _fold_and_simplify_expr(e.false_val, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
        tv = _fold_and_simplify_expr(e.true_val, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
        fv = _fold_and_simplify_expr(e.false_val, const_f, const_b, vec_vars, vec_tensors, cfg, stats, non_f32_vars, copy_env)
        if cfg.unreachable_branch_elim and tv == fv and is_total_pure(cond, cfg.preserve_faults):
            stats.unreachable_branches_eliminated += 1
            return tv
        return MaskExpr(cond, tv, fv)

    if isinstance(e, LetExpr):
        # Fold strictly inside the branch-local scope without hoisting any binding out!
        l_cf = dict(const_f)
        l_cb = dict(const_b)
        l_vv = set(vec_vars)
        l_nf = set(non_f32_vars)
        l_ce = dict(copy_env)
        new_sts: List[LetStmt] = []
        for st in e.stmts:
            nm = st.targets[0]
            nrhs = _fold_and_simplify_expr(st.rhs, l_cf, l_cb, l_vv, vec_tensors, cfg, stats, l_nf, l_ce)
            new_sts.append(LetStmt([nm], nrhs))
            l_cf.pop(nm, None); l_cb.pop(nm, None); l_ce.pop(nm, None)
            if _is_non_f32_expr(nrhs, l_nf):
                l_nf.add(nm)
            else:
                l_nf.discard(nm)
        nres = _fold_and_simplify_expr(e.result, l_cf, l_cb, l_vv, vec_tensors, cfg, stats, l_nf, l_ce)
        return LetExpr(new_sts, nres)

    return e


def _is_non_f32_expr(e: Expr, non_f32_vars: Set[str]) -> bool:
    """Return True if `e` has type `i32`, `idx:<Dim>`, or `bool` (not plain `f32`)."""
    if isinstance(e, VarRef):
        return e.name in non_f32_vars
    if isinstance(e, (SafeIdxExpr,)):
        return True
    if isinstance(e, RandExpr) and e.op == "rand_idx":
        return True
    if isinstance(e, PopOpExpr) and e.op in ("argmin", "argmax", "rank_of"):
        return True
    if isinstance(e, UnaryOp) and e.op in ("i32", "u32", "popc", "!", "lift_lse", "bit_not", "i8", "u8", "unpack_i4_lo", "unpack_i4_hi"):
        return True
    if isinstance(e, BitOpExpr):
        if e.op == "warp_lut":
            return len(e.args) > 0 and _is_non_f32_expr(e.args[0], non_f32_vars)
        return True
    if isinstance(e, BinOp) and e.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||", "floordiv", "mod"):
        return True
    return False


def _stmts_struct_eq(a: Sequence[Stmt], b: Sequence[Stmt]) -> bool:
    """Structural statement-list equality ignoring parser-assigned `node_id`s."""
    if len(a) != len(b):
        return False
    for sa, sb in zip(a, b):
        if type(sa) is not type(sb):
            return False
        if isinstance(sa, LetStmt) and isinstance(sb, LetStmt):
            if sa.targets != sb.targets or _expr_sort_key(sa.rhs) != _expr_sort_key(sb.rhs):
                return False
        elif isinstance(sa, StoreStmt) and isinstance(sb, StoreStmt):
            if (
                sa.target != sb.target
                or sa.is_atomic != sb.is_atomic
                or len(sa.indices) != len(sb.indices)
                or any(_expr_sort_key(x) != _expr_sort_key(y) for x, y in zip(sa.indices, sb.indices))
                or _expr_sort_key(sa.rhs) != _expr_sort_key(sb.rhs)
            ):
                return False
        elif isinstance(sa, (ParStmt, ForStmt)) and isinstance(sb, (ParStmt, ForStmt)):
            if sa.var != sb.var or sa.bound != sb.bound or not _stmts_struct_eq(sa.body, sb.body):
                return False
        elif isinstance(sa, IfStmt) and isinstance(sb, IfStmt):
            if (
                _expr_sort_key(sa.cond) != _expr_sort_key(sb.cond)
                or not _stmts_struct_eq(sa.then_body, sb.then_body)
                or not _stmts_struct_eq(sa.else_body, sb.else_body)
            ):
                return False
        elif isinstance(sa, WhileTileStmt) and isinstance(sb, WhileTileStmt):
            if (
                sa.iter_var != sb.iter_var
                or sa.max_iters != sb.max_iters
                or len(sa.carry_inits) != len(sb.carry_inits)
                or any(cna != cnb or _expr_sort_key(cea) != _expr_sort_key(ceb) for (cna, cea), (cnb, ceb) in zip(sa.carry_inits, sb.carry_inits))
                or _expr_sort_key(sa.cond) != _expr_sort_key(sb.cond)
                or not _stmts_struct_eq(sa.body, sb.body)
                or len(sa.carry_updates) != len(sb.carry_updates)
                or any(una != unb or _expr_sort_key(uea) != _expr_sort_key(ueb) for (una, uea), (unb, ueb) in zip(sa.carry_updates, sb.carry_updates))
            ):
                return False
        elif sa != sb:
            return False
    return True


def _fold_and_elim_branches_stmts(
    stmts: List[Stmt],
    const_f: Dict[str, float],
    const_b: Dict[str, bool],
    vec_vars: Set[str],
    vec_tensors: Set[str],
    non_f32_vars: Set[str],
    in_scope_names: Set[str],
    out_names: Set[str],
    all_prog_stmts_written_elsewhere: Set[str],
    cfg: OptConfig,
    stats: OptimizationStats,
    fresh_counter: List[int],
    copy_env: Optional[Dict[str, str]] = None,
) -> List[Stmt]:
    cur_f = dict(const_f)
    cur_b = dict(const_b)
    cur_v = set(vec_vars)
    cur_nf = set(non_f32_vars)
    cur_scope = set(in_scope_names)
    cur_cp = dict(copy_env or {})
    result: List[Stmt] = []

    for idx_st, s in enumerate(stmts):
        if isinstance(s, LetStmt):
            nrhs = _fold_and_simplify_expr(s.rhs, cur_f, cur_b, cur_v, vec_tensors, cfg, stats, cur_nf, cur_cp)
            result.append(LetStmt(list(s.targets), nrhs))
            for t in s.targets:
                cur_f.pop(t, None)
                cur_b.pop(t, None)
                cur_v.discard(t)
                cur_nf.discard(t)
                cur_scope.add(t)
                cur_cp = {k: v for k, v in cur_cp.items() if k != t and v != t}
            if len(s.targets) == 1:
                t0 = s.targets[0]
                if cfg.constant_folding:
                    cv = _eval_const_num(nrhs)
                    cb = _eval_const_bool(nrhs)
                    if cv is not None:
                        cur_f[t0] = cv
                    elif cb is not None:
                        cur_b[t0] = cb
                if cfg.canonicalize and isinstance(nrhs, VarRef) and nrhs.name != t0 and nrhs.name not in vec_tensors:
                    cur_cp[t0] = nrhs.name
                if _is_vec_like_expr(nrhs, cur_v, vec_tensors):
                    cur_v.add(t0)
                elif _is_non_f32_expr(nrhs, cur_nf):
                    cur_nf.add(t0)
            elif isinstance(nrhs, TileFoldExpr) and (
                nrhs.monoid.startswith("OnlineSoftmax(") or nrhs.monoid.startswith("SumVec(")
            ):
                cur_v.add(s.targets[-1])

        elif isinstance(s, StoreStmt):
            nidxs = [_fold_and_simplify_expr(ix, cur_f, cur_b, cur_v, vec_tensors, cfg, stats, cur_nf, cur_cp) for ix in s.indices]
            nrhs = _fold_and_simplify_expr(s.rhs, cur_f, cur_b, cur_v, vec_tensors, cfg, stats, cur_nf, cur_cp)
            result.append(StoreStmt(s.node_id, s.target, nidxs, nrhs, s.is_atomic))

        elif isinstance(s, ParStmt):
            inner_f = dict(cur_f); inner_f.pop(s.var, None)
            inner_b = dict(cur_b); inner_b.pop(s.var, None)
            inner_v = set(cur_v); inner_v.discard(s.var)
            inner_nf = set(cur_nf); inner_nf.add(s.var)
            inner_sc = set(cur_scope); inner_sc.add(s.var)
            inner_cp = {k: v for k, v in cur_cp.items() if k != s.var and v != s.var}
            other_w = all_prog_stmts_written_elsewhere | _collect_written_outputs_stmts(
                result + stmts[idx_st + 1:], out_names
            )
            nb = _fold_and_elim_branches_stmts(
                s.body, inner_f, inner_b, inner_v, vec_tensors, inner_nf, inner_sc,
                out_names, other_w, cfg, stats, fresh_counter, inner_cp,
            )
            result.append(ParStmt(s.node_id, s.var, s.bound, nb))

        elif isinstance(s, ForStmt):
            if cfg.unreachable_branch_elim and s.bound == "0":
                stats.unreachable_branches_eliminated += 1
                continue
            inner_f = dict(cur_f); inner_f.pop(s.var, None)
            inner_b = dict(cur_b); inner_b.pop(s.var, None)
            inner_v = set(cur_v); inner_v.discard(s.var)
            inner_nf = set(cur_nf); inner_nf.add(s.var)
            inner_sc = set(cur_scope); inner_sc.add(s.var)
            inner_cp = {k: v for k, v in cur_cp.items() if k != s.var and v != s.var}
            other_w = all_prog_stmts_written_elsewhere | _collect_written_outputs_stmts(
                result + stmts[idx_st + 1:], out_names
            )
            nb = _fold_and_elim_branches_stmts(
                s.body, inner_f, inner_b, inner_v, vec_tensors, inner_nf, inner_sc,
                out_names, other_w, cfg, stats, fresh_counter, inner_cp,
            )
            result.append(ForStmt(s.node_id, s.var, s.bound, nb))

        elif isinstance(s, IfStmt):
            ncond = _fold_and_simplify_expr(s.cond, cur_f, cur_b, cur_v, vec_tensors, cfg, stats, cur_nf, cur_cp)
            cb = _eval_const_bool(ncond)
            other_w = all_prog_stmts_written_elsewhere | _collect_written_outputs_stmts(
                result + stmts[idx_st + 1:], out_names
            )

            if cfg.unreachable_branch_elim and cb is not None:
                taken = s.then_body if cb else s.else_body
                dropped = s.else_body if cb else s.then_body
                taken_w = _collect_written_outputs_stmts(taken, out_names)
                dropped_w = _collect_written_outputs_stmts(dropped, out_names)
                sole_outs = dropped_w - (other_w | taken_w)
                if not sole_outs:
                    stats.unreachable_branches_eliminated += 1
                    opt_taken = _fold_and_elim_branches_stmts(
                        taken, dict(cur_f), dict(cur_b), set(cur_v), vec_tensors,
                        set(cur_nf), set(cur_scope), out_names, other_w, cfg, stats, fresh_counter, dict(cur_cp),
                    )
                    # Capture-avoiding splice into enclosing block!
                    later_vars: Set[str] = set()
                    _collect_free_vars_stmts(stmts[idx_st + 1:], later_vars)
                    spliced = _capture_avoiding_splice(opt_taken, cur_scope | later_vars, fresh_counter)
                    for sp in spliced:
                        result.append(sp)
                        if isinstance(sp, LetStmt):
                            for t in sp.targets:
                                cur_scope.add(t)
                                cur_f.pop(t, None)
                                cur_b.pop(t, None)
                                cur_v.discard(t)
                                cur_nf.discard(t)
                                cur_cp = {k: v for k, v in cur_cp.items() if k != t and v != t}
                            if len(sp.targets) == 1:
                                t0 = sp.targets[0]
                                if cfg.constant_folding:
                                    cv = _eval_const_num(sp.rhs)
                                    cb2 = _eval_const_bool(sp.rhs)
                                    if cv is not None:
                                        cur_f[t0] = cv
                                    elif cb2 is not None:
                                        cur_b[t0] = cb2
                                if cfg.canonicalize and isinstance(sp.rhs, VarRef) and sp.rhs.name != t0 and sp.rhs.name not in vec_tensors:
                                    cur_cp[t0] = sp.rhs.name
                                if _is_vec_like_expr(sp.rhs, cur_v, vec_tensors):
                                    cur_v.add(t0)
                                elif _is_non_f32_expr(sp.rhs, cur_nf):
                                    cur_nf.add(t0)
                    continue
                if cb:
                    opt_t = _fold_and_elim_branches_stmts(
                        s.then_body, dict(cur_f), dict(cur_b), set(cur_v), vec_tensors,
                        set(cur_nf), set(cur_scope), out_names, other_w | dropped_w, cfg, stats, fresh_counter, dict(cur_cp),
                    )
                    result.append(IfStmt(s.node_id, _make_true_expr(), opt_t, s.else_body))
                else:
                    opt_e = _fold_and_elim_branches_stmts(
                        s.else_body, dict(cur_f), dict(cur_b), set(cur_v), vec_tensors,
                        set(cur_nf), set(cur_scope), out_names, other_w | dropped_w, cfg, stats, fresh_counter, dict(cur_cp),
                    )
                    result.append(IfStmt(s.node_id, _make_false_expr(), s.then_body, opt_e))
                continue

            opt_t = _fold_and_elim_branches_stmts(
                s.then_body, dict(cur_f), dict(cur_b), set(cur_v), vec_tensors,
                set(cur_nf), set(cur_scope), out_names,
                other_w | _collect_written_outputs_stmts(s.else_body, out_names),
                cfg, stats, fresh_counter, dict(cur_cp),
            )
            opt_e = _fold_and_elim_branches_stmts(
                s.else_body, dict(cur_f), dict(cur_b), set(cur_v), vec_tensors,
                set(cur_nf), set(cur_scope), out_names,
                other_w | _collect_written_outputs_stmts(opt_t, out_names),
                cfg, stats, fresh_counter, dict(cur_cp),
            )
            if cfg.unreachable_branch_elim and is_total_pure(ncond, cfg.preserve_faults):
                if not opt_t and not opt_e:
                    stats.unreachable_branches_eliminated += 1
                    continue
                if _stmts_struct_eq(opt_t, opt_e):
                    stats.unreachable_branches_eliminated += 1
                    later_vars2: Set[str] = set()
                    _collect_free_vars_stmts(stmts[idx_st + 1:], later_vars2)
                    spliced = _capture_avoiding_splice(opt_t, cur_scope | later_vars2, fresh_counter)
                    for sp in spliced:
                        result.append(sp)
                        if isinstance(sp, LetStmt):
                            for t in sp.targets:
                                cur_scope.add(t)
                    continue
            result.append(IfStmt(s.node_id, ncond, opt_t, opt_e))

        elif isinstance(s, WhileTileStmt):
            new_inits: List[Tuple[str, Expr]] = [
                (cn, _fold_and_simplify_expr(ce, cur_f, cur_b, cur_v, vec_tensors, cfg, stats, cur_nf, cur_cp))
                for cn, ce in s.carry_inits
            ]
            inner_f = dict(cur_f)
            inner_b = dict(cur_b)
            inner_v = set(cur_v)
            inner_nf = set(cur_nf)
            inner_sc = set(cur_scope)
            inner_cp = dict(cur_cp)
            if s.iter_var is not None:
                inner_f.pop(s.iter_var, None)
                inner_b.pop(s.iter_var, None)
                inner_v.discard(s.iter_var)
                inner_nf.add(s.iter_var)
                inner_sc.add(s.iter_var)
                inner_cp = {k: v for k, v in inner_cp.items() if k != s.iter_var and v != s.iter_var}
            for cn, nce in new_inits:
                inner_f.pop(cn, None)
                inner_b.pop(cn, None)
                inner_v.discard(cn)
                inner_sc.add(cn)
                inner_cp = {k: v for k, v in inner_cp.items() if k != cn and v != cn}
                if _is_non_f32_expr(nce, cur_nf):
                    inner_nf.add(cn)
                else:
                    inner_nf.discard(cn)

            ncond = _fold_and_simplify_expr(s.cond, inner_f, inner_b, inner_v, vec_tensors, cfg, stats, inner_nf, inner_cp)
            cb = _eval_const_bool(ncond)
            other_w = all_prog_stmts_written_elsewhere | _collect_written_outputs_stmts(
                result + stmts[idx_st + 1:], out_names
            )
            if cfg.unreachable_branch_elim and cb is False:
                dropped_w = _collect_written_outputs_stmts(s.body, out_names)
                sole_outs = dropped_w - other_w
                if not sole_outs:
                    stats.unreachable_branches_eliminated += 1
                    # Preserve carry_inits as LetStmts before eliminating the dead loop!
                    for cn, nce in new_inits:
                        result.append(LetStmt([cn], nce))
                        cur_f.pop(cn, None)
                        cur_b.pop(cn, None)
                        cur_v.discard(cn)
                        cur_nf.discard(cn)
                        cur_scope.add(cn)
                        cur_cp = {k: v for k, v in cur_cp.items() if k != cn and v != cn}
                        if cfg.constant_folding:
                            cv = _eval_const_num(nce)
                            if cv is not None:
                                cur_f[cn] = cv
                        if cfg.canonicalize and isinstance(nce, VarRef) and nce.name != cn and nce.name not in vec_tensors:
                            cur_cp[cn] = nce.name
                        if _is_non_f32_expr(nce, cur_nf):
                            cur_nf.add(cn)
                    continue

            nb = _fold_and_elim_branches_stmts(
                s.body, inner_f, inner_b, inner_v, vec_tensors, inner_nf, inner_sc,
                out_names, other_w, cfg, stats, fresh_counter, inner_cp,
            )
            # Prepare env for carry_updates: kill any variables bound inside `nb` so outer constants/copies don't leak over them
            upd_f = dict(inner_f)
            upd_b = dict(inner_b)
            upd_v = set(inner_v)
            upd_nf = set(inner_nf)
            upd_cp = dict(inner_cp)
            for bst in nb:
                if isinstance(bst, LetStmt):
                    for t in bst.targets:
                        upd_f.pop(t, None); upd_b.pop(t, None); upd_v.discard(t); upd_nf.discard(t)
                        upd_cp = {k: v for k, v in upd_cp.items() if k != t and v != t}
                    if len(bst.targets) == 1:
                        t0 = bst.targets[0]
                        if cfg.constant_folding:
                            cv = _eval_const_num(bst.rhs)
                            cb2 = _eval_const_bool(bst.rhs)
                            if cv is not None:
                                upd_f[t0] = cv
                            elif cb2 is not None:
                                upd_b[t0] = cb2
                        if cfg.canonicalize and isinstance(bst.rhs, VarRef) and bst.rhs.name != t0 and bst.rhs.name not in vec_tensors:
                            upd_cp[t0] = bst.rhs.name
                        if _is_vec_like_expr(bst.rhs, upd_v, vec_tensors):
                            upd_v.add(t0)
                        elif _is_non_f32_expr(bst.rhs, upd_nf):
                            upd_nf.add(t0)
                elif isinstance(bst, WhileTileStmt):
                    for cn2, nce2 in bst.carry_inits:
                        upd_f.pop(cn2, None); upd_b.pop(cn2, None); upd_v.discard(cn2)
                        upd_cp = {k: v for k, v in upd_cp.items() if k != cn2 and v != cn2}
                        if _is_non_f32_expr(nce2, upd_nf):
                            upd_nf.add(cn2)
                        else:
                            upd_nf.discard(cn2)
            new_upds = [
                (un, _fold_and_simplify_expr(ue, upd_f, upd_b, upd_v, vec_tensors, cfg, stats, upd_nf, upd_cp))
                for un, ue in s.carry_updates
            ]
            result.append(WhileTileStmt(
                s.node_id, ncond, s.max_iters, nb,
                iter_var=s.iter_var, carry_inits=new_inits, carry_updates=new_upds,
            ))
            # Expose carry variables into outer scope (value is loop-dependent, so drop any stale outer const/copy!)
            for cn, nce in new_inits:
                cur_f.pop(cn, None)
                cur_b.pop(cn, None)
                cur_v.discard(cn)
                cur_scope.add(cn)
                cur_cp = {k: v for k, v in cur_cp.items() if k != cn and v != cn}
                if _is_non_f32_expr(nce, cur_nf):
                    cur_nf.add(cn)
                else:
                    cur_nf.discard(cn)
        else:
            result.append(s)
    return result


# ============================================================================
# Pass 3: Dead-Code Elimination (Backward Liveness Analysis on AST)
# ============================================================================

def _dce_tile_fold(f: TileFoldExpr, cfg: OptConfig, stats: OptimizationStats) -> TileFoldExpr:
    live: Set[str] = set()
    _collect_free_vars_expr(f.result, live)
    kept_rev: List[Stmt] = []
    for st in reversed(f.body_stmts):
        if isinstance(st, LetStmt):
            is_used = any(t in live for t in st.targets)
            if not is_used and is_total_pure(st.rhs, cfg.preserve_faults):
                stats.dead_lets_eliminated += 1
                continue
            kept_rev.append(st)
            for t in st.targets:
                live.discard(t)
            _collect_free_vars_expr(st.rhs, live)
        else:
            kept_rev.append(st)
    kept_rev.reverse()
    return TileFoldExpr(f.node_id, f.var, f.bound, f.monoid, kept_rev, f.result)


def _dce_stmts(
    stmts: List[Stmt],
    live_after: Set[str],
    cfg: OptConfig,
    stats: OptimizationStats,
    is_top_level: bool = False,
) -> Tuple[List[Stmt], Set[str]]:
    live = set(live_after)
    kept_rev: List[Stmt] = []

    for s in reversed(stmts):
        if isinstance(s, LetStmt):
            rhs = s.rhs
            if isinstance(rhs, TileFoldExpr):
                rhs = _dce_tile_fold(rhs, cfg, stats)
            is_used = any(t in live for t in s.targets)
            if not is_used and is_total_pure(rhs, cfg.preserve_faults):
                stats.dead_lets_eliminated += 1
                continue
            kept_rev.append(LetStmt(list(s.targets), rhs))
            for t in s.targets:
                live.discard(t)
            _collect_free_vars_expr(rhs, live)

        elif isinstance(s, StoreStmt):
            kept_rev.append(s)
            for ix in s.indices:
                _collect_free_vars_expr(ix, live)
            _collect_free_vars_expr(s.rhs, live)

        elif isinstance(s, IfStmt):
            tb, live_t = _dce_stmts(s.then_body, set(), cfg, stats, is_top_level=False)
            eb, live_e = _dce_stmts(s.else_body, set(), cfg, stats, is_top_level=False)
            if not tb and not eb and is_total_pure(s.cond, cfg.preserve_faults):
                stats.dead_stmts_eliminated += 1
                continue
            kept_rev.append(IfStmt(s.node_id, s.cond, tb, eb))
            live.update(live_t)
            live.update(live_e)
            _collect_free_vars_expr(s.cond, live)

        elif isinstance(s, ForStmt):
            nb, live_b = _dce_stmts(s.body, set(), cfg, stats, is_top_level=False)
            if not nb:
                stats.dead_loops_eliminated += 1
                continue
            kept_rev.append(ForStmt(s.node_id, s.var, s.bound, nb))
            live_b.discard(s.var)
            live.update(live_b)

        elif isinstance(s, ParStmt):
            nb, live_b = _dce_stmts(s.body, set(), cfg, stats, is_top_level=False)
            # Never remove a top-level ML ParStmt if it's the only root statement
            if not nb and not is_top_level:
                stats.dead_loops_eliminated += 1
                continue
            kept_rev.append(ParStmt(s.node_id, s.var, s.bound, nb))
            live_b.discard(s.var)
            live.update(live_b)

        elif isinstance(s, WhileTileStmt):
            carry_names = [cn for cn, _ in s.carry_inits]
            carry_set = set(carry_names)
            cond_vars: Set[str] = set()
            _collect_free_vars_expr(s.cond, cond_vars)
            # Fixed-point liveness across post-loop uses, cond, body, and carry_updates
            needed_carries: Set[str] = {cn for cn in carry_names if cn in live}
            needed_carries.update(cn for cn in carry_names if cn in cond_vars)
            for (cn, ie), (_, ue) in zip(s.carry_inits, s.carry_updates):
                if not is_total_pure(ie, cfg.preserve_faults) or not is_total_pure(ue, cfg.preserve_faults):
                    needed_carries.add(cn)
            while True:
                upd_live_fp: Set[str] = set()
                for cn, ue in s.carry_updates:
                    if cn in needed_carries:
                        _collect_free_vars_expr(ue, upd_live_fp)
                dummy_st = OptimizationStats()
                nb_fp, live_b_fp = _dce_stmts(s.body, upd_live_fp, cfg, dummy_st, is_top_level=False)
                added = {cn for cn in carry_names if cn in live_b_fp and cn not in needed_carries}
                if not added:
                    break
                needed_carries.update(added)

            # Check if entire WhileTileStmt is dead (no live carries, no side-effecting body, pure cond)
            if not needed_carries and not nb_fp and is_total_pure(s.cond, cfg.preserve_faults):
                stats.dead_loops_eliminated += 1
                continue

            # Run final DCE on body with real stats using fixed-point `needed_carries`
            upd_live_final: Set[str] = set()
            kept_inits: List[Tuple[str, Expr]] = []
            kept_updates: List[Tuple[str, Expr]] = []
            for (cn, ie), (un, ue) in zip(s.carry_inits, s.carry_updates):
                if cn in needed_carries:
                    kept_inits.append((cn, ie))
                    kept_updates.append((un, ue))
                    _collect_free_vars_expr(ue, upd_live_final)
                else:
                    stats.dead_lets_eliminated += 1
            nb, live_b = _dce_stmts(s.body, upd_live_final, cfg, stats, is_top_level=False)
            kept_rev.append(WhileTileStmt(
                s.node_id, s.cond, s.max_iters, nb,
                iter_var=s.iter_var, carry_inits=kept_inits, carry_updates=kept_updates,
            ))
            # Update outer liveness: carry vars are defined by WhileTileStmt
            for cn in carry_names:
                live.discard(cn)
            loop_in = set(live_b) | cond_vars
            if s.iter_var is not None:
                loop_in.discard(s.iter_var)
            loop_in -= carry_set
            live.update(loop_in)
            for _, ie in kept_inits:
                _collect_free_vars_expr(ie, live)

        else:
            kept_rev.append(s)

    kept_rev.reverse()
    return kept_rev, live


# ============================================================================
# Pass 4: Alpha-Renaming & Node-ID Canonicalisation
# ============================================================================

def _expr_is_inlineable_in_canon(e: Expr, state_names: Set[str], preserve_faults: bool) -> bool:
    """Return True iff `e` is a pure scalar expression safe to inline at its single use in canonical form."""
    if isinstance(e, (TileFoldExpr, ContractExpr, ContractSp24Expr, BlockScaleExpr, OracleCallExpr, PopOpExpr, RandExpr)):
        return False
    if not is_total_pure(e, preserve_faults):
        return False
    if isinstance(e, IndexExpr):
        if e.tensor in state_names or (len(e.indices) > 0 and e.indices[-1] is None):
            return False
        return all(_expr_is_inlineable_in_canon(ix, state_names, preserve_faults) for ix in e.indices if ix is not None)
    if isinstance(e, GatherExpr):
        if e.tensor in state_names:
            return False
        return all(_expr_is_inlineable_in_canon(ix, state_names, preserve_faults) for ix in e.indices)
    if isinstance(e, UnaryOp):
        return _expr_is_inlineable_in_canon(e.arg, state_names, preserve_faults)
    if isinstance(e, BitOpExpr):
        if e.op == "warp_lut":
            return False
        return all(_expr_is_inlineable_in_canon(a, state_names, preserve_faults) for a in e.args)
    if isinstance(e, BinOp):
        return (
            _expr_is_inlineable_in_canon(e.lhs, state_names, preserve_faults)
            and _expr_is_inlineable_in_canon(e.rhs, state_names, preserve_faults)
        )
    if isinstance(e, MaskExpr):
        return (
            _expr_is_inlineable_in_canon(e.cond, state_names, preserve_faults)
            and _expr_is_inlineable_in_canon(e.true_val, state_names, preserve_faults)
            and _expr_is_inlineable_in_canon(e.false_val, state_names, preserve_faults)
        )
    if isinstance(e, SafeIdxExpr):
        return _expr_is_inlineable_in_canon(e.expr, state_names, preserve_faults)
    if isinstance(e, (NumLit, VarRef)):
        return True
    return False


def _count_var_uses_expr(e: Expr, target: str) -> int:
    if isinstance(e, VarRef):
        return 1 if e.name == target else 0
    if isinstance(e, IndexExpr):
        c = 1 if e.tensor == target else 0
        return c + sum(_count_var_uses_expr(ix, target) for ix in e.indices if ix is not None)
    if isinstance(e, GatherExpr):
        return sum(_count_var_uses_expr(ix, target) for ix in e.indices)
    if isinstance(e, UnaryOp):
        return _count_var_uses_expr(e.arg, target)
    if isinstance(e, BitOpExpr):
        return sum(_count_var_uses_expr(a, target) for a in e.args)
    if isinstance(e, BinOp):
        return _count_var_uses_expr(e.lhs, target) + _count_var_uses_expr(e.rhs, target)
    if isinstance(e, MaskExpr):
        return (
            _count_var_uses_expr(e.cond, target)
            + _count_var_uses_expr(e.true_val, target)
            + _count_var_uses_expr(e.false_val, target)
        )
    if isinstance(e, LetExpr):
        cnt = 0
        for st in e.stmts:
            cnt += _count_var_uses_expr(st.rhs, target)
            if target in st.targets:
                return cnt
        return cnt + _count_var_uses_expr(e.result, target)
    if isinstance(e, ContractExpr):
        return _count_var_uses_expr(e.lhs, target) + _count_var_uses_expr(e.rhs, target)
    if isinstance(e, ContractSp24Expr):
        return _count_var_uses_expr(e.a_nz, target) + _count_var_uses_expr(e.a_meta, target) + _count_var_uses_expr(e.b, target)
    if isinstance(e, BlockScaleExpr):
        return _count_var_uses_expr(e.expr, target) + _count_var_uses_expr(e.scale, target)
    if isinstance(e, SliceRange):
        return (
            (0 if e.start is None else _count_var_uses_expr(e.start, target))
            + (0 if e.stop is None else _count_var_uses_expr(e.stop, target))
            + (0 if e.step is None else _count_var_uses_expr(e.step, target))
        )
    if isinstance(e, TupleExpr):
        return sum(_count_var_uses_expr(el, target) for el in e.elems)
    if isinstance(e, RandExpr):
        return (
            _count_var_uses_expr(e.seed, target)
            + _count_var_uses_expr(e.stream, target)
            + _count_var_uses_expr(e.step, target)
        )
    if isinstance(e, SafeIdxExpr):
        return _count_var_uses_expr(e.expr, target)
    if isinstance(e, ClampExpr):
        return _count_var_uses_expr(e.expr, target) + _count_var_uses_expr(e.lo, target) + _count_var_uses_expr(e.hi, target)
    if isinstance(e, OuterExpr):
        return _count_var_uses_expr(e.lhs, target) + _count_var_uses_expr(e.rhs, target)
    if isinstance(e, SortExpr):
        return _count_var_uses_expr(e.expr, target)
    if isinstance(e, ScanFoldExpr):
        if e.var == target:
            return 0
        inner_free: Set[str] = set()
        _collect_free_vars_expr(e, inner_free)
        return 2 if target in inner_free else 0
    if isinstance(e, PopOpExpr):
        return 0 if e.arg is None else _count_var_uses_expr(e.arg, target)
    if isinstance(e, OracleCallExpr):
        return _count_var_uses_expr(e.arg, target)
    if isinstance(e, TileFoldExpr):
        if e.var == target:
            return 0
        # Inside a loop/fold body counts as >= 2 (don't hoist/sink into loops!)
        inner_free: Set[str] = set()
        _collect_free_vars_expr(e, inner_free)
        return 2 if target in inner_free else 0
    return 0


def _subst_var_expr(e: Expr, target: str, repl: Expr) -> Expr:
    if isinstance(e, VarRef):
        return copy.deepcopy(repl) if e.name == target else e
    if isinstance(e, IndexExpr):
        return IndexExpr(e.tensor, [None if ix is None else _subst_var_expr(ix, target, repl) for ix in e.indices], e.transposed)
    if isinstance(e, GatherExpr):
        return GatherExpr(e.tensor, [_subst_var_expr(ix, target, repl) for ix in e.indices])
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _subst_var_expr(e.arg, target, repl))
    if isinstance(e, BitOpExpr):
        return BitOpExpr(e.op, [_subst_var_expr(a, target, repl) for a in e.args])
    if isinstance(e, BinOp):
        return BinOp(e.op, _subst_var_expr(e.lhs, target, repl), _subst_var_expr(e.rhs, target, repl))
    if isinstance(e, MaskExpr):
        return MaskExpr(_subst_var_expr(e.cond, target, repl), _subst_var_expr(e.true_val, target, repl), _subst_var_expr(e.false_val, target, repl))
    if isinstance(e, LetExpr):
        new_sts: List[LetStmt] = []
        shadowed_t = False
        for st in e.stmts:
            if shadowed_t:
                new_sts.append(st)
            else:
                new_sts.append(LetStmt(list(st.targets), _subst_var_expr(st.rhs, target, repl)))
                if target in st.targets:
                    shadowed_t = True
        return LetExpr(new_sts, e.result if shadowed_t else _subst_var_expr(e.result, target, repl))
    if isinstance(e, ContractExpr):
        return ContractExpr(e.node_id, _subst_var_expr(e.lhs, target, repl), _subst_var_expr(e.rhs, target, repl))
    if isinstance(e, ContractSp24Expr):
        return ContractSp24Expr(e.node_id, _subst_var_expr(e.a_nz, target, repl), _subst_var_expr(e.a_meta, target, repl), _subst_var_expr(e.b, target, repl))
    if isinstance(e, BlockScaleExpr):
        return BlockScaleExpr(_subst_var_expr(e.expr, target, repl), _subst_var_expr(e.scale, target, repl), e.block_size)
    if isinstance(e, SliceRange):
        return SliceRange(
            None if e.start is None else _subst_var_expr(e.start, target, repl),
            None if e.stop is None else _subst_var_expr(e.stop, target, repl),
            None if e.step is None else _subst_var_expr(e.step, target, repl),
        )
    if isinstance(e, TupleExpr):
        return TupleExpr([_subst_var_expr(el, target, repl) for el in e.elems])
    if isinstance(e, RandExpr):
        return RandExpr(e.op, _subst_var_expr(e.seed, target, repl), _subst_var_expr(e.stream, target, repl), _subst_var_expr(e.step, target, repl), e.bound_dim)
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _subst_var_expr(e.expr, target, repl), e.bound_dim)
    if isinstance(e, ClampExpr):
        return ClampExpr(_subst_var_expr(e.expr, target, repl), _subst_var_expr(e.lo, target, repl), _subst_var_expr(e.hi, target, repl))
    if isinstance(e, OuterExpr):
        return OuterExpr(_subst_var_expr(e.lhs, target, repl), _subst_var_expr(e.rhs, target, repl))
    if isinstance(e, SortExpr):
        return SortExpr(e.op, _subst_var_expr(e.expr, target, repl))
    if isinstance(e, PopOpExpr):
        return PopOpExpr(e.op, e.tensor, None if e.arg is None else _subst_var_expr(e.arg, target, repl))
    if isinstance(e, OracleCallExpr):
        return OracleCallExpr(e.oracle, _subst_var_expr(e.arg, target, repl))
    return e


def _inline_single_use_stmts(stmts: List[Stmt], state_names: Set[str], preserve_faults: bool) -> List[Stmt]:
    """Inline single-use pure scalar `let` bindings in the same straight-line block for canonicalisation."""
    # Recurse into child blocks first
    cur: List[Stmt] = []
    for s in stmts:
        if isinstance(s, ParStmt):
            cur.append(ParStmt(s.node_id, s.var, s.bound, _inline_single_use_stmts(s.body, state_names, preserve_faults)))
        elif isinstance(s, ForStmt):
            cur.append(ForStmt(s.node_id, s.var, s.bound, _inline_single_use_stmts(s.body, state_names, preserve_faults)))
        elif isinstance(s, IfStmt):
            cur.append(IfStmt(
                s.node_id, s.cond,
                _inline_single_use_stmts(s.then_body, state_names, preserve_faults),
                _inline_single_use_stmts(s.else_body, state_names, preserve_faults),
            ))
        elif isinstance(s, WhileTileStmt):
            cur.append(WhileTileStmt(
                s.node_id, s.cond, s.max_iters,
                _inline_single_use_stmts(s.body, state_names, preserve_faults),
                iter_var=s.iter_var, carry_inits=list(s.carry_inits), carry_updates=list(s.carry_updates),
            ))
        elif isinstance(s, LetStmt) and isinstance(s.rhs, TileFoldExpr):
            f = s.rhs
            nb = _inline_single_use_stmts(f.body_stmts, state_names, preserve_faults)
            cur.append(LetStmt(list(s.targets), TileFoldExpr(f.node_id, f.var, f.bound, f.monoid, nb, f.result)))
        else:
            cur.append(s)

    # Now iteratively inline single-use pure scalar lets within `cur`
    changed = True
    while changed:
        changed = False
        for i, s in enumerate(cur):
            if not (isinstance(s, LetStmt) and len(s.targets) == 1):
                continue
            v = s.targets[0]
            if not _expr_is_inlineable_in_canon(s.rhs, state_names, preserve_faults):
                continue
            rhs_free: Set[str] = set()
            _collect_free_vars_expr(s.rhs, rhs_free)
            # Count uses of `v` in cur[i+1:] up to any re-binding of `v`, ensuring no shadowing of rhs_free
            total_uses = 0
            use_stmt_idx = -1
            safe = True
            for j in range(i + 1, len(cur)):
                sj = cur[j]
                if isinstance(sj, LetStmt):
                    u = _count_var_uses_expr(sj.rhs, v)
                    if u > 0:
                        total_uses += u
                        use_stmt_idx = j
                    if v in sj.targets:
                        break
                    if any(t in rhs_free for t in sj.targets):
                        # Subsequent statements would see shadowed rhs_free
                        rem_free: Set[str] = set()
                        _collect_free_vars_stmts(cur[j + 1:], rem_free)
                        if v in rem_free:
                            safe = False
                        break
                elif isinstance(sj, StoreStmt):
                    u = sum(_count_var_uses_expr(ix, v) for ix in sj.indices) + _count_var_uses_expr(sj.rhs, v)
                    if u > 0:
                        total_uses += u
                        use_stmt_idx = j
                elif isinstance(sj, IfStmt):
                    u_c = _count_var_uses_expr(sj.cond, v)
                    inner_f: Set[str] = set()
                    _collect_free_vars_stmts(sj.then_body, inner_f)
                    _collect_free_vars_stmts(sj.else_body, inner_f)
                    if v in inner_f:
                        safe = False
                        break
                    if u_c > 0:
                        total_uses += u_c
                        use_stmt_idx = j
                elif isinstance(sj, WhileTileStmt):
                    inner_f2: Set[str] = set()
                    _collect_free_vars_stmts([sj], inner_f2)
                    if v in inner_f2:
                        safe = False
                        break
                    if any(cn == v for cn, _ in sj.carry_inits):
                        break
                    if any(cn in rhs_free for cn, _ in sj.carry_inits):
                        rem_free_w: Set[str] = set()
                        _collect_free_vars_stmts(cur[j + 1:], rem_free_w)
                        if v in rem_free_w:
                            safe = False
                        break
                else:
                    # Don't sink into ParStmt / ForStmt loops!
                    inner_f2 = set()
                    _collect_free_vars_stmts([sj], inner_f2)
                    if v in inner_f2:
                        safe = False
                        break
            if safe and total_uses == 1 and use_stmt_idx > i:
                uj = cur[use_stmt_idx]
                if isinstance(uj, LetStmt):
                    cur[use_stmt_idx] = LetStmt(list(uj.targets), _subst_var_expr(uj.rhs, v, s.rhs))
                elif isinstance(uj, StoreStmt):
                    cur[use_stmt_idx] = StoreStmt(
                        uj.node_id, uj.target,
                        [_subst_var_expr(ix, v, s.rhs) for ix in uj.indices],
                        _subst_var_expr(uj.rhs, v, s.rhs), uj.is_atomic,
                    )
                elif isinstance(uj, IfStmt):
                    cur[use_stmt_idx] = IfStmt(uj.node_id, _subst_var_expr(uj.cond, v, s.rhs), uj.then_body, uj.else_body)
                del cur[i]
                changed = True
                break
    return cur


def alpha_canonicalize_program(prog: BeanProgram) -> BeanProgram:
    """Deterministically alpha-rename local binders and normalize AST node IDs.

    Public signature names (inputs, states, outputs, oracles, dims) are preserved verbatim.
    Two programs that differ only in local variable names or AST node IDs map to the exact
    same canonical `BeanProgram`.
    """
    v_cnt = [0]
    p_cnt = [0]
    f_cnt = [0]
    c_cnt = [0]
    l_cnt = [0]
    if_cnt = [0]
    wt_cnt = [0]
    s_cnt = [0]

    reserved: Set[str] = (
        {p.name for p in prog.all_params()}
        | {o.name for o in prog.oracles}
        | set(prog.dim_symbols())
    )

    def fresh_var() -> str:
        while True:
            cand = f"v{v_cnt[0]}"
            v_cnt[0] += 1
            if cand not in reserved:
                return cand

    def canon_expr(e: Expr, env: Dict[str, str]) -> Expr:
        if isinstance(e, NumLit):
            return NumLit(_norm_zero(e.value) if math.isfinite(e.value) else e.value)
        if isinstance(e, VarRef):
            return VarRef(env.get(e.name, e.name))
        if isinstance(e, IndexExpr):
            tn = env.get(e.tensor, e.tensor)
            return IndexExpr(tn, [None if ix is None else canon_expr(ix, env) for ix in e.indices], e.transposed)
        if isinstance(e, GatherExpr):
            return GatherExpr(e.tensor, [canon_expr(ix, env) for ix in e.indices])
        if isinstance(e, UnaryOp):
            return UnaryOp(e.op, canon_expr(e.arg, env))
        if isinstance(e, BitOpExpr):
            return BitOpExpr(e.op, [canon_expr(a, env) for a in e.args])
        if isinstance(e, BinOp):
            return BinOp(e.op, canon_expr(e.lhs, env), canon_expr(e.rhs, env))
        if isinstance(e, MaskExpr):
            return MaskExpr(canon_expr(e.cond, env), canon_expr(e.true_val, env), canon_expr(e.false_val, env))
        if isinstance(e, LetExpr):
            inner = dict(env)
            nb, inner2 = canon_stmts(e.stmts, inner)
            return LetExpr([s for s in nb if isinstance(s, LetStmt)], canon_expr(e.result, inner2))
        if isinstance(e, ContractExpr):
            cid = f"c{c_cnt[0]}"; c_cnt[0] += 1
            return ContractExpr(cid, canon_expr(e.lhs, env), canon_expr(e.rhs, env))
        if isinstance(e, ContractSp24Expr):
            cid = f"c{c_cnt[0]}"; c_cnt[0] += 1
            return ContractSp24Expr(cid, canon_expr(e.a_nz, env), canon_expr(e.a_meta, env), canon_expr(e.b, env))
        if isinstance(e, BlockScaleExpr):
            return BlockScaleExpr(canon_expr(e.expr, env), canon_expr(e.scale, env), e.block_size)
        if isinstance(e, SliceRange):
            return SliceRange(
                None if e.start is None else canon_expr(e.start, env),
                None if e.stop is None else canon_expr(e.stop, env),
                None if e.step is None else canon_expr(e.step, env),
            )
        if isinstance(e, TupleExpr):
            return TupleExpr([canon_expr(el, env) for el in e.elems])
        if isinstance(e, TileFoldExpr):
            fid = f"f{f_cnt[0]}"; f_cnt[0] += 1
            nv = fresh_var()
            inner = dict(env)
            inner[e.var] = nv
            nb, inner2 = canon_stmts(e.body_stmts, inner)
            return TileFoldExpr(fid, nv, e.bound, e.monoid, nb, canon_expr(e.result, inner2))
        if isinstance(e, RandExpr):
            return RandExpr(e.op, canon_expr(e.seed, env), canon_expr(e.stream, env), canon_expr(e.step, env), e.bound_dim)
        if isinstance(e, SafeIdxExpr):
            return SafeIdxExpr(e.op, canon_expr(e.expr, env), e.bound_dim)
        if isinstance(e, ClampExpr):
            return ClampExpr(canon_expr(e.expr, env), canon_expr(e.lo, env), canon_expr(e.hi, env))
        if isinstance(e, OuterExpr):
            return OuterExpr(canon_expr(e.lhs, env), canon_expr(e.rhs, env))
        if isinstance(e, PermuteExpr):
            return PermuteExpr(e.tensor, list(e.perm))
        if isinstance(e, SortExpr):
            return SortExpr(e.op, canon_expr(e.expr, env))
        if isinstance(e, ScanFoldExpr):
            fid = f"sf{f_cnt[0]}"; f_cnt[0] += 1
            nv = fresh_var()
            inner = dict(env)
            inner[e.var] = nv
            nrst = None if e.reset_cond is None else canon_expr(e.reset_cond, inner)
            nb, inner2 = canon_stmts(e.body_stmts, inner)
            return ScanFoldExpr(fid, nv, e.bound, e.monoid, nb, canon_expr(e.result, inner2), nrst)
        if isinstance(e, PopOpExpr):
            return PopOpExpr(e.op, e.tensor, None if e.arg is None else canon_expr(e.arg, env))
        if isinstance(e, OracleCallExpr):
            return OracleCallExpr(e.oracle, canon_expr(e.arg, env))
        return e

    def canon_stmts(stmts: Sequence[Stmt], env: Dict[str, str]) -> Tuple[List[Stmt], Dict[str, str]]:
        cur = dict(env)
        out: List[Stmt] = []
        for s in stmts:
            if isinstance(s, LetStmt):
                nrhs = canon_expr(s.rhs, cur)
                new_tgts: List[str] = []
                for t in s.targets:
                    nv = fresh_var()
                    cur[t] = nv
                    new_tgts.append(nv)
                out.append(LetStmt(new_tgts, nrhs))
            elif isinstance(s, StoreStmt):
                sid = f"s{s_cnt[0]}"; s_cnt[0] += 1
                out.append(StoreStmt(
                    sid, s.target, [canon_expr(ix, cur) for ix in s.indices],
                    canon_expr(s.rhs, cur), s.is_atomic,
                ))
            elif isinstance(s, ParStmt):
                pid = f"p{p_cnt[0]}"; p_cnt[0] += 1
                nv = fresh_var()
                inner = dict(cur)
                inner[s.var] = nv
                nb, _ = canon_stmts(s.body, inner)
                out.append(ParStmt(pid, nv, s.bound, nb))
            elif isinstance(s, ForStmt):
                lid = f"l{l_cnt[0]}"; l_cnt[0] += 1
                nv = fresh_var()
                inner = dict(cur)
                inner[s.var] = nv
                nb, _ = canon_stmts(s.body, inner)
                out.append(ForStmt(lid, nv, s.bound, nb))
            elif isinstance(s, IfStmt):
                iid = f"if{if_cnt[0]}"; if_cnt[0] += 1
                nc = canon_expr(s.cond, cur)
                tb, _ = canon_stmts(s.then_body, dict(cur))
                eb, _ = canon_stmts(s.else_body, dict(cur))
                out.append(IfStmt(iid, nc, tb, eb))
            elif isinstance(s, WhileTileStmt):
                wtid = f"wt{wt_cnt[0]}"; wt_cnt[0] += 1
                new_inits_c: List[Tuple[str, Expr]] = []
                new_cnames_c: List[str] = []
                inner_wt = dict(cur)
                new_iv: Optional[str] = None
                if s.iter_var is not None:
                    new_iv = fresh_var()
                    inner_wt[s.iter_var] = new_iv
                for cn, ce in s.carry_inits:
                    nce = canon_expr(ce, cur)
                    ncn = fresh_var()
                    new_cnames_c.append(ncn)
                    new_inits_c.append((ncn, nce))
                    inner_wt[cn] = ncn
                nc = canon_expr(s.cond, inner_wt)
                nb, inner_wt2 = canon_stmts(s.body, inner_wt)
                new_upds_c = [(ncn, canon_expr(ue, inner_wt2)) for (_, ue), ncn in zip(s.carry_updates, new_cnames_c)]
                out.append(WhileTileStmt(
                    wtid, nc, s.max_iters, nb,
                    iter_var=new_iv, carry_inits=new_inits_c, carry_updates=new_upds_c,
                ))
                for (cn, _), ncn in zip(s.carry_inits, new_cnames_c):
                    cur[cn] = ncn
            else:
                out.append(s)
        return out, cur

    new_body, _ = canon_stmts(prog.body, {})
    return BeanProgram(
        name=prog.name,
        inputs=copy.deepcopy(prog.inputs),
        outputs=copy.deepcopy(prog.outputs),
        body=new_body,
        states=copy.deepcopy(prog.states),
        oracles=copy.deepcopy(prog.oracles),
    )


def _opt_expr_to_dict(e: Expr) -> Dict[str, Any]:
    if isinstance(e, AbsentExpr):
        return {"k": "AbsentExpr"}
    if isinstance(e, NumLit):
        return {"k": "NumLit", "v": e.value}
    if isinstance(e, VarRef):
        return {"k": "VarRef", "n": e.name}
    if isinstance(e, IndexExpr):
        return {
            "k": "IndexExpr", "t": e.tensor,
            "idx": [None if ix is None else _opt_expr_to_dict(ix) for ix in e.indices],
            "T": e.transposed,
        }
    if isinstance(e, UnaryOp):
        return {"k": "UnaryOp", "op": e.op, "a": _opt_expr_to_dict(e.arg)}
    if isinstance(e, BitOpExpr):
        return {"k": "BitOpExpr", "op": e.op, "args": [_opt_expr_to_dict(a) for a in e.args]}
    if isinstance(e, BinOp):
        return {"k": "BinOp", "op": e.op, "l": _opt_expr_to_dict(e.lhs), "r": _opt_expr_to_dict(e.rhs)}
    if isinstance(e, MaskExpr):
        return {"k": "MaskExpr", "c": _opt_expr_to_dict(e.cond), "t": _opt_expr_to_dict(e.true_val), "f": _opt_expr_to_dict(e.false_val)}
    if isinstance(e, LetExpr):
        return {"k": "LetExpr", "st": [_opt_stmt_to_dict(s) for s in e.stmts], "res": _opt_expr_to_dict(e.result)}
    if isinstance(e, ContractExpr):
        return {"k": "ContractExpr", "id": e.node_id, "l": _opt_expr_to_dict(e.lhs), "r": _opt_expr_to_dict(e.rhs)}
    if isinstance(e, ContractSp24Expr):
        return {"k": "ContractSp24Expr", "id": e.node_id, "nz": _opt_expr_to_dict(e.a_nz), "m": _opt_expr_to_dict(e.a_meta), "r": _opt_expr_to_dict(e.b)}
    if isinstance(e, BlockScaleExpr):
        return {"k": "BlockScaleExpr", "e": _opt_expr_to_dict(e.expr), "s": _opt_expr_to_dict(e.scale), "bs": e.block_size}
    if isinstance(e, SliceRange):
        return {
            "k": "SliceRange",
            "a": None if e.start is None else _opt_expr_to_dict(e.start),
            "b": None if e.stop is None else _opt_expr_to_dict(e.stop),
            "st": None if e.step is None else _opt_expr_to_dict(e.step),
        }
    if isinstance(e, TupleExpr):
        return {"k": "TupleExpr", "el": [_opt_expr_to_dict(x) for x in e.elems]}
    if isinstance(e, TileFoldExpr):
        return {
            "k": "TileFoldExpr", "id": e.node_id, "v": e.var, "b": e.bound, "m": e.monoid,
            "st": [_opt_stmt_to_dict(s) for s in e.body_stmts], "res": _opt_expr_to_dict(e.result),
        }
    if isinstance(e, RandExpr):
        return {
            "k": "RandExpr", "op": e.op,
            "s": _opt_expr_to_dict(e.seed), "st": _opt_expr_to_dict(e.stream), "k2": _opt_expr_to_dict(e.step),
            "d": e.bound_dim,
        }
    if isinstance(e, SafeIdxExpr):
        return {"k": "SafeIdxExpr", "op": e.op, "e": _opt_expr_to_dict(e.expr), "d": e.bound_dim}
    if isinstance(e, GatherExpr):
        return {"k": "GatherExpr", "t": e.tensor, "idx": [_opt_expr_to_dict(x) for x in e.indices]}
    if isinstance(e, PopOpExpr):
        return {"k": "PopOpExpr", "op": e.op, "t": e.tensor, "a": None if e.arg is None else _opt_expr_to_dict(e.arg)}
    if isinstance(e, ClampExpr):
        return {"k": "ClampExpr", "e": _opt_expr_to_dict(e.expr), "lo": _opt_expr_to_dict(e.lo), "hi": _opt_expr_to_dict(e.hi)}
    if isinstance(e, OuterExpr):
        return {"k": "OuterExpr", "l": _opt_expr_to_dict(e.lhs), "r": _opt_expr_to_dict(e.rhs)}
    if isinstance(e, PermuteExpr):
        return {"k": "PermuteExpr", "t": e.tensor, "p": list(e.perm)}
    if isinstance(e, SortExpr):
        return {"k": "SortExpr", "op": e.op, "e": _opt_expr_to_dict(e.expr)}
    if isinstance(e, ScanFoldExpr):
        return {
            "k": "ScanFoldExpr", "id": e.node_id, "v": e.var, "b": e.bound, "m": e.monoid,
            "st": [_opt_stmt_to_dict(s) for s in e.body_stmts], "res": _opt_expr_to_dict(e.result),
            "rst": None if e.reset_cond is None else _opt_expr_to_dict(e.reset_cond),
            "inc": bool(e.inclusive), "rev": bool(e.reverse),
        }
    if isinstance(e, OracleCallExpr):
        return {"k": "OracleCallExpr", "o": e.oracle, "a": _opt_expr_to_dict(e.arg)}
    raise TypeError(f"Unknown Expr {type(e)}")


def _opt_stmt_to_dict(s: Stmt) -> Dict[str, Any]:
    if isinstance(s, ParStmt):
        return {"k": "ParStmt", "id": s.node_id, "v": s.var, "b": s.bound, "body": [_opt_stmt_to_dict(x) for x in s.body]}
    if isinstance(s, ForStmt):
        return {"k": "ForStmt", "id": s.node_id, "v": s.var, "b": s.bound, "body": [_opt_stmt_to_dict(x) for x in s.body]}
    if isinstance(s, IfStmt):
        return {
            "k": "IfStmt", "id": s.node_id, "c": _opt_expr_to_dict(s.cond),
            "t": [_opt_stmt_to_dict(x) for x in s.then_body], "e": [_opt_stmt_to_dict(x) for x in s.else_body],
        }
    if isinstance(s, WhileTileStmt):
        return {
            "k": "WhileTileStmt", "id": s.node_id, "c": _opt_expr_to_dict(s.cond),
            "mi": int(s.max_iters), "iv": s.iter_var,
            "ci": [[cn, _opt_expr_to_dict(ce)] for cn, ce in s.carry_inits],
            "body": [_opt_stmt_to_dict(x) for x in s.body],
            "cu": [[un, _opt_expr_to_dict(ue)] for un, ue in s.carry_updates],
        }
    if isinstance(s, LetStmt):
        return {"k": "LetStmt", "tgts": list(s.targets), "rhs": _opt_expr_to_dict(s.rhs)}
    if isinstance(s, StoreStmt):
        return {
            "k": "StoreStmt", "id": s.node_id, "t": s.target,
            "idx": [_opt_expr_to_dict(x) for x in s.indices], "rhs": _opt_expr_to_dict(s.rhs), "atom": s.is_atomic,
        }
    raise TypeError(f"Unknown Stmt {type(s)}")


def _program_canonical_json(prog: BeanProgram) -> str:
    """Serialize a BeanProgram deterministically for canonical hashing (excluding program name)."""
    d: Dict[str, Any] = {
        "inputs": [{"n": p.name, "dt": p.dtype, "sh": list(p.shape)} for p in prog.inputs],
        "outputs": [{"n": p.name, "dt": p.dtype, "sh": list(p.shape)} for p in prog.outputs],
        "body": [_opt_stmt_to_dict(s) for s in prog.body],
    }
    if prog.states:
        d["states"] = [{"n": p.name, "dt": p.dtype, "sh": list(p.shape)} for p in prog.states]
    if prog.oracles:
        d["oracles"] = [
            {"n": o.name, "adt": o.arg_dtype, "adim": o.arg_dim, "rdt": o.ret_dtype}
            for o in prog.oracles
        ]
    return json.dumps(d, sort_keys=True)


def canonical_program_hash(prog: BeanProgram, config: Optional[OptConfig] = None) -> str:
    """Compute a 16-hex semantic canonical hash invariant to dead code, unfolded constants,
    unreachable branches, commuted operands, and local variable naming."""
    opt = optimize_program(prog, config=config)
    return opt.canonical_hash


# ============================================================================
# Top-Level AST Optimization Driver
# ============================================================================

def _ensure_nonempty_body(orig_body: List[Stmt], opt_body: List[Stmt]) -> List[Stmt]:
    """Ensure typechecker non-empty body invariant holds if everything collapsed."""
    return opt_body if opt_body else copy.deepcopy(orig_body)


def optimize_program(
    prog: BeanProgram,
    config: Optional[OptConfig] = None,
    *,
    original_genome: Optional[Sequence[int]] = None,
    original_schedules: Optional[Dict[str, Sequence[int]]] = None,
    verify_typecheck: bool = True,
) -> OptimizedProgram:
    """Run semantics-preserving constant folding, unreachable branch elimination, DCE,
    and canonicalisation to a fixpoint without mutating `prog` or any raw genome."""
    cfg = config or OptConfig()
    orig_copy = copy.deepcopy(prog)
    cur_body = copy.deepcopy(prog.body)
    stats = OptimizationStats()

    out_names = {p.name for p in prog.outputs}
    vec_tensors = {
        p.name for p in (prog.inputs + prog.states)
        if len(p.shape) == 1 and p.dtype in ("f32", "f16", "bf16")
    }
    base_non_f32: Set[str] = set(prog.dim_symbols()) | {
        p.name for p in prog.inputs if not p.shape and p.dtype == "i32"
    }
    base_scope: Set[str] = (
        {p.name for p in prog.all_params()}
        | {o.name for o in prog.oracles}
        | set(prog.dim_symbols())
    )
    fresh_counter = [0]

    for rnd in range(max(1, cfg.max_rounds)):
        before_snapshot = repr(cur_body)
        if cfg.constant_folding or cfg.unreachable_branch_elim or cfg.canonicalize:
            cur_body = _fold_and_elim_branches_stmts(
                cur_body, {}, {}, set(), vec_tensors, set(base_non_f32),
                set(base_scope), out_names, set(), cfg, stats, fresh_counter,
            )
        if cfg.dead_code_elim:
            cur_body, _ = _dce_stmts(cur_body, set(), cfg, stats, is_top_level=True)
        cur_body = _ensure_nonempty_body(orig_copy.body, cur_body)
        stats.rounds = rnd + 1
        if repr(cur_body) == before_snapshot:
            break

    opt_prog = BeanProgram(
        name=orig_copy.name,
        inputs=copy.deepcopy(orig_copy.inputs),
        outputs=copy.deepcopy(orig_copy.outputs),
        body=cur_body,
        states=copy.deepcopy(orig_copy.states),
        oracles=copy.deepcopy(orig_copy.oracles),
    )

    if verify_typecheck:
        typecheck_program(opt_prog)

    # Canonical form: inline single-use pure scalar lets, alpha-rename, and sort commutative ops to fixpoint!
    state_names = {p.name for p in prog.states}
    canon_body = _inline_single_use_stmts(copy.deepcopy(opt_prog.body), state_names, cfg.preserve_faults)
    canon_prog = BeanProgram(
        name=opt_prog.name,
        inputs=copy.deepcopy(opt_prog.inputs),
        outputs=copy.deepcopy(opt_prog.outputs),
        body=_ensure_nonempty_body(opt_prog.body, canon_body),
        states=copy.deepcopy(opt_prog.states),
        oracles=copy.deepcopy(opt_prog.oracles),
    )
    canon_prog = alpha_canonicalize_program(canon_prog)
    if cfg.canonicalize:
        dummy_stats = OptimizationStats()
        canon_body2 = _fold_and_elim_branches_stmts(
            copy.deepcopy(canon_prog.body), {}, {}, set(), vec_tensors, set(base_non_f32),
            set(base_scope), out_names, set(), cfg, dummy_stats, [0],
        )
        canon_body2 = _inline_single_use_stmts(canon_body2, state_names, cfg.preserve_faults)
        canon_prog = BeanProgram(
            name=canon_prog.name,
            inputs=copy.deepcopy(canon_prog.inputs),
            outputs=copy.deepcopy(canon_prog.outputs),
            body=_ensure_nonempty_body(canon_prog.body, canon_body2),
            states=copy.deepcopy(canon_prog.states),
            oracles=copy.deepcopy(canon_prog.oracles),
        )
        canon_prog = alpha_canonicalize_program(canon_prog)

    if verify_typecheck:
        typecheck_program(canon_prog)

    chash = hashlib.sha256(_program_canonical_json(canon_prog).encode("utf-8")).hexdigest()[:16]

    frozen_genome = None if original_genome is None else tuple(int(b) & 0xFF for b in original_genome)
    frozen_scheds = (
        {k: tuple(int(x) for x in v) for k, v in original_schedules.items()}
        if original_schedules is not None
        else {}
    )

    return OptimizedProgram(
        original_program=orig_copy,
        optimized_program=opt_prog,
        canonical_program=canon_prog,
        canonical_hash=chash,
        stats=stats,
        original_genome=frozen_genome,
        original_schedules=frozen_scheds,
    )


def canonicalize_program(prog: BeanProgram, config: Optional[OptConfig] = None) -> BeanProgram:
    """Return the semantics-preserving canonicalized `BeanProgram` without mutating `prog`."""
    return optimize_program(prog, config=config).canonical_program


# ============================================================================
# Algorithmic Bytecode Optimizer (`CompiledBytecode` -> `OptimizedBytecode`)
# ============================================================================

@dataclass
class _VMSimple:
    ins: VMInstr


@dataclass
class _VMIf:
    hdr: VMInstr
    then_body: List[Any]
    else_body: List[Any]


@dataclass
class _VMFor:
    hdr: VMInstr
    body: List[Any]


def _parse_vm_tree(instrs: List[VMInstr]) -> List[Any]:
    stack: List[List[Any]] = [[]]
    kind_stack: List[Tuple[str, VMInstr, Optional[List[Any]]]] = []

    for ins in instrs:
        if ins.op == OP_ENTER_FOR:
            kind_stack.append(("for", ins, None))
            stack.append([])
        elif ins.op == OP_ENTER_IF:
            kind_stack.append(("if", ins, None))
            stack.append([])
        elif ins.op == OP_ELSE:
            then_nodes = stack.pop()
            kind, hdr, _ = kind_stack.pop()
            kind_stack.append((kind, hdr, then_nodes))
            stack.append([])
        elif ins.op == OP_END_BLOCK:
            body_nodes = stack.pop()
            kind, hdr, saved_then = kind_stack.pop()
            if kind == "for":
                stack[-1].append(_VMFor(hdr, body_nodes))
            else:
                if saved_then is None:
                    stack[-1].append(_VMIf(hdr, body_nodes, []))
                else:
                    stack[-1].append(_VMIf(hdr, saved_then, body_nodes))
        else:
            stack[-1].append(_VMSimple(ins))
    return stack[0]


def _flatten_vm_tree(nodes: List[Any]) -> List[VMInstr]:
    """Flatten structured VM tree back to `List[VMInstr]` with exact resolved 32-bit `jump_pc`."""
    out: List[VMInstr] = []

    def emit_list(ns: List[Any]) -> None:
        for nd in ns:
            if isinstance(nd, _VMSimple):
                out.append(VMInstr(nd.ins.op, nd.ins.subop, nd.ins.dst, nd.ins.a, nd.ins.b, nd.ins.c, nd.ins.imm_f, 0))
            elif isinstance(nd, _VMFor):
                hdr_pc = len(out)
                out.append(VMInstr(OP_ENTER_FOR, nd.hdr.subop, nd.hdr.dst, nd.hdr.a, nd.hdr.b, nd.hdr.c, 0.0, 0))
                emit_list(nd.body)
                end_pc = len(out)
                # subop = 1 marks END of FOR loop; OP_ENTER_FOR.jump_pc points to end_pc itself (matching bean_alg_vm.cu!)
                out.append(VMInstr(OP_END_BLOCK, 1, 0, 0, 0, 0, 0.0, hdr_pc))
                h = out[hdr_pc]
                out[hdr_pc] = VMInstr(h.op, h.subop, h.dst, h.a, h.b, h.c, h.imm_f, end_pc)
            elif isinstance(nd, _VMIf):
                has_else = 1 if nd.else_body else 0
                hdr_pc = len(out)
                out.append(VMInstr(OP_ENTER_IF, has_else, nd.hdr.dst, nd.hdr.a, nd.hdr.b, nd.hdr.c, 0.0, 0))
                emit_list(nd.then_body)
                if nd.else_body:
                    else_pc = len(out)
                    out.append(VMInstr(OP_ELSE, 0, 0, 0, 0, 0, 0.0, 0))
                    emit_list(nd.else_body)
                    end_pc = len(out)
                    out.append(VMInstr(OP_END_BLOCK, 0, 0, 0, 0, 0, 0.0, 0))
                    h = out[hdr_pc]
                    out[hdr_pc] = VMInstr(h.op, 1, h.dst, h.a, h.b, h.c, h.imm_f, else_pc + 1)
                    out[else_pc] = VMInstr(OP_ELSE, 0, 0, 0, 0, 0, 0.0, end_pc + 1)
                else:
                    end_pc = len(out)
                    out.append(VMInstr(OP_END_BLOCK, 0, 0, 0, 0, 0, 0.0, 0))
                    h = out[hdr_pc]
                    out[hdr_pc] = VMInstr(h.op, 0, h.dst, h.a, h.b, h.c, h.imm_f, end_pc + 1)

    emit_list(nodes)
    return out


def _vm_instr_reads(ins: VMInstr) -> Tuple[Set[int], Set[int], Set[int], Set[int], Set[int]]:
    """Return `(rf, ri, rb, rxP, rxD)` register indices read by a non-CF VM instruction."""
    rf: Set[int] = set(); ri: Set[int] = set(); rb: Set[int] = set()
    rxp: Set[int] = set(); rxd: Set[int] = set()
    op, sub = ins.op, ins.subop
    if op == OP_BINOP_F:
        rf.add(ins.a); rf.add(ins.b)
    elif op == OP_UNOP_F:
        rf.add(ins.a)
    elif op == OP_CMP_B:
        rf.add(ins.a); rf.add(ins.b)
    elif op == OP_LOGIC_MASK:
        if sub in (0, 1):
            rb.add(ins.a); rb.add(ins.b)
        elif sub == 2:
            rb.add(ins.a)
        else:
            rb.add(ins.a); rf.add(ins.b); rf.add(ins.c)
    elif op == OP_RAND_F:
        ri.add(3); ri.add(ins.a); ri.add(ins.b)
    elif op == OP_SAFE_IDX:
        mode = sub & 3
        if mode in (0, 1):
            ri.add(ins.a)
        else:
            ri.add(3); ri.add(ins.a); ri.add(ins.b)
    elif op == OP_POP_OP:
        if sub == 6:
            if ins.b == BOUND_P:
                rxp.add(ins.c)
            else:
                rxd.add(ins.c)
    elif op == OP_GATHER:
        if sub in (T_INIT_POP, T_POP):
            rxp.add(ins.a); rxd.add(ins.b)
        elif sub == T_FIT:
            rxp.add(ins.a)
        elif sub in (T_TRIAL, T_BEST_X):
            rxd.add(ins.a)
    elif op == OP_SCATTER:
        tslot = sub & 0x0F
        rf.add(ins.c)
        if tslot == T_POP:
            rxp.add(ins.a); rxd.add(ins.b)
        elif tslot == T_FIT:
            rxp.add(ins.a)
        elif tslot in (T_TRIAL, T_BEST_X):
            rxd.add(ins.a)
    elif op == OP_ORACLE_EVAL:
        if sub in (T_POP, T_INIT_POP):
            rxp.add(ins.a)
    elif op == OP_CAST_CONST:
        if sub == 0:
            ri.add(ins.a)
        elif sub == 1:
            rf.add(ins.a)
    elif op == OP_STORE_OUT:
        rf.add(ins.c)
        if sub == T_OUT_X:
            rxd.add(ins.a)
    return rf, ri, rb, rxp, rxd


def _vm_instr_writes(ins: VMInstr) -> Tuple[Optional[str], Optional[int]]:
    """Return `(bank, reg_idx)` written by a non-CF VM instruction, or `(None, None)`."""
    op, sub = ins.op, ins.subop
    if op in (OP_BINOP_F, OP_UNOP_F, OP_RAND_F, OP_GATHER, OP_ORACLE_EVAL):
        return ("f", ins.dst)
    if op == OP_CMP_B:
        return ("b", ins.dst)
    if op == OP_LOGIC_MASK:
        return ("f", ins.dst) if sub == 3 else ("b", ins.dst)
    if op == OP_SAFE_IDX:
        dim_sel = (sub >> 2) & 3
        return ("p" if dim_sel == BOUND_P else "d", ins.dst)
    if op == OP_POP_OP:
        if sub in (0, 1):
            return ("p" if ins.b == BOUND_P else "d", ins.dst)
        if sub == 6:
            return ("i", ins.dst)
        return ("f", ins.dst)
    if op == OP_CAST_CONST:
        return ("i", ins.dst) if sub == 1 else ("f", ins.dst)
    return (None, None)


def _vm_instr_is_total_pure(ins: VMInstr, preserve_faults: bool) -> bool:
    """Return True iff executing `ins` has zero side effects and cannot domain-fault."""
    if ins.op in (OP_SCATTER, OP_STORE_OUT, OP_ORACLE_EVAL):
        return False
    if not preserve_faults:
        return True
    if ins.op == OP_BINOP_F and ins.subop == 3:  # '/'
        return False
    if ins.op == OP_UNOP_F and ins.subop in (1, 2, 3, 4):  # exp, log, sqrt, rsqrt
        return False
    return True


def _vm_writes_set(nodes: List[Any]) -> Dict[str, Set[int]]:
    w: Dict[str, Set[int]] = {"f": set(), "i": set(), "b": set(), "p": set(), "d": set()}
    for nd in nodes:
        if isinstance(nd, _VMSimple):
            bank, idx = _vm_instr_writes(nd.ins)
            if bank is not None and idx is not None:
                w[bank].add(idx)
    return w


def _vm_fold_and_prune(
    nodes: List[Any],
    cf: Dict[int, float],
    cb: Dict[int, bool],
    cfg: OptConfig,
    stats: OptimizationStats,
) -> List[Any]:
    cur_f = dict(cf)
    cur_b = dict(cb)
    out: List[Any] = []

    for nd in nodes:
        if isinstance(nd, _VMSimple):
            ins = nd.ins
            if ins.op == OP_BINOP_F:
                a, b = ins.a, ins.b
                if cfg.canonicalize and ins.subop in (0, 2, 4, 5) and b < a:
                    a, b = b, a
                    ins = VMInstr(ins.op, ins.subop, ins.dst, a, b, ins.c, ins.imm_f, 0)
                    stats.commutative_normalizations += 1
                if cfg.constant_folding and a in cur_f and b in cur_f:
                    op_s = ("+", "-", "*", "/", "max", "min")[ins.subop]
                    fv = _eval_binop_const(op_s, cur_f[a], cur_f[b])
                    if fv is not None:
                        ins = VMInstr(OP_CAST_CONST, 2, ins.dst, 0, 0, 0, float(fv), 0)
                        cur_f[ins.dst] = float(fv)
                        stats.folded_vm_instrs += 1
                        out.append(_VMSimple(ins))
                        continue
                cur_f.pop(ins.dst, None)
                out.append(_VMSimple(ins))

            elif ins.op == OP_UNOP_F:
                if cfg.constant_folding and ins.a in cur_f:
                    op_s = ("-", "exp", "log", "sqrt", "rsqrt", "tanh", "abs", "sin", "cos", "erf")[ins.subop]
                    fv = _eval_unary_const(op_s, cur_f[ins.a], cfg.fold_transcendentals)
                    if fv is not None:
                        ins = VMInstr(OP_CAST_CONST, 2, ins.dst, 0, 0, 0, float(fv), 0)
                        cur_f[ins.dst] = float(fv)
                        stats.folded_vm_instrs += 1
                        out.append(_VMSimple(ins))
                        continue
                cur_f.pop(ins.dst, None)
                out.append(_VMSimple(ins))

            elif ins.op == OP_CMP_B:
                sub, a, b = ins.subop, ins.a, ins.b
                if cfg.canonicalize:
                    if sub == 2:  # '>' -> '<'
                        sub, a, b = 0, b, a
                        stats.comparison_normalizations += 1
                    elif sub == 3:  # '>=' -> '<='
                        sub, a, b = 1, b, a
                        stats.comparison_normalizations += 1
                    elif sub in (4, 5) and b < a:
                        a, b = b, a
                        stats.commutative_normalizations += 1
                    ins = VMInstr(ins.op, sub, ins.dst, a, b, ins.c, ins.imm_f, 0)
                if cfg.constant_folding and a in cur_f and b in cur_f:
                    la, rb_v = cur_f[a], cur_f[b]
                    res_b = (
                        la < rb_v if sub == 0 else
                        la <= rb_v if sub == 1 else
                        la > rb_v if sub == 2 else
                        la >= rb_v if sub == 3 else
                        la == rb_v if sub == 4 else
                        la != rb_v
                    )
                    cur_b[ins.dst] = res_b
                else:
                    cur_b.pop(ins.dst, None)
                out.append(_VMSimple(ins))

            elif ins.op == OP_LOGIC_MASK:
                if ins.subop == 3:  # mask(b[a], f[b], f[c])
                    if cfg.constant_folding and ins.a in cur_b:
                        chosen = ins.b if cur_b[ins.a] else ins.c
                        if chosen in cur_f:
                            ins = VMInstr(OP_CAST_CONST, 2, ins.dst, 0, 0, 0, float(cur_f[chosen]), 0)
                            cur_f[ins.dst] = float(cur_f[chosen])
                            stats.folded_vm_instrs += 1
                            out.append(_VMSimple(ins))
                            continue
                    cur_f.pop(ins.dst, None)
                else:
                    a, b = ins.a, ins.b
                    if cfg.canonicalize and ins.subop in (0, 1) and b < a:
                        a, b = b, a
                        ins = VMInstr(ins.op, ins.subop, ins.dst, a, b, ins.c, ins.imm_f, 0)
                        stats.commutative_normalizations += 1
                    if cfg.constant_folding:
                        if ins.subop == 0 and a in cur_b and b in cur_b:
                            cur_b[ins.dst] = cur_b[a] and cur_b[b]
                        elif ins.subop == 1 and a in cur_b and b in cur_b:
                            cur_b[ins.dst] = cur_b[a] or cur_b[b]
                        elif ins.subop == 2 and a in cur_b:
                            cur_b[ins.dst] = not cur_b[a]
                        else:
                            cur_b.pop(ins.dst, None)
                    else:
                        cur_b.pop(ins.dst, None)
                out.append(_VMSimple(ins))

            elif ins.op == OP_CAST_CONST:
                if ins.subop == 2:
                    cur_f[ins.dst] = float(ins.imm_f)
                elif ins.subop == 0:
                    cur_f.pop(ins.dst, None)
                out.append(_VMSimple(ins))

            else:
                bank, idx = _vm_instr_writes(ins)
                if bank == "f" and idx is not None:
                    cur_f.pop(idx, None)
                elif bank == "b" and idx is not None:
                    cur_b.pop(idx, None)
                out.append(_VMSimple(ins))

        elif isinstance(nd, _VMFor):
            # Inside a loop body, `VMRegFrame` restores registers after each iteration!
            # So the loop body starts with the exact outer `cur_f, cur_b` (except the loop var `i[dst]`),
            # and after the loop finishes, `cur_f, cur_b` are restored unchanged!
            nb = _vm_fold_and_prune(nd.body, dict(cur_f), dict(cur_b), cfg, stats)
            if cfg.dead_code_elim and not nb:
                stats.dead_loops_eliminated += 1
                continue
            out.append(_VMFor(nd.hdr, nb))

        elif isinstance(nd, _VMIf):
            cond_val = cur_b.get(nd.hdr.a) if cfg.unreachable_branch_elim else None
            if cond_val is True:
                if nd.else_body:
                    stats.unreachable_vm_branches_eliminated += 1
                nb = _vm_fold_and_prune(nd.then_body, dict(cur_f), dict(cur_b), cfg, stats)
                if not nb:
                    stats.unreachable_vm_branches_eliminated += 1
                    continue
                # Keep minimal `if (b[hdr.a]) { nb }` frame so lexical VMRegFrame restoration is 100% exact!
                out.append(_VMIf(nd.hdr, nb, []))
            elif cond_val is False:
                stats.unreachable_vm_branches_eliminated += 1
                nb = _vm_fold_and_prune(nd.else_body, dict(cur_f), dict(cur_b), cfg, stats)
                if not nb:
                    continue
                # Keep minimal `if (b[hdr.a]) {} else { nb }` so lexical VMRegFrame restoration is exact!
                out.append(_VMIf(nd.hdr, [], nb))
            else:
                nt = _vm_fold_and_prune(nd.then_body, dict(cur_f), dict(cur_b), cfg, stats)
                ne = _vm_fold_and_prune(nd.else_body, dict(cur_f), dict(cur_b), cfg, stats)
                if cfg.unreachable_branch_elim and not nt and not ne:
                    stats.unreachable_vm_branches_eliminated += 1
                    continue
                out.append(_VMIf(nd.hdr, nt, ne))
    return out


def _vm_dce_block(
    nodes: List[Any],
    cfg: OptConfig,
    stats: OptimizationStats,
) -> Tuple[List[Any], Dict[str, Set[int]]]:
    """Exact backward register liveness DCE on a VM block.

    Because `OP_END_BLOCK` restores the enclosing `VMRegFrame`, NO registers escape
    out of a child `if` or `for` block (live-out at block end is empty!).
    """
    live: Dict[str, Set[int]] = {"f": set(), "i": set(), "b": set(), "p": set(), "d": set()}
    kept_rev: List[Any] = []

    for nd in reversed(nodes):
        if isinstance(nd, _VMSimple):
            ins = nd.ins
            bank, dst = _vm_instr_writes(ins)
            is_dead = (
                bank is not None
                and dst is not None
                and dst not in live[bank]
                and _vm_instr_is_total_pure(ins, cfg.preserve_faults)
            )
            if is_dead:
                stats.dead_vm_instrs_eliminated += 1
                continue
            kept_rev.append(nd)
            if bank is not None and dst is not None:
                live[bank].discard(dst)
            rf, ri, rb, rxp, rxd = _vm_instr_reads(ins)
            live["f"].update(rf)
            live["i"].update(ri)
            live["b"].update(rb)
            live["p"].update(rxp)
            live["d"].update(rxd)

        elif isinstance(nd, _VMFor):
            nb, live_b = _vm_dce_block(nd.body, cfg, stats)
            if not nb:
                stats.dead_loops_eliminated += 1
                continue
            kept_rev.append(_VMFor(nd.hdr, nb))
            # Loop body overwrites i[dst] and optionally idx[subop][a] at entry
            live_b["i"].discard(nd.hdr.dst)
            if nd.hdr.subop == BOUND_P:
                live_b["p"].discard(nd.hdr.a)
            elif nd.hdr.subop == BOUND_D:
                live_b["d"].discard(nd.hdr.a)
            for bk in live:
                live[bk].update(live_b[bk])

        elif isinstance(nd, _VMIf):
            nt, live_t = _vm_dce_block(nd.then_body, cfg, stats)
            ne, live_e = _vm_dce_block(nd.else_body, cfg, stats)
            if not nt and not ne:
                stats.unreachable_vm_branches_eliminated += 1
                continue
            kept_rev.append(_VMIf(nd.hdr, nt, ne))
            live["b"].add(nd.hdr.a)
            for bk in live:
                live[bk].update(live_t[bk])
                live[bk].update(live_e[bk])

    kept_rev.reverse()
    return kept_rev, live


def optimize_bytecode(
    cb: CompiledBytecode,
    original_genes: Sequence[int],
    config: Optional[OptConfig] = None,
) -> OptimizedBytecode:
    """Non-destructively optimize a `CompiledBytecode`, preserving raw `original_genes`."""
    cfg = config or OptConfig()
    frozen_genes = tuple(int(b) & 0xFF for b in original_genes)
    orig_cb = copy.deepcopy(cb)
    stats = OptimizationStats()

    init_f: Dict[int, float] = {i: float(v) for i, v in enumerate(INIT_F_CONSTS)}
    for i in range(len(INIT_F_CONSTS), MAX_F_REGS):
        init_f[i] = 0.0
    init_b: Dict[int, bool] = {0: True, 1: False}
    for i in range(2, MAX_B_REGS):
        init_b[i] = True

    tree = _parse_vm_tree(list(orig_cb.instrs))
    for rnd in range(max(1, cfg.max_rounds)):
        before = repr(tree)
        if cfg.constant_folding or cfg.unreachable_branch_elim or cfg.canonicalize:
            tree = _vm_fold_and_prune(tree, init_f, init_b, cfg, stats)
        if cfg.dead_code_elim:
            tree, _ = _vm_dce_block(tree, cfg, stats)
        stats.rounds = rnd + 1
        if repr(tree) == before:
            break

    flat = _flatten_vm_tree(tree)
    opt_cb = CompiledBytecode(
        instrs=flat,
        layout=copy.deepcopy(orig_cb.layout),
        consumed_bytes=orig_cb.consumed_bytes,
        raw_gene_len=orig_cb.raw_gene_len,
    )
    payload = [
        (i.op, i.subop, i.dst, i.a, i.b, i.c, round(float(i.imm_f), 9), i.jump_pc)
        for i in flat
    ]
    chash = hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()[:16]
    return OptimizedBytecode(
        original_genes=frozen_genes,
        original_bytecode=orig_cb,
        optimized_bytecode=opt_cb,
        canonical_hash=chash,
        stats=stats,
    )


# ============================================================================
# Non-Destructive `.gbean` Genome Optimization Wrapper
# ============================================================================

def optimize_gbean(
    gbean: GBeanFile,
    config: Optional[OptConfig] = None,
) -> OptimizedGBean:
    """Optimize & canonicalise a `GBeanFile` while preserving its raw `.genes` & `.schedules` bit-for-bit."""
    frozen_genes = tuple(int(b) & 0xFF for b in gbean.genes)
    frozen_scheds = {k: tuple(int(x) for x in v) for k, v in gbean.schedules.items()}
    gbean_copy = copy.deepcopy(gbean)
    decoded_prog = gbean_copy.program
    prog_res = optimize_program(
        decoded_prog,
        config=config,
        original_genome=frozen_genes,
        original_schedules=frozen_scheds,
    )
    bc_res: Optional[OptimizedBytecode] = None
    if gbean_copy.version == 1 and (gbean_copy.states or gbean_copy.oracles):
        cb = decode_algorithmic_bytecode(
            gbean_copy.inputs, gbean_copy.outputs, gbean_copy.states, gbean_copy.oracles, list(frozen_genes)
        )
        bc_res = optimize_bytecode(cb, frozen_genes, config=config)

    return OptimizedGBean(
        original_gbean=gbean_copy,
        original_genes=frozen_genes,
        original_schedules=frozen_scheds,
        program_result=prog_res,
        bytecode_result=bc_res,
    )


# ============================================================================
# KernelIR Constant Folding, Unreachable Branch Elim & Dead Scalar Decl Elim
# ============================================================================

def _kir_expr_is_pure(e: KExpr, preserve_faults: bool = True) -> bool:
    if isinstance(e, (KLit, KVar)):
        return True
    if isinstance(e, KArrayRef):
        return all(_kir_expr_is_pure(ix, preserve_faults) for ix in e.indices)
    if isinstance(e, KUnOp):
        if not _kir_expr_is_pure(e.arg, preserve_faults):
            return False
        if preserve_faults and e.op in ("exp", "log", "sqrt", "rsqrt"):
            return isinstance(e.arg, KLit) and isinstance(e.arg.value, (int, float)) and not isinstance(e.arg.value, bool) and (
                _eval_unary_const(e.op, float(e.arg.value), True) is not None
            )
        return True
    if isinstance(e, KBinOp):
        if not (_kir_expr_is_pure(e.lhs, preserve_faults) and _kir_expr_is_pure(e.rhs, preserve_faults)):
            return False
        if preserve_faults and e.op in ("/", "%"):
            return isinstance(e.rhs, KLit) and isinstance(e.rhs.value, (int, float)) and not isinstance(e.rhs.value, bool) and e.rhs.value != 0
        return True
    if isinstance(e, KFma):
        return _kir_expr_is_pure(e.a, preserve_faults) and _kir_expr_is_pure(e.b, preserve_faults) and _kir_expr_is_pure(e.c, preserve_faults)
    if isinstance(e, KSelect):
        return _kir_expr_is_pure(e.cond, preserve_faults) and _kir_expr_is_pure(e.true_val, preserve_faults) and _kir_expr_is_pure(e.false_val, preserve_faults)
    if isinstance(e, KLetExpr):
        return (
            all(isinstance(st, KDeclScalar) and st.init is not None and _kir_expr_is_pure(st.init, preserve_faults) for st in e.stmts)
            and _kir_expr_is_pure(e.result, preserve_faults)
        )
    if isinstance(e, (KLoadGmem, KLoadSmem, KRand, KSafeIdx, KPopOp)):
        return True
    if isinstance(e, KOracleCall):
        return False
    return False


def _kir_fold_expr(e: KExpr, cfg: OptConfig, stats: OptimizationStats) -> KExpr:
    if isinstance(e, KUnOp):
        arg = _kir_fold_expr(e.arg, cfg, stats)
        if cfg.constant_folding and isinstance(arg, KLit) and e.precision_tag == "exact":
            if e.op == "!" and arg.dtype == "bool" and isinstance(arg.value, bool):
                stats.folded_kir_exprs += 1
                return KLit(not arg.value, "bool")
            if arg.dtype == "f32" and isinstance(arg.value, (int, float)) and not isinstance(arg.value, bool):
                fv = _eval_unary_const(e.op, float(arg.value), cfg.fold_transcendentals)
                if fv is not None:
                    stats.folded_kir_exprs += 1
                    return KLit(fv, "f32")
        return KUnOp(e.op, arg, e.precision_tag)
    if isinstance(e, KBinOp):
        lhs = _kir_fold_expr(e.lhs, cfg, stats)
        rhs = _kir_fold_expr(e.rhs, cfg, stats)
        if cfg.constant_folding and isinstance(lhs, KLit) and isinstance(rhs, KLit) and e.precision_tag == "exact":
            if e.op in ("&&", "||") and lhs.dtype == "bool" and rhs.dtype == "bool":
                stats.folded_kir_exprs += 1
                return KLit((bool(lhs.value) and bool(rhs.value)) if e.op == "&&" else (bool(lhs.value) or bool(rhs.value)), "bool")
            if (
                lhs.dtype == "f32" and rhs.dtype == "f32"
                and not isinstance(lhs.value, bool) and not isinstance(rhs.value, bool)
            ):
                if e.op in ("+", "-", "*", "/", "max", "min"):
                    fv = _eval_binop_const(e.op, float(lhs.value), float(rhs.value))
                    if fv is not None:
                        stats.folded_kir_exprs += 1
                        return KLit(fv, "f32")
                if e.op in ("==", "!=", "<", "<=", ">", ">="):
                    lv, rv = float(lhs.value), float(rhs.value)
                    res_b = (
                        lv == rv if e.op == "==" else
                        lv != rv if e.op == "!=" else
                        lv < rv if e.op == "<" else
                        lv <= rv if e.op == "<=" else
                        lv > rv if e.op == ">" else
                        lv >= rv
                    )
                    stats.folded_kir_exprs += 1
                    return KLit(res_b, "bool")
        return KBinOp(e.op, lhs, rhs, e.precision_tag)
    if isinstance(e, KFma):
        return KFma(_kir_fold_expr(e.a, cfg, stats), _kir_fold_expr(e.b, cfg, stats), _kir_fold_expr(e.c, cfg, stats), e.precision_tag)
    if isinstance(e, KSelect):
        c = _kir_fold_expr(e.cond, cfg, stats)
        if cfg.unreachable_branch_elim and isinstance(c, KLit) and c.dtype == "bool" and isinstance(c.value, bool):
            stats.unreachable_kir_branches_eliminated += 1
            return _kir_fold_expr(e.true_val if c.value else e.false_val, cfg, stats)
        return KSelect(c, _kir_fold_expr(e.true_val, cfg, stats), _kir_fold_expr(e.false_val, cfg, stats))
    if isinstance(e, KLetExpr):
        new_ksts = [
            KDeclScalar(st.name, st.dtype, _kir_fold_expr(st.init, cfg, stats))
            if isinstance(st, KDeclScalar) and st.init is not None else st
            for st in e.stmts
        ]
        return KLetExpr(new_ksts, _kir_fold_expr(e.result, cfg, stats), e.dtype)
    if isinstance(e, KLoadGmem):
        return KLoadGmem(e.tensor, _kir_fold_expr(e.offset_u64, cfg, stats), e.dtype, e.vec_width, e.lane_idx, e.aligned_guard, e.bound_limit)
    if isinstance(e, KLoadSmem):
        sl = None if e.slot_expr is None else _kir_fold_expr(e.slot_expr, cfg, stats)
        return KLoadSmem(e.buf_name, sl, _kir_fold_expr(e.idx_expr, cfg, stats), e.swizzle, e.width_bytes)
    if isinstance(e, KArrayRef):
        return KArrayRef(e.name, [_kir_fold_expr(ix, cfg, stats) for ix in e.indices])
    return e


def _kir_collect_vars_expr(e: KExpr, out: Set[str]) -> None:
    if isinstance(e, KVar):
        out.add(e.name)
    elif isinstance(e, KArrayRef):
        out.add(e.name)
        for ix in e.indices:
            _kir_collect_vars_expr(ix, out)
    elif isinstance(e, KUnOp):
        _kir_collect_vars_expr(e.arg, out)
    elif isinstance(e, KBinOp):
        _kir_collect_vars_expr(e.lhs, out)
        _kir_collect_vars_expr(e.rhs, out)
    elif isinstance(e, KFma):
        _kir_collect_vars_expr(e.a, out)
        _kir_collect_vars_expr(e.b, out)
        _kir_collect_vars_expr(e.c, out)
    elif isinstance(e, KSelect):
        _kir_collect_vars_expr(e.cond, out)
        _kir_collect_vars_expr(e.true_val, out)
        _kir_collect_vars_expr(e.false_val, out)
    elif isinstance(e, KLetExpr):
        bound_k: Set[str] = set()
        for st in e.stmts:
            if isinstance(st, KDeclScalar):
                if st.init is not None:
                    sub_k: Set[str] = set()
                    _kir_collect_vars_expr(st.init, sub_k)
                    out.update(sub_k - bound_k)
                bound_k.add(st.name)
        res_k: Set[str] = set()
        _kir_collect_vars_expr(e.result, res_k)
        out.update(res_k - bound_k)
    elif isinstance(e, KLoadGmem):
        _kir_collect_vars_expr(e.offset_u64, out)
    elif isinstance(e, KLoadSmem):
        if e.slot_expr is not None:
            _kir_collect_vars_expr(e.slot_expr, out)
        _kir_collect_vars_expr(e.idx_expr, out)
    elif isinstance(e, KRand):
        _kir_collect_vars_expr(e.seed, out)
        _kir_collect_vars_expr(e.stream, out)
        _kir_collect_vars_expr(e.step, out)
        if e.bound_expr is not None:
            _kir_collect_vars_expr(e.bound_expr, out)
    elif isinstance(e, KSafeIdx):
        _kir_collect_vars_expr(e.expr, out)
        _kir_collect_vars_expr(e.bound_expr, out)
    elif isinstance(e, KPopOp):
        _kir_collect_vars_expr(e.length_expr, out)
        if e.arg_expr is not None:
            _kir_collect_vars_expr(e.arg_expr, out)
    elif isinstance(e, KOracleCall):
        _kir_collect_vars_expr(e.base_offset_u64, out)
        _kir_collect_vars_expr(e.vec_len_expr, out)


def _kir_collect_all_referenced_vars(stmts: Sequence[KStmt], out: Set[str]) -> None:
    for s in stmts:
        if isinstance(s, KDeclScalar):
            if s.init is not None:
                _kir_collect_vars_expr(s.init, out)
        elif isinstance(s, KDeclArray):
            if s.init_val is not None:
                _kir_collect_vars_expr(s.init_val, out)
        elif isinstance(s, KAssign):
            _kir_collect_vars_expr(s.lhs, out)
            _kir_collect_vars_expr(s.rhs, out)
        elif isinstance(s, KEarlyReturn):
            _kir_collect_vars_expr(s.cond, out)
        elif isinstance(s, KIf):
            _kir_collect_vars_expr(s.cond, out)
            _kir_collect_all_referenced_vars(s.then_body, out)
            _kir_collect_all_referenced_vars(s.else_body, out)
        elif isinstance(s, KLoop):
            _kir_collect_vars_expr(s.start, out)
            _kir_collect_vars_expr(s.end, out)
            _kir_collect_vars_expr(s.step, out)
            _kir_collect_all_referenced_vars(s.body, out)
        elif isinstance(s, KStoreGmem):
            _kir_collect_vars_expr(s.offset_u64, out)
            _kir_collect_vars_expr(s.val, out)
        elif isinstance(s, KStoreSmem):
            if s.slot_expr is not None:
                _kir_collect_vars_expr(s.slot_expr, out)
            _kir_collect_vars_expr(s.idx_expr, out)
            _kir_collect_vars_expr(s.val, out)
        elif isinstance(s, (KMonoidInit, KWarpReduce, KBlockReduce)):
            for sv in s.state_vars:
                _kir_collect_vars_expr(sv, out)
        elif isinstance(s, KMonoidCombine):
            for dv in s.dst_vars:
                _kir_collect_vars_expr(dv, out)
            for sv in s.src_vars:
                _kir_collect_vars_expr(sv, out)
        elif isinstance(s, KVecLoadPack):
            _kir_collect_vars_expr(s.base_offset_u64, out)
            _kir_collect_vars_expr(s.vec_idx, out)
        elif isinstance(s, KVecStorePack):
            _kir_collect_vars_expr(s.base_offset_u64, out)
            _kir_collect_vars_expr(s.vec_idx, out)
            for v in s.vals:
                _kir_collect_vars_expr(v, out)
        elif isinstance(s, KAvx2DotAccum):
            _kir_collect_vars_expr(s.acc_var, out)
            _kir_collect_vars_expr(s.lhs_offset_u64, out)
            _kir_collect_vars_expr(s.rhs_offset_u64, out)
            _kir_collect_vars_expr(s.k_len, out)
            if s.prefetch_rhs_next is not None:
                _kir_collect_vars_expr(s.prefetch_rhs_next, out)
        elif isinstance(s, KTcMmaTile):
            out.update(s.acc_vars)
            _kir_collect_vars_expr(s.warp_m_off, out)
            _kir_collect_vars_expr(s.warp_n_off, out)


def _kir_opt_stmts(stmts: List[KStmt], cfg: OptConfig, stats: OptimizationStats) -> List[KStmt]:
    folded: List[KStmt] = []
    for s in stmts:
        if isinstance(s, KDeclScalar):
            ni = None if s.init is None else _kir_fold_expr(s.init, cfg, stats)
            folded.append(KDeclScalar(s.name, s.dtype, ni))
        elif isinstance(s, KAssign):
            folded.append(KAssign(_kir_fold_expr(s.lhs, cfg, stats), _kir_fold_expr(s.rhs, cfg, stats)))
        elif isinstance(s, KIf):
            nc = _kir_fold_expr(s.cond, cfg, stats)
            if cfg.unreachable_branch_elim and isinstance(nc, KLit) and nc.dtype == "bool" and isinstance(nc.value, bool):
                stats.unreachable_kir_branches_eliminated += 1
                branch = s.then_body if nc.value else s.else_body
                folded.extend(_kir_opt_stmts(branch, cfg, stats))
                continue
            tb = _kir_opt_stmts(s.then_body, cfg, stats)
            eb = _kir_opt_stmts(s.else_body, cfg, stats)
            if cfg.unreachable_branch_elim and not tb and not eb and _kir_expr_is_pure(nc, cfg.preserve_faults):
                stats.unreachable_kir_branches_eliminated += 1
                continue
            folded.append(KIf(nc, s.uniformity, tb, eb))
        elif isinstance(s, KLoop):
            nb = _kir_opt_stmts(s.body, cfg, stats)
            folded.append(KLoop(
                s.var, _kir_fold_expr(s.start, cfg, stats), _kir_fold_expr(s.end, cfg, stats),
                _kir_fold_expr(s.step, cfg, stats), nb, s.unroll, s.is_omp, s.omp_threads,
                s.omp_collapse, s.fold_monoid, s.fold_chunk_size, s.dot_k_chunk,
            ))
        elif isinstance(s, KStoreGmem):
            folded.append(KStoreGmem(
                s.tensor, _kir_fold_expr(s.offset_u64, cfg, stats), _kir_fold_expr(s.val, cfg, stats),
                s.dtype, s.is_atomic, s.vec_width, s.aligned_guard, s.ownership,
            ))
        elif isinstance(s, KVecStorePack):
            folded.append(KVecStorePack(
                s.tensor, _kir_fold_expr(s.base_offset_u64, cfg, stats), _kir_fold_expr(s.vec_idx, cfg, stats),
                s.vec_width, [_kir_fold_expr(v, cfg, stats) for v in s.vals], s.aligned_guard, s.ownership,
            ))
        else:
            folded.append(s)

    if not cfg.dead_code_elim:
        return folded

    # Eliminate pure unreferenced KDeclScalar in this block
    refs: Set[str] = set()
    _kir_collect_all_referenced_vars(folded, refs)
    out: List[KStmt] = []
    for s in folded:
        if (
            isinstance(s, KDeclScalar)
            and s.name not in refs
            and (s.init is None or _kir_expr_is_pure(s.init, cfg.preserve_faults))
        ):
            stats.dead_kir_decls_eliminated += 1
            continue
        out.append(s)
    return out


def optimize_kernel_ir(
    km: KernelModule,
    config: Optional[OptConfig] = None,
) -> Tuple[KernelModule, OptimizationStats]:
    """Non-destructively optimize a `KernelModule` (constant folding, unreachable `KIf` pruning,
    dead pure `KDeclScalar` elimination), preserving original `km.program` and `km.q_vec`."""
    cfg = config or OptConfig()
    km_copy = copy.deepcopy(km)
    stats = OptimizationStats()
    cur_body = km_copy.body
    for rnd in range(max(1, cfg.max_rounds)):
        before = repr(cur_body)
        cur_body = _kir_opt_stmts(cur_body, cfg, stats)
        stats.rounds = rnd + 1
        if repr(cur_body) == before:
            break
    km_copy.body = cur_body
    return km_copy, stats
