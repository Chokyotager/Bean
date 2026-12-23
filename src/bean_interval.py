"""Generic Symbolic Interval & Piecewise Segment Extraction for Provably Inactive Tile Skipping.

ZERO operator-specific names or heuristics. Operates purely on Bean's typed AST (`TileFoldExpr`,
`MaskExpr`, affine comparisons over loop/dimension/`i32` variables, and `MonoidInfo`) and mirrors
the machine-checked Lean 4 formalization in `lean/Bean/Verified/IntervalSkip.lean` 1-to-1.

Given any `tile_fold v in 0..Bound using Monoid { ... }`:
  1. Resolves fold-local `let` bindings into each monoid component's input expression.
  2. Verifies whether every monoid component is guarded by a pure `mask(pred, active, neutral)`
     whose false branch is a provably valid identity/sentinel for that monoid (`0.0` for `Sum` /
     `SumVec`, `<= -1e29` for `Max` / `OnlineLSE` / `OnlineSoftmax`).
  3. Extracts a sound half-open active interval `[lo, hi) ⊆ [0, Bound)` (and optional runtime
     full-range bypass guard for disjunctions like `flag == 0 || v <= q`) along with the
     piecewise segment partition `[0, lo) [SKIP] | [lo, hi) [ACTIVE] | [hi, Bound) [SKIP]`.
  4. Lowers exact symbolic `KExpr` loop bounds (`c_start`, `c_end`) for CPU/CUDA/ROCm and
     PyTorch chunk loops, plus Lean 4 `IntervalSkipCert` terms for `strict_v1` verification.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from bean_ast import (
    AbsentExpr, BinOp, ContractExpr, Expr, GatherExpr, IndexExpr, LetExpr, LetStmt, MaskExpr,
    NumLit, OracleCallExpr, PopOpExpr, RandExpr, SafeIdxExpr, TileFoldExpr,
    TupleExpr, UnaryOp, VarRef,
)
from bean_kir import KBinOp, KDeclScalar, KExpr, KLit, KSelect, KStmt, KUnOp, KVar
from bean_typecheck import MonoidInfo, TypedProgram


# ============================================================================
# 1. Symbolic Affine Expressions, Bounds, Predicates & Segments
#    (1-to-1 correspondence with `lean/Bean/Verified/IntervalSkip.lean`)
# ============================================================================

@dataclass(frozen=True)
class SymAff:
    kind: str  # 'const' | 'var' | 'add' | 'sub' | 'neg'
    val: int = 0
    name: str = ""
    lhs: Optional[SymAff] = None
    rhs: Optional[SymAff] = None

    def to_kexpr(self) -> KExpr:
        if self.kind == "const":
            return KLit(int(self.val), "i32")
        if self.kind == "var":
            return KVar(self.name)
        if self.kind == "neg":
            assert self.lhs is not None
            return KUnOp("-", self.lhs.to_kexpr())
        assert self.lhs is not None and self.rhs is not None
        op = "+" if self.kind == "add" else "-"
        return KBinOp(op, self.lhs.to_kexpr(), self.rhs.to_kexpr())

    def to_pyexpr(self) -> str:
        if self.kind == "const":
            return str(int(self.val))
        if self.kind == "var":
            return self.name
        if self.kind == "neg":
            assert self.lhs is not None
            return f"(-({self.lhs.to_pyexpr()}))"
        assert self.lhs is not None and self.rhs is not None
        op = "+" if self.kind == "add" else "-"
        return f"({self.lhs.to_pyexpr()} {op} {self.rhs.to_pyexpr()})"

    def to_lean(self) -> str:
        if self.kind == "const":
            n = int(self.val)
            ns = f"({n} : Int)" if n < 0 else str(n)
            return f"(SymAff.const {ns})"
        if self.kind == "var":
            return f'(SymAff.var "{self.name}")'
        if self.kind == "neg":
            assert self.lhs is not None
            return f"(SymAff.neg {self.lhs.to_lean()})"
        assert self.lhs is not None and self.rhs is not None
        ctor = "SymAff.add" if self.kind == "add" else "SymAff.sub"
        return f"({ctor} {self.lhs.to_lean()} {self.rhs.to_lean()})"

    def free_vars(self) -> Set[str]:
        if self.kind == "var":
            return {self.name}
        out: Set[str] = set()
        if self.lhs is not None:
            out.update(self.lhs.free_vars())
        if self.rhs is not None:
            out.update(self.rhs.free_vars())
        return out


@dataclass(frozen=True)
class SymBound:
    kind: str  # 'const' | 'aff' | 'min' | 'max'
    val: int = 0
    aff: Optional[SymAff] = None
    a: Optional[SymBound] = None
    b: Optional[SymBound] = None

    def to_kexpr(self) -> KExpr:
        if self.kind == "const":
            return KLit(int(self.val), "i32")
        if self.kind == "aff":
            assert self.aff is not None
            return self.aff.to_kexpr()
        assert self.a is not None and self.b is not None
        la = self.a.to_kexpr()
        rb = self.b.to_kexpr()
        if self.kind == "min":
            return KSelect(KBinOp("<", la, rb), la, rb)
        return KSelect(KBinOp(">", la, rb), la, rb)

    def to_pyexpr(self) -> str:
        if self.kind == "const":
            return str(int(self.val))
        if self.kind == "aff":
            assert self.aff is not None
            return self.aff.to_pyexpr()
        assert self.a is not None and self.b is not None
        fn = "min" if self.kind == "min" else "max"
        return f"{fn}({self.a.to_pyexpr()}, {self.b.to_pyexpr()})"

    def to_lean(self) -> str:
        if self.kind == "const":
            n = int(self.val)
            ns = f"({n} : Int)" if n < 0 else str(n)
            return f"(SymBound.const {ns})"
        if self.kind == "aff":
            assert self.aff is not None
            return f"(SymBound.aff {self.aff.to_lean()})"
        assert self.a is not None and self.b is not None
        ctor = "SymBound.minB" if self.kind == "min" else "SymBound.maxB"
        return f"({ctor} {self.a.to_lean()} {self.b.to_lean()})"

    def free_vars(self) -> Set[str]:
        if self.kind == "aff" and self.aff is not None:
            return self.aff.free_vars()
        out: Set[str] = set()
        if self.a is not None:
            out.update(self.a.free_vars())
        if self.b is not None:
            out.update(self.b.free_vars())
        return out


@dataclass(frozen=True)
class SymPred:
    kind: str  # 'true' | 'false' | 'varLe' | 'varLt' | 'varGe' | 'varGt' | 'varEq' | 'and' | 'or' | 'opaque'
    aff: Optional[SymAff] = None
    a: Optional[SymPred] = None
    b: Optional[SymPred] = None

    def to_lean(self) -> str:
        if self.kind == "true":
            return "SymPred.trueP"
        if self.kind == "false":
            return "SymPred.falseP"
        if self.kind == "opaque":
            return "SymPred.opaqueP"
        if self.kind in ("varLe", "varLt", "varGe", "varGt", "varEq"):
            assert self.aff is not None
            return f"(SymPred.{self.kind} {self.aff.to_lean()})"
        assert self.a is not None and self.b is not None
        ctor = "SymPred.andP" if self.kind == "and" else "SymPred.orP"
        return f"({ctor} {self.a.to_lean()} {self.b.to_lean()})"


@dataclass(frozen=True)
class SymInterval:
    lo: SymBound
    hi: SymBound

    def to_lean(self) -> str:
        return f"({{ lo := {self.lo.to_lean()}, hi := {self.hi.to_lean()} }} : SymInterval)"


@dataclass(frozen=True)
class SymSegment:
    """One contiguous segment of a piecewise partition of `[0, bound)`."""

    lo: SymBound
    hi: SymBound
    is_active: bool


@dataclass(frozen=True)
class FoldSkipPlan:
    """Verified symbolic interval / finite-union plan for skipping inactive tiles of a `tile_fold`."""

    fold_node_id: str
    fold_var: str
    bound_sym: str
    monoid_name: str
    monoid_components: Tuple[str, ...]
    pred: SymPred
    interval: SymInterval
    segments: Tuple[SymSegment, ...]
    neutral_values: Tuple[object, ...]         # Each element is `"absent"` or `0.0` (Sum/SumVec only)
    runtime_full_guard: Optional[Expr] = None  # If true at runtime, active range widens to [0, bound)
    needs_nonempty_guard: bool = False         # Always False for exact `absent` identity
    intervals: Tuple[SymInterval, ...] = ()    # Finite union of active intervals (e.g. sinks + sliding window)

    def active_intervals(self) -> Tuple[SymInterval, ...]:
        return self.intervals if self.intervals else (self.interval,)

    @property
    def is_multi_interval(self) -> bool:
        return len(self.active_intervals()) >= 2

    @property
    def is_nontrivial(self) -> bool:
        """True iff the active union provably tightens `[0, bound)` (or has >= 2 disjoint segments)."""
        full_lo = SymBound("const", val=0)
        full_hi = SymBound("aff", aff=SymAff("var", name=self.bound_sym))
        ivs = self.active_intervals()
        if len(ivs) != 1:
            return True
        return ivs[0].lo != full_lo or ivs[0].hi != full_hi

    @property
    def has_lower_skip(self) -> bool:
        return self.interval.lo != SymBound("const", val=0)

    @property
    def has_upper_skip(self) -> bool:
        return self.interval.hi != SymBound("aff", aff=SymAff("var", name=self.bound_sym))

    def lower_bounds_kexpr(self, tile_size: int) -> Tuple[KExpr, KExpr]:
        """Return `(c_start, c_end)` KExprs covering `[tileStart(lo, tile_size), min(hi, bound))`."""
        lo_raw = self.interval.lo.to_kexpr()
        hi_raw = self.interval.hi.to_kexpr()
        zero = KLit(0, "i32")
        bnd = KVar(self.bound_sym)

        # Clamp lo to [0, bound], hi to [0, bound]
        lo_c = KSelect(KBinOp("<", lo_raw, zero), zero, KSelect(KBinOp("<", lo_raw, bnd), lo_raw, bnd))
        hi_c = KSelect(KBinOp("<", hi_raw, zero), zero, KSelect(KBinOp("<", hi_raw, bnd), hi_raw, bnd))

        # Tile-align start down to a multiple of `tile_size` (matches Lean `tileStart lo B = (lo / B) * B`)
        if self.has_lower_skip and tile_size > 1:
            start_k: KExpr = KBinOp("*", KBinOp("/", lo_c, KLit(tile_size, "i32")), KLit(tile_size, "i32"))
        elif self.has_lower_skip:
            start_k = lo_c
        else:
            start_k = zero

        # Empty active interval (lo_c >= hi_c) executes 0 iterations (start_k == end_k)
        end_k: KExpr = KSelect(KBinOp("<", lo_c, hi_c), hi_c, start_k)

        if self.needs_nonempty_guard:
            empty_c = KBinOp(">=", lo_c, hi_c)
            start_k = KSelect(empty_c, zero, start_k)
            end_k = KSelect(empty_c, bnd, end_k)

        return start_k, end_k

    def lower_union_bounds_kstmts(
        self,
        tile_size: int,
        guard_k: Optional[KExpr] = None,
        prefix: str = "_seg",
    ) -> Tuple[List[KStmt], List[Tuple[KExpr, KExpr]]]:
        """Emit O(K) setup declarations & strictly ordered, pairwise-disjoint `(s_k, e_k)` bounds
        for ANY finite union of active intervals (handling arbitrary runtime order and overlap!).

        Guarantees at runtime:
          `0 <= s_0 <= e_0 <= s_1 <= e_1 <= ... <= e_{K-1} <= bound`
        and every `x` satisfying `self.pred` lies in exactly ONE `[s_k, e_k)`!
        """
        ivs = self.active_intervals()
        zero = KLit(0, "i32")
        bnd = KVar(self.bound_sym)
        if len(ivs) == 0:
            s_nm, e_nm = f"{prefix}_s_0", f"{prefix}_e_0"
            s_v = KSelect(guard_k, zero, zero) if guard_k is not None else zero
            e_v = KSelect(guard_k, bnd, zero) if guard_k is not None else zero
            return [KDeclScalar(s_nm, "i32", s_v), KDeclScalar(e_nm, "i32", e_v)], [(KVar(s_nm), KVar(e_nm))]
        if len(ivs) == 1 or len(ivs) > 4:
            sk, ek = self.lower_bounds_kexpr(tile_size)
            if guard_k is not None:
                sk = KSelect(guard_k, zero, sk)
                ek = KSelect(guard_k, bnd, ek)
            s_nm, e_nm = f"{prefix}_s_0", f"{prefix}_e_0"
            return [KDeclScalar(s_nm, "i32", sk), KDeclScalar(e_nm, "i32", ek)], [(KVar(s_nm), KVar(e_nm))]

        stmts: List[KStmt] = []
        k_n = len(ivs)

        def _clamp0b(e: KExpr) -> KExpr:
            return KSelect(KBinOp("<", e, zero), zero, KSelect(KBinOp("<", e, bnd), e, bnd))

        # 1. Clamp raw endpoints to [0, bound]
        cur_lo: List[str] = []
        cur_hi: List[str] = []
        for idx, iv in enumerate(ivs):
            lnm, hnm = f"{prefix}_rlo_{idx}", f"{prefix}_rhi_{idx}"
            stmts.append(KDeclScalar(lnm, "i32", _clamp0b(iv.lo.to_kexpr())))
            stmts.append(KDeclScalar(hnm, "i32", _clamp0b(iv.hi.to_kexpr())))
            cur_lo.append(lnm)
            cur_hi.append(hnm)

        # 2. Runtime bubble-sort network by `lo` (at most 6 swaps for K <= 4) so lo_0 <= ... <= lo_{K-1}
        sw_step = 0
        for i in range(k_n):
            for j in range(i + 1, k_n):
                swn = f"{prefix}_sw_{sw_step}"
                l_i, h_i = cur_lo[i], cur_hi[i]
                l_j, h_j = cur_lo[j], cur_hi[j]
                nl_i, nh_i = f"{prefix}_sl_{sw_step}a", f"{prefix}_sh_{sw_step}a"
                nl_j, nh_j = f"{prefix}_sl_{sw_step}b", f"{prefix}_sh_{sw_step}b"
                stmts.append(KDeclScalar(swn, "bool", KBinOp("<", KVar(l_j), KVar(l_i))))
                stmts.append(KDeclScalar(nl_i, "i32", KSelect(KVar(swn), KVar(l_j), KVar(l_i))))
                stmts.append(KDeclScalar(nh_i, "i32", KSelect(KVar(swn), KVar(h_j), KVar(h_i))))
                stmts.append(KDeclScalar(nl_j, "i32", KSelect(KVar(swn), KVar(l_i), KVar(l_j))))
                stmts.append(KDeclScalar(nh_j, "i32", KSelect(KVar(swn), KVar(h_i), KVar(h_j))))
                cur_lo[i], cur_hi[i] = nl_i, nh_i
                cur_lo[j], cur_hi[j] = nl_j, nh_j
                sw_step += 1

        # 3. Tile-align starts and enforce strict runtime disjointness: s_k >= e_{k-1}
        bounds: List[Tuple[KExpr, KExpr]] = []
        prev_end: Optional[str] = None
        for idx in range(k_n):
            lo_v = KVar(cur_lo[idx])
            hi_v = KVar(cur_hi[idx])
            if tile_size > 1:
                s_raw: KExpr = KBinOp("*", KBinOp("/", lo_v, KLit(tile_size, "i32")), KLit(tile_size, "i32"))
            else:
                s_raw = lo_v
            s_nm = f"{prefix}_s_{idx}"
            e_nm = f"{prefix}_e_{idx}"
            if prev_end is None:
                s_expr = s_raw
                e_expr = KSelect(KBinOp("<", lo_v, hi_v), hi_v, KVar(s_nm))
                if guard_k is not None:
                    s_expr = KSelect(guard_k, zero, s_expr)
                    e_expr = KSelect(guard_k, bnd, e_expr)
            else:
                s_raw_nm = f"{prefix}_sr_{idx}"
                stmts.append(KDeclScalar(s_raw_nm, "i32", s_raw))
                pe_v = KVar(prev_end)
                sr_v = KVar(s_raw_nm)
                s_expr = KSelect(KBinOp(">", pe_v, sr_v), pe_v, sr_v)
                e_cond = KBinOp("&&", KBinOp("<", lo_v, hi_v), KBinOp(">", hi_v, KVar(s_nm)))
                e_expr = KSelect(e_cond, hi_v, KVar(s_nm))
                if guard_k is not None:
                    s_expr = KSelect(guard_k, bnd, s_expr)
                    e_expr = KSelect(guard_k, bnd, e_expr)
            stmts.append(KDeclScalar(s_nm, "i32", s_expr))
            stmts.append(KDeclScalar(e_nm, "i32", e_expr))
            bounds.append((KVar(s_nm), KVar(e_nm)))
            prev_end = e_nm

        return stmts, bounds

    def to_lean_cert(
        self,
        tile_size: int,
        kir_lo: Optional[SymBound] = None,
        kir_hi: Optional[SymBound] = None,
        kir_intervals: Optional[Sequence[SymInterval]] = None,
    ) -> str:
        """Emit Lean 4 `IntervalSkipCert` structure matching `Bean.Verified.IntervalSkip`."""
        mk_lean = _monoid_to_lean(self.monoid_name)
        neut_list = "[" + ", ".join(_neutral_to_lean(v) for v in self.neutral_values) + "]"
        if kir_intervals is not None:
            kivs = list(kir_intervals)
        elif kir_lo is not None or kir_hi is not None:
            klo = kir_lo if kir_lo is not None else self.interval.lo
            khi = kir_hi if kir_hi is not None else self.interval.hi
            kivs = [SymInterval(klo, khi)]
        else:
            kivs = list(_extract_raw_pred_union(self.bound_sym, self.pred))
        ivs_lean = "[" + ", ".join(iv.to_lean() for iv in kivs) + "]"
        return (
            f"({{ boundSym := \"{self.bound_sym}\", "
            f"monoid := {mk_lean}, "
            f"pred := {self.pred.to_lean()}, "
            f"neutrals := {neut_list}, "
            f"kirIntervals := {ivs_lean}, "
            f"tileSize := {int(tile_size)} }} : IntervalSkipCert)"
        )


def _monoid_to_lean(monoid_name: str) -> str:
    if monoid_name == "Sum":
        return "MonoidKind.sum"
    if monoid_name == "Max":
        return "MonoidKind.max"
    if monoid_name == "OnlineLSE":
        return "MonoidKind.onlineLSE"
    if monoid_name == "Product(OnlineLSE, Sum)":
        return "MonoidKind.productLSESum"
    if monoid_name.startswith("OnlineSoftmax(") and monoid_name.endswith(")"):
        vd = monoid_name[len("OnlineSoftmax("):-1]
        return f'(MonoidKind.onlineSoftmax "{vd}")'
    if monoid_name.startswith("SumVec(") and monoid_name.endswith(")"):
        vd = monoid_name[len("SumVec("):-1]
        return f'(MonoidKind.sumVec "{vd}")'
    return "MonoidKind.sum"


def _float_to_lean_rat(v: float) -> str:
    if v == 0.0:
        return "⟨0, 1⟩"
    if v <= -1e29:
        # Exact integer rational <= -10^30
        n = int(round(v))
        return f"⟨({n} : Int), 1⟩"
    if v == int(v) and abs(v) < 10**12:
        n = int(v)
        ns = f"({n} : Int)" if n < 0 else str(n)
        return f"⟨{ns}, 1⟩"
    from fractions import Fraction
    fr = Fraction(str(float(v))).limit_denominator(10**7)
    ns = f"({fr.numerator} : Int)" if fr.numerator < 0 else str(fr.numerator)
    return f"⟨{ns}, {fr.denominator}⟩"


def _neutral_to_lean(v: object) -> str:
    if v == "absent":
        return "NeutralKind.absent"
    return f"(NeutralKind.lit {_float_to_lean_rat(float(v))})"


# ============================================================================
# 2. Pure Expression / Monoid Neutrality / Affine Predicate Extraction
# ============================================================================

def _is_neutral_for_component(comp: str, expr: Expr) -> Optional[object]:
    """Return proven exact neutral descriptor iff `expr` is a true monoid identity for `comp`.

    - Explicit `absent` (`AbsentExpr`) is the exact algebraic identity `M.empty` for EVERY monoid!
    - Numeric `0.0` is an exact additive identity ONLY for `Sum` and `SumVec`!
    - Finite sentinels like `-1e30` are NEVER accepted for `Max`, `OnlineLSE`, or `OnlineSoftmax`
      (eliminating the equal-score `-1e30` softmax loophole!).
    """
    if isinstance(expr, AbsentExpr):
        return "absent"
    val: Optional[float] = None
    if isinstance(expr, NumLit) and math.isfinite(expr.value):
        val = float(expr.value)
    elif isinstance(expr, UnaryOp) and expr.op == "-" and isinstance(expr.arg, NumLit) and math.isfinite(expr.arg.value):
        val = -float(expr.arg.value)
    if val is None:
        return None
    if comp in ("Sum", "SumVec"):
        return 0.0 if val == 0.0 else None
    return None


def _expr_contains_var(e: Expr, var: str) -> bool:
    if isinstance(e, VarRef):
        return e.name == var
    if isinstance(e, IndexExpr):
        return any(ix is not None and _expr_contains_var(ix, var) for ix in e.indices)
    if isinstance(e, GatherExpr):
        return any(_expr_contains_var(ix, var) for ix in e.indices)
    if isinstance(e, UnaryOp):
        return _expr_contains_var(e.arg, var)
    if isinstance(e, BinOp):
        return _expr_contains_var(e.lhs, var) or _expr_contains_var(e.rhs, var)
    if isinstance(e, MaskExpr):
        return (
            _expr_contains_var(e.cond, var)
            or _expr_contains_var(e.true_val, var)
            or _expr_contains_var(e.false_val, var)
        )
    if isinstance(e, LetExpr):
        for st in e.stmts:
            if _expr_contains_var(st.rhs, var):
                return True
            if var in st.targets:
                return False
        return _expr_contains_var(e.result, var)
    if isinstance(e, ContractExpr):
        return _expr_contains_var(e.lhs, var) or _expr_contains_var(e.rhs, var)
    if isinstance(e, TupleExpr):
        return any(_expr_contains_var(el, var) for el in e.elems)
    if isinstance(e, SafeIdxExpr):
        return _expr_contains_var(e.expr, var)
    return False


def _expr_is_pure_scalar_guard(e: Expr) -> bool:
    """Return True if `e` has no contractions, loads, oracles, or side effects."""
    if isinstance(e, (NumLit, VarRef)):
        return True
    if isinstance(e, UnaryOp):
        return e.op in ("-", "!", "i32") and _expr_is_pure_scalar_guard(e.arg)
    if isinstance(e, BinOp):
        return e.op in ("+", "-", "*", "==", "!=", "<", "<=", ">", ">=", "&&", "||") and (
            _expr_is_pure_scalar_guard(e.lhs) and _expr_is_pure_scalar_guard(e.rhs)
        )
    return False


def _parse_sym_aff(e: Expr, forbidden_var: str, allowed_int_vars: Set[str]) -> Optional[SymAff]:
    """Parse an integer affine expression free of `forbidden_var` into `SymAff`."""
    if isinstance(e, NumLit) and math.isfinite(e.value) and e.value == int(e.value):
        return SymAff("const", val=int(e.value))
    if isinstance(e, VarRef):
        if e.name == forbidden_var:
            return None
        if e.name in allowed_int_vars:
            return SymAff("var", name=e.name)
        return None
    if isinstance(e, UnaryOp) and e.op == "-":
        inner = _parse_sym_aff(e.arg, forbidden_var, allowed_int_vars)
        if inner is None:
            return None
        if inner.kind == "const":
            return SymAff("const", val=-inner.val)
        return SymAff("neg", lhs=inner)
    if isinstance(e, UnaryOp) and e.op == "i32":
        return _parse_sym_aff(e.arg, forbidden_var, allowed_int_vars)
    if isinstance(e, BinOp) and e.op in ("+", "-"):
        la = _parse_sym_aff(e.lhs, forbidden_var, allowed_int_vars)
        ra = _parse_sym_aff(e.rhs, forbidden_var, allowed_int_vars)
        if la is None or ra is None:
            return None
        if la.kind == "const" and ra.kind == "const":
            return SymAff("const", val=(la.val + ra.val if e.op == "+" else la.val - ra.val))
        return SymAff("add" if e.op == "+" else "sub", lhs=la, rhs=ra)
    return None


def _invert_pred_ast(e: Expr) -> Optional[Expr]:
    """Invert a boolean comparison/logical AST expression (for `mask(cond, neutral, active)`)."""
    if isinstance(e, UnaryOp) and e.op == "!":
        return e.arg
    if isinstance(e, BinOp):
        inv_cmp = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
        if e.op in inv_cmp:
            return BinOp(inv_cmp[e.op], e.lhs, e.rhs)
        if e.op == "&&":
            l, r = _invert_pred_ast(e.lhs), _invert_pred_ast(e.rhs)
            return BinOp("||", l, r) if (l is not None and r is not None) else None
        if e.op == "||":
            l, r = _invert_pred_ast(e.lhs), _invert_pred_ast(e.rhs)
            return BinOp("&&", l, r) if (l is not None and r is not None) else None
    return None


def _aff_neg(a: Optional[SymAff]) -> Optional[SymAff]:
    if a is None:
        return None
    if a.kind == "const":
        return None if a.val == 0 else SymAff("const", val=-a.val)
    if a.kind == "neg":
        return a.lhs
    return SymAff("neg", lhs=a)


def _aff_add(a: Optional[SymAff], b: Optional[SymAff]) -> Optional[SymAff]:
    if a is None or (a.kind == "const" and a.val == 0):
        return b
    if b is None or (b.kind == "const" and b.val == 0):
        return a
    if a.kind == "const" and b.kind == "const":
        v = a.val + b.val
        return None if v == 0 else SymAff("const", val=v)
    if b.kind == "neg" and b.lhs is not None:
        return SymAff("sub", lhs=a, rhs=b.lhs)
    if b.kind == "const" and b.val < 0:
        return SymAff("sub", lhs=a, rhs=SymAff("const", val=-b.val))
    return SymAff("add", lhs=a, rhs=b)


def _aff_sub(a: Optional[SymAff], b: Optional[SymAff]) -> Optional[SymAff]:
    if b is None or (b.kind == "const" and b.val == 0):
        return a
    if a is None or (a.kind == "const" and a.val == 0):
        return _aff_neg(b)
    if a.kind == "const" and b.kind == "const":
        v = a.val - b.val
        return None if v == 0 else SymAff("const", val=v)
    if b.kind == "neg" and b.lhs is not None:
        return _aff_add(a, b.lhs)
    if b.kind == "const" and b.val < 0:
        return SymAff("add", lhs=a, rhs=SymAff("const", val=-b.val))
    return SymAff("sub", lhs=a, rhs=b)


def _decompose_linear_in_var(
    expr: Expr, target_var: str, allowed_int_vars: Set[str]
) -> Optional[Tuple[int, Optional[SymAff]]]:
    """Decompose `expr` into `coeff * target_var + rest_aff`, where `rest_aff` is free of `target_var`.

    Supports arbitrary affine combinations like `kv`, `kv + k`, `kv - q`, `q - kv`, `q - W`,
    `(q + off) - kv`, etc. Returns `None` if non-affine or uses disallowed variables/loads.
    """
    if isinstance(expr, NumLit) and math.isfinite(expr.value) and expr.value == int(expr.value):
        v = int(expr.value)
        return (0, None if v == 0 else SymAff("const", val=v))
    if isinstance(expr, VarRef):
        if expr.name == target_var:
            return (1, None)
        if expr.name in allowed_int_vars:
            return (0, SymAff("var", name=expr.name))
        return None
    if isinstance(expr, UnaryOp) and expr.op == "i32":
        return _decompose_linear_in_var(expr.arg, target_var, allowed_int_vars)
    if isinstance(expr, UnaryOp) and expr.op == "-":
        inner = _decompose_linear_in_var(expr.arg, target_var, allowed_int_vars)
        if inner is None:
            return None
        return (-inner[0], _aff_neg(inner[1]))
    if isinstance(expr, BinOp) and expr.op in ("+", "-"):
        ld = _decompose_linear_in_var(expr.lhs, target_var, allowed_int_vars)
        rd = _decompose_linear_in_var(expr.rhs, target_var, allowed_int_vars)
        if ld is None or rd is None:
            return None
        if expr.op == "+":
            return (ld[0] + rd[0], _aff_add(ld[1], rd[1]))
        return (ld[0] - rd[0], _aff_sub(ld[1], rd[1]))
    return None


def _parse_sym_pred(
    cond: Expr, fold_var: str, allowed_int_vars: Set[str]
) -> Tuple[SymPred, Optional[Expr]]:
    """Parse boolean AST `cond` into `(SymPred, optional_runtime_full_guard)`.

    For disjunctions like `causal == 0 || kv <= q`, where one branch is invariant in `fold_var`
    (a runtime flag) and the other branch yields a non-trivial affine interval, returns the
    tight `SymPred` (`kv <= q`) paired with `runtime_full_guard = (causal == 0)`.

    Handles general affine inequalities including prefix-LM (`kv <= q + off || kv < prefix_len`),
    streaming sink + window (`kv < sink_k || (q - W < kv && kv <= q)` and `q - kv < W`),
    and arbitrary linear rearrangements (`kv - q <= off`, `q + off >= kv`, etc.).
    """
    # Constant comparison folding
    if isinstance(cond, BinOp) and cond.op in ("==", "!=", "<", "<=", ">", ">="):
        if isinstance(cond.lhs, NumLit) and isinstance(cond.rhs, NumLit):
            lv, rv = cond.lhs.value, cond.rhs.value
            res = {
                "==": lv == rv, "!=": lv != rv, "<": lv < rv,
                "<=": lv <= rv, ">": lv > rv, ">=": lv >= rv,
            }[cond.op]
            return (SymPred("true") if res else SymPred("false"), None)

    if isinstance(cond, UnaryOp) and cond.op == "!":
        inv = _invert_pred_ast(cond.arg)
        if inv is not None:
            return _parse_sym_pred(inv, fold_var, allowed_int_vars)
        return (SymPred("opaque"), None)

    if isinstance(cond, BinOp) and cond.op == "&&":
        pa, ga = _parse_sym_pred(cond.lhs, fold_var, allowed_int_vars)
        pb, gb = _parse_sym_pred(cond.rhs, fold_var, allowed_int_vars)
        if ga is not None or gb is not None:
            # Conservative when a runtime guard appears inside conjunction
            if ga is not None and gb is None:
                return (pb, None)
            if gb is not None and ga is None:
                return (pa, None)
            return (SymPred("opaque"), None)
        return (SymPred("and", a=pa, b=pb), None)

    if isinstance(cond, BinOp) and cond.op == "||":
        lhs_has = _expr_contains_var(cond.lhs, fold_var)
        rhs_has = _expr_contains_var(cond.rhs, fold_var)
        # Runtime-guarded bypass pattern: `(invariant_flag_cond) || (affine_fold_cond)`
        if not lhs_has and rhs_has and _expr_is_pure_scalar_guard(cond.lhs):
            pb, gb = _parse_sym_pred(cond.rhs, fold_var, allowed_int_vars)
            if pb.kind not in ("true", "opaque"):
                combined_g = cond.lhs if gb is None else BinOp("||", cond.lhs, gb)
                return (pb, combined_g)
        if lhs_has and not rhs_has and _expr_is_pure_scalar_guard(cond.rhs):
            pa, ga = _parse_sym_pred(cond.lhs, fold_var, allowed_int_vars)
            if pa.kind not in ("true", "opaque"):
                combined_g = cond.rhs if ga is None else BinOp("||", cond.rhs, ga)
                return (pa, combined_g)
        pa, ga = _parse_sym_pred(cond.lhs, fold_var, allowed_int_vars)
        pb, gb = _parse_sym_pred(cond.rhs, fold_var, allowed_int_vars)
        if ga is not None or gb is not None:
            return (SymPred("opaque"), None)
        return (SymPred("or", a=pa, b=pb), None)

    if isinstance(cond, BinOp) and cond.op in ("<=", "<", ">=", ">", "=="):
        # General affine linear canonicalization:
        # `lhs OP rhs` with `lhs = c_l * fold_var + r_l`, `rhs = c_r * fold_var + r_r`
        # => `(c_l - c_r) * fold_var OP (r_r - r_l)`.
        ld = _decompose_linear_in_var(cond.lhs, fold_var, allowed_int_vars)
        rd = _decompose_linear_in_var(cond.rhs, fold_var, allowed_int_vars)
        if ld is not None and rd is not None:
            # Keep Pattern-1 Lean IntervalSkip 1-to-1 compatible: only positive-side `fold_var`
            # (`fold_var + c OP aff` or `aff OP fold_var + c`) lowers to Lean SymPred intervals;
            # negative-side `t - k >= 0` (e.g. causal_conv1d) is left intact for KernelValidator.
            if ld[0] == 1 and rd[0] == 0:
                eff = _aff_sub(rd[1], ld[1])
                if eff is None:
                    eff = SymAff("const", val=0)
                kind_map = {"<=": "varLe", "<": "varLt", ">=": "varGe", ">": "varGt", "==": "varEq"}
                return (SymPred(kind_map[cond.op], aff=eff), None)
            if ld[0] == 0 and rd[0] == 1:
                eff = _aff_sub(ld[1], rd[1])
                if eff is None:
                    eff = SymAff("const", val=0)
                flip_map = {"<=": "varGe", "<": "varGt", ">=": "varLe", ">": "varLt", "==": "varEq"}
                return (SymPred(flip_map[cond.op], aff=eff), None)

    return (SymPred("opaque"), None)


def _simplify_max_bound(a: SymBound, b: SymBound, bnd: SymBound) -> SymBound:
    """Simplify `max(a, b)` factoring common upper clamp `min(bnd, x)` -> `min(bnd, max(x, y))`."""
    if a == b:
        return a
    if a == bnd or b == bnd:
        return bnd
    if a.kind == "min" and b.kind == "min":
        if a.a == bnd and b.a == bnd and a.b is not None and b.b is not None:
            inner = a.b if a.b == b.b else SymBound("max", a=a.b, b=b.b)
            return SymBound("min", a=bnd, b=inner)
    return SymBound("max", a=a, b=b)


def extract_pred_interval(bound_sym: str, p: SymPred) -> SymInterval:
    """Exact Python mirror of Lean 4 `Bean.Verified.extractPredInterval`."""
    zero = SymBound("const", val=0)
    bnd = SymBound("aff", aff=SymAff("var", name=bound_sym))

    if p.kind in ("true", "opaque"):
        return SymInterval(zero, bnd)
    if p.kind == "false":
        return SymInterval(zero, zero)
    if p.kind == "varLe":
        assert p.aff is not None
        e_plus_1 = SymAff("add", lhs=p.aff, rhs=SymAff("const", val=1))
        return SymInterval(zero, SymBound("min", a=bnd, b=SymBound("aff", aff=e_plus_1)))
    if p.kind == "varLt":
        assert p.aff is not None
        return SymInterval(zero, SymBound("min", a=bnd, b=SymBound("aff", aff=p.aff)))
    if p.kind == "varGe":
        assert p.aff is not None
        return SymInterval(SymBound("max", a=zero, b=SymBound("aff", aff=p.aff)), bnd)
    if p.kind == "varGt":
        assert p.aff is not None
        e_plus_1 = SymAff("add", lhs=p.aff, rhs=SymAff("const", val=1))
        return SymInterval(SymBound("max", a=zero, b=SymBound("aff", aff=e_plus_1)), bnd)
    if p.kind == "varEq":
        assert p.aff is not None
        e_plus_1 = SymAff("add", lhs=p.aff, rhs=SymAff("const", val=1))
        return SymInterval(
            SymBound("max", a=zero, b=SymBound("aff", aff=p.aff)),
            SymBound("min", a=bnd, b=SymBound("aff", aff=e_plus_1)),
        )
    if p.kind == "and":
        assert p.a is not None and p.b is not None
        ia = extract_pred_interval(bound_sym, p.a)
        ib = extract_pred_interval(bound_sym, p.b)
        lo = ib.lo if ia.lo == zero else (ia.lo if ib.lo == zero else SymBound("max", a=ia.lo, b=ib.lo))
        hi = ib.hi if ia.hi == bnd else (ia.hi if ib.hi == bnd else SymBound("min", a=ia.hi, b=ib.hi))
        return SymInterval(lo, hi)
    if p.kind == "or":
        assert p.a is not None and p.b is not None
        ia = extract_pred_interval(bound_sym, p.a)
        ib = extract_pred_interval(bound_sym, p.b)
        if ia == SymInterval(zero, zero):
            return ib
        if ib == SymInterval(zero, zero):
            return ia
        if ia == SymInterval(zero, bnd) or ib == SymInterval(zero, bnd):
            return SymInterval(zero, bnd)
        lo = zero if (ia.lo == zero or ib.lo == zero) else SymBound("min", a=ia.lo, b=ib.lo)
        hi = _simplify_max_bound(ia.hi, ib.hi, bnd)
        return SymInterval(lo, hi)
    return SymInterval(zero, bnd)


def _extract_raw_pred_interval(bound_sym: str, p: SymPred) -> SymInterval:
    """Exact un-simplified mirror of Lean 4 `extractPredInterval` (for exact Lean cert matching)."""
    zero = SymBound("const", val=0)
    bnd = SymBound("aff", aff=SymAff("var", name=bound_sym))
    if p.kind in ("true", "opaque"):
        return SymInterval(zero, bnd)
    if p.kind == "false":
        return SymInterval(zero, zero)
    if p.kind == "varLe":
        assert p.aff is not None
        return SymInterval(zero, SymBound("min", a=bnd, b=SymBound("aff", aff=SymAff("add", lhs=p.aff, rhs=SymAff("const", val=1)))))
    if p.kind == "varLt":
        assert p.aff is not None
        return SymInterval(zero, SymBound("min", a=bnd, b=SymBound("aff", aff=p.aff)))
    if p.kind == "varGe":
        assert p.aff is not None
        return SymInterval(SymBound("max", a=zero, b=SymBound("aff", aff=p.aff)), bnd)
    if p.kind == "varGt":
        assert p.aff is not None
        return SymInterval(SymBound("max", a=zero, b=SymBound("aff", aff=SymAff("add", lhs=p.aff, rhs=SymAff("const", val=1)))), bnd)
    if p.kind == "varEq":
        assert p.aff is not None
        return SymInterval(
            SymBound("max", a=zero, b=SymBound("aff", aff=p.aff)),
            SymBound("min", a=bnd, b=SymBound("aff", aff=SymAff("add", lhs=p.aff, rhs=SymAff("const", val=1)))),
        )
    if p.kind == "and":
        assert p.a is not None and p.b is not None
        ia = _extract_raw_pred_interval(bound_sym, p.a)
        ib = _extract_raw_pred_interval(bound_sym, p.b)
        return SymInterval(SymBound("max", a=ia.lo, b=ib.lo), SymBound("min", a=ia.hi, b=ib.hi))
    if p.kind == "or":
        assert p.a is not None and p.b is not None
        ia = _extract_raw_pred_interval(bound_sym, p.a)
        ib = _extract_raw_pred_interval(bound_sym, p.b)
        return SymInterval(SymBound("min", a=ia.lo, b=ib.lo), SymBound("max", a=ia.hi, b=ib.hi))
    return SymInterval(zero, bnd)


def _extract_raw_pred_union(bound_sym: str, p: SymPred) -> Tuple[SymInterval, ...]:
    """Exact un-simplified mirror of Lean 4 `Bean.Verified.extractPredUnion`."""
    zero = SymBound("const", val=0)
    bnd = SymBound("aff", aff=SymAff("var", name=bound_sym))
    if p.kind in ("true", "opaque"):
        return (SymInterval(zero, bnd),)
    if p.kind == "false":
        return ()
    if p.kind in ("varLe", "varLt", "varGe", "varGt", "varEq"):
        return (_extract_raw_pred_interval(bound_sym, p),)
    if p.kind == "or":
        assert p.a is not None and p.b is not None
        return _extract_raw_pred_union(bound_sym, p.a) + _extract_raw_pred_union(bound_sym, p.b)
    if p.kind == "and":
        assert p.a is not None and p.b is not None
        ua = _extract_raw_pred_union(bound_sym, p.a)
        ub = _extract_raw_pred_union(bound_sym, p.b)
        return tuple(
            SymInterval(SymBound("max", a=ia.lo, b=ib.lo), SymBound("min", a=ia.hi, b=ib.hi))
            for ia in ua for ib in ub
        )
    return (SymInterval(zero, bnd),)


def extract_pred_union(bound_sym: str, p: SymPred) -> Tuple[SymInterval, ...]:
    """Simplified sound finite union of active symbolic intervals for `p` (e.g. attention sinks
    `[0, S)` ∪ sliding window `[q - W, q + 1)`)."""
    zero = SymBound("const", val=0)
    bnd = SymBound("aff", aff=SymAff("var", name=bound_sym))
    full = SymInterval(zero, bnd)
    empty = SymInterval(zero, zero)

    def _rec(pr: SymPred) -> List[SymInterval]:
        if pr.kind in ("true", "opaque"):
            return [full]
        if pr.kind == "false":
            return []
        if pr.kind in ("varLe", "varLt", "varGe", "varGt", "varEq"):
            return [extract_pred_interval(bound_sym, pr)]
        if pr.kind == "or":
            assert pr.a is not None and pr.b is not None
            ua = _rec(pr.a)
            ub = _rec(pr.b)
            if full in ua or full in ub:
                return [full]
            # Coalesce intervals sharing the exact same lower bound (e.g. Prefix-LM
            # `[0, min(M, q + off + 1))` U `[0, min(M, prefix_len))` ->
            # `[0, min(M, max(q + off + 1, prefix_len)))`), while preserving genuinely
            # distinct-start disjoint unions (e.g. streaming sink `[0, S)` U window `[q-W+1, q+1)`).
            out: List[SymInterval] = []
            for iv in ua + ub:
                if iv == empty:
                    continue
                merged = False
                for idx, ex in enumerate(out):
                    if ex.lo == iv.lo:
                        out[idx] = SymInterval(ex.lo, _simplify_max_bound(ex.hi, iv.hi, bnd))
                        merged = True
                        break
                if not merged:
                    out.append(iv)
            return out
        if pr.kind == "and":
            assert pr.a is not None and pr.b is not None
            ua = _rec(pr.a)
            ub = _rec(pr.b)
            out = []
            for ia in ua:
                for ib in ub:
                    lo = ib.lo if ia.lo == zero else (ia.lo if ib.lo == zero else SymBound("max", a=ia.lo, b=ib.lo))
                    hi = ib.hi if ia.hi == bnd else (ia.hi if ib.hi == bnd else SymBound("min", a=ia.hi, b=ib.hi))
                    iv = SymInterval(lo, hi)
                    if iv != empty and iv not in out:
                        out.append(iv)
            return out
        return [full]

    return tuple(_rec(p))


def _subst_fold_lets(e: Expr, let_map: Dict[str, Expr]) -> Expr:
    if isinstance(e, VarRef) and e.name in let_map:
        return _subst_fold_lets(let_map[e.name], let_map)
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _subst_fold_lets(e.arg, let_map))
    if isinstance(e, BinOp):
        return BinOp(e.op, _subst_fold_lets(e.lhs, let_map), _subst_fold_lets(e.rhs, let_map))
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _subst_fold_lets(e.cond, let_map),
            _subst_fold_lets(e.true_val, let_map),
            _subst_fold_lets(e.false_val, let_map),
        )
    if isinstance(e, LetExpr):
        lm = dict(let_map)
        new_stmts: List[LetStmt] = []
        for st in e.stmts:
            new_stmts.append(LetStmt(list(st.targets), _subst_fold_lets(st.rhs, lm)))
            for tgt in st.targets:
                lm.pop(tgt, None)
        return LetExpr(new_stmts, _subst_fold_lets(e.result, lm))
    if isinstance(e, TupleExpr):
        return TupleExpr([_subst_fold_lets(el, let_map) for el in e.elems])
    if isinstance(e, IndexExpr):
        return IndexExpr(
            e.tensor,
            [_subst_fold_lets(ix, let_map) if ix is not None else None for ix in e.indices],
            transposed=e.transposed,
        )
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _subst_fold_lets(e.expr, let_map), e.bound_dim)
    return e


def _build_segments(bound_sym: str, ivs: Sequence[SymInterval]) -> Tuple[SymSegment, ...]:
    """Partition `[0, bound)` into inactive/active symbolic segments for single or multi-interval unions."""
    zero = SymBound("const", val=0)
    bnd = SymBound("aff", aff=SymAff("var", name=bound_sym))
    if not ivs:
        return (SymSegment(zero, bnd, is_active=False),)
    if len(ivs) == 1:
        iv = ivs[0]
        segs: List[SymSegment] = []
        if iv.lo != zero:
            segs.append(SymSegment(zero, iv.lo, is_active=False))
        segs.append(SymSegment(iv.lo, iv.hi, is_active=True))
        if iv.hi != bnd:
            segs.append(SymSegment(iv.hi, bnd, is_active=False))
        return tuple(segs)
    segs = []
    if ivs[0].lo != zero:
        segs.append(SymSegment(zero, ivs[0].lo, is_active=False))
    for i, iv in enumerate(ivs):
        segs.append(SymSegment(iv.lo, iv.hi, is_active=True))
        if i + 1 < len(ivs):
            segs.append(SymSegment(iv.hi, ivs[i + 1].lo, is_active=False))
    if ivs[-1].hi != bnd:
        segs.append(SymSegment(ivs[-1].hi, bnd, is_active=False))
    return tuple(segs)


# ============================================================================
# 3. Master Generic Fold Interval Extractor
# ============================================================================

def extract_fold_active_interval(
    fold: TileFoldExpr,
    minfo: MonoidInfo,
    tp: TypedProgram,
    outer_int_vars: Sequence[str],
) -> Optional[FoldSkipPlan]:
    """Generically extract a provably sound active interval / finite union for `fold`.

    Returns `None` unless EVERY component of `minfo` is guarded by a pure mask whose false
    branch is an exact proven monoid identity (`absent`, or `0.0` for `Sum`/`SumVec`) AND
    the extracted interval/union provably tightens `[0, fold.bound)`.
    """
    allowed_ints: Set[str] = (
        set(outer_int_vars)
        | set(tp.dims)
        | {p.name for p in tp.program.inputs if not p.shape and p.dtype == "i32"}
    )
    allowed_ints.discard(fold.var)

    # Resolve fold-local `let` bindings
    let_map: Dict[str, Expr] = {}
    for bst in fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1:
            let_map[bst.targets[0]] = bst.rhs

    # Support whole-result `mask(cond, active_result, absent)` (or flipped) for ANY monoid!
    res_resolved = _subst_fold_lets(fold.result, let_map)
    comp_exprs: List[Tuple[str, Expr]] = []
    if isinstance(res_resolved, MaskExpr) and (
        isinstance(res_resolved.false_val, AbsentExpr) or isinstance(res_resolved.true_val, AbsentExpr)
    ):
        for comp in minfo.components:
            comp_exprs.append((comp, res_resolved))
    elif minfo.components == ("OnlineSoftmax",):
        if not (isinstance(res_resolved, TupleExpr) and len(res_resolved.elems) == 2):
            return None
        score_raw = res_resolved.elems[0]
        if isinstance(score_raw, UnaryOp) and score_raw.op == "lift_lse":
            score_raw = score_raw.arg
        comp_exprs.append(("OnlineSoftmax", score_raw))
    elif minfo.components == ("SumVec",):
        # SumVec(D): check scalar mask factor `mask(cond, w, 0.0) * V[...]` or `V[...] * mask(cond, w, 0.0)`
        cand: Optional[Expr] = None
        if isinstance(res_resolved, BinOp) and res_resolved.op in ("*", "scale"):
            if isinstance(res_resolved.lhs, MaskExpr):
                cand = res_resolved.lhs
            elif isinstance(res_resolved.rhs, MaskExpr):
                cand = res_resolved.rhs
        if cand is None:
            return None
        comp_exprs.append(("SumVec", cand))
    else:
        elems = list(res_resolved.elems) if (minfo.input_arity > 1 and isinstance(res_resolved, TupleExpr)) else [res_resolved]
        if len(elems) != len(minfo.components):
            return None
        for comp, el in zip(minfo.components, elems):
            if comp == "OnlineLSE" and isinstance(el, UnaryOp) and el.op == "lift_lse":
                el = el.arg
            comp_exprs.append((comp, el))

    # Every component must be a MaskExpr with a provably exact monoid identity on one branch!
    preds: List[SymPred] = []
    guards: List[Expr] = []
    neutrals: List[object] = []
    for comp, ce in comp_exprs:
        if not isinstance(ce, MaskExpr):
            return None
        f_neut = _is_neutral_for_component(comp, ce.false_val)
        if f_neut is not None:
            sp, rg = _parse_sym_pred(ce.cond, fold.var, allowed_ints)
            neutrals.append(f_neut)
        else:
            t_neut = _is_neutral_for_component(comp, ce.true_val)
            if t_neut is None:
                return None
            inv = _invert_pred_ast(ce.cond)
            if inv is None:
                return None
            sp, rg = _parse_sym_pred(inv, fold.var, allowed_ints)
            neutrals.append(t_neut)
        if sp.kind in ("true", "opaque"):
            return None
        preds.append(sp)
        if rg is not None:
            guards.append(rg)

    # Combine component predicates via `or` (an index is skipped ONLY when ALL components are neutral!)
    combined_pred = preds[0]
    for p in preds[1:]:
        if p != combined_pred:
            combined_pred = SymPred("or", a=combined_pred, b=p)

    combined_guard: Optional[Expr] = None
    if guards:
        combined_guard = guards[0]
        for g in guards[1:]:
            if g != combined_guard:
                combined_guard = BinOp("||", combined_guard, g)

    iv = extract_pred_interval(fold.bound, combined_pred)
    ivs = extract_pred_union(fold.bound, combined_pred)
    plan = FoldSkipPlan(
        fold_node_id=fold.node_id,
        fold_var=fold.var,
        bound_sym=fold.bound,
        monoid_name=minfo.name,
        monoid_components=minfo.components,
        pred=combined_pred,
        interval=iv,
        segments=_build_segments(fold.bound, ivs),
        neutral_values=tuple(neutrals),
        runtime_full_guard=combined_guard,
        needs_nonempty_guard=False,
        intervals=ivs,
    )
    if not plan.is_nontrivial:
        return None
    return plan


# Alias for callers referencing `extract_fold_skip_plan`
extract_fold_skip_plan = extract_fold_active_interval


# ============================================================================
# 4. Generalised 2D Block-Mask & Packed-Sequence / Prefix-LM Analysis (P1-6)
#    (ZERO operator-name or tensor-name hardcoding — pure AST structural analysis)
# ============================================================================

@dataclass(frozen=True)
class DocIdMaskInfo:
    """Detected packed-sequence / document-ID equality mask `T[..., q, ...] == T[..., kv, ...]`."""

    tensor_name: str
    q_axis: int
    kv_axis: int
    batch_axis: Optional[int] = None
    head_axis: Optional[int] = None
    dtype: str = "i32"


@dataclass(frozen=True)
class BlockBoundsBufferInfo:
    """Detected per-Q-block KV bounds buffer `(min_buf[q_blk], max_buf[q_blk])`."""

    min_tensor: Optional[str] = None
    max_tensor: Optional[str] = None
    q_block_size: Optional[int] = None
    kv_block_size: Optional[int] = None
    max_inclusive: bool = False
    in_tile_units: bool = False
    batch_axis: Optional[int] = None
    head_axis: Optional[int] = None


@dataclass(frozen=True)
class BlockMask2DInfo:
    """Detected 2D block-mask bitmap `T[..., q_blk, kv_blk]` (`0=skip, 1=partial, 2=full`)."""

    tensor_name: str
    q_axis: int
    kv_axis: int
    batch_axis: Optional[int] = None
    head_axis: Optional[int] = None
    q_block_size: Optional[int] = None
    kv_block_size: Optional[int] = None
    dtype: str = "i32"


@dataclass(frozen=True)
class BlockMaskPlan:
    """Unified structural 2D block-mask & IntervalSkip plan extracted from a `TileFoldExpr`."""

    fold_node_id: str
    fold_var: str
    q_var: str
    bound_sym: str
    mask_kind: str  # 'none' | 'causal' | 'prefix_lm' | 'window' | 'sink_window' | 'doc_id' | 'doc_id_causal' | 'block_bounds' | 'block_mask_2d' | 'composite'
    skip_plan: Optional[FoldSkipPlan] = None
    is_causal: bool = False
    causal_offset: Optional[SymAff] = None
    prefix_len: Optional[SymAff] = None
    window_size: Optional[SymAff] = None
    sink_len: Optional[SymAff] = None
    doc_id: Optional[DocIdMaskInfo] = None
    block_bounds: Optional[BlockBoundsBufferInfo] = None
    block_mask_2d: Optional[BlockMask2DInfo] = None
    has_opaque_element_mask: bool = False
    active_intervals: Tuple[SymInterval, ...] = ()
    runtime_full_guard: Optional[Expr] = None


def _unwrap_safe_idx(e: Expr) -> Expr:
    while isinstance(e, SafeIdxExpr):
        e = e.expr
    return e


def _extract_block_div_var(e: Expr, target_var: str) -> Tuple[bool, Optional[int]]:
    """Check if `e` references `target_var`, and if it is `floordiv(target_var, K)` return `(True, K)`."""
    u = _unwrap_safe_idx(e)
    if isinstance(u, VarRef) and u.name == target_var:
        return (True, None)
    if isinstance(u, BinOp) and u.op in ("floordiv", "/") and isinstance(u.rhs, NumLit):
        if u.rhs.value == int(u.rhs.value) and int(u.rhs.value) > 0:
            inner = _unwrap_safe_idx(u.lhs)
            if isinstance(inner, VarRef) and inner.name == target_var:
                return (True, int(u.rhs.value))
    if _expr_contains_var(u, target_var):
        return (True, None)
    return (False, None)


def _split_sym_aff_wrt_var(aff: SymAff, var_name: str) -> Optional[Tuple[int, Optional[SymAff]]]:
    """Decompose `SymAff` as `coeff * var_name + rest`."""
    if aff.kind == "const":
        return (0, None if aff.val == 0 else aff)
    if aff.kind == "var":
        if aff.name == var_name:
            return (1, None)
        return (0, aff)
    if aff.kind == "neg":
        assert aff.lhs is not None
        inner = _split_sym_aff_wrt_var(aff.lhs, var_name)
        return None if inner is None else (-inner[0], _aff_neg(inner[1]))
    if aff.kind in ("add", "sub"):
        assert aff.lhs is not None and aff.rhs is not None
        la = _split_sym_aff_wrt_var(aff.lhs, var_name)
        ra = _split_sym_aff_wrt_var(aff.rhs, var_name)
        if la is None or ra is None:
            return None
        if aff.kind == "add":
            return (la[0] + ra[0], _aff_add(la[1], ra[1]))
        return (la[0] - ra[0], _aff_sub(la[1], ra[1]))
    return None


def _analyze_affine_mask_structure(
    pred: SymPred, q_var: str
) -> Tuple[bool, Optional[SymAff], Optional[SymAff], Optional[SymAff], Optional[SymAff]]:
    """Extract `(is_causal, causal_offset, prefix_len, window_size, sink_len)` purely from `SymPred`."""
    is_causal = False
    causal_offset: Optional[SymAff] = None
    prefix_len: Optional[SymAff] = None
    window_size: Optional[SymAff] = None
    sink_len: Optional[SymAff] = None

    def _branch_bounds(p: SymPred) -> Tuple[Optional[SymAff], Optional[SymAff], bool, bool]:
        """Return `(causal_off_if_upper, win_dist_if_lower, has_q_upper, has_q_lower)` for a conjunctive branch."""
        c_off: Optional[SymAff] = None
        w_dist: Optional[SymAff] = None
        has_q_hi = False
        has_q_lo = False
        stack = [p]
        while stack:
            cur = stack.pop()
            if cur.kind == "and" and cur.a is not None and cur.b is not None:
                stack.append(cur.a)
                stack.append(cur.b)
            elif cur.kind in ("varLe", "varLt") and cur.aff is not None and q_var in cur.aff.free_vars():
                sp = _split_sym_aff_wrt_var(cur.aff, q_var)
                if sp is not None and sp[0] == 1:
                    has_q_hi = True
                    off = sp[1]
                    if cur.kind == "varLt":
                        off = _aff_sub(off, SymAff("const", val=1))
                    c_off = off if off is not None else SymAff("const", val=0)
            elif cur.kind in ("varGe", "varGt") and cur.aff is not None and q_var in cur.aff.free_vars():
                sp = _split_sym_aff_wrt_var(cur.aff, q_var)
                if sp is not None and sp[0] == 1:
                    has_q_lo = True
                    # `kv > q - W` => `aff = q - W`, `sp[1] = -W` => `W = -sp[1]`
                    # `kv >= q - W` => `aff = q - W`, `sp[1] = -W` => window span = `-sp[1] + 1`
                    w_base = _aff_neg(sp[1])
                    if cur.kind == "varGe":
                        w_base = _aff_add(w_base, SymAff("const", val=1))
                    w_dist = w_base if w_base is not None else SymAff("const", val=0)
        return c_off, w_dist, has_q_hi, has_q_lo

    def _q_indep_upper(p: SymPred) -> Optional[SymAff]:
        """If `p` is a `q_var`-independent upper bound `kv < P` or `kv <= P - 1`, return `P`."""
        if p.kind == "varLt" and p.aff is not None and q_var not in p.aff.free_vars():
            return p.aff
        if p.kind == "varLe" and p.aff is not None and q_var not in p.aff.free_vars():
            return _aff_add(p.aff, SymAff("const", val=1)) or SymAff("const", val=0)
        return None

    def _collect_or_branches(p: SymPred) -> List[SymPred]:
        if p.kind == "or" and p.a is not None and p.b is not None:
            return _collect_or_branches(p.a) + _collect_or_branches(p.b)
        return [p]

    # Top-level conjunctions: inspect each conjunct (which may itself be an `or` like prefix-LM or sink+window)
    conjuncts: List[SymPred] = []
    c_stack = [pred]
    while c_stack:
        cur = c_stack.pop()
        if cur.kind == "and" and cur.a is not None and cur.b is not None:
            c_stack.append(cur.b)
            c_stack.append(cur.a)
        else:
            conjuncts.append(cur)

    for cj in conjuncts:
        branches = _collect_or_branches(cj)
        if len(branches) == 1:
            c_off, w_dist, has_q_hi, has_q_lo = _branch_bounds(branches[0])
            if has_q_hi:
                is_causal = True
                causal_offset = c_off
            if has_q_lo:
                window_size = w_dist
        else:
            q_indep_ups: List[SymAff] = []
            br_has_lo = False
            br_has_hi = False
            for br in branches:
                up = _q_indep_upper(br)
                if up is not None:
                    q_indep_ups.append(up)
                    continue
                c_off, w_dist, has_q_hi, has_q_lo = _branch_bounds(br)
                if has_q_hi:
                    is_causal = True
                    br_has_hi = True
                    causal_offset = c_off
                if has_q_lo:
                    br_has_lo = True
                    window_size = w_dist
            for up in q_indep_ups:
                if br_has_lo:
                    # Disjunction with a windowed branch (has lower bound): streaming sink!
                    sink_len = up
                elif br_has_hi:
                    # Disjunction with a causal-only branch (no lower bound): Prefix-LM!
                    prefix_len = up

    # Adjust window_size if causal_offset != 0 and window was expressed relative to `q + off`
    if window_size is not None and causal_offset is not None and causal_offset != SymAff("const", val=0):
        # For `kv > q + off - W`: `sp[1] = off - W`, so `w_dist = W - off`; adding `off` recovers `W`.
        w_adj = _aff_add(window_size, causal_offset)
        if w_adj is not None:
            window_size = w_adj

    return is_causal, causal_offset, prefix_len, window_size, sink_len


def _extract_mask_conds_from_fold(
    fold: TileFoldExpr, minfo: Optional[MonoidInfo], let_map: Dict[str, Expr]
) -> List[Expr]:
    """Extract all top-level guard conditions from a `TileFoldExpr` (supporting `absent`, `0.0`, and `-1e30`)."""
    res = _subst_fold_lets(fold.result, let_map)
    cands: List[Expr] = []
    if isinstance(res, MaskExpr):
        cands.append(res)
    elif isinstance(res, TupleExpr):
        for el in res.elems:
            u = el.arg if (isinstance(el, UnaryOp) and el.op == "lift_lse") else el
            if isinstance(u, MaskExpr):
                cands.append(u)
    elif isinstance(res, BinOp) and res.op in ("*", "scale"):
        if isinstance(res.lhs, MaskExpr):
            cands.append(res.lhs)
        if isinstance(res.rhs, MaskExpr):
            cands.append(res.rhs)

    def _is_sentinel_or_neutral(e: Expr) -> bool:
        if isinstance(e, AbsentExpr):
            return True
        if isinstance(e, NumLit) and math.isfinite(e.value) and (e.value == 0.0 or e.value <= -1e20):
            return True
        if isinstance(e, UnaryOp) and e.op == "-" and isinstance(e.arg, NumLit) and e.arg.value >= 1e20:
            return True
        return False

    conds: List[Expr] = []
    for me in cands:
        assert isinstance(me, MaskExpr)
        if _is_sentinel_or_neutral(me.false_val):
            conds.append(me.cond)
        elif _is_sentinel_or_neutral(me.true_val):
            inv = _invert_pred_ast(me.cond)
            if inv is not None:
                conds.append(inv)
    return conds


def extract_block_mask_plan(
    tp: TypedProgram,
    fold: TileFoldExpr,
    q_var: str,
    outer_int_vars: Optional[Sequence[str]] = None,
) -> BlockMaskPlan:
    """Generically extract a 2D Block-Mask & IntervalSkip plan from `fold` with ZERO name hardcoding.

    Recognises and structures:
      - Prefix-LM masks (`kv <= q || kv < prefix_len`, `kv <= q + off || kv < prefix_len`)
      - Streaming sink + sliding-window masks (`kv < sink_k || (q - W < kv && kv <= q)`)
      - Document / packed-sequence ID masks (`doc_id[q] == doc_id[kv]`, with optional `&& kv <= q`)
      - Per-Q-block bounds buffers `(kv_block_min[q_blk], kv_block_max[q_blk])`
      - 2D block-mask bitmaps `block_mask[q_blk, kv_blk]` (`0=skip, 1=partial, 2=full`)
      - Arbitrary compositions thereof (e.g. `doc_id && causal`, `block_mask_2d && causal`, etc.).
    """
    from bean_ast import ForStmt, IfStmt, ParStmt

    # Locate enclosing loop vars and outer `let` bindings for `fold`
    found_outer_vars: List[str] = []
    outer_lets: Dict[str, Expr] = {}
    found_fold = False

    def _locate(stmts: Sequence[object], ovars: List[str], olets: Dict[str, Expr]) -> None:
        nonlocal found_outer_vars, outer_lets, found_fold
        if found_fold:
            return
        local_lets = dict(olets)
        for st in stmts:
            if found_fold:
                return
            if isinstance(st, (ParStmt, ForStmt)):
                _locate(st.body, ovars + [st.var], local_lets)
            elif isinstance(st, IfStmt):
                _locate(st.then_body, ovars, local_lets)
                _locate(st.else_body, ovars, local_lets)
            elif isinstance(st, LetStmt):
                if isinstance(st.rhs, TileFoldExpr) and (
                    st.rhs is fold or st.rhs.node_id == fold.node_id
                ):
                    found_outer_vars = list(ovars)
                    outer_lets = dict(local_lets)
                    found_fold = True
                    return
                if len(st.targets) == 1:
                    local_lets[st.targets[0]] = st.rhs

    _locate(tp.program.body, [], {})

    eff_outer_vars: List[str] = list(outer_int_vars) if outer_int_vars is not None else list(found_outer_vars)
    if q_var and q_var not in eff_outer_vars:
        eff_outer_vars.append(q_var)

    # Identify batch/head outer vars (par vars enclosing q_var)
    q_pos = eff_outer_vars.index(q_var) if q_var in eff_outer_vars else len(eff_outer_vars)
    head_vars: Set[str] = {eff_outer_vars[q_pos - 1]} if q_pos >= 1 else set()
    batch_vars: Set[str] = set(eff_outer_vars[: max(0, q_pos - 1)])

    # Merge outer & fold-local lets
    full_lets: Dict[str, Expr] = dict(outer_lets)
    for bst in fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1:
            full_lets[bst.targets[0]] = bst.rhs

    minfo = tp.monoids.get(fold.node_id)
    skip_plan: Optional[FoldSkipPlan] = None
    if minfo is not None:
        skip_plan = extract_fold_active_interval(fold, minfo, tp, eff_outer_vars)

    allowed_ints: Set[str] = (
        set(eff_outer_vars)
        | set(tp.dims)
        | {p.name for p in tp.program.inputs if not p.shape and p.dtype == "i32"}
    )
    allowed_ints.discard(fold.var)

    conds = _extract_mask_conds_from_fold(fold, minfo, full_lets)
    if not conds:
        return BlockMaskPlan(
            fold_node_id=fold.node_id,
            fold_var=fold.var,
            q_var=q_var,
            bound_sym=fold.bound,
            mask_kind="none",
            skip_plan=skip_plan,
        )

    combined_cond: Expr = conds[0]
    for c in conds[1:]:
        if c != combined_cond:
            combined_cond = BinOp("||", combined_cond, c)

    sym_pred, rt_guard = _parse_sym_pred(combined_cond, fold.var, allowed_ints)
    is_causal, causal_offset, prefix_len, window_size, sink_len = _analyze_affine_mask_structure(
        sym_pred, q_var
    )

    kv_var = fold.var
    doc_info: Optional[DocIdMaskInfo] = None
    bb_min_tensor: Optional[str] = None
    bb_max_tensor: Optional[str] = None
    bb_q_blk_sz: Optional[int] = None
    bb_kv_blk_sz: Optional[int] = None
    bb_max_inc = False
    bb_in_tiles = False
    bb_batch_ax: Optional[int] = None
    bb_head_ax: Optional[int] = None
    bm2d_info: Optional[BlockMask2DInfo] = None
    has_opaque_elem_mask = False

    def _axis_roles(ix_exprs: Sequence[Optional[Expr]]) -> Tuple[Optional[int], Optional[int]]:
        b_ax: Optional[int] = None
        h_ax: Optional[int] = None
        for ax_i, ix in enumerate(ix_exprs):
            if ix is None:
                continue
            for bv in batch_vars:
                if _expr_contains_var(ix, bv):
                    b_ax = ax_i
                    break
            for hv in head_vars:
                if _expr_contains_var(ix, hv):
                    h_ax = ax_i
                    break
        return b_ax, h_ax

    def _scan_cond(e: Expr) -> None:
        nonlocal doc_info, bb_min_tensor, bb_max_tensor, bb_q_blk_sz, bb_kv_blk_sz
        nonlocal bb_max_inc, bb_in_tiles, bb_batch_ax, bb_head_ax, bm2d_info, has_opaque_elem_mask

        if isinstance(e, UnaryOp) and e.op == "!":
            _scan_cond(e.arg)
            return
        if isinstance(e, BinOp) and e.op in ("&&", "||"):
            _scan_cond(e.lhs)
            _scan_cond(e.rhs)
            return

        # 1. Document / packed-sequence equality: `T[..., q, ...] == T[..., kv, ...]`
        if isinstance(e, BinOp) and e.op == "==":
            if isinstance(e.lhs, IndexExpr) and isinstance(e.rhs, IndexExpr) and e.lhs.tensor == e.rhs.tensor:
                tname = e.lhs.tensor
                if len(e.lhs.indices) == len(e.rhs.indices):
                    diff_axes = [
                        i for i, (a, b) in enumerate(zip(e.lhs.indices, e.rhs.indices)) if a != b
                    ]
                    if len(diff_axes) == 1:
                        ax = diff_axes[0]
                        ia = e.lhs.indices[ax]
                        ib = e.rhs.indices[ax]
                        if ia is not None and ib is not None:
                            a_q = _expr_contains_var(ia, q_var) and not _expr_contains_var(ia, kv_var)
                            b_kv = _expr_contains_var(ib, kv_var) and not _expr_contains_var(ib, q_var)
                            a_kv = _expr_contains_var(ia, kv_var) and not _expr_contains_var(ia, q_var)
                            b_q = _expr_contains_var(ib, q_var) and not _expr_contains_var(ib, kv_var)
                            if (a_q and b_kv) or (a_kv and b_q):
                                b_ax, h_ax = _axis_roles(e.lhs.indices)
                                dtype = tp.input_map[tname].dtype if tname in tp.input_map else "i32"
                                doc_info = DocIdMaskInfo(
                                    tensor_name=tname,
                                    q_axis=ax,
                                    kv_axis=ax,
                                    batch_axis=b_ax,
                                    head_axis=h_ax,
                                    dtype=dtype,
                                )
                                return

        # 2. Per-Q-block bounds buffer: `kv_expr >= T_min[q_blk]` / `kv_expr < T_max[q_blk]`
        if isinstance(e, BinOp) and e.op in (">=", ">", "<=", "<"):
            kv_on_l, kv_div_l = _extract_block_div_var(e.lhs, kv_var)
            kv_on_r, kv_div_r = _extract_block_div_var(e.rhs, kv_var)
            if kv_on_l and isinstance(e.rhs, IndexExpr) and not _expr_contains_var(e.rhs, kv_var):
                q_found = False
                q_div: Optional[int] = None
                for ix in e.rhs.indices:
                    if ix is not None:
                        has_q, qd = _extract_block_div_var(ix, q_var)
                        if has_q:
                            q_found = True
                            q_div = qd
                            break
                if q_found:
                    b_ax, h_ax = _axis_roles(e.rhs.indices)
                    if e.op in (">=", ">"):
                        bb_min_tensor = e.rhs.tensor
                    else:
                        bb_max_tensor = e.rhs.tensor
                        bb_max_inc = (e.op == "<=")
                    if q_div is not None:
                        bb_q_blk_sz = q_div
                    if kv_div_l is not None:
                        bb_kv_blk_sz = kv_div_l
                        bb_in_tiles = True
                    bb_batch_ax, bb_head_ax = b_ax, h_ax
                    return
            if kv_on_r and isinstance(e.lhs, IndexExpr) and not _expr_contains_var(e.lhs, kv_var):
                q_found = False
                q_div = None
                for ix in e.lhs.indices:
                    if ix is not None:
                        has_q, qd = _extract_block_div_var(ix, q_var)
                        if has_q:
                            q_found = True
                            q_div = qd
                            break
                if q_found:
                    b_ax, h_ax = _axis_roles(e.lhs.indices)
                    if e.op in ("<=", "<"):
                        bb_min_tensor = e.lhs.tensor
                    else:
                        bb_max_tensor = e.lhs.tensor
                        bb_max_inc = (e.op == ">=")
                    if q_div is not None:
                        bb_q_blk_sz = q_div
                    if kv_div_r is not None:
                        bb_kv_blk_sz = kv_div_r
                        bb_in_tiles = True
                    bb_batch_ax, bb_head_ax = b_ax, h_ax
                    return

        # 3. 2D block-mask bitmap: `T[..., q_blk, kv_blk] != 0` / `> 0` / `>= 1` / `== 2`
        idx_cand: Optional[IndexExpr] = None
        if isinstance(e, IndexExpr):
            idx_cand = e
        elif isinstance(e, BinOp) and e.op in ("!=", ">", ">=", "=="):
            if isinstance(e.lhs, IndexExpr) and isinstance(e.rhs, NumLit):
                idx_cand = e.lhs
            elif isinstance(e.rhs, IndexExpr) and isinstance(e.lhs, NumLit):
                idx_cand = e.rhs
        if idx_cand is not None:
            q_ax: Optional[int] = None
            kv_ax: Optional[int] = None
            q_div_bm: Optional[int] = None
            kv_div_bm: Optional[int] = None
            for ax_i, ix in enumerate(idx_cand.indices):
                if ix is None:
                    continue
                has_q, qd = _extract_block_div_var(ix, q_var)
                has_kv, kvd = _extract_block_div_var(ix, kv_var)
                if has_q and not has_kv:
                    q_ax = ax_i
                    q_div_bm = qd
                elif has_kv and not has_q:
                    kv_ax = ax_i
                    kv_div_bm = kvd
            if q_ax is not None and kv_ax is not None:
                b_ax, h_ax = _axis_roles(idx_cand.indices)
                dtype = tp.input_map[idx_cand.tensor].dtype if idx_cand.tensor in tp.input_map else "i32"
                bm2d_info = BlockMask2DInfo(
                    tensor_name=idx_cand.tensor,
                    q_axis=q_ax,
                    kv_axis=kv_ax,
                    batch_axis=b_ax,
                    head_axis=h_ax,
                    q_block_size=q_div_bm,
                    kv_block_size=kv_div_bm,
                    dtype=dtype,
                )
                return
            if _expr_contains_var(idx_cand, kv_var):
                has_opaque_elem_mask = True
                return

        # Fallback: check if this non-affine clause contains a tensor load depending on kv
        sp_leaf, _ = _parse_sym_pred(e, kv_var, allowed_ints)
        if sp_leaf.kind == "opaque" and _expr_contains_var(e, kv_var):
            has_opaque_elem_mask = True

    _scan_cond(combined_cond)

    bb_info: Optional[BlockBoundsBufferInfo] = None
    if bb_min_tensor is not None or bb_max_tensor is not None:
        bb_info = BlockBoundsBufferInfo(
            min_tensor=bb_min_tensor,
            max_tensor=bb_max_tensor,
            q_block_size=bb_q_blk_sz,
            kv_block_size=bb_kv_blk_sz,
            max_inclusive=bb_max_inc,
            in_tile_units=bb_in_tiles,
            batch_axis=bb_batch_ax,
            head_axis=bb_head_ax,
        )

    # Determine canonical mask_kind
    active_features: List[str] = []
    if bm2d_info is not None:
        active_features.append("block_mask_2d")
    if bb_info is not None:
        active_features.append("block_bounds")
    if doc_info is not None:
        active_features.append("doc_id")
    if sink_len is not None and window_size is not None:
        active_features.append("sink_window")
    elif prefix_len is not None:
        active_features.append("prefix_lm")
    elif window_size is not None:
        active_features.append("window")
    elif is_causal:
        active_features.append("causal")

    if len(active_features) == 0:
        mask_kind = "none"
    elif active_features == ["doc_id", "causal"]:
        mask_kind = "doc_id_causal"
    elif len(active_features) == 1:
        mask_kind = active_features[0]
    else:
        mask_kind = "composite"

    ivs = skip_plan.active_intervals() if skip_plan is not None else extract_pred_union(fold.bound, sym_pred)
    return BlockMaskPlan(
        fold_node_id=fold.node_id,
        fold_var=fold.var,
        q_var=q_var,
        bound_sym=fold.bound,
        mask_kind=mask_kind,
        skip_plan=skip_plan,
        is_causal=is_causal,
        causal_offset=causal_offset,
        prefix_len=prefix_len,
        window_size=window_size,
        sink_len=sink_len,
        doc_id=doc_info,
        block_bounds=bb_info,
        block_mask_2d=bm2d_info,
        has_opaque_element_mask=has_opaque_elem_mask,
        active_intervals=ivs,
        runtime_full_guard=rt_guard,
    )


def collect_program_skip_plans(tp: TypedProgram) -> List[FoldSkipPlan]:
    """Walk ANY TypedProgram and return all provably sound `FoldSkipPlan`s."""
    from bean_ast import ForStmt, IfStmt, ParStmt

    plans: List[FoldSkipPlan] = []

    def walk(stmts: Sequence[object], outer_vars: List[str]) -> None:
        for st in stmts:
            if isinstance(st, (ParStmt, ForStmt)):
                walk(st.body, outer_vars + [st.var])
            elif isinstance(st, IfStmt):
                walk(st.then_body, outer_vars)
                walk(st.else_body, outer_vars)
            elif isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                minfo = tp.monoids.get(f.node_id)
                if minfo is not None:
                    pl = extract_fold_active_interval(f, minfo, tp, outer_vars)
                    if pl is not None:
                        plans.append(pl)

    walk(tp.program.body, [])
    return plans


# ============================================================================
# 5. Bean v0.5.2: Hoisted Output-Tile `IfStmt` Activity Analysis for `_lower_par2d`
#    (1-to-1 mirror of `Bean.Verified.AffineTilePred` & `ctaTileSkip_sound`)
# ============================================================================

@dataclass(frozen=True)
class Par2dTileSkipPlan:
    """Analysis result for hoisting a top-level `IfStmt` above a `_lower_par2d` MMA/FMA K-loop.

    - `mode == "affine"`: CTA-uniform closed-form interval check over the `BM x BN` tile box
      `[m_base, m_hi] x [n_base, n_hi]` mirroring `Bean.Verified.checkAffineTileInactive_sound`.
      Zero extra memory traffic, zero barriers!
    - `mode == "ballot"`: Data-dependent predicate; `_lower_par2d` emits a pre-loop cooperative
      check across the `BM x BN` tile reduced via hardware `__syncthreads_or` (`KCtaAny`).
    """
    mode: str                                   # "affine" | "ballot"
    cond_expr: Expr
    lean_affine_pred: Optional[str] = None      # Lean `AffineTilePred` term when mode == "affine"
    # List of conjuncts `(kind, c_kexpr_or_none)` evaluated over `(m_lo, m_hi, n_lo, n_hi)`
    affine_tree: Optional[Tuple[object, ...]] = None

    def build_cta_active_kexpr(
        self,
        m_lo: KExpr,
        m_hi: KExpr,
        n_lo: KExpr,
        n_hi: KExpr,
    ) -> Optional[KExpr]:
        """Return a CTA-uniform `bool` KExpr that is `false` ONLY when the entire tile box
        `[m_lo, m_hi] x [n_lo, n_hi]` is provably inactive (sound over-approximation)."""
        if self.mode != "affine" or self.affine_tree is None:
            return None

        def _eval_not_inactive(node: Tuple[object, ...]) -> KExpr:
            tag = node[0]
            if tag == "mGeN":
                # Inactive iff m_hi < n_lo  => active iff m_hi >= n_lo
                return KBinOp(">=", m_hi, n_lo)
            if tag == "mGtN":
                # Inactive iff m_hi <= n_lo => active iff m_hi > n_lo
                return KBinOp(">", m_hi, n_lo)
            if tag == "mLeN":
                # Inactive iff m_lo > n_hi  => active iff m_lo <= n_hi
                return KBinOp("<=", m_lo, n_hi)
            if tag == "mLtN":
                # Inactive iff m_lo >= n_hi => active iff m_lo < n_hi
                return KBinOp("<", m_lo, n_hi)
            if tag == "mLt":
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp("<", m_lo, c)
            if tag == "mLe":
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp("<=", m_lo, c)
            if tag == "mGe":
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp(">=", m_hi, c)
            if tag == "mGt":
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp(">", m_hi, c)
            if tag == "nLt":
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp("<", n_lo, c)
            if tag == "nLe":
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp("<=", n_lo, c)
            if tag == "nGe":
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp(">=", n_hi, c)
            if tag == "nGt":
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp(">", n_hi, c)
            if tag == "mSubNGe":
                # m - n >= c => max(m - n) = m_hi - n_lo >= c
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp(">=", KBinOp("-", m_hi, n_lo), c)
            if tag == "mSubNLe":
                # m - n <= c => min(m - n) = m_lo - n_hi <= c
                c = node[1]
                assert isinstance(c, KExpr)
                return KBinOp("<=", KBinOp("-", m_lo, n_hi), c)
            if tag == "and":
                return KBinOp("&&", _eval_not_inactive(node[1]), _eval_not_inactive(node[2]))  # type: ignore[arg-type]
            if tag == "or":
                return KBinOp("||", _eval_not_inactive(node[1]), _eval_not_inactive(node[2]))  # type: ignore[arg-type]
            return KLit(True, "bool")

        return _eval_not_inactive(self.affine_tree)


def analyze_par2d_if_tile_skip(
    cond: Expr,
    m_var: str,
    n_var: str,
    uniform_vars: Set[str],
) -> Par2dTileSkipPlan:
    """Analyze a top-level `IfStmt` condition inside `_lower_par2d` for hoisted CTA tile skipping.

    Recognizes arbitrary affine 2D predicates over `(m_var, n_var)` and CTA-uniform dims/scalars
    (mirroring `Bean.Verified.checkAffineTileInactive_sound`), and falls back cleanly to a
    pre-loop CTA-uniform warp-ballot (`__syncthreads_or`) check for data-dependent masks.
    """
    def _extract_lin(e: Expr) -> Optional[Tuple[int, int, Optional[KExpr], Optional[int]]]:
        """Represent affine expr as `(a*m + b*n + c_kexpr)` with optional constant int `c_const`."""
        if isinstance(e, NumLit) and e.value == int(e.value):
            iv = int(e.value)
            return (0, 0, KLit(iv, "i32"), iv)
        if isinstance(e, VarRef):
            if e.name == m_var:
                return (1, 0, KLit(0, "i32"), 0)
            if e.name == n_var:
                return (0, 1, KLit(0, "i32"), 0)
            if e.name in uniform_vars:
                return (0, 0, KVar(e.name), None)
            return None
        if isinstance(e, UnaryOp) and e.op == "-":
            sub = _extract_lin(e.arg)
            if sub is None:
                return None
            a, b, ck, cc = sub
            assert ck is not None
            return (-a, -b, KUnOp("-", ck) if cc != 0 else KLit(0, "i32"), (-cc if cc is not None else None))
        if isinstance(e, BinOp) and e.op in ("+", "-"):
            ls = _extract_lin(e.lhs)
            rs = _extract_lin(e.rhs)
            if ls is None or rs is None:
                return None
            la, lb, lck, lcc = ls
            ra, rb, rck, rcc = rs
            assert lck is not None and rck is not None
            if e.op == "+":
                na, nb = la + ra, lb + rb
                if lcc == 0:
                    nck, ncc = rck, rcc
                elif rcc == 0:
                    nck, ncc = lck, lcc
                elif lcc is not None and rcc is not None:
                    ncc = lcc + rcc
                    nck = KLit(ncc, "i32")
                else:
                    nck, ncc = KBinOp("+", lck, rck), None
                return (na, nb, nck, ncc)
            na, nb = la - ra, lb - rb
            if rcc == 0:
                nck, ncc = lck, lcc
            elif lcc is not None and rcc is not None:
                ncc = lcc - rcc
                nck = KLit(ncc, "i32")
            else:
                nck, ncc = KBinOp("-", lck, rck), None
            return (na, nb, nck, ncc)
        return None

    def _to_affine_tree(e: Expr) -> Optional[Tuple[Tuple[object, ...], Optional[str]]]:
        if isinstance(e, BinOp) and e.op == "&&":
            lt = _to_affine_tree(e.lhs)
            rt = _to_affine_tree(e.rhs)
            if lt is not None and rt is not None:
                lean_s = f"(AffineTilePred.andP {lt[1]} {rt[1]})" if (lt[1] and rt[1]) else None
                return (("and", lt[0], rt[0]), lean_s)
            # Even if only one conjunct is affine, a false conjunct still proves the whole `&&` inactive!
            if lt is not None:
                return lt
            if rt is not None:
                return rt
            return None
        if isinstance(e, BinOp) and e.op == "||":
            lt = _to_affine_tree(e.lhs)
            rt = _to_affine_tree(e.rhs)
            if lt is not None and rt is not None:
                lean_s = f"(AffineTilePred.orP {lt[1]} {rt[1]})" if (lt[1] and rt[1]) else None
                return (("or", lt[0], rt[0]), lean_s)
            return None
        if isinstance(e, BinOp) and e.op in (">=", ">", "<=", "<"):
            diff = _extract_lin(BinOp("-", e.lhs, e.rhs))
            if diff is None:
                return None
            a, b, ck, cc = diff
            assert ck is not None
            # Normalized inequality: a*m + b*n + c OP 0  <=>  a*m + b*n OP -c
            neg_c = KLit(-cc, "i32") if cc is not None else KUnOp("-", ck)
            neg_cc = -cc if cc is not None else None
            op = e.op
            # Flip sign so primary coeff is +1 when possible
            if a == -1 and b == 0:
                a, neg_c, neg_cc = 1, ck, cc
                op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[op]
            elif a == 0 and b == -1:
                b, neg_c, neg_cc = 1, ck, cc
                op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[op]
            elif a == -1 and b == 1:
                a, b, neg_c, neg_cc = 1, -1, ck, cc
                op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[op]

            if a == 1 and b == -1:
                # m - n OP neg_c
                if neg_cc == 0:
                    if op == ">=":
                        return (("mGeN",), "AffineTilePred.mGeN")
                    if op == ">":
                        return (("mGtN",), "(AffineTilePred.mSubNGe 1)")
                    if op == "<=":
                        return (("mLeN",), "AffineTilePred.mLeN")
                    if op == "<":
                        return (("mLtN",), "(AffineTilePred.mSubNLe (-1))")
                if op == ">=":
                    ls = f"(AffineTilePred.mSubNGe ({neg_cc} : Int))" if neg_cc is not None else None
                    return (("mSubNGe", neg_c), ls)
                if op == ">":
                    c1 = KLit(neg_cc + 1, "i32") if neg_cc is not None else KBinOp("+", neg_c, KLit(1, "i32"))
                    ls = f"(AffineTilePred.mSubNGe ({neg_cc + 1} : Int))" if neg_cc is not None else None
                    return (("mSubNGe", c1), ls)
                if op == "<=":
                    ls = f"(AffineTilePred.mSubNLe ({neg_cc} : Int))" if neg_cc is not None else None
                    return (("mSubNLe", neg_c), ls)
                if op == "<":
                    c1 = KLit(neg_cc - 1, "i32") if neg_cc is not None else KBinOp("-", neg_c, KLit(1, "i32"))
                    ls = f"(AffineTilePred.mSubNLe ({neg_cc - 1} : Int))" if neg_cc is not None else None
                    return (("mSubNLe", c1), ls)
            if a == 1 and b == 0:
                if op == "<":
                    return (("mLt", neg_c), f"(AffineTilePred.mLt ({neg_cc} : Int))" if neg_cc is not None else None)
                if op == "<=":
                    return (("mLe", neg_c), None)
                if op == ">=":
                    return (("mGe", neg_c), f"(AffineTilePred.mGe ({neg_cc} : Int))" if neg_cc is not None else None)
                if op == ">":
                    return (("mGt", neg_c), None)
            if a == 0 and b == 1:
                if op == "<":
                    return (("nLt", neg_c), f"(AffineTilePred.nLt ({neg_cc} : Int))" if neg_cc is not None else None)
                if op == "<=":
                    return (("nLe", neg_c), None)
                if op == ">=":
                    return (("nGe", neg_c), f"(AffineTilePred.nGe ({neg_cc} : Int))" if neg_cc is not None else None)
                if op == ">":
                    return (("nGt", neg_c), None)
        return None

    res = _to_affine_tree(cond)
    if res is not None:
        return Par2dTileSkipPlan(mode="affine", cond_expr=cond, lean_affine_pred=res[1], affine_tree=res[0])
    return Par2dTileSkipPlan(mode="ballot", cond_expr=cond)
