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


def _parse_sym_pred(
    cond: Expr, fold_var: str, allowed_int_vars: Set[str]
) -> Tuple[SymPred, Optional[Expr]]:
    """Parse boolean AST `cond` into `(SymPred, optional_runtime_full_guard)`.

    For disjunctions like `causal == 0 || kv <= q`, where one branch is invariant in `fold_var`
    (a runtime flag) and the other branch yields a non-trivial affine interval, returns the
    tight `SymPred` (`kv <= q`) paired with `runtime_full_guard = (causal == 0)`.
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
        # Canonicalize `fold_var OP aff` or `aff OP fold_var`
        # Also handle `fold_var + c OP aff` -> `fold_var OP aff - c`!
        def _split_var_side(expr: Expr) -> Optional[int]:
            """If `expr` is `fold_var + k` or `fold_var - k`, return `k`, else None."""
            if isinstance(expr, VarRef) and expr.name == fold_var:
                return 0
            if isinstance(expr, BinOp) and expr.op in ("+", "-"):
                if isinstance(expr.lhs, VarRef) and expr.lhs.name == fold_var and isinstance(expr.rhs, NumLit) and expr.rhs.value == int(expr.rhs.value):
                    k = int(expr.rhs.value)
                    return k if expr.op == "+" else -k
                if expr.op == "+" and isinstance(expr.rhs, VarRef) and expr.rhs.name == fold_var and isinstance(expr.lhs, NumLit) and expr.lhs.value == int(expr.lhs.value):
                    return int(expr.lhs.value)
            return None

        def _shift_aff(a: SymAff, shift: int) -> SymAff:
            if shift == 0:
                return a
            if a.kind == "const":
                return SymAff("const", val=a.val - shift)
            if shift > 0:
                return SymAff("sub", lhs=a, rhs=SymAff("const", val=shift))
            return SymAff("add", lhs=a, rhs=SymAff("const", val=-shift))

        l_shift = _split_var_side(cond.lhs)
        if l_shift is not None:
            ra = _parse_sym_aff(cond.rhs, fold_var, allowed_int_vars)
            if ra is not None:
                eff = _shift_aff(ra, l_shift)
                kind_map = {"<=": "varLe", "<": "varLt", ">=": "varGe", ">": "varGt", "==": "varEq"}
                return (SymPred(kind_map[cond.op], aff=eff), None)

        r_shift = _split_var_side(cond.rhs)
        if r_shift is not None:
            la = _parse_sym_aff(cond.lhs, fold_var, allowed_int_vars)
            if la is not None:
                eff = _shift_aff(la, r_shift)
                flip_map = {"<=": "varGe", "<": "varGt", ">=": "varLe", ">": "varLt", "==": "varEq"}
                return (SymPred(flip_map[cond.op], aff=eff), None)

    return (SymPred("opaque"), None)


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
        hi = bnd if (ia.hi == bnd or ib.hi == bnd) else SymBound("max", a=ia.hi, b=ib.hi)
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
            out: List[SymInterval] = []
            for iv in ua + ub:
                if iv != empty and iv not in out:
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
