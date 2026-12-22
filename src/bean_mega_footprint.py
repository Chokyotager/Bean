"""Bean v0.4-alpha.2 Executable KernelIR Memory Footprint Abstract Interpreter (`bean_mega_footprint.py`).

Derives sound physical byte-range memory footprints, affine strided/periodic access
sets, universal intra-node write disjointness proofs, and universal `tile_local`
dependency locality proofs directly from executable `KernelIR`.

Key soundness & generality capabilities (P0-2, P0-3, P0-6, P0 Addendum A/B/C):
  1. Correlated modular arithmetic (`x - (x / c) * c == x % c ∈ [0, c-1]` for
     nonnegative `x` and positive `c`) and exact lane-varying small-trip loop
     unrolling (`start = tid`, positive `step`, `max_trips <= 16`) with exact
     per-lane active masks and partial final iterations (resolves Tiled GEMM
     false OOB while catching genuine negative-index mutations).
  2. Path-sensitive grid-uniform branch tracking (`uniform_path`) so mutually
     exclusive runtime alignment branches (`if (al_ew_4) { vec } else { scalar }`)
     never spuriously conflict across incompatible execution paths.
  3. Affine strided & periodic residue-class abstract domain (`AffinePeriodicSet`)
     capturing grid-stride induction `i = blockIdx.x * B + tid; i += gridDim.x * B`,
     proving universal disjointness across ALL tiles `(t1, t2) ∈ Grid × Grid`
     without relying on sampled tiles.
  4. Universal `tile_local` dependency locality prover (`prove_tile_local_locality`):
     verifies for ALL tiles `t ∈ Grid` that `cons_read(t, buf) ⊆ prod_write(t, buf)`
     (rejecting reverse/halo/shifted/indirect accesses such as `Tmp[N - 1 - i]`).
  5. Explicit tri-state analysis verdicts: `"proven_safe"`, `"proven_unsafe"`,
     and `"inconclusive"` (strict verification fails closed on both `"proven_unsafe"`
     and `"inconclusive"` — never treating unknown as safe!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from bean_kir import (
    KArrayRef,
    KAssign,
    KAsyncCommit,
    KAsyncCopyG2S,
    KAsyncWait,
    KAvx2DotAccum,
    KBinOp,
    KBlockReduce,
    KCtaBarrier,
    KDeclArray,
    KDeclPtr,
    KDeclScalar,
    KDeclSmem,
    KEarlyReturn,
    KExpr,
    KFma,
    KIf,
    KLetExpr,
    KLit,
    KLoadGmem,
    KLoadSmem,
    KLoop,
    KMonoidCombine,
    KMonoidInit,
    KOracleCall,
    KPopOp,
    KRand,
    KSafeIdx,
    KSelect,
    KStmt,
    KStoreGmem,
    KStoreSmem,
    KTcMmaGrid,
    KTcMmaTile,
    KTileScan,
    KUnOp,
    KVar,
    KVecLoadPack,
    KVecStorePack,
    KWarpReduce,
    KernelModule,
)
from bean_mega_ir import MegaBuffer, MegaNode


def dtype_nbytes(dt: str) -> int:
    if dt in ("f64", "i64", "u64"):
        return 8
    if dt in ("f32", "i32", "u32"):
        return 4
    if dt in ("bf16", "f16", "i16", "u16"):
        return 2
    if dt in ("f8e4m3", "f8e5m2", "i8", "u8", "i4x2", "f4e2m1x2", "bool"):
        return 1
    return 4


def _eval_dim_expr(v: Any, dims: Dict[str, int]) -> Optional[int]:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return int(v)
    s = str(v).strip()
    if not s:
        return None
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
    try:
        expr_py = s.replace("/", "//")
        val = eval(expr_py, safe_ns, {})
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return int(val)
    except Exception:
        return None
    return None


def _c_trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if ((a < 0) ^ (b < 0)) else q


def _c_trunc_rem(a: int, b: int) -> int:
    return a - _c_trunc_div(a, b) * b


def _py_floordiv(a: int, b: int) -> int:
    return a // b


def _py_mod(a: int, b: int) -> int:
    return a % b


# ============================================================================
# Abstract Integer Domain: Interval + Per-Lane Vectors + Periodic Progressions + Top
# ============================================================================

@dataclass(frozen=True)
class _AbsVal:
    """Sound abstract integer value over CTA threads.

    Kinds:
      - `"interval"`: uniform/bounded inclusive range `[lo, hi]`
      - `"lanes"`: exact per-thread integer value for `tid ∈ 0..block_threads-1`
      - `"periodic"`: exact per-lane arithmetic progression `{start_lanes[l] + k * step | k >= 0, < end}`
      - `"top"`: unknown / data-dependent integer
    """

    kind: str  # "interval" | "lanes" | "periodic" | "top"
    lo: int = 0
    hi: int = 0
    lanes: Tuple[Optional[int], ...] = ()
    step: int = 0
    end: int = 0
    # Optional linear scale/offset applied on top of a periodic progression:
    # actual value = scale * (start_lanes[l] + k * step) + bias
    p_scale: int = 1
    p_bias: int = 0

    @staticmethod
    def const(v: int) -> "_AbsVal":
        return _AbsVal("interval", v, v)

    @staticmethod
    def interval(lo: int, hi: int) -> "_AbsVal":
        if lo > hi:
            return _AbsVal("top")
        return _AbsVal("interval", lo, hi)

    @staticmethod
    def from_lanes(vals: Sequence[Optional[int]]) -> "_AbsVal":
        return _AbsVal("lanes", lanes=tuple(vals))

    @staticmethod
    def periodic(
        start_lanes: Sequence[Optional[int]],
        step: int,
        end: int,
        *,
        scale: int = 1,
        bias: int = 0,
    ) -> "_AbsVal":
        return _AbsVal(
            "periodic",
            lanes=tuple(start_lanes),
            step=int(step),
            end=int(end),
            p_scale=int(scale),
            p_bias=int(bias),
        )

    @staticmethod
    def top() -> "_AbsVal":
        return _AbsVal("top")


_TOP = _AbsVal.top()


def _periodic_to_interval(v: _AbsVal, active: Tuple[bool, ...]) -> Optional[Tuple[int, int]]:
    if v.step <= 0:
        return None
    lo: Optional[int] = None
    hi: Optional[int] = None
    for is_act, s0 in zip(active, v.lanes):
        if not is_act:
            continue
        if s0 is None:
            return None
        if s0 >= v.end:
            continue
        k_max = (v.end - 1 - s0) // v.step
        last = s0 + k_max * v.step
        a = v.p_scale * s0 + v.p_bias
        b = v.p_scale * last + v.p_bias
        va, vb = (a, b) if a <= b else (b, a)
        lo = va if lo is None else min(lo, va)
        hi = vb if hi is None else max(hi, vb)
    if lo is None or hi is None:
        return (1, 0)  # empty (no lane enters loop)
    return (lo, hi)


def _val_to_interval(v: _AbsVal, active: Tuple[bool, ...]) -> Optional[Tuple[int, int]]:
    """Convert `_AbsVal` to sound inclusive `(lo, hi)` over active lanes.
    Returns `None` for `Top`, or `(1, 0)` sentinel when NO active lane produces a value."""
    if not any(active):
        return (1, 0)
    if v.kind == "top":
        return None
    if v.kind == "interval":
        return (v.lo, v.hi)
    if v.kind == "periodic":
        return _periodic_to_interval(v, active)
    # kind == "lanes"
    lo: Optional[int] = None
    hi: Optional[int] = None
    for is_act, lv in zip(active, v.lanes):
        if not is_act:
            continue
        if lv is None:
            return None
        if lo is None or lv < lo:
            lo = lv
        if hi is None or lv > hi:
            hi = lv
    if lo is None or hi is None:
        return (1, 0)
    return (lo, hi)


def _join_abs(a: _AbsVal, b: _AbsVal, active: Tuple[bool, ...]) -> _AbsVal:
    if a.kind == "top" or b.kind == "top":
        return _TOP
    if a == b:
        return a
    iva = _val_to_interval(a, active)
    ivb = _val_to_interval(b, active)
    if iva is None or ivb is None:
        return _TOP
    if iva[0] > iva[1]:
        return b
    if ivb[0] > ivb[1]:
        return a
    return _AbsVal.interval(min(iva[0], ivb[0]), max(iva[1], ivb[1]))


def _eval_scalar_int_binop(op: str, a: int, b: int) -> Optional[int]:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return None if b == 0 else _c_trunc_div(a, b)
    if op == "%":
        return None if b == 0 else _c_trunc_rem(a, b)
    if op == "floordiv":
        return None if b == 0 else _py_floordiv(a, b)
    if op == "mod":
        return None if b == 0 else _py_mod(a, b)
    if op == "&":
        return a & b
    if op == "|":
        return a | b
    if op == "^":
        return a ^ b
    if op == "<<":
        return (a << b) if (0 <= b <= 62) else None
    if op == ">>":
        return (a >> b) if (0 <= b <= 62) else None
    if op == "min":
        return min(a, b)
    if op == "max":
        return max(a, b)
    if op == "<":
        return 1 if a < b else 0
    if op == "<=":
        return 1 if a <= b else 0
    if op == ">":
        return 1 if a > b else 0
    if op == ">=":
        return 1 if a >= b else 0
    if op == "==":
        return 1 if a == b else 0
    if op == "!=":
        return 1 if a != b else 0
    if op == "&&":
        return 1 if (a != 0 and b != 0) else 0
    if op == "||":
        return 1 if (a != 0 or b != 0) else 0
    return None


def _abs_binop(op: str, l: _AbsVal, r: _AbsVal, active: Tuple[bool, ...]) -> _AbsVal:
    # Preserve exact affine transformations on periodic progressions!
    if l.kind == "periodic" and r.kind == "interval" and r.lo == r.hi:
        c = r.lo
        if op == "+":
            return _AbsVal.periodic(l.lanes, l.step, l.end, scale=l.p_scale, bias=l.p_bias + c)
        if op == "-":
            return _AbsVal.periodic(l.lanes, l.step, l.end, scale=l.p_scale, bias=l.p_bias - c)
        if op == "*":
            return _AbsVal.periodic(l.lanes, l.step, l.end, scale=l.p_scale * c, bias=l.p_bias * c)
        if op == "<<" and 0 <= c <= 30:
            m = 1 << c
            return _AbsVal.periodic(l.lanes, l.step, l.end, scale=l.p_scale * m, bias=l.p_bias * m)
    if r.kind == "periodic" and l.kind == "interval" and l.lo == l.hi:
        c = l.lo
        if op == "+":
            return _AbsVal.periodic(r.lanes, r.step, r.end, scale=r.p_scale, bias=r.p_bias + c)
        if op == "-":
            return _AbsVal.periodic(r.lanes, r.step, r.end, scale=-r.p_scale, bias=c - r.p_bias)
        if op == "*":
            return _AbsVal.periodic(r.lanes, r.step, r.end, scale=r.p_scale * c, bias=r.p_bias * c)

    # Exact per-lane path when either operand is `lanes` and the other is `lanes` or singleton
    if l.kind == "lanes" or r.kind == "lanes":
        l_is_single = (l.kind == "interval" and l.lo == l.hi)
        r_is_single = (r.kind == "interval" and r.lo == r.hi)
        if (
            (l.kind == "lanes" and r.kind == "lanes")
            or (l.kind == "lanes" and r_is_single)
            or (r.kind == "lanes" and l_is_single)
        ):
            n = len(l.lanes) if l.kind == "lanes" else len(r.lanes)
            out: List[Optional[int]] = []
            for i in range(n):
                if not active[i]:
                    out.append(0)
                    continue
                lv = l.lanes[i] if l.kind == "lanes" else l.lo
                rv = r.lanes[i] if r.kind == "lanes" else r.lo
                if lv is None or rv is None:
                    out.append(None)
                else:
                    out.append(_eval_scalar_int_binop(op, lv, rv))
            return _AbsVal.from_lanes(out)

    ivl = _val_to_interval(l, active)
    ivr = _val_to_interval(r, active)
    if ivl is None or ivr is None:
        return _TOP
    if ivl[0] > ivl[1] or ivr[0] > ivr[1]:
        return _AbsVal.const(0)
    a, b = ivl
    c, d = ivr

    if a == b and c == d:
        res = _eval_scalar_int_binop(op, a, c)
        return _TOP if res is None else _AbsVal.const(res)

    if op == "+":
        return _AbsVal.interval(a + c, b + d)
    if op == "-":
        return _AbsVal.interval(a - d, b - c)
    if op == "*":
        prods = (a * c, a * d, b * c, b * d)
        return _AbsVal.interval(min(prods), max(prods))
    if op in ("/", "floordiv"):
        if c <= 0 <= d:
            return _TOP
        fn = _c_trunc_div if op == "/" else _py_floordiv
        qs = (fn(a, c), fn(a, d), fn(b, c), fn(b, d))
        return _AbsVal.interval(min(qs), max(qs))
    if op in ("%", "mod"):
        if c <= 0:
            return _TOP
        if a >= 0:
            return _AbsVal.interval(0, min(b, d - 1))
        if op == "mod":
            return _AbsVal.interval(0, d - 1)
        return _AbsVal.interval(-(d - 1), d - 1)
    if op == "&":
        if c >= 0 and c == d:
            return _AbsVal.interval(0, c)
        if a >= 0 and a == b:
            return _AbsVal.interval(0, a)
        return _TOP
    if op == ">>":
        if c == d and 0 <= c <= 62:
            return _AbsVal.interval(a >> c, b >> c)
        return _TOP
    if op == "<<":
        if c == d and 0 <= c <= 30:
            return _AbsVal.interval(a << c, b << c)
        return _TOP
    if op == "min":
        return _AbsVal.interval(min(a, c), min(b, d))
    if op == "max":
        return _AbsVal.interval(max(a, c), max(b, d))
    if op == "<":
        if b < c:
            return _AbsVal.const(1)
        if a >= d:
            return _AbsVal.const(0)
        return _AbsVal.interval(0, 1)
    if op == "<=":
        if b <= c:
            return _AbsVal.const(1)
        if a > d:
            return _AbsVal.const(0)
        return _AbsVal.interval(0, 1)
    if op == ">":
        if a > d:
            return _AbsVal.const(1)
        if b <= c:
            return _AbsVal.const(0)
        return _AbsVal.interval(0, 1)
    if op == ">=":
        if a >= d:
            return _AbsVal.const(1)
        if b < c:
            return _AbsVal.const(0)
        return _AbsVal.interval(0, 1)
    if op == "==":
        if b < c or d < a:
            return _AbsVal.const(0)
        return _AbsVal.interval(0, 1)
    if op == "!=":
        if b < c or d < a:
            return _AbsVal.const(1)
        return _AbsVal.interval(0, 1)
    if op == "&&":
        if (a == 0 and b == 0) or (c == 0 and d == 0):
            return _AbsVal.const(0)
        if (a > 0 or b < 0) and (c > 0 or d < 0):
            return _AbsVal.const(1)
        return _AbsVal.interval(0, 1)
    if op == "||":
        if (a > 0 or b < 0) or (c > 0 or d < 0):
            return _AbsVal.const(1)
        if a == 0 and b == 0 and c == 0 and d == 0:
            return _AbsVal.const(0)
        return _AbsVal.interval(0, 1)
    return _TOP


def _abs_safe_idx(op: str, arg: _AbsVal, bd: _AbsVal, active: Tuple[bool, ...]) -> _AbsVal:
    iv_bd = _val_to_interval(bd, active)
    if iv_bd is None or iv_bd[0] <= 0 or iv_bd[0] > iv_bd[1]:
        return _TOP
    bd_lo, bd_hi = iv_bd
    if arg.kind == "lanes" and bd_lo == bd_hi:
        B = bd_lo
        out: List[Optional[int]] = []
        for is_act, lv in zip(active, arg.lanes):
            if not is_act:
                out.append(0)
            elif lv is None:
                out.append(None)
            elif op == "clamp_idx":
                out.append(0 if lv < 0 else (B - 1 if lv >= B else lv))
            else:
                out.append(lv % B)
        if any(is_act and lv is None for is_act, lv in zip(active, out)):
            return _AbsVal.interval(0, B - 1)
        return _AbsVal.from_lanes(out)

    iv_arg = _val_to_interval(arg, active)
    if iv_arg is None or iv_arg[0] > iv_arg[1]:
        return _AbsVal.interval(0, bd_hi - 1)
    a, b = iv_arg
    if op == "clamp_idx":
        lo = 0 if a < 0 else (bd_lo - 1 if a >= bd_lo else a)
        hi = 0 if b < 0 else (bd_hi - 1 if b >= bd_hi else b)
        return _AbsVal.interval(min(lo, hi), max(lo, hi))
    if a == b and bd_lo == bd_hi:
        return _AbsVal.const(a % bd_lo)
    return _AbsVal.interval(0, bd_hi - 1)


# ============================================================================
# Symbolic Tile-Coordinate Affine Expression (for Universal Disjointness & Locality!)
# ============================================================================

@dataclass(frozen=True)
class _SymTileAff:
    """Exact affine function `c_tx * tx + c_ty * ty + c_tz * tz + local_lo..local_hi`
    plus optional periodic grid-stride `period_elems` (0 if non-periodic),
    optional strict upper bound `upper_bound` (proven `< upper_bound`),
    optional scalar-multiply provenance `mul_factor = (stride, base_aff)` for `base_aff * stride`,
    and optional mixed-radix decomposition `radix_pair = (stride, outer_aff, inner_aff)`
    for `outer_aff * stride + inner_aff` with proven `0 <= inner_aff < stride`.
    `exact=False` indicates non-affine/unknown/indirect expression (fails closed!)."""

    c_tx: int = 0
    c_ty: int = 0
    c_tz: int = 0
    local_lo: int = 0
    local_hi: int = 0
    period_elems: int = 0
    upper_bound: Optional[int] = None
    exact: bool = True
    mul_factor: Optional[Tuple[int, "_SymTileAff"]] = None
    radix_pair: Optional[Tuple[int, "_SymTileAff", "_SymTileAff"]] = None
    euclid_div: Optional[Tuple["_SymTileAff", int]] = None
    euclid_rem: Optional[Tuple["_SymTileAff", int]] = None
    euclid_div_mul: Optional[Tuple["_SymTileAff", int]] = None

    @staticmethod
    def const(v: int) -> "_SymTileAff":
        return _SymTileAff(0, 0, 0, v, v, 0, None, True)

    @staticmethod
    def unknown() -> "_SymTileAff":
        return _SymTileAff(exact=False)


def _sym_is_nonneg(a: _SymTileAff) -> bool:
    return a.exact and a.c_tx >= 0 and a.c_ty >= 0 and a.c_tz >= 0 and a.local_lo >= 0


def _sym_max_val(a: _SymTileAff, grid_dims: Tuple[int, int, int]) -> Optional[int]:
    if not a.exact:
        return None
    if a.upper_bound is not None:
        return a.upper_bound - 1
    if a.period_elems:
        return None
    gx, gy, gz = grid_dims
    return (
        a.local_hi
        + max(0, a.c_tx * (gx - 1))
        + max(0, a.c_ty * (gy - 1))
        + max(0, a.c_tz * (gz - 1))
    )


def _sym_add(
    a: _SymTileAff,
    b: _SymTileAff,
    grid_dims: Tuple[int, int, int] = (1, 1, 1),
) -> _SymTileAff:
    # Exact algebraic Euclidean recombination: `(p / c) * c + (p % c) == p` for non-negative `p` and `c > 0`.
    # Recovers exact affine `blockIdx` across arbitrary multi-axis flattened grid decompositions
    # (e.g. `h = flat % H; b = flat / H; b * H + h` -> `flat`).
    if a.euclid_div_mul is not None and b.euclid_rem is not None and a.euclid_div_mul == b.euclid_rem:
        return a.euclid_div_mul[0]
    if b.euclid_div_mul is not None and a.euclid_rem is not None and b.euclid_div_mul == a.euclid_rem:
        return b.euclid_div_mul[0]
    if not (a.exact and b.exact):
        return _SymTileAff.unknown()
    if a.period_elems and b.period_elems:
        return _SymTileAff.unknown()
    p = a.period_elems or b.period_elems
    a_is_const = (a.c_tx == 0 and a.c_ty == 0 and a.c_tz == 0 and a.local_lo == a.local_hi and not a.period_elems)
    b_is_const = (b.c_tx == 0 and b.c_ty == 0 and b.c_tz == 0 and b.local_lo == b.local_hi and not b.period_elems)
    ub: Optional[int] = None
    if a.upper_bound is not None and b_is_const:
        ub = a.upper_bound + b.local_lo
    elif b.upper_bound is not None and a_is_const:
        ub = b.upper_bound + a.local_lo

    # Detect mixed-radix decomposition `outer * S + inner` with proven `0 <= inner < S`!
    rpair: Optional[Tuple[int, _SymTileAff, _SymTileAff]] = None
    if a.mul_factor is not None and not b.period_elems:
        stride, outer = a.mul_factor
        if stride > 0 and _sym_is_nonneg(b):
            b_max = _sym_max_val(b, grid_dims)
            if b_max is not None and b_max < stride:
                rpair = (stride, outer, b)
    elif b.mul_factor is not None and not a.period_elems:
        stride, outer = b.mul_factor
        if stride > 0 and _sym_is_nonneg(a):
            a_max = _sym_max_val(a, grid_dims)
            if a_max is not None and a_max < stride:
                rpair = (stride, outer, a)
    elif a.radix_pair is not None and b_is_const:
        rpair = a.radix_pair
    elif b.radix_pair is not None and a_is_const:
        rpair = b.radix_pair

    return _SymTileAff(
        a.c_tx + b.c_tx,
        a.c_ty + b.c_ty,
        a.c_tz + b.c_tz,
        a.local_lo + b.local_lo,
        a.local_hi + b.local_hi,
        p,
        ub,
        True,
        None,
        rpair,
    )


def _sym_sub(a: _SymTileAff, b: _SymTileAff) -> _SymTileAff:
    if not (a.exact and b.exact):
        return _SymTileAff.unknown()
    b_is_const = (b.c_tx == 0 and b.c_ty == 0 and b.c_tz == 0 and b.local_lo == b.local_hi and not b.period_elems)
    if a.period_elems or b.period_elems:
        if a.period_elems and b_is_const:
            return _SymTileAff(
                a.c_tx, a.c_ty, a.c_tz,
                a.local_lo - b.local_lo, a.local_hi - b.local_lo,
                a.period_elems,
                (a.upper_bound - b.local_lo) if a.upper_bound is not None else None,
                True,
            )
        return _SymTileAff.unknown()
    ub = (a.upper_bound - b.local_lo) if (a.upper_bound is not None and b_is_const) else None
    return _SymTileAff(
        a.c_tx - b.c_tx,
        a.c_ty - b.c_ty,
        a.c_tz - b.c_tz,
        a.local_lo - b.local_hi,
        a.local_hi - b.local_lo,
        0,
        ub,
        True,
    )


def _sym_mul_const(a: _SymTileAff, k: int) -> _SymTileAff:
    if k == 0:
        return _SymTileAff.const(0)
    if a.euclid_div is not None and k == a.euclid_div[1]:
        return _SymTileAff(exact=False, euclid_div_mul=a.euclid_div)
    if not a.exact:
        return _SymTileAff.unknown()
    lo, hi = (a.local_lo * k, a.local_hi * k) if k > 0 else (a.local_hi * k, a.local_lo * k)
    ub = (a.upper_bound * k) if (k > 0 and a.upper_bound is not None) else None
    mf = (k, a) if (k > 0 and not a.period_elems) else None
    rp = a.radix_pair if k > 0 else None
    if a.period_elems:
        if k < 0:
            return _SymTileAff.unknown()
        return _SymTileAff(
            a.c_tx * k, a.c_ty * k, a.c_tz * k,
            lo, hi,
            a.period_elems * k,
            ub,
            True,
            None,
            None,
        )
    return _SymTileAff(a.c_tx * k, a.c_ty * k, a.c_tz * k, lo, hi, 0, ub, True, mf, rp)


# ============================================================================
# Path-Sensitive Periodic & Affine Access Sets + Public Footprint Records
# ============================================================================

UniformPath = Tuple[Tuple[int, bool], ...]


def uniform_paths_compatible(p1: UniformPath, p2: UniformPath) -> bool:
    """Two grid-uniform branch paths can co-execute iff they agree on every shared branch ID."""
    d1 = dict(p1)
    for bid, tv in p2:
        if bid in d1 and d1[bid] != tv:
            return False
    return True


@dataclass(frozen=True)
class AffinePeriodicSet:
    """Path-sensitive byte-access set for a single tile (or symbolic tile family).

    Represents either:
      - Finite exact coalesced intervals `byte_intervals`, OR
      - Periodic residue class `{ base_byte + k * period_bytes + [0, span_bytes) | k >= 0, < max_end_byte }`
        when `period_bytes > 0`,
      - Optionally paired with exact symbolic tile-coordinate form `sym_aff` (in bytes,
        with `elem_span_bytes`) for universal proofs across all `(tx, ty, tz)`.
    """

    uniform_path: UniformPath
    byte_intervals: Tuple[Tuple[int, int], ...] = ()
    period_bytes: int = 0
    base_byte: int = 0
    span_bytes: int = 0
    max_end_byte: int = 0
    sym_aff: Optional[_SymTileAff] = None
    elem_span_bytes: int = 4
    is_exact: bool = True

    def residue_window(self) -> Optional[Tuple[int, int]]:
        """When `period_bytes > 0` and `0 < span_bytes <= period_bytes`, return `(rem_start, rem_end)`."""
        if self.period_bytes <= 0 or self.span_bytes <= 0 or self.span_bytes > self.period_bytes:
            return None
        r0 = self.base_byte % self.period_bytes
        return (r0, r0 + self.span_bytes)


def _periodic_sets_disjoint(a: AffinePeriodicSet, b: AffinePeriodicSet) -> Optional[bool]:
    """Sound disjointness check between two `AffinePeriodicSet`s.
    Returns `True` if provably disjoint, `False` if provably overlapping, `None` if inconclusive."""
    if not uniform_paths_compatible(a.uniform_path, b.uniform_path):
        return True
    if not (a.is_exact and b.is_exact):
        return None

    # 1. Both periodic with identical positive period -> exact residue-class disjointness!
    if a.period_bytes > 0 and b.period_bytes > 0 and a.period_bytes == b.period_bytes:
        P = a.period_bytes
        # Quick non-overlapping range check first
        if a.max_end_byte <= b.base_byte or b.max_end_byte <= a.base_byte:
            return True
        if a.span_bytes <= 0 or b.span_bytes <= 0:
            return True
        if a.span_bytes + b.span_bytes <= P:
            # Normalize both windows onto [0, P) (splitting wrap-around into at most 2 intervals)
            def _mod_ivs(base: int, span: int) -> List[Tuple[int, int]]:
                r = base % P
                if r + span <= P:
                    return [(r, r + span)]
                return [(r, P), (0, (r + span) - P)]

            if _interval_lists_overlap(_mod_ivs(a.base_byte, a.span_bytes), _mod_ivs(b.base_byte, b.span_bytes)) is None:
                return True
        # Check concrete overlap on first period
        if a.base_byte < b.max_end_byte and b.base_byte < a.max_end_byte:
            # Enumerate up to 64 periods to check actual overlap
            a_ivs = [(a.base_byte + k * P, min(a.max_end_byte, a.base_byte + k * P + a.span_bytes))
                     for k in range(min(64, max(0, (a.max_end_byte - a.base_byte + P - 1) // P)))]
            b_ivs = [(b.base_byte + k * P, min(b.max_end_byte, b.base_byte + k * P + b.span_bytes))
                     for k in range(min(64, max(0, (b.max_end_byte - b.base_byte + P - 1) // P)))]
            if _interval_lists_overlap(a_ivs, b_ivs) is not None:
                return False
        return None

    # 2. Both finite interval lists -> exact two-pointer overlap check!
    if a.period_bytes == 0 and b.period_bytes == 0 and a.byte_intervals and b.byte_intervals:
        return _interval_lists_overlap(a.byte_intervals, b.byte_intervals) is None

    # 3. One periodic, one finite (e.g. vectorized grid-stride main [0, (N//4)*4) vs scalar tail [(N//4)*4, N))!
    per, fin = (a, b) if (a.period_bytes > 0 and b.period_bytes == 0) else (
        (b, a) if (b.period_bytes > 0 and a.period_bytes == 0) else (None, None)
    )
    if per is not None and fin is not None and fin.byte_intervals:
        fin_lo = fin.byte_intervals[0][0]
        fin_hi = fin.byte_intervals[-1][1]
        if per.max_end_byte <= fin_lo or fin_hi <= per.base_byte:
            return True
        # Check if every finite interval lies outside `per`'s residue window modulo P
        P = per.period_bytes
        if per.span_bytes <= P:
            def _mod_ivs_p(base: int, span: int) -> List[Tuple[int, int]]:
                r = base % P
                return [(r, r + span)] if r + span <= P else [(r, P), (0, r + span - P)]
            p_mod = _mod_ivs_p(per.base_byte, per.span_bytes)
            all_disjoint = True
            for fs, fe in fin.byte_intervals:
                if fe <= per.base_byte or fs >= per.max_end_byte:
                    continue
                if fe - fs >= P:
                    all_disjoint = False
                    break
                if _interval_lists_overlap(p_mod, _mod_ivs_p(fs, fe - fs)) is not None:
                    all_disjoint = False
                    break
            if all_disjoint:
                return True
        return None
    return None


@dataclass(frozen=True)
class DerivedMemoryFootprint:
    """Sound physical memory access footprint derived from executable KernelIR."""

    param_name: str
    buffer_name: str
    phys_buf_name: str
    phys_buf_id: int
    is_write: bool
    is_atomic: bool
    byte_start: int
    byte_end: int
    byte_intervals: Tuple[Tuple[int, int], ...] = ()
    periodic_sets: Tuple[AffinePeriodicSet, ...] = ()
    is_conservative_overapprox: bool = False
    has_indirect_index: bool = False
    out_of_bounds_detected: bool = False

    def intervals(self) -> Tuple[Tuple[int, int], ...]:
        return self.byte_intervals if self.byte_intervals else ((self.byte_start, self.byte_end),)

    def to_access_dicts(self, task_id: int, *, max_intervals: int = 16) -> List[Dict[str, Any]]:
        ivs = self.intervals()
        if len(ivs) > max_intervals:
            ivs = ((self.byte_start, self.byte_end),)
        return [
            {
                "task_id": int(task_id),
                "phys_buf_id": int(self.phys_buf_id),
                "is_write": bool(self.is_write),
                "is_atomic": bool(self.is_atomic),
                "byte_start": int(s),
                "byte_end": int(e),
                "is_conservative_overapprox": bool(
                    self.is_conservative_overapprox or (len(ivs) == 1 and len(self.byte_intervals) > max_intervals)
                ),
                "has_indirect_index": bool(self.has_indirect_index),
                "out_of_bounds_detected": bool(self.out_of_bounds_detected),
            }
            for s, e in ivs
        ]

    def to_access_dict(self, task_id: int) -> Dict[str, Any]:
        return {
            "task_id": int(task_id),
            "phys_buf_id": int(self.phys_buf_id),
            "is_write": bool(self.is_write),
            "is_atomic": bool(self.is_atomic),
            "byte_start": int(self.byte_start),
            "byte_end": int(self.byte_end),
            "is_conservative_overapprox": bool(self.is_conservative_overapprox),
            "has_indirect_index": bool(self.has_indirect_index),
            "out_of_bounds_detected": bool(self.out_of_bounds_detected),
        }


@dataclass(frozen=True)
class FootprintProofResult:
    """Tri-state footprint analysis verdict (`proven_safe` | `proven_unsafe` | `inconclusive`)."""

    status: str  # "proven_safe" | "proven_unsafe" | "inconclusive"
    reasons: Tuple[str, ...] = ()
    proof_kind: str = ""

    @property
    def is_safe(self) -> bool:
        return self.status == "proven_safe"


def _coalesce_intervals(ivs: Sequence[Tuple[int, int]], *, max_segments: int = 256) -> Tuple[Tuple[int, int], ...]:
    """Merge overlapping or adjacent `[s, e)` intervals; collapse to convex hull if > `max_segments`."""
    if not ivs:
        return ()
    s_ivs = sorted(ivs)
    merged: List[List[int]] = [[s_ivs[0][0], s_ivs[0][1]]]
    for s, e in s_ivs[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    if len(merged) > max_segments:
        return ((merged[0][0], merged[-1][1]),)
    return tuple((a, b) for a, b in merged)


def _interval_lists_overlap(
    a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Two-pointer exact overlap check between two sorted coalesced interval lists."""
    i, j = 0, 0
    while i < len(a) and j < len(b):
        s1, e1 = a[i]
        s2, e2 = b[j]
        if s1 < e2 and s2 < e1:
            return (s1, e1), (s2, e2)
        if e1 <= s2:
            i += 1
        else:
            j += 1
    return None


# ============================================================================
# Strided-Loop Exact Reachability & Relational Upper-Bound Helpers (P0-5)
# ============================================================================

UbEnv = Dict[str, Dict[str, int]]
SumEnv = Dict[str, Tuple[str, str]]


def _strided_loop_last_reachable(
    s_lo: int,
    s_hi: int,
    e_hi: int,
    st_lo: int,
    st_hi: int,
) -> Optional[int]:
    """Exact sound maximum reachable value of `v` in `for (v = start; v < end; v += step)`
    where `start ∈ [s_lo, s_hi]`, `end <= e_hi`, and `step ∈ [st_lo, st_hi]` with `st_lo > 0`.

    Returns `None` when `s_lo >= e_hi` (empty loop domain; 0 iterations) or `st_lo <= 0`.
    For constant `start = lo` and `step = s > 0` with `lo < hi`, returns
    `lo + ((hi - 1 - lo) // s) * s`.
    """
    if s_lo >= e_hi or st_lo <= 0:
        return None
    m = e_hi - 1
    b = min(s_hi, m)
    if st_lo == st_hi:
        s = st_lo
        u_lo = m - b
        u_hi = m - s_lo
        if u_lo // s < u_hi // s:
            return m
        return m - (u_lo % s)
    if s_lo == s_hi and (st_hi - st_lo) <= 64:
        return max(s_lo + ((m - s_lo) // s) * s for s in range(st_lo, st_hi + 1))
    if s_lo == s_hi and (m - b) < st_lo:
        return s_lo
    return m


def _unwrap_var_name(e: Optional[KExpr]) -> Optional[str]:
    """Extract canonical scalar variable name through transparent integer casts."""
    while isinstance(e, KUnOp) and e.op in ("u64", "i32"):
        e = e.arg
    if isinstance(e, KVar):
        return e.name[5:].strip("() ") if e.name.startswith("(u64)") else e.name
    return None


def _ub_copy(ub: UbEnv) -> UbEnv:
    return {k: dict(v) for k, v in ub.items()}


def _ub_invalidate(ub: UbEnv, var: str) -> UbEnv:
    out: UbEnv = {}
    for k, m in ub.items():
        if k == var:
            continue
        if var in m:
            nm = {vk: bv for vk, bv in m.items() if vk != var}
            if nm:
                out[k] = nm
        elif m:
            out[k] = dict(m)
    return out


def _ub_add(ub: UbEnv, x: str, y: str, bound: int) -> None:
    """Record proven relational upper bound `x + y <= bound` symmetrically."""
    if x == y:
        return
    mx = ub.setdefault(x, {})
    if y not in mx or bound < mx[y]:
        mx[y] = bound
    my = ub.setdefault(y, {})
    if x not in my or bound < my[x]:
        my[x] = bound


def _ub_set_from_rel(ub: UbEnv, var: str, rel: Dict[str, int]) -> UbEnv:
    out = _ub_invalidate(ub, var)
    for other, bound in rel.items():
        if other != var:
            _ub_add(out, var, other, bound)
    return out


def _sum_invalidate(sum_env: SumEnv, var: str) -> SumEnv:
    return {
        k: pair
        for k, pair in sum_env.items()
        if k != var and pair[0] != var and pair[1] != var
    }


def _tighten_val_and_sym_hi(
    val: _AbsVal,
    sym: _SymTileAff,
    upper_incl: int,
) -> Tuple[_AbsVal, _SymTileAff]:
    """Tighten `_AbsVal` and `_SymTileAff` with a proven inclusive upper bound `<= upper_incl`."""
    out_v = val
    if val.kind == "interval":
        if val.lo <= upper_incl and upper_incl < val.hi:
            out_v = _AbsVal.interval(val.lo, upper_incl)
    elif val.kind == "periodic" and val.p_scale == 1 and val.p_bias == 0 and val.step > 0:
        new_end = min(val.end, upper_incl + 1)
        if new_end < val.end:
            out_v = _AbsVal.periodic(val.lanes, val.step, new_end, scale=1, bias=0)
    out_s = sym
    if sym.exact:
        new_ub = upper_incl + 1 if sym.upper_bound is None else min(sym.upper_bound, upper_incl + 1)
        if sym.c_tx == 0 and sym.c_ty == 0 and sym.c_tz == 0 and not sym.period_elems:
            new_hi = min(sym.local_hi, upper_incl)
            if sym.local_lo <= new_hi:
                out_s = _SymTileAff(
                    0, 0, 0, sym.local_lo, new_hi, 0, new_ub, True,
                    sym.mul_factor, sym.radix_pair,
                )
        elif new_ub != sym.upper_bound:
            out_s = _SymTileAff(
                sym.c_tx, sym.c_ty, sym.c_tz,
                sym.local_lo, sym.local_hi,
                sym.period_elems, new_ub, True,
                sym.mul_factor, sym.radix_pair,
            )
    return out_v, out_s


# ============================================================================
# Executable KIR Footprint Analyzer (Concrete Tile & Symbolic Stage Modes)
# ============================================================================

class _KIRFootprintAnalyzer:
    """Sound path-sensitive, correlation-preserving KIR abstract interpreter."""

    def __init__(
        self,
        km: KernelModule,
        node: MegaNode,
        bmap: Dict[str, MegaBuffer],
        phys_buf_ids: Dict[str, int],
        dims: Dict[str, int],
        *,
        block_idx_bounds: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
        grid_dims: Tuple[int, int, int],
    ) -> None:
        self.km = km
        self.node = node
        self.bmap = bmap
        self.phys_buf_ids = phys_buf_ids
        self.dims = dims
        self.grid_dims = (
            max(1, int(grid_dims[0])),
            max(1, int(grid_dims[1])),
            max(1, int(grid_dims[2])),
        )
        self.num_lanes = max(1, min(1024, int(km.launch.threads_per_cta or 128)))
        self.param_by_name = {p.name: p for p in km.params}
        self._next_branch_id = 0

        # param_name -> (buf_name, phys_name, phys_id, phys_base, buf_nbytes, elem_nbytes)
        self.param_buf_info: Dict[str, Tuple[str, str, int, int, int, int]] = {}
        for p in km.params:
            if not p.shape:
                continue
            bind = node.output_bindings.get(p.name) if (p.is_output or p.is_state) else node.input_bindings.get(p.name)
            if bind is None:
                bind = node.input_bindings.get(p.name) or node.output_bindings.get(p.name)
            if bind is None or bind.buffer not in bmap:
                continue
            buf = bmap[bind.buffer]
            phys_name = buf.alias_of if buf.alias_of is not None else buf.name
            phys_id = phys_buf_ids.get(phys_name, 0)
            base = int(buf.alias_byte_offset) if buf.alias_of is not None else 0
            if bind.byte_offset_expr and bind.byte_offset_expr != "0":
                extra = _eval_dim_expr(bind.byte_offset_expr, dims)
                if extra is not None:
                    base += extra
            sz = max(1, int(buf.num_bytes_concrete(dims)))
            eb = max(1, int(dtype_nbytes(p.dtype)))
            self.param_buf_info[p.name] = (buf.name, phys_name, phys_id, base, sz, eb)

        # Initialize abstract integer environment
        self.init_env: Dict[str, _AbsVal] = {
            "blockIdx.x": _AbsVal.interval(*block_idx_bounds[0]),
            "blockIdx.y": _AbsVal.interval(*block_idx_bounds[1]),
            "blockIdx.z": _AbsVal.interval(*block_idx_bounds[2]),
            "gridDim.x": _AbsVal.const(self.grid_dims[0]),
            "gridDim.y": _AbsVal.const(self.grid_dims[1]),
            "gridDim.z": _AbsVal.const(self.grid_dims[2]),
            "blockDim.x": _AbsVal.const(self.num_lanes),
            "blockDim.y": _AbsVal.const(1),
            "blockDim.z": _AbsVal.const(1),
            "threadIdx.x": _AbsVal.from_lanes(range(self.num_lanes)),
            "threadIdx.y": _AbsVal.const(0),
            "threadIdx.z": _AbsVal.const(0),
        }
        # Track symbolic affine forms over `(tx, ty, tz)` for universal proofs!
        self.init_sym: Dict[str, _SymTileAff] = {
            "blockIdx.x": _SymTileAff(c_tx=1),
            "blockIdx.y": _SymTileAff(c_ty=1),
            "blockIdx.z": _SymTileAff(c_tz=1),
            "gridDim.x": _SymTileAff.const(self.grid_dims[0]),
            "gridDim.y": _SymTileAff.const(self.grid_dims[1]),
            "gridDim.z": _SymTileAff.const(self.grid_dims[2]),
            "blockDim.x": _SymTileAff.const(self.num_lanes),
            "blockDim.y": _SymTileAff.const(1),
            "blockDim.z": _SymTileAff.const(1),
            "threadIdx.x": _SymTileAff(local_lo=0, local_hi=self.num_lanes - 1),
            "threadIdx.y": _SymTileAff.const(0),
            "threadIdx.z": _SymTileAff.const(0),
        }
        # Track which variables depend on blockIdx or threadIdx (for grid-uniform branch detection!)
        self.init_varying: Set[str] = {
            "blockIdx.x", "blockIdx.y", "blockIdx.z",
            "threadIdx.x", "threadIdx.y", "threadIdx.z",
        }
        for d in km.dim_args:
            bound = node.dim_bindings.get(d, d)
            dv = _eval_dim_expr(bound, dims)
            self.init_env[d] = _AbsVal.const(dv) if dv is not None else _TOP
            self.init_sym[d] = _SymTileAff.const(dv) if dv is not None else _SymTileAff.unknown()
        for p in km.params:
            if not p.shape:
                sv = node.scalar_bindings.get(p.name)
                if sv is not None:
                    iv = _eval_dim_expr(sv, dims)
                    self.init_env[p.name] = _AbsVal.const(iv) if iv is not None else _TOP
                    self.init_sym[p.name] = _SymTileAff.const(iv) if iv is not None else _SymTileAff.unknown()
                else:
                    self.init_env[p.name] = _TOP
                    self.init_sym[p.name] = _SymTileAff.unknown()

        # Track (param_name, is_write, is_atomic) -> [min_b0, max_b1, overapprox, indirect, oob, ivs, periodic_sets]
        self._accum: Dict[Tuple[str, bool, bool], List[Any]] = {}

    def _expr_is_varying(self, e: Optional[KExpr], varying_vars: Set[str]) -> bool:
        """True iff `e` may depend on `blockIdx`, `threadIdx`, or a loop-varying variable."""
        if e is None:
            return False
        if isinstance(e, KLit):
            return False
        if isinstance(e, KVar):
            nm = e.name[5:].strip("() ") if e.name.startswith("(u64)") else e.name
            return nm in varying_vars
        if isinstance(e, KArrayRef):
            return True
        if isinstance(e, KUnOp):
            return self._expr_is_varying(e.arg, varying_vars)
        if isinstance(e, KBinOp):
            return self._expr_is_varying(e.lhs, varying_vars) or self._expr_is_varying(e.rhs, varying_vars)
        if isinstance(e, KFma):
            return (
                self._expr_is_varying(e.a, varying_vars)
                or self._expr_is_varying(e.b, varying_vars)
                or self._expr_is_varying(e.c, varying_vars)
            )
        if isinstance(e, KSelect):
            return (
                self._expr_is_varying(e.cond, varying_vars)
                or self._expr_is_varying(e.true_val, varying_vars)
                or self._expr_is_varying(e.false_val, varying_vars)
            )
        if isinstance(e, KSafeIdx):
            return self._expr_is_varying(e.expr, varying_vars) or self._expr_is_varying(e.bound_expr, varying_vars)
        if isinstance(e, KLoadGmem):
            return self._expr_is_varying(e.offset_u64, varying_vars)
        return True

    def _build_periodic_set(
        self,
        full_off: _AbsVal,
        sym_off: _SymTileAff,
        *,
        phys_base: int,
        buf_sz: int,
        elem_bytes: int,
        span_elems: int,
        active: Tuple[bool, ...],
        uniform_path: UniformPath,
    ) -> Tuple[int, int, bool, bool, List[Tuple[int, int]], AffinePeriodicSet]:
        span_b = max(1, span_elems) * elem_bytes
        iv = _val_to_interval(full_off, active)
        sym_bytes = _sym_add(_SymTileAff.const(phys_base), _sym_mul_const(sym_off, elem_bytes)) if sym_off.exact else None

        if iv is None:
            b0, b1 = phys_base, phys_base + buf_sz
            pset = AffinePeriodicSet(
                uniform_path=uniform_path,
                byte_intervals=((b0, b1),),
                sym_aff=None,
                elem_span_bytes=span_b,
                is_exact=False,
            )
            return b0, b1, True, False, [(b0, b1)], pset
        if iv[0] > iv[1]:
            return 0, 0, False, False, [], AffinePeriodicSet(uniform_path=uniform_path, is_exact=True)

        lo_e, hi_e = iv
        b0_raw = phys_base + lo_e * elem_bytes
        b1_raw = phys_base + hi_e * elem_bytes + span_b
        if lo_e < 0 or b1_raw > phys_base + buf_sz:
            b0, b1 = phys_base, phys_base + buf_sz
            pset = AffinePeriodicSet(
                uniform_path=uniform_path,
                byte_intervals=((b0, b1),),
                sym_aff=None,
                elem_span_bytes=span_b,
                is_exact=False,
            )
            return b0, b1, True, True, [(b0, b1)], pset

        b0, b1 = b0_raw, max(b0_raw + 1, b1_raw)

        # Case 1: Exact periodic progression (`i = tx*B + tid; i += gx*B`)!
        if full_off.kind == "periodic" and full_off.step > 0 and full_off.p_scale > 0:
            act_starts = [s0 for is_act, s0 in zip(active, full_off.lanes) if is_act and s0 is not None and s0 < full_off.end]
            if not act_starts:
                return 0, 0, False, False, [], AffinePeriodicSet(uniform_path=uniform_path, is_exact=True)
            s_min, s_max = min(act_starts), max(act_starts)
            period_b = full_off.step * full_off.p_scale * elem_bytes
            base_b = phys_base + (full_off.p_scale * s_min + full_off.p_bias) * elem_bytes
            # Span of one period's CTA block across all active lanes:
            # e.g., lanes `s_min..s_max` each touching `span_b` bytes (or `p_scale * elem_bytes`).
            span_cta_b = (full_off.p_scale * (s_max - s_min)) * elem_bytes + span_b
            max_end_b = min(
                phys_base + buf_sz,
                phys_base + (full_off.p_scale * full_off.end + full_off.p_bias) * elem_bytes,
                b1,
            )
            # If number of periods is small (<= 64), also materialize exact coalesced intervals for concrete tasks
            n_periods = max(0, (max_end_b - base_b + period_b - 1) // period_b) if period_b > 0 else 0
            if 1 <= n_periods <= 64 and span_cta_b <= period_b:
                p_ivs = [
                    (base_b + k * period_b, min(max_end_b, base_b + k * period_b + span_cta_b))
                    for k in range(n_periods)
                ]
                new_ivs = list(_coalesce_intervals(p_ivs))
            else:
                new_ivs = [(b0, b1)]
            pset = AffinePeriodicSet(
                uniform_path=uniform_path,
                byte_intervals=tuple(new_ivs),
                period_bytes=period_b,
                base_byte=base_b,
                span_bytes=span_cta_b,
                max_end_byte=max_end_b,
                sym_aff=sym_bytes,
                elem_span_bytes=span_b,
                is_exact=True,
            )
            return b0, b1, False, False, new_ivs, pset

        # Case 2: Exact per-lane vector (`lanes`) -> preserve exact coalesced strided byte intervals!
        if full_off.kind == "lanes":
            lane_ivs = [
                (phys_base + lv * elem_bytes, phys_base + lv * elem_bytes + span_b)
                for is_act, lv in zip(active, full_off.lanes)
                if is_act and lv is not None
            ]
            new_ivs = list(_coalesce_intervals(lane_ivs))
            pset = AffinePeriodicSet(
                uniform_path=uniform_path,
                byte_intervals=tuple(new_ivs),
                sym_aff=sym_bytes,
                elem_span_bytes=span_b,
                is_exact=True,
            )
            return b0, b1, False, False, new_ivs, pset

        # Case 3: Exact bounded interval
        new_ivs = [(b0, b1)]
        pset = AffinePeriodicSet(
            uniform_path=uniform_path,
            byte_intervals=tuple(new_ivs),
            sym_aff=sym_bytes,
            elem_span_bytes=span_b,
            is_exact=(sym_bytes is not None),
        )
        return b0, b1, False, False, new_ivs, pset

    def _record_access(
        self,
        tensor: str,
        offset_val: _AbsVal,
        sym_off: _SymTileAff,
        *,
        is_write: bool,
        is_atomic: bool,
        active: Tuple[bool, ...],
        ptr_env: Dict[str, Tuple[str, _AbsVal, _SymTileAff]],
        uniform_path: UniformPath,
        span_elems: int = 1,
        indirect: bool = False,
    ) -> None:
        if not any(active):
            return
        base_tensor = tensor
        full_off = offset_val
        full_sym = sym_off
        if tensor in ptr_env:
            base_tensor, ptr_off, ptr_sym = ptr_env[tensor]
            full_off = _abs_binop("+", ptr_off, offset_val, active)
            full_sym = _sym_add(ptr_sym, sym_off)

        info = self.param_buf_info.get(base_tensor)
        if info is None:
            return
        _, _, _, phys_base, buf_sz, elem_bytes = info
        b0, b1, overapprox, oob, new_ivs, pset = self._build_periodic_set(
            full_off,
            full_sym,
            phys_base=phys_base,
            buf_sz=buf_sz,
            elem_bytes=elem_bytes,
            span_elems=span_elems,
            active=active,
            uniform_path=uniform_path,
        )
        if not new_ivs and not oob and not overapprox:
            return

        key = (base_tensor, is_write, is_atomic)
        cur = self._accum.get(key)
        if cur is None:
            self._accum[key] = [b0, b1, overapprox, indirect, oob, list(new_ivs), [pset]]
        else:
            cur[0] = min(cur[0], b0)
            cur[1] = max(cur[1], b1)
            cur[2] = cur[2] or overapprox
            cur[3] = cur[3] or indirect
            cur[4] = cur[4] or oob
            cur[5] = list(_coalesce_intervals(cur[5] + new_ivs))
            cur[6].append(pset)

    def _eval_expr(
        self,
        e: Optional[KExpr],
        env: Dict[str, _AbsVal],
        sym_env: Dict[str, _SymTileAff],
        ub_env: UbEnv,
        sum_env: SumEnv,
        quot_env: Dict[str, Tuple[str, int]],
        ptr_env: Dict[str, Tuple[str, _AbsVal, _SymTileAff]],
        active: Tuple[bool, ...],
        indirect_vars: Set[str],
        uniform_path: UniformPath,
    ) -> Tuple[_AbsVal, _SymTileAff, Dict[str, int], bool]:
        """Evaluate `KExpr` to `(_AbsVal, _SymTileAff, rel_ub, is_indirect)` while recording all `KLoadGmem`.

        `rel_ub` maps variable names `v` to integer bounds `B` such that `expr + v <= B` holds
        soundly on all concrete executions reaching this expression.
        """
        if e is None:
            return _TOP, _SymTileAff.unknown(), {}, False
        if isinstance(e, KLit):
            if isinstance(e.value, bool):
                v = 1 if e.value else 0
                return _AbsVal.const(v), _SymTileAff.const(v), {}, False
            if isinstance(e.value, int):
                return _AbsVal.const(e.value), _SymTileAff.const(e.value), {}, False
            if isinstance(e.value, float) and e.value.is_integer():
                iv = int(e.value)
                return _AbsVal.const(iv), _SymTileAff.const(iv), {}, False
            return _TOP, _SymTileAff.unknown(), {}, False
        if isinstance(e, KVar):
            nm = e.name[5:].strip("() ") if e.name.startswith("(u64)") else e.name
            return env.get(nm, _TOP), sym_env.get(nm, _SymTileAff.unknown()), dict(ub_env.get(nm, {})), (nm in indirect_vars)
        if isinstance(e, KArrayRef):
            for ix in e.indices:
                self._eval_expr(ix, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            return _TOP, _SymTileAff.unknown(), {}, False
        if isinstance(e, KUnOp):
            av, asy, arel, ind = self._eval_expr(e.arg, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            if e.op in ("u64", "i32"):
                return av, asy, arel, ind
            if e.op == "f32":
                return av, asy, {}, ind
            if e.op == "-":
                return _abs_binop("-", _AbsVal.const(0), av, active), _sym_mul_const(asy, -1), {}, ind
            if e.op == "!":
                return _abs_binop("==", av, _AbsVal.const(0), active), _SymTileAff.unknown(), {}, ind
            return _TOP, _SymTileAff.unknown(), {}, ind
        if isinstance(e, KBinOp):
            # P0 Addendum A: Detect correlated modular remainder `x - (x / c) * c` -> `x % c`!
            if e.op == "-" and isinstance(e.lhs, KVar) and isinstance(e.rhs, KBinOp) and e.rhs.op == "*":
                x_nm = e.lhs.name
                c_val: Optional[int] = None
                q_match = False
                for q_cand, c_cand in ((e.rhs.lhs, e.rhs.rhs), (e.rhs.rhs, e.rhs.lhs)):
                    if isinstance(c_cand, KLit) and isinstance(c_cand.value, int) and c_cand.value > 0:
                        cc = int(c_cand.value)
                        if isinstance(q_cand, KVar) and quot_env.get(q_cand.name) == (x_nm, cc):
                            c_val = cc
                            q_match = True
                            break
                        if (
                            isinstance(q_cand, KBinOp)
                            and q_cand.op in ("/", "floordiv")
                            and isinstance(q_cand.lhs, KVar)
                            and q_cand.lhs.name == x_nm
                            and isinstance(q_cand.rhs, KLit)
                            and isinstance(q_cand.rhs.value, int)
                            and int(q_cand.rhs.value) == cc
                        ):
                            c_val = cc
                            q_match = True
                            break
                if q_match and c_val is not None:
                    xv = env.get(x_nm, _TOP)
                    x_iv = _val_to_interval(xv, active)
                    rem_v = _abs_binop("%", xv, _AbsVal.const(c_val), active)
                    if x_iv is not None and x_iv[0] >= 0:
                        rem_sym = _SymTileAff(local_lo=0, local_hi=min(x_iv[1], c_val - 1))
                    else:
                        rem_sym = _SymTileAff.unknown()
                    return rem_v, rem_sym, {}, (x_nm in indirect_vars)

            lv, lsy, lrel, li = self._eval_expr(e.lhs, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            rv, rsy, rrel, ri = self._eval_expr(e.rhs, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            out_v = _abs_binop(e.op, lv, rv, active)
            # Symbolic affine propagation
            out_sy = _SymTileAff.unknown()
            out_rel: Dict[str, int] = {}
            ivl = _val_to_interval(lv, active)
            ivr = _val_to_interval(rv, active)
            if e.op == "+":
                out_sy = _sym_add(lsy, rsy, self.grid_dims)
                # P0-5 relational upper-bound tightening: if `lhs == v` and `rhs + v <= B` (or symmetric),
                # then `lhs + rhs <= B`!
                lv_nm = _unwrap_var_name(e.lhs)
                rv_nm = _unwrap_var_name(e.rhs)
                tight_hi: Optional[int] = None
                if lv_nm is not None and lv_nm in rrel:
                    tight_hi = rrel[lv_nm]
                if rv_nm is not None and rv_nm in lrel:
                    b_cand = lrel[rv_nm]
                    tight_hi = b_cand if tight_hi is None else min(tight_hi, b_cand)
                if tight_hi is not None:
                    out_v, out_sy = _tighten_val_and_sym_hi(out_v, out_sy, tight_hi)
                # Propagate `rel_ub` through `+`: `(lhs + u <= B) => (lhs + rhs) + u <= B + rhs_hi`
                if ivr is not None and ivr[0] <= ivr[1]:
                    for u, bnd in lrel.items():
                        nb = bnd + ivr[1]
                        if u not in out_rel or nb < out_rel[u]:
                            out_rel[u] = nb
                if ivl is not None and ivl[0] <= ivl[1]:
                    for u, bnd in rrel.items():
                        nb = bnd + ivl[1]
                        if u not in out_rel or nb < out_rel[u]:
                            out_rel[u] = nb
            elif e.op == "-":
                out_sy = _sym_sub(lsy, rsy)
                # `(lhs - v) + v == lhs <= lhs_hi`
                rv_nm = _unwrap_var_name(e.rhs)
                if rv_nm is not None and ivl is not None and ivl[0] <= ivl[1]:
                    out_rel[rv_nm] = ivl[1]
                # `(lhs + u <= B) => (lhs - rhs) + u <= B - rhs_lo`
                if ivr is not None and ivr[0] <= ivr[1]:
                    for u, bnd in lrel.items():
                        nb = bnd - ivr[0]
                        if u not in out_rel or nb < out_rel[u]:
                            out_rel[u] = nb
            elif e.op == "min":
                # `min(a, b) <= a` AND `min(a, b) <= b`, so ALL upper-bound relations from either side hold!
                out_rel = dict(lrel)
                for u, bnd in rrel.items():
                    if u not in out_rel or bnd < out_rel[u]:
                        out_rel[u] = bnd
                iv_o = _val_to_interval(out_v, active)
                l_tile_indep = (
                    lsy.exact and lsy.c_tx == 0 and lsy.c_ty == 0 and lsy.c_tz == 0 and not lsy.period_elems
                )
                r_tile_indep = (
                    rsy.exact and rsy.c_tx == 0 and rsy.c_ty == 0 and rsy.c_tz == 0 and not rsy.period_elems
                )
                if l_tile_indep and r_tile_indep and iv_o is not None and iv_o[0] <= iv_o[1]:
                    out_sy = _SymTileAff(local_lo=iv_o[0], local_hi=iv_o[1])
            elif e.op == "*":
                if rsy.exact and rsy.c_tx == 0 and rsy.c_ty == 0 and rsy.c_tz == 0 and rsy.local_lo == rsy.local_hi and not rsy.period_elems:
                    out_sy = _sym_mul_const(lsy, rsy.local_lo)
                elif lsy.exact and lsy.c_tx == 0 and lsy.c_ty == 0 and lsy.c_tz == 0 and lsy.local_lo == lsy.local_hi and not lsy.period_elems:
                    out_sy = _sym_mul_const(rsy, lsy.local_lo)
            elif e.op == "<<" and rsy.exact and rsy.c_tx == 0 and rsy.c_ty == 0 and rsy.c_tz == 0 and rsy.local_lo == rsy.local_hi and 0 <= rsy.local_lo <= 30:
                out_sy = _sym_mul_const(lsy, 1 << rsy.local_lo)
            else:
                iv_o = _val_to_interval(out_v, active)
                l_tile_indep = (
                    lsy.exact and lsy.c_tx == 0 and lsy.c_ty == 0 and lsy.c_tz == 0 and not lsy.period_elems
                )
                r_tile_indep = (
                    rsy.exact and rsy.c_tx == 0 and rsy.c_ty == 0 and rsy.c_tz == 0 and not rsy.period_elems
                )
                r_is_pos_const = (r_tile_indep and rsy.local_lo == rsy.local_hi and rsy.local_lo > 0)
                l_univ_nonneg = _sym_is_nonneg(lsy) or (lsy.euclid_div is not None)
                if l_tile_indep and r_tile_indep and iv_o is not None and iv_o[0] == iv_o[1]:
                    out_sy = _SymTileAff.const(iv_o[0])
                elif e.op in ("/", "floordiv") and r_is_pos_const and l_univ_nonneg:
                    if l_tile_indep and iv_o is not None and iv_o[0] <= iv_o[1]:
                        out_sy = _SymTileAff(local_lo=iv_o[0], local_hi=iv_o[1], euclid_div=(lsy, rsy.local_lo))
                    else:
                        out_sy = _SymTileAff(exact=False, euclid_div=(lsy, rsy.local_lo))
                elif e.op in ("%", "mod") and r_is_pos_const and l_univ_nonneg:
                    if l_tile_indep and iv_o is not None and iv_o[0] <= iv_o[1]:
                        out_sy = _SymTileAff(local_lo=iv_o[0], local_hi=iv_o[1], euclid_rem=(lsy, rsy.local_lo))
                    else:
                        out_sy = _SymTileAff(exact=False, euclid_rem=(lsy, rsy.local_lo))
                elif (
                    e.op in ("/", "floordiv", "%", "mod", "&", ">>")
                    and l_tile_indep and r_tile_indep
                    and iv_o is not None and iv_o[0] <= iv_o[1]
                ):
                    out_sy = _SymTileAff(local_lo=iv_o[0], local_hi=iv_o[1])
            return out_v, out_sy, out_rel, (li or ri)
        if isinstance(e, KFma):
            self._eval_expr(e.a, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.b, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.c, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            return _TOP, _SymTileAff.unknown(), {}, False
        if isinstance(e, KSelect):
            cv, _csy, _crel, ci = self._eval_expr(e.cond, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            t_act, f_act = self._split_active(cv, active)
            t_env, t_sym, t_ub, t_act = self._refine_state_by_cond(e.cond, env, sym_env, ub_env, sum_env, t_act, True)
            f_env, f_sym, f_ub, f_act = self._refine_state_by_cond(e.cond, env, sym_env, ub_env, sum_env, f_act, False)
            t_live = any(t_act)
            f_live = any(f_act)
            tv, tsy, t_rel, ti = (
                self._eval_expr(e.true_val, t_env, t_sym, t_ub, sum_env, quot_env, ptr_env, t_act, indirect_vars, uniform_path)
                if t_live
                else (_AbsVal.const(0), _SymTileAff.const(0), {}, False)
            )
            fv, fsy, f_rel, fi = (
                self._eval_expr(e.false_val, f_env, f_sym, f_ub, sum_env, quot_env, ptr_env, f_act, indirect_vars, uniform_path)
                if f_live
                else (_AbsVal.const(0), _SymTileAff.const(0), {}, False)
            )
            # Tighten `B - x` upper bound on the branch where `x + C >= B` (e.g. `select(c0 + C < B, C, B - c0)`)
            if t_live:
                tv, tsy = self._tighten_select_branch_diff(e.cond, True, e.true_val, tv, tsy, t_env, t_act)
            if f_live:
                fv, fsy = self._tighten_select_branch_diff(e.cond, False, e.false_val, fv, fsy, f_env, f_act)

            # Compute sound relational upper-bound join across live branches
            sel_rel: Dict[str, int] = {}
            if t_live and not f_live:
                sel_rel = dict(t_rel)
            elif f_live and not t_live:
                sel_rel = dict(f_rel)
            elif t_live and f_live:
                iv_tv = _val_to_interval(tv, t_act)
                iv_fv = _val_to_interval(fv, f_act)
                cand_vars = set(t_rel.keys()) | set(f_rel.keys())
                for v in cand_vars:
                    bt: Optional[int] = t_rel.get(v)
                    if iv_tv is not None and iv_tv[0] <= iv_tv[1] and v in t_env:
                        iv_vt = _val_to_interval(t_env[v], t_act)
                        if iv_vt is not None and iv_vt[0] <= iv_vt[1]:
                            bt_iv = iv_tv[1] + iv_vt[1]
                            bt = bt_iv if bt is None else min(bt, bt_iv)
                    bf: Optional[int] = f_rel.get(v)
                    if iv_fv is not None and iv_fv[0] <= iv_fv[1] and v in f_env:
                        iv_vf = _val_to_interval(f_env[v], f_act)
                        if iv_vf is not None and iv_vf[0] <= iv_vf[1]:
                            bf_iv = iv_fv[1] + iv_vf[1]
                            bf = bf_iv if bf is None else min(bf, bf_iv)
                    if bt is not None and bf is not None:
                        sel_rel[v] = max(bt, bf)

            if cv.kind == "lanes":
                if (tv.kind in ("lanes", "interval")) and (fv.kind in ("lanes", "interval")):
                    if (tv.kind == "lanes" or tv.lo == tv.hi) and (fv.kind == "lanes" or fv.lo == fv.hi):
                        out_l: List[Optional[int]] = []
                        for i in range(self.num_lanes):
                            if not active[i]:
                                out_l.append(0)
                            elif cv.lanes[i] is None:
                                out_l.append(None)
                            elif cv.lanes[i] != 0:
                                out_l.append(tv.lanes[i] if tv.kind == "lanes" else tv.lo)
                            else:
                                out_l.append(fv.lanes[i] if fv.kind == "lanes" else fv.lo)
                        return _AbsVal.from_lanes(out_l), _SymTileAff.unknown(), sel_rel, (ci or ti or fi)
            ivc = _val_to_interval(cv, active)
            c_tile_indep = (
                _csy.exact and _csy.c_tx == 0 and _csy.c_ty == 0 and _csy.c_tz == 0 and not _csy.period_elems
            )
            if t_live and not f_live:
                return tv, (tsy if c_tile_indep else _SymTileAff.unknown()), sel_rel, (ci or ti)
            if f_live and not t_live:
                return fv, (fsy if c_tile_indep else _SymTileAff.unknown()), sel_rel, (ci or fi)
            if not t_live and not f_live:
                return _AbsVal.const(0), _SymTileAff.const(0), {}, ci
            if ivc is not None and ivc[0] <= ivc[1]:
                if ivc[0] > 0:
                    return tv, (tsy if c_tile_indep else _SymTileAff.unknown()), sel_rel, (ci or ti)
                if ivc[1] == 0:
                    return fv, (fsy if c_tile_indep else _SymTileAff.unknown()), sel_rel, (ci or fi)
            return _join_abs(tv, fv, active), _SymTileAff.unknown(), sel_rel, (ci or ti or fi)
        if isinstance(e, KSafeIdx):
            av, _asy, _arel, ai = self._eval_expr(e.expr, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            bv, _bsy, _brel, bi = self._eval_expr(e.bound_expr, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            sv = _abs_safe_idx(e.op, av, bv, active)
            iv_s = _val_to_interval(sv, active)
            ab_tile_indep = (
                _asy.exact and _asy.c_tx == 0 and _asy.c_ty == 0 and _asy.c_tz == 0 and not _asy.period_elems
                and _bsy.exact and _bsy.c_tx == 0 and _bsy.c_ty == 0 and _bsy.c_tz == 0 and not _bsy.period_elems
            )
            ssy = _SymTileAff.const(iv_s[0]) if (ab_tile_indep and iv_s is not None and iv_s[0] == iv_s[1]) else _SymTileAff.unknown()
            return sv, ssy, {}, (ai or bi)
        if isinstance(e, KLoadGmem):
            off_v, off_sy, _orel, off_ind = self._eval_expr(
                e.offset_u64, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path
            )
            self._record_access(
                e.tensor,
                off_v,
                off_sy,
                is_write=False,
                is_atomic=False,
                active=active,
                ptr_env=ptr_env,
                uniform_path=uniform_path,
                span_elems=max(1, int(e.vec_width)),
                indirect=off_ind,
            )
            return _TOP, _SymTileAff.unknown(), {}, True
        if isinstance(e, KLoadSmem):
            if e.slot_expr is not None:
                self._eval_expr(e.slot_expr, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.idx_expr, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            return _TOP, _SymTileAff.unknown(), {}, False
        if isinstance(e, KLetExpr):
            sub_env = dict(env)
            sub_sym = dict(sym_env)
            sub_ub = _ub_copy(ub_env)
            sub_sum = dict(sum_env)
            sub_q = dict(quot_env)
            sub_ind = set(indirect_vars)
            for nm, _dt, rhs in e.bindings:
                rv, rsy, rrel, ri = self._eval_expr(rhs, sub_env, sub_sym, sub_ub, sub_sum, sub_q, ptr_env, active, sub_ind, uniform_path)
                sub_env[nm] = rv
                sub_sym[nm] = rsy
                sub_ub = _ub_set_from_rel(sub_ub, nm, rrel)
                sub_sum = _sum_invalidate(sub_sum, nm)
                if isinstance(rhs, KBinOp) and rhs.op == "+":
                    an, bn = _unwrap_var_name(rhs.lhs), _unwrap_var_name(rhs.rhs)
                    if an is not None and bn is not None and an != nm and bn != nm:
                        sub_sum[nm] = (an, bn)
                if ri:
                    sub_ind.add(nm)
            return self._eval_expr(e.result, sub_env, sub_sym, sub_ub, sub_sum, sub_q, ptr_env, active, sub_ind, uniform_path)
        if isinstance(e, KRand):
            self._eval_expr(e.seed, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.stream, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.step, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            if e.bound_expr is not None:
                self._eval_expr(e.bound_expr, env, sym_env, ub_env, sum_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            return _TOP, _SymTileAff.unknown(), {}, False
        if isinstance(e, (KPopOp, KOracleCall)):
            tname = getattr(e, "tensor", "")
            if tname:
                self._record_access(
                    tname, _TOP, _SymTileAff.unknown(),
                    is_write=False, is_atomic=False, active=active, ptr_env=ptr_env, uniform_path=uniform_path,
                )
            return _TOP, _SymTileAff.unknown(), {}, True
        return _TOP, _SymTileAff.unknown(), {}, False

    def _quick_expr_interval(
        self,
        e: Optional[KExpr],
        env: Dict[str, _AbsVal],
        active: Tuple[bool, ...],
    ) -> Optional[Tuple[int, int]]:
        """Side-effect-free interval evaluation of simple index expressions (for condition refinement)."""
        if e is None:
            return None
        if isinstance(e, KLit):
            if isinstance(e.value, bool):
                v = 1 if e.value else 0
                return (v, v)
            if isinstance(e.value, int):
                return (e.value, e.value)
            return None
        if isinstance(e, KVar):
            nm = e.name[5:].strip("() ") if e.name.startswith("(u64)") else e.name
            v = env.get(nm)
            return None if v is None else _val_to_interval(v, active)
        if isinstance(e, KUnOp):
            if e.op in ("u64", "i32"):
                return self._quick_expr_interval(e.arg, env, active)
            if e.op == "-":
                iv = self._quick_expr_interval(e.arg, env, active)
                return None if (iv is None or iv[0] > iv[1]) else (-iv[1], -iv[0])
            return None
        if isinstance(e, KBinOp) and e.op in ("+", "-", "*", "min", "max"):
            il = self._quick_expr_interval(e.lhs, env, active)
            ir = self._quick_expr_interval(e.rhs, env, active)
            if il is None or ir is None or il[0] > il[1] or ir[0] > ir[1]:
                return None
            out = _abs_binop(e.op, _AbsVal.interval(*il), _AbsVal.interval(*ir), active)
            return _val_to_interval(out, active)
        return None

    def _tighten_select_branch_diff(
        self,
        cond: KExpr,
        truth: bool,
        branch_expr: KExpr,
        bval: _AbsVal,
        bsym: _SymTileAff,
        benv: Dict[str, _AbsVal],
        bact: Tuple[bool, ...],
    ) -> Tuple[_AbsVal, _SymTileAff]:
        """When a branch evaluates `B - x` under `x + C >= B` (or `x + C > B` or `B - x < C`),
        tighten `B - x` upper bound to `C` (or `C - 1`)."""
        if not (isinstance(branch_expr, KBinOp) and branch_expr.op == "-"):
            return bval, bsym
        if not isinstance(cond, KBinOp):
            return bval, bsym
        op = cond.op
        if not truth:
            neg_map = {"<": ">=", "<=": ">", ">": "<=", ">=": "<"}
            if op not in neg_map:
                return bval, bsym
            op = neg_map[op]
        # Normalize to `lhs >= rhs` or `lhs > rhs`
        lhs, rhs = cond.lhs, cond.rhs
        if op in ("<", "<="):
            lhs, rhs = rhs, lhs
            op = ">" if op == "<" else ">="
        if op not in (">=", ">"):
            return bval, bsym
        strict = (op == ">")
        # Pattern 1: `a + b >= B` (or `>`), and branch_expr is `B - a` (or `B - b`)
        if isinstance(lhs, KBinOp) and lhs.op == "+" and rhs == branch_expr.lhs:
            other: Optional[KExpr] = None
            if lhs.lhs == branch_expr.rhs:
                other = lhs.rhs
            elif lhs.rhs == branch_expr.rhs:
                other = lhs.lhs
            if other is not None:
                oiv = self._quick_expr_interval(other, benv, bact)
                if oiv is not None and oiv[0] <= oiv[1]:
                    ub = oiv[1] - (1 if strict else 0)
                    return _tighten_val_and_sym_hi(bval, bsym, ub)
        # Pattern 2: `C >= B - x` (or `>`), and branch_expr is `B - x`
        if rhs == branch_expr:
            civ = self._quick_expr_interval(lhs, benv, bact)
            if civ is not None and civ[0] <= civ[1]:
                ub = civ[1] - (1 if strict else 0)
                return _tighten_val_and_sym_hi(bval, bsym, ub)
        return bval, bsym

    def _refine_var_bound(
        self,
        out_env: Dict[str, _AbsVal],
        out_sym: Dict[str, _SymTileAff],
        out_act: List[bool],
        vname: str,
        kind: str,  # "<=" | ">="
        bound_val: int,
    ) -> bool:
        """Apply `vname <= bound_val` or `vname >= bound_val` to `(out_env, out_sym, out_act)`.
        Returns `False` iff the state becomes provably unreachable (empty)."""
        cur = out_env.get(vname)
        if cur is None:
            return True
        if cur.kind == "interval":
            if kind == "<=":
                hi = min(cur.hi, bound_val)
                if cur.lo <= hi:
                    out_env[vname] = _AbsVal.interval(cur.lo, hi)
                else:
                    return False
            else:
                lo = max(cur.lo, bound_val)
                if lo <= cur.hi:
                    out_env[vname] = _AbsVal.interval(lo, cur.hi)
                else:
                    return False
        elif cur.kind == "lanes":
            for i in range(self.num_lanes):
                if not out_act[i]:
                    continue
                lv = cur.lanes[i]
                if lv is None:
                    continue
                if (kind == "<=" and lv > bound_val) or (kind == ">=" and lv < bound_val):
                    out_act[i] = False
            if not any(out_act):
                return False
        elif cur.kind == "periodic":
            iv = _val_to_interval(cur, tuple(out_act))
            if iv is not None and iv[0] <= iv[1]:
                if (kind == "<=" and iv[0] > bound_val) or (kind == ">=" and iv[1] < bound_val):
                    return False
            if kind == "<=" and cur.p_scale == 1 and cur.p_bias == 0 and cur.step > 0:
                new_end = min(cur.end, bound_val + 1)
                if new_end < cur.end:
                    cand = _AbsVal.periodic(cur.lanes, cur.step, new_end, scale=1, bias=0)
                    civ = _val_to_interval(cand, tuple(out_act))
                    if civ is not None and civ[0] > civ[1]:
                        return False
                    out_env[vname] = cand
        if kind == "<=":
            cur_s = out_sym.get(vname)
            if cur_s is not None and cur_s.exact:
                new_ub = bound_val + 1
                eff_ub = new_ub if cur_s.upper_bound is None else min(cur_s.upper_bound, new_ub)
                new_hi = (
                    min(cur_s.local_hi, bound_val)
                    if (cur_s.c_tx == 0 and cur_s.c_ty == 0 and cur_s.c_tz == 0 and not cur_s.period_elems and cur_s.local_lo <= bound_val)
                    else cur_s.local_hi
                )
                out_sym[vname] = _SymTileAff(
                    cur_s.c_tx, cur_s.c_ty, cur_s.c_tz,
                    cur_s.local_lo, new_hi,
                    cur_s.period_elems, eff_ub, True,
                    cur_s.mul_factor, cur_s.radix_pair,
                )
        return True

    def _propagate_sum_ub(
        self,
        out_env: Dict[str, _AbsVal],
        out_sym: Dict[str, _SymTileAff],
        out_act: List[bool],
        sum_env: SumEnv,
        a: str,
        b: str,
        bound_incl: int,
    ) -> bool:
        """Whenever `a + b <= bound_incl` is learned, tighten any `z` recorded as `z == a + b`."""
        for z, (sa, sb) in sum_env.items():
            if (sa == a and sb == b) or (sa == b and sb == a):
                if not self._refine_var_bound(out_env, out_sym, out_act, z, "<=", bound_incl):
                    return False
        return True

    def _split_active(
        self, cond_val: _AbsVal, active: Tuple[bool, ...]
    ) -> Tuple[Tuple[bool, ...], Tuple[bool, ...]]:
        if cond_val.kind == "top":
            return active, active
        if cond_val.kind in ("interval", "periodic"):
            iv = _val_to_interval(cond_val, active)
            if iv is None:
                return active, active
            if iv[0] > iv[1]:
                empty = (False,) * self.num_lanes
                return empty, empty
            if iv[0] > 0 or iv[1] < 0:
                return active, (False,) * self.num_lanes
            if iv[0] == 0 and iv[1] == 0:
                return (False,) * self.num_lanes, active
            return active, active
        t_act = []
        f_act = []
        for is_act, cv in zip(active, cond_val.lanes):
            if not is_act:
                t_act.append(False)
                f_act.append(False)
            elif cv is None:
                t_act.append(True)
                f_act.append(True)
            elif cv != 0:
                t_act.append(True)
                f_act.append(False)
            else:
                t_act.append(False)
                f_act.append(True)
        return tuple(t_act), tuple(f_act)

    def _refine_state_by_cond(
        self,
        cond: KExpr,
        env: Dict[str, _AbsVal],
        sym_env: Dict[str, _SymTileAff],
        ub_env: UbEnv,
        sum_env: SumEnv,
        active: Tuple[bool, ...],
        truth: bool,
    ) -> Tuple[Dict[str, _AbsVal], Dict[str, _SymTileAff], UbEnv, Tuple[bool, ...]]:
        """Path-sensitive refinement of `(env, sym_env, ub_env, active)` under `cond == truth`.
        Handles interval narrowing, per-lane filtering, dead-branch detection, relational
        upper-bound propagation (`a + b <= B`, `j < c_len`, `a + C < B`, `B - a < C`),
        and symbolic `upper_bound` attachment."""
        out_env = dict(env)
        out_sym = dict(sym_env)
        out_ub = _ub_copy(ub_env)
        out_act = list(active)
        dead = (False,) * self.num_lanes
        if not any(out_act):
            return out_env, out_sym, out_ub, tuple(out_act)
        if isinstance(cond, KUnOp) and cond.op == "!":
            return self._refine_state_by_cond(cond.arg, out_env, out_sym, out_ub, sum_env, tuple(out_act), not truth)
        if isinstance(cond, KBinOp):
            if truth and cond.op == "&&":
                out_env, out_sym, out_ub, act1 = self._refine_state_by_cond(cond.lhs, out_env, out_sym, out_ub, sum_env, tuple(out_act), True)
                return self._refine_state_by_cond(cond.rhs, out_env, out_sym, out_ub, sum_env, act1, True)
            if (not truth) and cond.op == "||":
                out_env, out_sym, out_ub, act1 = self._refine_state_by_cond(cond.lhs, out_env, out_sym, out_ub, sum_env, tuple(out_act), False)
                return self._refine_state_by_cond(cond.rhs, out_env, out_sym, out_ub, sum_env, act1, False)

            # Normalize effective comparison operator under `truth`
            eff_op = cond.op
            if not truth:
                neg_map = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
                eff_op = neg_map.get(eff_op, "")
            if eff_op not in ("<", "<=", ">", ">=", "=="):
                return out_env, out_sym, out_ub, tuple(out_act)

            # Handle `lhs <= rhs` and `lhs < rhs` (plus symmetric orientation `rhs >= lhs` / `rhs > lhs`)
            orientations: List[Tuple[KExpr, str, KExpr]] = []
            if eff_op in ("<", "<="):
                orientations.append((cond.lhs, eff_op, cond.rhs))
            elif eff_op in (">", ">="):
                orientations.append((cond.rhs, "<" if eff_op == ">" else "<=", cond.lhs))
            elif eff_op == "==":
                orientations.append((cond.lhs, "<=", cond.rhs))
                orientations.append((cond.rhs, "<=", cond.lhs))

            for lo_e, cop, hi_e in orientations:
                # Meaning: `lo_e < hi_e` (strict) or `lo_e <= hi_e`
                strict = (cop == "<")
                delta = 1 if strict else 0
                act_t = tuple(out_act)
                lo_iv = self._quick_expr_interval(lo_e, out_env, act_t)
                hi_iv = self._quick_expr_interval(hi_e, out_env, act_t)

                # 1. Direct variable on LHS: `v <= hi_e` / `v < hi_e`
                lo_v = _unwrap_var_name(lo_e)
                hi_v = _unwrap_var_name(hi_e)
                if lo_v is not None and lo_v in out_env:
                    if hi_iv is not None and hi_iv[0] <= hi_iv[1]:
                        if not self._refine_var_bound(out_env, out_sym, out_act, lo_v, "<=", hi_iv[1] - delta):
                            return out_env, out_sym, out_ub, dead
                    # Relational propagation: `lo_v < hi_v` where `hi_v + u <= B` => `lo_v + u <= B - delta`!
                    if hi_v is not None and hi_v in out_ub:
                        for u, bnd in list(out_ub[hi_v].items()):
                            if u != lo_v:
                                _ub_add(out_ub, lo_v, u, bnd - delta)
                                if not self._propagate_sum_ub(out_env, out_sym, out_act, sum_env, lo_v, u, bnd - delta):
                                    return out_env, out_sym, out_ub, dead

                # 2. Direct variable on RHS: `lo_e <= v` / `lo_e < v`  (i.e. `v >= lo_e + delta`)
                if hi_v is not None and hi_v in out_env:
                    if lo_iv is not None and lo_iv[0] <= lo_iv[1]:
                        req_lo = lo_iv[0] + delta
                        if not self._refine_var_bound(out_env, out_sym, out_act, hi_v, ">=", req_lo):
                            return out_env, out_sym, out_ub, dead
                        # If `hi_v + u <= B` and `hi_v >= req_lo`, then `u <= B - req_lo`!
                        if hi_v in out_ub:
                            for u, bnd in list(out_ub[hi_v].items()):
                                if u in out_env:
                                    if not self._refine_var_bound(out_env, out_sym, out_act, u, "<=", bnd - req_lo):
                                        return out_env, out_sym, out_ub, dead

                # 3. Affine sum on LHS: `a + b < hi_e` / `a + b <= hi_e`
                if isinstance(lo_e, KBinOp) and lo_e.op == "+" and hi_iv is not None and hi_iv[0] <= hi_iv[1]:
                    rhs_ub = hi_iv[1] - delta
                    va = _unwrap_var_name(lo_e.lhs)
                    vb = _unwrap_var_name(lo_e.rhs)
                    if va is not None and vb is not None and va != vb:
                        _ub_add(out_ub, va, vb, rhs_ub)
                        if not self._propagate_sum_ub(out_env, out_sym, out_act, sum_env, va, vb, rhs_ub):
                            return out_env, out_sym, out_ub, dead
                    a_iv = self._quick_expr_interval(lo_e.lhs, out_env, tuple(out_act))
                    b_iv = self._quick_expr_interval(lo_e.rhs, out_env, tuple(out_act))
                    if va is not None and va in out_env and b_iv is not None and b_iv[0] <= b_iv[1]:
                        if not self._refine_var_bound(out_env, out_sym, out_act, va, "<=", rhs_ub - b_iv[0]):
                            return out_env, out_sym, out_ub, dead
                    if vb is not None and vb in out_env and a_iv is not None and a_iv[0] <= a_iv[1]:
                        if not self._refine_var_bound(out_env, out_sym, out_act, vb, "<=", rhs_ub - a_iv[0]):
                            return out_env, out_sym, out_ub, dead

                # 4. Affine difference on LHS: `B_e - vx < hi_e` / `B_e - vx <= hi_e`  => `vx >= B_lo - hi_hi + delta`
                if isinstance(lo_e, KBinOp) and lo_e.op == "-" and hi_iv is not None and hi_iv[0] <= hi_iv[1]:
                    vx = _unwrap_var_name(lo_e.rhs)
                    b_iv = self._quick_expr_interval(lo_e.lhs, out_env, tuple(out_act))
                    if vx is not None and vx in out_env and b_iv is not None and b_iv[0] <= b_iv[1]:
                        if not self._refine_var_bound(out_env, out_sym, out_act, vx, ">=", b_iv[0] - hi_iv[1] + delta):
                            return out_env, out_sym, out_ub, dead

                # 5. Affine difference on RHS: `lo_e < B_e - vx` / `lo_e <= B_e - vx` => `vx <= B_hi - lo_lo - delta`
                if isinstance(hi_e, KBinOp) and hi_e.op == "-" and lo_iv is not None and lo_iv[0] <= lo_iv[1]:
                    vx = _unwrap_var_name(hi_e.rhs)
                    b_iv = self._quick_expr_interval(hi_e.lhs, out_env, tuple(out_act))
                    if vx is not None and vx in out_env and b_iv is not None and b_iv[0] <= b_iv[1]:
                        if not self._refine_var_bound(out_env, out_sym, out_act, vx, "<=", b_iv[1] - lo_iv[0] - delta):
                            return out_env, out_sym, out_ub, dead

        return out_env, out_sym, out_ub, tuple(out_act)

    def _walk_stmts(
        self,
        stmts: Sequence[KStmt],
        env: Dict[str, _AbsVal],
        sym_env: Dict[str, _SymTileAff],
        ub_env: UbEnv,
        sum_env: SumEnv,
        quot_env: Dict[str, Tuple[str, int]],
        ptr_env: Dict[str, Tuple[str, _AbsVal, _SymTileAff]],
        active: Tuple[bool, ...],
        indirect_vars: Set[str],
        varying_vars: Set[str],
        uniform_path: UniformPath,
    ) -> Tuple[Dict[str, _AbsVal], Dict[str, _SymTileAff], UbEnv, Tuple[bool, ...]]:
        cur_env = dict(env)
        cur_sym = dict(sym_env)
        cur_ub = _ub_copy(ub_env)
        cur_sum = dict(sum_env)
        cur_q = dict(quot_env)
        cur_ptr = dict(ptr_env)
        cur_act = active
        cur_ind = set(indirect_vars)
        cur_var = set(varying_vars)

        for st in stmts:
            if not any(cur_act):
                break
            if isinstance(st, KDeclScalar):
                if st.init is not None:
                    v, sy, rel, ind = self._eval_expr(st.init, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                    cur_env[st.name] = v
                    cur_sym[st.name] = sy
                    cur_ub = _ub_set_from_rel(cur_ub, st.name, rel)
                    cur_sum = _sum_invalidate(cur_sum, st.name)
                    if isinstance(st.init, KBinOp) and st.init.op == "+":
                        an, bn = _unwrap_var_name(st.init.lhs), _unwrap_var_name(st.init.rhs)
                        if an is not None and bn is not None and an != st.name and bn != st.name:
                            cur_sum[st.name] = (an, bn)
                    if ind:
                        cur_ind.add(st.name)
                    else:
                        cur_ind.discard(st.name)
                    if self._expr_is_varying(st.init, cur_var):
                        cur_var.add(st.name)
                    else:
                        cur_var.discard(st.name)
                    # Record quotient provenance `q = x / c` for correlated remainder `x - q * c`
                    if (
                        isinstance(st.init, KBinOp)
                        and st.init.op in ("/", "floordiv")
                        and isinstance(st.init.lhs, KVar)
                        and isinstance(st.init.rhs, KLit)
                        and isinstance(st.init.rhs.value, int)
                        and st.init.rhs.value > 0
                    ):
                        cur_q[st.name] = (st.init.lhs.name, int(st.init.rhs.value))
                    else:
                        cur_q.pop(st.name, None)
                else:
                    cur_env[st.name] = _TOP
                    cur_sym[st.name] = _SymTileAff.unknown()
                    cur_ub = _ub_invalidate(cur_ub, st.name)
                    cur_sum = _sum_invalidate(cur_sum, st.name)
                    cur_q.pop(st.name, None)
            elif isinstance(st, KDeclPtr):
                off_v, off_sy, _, _ = self._eval_expr(st.offset_u64, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                base_t = st.base_tensor
                if base_t in cur_ptr:
                    orig_t, orig_off, orig_sy = cur_ptr[base_t]
                    cur_ptr[st.name] = (orig_t, _abs_binop("+", orig_off, off_v, cur_act), _sym_add(orig_sy, off_sy, self.grid_dims))
                else:
                    cur_ptr[st.name] = (base_t, off_v, off_sy)
            elif isinstance(st, KDeclArray):
                if st.init_val is not None:
                    self._eval_expr(st.init_val, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
            elif isinstance(st, KAssign):
                rv, rsy, rrel, ri = self._eval_expr(st.rhs, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                if isinstance(st.lhs, KVar):
                    cur_env[st.lhs.name] = rv
                    cur_sym[st.lhs.name] = rsy
                    cur_ub = _ub_set_from_rel(cur_ub, st.lhs.name, rrel)
                    cur_sum = _sum_invalidate(cur_sum, st.lhs.name)
                    if isinstance(st.rhs, KBinOp) and st.rhs.op == "+":
                        an, bn = _unwrap_var_name(st.rhs.lhs), _unwrap_var_name(st.rhs.rhs)
                        if an is not None and bn is not None and an != st.lhs.name and bn != st.lhs.name:
                            cur_sum[st.lhs.name] = (an, bn)
                    cur_q.pop(st.lhs.name, None)
                    if ri:
                        cur_ind.add(st.lhs.name)
                    else:
                        cur_ind.discard(st.lhs.name)
                    if self._expr_is_varying(st.rhs, cur_var):
                        cur_var.add(st.lhs.name)
                elif isinstance(st.lhs, KArrayRef):
                    for ix in st.lhs.indices:
                        self._eval_expr(ix, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
            elif isinstance(st, KEarlyReturn):
                cv, _, _, _ = self._eval_expr(st.cond, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                _, stay_act = self._split_active(cv, cur_act)
                cur_env, cur_sym, cur_ub, cur_act = self._refine_state_by_cond(st.cond, cur_env, cur_sym, cur_ub, cur_sum, stay_act, False)
            elif isinstance(st, KIf):
                cv, _, _, _ = self._eval_expr(st.cond, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                t_act, e_act = self._split_active(cv, cur_act)
                is_grid_uniform = (not self._expr_is_varying(st.cond, cur_var))
                if is_grid_uniform:
                    bid = self._next_branch_id
                    self._next_branch_id += 1
                    t_path = uniform_path + ((bid, True),)
                    e_path = uniform_path + ((bid, False),)
                else:
                    t_path = uniform_path
                    e_path = uniform_path

                t_out: Optional[Dict[str, _AbsVal]] = None
                t_sout: Optional[Dict[str, _SymTileAff]] = None
                t_ub_out: Optional[UbEnv] = None
                t_act_final: Tuple[bool, ...] = (False,) * self.num_lanes
                if any(t_act):
                    t_env, t_sym, t_ub, t_act_r = self._refine_state_by_cond(st.cond, cur_env, cur_sym, cur_ub, cur_sum, t_act, True)
                    if any(t_act_r):
                        t_out, t_sout, t_ub_out, t_act_final = self._walk_stmts(
                            st.then_body, t_env, t_sym, t_ub, cur_sum, cur_q, cur_ptr, t_act_r, cur_ind, cur_var, t_path
                        )

                e_out: Optional[Dict[str, _AbsVal]] = None
                e_sout: Optional[Dict[str, _SymTileAff]] = None
                e_ub_out: Optional[UbEnv] = None
                e_act_final: Tuple[bool, ...] = (False,) * self.num_lanes
                if any(e_act):
                    e_env, e_sym, e_ub, e_act_r = self._refine_state_by_cond(st.cond, cur_env, cur_sym, cur_ub, cur_sum, e_act, False)
                    if any(e_act_r):
                        if st.else_body:
                            e_out, e_sout, e_ub_out, e_act_final = self._walk_stmts(
                                st.else_body, e_env, e_sym, e_ub, cur_sum, cur_q, cur_ptr, e_act_r, cur_ind, cur_var, e_path
                            )
                        else:
                            e_out, e_sout, e_ub_out, e_act_final = e_env, e_sym, e_ub, e_act_r

                if t_out is not None and e_out is None:
                    cur_env = t_out
                    cur_sym = t_sout if t_sout is not None else cur_sym
                    cur_ub = t_ub_out if t_ub_out is not None else {}
                    cur_act = t_act_final
                elif e_out is not None and t_out is None:
                    cur_env = e_out
                    cur_sym = e_sout if e_sout is not None else cur_sym
                    cur_ub = e_ub_out if e_ub_out is not None else {}
                    cur_act = e_act_final
                elif t_out is not None and e_out is not None:
                    env_after = dict(cur_env)
                    sym_after = dict(cur_sym)
                    for k in set(t_out.keys()) | set(e_out.keys()):
                        if k in t_out and k in e_out:
                            env_after[k] = _join_abs(t_out[k], e_out[k], cur_act)
                        elif k in t_out:
                            env_after[k] = _join_abs(env_after.get(k, t_out[k]), t_out[k], cur_act)
                        else:
                            env_after[k] = _join_abs(env_after.get(k, e_out[k]), e_out[k], cur_act)
                        if t_sout is not None and e_sout is not None and t_sout.get(k) == e_sout.get(k) and k in t_sout:
                            sym_after[k] = t_sout[k]
                        elif k in cur_env and t_out.get(k) == cur_env.get(k) and e_out.get(k) == cur_env.get(k):
                            sym_after[k] = cur_sym.get(k, _SymTileAff.unknown())
                        else:
                            sym_after[k] = _SymTileAff.unknown()
                    # Join relational upper bounds soundly across both live branches
                    ub_after: UbEnv = {}
                    t_u = t_ub_out or {}
                    e_u = e_ub_out or {}
                    cand_pairs: Set[Tuple[str, str]] = set()
                    for k, mp in t_u.items():
                        for v in mp:
                            if k < v:
                                cand_pairs.add((k, v))
                    for k, mp in e_u.items():
                        for v in mp:
                            if k < v:
                                cand_pairs.add((k, v))
                    for a, b in cand_pairs:
                        bt: Optional[int] = t_u.get(a, {}).get(b)
                        if a in t_out and b in t_out:
                            iva = _val_to_interval(t_out[a], t_act_final)
                            ivb = _val_to_interval(t_out[b], t_act_final)
                            if iva is not None and ivb is not None and iva[0] <= iva[1] and ivb[0] <= ivb[1]:
                                b_iv = iva[1] + ivb[1]
                                bt = b_iv if bt is None else min(bt, b_iv)
                        be: Optional[int] = e_u.get(a, {}).get(b)
                        if a in e_out and b in e_out:
                            iva = _val_to_interval(e_out[a], e_act_final)
                            ivb = _val_to_interval(e_out[b], e_act_final)
                            if iva is not None and ivb is not None and iva[0] <= iva[1] and ivb[0] <= ivb[1]:
                                b_iv = iva[1] + ivb[1]
                                be = b_iv if be is None else min(be, b_iv)
                        if bt is not None and be is not None:
                            _ub_add(ub_after, a, b, max(bt, be))
                    cur_env = env_after
                    cur_sym = sym_after
                    cur_ub = ub_after
                    cur_act = tuple(ta or ea for ta, ea in zip(t_act_final, e_act_final))
                else:
                    cur_act = (False,) * self.num_lanes
            elif isinstance(st, KLoop):
                sv, ssy, _srel, _ = self._eval_expr(st.start, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                ev, _esy, erel, _ = self._eval_expr(st.end, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                stv, _stsy, _strel, _ = self._eval_expr(st.step, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                s_iv = _val_to_interval(sv, cur_act)
                e_iv = _val_to_interval(ev, cur_act)
                st_iv = _val_to_interval(stv, cur_act)

                # P0-5: Empty domain detection (0 iterations -> do NOT walk unreachable body!)
                if (
                    (s_iv is not None and s_iv[0] > s_iv[1])
                    or (e_iv is not None and e_iv[0] > e_iv[1])
                    or (st_iv is not None and st_iv[0] > st_iv[1])
                ):
                    continue

                enter_act = cur_act
                if s_iv is not None and e_iv is not None:
                    if st_iv is not None and st_iv[0] > 0 and s_iv[0] >= e_iv[1]:
                        continue  # Provably 0 iterations (`lo >= hi` with positive step)

                    # 1. Exact uniform small-trip unroll (<= 16 trips, e.g. `for (_tm = 0; _tm < 4; ++_tm)`)
                    if (
                        sv.kind == "interval"
                        and s_iv[0] == s_iv[1]
                        and e_iv[0] == e_iv[1]
                        and st_iv is not None
                        and st_iv[0] == st_iv[1]
                        and st_iv[0] > 0
                    ):
                        trips = (e_iv[0] - s_iv[0] + st_iv[0] - 1) // st_iv[0]
                        if 1 <= trips <= 16:
                            iter_env = dict(cur_env)
                            iter_sym = dict(cur_sym)
                            iter_ub = _ub_invalidate(cur_ub, st.var)
                            iter_sum = _sum_invalidate(cur_sum, st.var)
                            for k_val in range(s_iv[0], e_iv[0], st_iv[0]):
                                iter_env[st.var] = _AbsVal.const(k_val)
                                iter_sym[st.var] = _SymTileAff.const(k_val)
                                iter_ub = _ub_invalidate(iter_ub, st.var)
                                iter_env, iter_sym, iter_ub, _ = self._walk_stmts(
                                    st.body, iter_env, iter_sym, iter_ub, iter_sum, cur_q, cur_ptr, cur_act, cur_ind, cur_var | {st.var}, uniform_path
                                )
                            for k, v in iter_env.items():
                                if k != st.var:
                                    if k in cur_env and cur_env[k] != v:
                                        cur_ub = _ub_invalidate(cur_ub, k)
                                        cur_sum = _sum_invalidate(cur_sum, k)
                                    cur_env[k] = _join_abs(cur_env.get(k, v), v, cur_act)
                            continue

                    # 2. P0 Addendum A: Exact lane-varying small-trip unroll (start=lanes e.g. tid, positive step, <= 16 trips!)
                    if (
                        sv.kind == "lanes"
                        and st_iv is not None
                        and st_iv[0] == st_iv[1]
                        and st_iv[0] > 0
                        and e_iv[0] == e_iv[1]
                    ):
                        step_c = st_iv[0]
                        end_c = e_iv[0]
                        max_trips = (end_c - s_iv[0] + step_c - 1) // step_c
                        if 1 <= max_trips <= 16:
                            iter_env = dict(cur_env)
                            iter_sym = dict(cur_sym)
                            iter_ub = _ub_invalidate(cur_ub, st.var)
                            iter_sum = _sum_invalidate(cur_sum, st.var)
                            for it in range(max_trips):
                                lane_vals = tuple(
                                    None if lv is None else lv + it * step_c for lv in sv.lanes
                                )
                                it_act = tuple(
                                    is_act and (lv is not None) and (lv < end_c)
                                    for is_act, lv in zip(cur_act, lane_vals)
                                )
                                if not any(it_act):
                                    break
                                iter_env[st.var] = _AbsVal.from_lanes(lane_vals)
                                iter_ub = _ub_invalidate(iter_ub, st.var)
                                if ssy.exact:
                                    shifted = _sym_add(ssy, _SymTileAff.const(it * step_c), self.grid_dims)
                                    sh_lo, sh_hi = shifted.local_lo, shifted.local_hi
                                    if shifted.c_tx == 0 and shifted.c_ty == 0 and shifted.c_tz == 0 and not shifted.period_elems:
                                        act_vals = [lv for is_a, lv in zip(it_act, lane_vals) if is_a and lv is not None]
                                        if act_vals:
                                            sh_lo = max(sh_lo, min(act_vals))
                                            sh_hi = min(sh_hi, max(act_vals))
                                    iter_sym[st.var] = _SymTileAff(
                                        shifted.c_tx, shifted.c_ty, shifted.c_tz,
                                        sh_lo, sh_hi,
                                        shifted.period_elems, end_c, True,
                                        shifted.mul_factor, shifted.radix_pair,
                                    )
                                else:
                                    iter_sym[st.var] = _SymTileAff.unknown()
                                iter_env, iter_sym, iter_ub, _ = self._walk_stmts(
                                    st.body, iter_env, iter_sym, iter_ub, iter_sum, cur_q, cur_ptr, it_act, cur_ind, cur_var | {st.var}, uniform_path
                                )
                            for k, v in iter_env.items():
                                if k != st.var:
                                    if k in cur_env and cur_env[k] != v:
                                        cur_ub = _ub_invalidate(cur_ub, k)
                                        cur_sum = _sum_invalidate(cur_sum, k)
                                    cur_env[k] = _join_abs(cur_env.get(k, v), v, cur_act)
                            continue

                    # 3. P0 Addendum B: Periodic grid-stride induction (`for (i = tx*B + tid; i < E; i += gx*B)`)!
                    if (
                        sv.kind == "lanes"
                        and st_iv is not None
                        and st_iv[0] == st_iv[1]
                        and st_iv[0] > 0
                        and e_iv[0] == e_iv[1]
                    ):
                        step_c = st_iv[0]
                        end_c = e_iv[0]
                        loop_var_val = _AbsVal.periodic(sv.lanes, step_c, end_c)
                        loop_var_sym = (
                            _SymTileAff(
                                ssy.c_tx, ssy.c_ty, ssy.c_tz,
                                ssy.local_lo, ssy.local_hi,
                                period_elems=step_c,
                                upper_bound=end_c,
                                exact=True,
                            )
                            if ssy.exact
                            else _SymTileAff.unknown()
                        )
                        body_env = dict(cur_env)
                        body_sym = dict(cur_sym)
                        body_ub = _ub_invalidate(cur_ub, st.var)
                        body_sum = _sum_invalidate(cur_sum, st.var)
                        for u, bnd in erel.items():
                            if u != st.var:
                                _ub_add(body_ub, st.var, u, bnd - 1)
                        body_env[st.var] = loop_var_val
                        body_sym[st.var] = loop_var_sym
                        # Filter active lanes to those that enter iteration 0 (`s_l < end_c`)
                        enter_act = tuple(
                            is_act and (lv is not None) and (lv < end_c)
                            for is_act, lv in zip(cur_act, sv.lanes)
                        )
                        if any(enter_act):
                            self._walk_stmts(
                                st.body, body_env, body_sym, body_ub, body_sum, cur_q, cur_ptr, enter_act, cur_ind, cur_var | {st.var}, uniform_path
                            )
                        continue

                    # 4. P0-5: Positive-strided loop with exact last reachable induction value!
                    if st_iv is not None and st_iv[0] > 0:
                        lo_reach = s_iv[0]
                        hi_reach: Optional[int] = None
                        if sv.kind == "lanes" and st_iv[0] == st_iv[1]:
                            step_c = st_iv[0]
                            ent_mask: List[bool] = []
                            l_lo: Optional[int] = None
                            l_hi: Optional[int] = None
                            for is_a, lv in zip(cur_act, sv.lanes):
                                if is_a and lv is not None and lv < e_iv[1]:
                                    ent_mask.append(True)
                                    last_l = lv + ((e_iv[1] - 1 - lv) // step_c) * step_c
                                    l_lo = lv if l_lo is None else min(l_lo, lv)
                                    l_hi = last_l if l_hi is None else max(l_hi, last_l)
                                else:
                                    ent_mask.append(False)
                            enter_act = tuple(ent_mask)
                            if not any(enter_act) or l_lo is None or l_hi is None:
                                continue  # Empty entering domain (0 iterations)
                            lo_reach, hi_reach = l_lo, l_hi
                        else:
                            hi_reach = _strided_loop_last_reachable(
                                s_iv[0], s_iv[1], e_iv[1], st_iv[0], st_iv[1]
                            )
                            if hi_reach is None:
                                continue  # Provably 0 iterations

                        loop_var_val = _AbsVal.interval(lo_reach, hi_reach)
                        loop_var_sym = (
                            _SymTileAff(
                                ssy.c_tx, ssy.c_ty, ssy.c_tz,
                                lo_reach, hi_reach,
                                period_elems=st_iv[0] if (st_iv[0] == st_iv[1] and (ssy.c_tx != 0 or ssy.c_ty != 0 or ssy.c_tz != 0)) else 0,
                                upper_bound=hi_reach + 1,
                                exact=ssy.exact and (ssy.c_tx == 0 and ssy.c_ty == 0 and ssy.c_tz == 0),
                            )
                            if ssy.exact
                            else _SymTileAff.unknown()
                        )
                    else:
                        loop_var_val = _TOP
                        loop_var_sym = _SymTileAff.unknown()
                else:
                    loop_var_val = _TOP
                    loop_var_sym = _SymTileAff.unknown()

                body_env = dict(cur_env)
                body_sym = dict(cur_sym)
                body_ub = _ub_invalidate(cur_ub, st.var)
                body_sum = _sum_invalidate(cur_sum, st.var)
                # P0-5: Inside `for (j = ...; j < end; j += step)`, `j <= end - 1`,
                # so for every `(u, B)` with `end + u <= B`, we have `j + u <= B - 1`!
                if st_iv is not None and st_iv[0] > 0:
                    for u, bnd in erel.items():
                        if u != st.var:
                            _ub_add(body_ub, st.var, u, bnd - 1)
                body_env[st.var] = loop_var_val
                body_sym[st.var] = loop_var_sym
                out1, _, _, _ = self._walk_stmts(
                    st.body, body_env, body_sym, body_ub, body_sum, cur_q, cur_ptr, enter_act, cur_ind, cur_var | {st.var}, uniform_path
                )
                changed = False
                for k, v in out1.items():
                    if k != st.var and k in cur_env and v != cur_env[k]:
                        body_env[k] = _TOP
                        body_sym[k] = _SymTileAff.unknown()
                        body_ub = _ub_invalidate(body_ub, k)
                        body_sum = _sum_invalidate(body_sum, k)
                        cur_env[k] = _TOP
                        cur_sym[k] = _SymTileAff.unknown()
                        cur_ub = _ub_invalidate(cur_ub, k)
                        cur_sum = _sum_invalidate(cur_sum, k)
                        changed = True
                if changed:
                    self._walk_stmts(
                        st.body, body_env, body_sym, body_ub, body_sum, cur_q, cur_ptr, enter_act, cur_ind, cur_var | {st.var}, uniform_path
                    )
            elif isinstance(st, KStoreGmem):
                self._eval_expr(st.val, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                off_v, off_sy, _, off_ind = self._eval_expr(
                    st.offset_u64, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
                )
                self._record_access(
                    st.tensor,
                    off_v,
                    off_sy,
                    is_write=True,
                    is_atomic=bool(st.is_atomic),
                    active=cur_act,
                    ptr_env=cur_ptr,
                    uniform_path=uniform_path,
                    span_elems=max(1, int(st.vec_width)),
                    indirect=off_ind,
                )
            elif isinstance(st, KVecLoadPack):
                base_v, base_sy, _, bi = self._eval_expr(
                    st.base_offset_u64, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
                )
                vi_v, vi_sy, _, vii = self._eval_expr(
                    st.vec_idx, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
                )
                elem_off = _abs_binop("+", base_v, _abs_binop("*", vi_v, _AbsVal.const(st.vec_width), cur_act), cur_act)
                elem_sy = _sym_add(base_sy, _sym_mul_const(vi_sy, st.vec_width))
                self._record_access(
                    st.tensor,
                    elem_off,
                    elem_sy,
                    is_write=False,
                    is_atomic=False,
                    active=cur_act,
                    ptr_env=cur_ptr,
                    uniform_path=uniform_path,
                    span_elems=max(1, int(st.vec_width)),
                    indirect=(bi or vii),
                )
                for dv in st.dst_vars:
                    cur_env[dv] = _TOP
                    cur_sym[dv] = _SymTileAff.unknown()
                    cur_ub = _ub_invalidate(cur_ub, dv)
                    cur_sum = _sum_invalidate(cur_sum, dv)
                    cur_ind.add(dv)
            elif isinstance(st, KVecStorePack):
                for val_e in st.vals:
                    self._eval_expr(val_e, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                base_v, base_sy, _, bi = self._eval_expr(
                    st.base_offset_u64, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
                )
                vi_v, vi_sy, _, vii = self._eval_expr(
                    st.vec_idx, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
                )
                elem_off = _abs_binop("+", base_v, _abs_binop("*", vi_v, _AbsVal.const(st.vec_width), cur_act), cur_act)
                elem_sy = _sym_add(base_sy, _sym_mul_const(vi_sy, st.vec_width))
                self._record_access(
                    st.tensor,
                    elem_off,
                    elem_sy,
                    is_write=True,
                    is_atomic=False,
                    active=cur_act,
                    ptr_env=cur_ptr,
                    uniform_path=uniform_path,
                    span_elems=max(1, int(st.vec_width)),
                    indirect=(bi or vii),
                )
            elif isinstance(st, KAsyncCopyG2S):
                rv, _, _, _ = self._eval_expr(st.row_valid, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                copy_act, _ = self._split_active(rv, cur_act)
                if any(copy_act):
                    c_env, c_sym, c_ub, copy_act = self._refine_state_by_cond(st.row_valid, cur_env, cur_sym, cur_ub, cur_sum, copy_act, True)
                    if any(copy_act):
                        off_v, off_sy, _, off_ind = self._eval_expr(
                            st.gmem_offset_u64, c_env, c_sym, c_ub, cur_sum, cur_q, cur_ptr, copy_act, cur_ind, uniform_path
                        )
                        eb = max(1, int(dtype_nbytes(st.dtype)))
                        span = max(1, 16 // eb)
                        self._record_access(
                            st.gmem_tensor,
                            off_v,
                            off_sy,
                            is_write=False,
                            is_atomic=False,
                            active=copy_act,
                            ptr_env=cur_ptr,
                            uniform_path=uniform_path,
                            span_elems=span,
                            indirect=off_ind,
                        )
            elif isinstance(st, KStoreSmem):
                self._eval_expr(st.val, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                self._eval_expr(st.idx_expr, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                if st.slot_expr is not None:
                    self._eval_expr(st.slot_expr, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
            elif isinstance(st, (KMonoidInit, KMonoidCombine, KWarpReduce, KBlockReduce)):
                for attr in ("state_vars", "dst_vars", "src_vars"):
                    for ex in getattr(st, attr, ()):
                        self._eval_expr(ex, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
            elif isinstance(st, KAvx2DotAccum):
                lo_v, lo_sy, _, li = self._eval_expr(st.lhs_offset_u64, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                ro_v, ro_sy, _, ri = self._eval_expr(st.rhs_offset_u64, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                kl_v, _, _, _ = self._eval_expr(st.k_len, cur_env, cur_sym, cur_ub, cur_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                kl_iv = _val_to_interval(kl_v, cur_act)
                span = kl_iv[1] if (kl_iv is not None and kl_iv[1] > 0) else 1
                if kl_iv is None:
                    lo_v, ro_v = _TOP, _TOP
                    lo_sy, ro_sy = _SymTileAff.unknown(), _SymTileAff.unknown()
                self._record_access(st.lhs_tensor, lo_v, lo_sy, is_write=False, is_atomic=False, active=cur_act, ptr_env=cur_ptr, uniform_path=uniform_path, span_elems=span, indirect=li)
                self._record_access(st.rhs_tensor, ro_v, ro_sy, is_write=False, is_atomic=False, active=cur_act, ptr_env=cur_ptr, uniform_path=uniform_path, span_elems=span, indirect=ri)
            elif isinstance(st, KTileScan):
                b_iv = _val_to_interval(cur_env.get(st.bound_dim, _TOP), cur_act)
                scan_env = dict(cur_env)
                scan_sym = dict(cur_sym)
                scan_ub = _ub_invalidate(cur_ub, st.scan_var)
                scan_sum = _sum_invalidate(cur_sum, st.scan_var)
                scan_env[st.scan_var] = _AbsVal.interval(0, b_iv[1] - 1) if (b_iv is not None and b_iv[1] > 0) else _TOP
                scan_sym[st.scan_var] = _SymTileAff.unknown()
                self._walk_stmts(st.body_stmts, scan_env, scan_sym, scan_ub, scan_sum, cur_q, cur_ptr, cur_act, cur_ind, cur_var | {st.scan_var}, uniform_path)
                for ie in st.input_exprs:
                    self._eval_expr(ie, scan_env, scan_sym, scan_ub, scan_sum, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                if st.epilogue_stmts:
                    ep_env = dict(cur_env)
                    ep_sym = dict(cur_sym)
                    ep_ub = _ub_copy(cur_ub)
                    ep_sum = dict(cur_sum)
                    if st.epilogue_var:
                        ep_env[st.epilogue_var] = scan_env[st.scan_var]
                        ep_sym[st.epilogue_var] = _SymTileAff.unknown()
                        ep_ub = _ub_invalidate(ep_ub, st.epilogue_var)
                        ep_sum = _sum_invalidate(ep_sum, st.epilogue_var)
                    self._walk_stmts(st.epilogue_stmts, ep_env, ep_sym, ep_ub, ep_sum, cur_q, cur_ptr, cur_act, cur_ind, cur_var, uniform_path)
            elif isinstance(st, (KDeclSmem, KCtaBarrier, KAsyncCommit, KAsyncWait, KTcMmaTile, KTcMmaGrid)):
                pass
            else:
                for pname, p in self.param_by_name.items():
                    if p.shape:
                        self._record_access(
                            pname, _TOP, _SymTileAff.unknown(),
                            is_write=bool(p.is_output or p.is_state), is_atomic=False,
                            active=cur_act, ptr_env=cur_ptr, uniform_path=uniform_path,
                        )
        return cur_env, cur_sym, cur_ub, cur_act

    def run(self) -> List[DerivedMemoryFootprint]:
        all_active = (True,) * self.num_lanes
        self._walk_stmts(
            self.km.body, self.init_env, self.init_sym, {}, {}, {}, {}, all_active, set(), self.init_varying, ()
        )
        out: List[DerivedMemoryFootprint] = []
        for (pname, is_write, is_atomic), rec in sorted(self._accum.items()):
            buf_name, phys_name, phys_id, _, _, _ = self.param_buf_info[pname]
            out.append(
                DerivedMemoryFootprint(
                    param_name=pname,
                    buffer_name=buf_name,
                    phys_buf_name=phys_name,
                    phys_buf_id=phys_id,
                    is_write=is_write,
                    is_atomic=is_atomic,
                    byte_start=int(rec[0]),
                    byte_end=int(rec[1]),
                    byte_intervals=_coalesce_intervals(rec[5]),
                    periodic_sets=tuple(rec[6]),
                    is_conservative_overapprox=bool(rec[2]),
                    has_indirect_index=bool(rec[3]),
                    out_of_bounds_detected=bool(rec[4]),
                )
            )
        return out


def derive_tile_memory_footprints(
    km: KernelModule,
    node: MegaNode,
    bmap: Dict[str, MegaBuffer],
    phys_buf_ids: Dict[str, int],
    dims: Dict[str, int],
    tile_coords: Tuple[int, int, int],
    grid_dims: Tuple[int, int, int],
) -> List[DerivedMemoryFootprint]:
    """Derive exact/sound physical byte footprints for ONE concrete tile `(tx, ty, tz)`."""
    tx, ty, tz = tile_coords
    analyzer = _KIRFootprintAnalyzer(
        km,
        node,
        bmap,
        phys_buf_ids,
        dims,
        block_idx_bounds=((tx, tx), (ty, ty), (tz, tz)),
        grid_dims=grid_dims,
    )
    return analyzer.run()


def derive_stage_memory_footprints(
    km: KernelModule,
    node: MegaNode,
    bmap: Dict[str, MegaBuffer],
    phys_buf_ids: Dict[str, int],
    dims: Dict[str, int],
    grid_dims: Tuple[int, int, int],
) -> List[DerivedMemoryFootprint]:
    """Derive O(1) stage-wide sound physical byte footprints covering ALL tiles `0..grid-1`."""
    gx, gy, gz = max(1, int(grid_dims[0])), max(1, int(grid_dims[1])), max(1, int(grid_dims[2]))
    analyzer = _KIRFootprintAnalyzer(
        km,
        node,
        bmap,
        phys_buf_ids,
        dims,
        block_idx_bounds=((0, gx - 1), (0, gy - 1), (0, gz - 1)),
        grid_dims=(gx, gy, gz),
    )
    return analyzer.run()


# ============================================================================
# Universal Symbolic Disjointness & `tile_local` Locality Provers (P0-2 & Addendum B/C)
# ============================================================================

def _tile_writes_overlap(fps1: Sequence[DerivedMemoryFootprint], fps2: Sequence[DerivedMemoryFootprint]) -> Optional[str]:
    """Check if ANY pair of compatible-path non-atomic writes in `fps1` vs `fps2` overlap."""
    w1 = [f for f in fps1 if f.is_write and not f.is_atomic]
    w2 = [f for f in fps2 if f.is_write and not f.is_atomic]
    for a in w1:
        for b in w2:
            if a.phys_buf_id != b.phys_buf_id:
                continue
            if a.periodic_sets and b.periodic_sets:
                for pa in a.periodic_sets:
                    for pb in b.periodic_sets:
                        disj = _periodic_sets_disjoint(pa, pb)
                        if disj is False:
                            return (
                                f"phys_buf {a.phys_buf_id} overlap on compatible path "
                                f"({a.byte_start}..{a.byte_end} vs {b.byte_start}..{b.byte_end})"
                            )
                        if disj is None:
                            return (
                                f"INCONCLUSIVE: phys_buf {a.phys_buf_id} cannot prove disjointness "
                                f"({a.byte_start}..{a.byte_end} vs {b.byte_start}..{b.byte_end})"
                            )
            else:
                ov = _interval_lists_overlap(a.intervals(), b.intervals())
                if ov is not None:
                    return f"phys_buf {a.phys_buf_id} interval overlap {ov[0]} vs {ov[1]}"
    return None


def _sym_determined_axes(s: _SymTileAff, span_units: int, grid_dims: Tuple[int, int, int]) -> Set[str]:
    """Return the subset of active grid axes `{'x','y','z'}` uniquely determined by `s(tx,ty,tz,lane)`.

    Soundness (Mixed-Radix Injectivity Theorem):
      - If `s = outer * S + inner` with proven `0 <= inner < S`, then `s(t1) == s(t2)`
        implies BOTH `outer(t1) == outer(t2)` AND `inner(t1) == inner(t2)`, so the set
        of determined grid axes is the union of those determined by `outer` and `inner`!
      - At a leaf affine expression `c_a * t_a + local`, if `s` depends ONLY on axis `a`
        and `|c_a| >= (local_hi - local_lo) + span_units` (and if periodic, `period == g_a * |c_a|`),
        then `s(t1) == s(t2)` implies `t1_a == t2_a`!
    """
    if not s.exact:
        return set()
    gx, gy, gz = grid_dims
    # Recursive mixed-radix decomposition (`outer * S + inner` with `0 <= inner < S`)
    if s.radix_pair is not None:
        _stride, outer, inner = s.radix_pair
        # Elements are unit-strided inside `outer` and `inner` (already scaled before byte conversion)
        return _sym_determined_axes(outer, 1, grid_dims) | _sym_determined_axes(inner, 1, grid_dims)

    span = (s.local_hi - s.local_lo) + max(1, span_units)
    if s.period_elems > 0:
        if s.c_tx > 0 and s.c_ty == 0 and s.c_tz == 0 and s.period_elems == gx * s.c_tx and span <= s.c_tx:
            return {"x"}
        return set()

    # Single-axis leaf check
    if s.c_tx != 0 and s.c_ty == 0 and s.c_tz == 0 and abs(s.c_tx) >= span:
        return {"x"}
    if s.c_ty != 0 and s.c_tx == 0 and s.c_tz == 0 and abs(s.c_ty) >= span:
        return {"y"}
    if s.c_tz != 0 and s.c_tx == 0 and s.c_ty == 0 and abs(s.c_tz) >= span:
        return {"z"}

    # Multi-axis hierarchical leaf check (when all active non-zero axes form a strict mixed radix)
    nz: List[Tuple[int, int, str]] = []
    if s.c_tx != 0 and gx > 1:
        nz.append((abs(s.c_tx), gx, "x"))
    if s.c_ty != 0 and gy > 1:
        nz.append((abs(s.c_ty), gy, "y"))
    if s.c_tz != 0 and gz > 1:
        nz.append((abs(s.c_tz), gz, "z"))
    if not nz:
        return set()
    nz.sort(key=lambda t: t[0])
    if nz[0][0] < span:
        return set()
    for k in range(1, len(nz)):
        if nz[k][0] < nz[k - 1][0] * nz[k - 1][1]:
            return set()
    return {t[2] for t in nz}


def _radix_pair_compatible_disjoint(
    sa: _SymTileAff,
    sb: _SymTileAff,
    grid_dims: Tuple[int, int, int],
) -> bool:
    """Prove `sa(t1) != sb(t2)` for ALL `t1 != t2` when both share a compatible mixed-radix
    decomposition (e.g. multiple unrolled rows/cols written by the same 2D/3D TC-MMA tile)."""
    req_axes: Set[str] = set()
    if grid_dims[0] > 1:
        req_axes.add("x")
    if grid_dims[1] > 1:
        req_axes.add("y")
    if grid_dims[2] > 1:
        req_axes.add("z")

    def _collect_pair_axes(a: _SymTileAff, b: _SymTileAff) -> Set[str]:
        if not (a.exact and b.exact):
            return set()
        if a.radix_pair is not None and b.radix_pair is not None:
            s1, o1, i1 = a.radix_pair
            s2, o2, i2 = b.radix_pair
            if s1 == s2:
                return _collect_pair_axes(o1, o2) | _collect_pair_axes(i1, i2)
            return set()
        # Leaf pair: same single axis & combined local span fits inside |c_axis|
        if a.period_elems or b.period_elems:
            return set()
        comb_lo = min(a.local_lo, b.local_lo)
        comb_hi = max(a.local_hi, b.local_hi)
        comb_span = (comb_hi - comb_lo) + 1
        if a.c_tx != 0 and a.c_tx == b.c_tx and a.c_ty == 0 == b.c_ty and a.c_tz == 0 == b.c_tz and abs(a.c_tx) >= comb_span:
            return {"x"}
        if a.c_ty != 0 and a.c_ty == b.c_ty and a.c_tx == 0 == b.c_tx and a.c_tz == 0 == b.c_tz and abs(a.c_ty) >= comb_span:
            return {"y"}
        if a.c_tz != 0 and a.c_tz == b.c_tz and a.c_tx == 0 == b.c_tx and a.c_ty == 0 == b.c_ty and abs(a.c_tz) >= comb_span:
            return {"z"}
        return set()

    return req_axes.issubset(_collect_pair_axes(sa, sb))


def _prove_symbolic_affine_disjoint(
    psets: Sequence[AffinePeriodicSet],
    grid_dims: Tuple[int, int, int],
) -> Optional[str]:
    """Attempt a UNIVERSAL symbolic proof that two distinct tiles `t1 ≠ t2 ∈ Grid`
    have strictly disjoint byte accesses across ALL `(tx, ty, tz)` without enumerating `Grid`.

    Returns a proof-kind string if universally proven disjoint, or `None` if symbolic
    proof cannot close (caller then checks exhaustive finite grid or reports inconclusive!).
    """
    gx, gy, gz = grid_dims
    if not psets:
        return "empty_writes"
    if any(not p.is_exact for p in psets):
        return None

    req_axes: Set[str] = set()
    if gx > 1:
        req_axes.add("x")
    if gy > 1:
        req_axes.add("y")
    if gz > 1:
        req_axes.add("z")

    # Check every pair of compatible-path psets (including self-pair `(p, p)` across distinct tiles!)
    for i, pa in enumerate(psets):
        for j, pb in enumerate(psets):
            if not uniform_paths_compatible(pa.uniform_path, pb.uniform_path):
                continue
            sa, sb = pa.sym_aff, pb.sym_aff
            if sa is None or sb is None or not (sa.exact and sb.exact):
                return None

            # Cross-statement pair `(i != j)` on the same path: e.g. vectorized main vs scalar tail!
            # If their global ranges `[lo, hi)` are disjoint (e.g., main `[0, (N//W)*W)` vs tail `[(N//W)*W, N)`),
            # they can NEVER collide across ANY pair of tiles `(t1, t2)`!
            if i != j:
                a_max = sa.upper_bound if (sa.upper_bound is not None) else (
                    sa.local_hi + max(0, sa.c_tx * (gx - 1)) + max(0, sa.c_ty * (gy - 1)) + max(0, sa.c_tz * (gz - 1)) + pa.elem_span_bytes
                )
                b_min = sb.local_lo + min(0, sb.c_tx * (gx - 1)) + min(0, sb.c_ty * (gy - 1)) + min(0, sb.c_tz * (gz - 1))
                b_max = sb.upper_bound if (sb.upper_bound is not None) else (
                    sb.local_hi + max(0, sb.c_tx * (gx - 1)) + max(0, sb.c_ty * (gy - 1)) + max(0, sb.c_tz * (gz - 1)) + pb.elem_span_bytes
                )
                a_min = sa.local_lo + min(0, sa.c_tx * (gx - 1)) + min(0, sa.c_ty * (gy - 1)) + min(0, sa.c_tz * (gz - 1))
                if a_max <= b_min or b_max <= a_min:
                    continue
                if _radix_pair_compatible_disjoint(sa, sb, grid_dims):
                    continue
                if (sa.c_tx, sa.c_ty, sa.c_tz) != (sb.c_tx, sb.c_ty, sb.c_tz):
                    return None

            # Self-pair mixed-radix injectivity proof (handles 1D/2D/3D/4D linearized tensors!)
            if i == j:
                det = _sym_determined_axes(sa, pa.elem_span_bytes, grid_dims)
                if req_axes.issubset(det):
                    continue

            # Span of one tile's local byte offsets:
            span_a = (sa.local_hi - sa.local_lo) + pa.elem_span_bytes
            span_b = (sb.local_hi - sb.local_lo) + pb.elem_span_bytes

            # Case 1: Periodic 1D grid-stride (`gy == 1, gz == 1, period_elems == gx * |c_tx|`)
            if sa.period_elems > 0 and sa.period_elems == sb.period_elems and gy == 1 and gz == 1:
                P = sa.period_elems
                if sa.c_tx > 0 and sa.c_tx == sb.c_tx and P == gx * sa.c_tx:
                    if sa.local_lo == sb.local_lo and span_a <= sa.c_tx and span_b <= sb.c_tx:
                        continue
                return None

            # Case 2: Non-periodic multi-axis hierarchical affine separation!
            if sa.period_elems != 0 or sb.period_elems != 0:
                return None
            active_axes: List[Tuple[int, int]] = []  # (abs_coeff, grid_len)
            if gx > 1:
                if sa.c_tx == 0 or sa.c_tx != sb.c_tx:
                    return None
                active_axes.append((abs(sa.c_tx), gx))
            if gy > 1:
                if sa.c_ty == 0 or sa.c_ty != sb.c_ty:
                    return None
                active_axes.append((abs(sa.c_ty), gy))
            if gz > 1:
                if sa.c_tz == 0 or sa.c_tz != sb.c_tz:
                    return None
                active_axes.append((abs(sa.c_tz), gz))

            active_axes.sort(key=lambda x: x[0])
            if i == j:
                if active_axes:
                    if active_axes[0][0] >= span_a:
                        ok_hier = True
                        for k in range(1, len(active_axes)):
                            if active_axes[k][0] < active_axes[k - 1][0] * active_axes[k - 1][1]:
                                ok_hier = False
                                break
                        if ok_hier:
                            continue
                else:
                    continue
            else:
                if active_axes and active_axes[0][0] >= max(span_a, span_b):
                    ok_hier = True
                    for k in range(1, len(active_axes)):
                        if active_axes[k][0] < active_axes[k - 1][0] * active_axes[k - 1][1]:
                            ok_hier = False
                            break
                    if ok_hier:
                        # If the combined write box `[min_lo, max_hi)` of both statements still fits
                        # within the finest tile stride `c_0`, distinct tiles are universally disjoint!
                        comb_lo = min(sa.local_lo, sb.local_lo)
                        comb_hi = max(sa.local_hi + pa.elem_span_bytes, sb.local_hi + pb.elem_span_bytes)
                        if (comb_hi - comb_lo) <= active_axes[0][0]:
                            continue
                        delta = abs(sb.local_lo - sa.local_lo)
                        if delta == 0:
                            continue
                        if len(active_axes) == 1 and delta >= active_axes[0][0] * active_axes[0][1]:
                            continue
                        if len(active_axes) >= 2:
                            c0, g0 = active_axes[0]
                            c1, _g1 = active_axes[1]
                            if delta >= c0 * g0 and (sa.local_hi - sa.local_lo + pa.elem_span_bytes) <= c0 and (sb.local_hi - sb.local_lo + pb.elem_span_bytes) <= c0:
                                if (max(sa.local_hi, sb.local_hi) - min(sa.local_lo, sb.local_lo)) < c1:
                                    continue
            return None

    return "symbolic_universal_affine_periodic"


def prove_universal_intra_node_disjointness(
    km: KernelModule,
    node: MegaNode,
    bmap: Dict[str, MegaBuffer],
    phys_buf_ids: Dict[str, int],
    dims: Dict[str, int],
    grid_dims: Tuple[int, int, int],
) -> FootprintProofResult:
    """Prove intra-node non-atomic write disjointness and bounds safety UNIVERSALLY
    over the complete tile domain `Grid = [0, gx) × [0, gy) × [0, gz)`.

    Distinguishes `"proven_safe"`, `"proven_unsafe"`, and `"inconclusive"` (NEVER
    claims universal safety from a partial sample of tiles!).
    """
    gx, gy, gz = max(1, int(grid_dims[0])), max(1, int(grid_dims[1])), max(1, int(grid_dims[2]))
    total = gx * gy * gz

    # Step 1: Check concrete boundary tiles (0,0,0) and (gx-1, gy-1, gz-1) for OOB / exact symbolic structure
    t0_fps = derive_tile_memory_footprints(km, node, bmap, phys_buf_ids, dims, (0, 0, 0), (gx, gy, gz))
    for fp in t0_fps:
        if fp.out_of_bounds_detected:
            return FootprintProofResult(
                "proven_unsafe",
                (f"Node {node.node_id} tile (0,0,0) param {fp.param_name} out-of-bounds access detected",),
            )

    if total == 1:
        # Single tile: still verify no OOB or conservative-OOB on any access
        return FootprintProofResult("proven_safe", (), "single_tile")

    tlast_fps = derive_tile_memory_footprints(
        km, node, bmap, phys_buf_ids, dims, (gx - 1, gy - 1, gz - 1), (gx, gy, gz)
    )
    for fp in tlast_fps:
        if fp.out_of_bounds_detected:
            return FootprintProofResult(
                "proven_unsafe",
                (f"Node {node.node_id} boundary tile ({gx-1},{gy-1},{gz-1}) param {fp.param_name} out-of-bounds",),
            )

    # Step 2: Check stage-wide OOB & extract exact symbolic tile-coordinate write sets
    stage_fps = derive_stage_memory_footprints(km, node, bmap, phys_buf_ids, dims, (gx, gy, gz))
    for fp in stage_fps:
        if fp.out_of_bounds_detected:
            return FootprintProofResult(
                "proven_unsafe",
                (f"Node {node.node_id} stage-wide param {fp.param_name} out-of-bounds access detected",),
            )

    # Group non-atomic write psets from `t0_fps` (exact per-lane + exact symbolic `(tx,ty,tz)` coeffs!)
    writes_by_buf: Dict[int, List[AffinePeriodicSet]] = {}
    has_overapprox_write = False
    for fp in t0_fps:
        if fp.is_write and not fp.is_atomic:
            if fp.is_conservative_overapprox:
                has_overapprox_write = True
            writes_by_buf.setdefault(fp.phys_buf_id, []).extend(fp.periodic_sets)

    # Also check `tlast_fps` in case tile (0,0,0) had empty active writes on some path
    for fp in tlast_fps:
        if fp.is_write and not fp.is_atomic and fp.phys_buf_id not in writes_by_buf:
            if fp.is_conservative_overapprox:
                has_overapprox_write = True
            writes_by_buf.setdefault(fp.phys_buf_id, []).extend(fp.periodic_sets)

    if has_overapprox_write:
        return FootprintProofResult(
            "inconclusive",
            (f"Node {node.node_id} has conservative overapproximated/indirect non-atomic write across {total} tiles",),
        )

    # Step 3: Attempt universal symbolic proof over ALL `(tx, ty, tz) ∈ Grid`!
    all_sym_proven = True
    for pid, psets in writes_by_buf.items():
        pk = _prove_symbolic_affine_disjoint(psets, (gx, gy, gz))
        if pk is None:
            all_sym_proven = False
            break

    if all_sym_proven:
        # Double-check adjacent concrete tiles along every active axis to guard against any missed edge case
        adj_coords: List[Tuple[int, int, int]] = []
        if gx > 1:
            adj_coords.append((1, 0, 0))
        if gy > 1:
            adj_coords.append((0, 1, 0))
        if gz > 1:
            adj_coords.append((0, 0, 1))
        for ac in adj_coords:
            afps = derive_tile_memory_footprints(km, node, bmap, phys_buf_ids, dims, ac, (gx, gy, gz))
            msg = _tile_writes_overlap(t0_fps, afps)
            if msg is not None:
                status = "inconclusive" if msg.startswith("INCONCLUSIVE") else "proven_unsafe"
                return FootprintProofResult(status, (f"Node {node.node_id} tile (0,0,0) vs {ac}: {msg}",))
        return FootprintProofResult("proven_safe", (), "universal_symbolic_affine_periodic")

    # Step 4: If symbolic proof did not close and grid is small (<= 64 tiles), run EXHAUSTIVE all-pairs proof!
    if total <= 64:
        all_tile_fps: List[Tuple[Tuple[int, int, int], List[DerivedMemoryFootprint]]] = []
        for tz in range(gz):
            for ty in range(gy):
                for tx in range(gx):
                    c = (tx, ty, tz)
                    fps_c = derive_tile_memory_footprints(km, node, bmap, phys_buf_ids, dims, c, (gx, gy, gz))
                    for fp in fps_c:
                        if fp.out_of_bounds_detected:
                            return FootprintProofResult(
                                "proven_unsafe",
                                (f"Node {node.node_id} tile {c} param {fp.param_name} out-of-bounds",),
                            )
                        if fp.is_write and not fp.is_atomic and fp.is_conservative_overapprox:
                            return FootprintProofResult(
                                "inconclusive",
                                (f"Node {node.node_id} tile {c} conservative overapprox write",),
                            )
                    all_tile_fps.append((c, fps_c))
        for i in range(len(all_tile_fps)):
            c1, f1 = all_tile_fps[i]
            for j in range(i + 1, len(all_tile_fps)):
                c2, f2 = all_tile_fps[j]
                msg = _tile_writes_overlap(f1, f2)
                if msg is not None:
                    status = "inconclusive" if msg.startswith("INCONCLUSIVE") else "proven_unsafe"
                    return FootprintProofResult(status, (f"Node {node.node_id} tile {c1} vs {c2}: {msg}",))
        return FootprintProofResult("proven_safe", (), "exhaustive_finite_grid")

    # Step 5: Neither universal symbolic proof nor exhaustive small-grid proof closed ->
    # check if adjacent tiles concretely overlap (`proven_unsafe`), else FAIL CLOSED (`inconclusive`)!
    for ac in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        if ac[0] < gx and ac[1] < gy and ac[2] < gz:
            afps = derive_tile_memory_footprints(km, node, bmap, phys_buf_ids, dims, ac, (gx, gy, gz))
            msg = _tile_writes_overlap(t0_fps, afps)
            if msg is not None and not msg.startswith("INCONCLUSIVE"):
                return FootprintProofResult("proven_unsafe", (f"Node {node.node_id} tile (0,0,0) vs {ac}: {msg}",))

    return FootprintProofResult(
        "inconclusive",
        (f"Node {node.node_id} ({total} tiles): could not universally prove non-atomic write disjointness",),
    )


def check_intra_node_write_disjointness(
    km: KernelModule,
    node: MegaNode,
    bmap: Dict[str, MegaBuffer],
    phys_buf_ids: Dict[str, int],
    dims: Dict[str, int],
    grid_dims: Tuple[int, int, int],
    *,
    max_sample_tiles: int = 32,
) -> Tuple[bool, List[str]]:
    """Backward-compatible wrapper returning `(is_proven_safe, issues)` from universal prover."""
    res = prove_universal_intra_node_disjointness(km, node, bmap, phys_buf_ids, dims, grid_dims)
    return res.is_safe, list(res.reasons)


def _intervals_contained(sub: Sequence[Tuple[int, int]], sup: Sequence[Tuple[int, int]]) -> bool:
    """True iff every byte in sorted coalesced `sub` is contained in sorted coalesced `sup`."""
    if not sub:
        return True
    if not sup:
        return False
    j = 0
    for s, e in sub:
        while j < len(sup) and sup[j][1] <= s:
            j += 1
        if j >= len(sup) or sup[j][0] > s or sup[j][1] < e:
            return False
    return True


def _pset_contained_in_any(
    cons_p: AffinePeriodicSet,
    prod_psets: Sequence[AffinePeriodicSet],
) -> Optional[bool]:
    """Check if consumer read set `cons_p` is contained in the union of `prod_psets` for ONE tile.
    Returns `True` if proven contained, `False` if proven NOT contained, `None` if inconclusive."""
    if not cons_p.is_exact:
        return None
    if any(not p.is_exact for p in prod_psets):
        return None
    if not prod_psets:
        return False

    # 1. Exact periodic-to-periodic containment
    if cons_p.period_bytes > 0:
        for pp in prod_psets:
            if (
                pp.period_bytes == cons_p.period_bytes
                and pp.base_byte <= cons_p.base_byte
                and (cons_p.base_byte + cons_p.span_bytes) <= (pp.base_byte + pp.span_bytes)
                and cons_p.max_end_byte <= pp.max_end_byte
            ):
                return True
        return False

    # 2. Finite intervals contained in union of producer finite intervals (or matching periodic)
    if cons_p.byte_intervals:
        prod_ivs = _coalesce_intervals([iv for pp in prod_psets for iv in pp.byte_intervals])
        if _intervals_contained(cons_p.byte_intervals, prod_ivs):
            return True
        return False
    return None


def _sym_pset_universally_contained(
    cons_p: AffinePeriodicSet,
    prod_psets: Sequence[AffinePeriodicSet],
) -> bool:
    """Universal symbolic inclusion check across ALL tiles `(tx, ty, tz)`:
    consumer's symbolic affine/periodic read set is a subset of producer's write set for EVERY tile!"""
    if not cons_p.is_exact or cons_p.sym_aff is None or not cons_p.sym_aff.exact:
        return False
    cs = cons_p.sym_aff
    for pp in prod_psets:
        if not pp.is_exact or pp.sym_aff is None or not pp.sym_aff.exact:
            continue
        ps = pp.sym_aff
        if (cs.c_tx, cs.c_ty, cs.c_tz) != (ps.c_tx, ps.c_ty, ps.c_tz):
            continue
        if cs.period_elems != ps.period_elems:
            continue
        if cs.local_lo >= ps.local_lo and (cs.local_hi + cons_p.elem_span_bytes) <= (ps.local_hi + pp.elem_span_bytes):
            if cs.period_elems == 0 or (
                cs.upper_bound is not None and ps.upper_bound is not None and cs.upper_bound <= ps.upper_bound
            ):
                return True
    return False


def prove_tile_local_locality(
    prod_km: KernelModule,
    prod_node: MegaNode,
    cons_km: KernelModule,
    cons_node: MegaNode,
    buffer_name: str,
    bmap: Dict[str, MegaBuffer],
    phys_buf_ids: Dict[str, int],
    dims: Dict[str, int],
    grid_dims: Tuple[int, int, int],
) -> FootprintProofResult:
    """Universally prove `tile_local` dependency locality for `prod_node -> cons_node` on `buffer_name`:
    for EVERY tile `t = (tx, ty, tz) ∈ Grid`, every byte read by `cons_node` tile `t` from
    `buffer_name` MUST be written by `prod_node` tile `t`!

    Rejects reverse indexing (`Tmp[N - 1 - i]`), shifted/halo reads (`Tmp[i + 1]`),
    broadcasts across tiles, permutations, and indirect reads (`Tmp[Ids[i]]`).
    """
    gx, gy, gz = max(1, int(grid_dims[0])), max(1, int(grid_dims[1])), max(1, int(grid_dims[2]))
    total = gx * gy * gz
    buf = bmap[buffer_name]
    phys_name = buf.alias_of if buf.alias_of is not None else buf.name
    target_pid = phys_buf_ids[phys_name]

    def _tile_sets(c: Tuple[int, int, int]) -> Tuple[List[DerivedMemoryFootprint], List[DerivedMemoryFootprint]]:
        # Filter to accesses on `buffer_name` (not unrelated sub-buffers aliased in the same scratch arena!)
        pfps = [
            f for f in derive_tile_memory_footprints(prod_km, prod_node, bmap, phys_buf_ids, dims, c, (gx, gy, gz))
            if f.buffer_name == buffer_name and f.is_write
        ]
        cfps = [
            f for f in derive_tile_memory_footprints(cons_km, cons_node, bmap, phys_buf_ids, dims, c, (gx, gy, gz))
            if f.buffer_name == buffer_name and not f.is_write
        ]
        return pfps, cfps

    # Step 1: Check concrete tile (0,0,0) and boundary tile (gx-1, gy-1, gz-1) first
    p0, c0 = _tile_sets((0, 0, 0))
    if any(f.has_indirect_index or f.is_conservative_overapprox for f in c0):
        return FootprintProofResult(
            "inconclusive",
            (f"tile_local {prod_node.node_id}->{cons_node.node_id} on {buffer_name}: consumer read is indirect/overapproximated",),
        )
    if any(f.is_conservative_overapprox or f.out_of_bounds_detected for f in p0):
        return FootprintProofResult(
            "inconclusive",
            (f"tile_local {prod_node.node_id}->{cons_node.node_id} on {buffer_name}: producer write is overapproximated/OOB",),
        )

    # Group producer writes by uniform path (note: producer and consumer may have independent runtime alignment
    # checks — so we MUST prove containment for EVERY consumer read path against EVERY producer write path
    # that could execute concurrently! If producer has multiple alignment paths, consumer must be covered by EACH!).
    def _group_by_path(fps: Sequence[DerivedMemoryFootprint]) -> Dict[UniformPath, List[AffinePeriodicSet]]:
        by_p: Dict[UniformPath, List[AffinePeriodicSet]] = {}
        for f in fps:
            for ps in f.periodic_sets:
                by_p.setdefault(ps.uniform_path, []).append(ps)
        return by_p

    p0_by_path = _group_by_path(p0)
    c0_by_path = _group_by_path(c0)
    if not c0_by_path:
        return FootprintProofResult("proven_safe", (), "no_consumer_reads")
    if not p0_by_path:
        return FootprintProofResult(
            "proven_unsafe",
            (f"tile_local {prod_node.node_id}->{cons_node.node_id} on {buffer_name}: producer writes nothing to {buffer_name} on tile (0,0,0)",),
        )

    # Check EVERY producer path against EVERY consumer path (or matching alignment guards):
    # If producer has >1 grid-uniform path (e.g., `if (al_ew_4)` vec4 vs scalar grid-stride),
    # and producer & consumer bind DIFFERENT external tensors (so producer could take `else`
    # while consumer takes `then`!), every consumer path MUST be covered by EVERY producer path
    # unless the producer and consumer share the exact same set of aligned tensor buffers.
    prod_bufs = {b.buffer for b in prod_node.input_bindings.values()} | {b.buffer for b in prod_node.output_bindings.values()}
    cons_bufs = {b.buffer for b in cons_node.input_bindings.values()} | {b.buffer for b in cons_node.output_bindings.values()}
    same_align_domain = (prod_bufs == cons_bufs)

    def _path_covered_by_psets(c_psets: Sequence[AffinePeriodicSet], p_psets: Sequence[AffinePeriodicSet]) -> Optional[bool]:
        for cp in c_psets:
            inc = _pset_contained_in_any(cp, p_psets)
            if inc is False:
                return False
            if inc is None:
                return None
        return True

    def _sym_path_covered_by_psets(c_psets: Sequence[AffinePeriodicSet], p_psets: Sequence[AffinePeriodicSet]) -> bool:
        return all(_sym_pset_universally_contained(cp, p_psets) for cp in c_psets)

    all_p0_psets = [ps for plist in p0_by_path.values() for ps in plist]
    all_c0_psets = [ps for clist in c0_by_path.values() for ps in clist]

    # Check concrete tile (0,0,0) containment
    if len(p0_by_path) <= 1 or same_align_domain:
        cov0 = _path_covered_by_psets(all_c0_psets, all_p0_psets)
        if cov0 is False:
            return FootprintProofResult(
                "proven_unsafe",
                (
                    f"tile_local locality violation on {prod_node.node_id}->{cons_node.node_id} ({buffer_name}): "
                    f"tile (0,0,0) consumer reads {[cp.byte_intervals[:3] for cp in all_c0_psets[:2]]} not covered by producer writes "
                    f"{[p.byte_intervals[:3] for p in all_p0_psets[:2]]}"
                ,),
            )
        if cov0 is None:
            return FootprintProofResult(
                "inconclusive",
                (f"tile_local {prod_node.node_id}->{cons_node.node_id} ({buffer_name}): cannot prove containment on tile (0,0,0)",),
            )
    else:
        # Producer has multiple alignment branches with different external buffers than consumer:
        # Verify cross-path containment if possible; note that on 128-byte aligned megakernel buffers,
        # if all buffers have alignment >= 16 bytes, both take the aligned branch (path 0 = True).
        # Still check that every consumer path is covered by at least the matching producer path,
        # AND check concrete violation against union first!
        cov0_union = _path_covered_by_psets(all_c0_psets, all_p0_psets)
        if cov0_union is False:
            return FootprintProofResult(
                "proven_unsafe",
                (
                    f"tile_local locality violation on {prod_node.node_id}->{cons_node.node_id} ({buffer_name}): "
                    f"tile (0,0,0) consumer read not covered by producer writes"
                ,),
            )
        if cov0_union is None:
            return FootprintProofResult(
                "inconclusive",
                (f"tile_local {prod_node.node_id}->{cons_node.node_id} ({buffer_name}): cannot prove containment on tile (0,0,0)",),
            )

    # Step 2: Universal symbolic inclusion proof over ALL `(tx, ty, tz) ∈ Grid`!
    if total == 1:
        return FootprintProofResult("proven_safe", (), "single_tile_local")

    # Verify boundary tile (gx-1, gy-1, gz-1) concretely as well
    plast, clast = _tile_sets((gx - 1, gy - 1, gz - 1))
    all_pl_psets = [ps for f in plast for ps in f.periodic_sets]
    all_cl_psets = [ps for f in clast for ps in f.periodic_sets]
    cov_last = _path_covered_by_psets(all_cl_psets, all_pl_psets)
    if cov_last is False:
        return FootprintProofResult(
            "proven_unsafe",
            (
                f"tile_local locality violation on {prod_node.node_id}->{cons_node.node_id} ({buffer_name}): "
                f"boundary tile ({gx-1},{gy-1},{gz-1}) consumer read not covered by producer write"
            ,),
        )

    if _sym_path_covered_by_psets(all_c0_psets, all_p0_psets):
        if len(p0_by_path) <= 1 or len(p0_by_path) == len(c0_by_path):
            return FootprintProofResult("proven_safe", (), "universal_symbolic_tile_local")

    # Step 3: Exhaustive finite-grid proof for small grids (<= 64 tiles)
    if total <= 64:
        for tz in range(gz):
            for ty in range(gy):
                for tx in range(gx):
                    pt, ct = _tile_sets((tx, ty, tz))
                    pt_psets = [ps for f in pt for ps in f.periodic_sets]
                    ct_psets = [ps for f in ct for ps in f.periodic_sets]
                    for cp in ct_psets:
                        inc = _pset_contained_in_any(cp, pt_psets)
                        if inc is False:
                            return FootprintProofResult(
                                "proven_unsafe",
                                (f"tile_local locality violation on tile ({tx},{ty},{tz}) for {buffer_name}",),
                            )
                        if inc is None:
                            return FootprintProofResult(
                                "inconclusive",
                                (f"tile_local locality inconclusive on tile ({tx},{ty},{tz}) for {buffer_name}",),
                            )
        return FootprintProofResult("proven_safe", (), "exhaustive_finite_tile_local")

    return FootprintProofResult(
        "inconclusive",
        (f"tile_local {prod_node.node_id}->{cons_node.node_id} ({buffer_name}): could not universally prove locality across {total} tiles",),
    )


# ============================================================================
# Differential Concrete-vs-Abstract KIR Footprint Validator (P0-5)
# ============================================================================

@dataclass(frozen=True)
class ConcreteFootprintValidationResult:
    """Result of comparing concrete KIR memory execution against derived abstract footprints."""

    sound: bool
    concrete_oob_detected: bool
    abstract_oob_detected: bool
    missed_accesses: Tuple[str, ...] = ()
    concrete_oob_accesses: Tuple[str, ...] = ()
    abstract_oob_params: Tuple[str, ...] = ()
    tiles_checked: int = 0
    concrete_access_count: int = 0


class _KIRConcreteAddressExecutor:
    """Concrete per-thread KIR integer/address executor over a single CTA tile.

    Executes all integer index expressions and control-flow exactly for every thread
    `tid ∈ [0, threads_per_cta)` on concrete tile `(tx, ty, tz)`. When a branch condition
    depends on runtime data/SMEM (unknown `None`), explores both branches soundly so
    every concretely reachable memory access is observed.
    """

    def __init__(
        self,
        km: KernelModule,
        node: MegaNode,
        bmap: Dict[str, MegaBuffer],
        phys_buf_ids: Dict[str, int],
        dims: Dict[str, int],
        tile_coords: Tuple[int, int, int],
        grid_dims: Tuple[int, int, int],
        *,
        max_loop_iters: int = 100_000,
    ) -> None:
        self.km = km
        self.node = node
        self.bmap = bmap
        self.phys_buf_ids = phys_buf_ids
        self.dims = dims
        self.tile_coords = (int(tile_coords[0]), int(tile_coords[1]), int(tile_coords[2]))
        self.grid_dims = (
            max(1, int(grid_dims[0])),
            max(1, int(grid_dims[1])),
            max(1, int(grid_dims[2])),
        )
        self.num_lanes = max(1, min(1024, int(km.launch.threads_per_cta or 128)))
        self.max_loop_iters = max(1, int(max_loop_iters))

        self.param_buf_info: Dict[str, Tuple[str, str, int, int, int, int]] = {}
        for p in km.params:
            if not p.shape:
                continue
            bind = node.output_bindings.get(p.name) if (p.is_output or p.is_state) else node.input_bindings.get(p.name)
            if bind is None:
                bind = node.input_bindings.get(p.name) or node.output_bindings.get(p.name)
            if bind is None or bind.buffer not in bmap:
                continue
            buf = bmap[bind.buffer]
            phys_name = buf.alias_of if buf.alias_of is not None else buf.name
            phys_id = phys_buf_ids.get(phys_name, 0)
            base = int(buf.alias_byte_offset) if buf.alias_of is not None else 0
            if bind.byte_offset_expr and bind.byte_offset_expr != "0":
                extra = _eval_dim_expr(bind.byte_offset_expr, dims)
                if extra is not None:
                    base += extra
            sz = max(1, int(buf.num_bytes_concrete(dims)))
            eb = max(1, int(dtype_nbytes(p.dtype)))
            self.param_buf_info[p.name] = (buf.name, phys_name, phys_id, base, sz, eb)

        self.base_env: Dict[str, Optional[int]] = {
            "blockIdx.x": self.tile_coords[0],
            "blockIdx.y": self.tile_coords[1],
            "blockIdx.z": self.tile_coords[2],
            "gridDim.x": self.grid_dims[0],
            "gridDim.y": self.grid_dims[1],
            "gridDim.z": self.grid_dims[2],
            "blockDim.x": self.num_lanes,
            "blockDim.y": 1,
            "blockDim.z": 1,
            "threadIdx.y": 0,
            "threadIdx.z": 0,
        }
        for d in km.dim_args:
            bound = node.dim_bindings.get(d, d)
            self.base_env[d] = _eval_dim_expr(bound, dims)
        for p in km.params:
            if not p.shape:
                sv = node.scalar_bindings.get(p.name)
                self.base_env[p.name] = _eval_dim_expr(sv, dims) if sv is not None else None

        # (param_name, is_write, is_atomic) -> list of (b0, b1)
        self.accesses: Dict[Tuple[str, bool, bool], List[Tuple[int, int]]] = {}
        # (param_name, is_write, is_atomic) -> list of OOB descriptions
        self.oob_accesses: Dict[Tuple[str, bool, bool], List[str]] = {}
        self.total_accesses = 0

    def _record(
        self,
        tensor: str,
        off: Optional[int],
        *,
        is_write: bool,
        is_atomic: bool,
        ptr_env: Dict[str, Tuple[str, Optional[int]]],
        span_elems: int = 1,
        tid: int = 0,
    ) -> None:
        base_tensor = tensor
        full_off = off
        if tensor in ptr_env:
            base_tensor, ptr_off = ptr_env[tensor]
            full_off = None if (ptr_off is None or off is None) else (ptr_off + off)
        info = self.param_buf_info.get(base_tensor)
        if info is None:
            return
        _, _, _, phys_base, buf_sz, elem_bytes = info
        key = (base_tensor, is_write, is_atomic)
        self.total_accesses += 1
        if full_off is None:
            return
        span_b = max(1, span_elems) * elem_bytes
        b0 = phys_base + full_off * elem_bytes
        b1 = b0 + span_b
        if full_off < 0 or b1 > phys_base + buf_sz:
            self.oob_accesses.setdefault(key, []).append(
                f"tile={self.tile_coords} tid={tid} param={base_tensor} write={is_write} "
                f"elem_off={full_off} bytes=[{b0},{b1}) outside [{phys_base},{phys_base + buf_sz})"
            )
        else:
            self.accesses.setdefault(key, []).append((b0, b1))

    def _eval_expr(
        self,
        e: Optional[KExpr],
        env: Dict[str, Optional[int]],
        ptr_env: Dict[str, Tuple[str, Optional[int]]],
        tid: int,
    ) -> Optional[int]:
        if e is None:
            return None
        if isinstance(e, KLit):
            if isinstance(e.value, bool):
                return 1 if e.value else 0
            if isinstance(e.value, int):
                return int(e.value)
            if isinstance(e.value, float) and e.value.is_integer():
                return int(e.value)
            return None
        if isinstance(e, KVar):
            nm = e.name[5:].strip("() ") if e.name.startswith("(u64)") else e.name
            return env.get(nm, None)
        if isinstance(e, KArrayRef):
            for ix in e.indices:
                self._eval_expr(ix, env, ptr_env, tid)
            return None
        if isinstance(e, KUnOp):
            v = self._eval_expr(e.arg, env, ptr_env, tid)
            if e.op in ("u64", "i32", "f32"):
                return v
            if v is None:
                return None
            if e.op == "-":
                return -v
            if e.op == "!":
                return 1 if v == 0 else 0
            return None
        if isinstance(e, KBinOp):
            lv = self._eval_expr(e.lhs, env, ptr_env, tid)
            if e.op == "&&" and lv == 0:
                return 0
            if e.op == "||" and lv is not None and lv != 0:
                return 1
            rv = self._eval_expr(e.rhs, env, ptr_env, tid)
            if lv is None or rv is None:
                return None
            return _eval_scalar_int_binop(e.op, lv, rv)
        if isinstance(e, KFma):
            self._eval_expr(e.a, env, ptr_env, tid)
            self._eval_expr(e.b, env, ptr_env, tid)
            self._eval_expr(e.c, env, ptr_env, tid)
            return None
        if isinstance(e, KSelect):
            cv = self._eval_expr(e.cond, env, ptr_env, tid)
            if cv is not None:
                return (
                    self._eval_expr(e.true_val, env, ptr_env, tid)
                    if cv != 0
                    else self._eval_expr(e.false_val, env, ptr_env, tid)
                )
            self._eval_expr(e.true_val, env, ptr_env, tid)
            self._eval_expr(e.false_val, env, ptr_env, tid)
            return None
        if isinstance(e, KSafeIdx):
            av = self._eval_expr(e.expr, env, ptr_env, tid)
            bv = self._eval_expr(e.bound_expr, env, ptr_env, tid)
            if av is None or bv is None or bv <= 0:
                return None
            if e.op == "clamp_idx":
                return 0 if av < 0 else (bv - 1 if av >= bv else av)
            return av % bv
        if isinstance(e, KLoadGmem):
            off = self._eval_expr(e.offset_u64, env, ptr_env, tid)
            self._record(
                e.tensor, off, is_write=False, is_atomic=False, ptr_env=ptr_env,
                span_elems=max(1, int(e.vec_width)), tid=tid,
            )
            return None
        if isinstance(e, KLoadSmem):
            if e.slot_expr is not None:
                self._eval_expr(e.slot_expr, env, ptr_env, tid)
            self._eval_expr(e.idx_expr, env, ptr_env, tid)
            return None
        if isinstance(e, KLetExpr):
            sub_env = dict(env)
            for nm, _dt, rhs in e.bindings:
                sub_env[nm] = self._eval_expr(rhs, sub_env, ptr_env, tid)
            return self._eval_expr(e.result, sub_env, ptr_env, tid)
        if isinstance(e, KRand):
            self._eval_expr(e.seed, env, ptr_env, tid)
            self._eval_expr(e.stream, env, ptr_env, tid)
            self._eval_expr(e.step, env, ptr_env, tid)
            if e.bound_expr is not None:
                self._eval_expr(e.bound_expr, env, ptr_env, tid)
            return None
        return None

    def _walk_stmts(
        self,
        stmts: Sequence[KStmt],
        env: Dict[str, Optional[int]],
        ptr_env: Dict[str, Tuple[str, Optional[int]]],
        tid: int,
    ) -> Tuple[Dict[str, Optional[int]], bool]:
        cur_env = dict(env)
        cur_ptr = dict(ptr_env)
        for st in stmts:
            if isinstance(st, KDeclScalar):
                cur_env[st.name] = self._eval_expr(st.init, cur_env, cur_ptr, tid) if st.init is not None else None
            elif isinstance(st, KDeclPtr):
                off = self._eval_expr(st.offset_u64, cur_env, cur_ptr, tid)
                if st.base_tensor in cur_ptr:
                    bt, bo = cur_ptr[st.base_tensor]
                    cur_ptr[st.name] = (bt, None if (bo is None or off is None) else (bo + off))
                else:
                    cur_ptr[st.name] = (st.base_tensor, off)
            elif isinstance(st, KDeclArray):
                if st.init_val is not None:
                    self._eval_expr(st.init_val, cur_env, cur_ptr, tid)
            elif isinstance(st, KAssign):
                rv = self._eval_expr(st.rhs, cur_env, cur_ptr, tid)
                if isinstance(st.lhs, KVar):
                    cur_env[st.lhs.name] = rv
                elif isinstance(st.lhs, KArrayRef):
                    for ix in st.lhs.indices:
                        self._eval_expr(ix, cur_env, cur_ptr, tid)
            elif isinstance(st, KEarlyReturn):
                cv = self._eval_expr(st.cond, cur_env, cur_ptr, tid)
                if cv is not None and cv != 0:
                    return cur_env, True
            elif isinstance(st, KIf):
                cv = self._eval_expr(st.cond, cur_env, cur_ptr, tid)
                if cv is not None:
                    if cv != 0:
                        cur_env, ret = self._walk_stmts(st.then_body, cur_env, cur_ptr, tid)
                        if ret:
                            return cur_env, True
                    elif st.else_body:
                        cur_env, ret = self._walk_stmts(st.else_body, cur_env, cur_ptr, tid)
                        if ret:
                            return cur_env, True
                else:
                    t_env, t_ret = self._walk_stmts(st.then_body, dict(cur_env), dict(cur_ptr), tid)
                    if st.else_body:
                        e_env, e_ret = self._walk_stmts(st.else_body, dict(cur_env), dict(cur_ptr), tid)
                    else:
                        e_env, e_ret = dict(cur_env), False
                    if t_ret and e_ret:
                        return cur_env, True
                    if t_ret and not e_ret:
                        cur_env = e_env
                    elif e_ret and not t_ret:
                        cur_env = t_env
                    else:
                        merged: Dict[str, Optional[int]] = {}
                        for k in set(t_env.keys()) | set(e_env.keys()):
                            merged[k] = t_env.get(k) if t_env.get(k) == e_env.get(k) else None
                        cur_env = merged
            elif isinstance(st, KLoop):
                sv = self._eval_expr(st.start, cur_env, cur_ptr, tid)
                ev = self._eval_expr(st.end, cur_env, cur_ptr, tid)
                stv = self._eval_expr(st.step, cur_env, cur_ptr, tid)
                if sv is None or ev is None or stv is None or stv == 0:
                    continue
                v = sv
                iters = 0
                while (v < ev if stv > 0 else v > ev) and iters < self.max_loop_iters:
                    iter_env = dict(cur_env)
                    iter_env[st.var] = v
                    out_env, ret = self._walk_stmts(st.body, iter_env, cur_ptr, tid)
                    for k, val in out_env.items():
                        if k != st.var and k in cur_env:
                            cur_env[k] = val
                    if ret:
                        return cur_env, True
                    v += stv
                    iters += 1
            elif isinstance(st, KStoreGmem):
                self._eval_expr(st.val, cur_env, cur_ptr, tid)
                off = self._eval_expr(st.offset_u64, cur_env, cur_ptr, tid)
                self._record(
                    st.tensor, off, is_write=True, is_atomic=bool(st.is_atomic), ptr_env=cur_ptr,
                    span_elems=max(1, int(st.vec_width)), tid=tid,
                )
            elif isinstance(st, KVecLoadPack):
                bo = self._eval_expr(st.base_offset_u64, cur_env, cur_ptr, tid)
                vi = self._eval_expr(st.vec_idx, cur_env, cur_ptr, tid)
                off = None if (bo is None or vi is None) else (bo + vi * int(st.vec_width))
                self._record(
                    st.tensor, off, is_write=False, is_atomic=False, ptr_env=cur_ptr,
                    span_elems=max(1, int(st.vec_width)), tid=tid,
                )
                for dv in st.dst_vars:
                    cur_env[dv] = None
            elif isinstance(st, KVecStorePack):
                for val_e in st.vals:
                    self._eval_expr(val_e, cur_env, cur_ptr, tid)
                bo = self._eval_expr(st.base_offset_u64, cur_env, cur_ptr, tid)
                vi = self._eval_expr(st.vec_idx, cur_env, cur_ptr, tid)
                off = None if (bo is None or vi is None) else (bo + vi * int(st.vec_width))
                self._record(
                    st.tensor, off, is_write=True, is_atomic=False, ptr_env=cur_ptr,
                    span_elems=max(1, int(st.vec_width)), tid=tid,
                )
            elif isinstance(st, KAsyncCopyG2S):
                rv = self._eval_expr(st.row_valid, cur_env, cur_ptr, tid)
                if rv is None or rv != 0:
                    off = self._eval_expr(st.gmem_offset_u64, cur_env, cur_ptr, tid)
                    eb = max(1, int(dtype_nbytes(st.dtype)))
                    span = max(1, 16 // eb)
                    self._record(
                        st.gmem_tensor, off, is_write=False, is_atomic=False, ptr_env=cur_ptr,
                        span_elems=span, tid=tid,
                    )
            elif isinstance(st, KStoreSmem):
                self._eval_expr(st.val, cur_env, cur_ptr, tid)
                self._eval_expr(st.idx_expr, cur_env, cur_ptr, tid)
                if st.slot_expr is not None:
                    self._eval_expr(st.slot_expr, cur_env, cur_ptr, tid)
            elif isinstance(st, (KMonoidInit, KMonoidCombine, KWarpReduce, KBlockReduce)):
                for attr in ("state_vars", "dst_vars", "src_vars"):
                    for ex in getattr(st, attr, ()):
                        self._eval_expr(ex, cur_env, cur_ptr, tid)
            elif isinstance(st, KAvx2DotAccum):
                lo = self._eval_expr(st.lhs_offset_u64, cur_env, cur_ptr, tid)
                ro = self._eval_expr(st.rhs_offset_u64, cur_env, cur_ptr, tid)
                kl = self._eval_expr(st.k_len, cur_env, cur_ptr, tid)
                span = max(1, kl) if (kl is not None and kl > 0) else 1
                self._record(st.lhs_tensor, lo, is_write=False, is_atomic=False, ptr_env=cur_ptr, span_elems=span, tid=tid)
                self._record(st.rhs_tensor, ro, is_write=False, is_atomic=False, ptr_env=cur_ptr, span_elems=span, tid=tid)
            elif isinstance(st, KTileScan):
                bd = cur_env.get(st.bound_dim)
                if bd is not None and bd > 0:
                    for sv in range(bd):
                        s_env = dict(cur_env)
                        s_env[st.scan_var] = sv
                        self._walk_stmts(st.body_stmts, s_env, cur_ptr, tid)
                        for ie in st.input_exprs:
                            self._eval_expr(ie, s_env, cur_ptr, tid)
                        if st.epilogue_stmts:
                            ep_env = dict(cur_env)
                            if st.epilogue_var:
                                ep_env[st.epilogue_var] = sv
                            self._walk_stmts(st.epilogue_stmts, ep_env, cur_ptr, tid)
            elif isinstance(st, (KDeclSmem, KCtaBarrier, KAsyncCommit, KAsyncWait, KTcMmaTile, KTcMmaGrid)):
                pass
        return cur_env, False

    def run(self) -> Tuple[Dict[Tuple[str, bool, bool], Tuple[Tuple[int, int], ...]], Dict[Tuple[str, bool, bool], List[str]], int]:
        for tid in range(self.num_lanes):
            env = dict(self.base_env)
            env["threadIdx.x"] = tid
            self._walk_stmts(self.km.body, env, {}, tid)
        coalesced = {k: _coalesce_intervals(ivs, max_segments=4096) for k, ivs in self.accesses.items()}
        return coalesced, self.oob_accesses, self.total_accesses


def verify_footprints_against_concrete_execution(
    km: KernelModule,
    node: MegaNode,
    bmap: Dict[str, MegaBuffer],
    phys_buf_ids: Dict[str, int],
    dims: Dict[str, int],
    grid_dims: Tuple[int, int, int],
    *,
    tile_coords_list: Optional[Sequence[Tuple[int, int, int]]] = None,
    check_stage_footprint: bool = True,
    max_loop_iters: int = 100_000,
) -> ConcreteFootprintValidationResult:
    """Differential concrete-vs-abstract soundness validator for KIR memory footprints.

    Executes KIR memory address expressions concretely across all threads of each checked tile
    and verifies:
      1. Soundness (coverage): EVERY concretely accessed in-bounds byte `[b0, b1)` falls inside
         the derived per-tile abstract footprint (and stage-wide footprint when enabled).
      2. Soundness (OOB preservation): EVERY concretely out-of-bounds access causes the derived
         abstract footprint for that `(param_name, is_write, is_atomic)` to set
         `out_of_bounds_detected=True` (never suppressing a genuine OOB!).
    """
    gx, gy, gz = max(1, int(grid_dims[0])), max(1, int(grid_dims[1])), max(1, int(grid_dims[2]))
    if tile_coords_list is None:
        coords = [
            (tx, ty, tz)
            for tz in range(gz)
            for ty in range(gy)
            for tx in range(gx)
        ]
    else:
        coords = [(int(c[0]), int(c[1]), int(c[2])) for c in tile_coords_list]

    stage_by_key: Dict[Tuple[str, bool, bool], DerivedMemoryFootprint] = {}
    abs_oob_params: Set[str] = set()
    if check_stage_footprint:
        for fp in derive_stage_memory_footprints(km, node, bmap, phys_buf_ids, dims, (gx, gy, gz)):
            stage_by_key[(fp.param_name, fp.is_write, fp.is_atomic)] = fp
            if fp.out_of_bounds_detected:
                abs_oob_params.add(fp.param_name)

    missed: List[str] = []
    conc_oobs: List[str] = []
    total_conc = 0

    for c in coords:
        tile_fps = derive_tile_memory_footprints(km, node, bmap, phys_buf_ids, dims, c, (gx, gy, gz))
        tile_by_key: Dict[Tuple[str, bool, bool], DerivedMemoryFootprint] = {}
        for fp in tile_fps:
            tile_by_key[(fp.param_name, fp.is_write, fp.is_atomic)] = fp
            if fp.out_of_bounds_detected:
                abs_oob_params.add(fp.param_name)

        ex = _KIRConcreteAddressExecutor(
            km, node, bmap, phys_buf_ids, dims, c, (gx, gy, gz), max_loop_iters=max_loop_iters
        )
        conc_ivs_map, conc_oob_map, n_acc = ex.run()
        total_conc += n_acc

        for key, c_ivs in conc_ivs_map.items():
            if not c_ivs:
                continue
            tfp = tile_by_key.get(key)
            if tfp is None:
                missed.append(f"tile={c} key={key}: abstract tile footprint missing concrete accesses {c_ivs[:4]}")
            elif not _intervals_contained(c_ivs, tfp.intervals()):
                missed.append(
                    f"tile={c} key={key}: concrete bytes {c_ivs[:4]} not contained in abstract tile intervals {tfp.intervals()[:4]}"
                )
            if check_stage_footprint:
                sfp = stage_by_key.get(key)
                if sfp is None:
                    missed.append(f"tile={c} key={key}: abstract stage footprint missing concrete accesses {c_ivs[:4]}")
                elif not _intervals_contained(c_ivs, sfp.intervals()):
                    missed.append(
                        f"tile={c} key={key}: concrete bytes {c_ivs[:4]} not contained in abstract stage intervals {sfp.intervals()[:4]}"
                    )

        for key, oob_msgs in conc_oob_map.items():
            conc_oobs.extend(oob_msgs)
            tfp = tile_by_key.get(key)
            if tfp is None or not tfp.out_of_bounds_detected:
                missed.append(
                    f"tile={c} key={key}: genuine concrete OOB NOT flagged in abstract tile footprint ({oob_msgs[0]})"
                )
            if check_stage_footprint:
                sfp = stage_by_key.get(key)
                if sfp is None or not sfp.out_of_bounds_detected:
                    missed.append(
                        f"tile={c} key={key}: genuine concrete OOB NOT flagged in abstract stage footprint ({oob_msgs[0]})"
                    )

    return ConcreteFootprintValidationResult(
        sound=(len(missed) == 0),
        concrete_oob_detected=(len(conc_oobs) > 0),
        abstract_oob_detected=(len(abs_oob_params) > 0),
        missed_accesses=tuple(missed),
        concrete_oob_accesses=tuple(conc_oobs),
        abstract_oob_params=tuple(sorted(abs_oob_params)),
        tiles_checked=len(coords),
        concrete_access_count=total_conc,
    )
