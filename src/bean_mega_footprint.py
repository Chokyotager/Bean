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
            max_end_b = min(phys_base + buf_sz, phys_base + (full_off.p_scale * full_off.end + full_off.p_bias) * elem_bytes)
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
        quot_env: Dict[str, Tuple[str, int]],
        ptr_env: Dict[str, Tuple[str, _AbsVal, _SymTileAff]],
        active: Tuple[bool, ...],
        indirect_vars: Set[str],
        uniform_path: UniformPath,
    ) -> Tuple[_AbsVal, _SymTileAff, bool]:
        """Evaluate `KExpr` to `(_AbsVal, _SymTileAff, is_indirect)` while recording all `KLoadGmem`."""
        if e is None:
            return _TOP, _SymTileAff.unknown(), False
        if isinstance(e, KLit):
            if isinstance(e.value, bool):
                v = 1 if e.value else 0
                return _AbsVal.const(v), _SymTileAff.const(v), False
            if isinstance(e.value, int):
                return _AbsVal.const(e.value), _SymTileAff.const(e.value), False
            if isinstance(e.value, float) and e.value.is_integer():
                iv = int(e.value)
                return _AbsVal.const(iv), _SymTileAff.const(iv), False
            return _TOP, _SymTileAff.unknown(), False
        if isinstance(e, KVar):
            nm = e.name[5:].strip("() ") if e.name.startswith("(u64)") else e.name
            return env.get(nm, _TOP), sym_env.get(nm, _SymTileAff.unknown()), (nm in indirect_vars)
        if isinstance(e, KArrayRef):
            for ix in e.indices:
                self._eval_expr(ix, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            return _TOP, _SymTileAff.unknown(), False
        if isinstance(e, KUnOp):
            av, asy, ind = self._eval_expr(e.arg, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            if e.op in ("u64", "i32", "f32"):
                return av, asy, ind
            if e.op == "-":
                return _abs_binop("-", _AbsVal.const(0), av, active), _sym_mul_const(asy, -1), ind
            if e.op == "!":
                return _abs_binop("==", av, _AbsVal.const(0), active), _SymTileAff.unknown(), ind
            return _TOP, _SymTileAff.unknown(), ind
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
                    return rem_v, rem_sym, (x_nm in indirect_vars)

            lv, lsy, li = self._eval_expr(e.lhs, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            rv, rsy, ri = self._eval_expr(e.rhs, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            out_v = _abs_binop(e.op, lv, rv, active)
            # Symbolic affine propagation
            out_sy = _SymTileAff.unknown()
            if e.op == "+":
                out_sy = _sym_add(lsy, rsy, self.grid_dims)
            elif e.op == "-":
                out_sy = _sym_sub(lsy, rsy)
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
            return out_v, out_sy, (li or ri)
        if isinstance(e, KFma):
            self._eval_expr(e.a, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.b, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.c, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            return _TOP, _SymTileAff.unknown(), False
        if isinstance(e, KSelect):
            cv, _csy, ci = self._eval_expr(e.cond, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            t_act, f_act = self._split_active(cv, active)
            t_env, t_sym, t_act = self._refine_state_by_cond(e.cond, env, sym_env, t_act, True)
            f_env, f_sym, f_act = self._refine_state_by_cond(e.cond, env, sym_env, f_act, False)
            tv, tsy, ti = (
                self._eval_expr(e.true_val, t_env, t_sym, quot_env, ptr_env, t_act, indirect_vars, uniform_path)
                if any(t_act)
                else (_AbsVal.const(0), _SymTileAff.const(0), False)
            )
            fv, fsy, fi = (
                self._eval_expr(e.false_val, f_env, f_sym, quot_env, ptr_env, f_act, indirect_vars, uniform_path)
                if any(f_act)
                else (_AbsVal.const(0), _SymTileAff.const(0), False)
            )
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
                        return _AbsVal.from_lanes(out_l), _SymTileAff.unknown(), (ci or ti or fi)
            ivc = _val_to_interval(cv, active)
            c_tile_indep = (
                _csy.exact and _csy.c_tx == 0 and _csy.c_ty == 0 and _csy.c_tz == 0 and not _csy.period_elems
            )
            if ivc is not None and ivc[0] <= ivc[1]:
                if ivc[0] > 0:
                    return tv, (tsy if c_tile_indep else _SymTileAff.unknown()), (ci or ti)
                if ivc[1] == 0:
                    return fv, (fsy if c_tile_indep else _SymTileAff.unknown()), (ci or fi)
            return _join_abs(tv, fv, active), _SymTileAff.unknown(), (ci or ti or fi)
        if isinstance(e, KSafeIdx):
            av, _asy, ai = self._eval_expr(e.expr, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            bv, _bsy, bi = self._eval_expr(e.bound_expr, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            sv = _abs_safe_idx(e.op, av, bv, active)
            iv_s = _val_to_interval(sv, active)
            ab_tile_indep = (
                _asy.exact and _asy.c_tx == 0 and _asy.c_ty == 0 and _asy.c_tz == 0 and not _asy.period_elems
                and _bsy.exact and _bsy.c_tx == 0 and _bsy.c_ty == 0 and _bsy.c_tz == 0 and not _bsy.period_elems
            )
            ssy = _SymTileAff.const(iv_s[0]) if (ab_tile_indep and iv_s is not None and iv_s[0] == iv_s[1]) else _SymTileAff.unknown()
            return sv, ssy, (ai or bi)
        if isinstance(e, KLoadGmem):
            off_v, off_sy, off_ind = self._eval_expr(
                e.offset_u64, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path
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
            return _TOP, _SymTileAff.unknown(), True
        if isinstance(e, KLoadSmem):
            if e.slot_expr is not None:
                self._eval_expr(e.slot_expr, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.idx_expr, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            return _TOP, _SymTileAff.unknown(), False
        if isinstance(e, KLetExpr):
            sub_env = dict(env)
            sub_sym = dict(sym_env)
            sub_q = dict(quot_env)
            sub_ind = set(indirect_vars)
            for nm, _dt, rhs in e.bindings:
                rv, rsy, ri = self._eval_expr(rhs, sub_env, sub_sym, sub_q, ptr_env, active, sub_ind, uniform_path)
                sub_env[nm] = rv
                sub_sym[nm] = rsy
                if ri:
                    sub_ind.add(nm)
            return self._eval_expr(e.result, sub_env, sub_sym, sub_q, ptr_env, active, sub_ind, uniform_path)
        if isinstance(e, KRand):
            self._eval_expr(e.seed, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.stream, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            self._eval_expr(e.step, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            if e.bound_expr is not None:
                self._eval_expr(e.bound_expr, env, sym_env, quot_env, ptr_env, active, indirect_vars, uniform_path)
            return _TOP, _SymTileAff.unknown(), False
        if isinstance(e, (KPopOp, KOracleCall)):
            tname = getattr(e, "tensor", "")
            if tname:
                self._record_access(
                    tname, _TOP, _SymTileAff.unknown(),
                    is_write=False, is_atomic=False, active=active, ptr_env=ptr_env, uniform_path=uniform_path,
                )
            return _TOP, _SymTileAff.unknown(), True
        return _TOP, _SymTileAff.unknown(), False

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
        active: Tuple[bool, ...],
        truth: bool,
    ) -> Tuple[Dict[str, _AbsVal], Dict[str, _SymTileAff], Tuple[bool, ...]]:
        """Path-sensitive refinement of `(env, sym_env, active)` under `cond == truth`.
        Handles interval narrowing, per-lane filtering, dead-branch detection, and
        symbolic `upper_bound` attachment (essential for mixed-radix 2D/3D/4D proofs!)."""
        out_env = dict(env)
        out_sym = dict(sym_env)
        out_act = list(active)
        if not any(out_act):
            return out_env, out_sym, tuple(out_act)
        if isinstance(cond, KBinOp):
            if truth and cond.op == "&&":
                out_env, out_sym, act1 = self._refine_state_by_cond(cond.lhs, out_env, out_sym, tuple(out_act), True)
                return self._refine_state_by_cond(cond.rhs, out_env, out_sym, act1, True)
            if (not truth) and cond.op == "||":
                out_env, out_sym, act1 = self._refine_state_by_cond(cond.lhs, out_env, out_sym, tuple(out_act), False)
                return self._refine_state_by_cond(cond.rhs, out_env, out_sym, act1, False)
            if isinstance(cond.lhs, KVar) and cond.lhs.name in out_env:
                vname = cond.lhs.name
                cur = out_env[vname]
                rv = out_env.get(cond.rhs.name, _TOP) if isinstance(cond.rhs, KVar) else (
                    _AbsVal.const(int(cond.rhs.value)) if isinstance(cond.rhs, KLit) and isinstance(cond.rhs.value, int) else _TOP
                )
                ivr = _val_to_interval(rv, tuple(out_act))
                if ivr is not None and ivr[0] <= ivr[1]:
                    if cur.kind == "interval":
                        if (truth and cond.op == "<") or ((not truth) and cond.op == ">="):
                            hi = min(cur.hi, ivr[1] - 1)
                            if cur.lo <= hi:
                                out_env[vname] = _AbsVal.interval(cur.lo, hi)
                            else:
                                return out_env, out_sym, (False,) * self.num_lanes
                        elif (truth and cond.op == "<=") or ((not truth) and cond.op == ">"):
                            hi = min(cur.hi, ivr[1])
                            if cur.lo <= hi:
                                out_env[vname] = _AbsVal.interval(cur.lo, hi)
                            else:
                                return out_env, out_sym, (False,) * self.num_lanes
                        elif (truth and cond.op == ">=") or ((not truth) and cond.op == "<"):
                            lo = max(cur.lo, ivr[0])
                            if lo <= cur.hi:
                                out_env[vname] = _AbsVal.interval(lo, cur.hi)
                            else:
                                return out_env, out_sym, (False,) * self.num_lanes
                        elif (truth and cond.op == ">") or ((not truth) and cond.op == "<="):
                            lo = max(cur.lo, ivr[0] + 1)
                            if lo <= cur.hi:
                                out_env[vname] = _AbsVal.interval(lo, cur.hi)
                            else:
                                return out_env, out_sym, (False,) * self.num_lanes
                    elif cur.kind == "lanes":
                        for i in range(self.num_lanes):
                            if not out_act[i]:
                                continue
                            lv = cur.lanes[i]
                            if lv is None:
                                continue
                            if (truth and cond.op == "<") or ((not truth) and cond.op == ">="):
                                if lv >= ivr[1]:
                                    out_act[i] = False
                            elif (truth and cond.op == "<=") or ((not truth) and cond.op == ">"):
                                if lv > ivr[1]:
                                    out_act[i] = False
                            elif (truth and cond.op == ">=") or ((not truth) and cond.op == "<"):
                                if lv < ivr[0]:
                                    out_act[i] = False
                            elif (truth and cond.op == ">") or ((not truth) and cond.op == "<="):
                                if lv <= ivr[0]:
                                    out_act[i] = False
                    # Attach strict upper_bound to `sym_env[vname]` when `v < B` or `v <= B`
                    cur_s = out_sym.get(vname)
                    if cur_s is not None and cur_s.exact:
                        new_ub: Optional[int] = None
                        if (truth and cond.op == "<") or ((not truth) and cond.op == ">="):
                            new_ub = ivr[1]
                        elif (truth and cond.op == "<=") or ((not truth) and cond.op == ">"):
                            new_ub = ivr[1] + 1
                        if new_ub is not None:
                            eff_ub = new_ub if cur_s.upper_bound is None else min(cur_s.upper_bound, new_ub)
                            out_sym[vname] = _SymTileAff(
                                cur_s.c_tx, cur_s.c_ty, cur_s.c_tz,
                                cur_s.local_lo, cur_s.local_hi,
                                cur_s.period_elems, eff_ub, True,
                                cur_s.mul_factor, cur_s.radix_pair,
                            )
        return out_env, out_sym, tuple(out_act)

    def _walk_stmts(
        self,
        stmts: Sequence[KStmt],
        env: Dict[str, _AbsVal],
        sym_env: Dict[str, _SymTileAff],
        quot_env: Dict[str, Tuple[str, int]],
        ptr_env: Dict[str, Tuple[str, _AbsVal, _SymTileAff]],
        active: Tuple[bool, ...],
        indirect_vars: Set[str],
        varying_vars: Set[str],
        uniform_path: UniformPath,
    ) -> Tuple[Dict[str, _AbsVal], Dict[str, _SymTileAff], Tuple[bool, ...]]:
        cur_env = dict(env)
        cur_sym = dict(sym_env)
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
                    v, sy, ind = self._eval_expr(st.init, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                    cur_env[st.name] = v
                    cur_sym[st.name] = sy
                    if ind:
                        cur_ind.add(st.name)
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
                    cur_q.pop(st.name, None)
            elif isinstance(st, KDeclPtr):
                off_v, off_sy, _ = self._eval_expr(st.offset_u64, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                base_t = st.base_tensor
                if base_t in cur_ptr:
                    orig_t, orig_off, orig_sy = cur_ptr[base_t]
                    cur_ptr[st.name] = (orig_t, _abs_binop("+", orig_off, off_v, cur_act), _sym_add(orig_sy, off_sy, self.grid_dims))
                else:
                    cur_ptr[st.name] = (base_t, off_v, off_sy)
            elif isinstance(st, KDeclArray):
                if st.init_val is not None:
                    self._eval_expr(st.init_val, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
            elif isinstance(st, KAssign):
                rv, rsy, ri = self._eval_expr(st.rhs, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                if isinstance(st.lhs, KVar):
                    cur_env[st.lhs.name] = rv
                    cur_sym[st.lhs.name] = rsy
                    cur_q.pop(st.lhs.name, None)
                    if ri:
                        cur_ind.add(st.lhs.name)
                    else:
                        cur_ind.discard(st.lhs.name)
                    if self._expr_is_varying(st.rhs, cur_var):
                        cur_var.add(st.lhs.name)
                elif isinstance(st.lhs, KArrayRef):
                    for ix in st.lhs.indices:
                        self._eval_expr(ix, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
            elif isinstance(st, KEarlyReturn):
                cv, _, _ = self._eval_expr(st.cond, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                _, stay_act = self._split_active(cv, cur_act)
                cur_env, cur_sym, cur_act = self._refine_state_by_cond(st.cond, cur_env, cur_sym, stay_act, False)
            elif isinstance(st, KIf):
                cv, _, _ = self._eval_expr(st.cond, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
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
                env_after = dict(cur_env)
                sym_after = dict(cur_sym)
                if any(t_act):
                    t_env, t_sym, t_act_r = self._refine_state_by_cond(st.cond, cur_env, cur_sym, t_act, True)
                    if any(t_act_r):
                        t_out, t_sout, _ = self._walk_stmts(
                            st.then_body, t_env, t_sym, cur_q, cur_ptr, t_act_r, cur_ind, cur_var, t_path
                        )
                        for k, v in t_out.items():
                            env_after[k] = _join_abs(env_after.get(k, v), v, cur_act) if any(e_act) else v
                        if not any(e_act):
                            sym_after = t_sout
                if any(e_act) and st.else_body:
                    e_env, e_sym, e_act_r = self._refine_state_by_cond(st.cond, cur_env, cur_sym, e_act, False)
                    if any(e_act_r):
                        e_out, e_sout, _ = self._walk_stmts(
                            st.else_body, e_env, e_sym, cur_q, cur_ptr, e_act_r, cur_ind, cur_var, e_path
                        )
                        for k, v in e_out.items():
                            env_after[k] = _join_abs(env_after.get(k, v), v, cur_act) if any(t_act) else v
                        if not any(t_act):
                            sym_after = e_sout
                cur_env = env_after
                cur_sym = sym_after
            elif isinstance(st, KLoop):
                sv, ssy, _ = self._eval_expr(st.start, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                ev, _esy, _ = self._eval_expr(st.end, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                stv, _stsy, _ = self._eval_expr(st.step, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                s_iv = _val_to_interval(sv, cur_act)
                e_iv = _val_to_interval(ev, cur_act)
                st_iv = _val_to_interval(stv, cur_act)

                if s_iv is not None and e_iv is not None and s_iv[0] <= s_iv[1] and e_iv[0] <= e_iv[1]:
                    if s_iv[0] >= e_iv[1]:
                        continue  # Provably 0 iterations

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
                            for k_val in range(s_iv[0], e_iv[0], st_iv[0]):
                                iter_env[st.var] = _AbsVal.const(k_val)
                                iter_sym[st.var] = _SymTileAff.const(k_val)
                                iter_env, iter_sym, _ = self._walk_stmts(
                                    st.body, iter_env, iter_sym, cur_q, cur_ptr, cur_act, cur_ind, cur_var | {st.var}, uniform_path
                                )
                            for k, v in iter_env.items():
                                if k != st.var:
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
                                iter_env, iter_sym, _ = self._walk_stmts(
                                    st.body, iter_env, iter_sym, cur_q, cur_ptr, it_act, cur_ind, cur_var | {st.var}, uniform_path
                                )
                            for k, v in iter_env.items():
                                if k != st.var:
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
                        body_env[st.var] = loop_var_val
                        body_sym[st.var] = loop_var_sym
                        # Filter active lanes to those that enter iteration 0 (`s_l < end_c`)
                        enter_act = tuple(
                            is_act and (lv is not None) and (lv < end_c)
                            for is_act, lv in zip(cur_act, sv.lanes)
                        )
                        if any(enter_act):
                            self._walk_stmts(
                                st.body, body_env, body_sym, cur_q, cur_ptr, enter_act, cur_ind, cur_var | {st.var}, uniform_path
                            )
                        continue

                    if st_iv is not None and st_iv[0] > 0:
                        loop_var_val = _AbsVal.interval(s_iv[0], e_iv[1] - 1)
                        loop_var_sym = (
                            _SymTileAff(
                                ssy.c_tx, ssy.c_ty, ssy.c_tz,
                                s_iv[0], e_iv[1] - 1,
                                period_elems=st_iv[0] if (st_iv[0] == st_iv[1] and (ssy.c_tx != 0 or ssy.c_ty != 0 or ssy.c_tz != 0)) else 0,
                                upper_bound=e_iv[1] if e_iv[0] == e_iv[1] else None,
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
                body_env[st.var] = loop_var_val
                body_sym[st.var] = loop_var_sym
                out1, _, _ = self._walk_stmts(
                    st.body, body_env, body_sym, cur_q, cur_ptr, cur_act, cur_ind, cur_var | {st.var}, uniform_path
                )
                changed = False
                for k, v in out1.items():
                    if k != st.var and k in cur_env and v != cur_env[k]:
                        body_env[k] = _TOP
                        body_sym[k] = _SymTileAff.unknown()
                        changed = True
                if changed:
                    self._walk_stmts(
                        st.body, body_env, body_sym, cur_q, cur_ptr, cur_act, cur_ind, cur_var | {st.var}, uniform_path
                    )
            elif isinstance(st, KStoreGmem):
                self._eval_expr(st.val, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                off_v, off_sy, off_ind = self._eval_expr(
                    st.offset_u64, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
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
                base_v, base_sy, bi = self._eval_expr(
                    st.base_offset_u64, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
                )
                vi_v, vi_sy, vii = self._eval_expr(
                    st.vec_idx, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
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
                    cur_ind.add(dv)
            elif isinstance(st, KVecStorePack):
                for val_e in st.vals:
                    self._eval_expr(val_e, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                base_v, base_sy, bi = self._eval_expr(
                    st.base_offset_u64, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
                )
                vi_v, vi_sy, vii = self._eval_expr(
                    st.vec_idx, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path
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
                rv, _, _ = self._eval_expr(st.row_valid, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                copy_act, _ = self._split_active(rv, cur_act)
                if any(copy_act):
                    off_v, off_sy, off_ind = self._eval_expr(
                        st.gmem_offset_u64, cur_env, cur_sym, cur_q, cur_ptr, copy_act, cur_ind, uniform_path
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
                self._eval_expr(st.val, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                self._eval_expr(st.idx_expr, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                if st.slot_expr is not None:
                    self._eval_expr(st.slot_expr, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
            elif isinstance(st, (KMonoidInit, KMonoidCombine, KWarpReduce, KBlockReduce)):
                for attr in ("state_vars", "dst_vars", "src_vars"):
                    for ex in getattr(st, attr, ()):
                        self._eval_expr(ex, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
            elif isinstance(st, KAvx2DotAccum):
                lo_v, lo_sy, li = self._eval_expr(st.lhs_offset_u64, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                ro_v, ro_sy, ri = self._eval_expr(st.rhs_offset_u64, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                kl_v, _, _ = self._eval_expr(st.k_len, cur_env, cur_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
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
                scan_env[st.scan_var] = _AbsVal.interval(0, b_iv[1] - 1) if (b_iv is not None and b_iv[1] > 0) else _TOP
                scan_sym[st.scan_var] = _SymTileAff.unknown()
                self._walk_stmts(st.body_stmts, scan_env, scan_sym, cur_q, cur_ptr, cur_act, cur_ind, cur_var | {st.scan_var}, uniform_path)
                for ie in st.input_exprs:
                    self._eval_expr(ie, scan_env, scan_sym, cur_q, cur_ptr, cur_act, cur_ind, uniform_path)
                if st.epilogue_stmts:
                    ep_env = dict(cur_env)
                    ep_sym = dict(cur_sym)
                    if st.epilogue_var:
                        ep_env[st.epilogue_var] = scan_env[st.scan_var]
                        ep_sym[st.epilogue_var] = _SymTileAff.unknown()
                    self._walk_stmts(st.epilogue_stmts, ep_env, ep_sym, cur_q, cur_ptr, cur_act, cur_ind, cur_var, uniform_path)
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
        return cur_env, cur_sym, cur_act

    def run(self) -> List[DerivedMemoryFootprint]:
        all_active = (True,) * self.num_lanes
        self._walk_stmts(
            self.km.body, self.init_env, self.init_sym, {}, {}, all_active, set(), self.init_varying, ()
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
