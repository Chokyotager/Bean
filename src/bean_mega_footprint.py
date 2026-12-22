"""Bean v0.4 Executable KernelIR Memory Footprint Abstract Interpreter (`bean_mega_footprint.py`).

Derives sound physical byte-range memory footprints `[byte_start, byte_end)`
directly from executable `KernelIR` address expressions (`KLoadGmem`,
`KStoreGmem`, `KVecLoadPack`, `KVecStorePack`, `KAsyncCopyG2S`, `KDeclPtr`),
replacing fabricated equal-sized contiguous tile slices.

Key soundness guarantees:
  1. Per-thread exact lane tracking (`threadIdx.x ∈ 0..block_threads-1`) with
     branch-predicate refinement (`KEarlyReturn`, `KIf`) handles multidimensional,
     strided, partial, and clamped accesses exactly (e.g., for `B=1, NKV=32,
     MAX_S=32, POS=0`, `llama_kv_write` tile 1 produces exact `[32, 64)`).
  2. Indirect (`T[clamp_idx(Ids[i], V), d]`), data-dependent, unbounded, or
     scattered accesses soundly overapproximate to `[0, bound - 1]` when guarded
     by `KSafeIdx` or to the full physical buffer `[base, base + size)` with
     `is_conservative_overapprox=True`.
  3. Supports BOTH per-tile concrete footprint derivation (for any `(tx, ty, tz)`)
     AND O(1) stage-level parametric footprint derivation (`blockIdx.{x,y,z} ∈
     [0, grid-1]`) for scaling to Llama-3 8B 32-layer graphs without Cartesian blowup.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    # Convert C-style integer division `/` on positive dims cleanly
    safe_ns: Dict[str, Any] = {
        "__builtins__": {},
        "cdiv": lambda a, b: (int(a) + int(b) - 1) // max(1, int(b)),
        "max": max,
        "min": min,
    }
    safe_ns.update({k: int(val) for k, val in dims.items()})
    try:
        # Handle C integer division `/` by rewriting `/` -> `//` when only int dims/constants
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
# Abstract Integer Domain: Singleton/Interval + Per-Thread Lane Vectors + Top
# ============================================================================

@dataclass(frozen=True)
class _AbsVal:
    kind: str  # "interval" | "lanes" | "top"
    lo: int = 0
    hi: int = 0
    lanes: Tuple[Optional[int], ...] = ()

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
    def top() -> "_AbsVal":
        return _AbsVal("top")


_TOP = _AbsVal.top()


def _val_to_interval(v: _AbsVal, active: Tuple[bool, ...]) -> Optional[Tuple[int, int]]:
    """Convert `_AbsVal` to sound inclusive `(lo, hi)` over active lanes.
    Returns `None` for `Top` (unknown) or `(-1, -2)` sentinel if NO lanes are active."""
    if not any(active):
        return (1, 0)  # empty sentinel (lo > hi)
    if v.kind == "top":
        return None
    if v.kind == "interval":
        return (v.lo, v.hi)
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
    # Fast exact per-lane path when either operand is `lanes` and the other is `lanes` or singleton
    if l.kind == "lanes" or r.kind == "lanes":
        l_is_single = (l.kind == "interval" and l.lo == l.hi)
        r_is_single = (r.kind == "interval" and r.lo == r.hi)
        if (l.kind == "lanes" and r.kind == "lanes") or (l.kind == "lanes" and r_is_single) or (r.kind == "lanes" and l_is_single):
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
        # If any active lane was unknown, fall back to sound bounded interval [0, B - 1]!
        if any(is_act and lv is None for is_act, lv in zip(active, out)):
            return _AbsVal.interval(0, B - 1)
        return _AbsVal.from_lanes(out)

    iv_arg = _val_to_interval(arg, active)
    if iv_arg is None or iv_arg[0] > iv_arg[1]:
        # Sound conservative overapproximation for indirect/data-dependent safe_idx!
        return _AbsVal.interval(0, bd_hi - 1)
    a, b = iv_arg
    if op == "clamp_idx":
        lo = 0 if a < 0 else (bd_lo - 1 if a >= bd_lo else a)
        hi = 0 if b < 0 else (bd_hi - 1 if b >= bd_hi else b)
        return _AbsVal.interval(min(lo, hi), max(lo, hi))
    # wrap_idx
    if a == b and bd_lo == bd_hi:
        v = a % bd_lo
        return _AbsVal.const(v)
    return _AbsVal.interval(0, bd_hi - 1)


# ============================================================================
# Public Footprint Record & Executable KIR Footprint Extractor
# ============================================================================

@dataclass(frozen=True)
class DerivedMemoryFootprint:
    """Sound physical memory access footprint derived from executable KernelIR.

    `byte_intervals` stores the exact coalesced strided intervals `((s0, e0), ...)`
    for multidimensional/strided accesses (or the conservative convex hull
    `((byte_start, byte_end),)` when overapproximated or exceeding the coalescing cap).
    `byte_start` / `byte_end` always bound the complete footprint (`min s0` .. `max e_k`).
    """

    param_name: str
    buffer_name: str
    phys_buf_name: str
    phys_buf_id: int
    is_write: bool
    is_atomic: bool
    byte_start: int
    byte_end: int
    byte_intervals: Tuple[Tuple[int, int], ...] = ()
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
                "is_conservative_overapprox": bool(self.is_conservative_overapprox or len(ivs) == 1 and len(self.byte_intervals) > max_intervals),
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


class _KIRFootprintAnalyzer:
    """Abstract interpreter extracting sound GMEM byte footprints from a `KernelModule`."""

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
        self.num_lanes = max(1, min(1024, int(km.launch.threads_per_cta or 128)))
        self.param_by_name = {p.name: p for p in km.params}

        # Precompute physical buffer metadata per kernel parameter name
        self.param_buf_info: Dict[str, Tuple[str, str, int, int, int, int]] = {}
        # param_name -> (buf_name, phys_name, phys_id, phys_base, buf_nbytes, elem_nbytes)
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
            "gridDim.x": _AbsVal.const(max(1, int(grid_dims[0]))),
            "gridDim.y": _AbsVal.const(max(1, int(grid_dims[1]))),
            "gridDim.z": _AbsVal.const(max(1, int(grid_dims[2]))),
            "blockDim.x": _AbsVal.const(self.num_lanes),
            "blockDim.y": _AbsVal.const(1),
            "blockDim.z": _AbsVal.const(1),
            "threadIdx.x": _AbsVal.from_lanes(range(self.num_lanes)),
            "threadIdx.y": _AbsVal.const(0),
            "threadIdx.z": _AbsVal.const(0),
        }
        for d in km.dim_args:
            bound = node.dim_bindings.get(d, d)
            dv = _eval_dim_expr(bound, dims)
            self.init_env[d] = _AbsVal.const(dv) if dv is not None else _TOP
        for p in km.params:
            if not p.shape:
                sv = node.scalar_bindings.get(p.name)
                if sv is not None:
                    iv = _eval_dim_expr(sv, dims)
                    self.init_env[p.name] = _AbsVal.const(iv) if iv is not None else _TOP
                else:
                    self.init_env[p.name] = _TOP

        # Track (param_name, is_write, is_atomic) -> [min_byte_start, max_byte_end, overapprox, indirect, oob, intervals_list]
        self._accum: Dict[Tuple[str, bool, bool], List[Any]] = {}

    def _record_access(
        self,
        tensor: str,
        offset_val: _AbsVal,
        *,
        is_write: bool,
        is_atomic: bool,
        active: Tuple[bool, ...],
        ptr_env: Dict[str, Tuple[str, _AbsVal]],
        span_elems: int = 1,
        indirect: bool = False,
    ) -> None:
        if not any(active):
            return
        base_tensor = tensor
        full_off = offset_val
        if tensor in ptr_env:
            base_tensor, ptr_off = ptr_env[tensor]
            full_off = _abs_binop("+", ptr_off, offset_val, active)

        info = self.param_buf_info.get(base_tensor)
        if info is None:
            return
        _, _, _, phys_base, buf_sz, elem_bytes = info
        span_b = max(1, span_elems) * elem_bytes
        iv = _val_to_interval(full_off, active)
        overapprox = False
        oob = False
        new_ivs: List[Tuple[int, int]] = []
        if iv is None:
            # Top / unknown offset -> sound full-buffer overapproximation!
            b0 = phys_base
            b1 = phys_base + buf_sz
            overapprox = True
            new_ivs = [(b0, b1)]
        elif iv[0] > iv[1]:
            return
        else:
            lo_e, hi_e = iv
            b0_raw = phys_base + lo_e * elem_bytes
            b1_raw = phys_base + hi_e * elem_bytes + span_b
            if lo_e < 0 or b1_raw > phys_base + buf_sz:
                oob = True
                overapprox = True
                b0 = phys_base
                b1 = phys_base + buf_sz
                new_ivs = [(b0, b1)]
            else:
                b0, b1 = b0_raw, max(b0_raw + 1, b1_raw)
                if full_off.kind == "lanes":
                    # Preserve EXACT per-lane strided byte intervals (coalesced per row/segment!)
                    lane_ivs = [
                        (phys_base + lv * elem_bytes, phys_base + lv * elem_bytes + span_b)
                        for is_act, lv in zip(active, full_off.lanes)
                        if is_act and lv is not None
                    ]
                    new_ivs = list(_coalesce_intervals(lane_ivs))
                else:
                    new_ivs = [(b0, b1)]

        key = (base_tensor, is_write, is_atomic)
        cur = self._accum.get(key)
        if cur is None:
            self._accum[key] = [b0, b1, overapprox, indirect, oob, new_ivs]
        else:
            cur[0] = min(cur[0], b0)
            cur[1] = max(cur[1], b1)
            cur[2] = cur[2] or overapprox
            cur[3] = cur[3] or indirect
            cur[4] = cur[4] or oob
            cur[5] = list(_coalesce_intervals(cur[5] + new_ivs))

    def _expr_has_gmem_load(self, e: Optional[KExpr]) -> bool:
        if e is None:
            return False
        if isinstance(e, KLoadGmem):
            return True
        if isinstance(e, KUnOp):
            return self._expr_has_gmem_load(e.arg)
        if isinstance(e, KBinOp):
            return self._expr_has_gmem_load(e.lhs) or self._expr_has_gmem_load(e.rhs)
        if isinstance(e, KFma):
            return (
                self._expr_has_gmem_load(e.a)
                or self._expr_has_gmem_load(e.b)
                or self._expr_has_gmem_load(e.c)
            )
        if isinstance(e, KSelect):
            return (
                self._expr_has_gmem_load(e.cond)
                or self._expr_has_gmem_load(e.true_val)
                or self._expr_has_gmem_load(e.false_val)
            )
        if isinstance(e, KSafeIdx):
            return self._expr_has_gmem_load(e.expr) or self._expr_has_gmem_load(e.bound_expr)
        if isinstance(e, KLetExpr):
            return any(self._expr_has_gmem_load(rhs) for _, _, rhs in e.bindings) or self._expr_has_gmem_load(e.result)
        return False

    def _eval_expr(
        self,
        e: Optional[KExpr],
        env: Dict[str, _AbsVal],
        ptr_env: Dict[str, Tuple[str, _AbsVal]],
        active: Tuple[bool, ...],
        indirect_vars: Set[str],
    ) -> Tuple[_AbsVal, bool]:
        """Evaluate `KExpr` to `(_AbsVal, is_indirect)` while recording every `KLoadGmem`."""
        if e is None:
            return _TOP, False
        if isinstance(e, KLit):
            if isinstance(e.value, bool):
                return _AbsVal.const(1 if e.value else 0), False
            if isinstance(e.value, int):
                return _AbsVal.const(e.value), False
            if isinstance(e.value, float) and e.value.is_integer():
                return _AbsVal.const(int(e.value)), False
            return _TOP, False
        if isinstance(e, KVar):
            nm = e.name
            if nm.startswith("(u64)"):
                nm = nm[5:].strip("() ")
            return env.get(nm, _TOP), (nm in indirect_vars)
        if isinstance(e, KArrayRef):
            for ix in e.indices:
                self._eval_expr(ix, env, ptr_env, active, indirect_vars)
            return _TOP, False
        if isinstance(e, KUnOp):
            av, ind = self._eval_expr(e.arg, env, ptr_env, active, indirect_vars)
            if e.op in ("u64", "i32", "f32"):
                return av, ind
            if e.op == "-":
                return _abs_binop("-", _AbsVal.const(0), av, active), ind
            if e.op == "!":
                return _abs_binop("==", av, _AbsVal.const(0), active), ind
            return _TOP, ind
        if isinstance(e, KBinOp):
            lv, li = self._eval_expr(e.lhs, env, ptr_env, active, indirect_vars)
            rv, ri = self._eval_expr(e.rhs, env, ptr_env, active, indirect_vars)
            return _abs_binop(e.op, lv, rv, active), (li or ri)
        if isinstance(e, KFma):
            self._eval_expr(e.a, env, ptr_env, active, indirect_vars)
            self._eval_expr(e.b, env, ptr_env, active, indirect_vars)
            self._eval_expr(e.c, env, ptr_env, active, indirect_vars)
            return _TOP, False
        if isinstance(e, KSelect):
            cv, ci = self._eval_expr(e.cond, env, ptr_env, active, indirect_vars)
            # Evaluate branches with refined masks when condition is lane-exact!
            t_act, f_act = self._split_active(cv, active)
            tv, ti = self._eval_expr(e.true_val, env, ptr_env, t_act, indirect_vars)
            fv, fi = self._eval_expr(e.false_val, env, ptr_env, f_act, indirect_vars)
            if cv.kind == "lanes":
                # Combine per-lane exact select
                if (tv.kind in ("lanes", "interval")) and (fv.kind in ("lanes", "interval")):
                    if (tv.kind == "lanes" or tv.lo == tv.hi) and (fv.kind == "lanes" or fv.lo == fv.hi):
                        out: List[Optional[int]] = []
                        for i in range(self.num_lanes):
                            if not active[i]:
                                out.append(0)
                            elif cv.lanes[i] is None:
                                out.append(None)
                            elif cv.lanes[i] != 0:
                                out.append(tv.lanes[i] if tv.kind == "lanes" else tv.lo)
                            else:
                                out.append(fv.lanes[i] if fv.kind == "lanes" else fv.lo)
                        return _AbsVal.from_lanes(out), (ci or ti or fi)
            ivc = _val_to_interval(cv, active)
            if ivc is not None and ivc[0] <= ivc[1]:
                if ivc[0] > 0:
                    return tv, (ci or ti)
                if ivc[1] == 0:
                    return fv, (ci or fi)
            return _join_abs(tv, fv, active), (ci or ti or fi)
        if isinstance(e, KSafeIdx):
            av, ai = self._eval_expr(e.expr, env, ptr_env, active, indirect_vars)
            bv, bi = self._eval_expr(e.bound_expr, env, ptr_env, active, indirect_vars)
            return _abs_safe_idx(e.op, av, bv, active), (ai or bi)
        if isinstance(e, KLoadGmem):
            off_v, off_ind = self._eval_expr(e.offset_u64, env, ptr_env, active, indirect_vars)
            self._record_access(
                e.tensor,
                off_v,
                is_write=False,
                is_atomic=False,
                active=active,
                ptr_env=ptr_env,
                span_elems=max(1, int(e.vec_width)),
                indirect=off_ind,
            )
            # Loaded data is unknown at compile time (indirect if used as an index!)
            return _TOP, True
        if isinstance(e, KLoadSmem):
            if e.slot_expr is not None:
                self._eval_expr(e.slot_expr, env, ptr_env, active, indirect_vars)
            self._eval_expr(e.idx_expr, env, ptr_env, active, indirect_vars)
            return _TOP, False
        if isinstance(e, KLetExpr):
            sub_env = dict(env)
            sub_ind = set(indirect_vars)
            for nm, _dt, rhs in e.bindings:
                rv, ri = self._eval_expr(rhs, sub_env, ptr_env, active, sub_ind)
                sub_env[nm] = rv
                if ri:
                    sub_ind.add(nm)
            return self._eval_expr(e.result, sub_env, ptr_env, active, sub_ind)
        if isinstance(e, KRand):
            self._eval_expr(e.seed, env, ptr_env, active, indirect_vars)
            self._eval_expr(e.stream, env, ptr_env, active, indirect_vars)
            self._eval_expr(e.step, env, ptr_env, active, indirect_vars)
            if e.bound_expr is not None:
                self._eval_expr(e.bound_expr, env, ptr_env, active, indirect_vars)
            return _TOP, False
        if isinstance(e, (KPopOp, KOracleCall)):
            tname = getattr(e, "tensor", "")
            if tname:
                self._record_access(
                    tname, _TOP, is_write=False, is_atomic=False, active=active, ptr_env=ptr_env
                )
            return _TOP, True
        return _TOP, False

    def _split_active(
        self, cond_val: _AbsVal, active: Tuple[bool, ...]
    ) -> Tuple[Tuple[bool, ...], Tuple[bool, ...]]:
        """Compute `(then_active, else_active)` sound lane masks from a boolean `_AbsVal`."""
        if cond_val.kind == "top":
            return active, active
        if cond_val.kind == "interval":
            if cond_val.lo > cond_val.hi:
                empty = (False,) * self.num_lanes
                return empty, empty
            if cond_val.lo > 0 or cond_val.hi < 0:
                return active, (False,) * self.num_lanes
            if cond_val.lo == 0 and cond_val.hi == 0:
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

    def _refine_env_by_cond(
        self,
        cond: KExpr,
        env: Dict[str, _AbsVal],
        active: Tuple[bool, ...],
        truth: bool,
    ) -> Dict[str, _AbsVal]:
        """Tighten interval upper/lower bounds on simple variable guards like `b < B`, `c < NKV`."""
        out = dict(env)
        if isinstance(cond, KBinOp):
            if truth and cond.op == "&&":
                out = self._refine_env_by_cond(cond.lhs, out, active, True)
                out = self._refine_env_by_cond(cond.rhs, out, active, True)
                return out
            if (not truth) and cond.op == "||":
                out = self._refine_env_by_cond(cond.lhs, out, active, False)
                out = self._refine_env_by_cond(cond.rhs, out, active, False)
                return out
            if isinstance(cond.lhs, KVar) and cond.lhs.name in out:
                vname = cond.lhs.name
                cur = out[vname]
                if cur.kind == "interval":
                    rv = out.get(cond.rhs.name, _TOP) if isinstance(cond.rhs, KVar) else (
                        _AbsVal.const(int(cond.rhs.value)) if isinstance(cond.rhs, KLit) and isinstance(cond.rhs.value, int) else _TOP
                    )
                    ivr = _val_to_interval(rv, active)
                    if ivr is not None and ivr[0] <= ivr[1]:
                        if (truth and cond.op == "<") or ((not truth) and cond.op == ">="):
                            hi = min(cur.hi, ivr[1] - 1)
                            if cur.lo <= hi:
                                out[vname] = _AbsVal.interval(cur.lo, hi)
                        elif (truth and cond.op == "<=") or ((not truth) and cond.op == ">"):
                            hi = min(cur.hi, ivr[1])
                            if cur.lo <= hi:
                                out[vname] = _AbsVal.interval(cur.lo, hi)
                        elif (truth and cond.op == ">=") or ((not truth) and cond.op == "<"):
                            lo = max(cur.lo, ivr[0])
                            if lo <= cur.hi:
                                out[vname] = _AbsVal.interval(lo, cur.hi)
                        elif (truth and cond.op == ">") or ((not truth) and cond.op == "<="):
                            lo = max(cur.lo, ivr[0] + 1)
                            if lo <= cur.hi:
                                out[vname] = _AbsVal.interval(lo, cur.hi)
        return out

    def _walk_stmts(
        self,
        stmts: Sequence[KStmt],
        env: Dict[str, _AbsVal],
        ptr_env: Dict[str, Tuple[str, _AbsVal]],
        active: Tuple[bool, ...],
        indirect_vars: Set[str],
    ) -> Tuple[Dict[str, _AbsVal], Tuple[bool, ...]]:
        cur_env = dict(env)
        cur_ptr = dict(ptr_env)
        cur_act = active
        cur_ind = set(indirect_vars)

        for st in stmts:
            if not any(cur_act):
                break
            if isinstance(st, KDeclScalar):
                if st.init is not None:
                    v, ind = self._eval_expr(st.init, cur_env, cur_ptr, cur_act, cur_ind)
                    cur_env[st.name] = v
                    if ind:
                        cur_ind.add(st.name)
                else:
                    cur_env[st.name] = _TOP
            elif isinstance(st, KDeclPtr):
                off_v, _ = self._eval_expr(st.offset_u64, cur_env, cur_ptr, cur_act, cur_ind)
                base_t = st.base_tensor
                if base_t in cur_ptr:
                    orig_t, orig_off = cur_ptr[base_t]
                    cur_ptr[st.name] = (orig_t, _abs_binop("+", orig_off, off_v, cur_act))
                else:
                    cur_ptr[st.name] = (base_t, off_v)
            elif isinstance(st, KDeclArray):
                if st.init_val is not None:
                    self._eval_expr(st.init_val, cur_env, cur_ptr, cur_act, cur_ind)
            elif isinstance(st, KAssign):
                rv, ri = self._eval_expr(st.rhs, cur_env, cur_ptr, cur_act, cur_ind)
                if isinstance(st.lhs, KVar):
                    cur_env[st.lhs.name] = rv
                    if ri:
                        cur_ind.add(st.lhs.name)
                    else:
                        cur_ind.discard(st.lhs.name)
                elif isinstance(st.lhs, KArrayRef):
                    for ix in st.lhs.indices:
                        self._eval_expr(ix, cur_env, cur_ptr, cur_act, cur_ind)
            elif isinstance(st, KEarlyReturn):
                cv, _ = self._eval_expr(st.cond, cur_env, cur_ptr, cur_act, cur_ind)
                _, stay_act = self._split_active(cv, cur_act)
                cur_act = stay_act
                cur_env = self._refine_env_by_cond(st.cond, cur_env, cur_act, False)
            elif isinstance(st, KIf):
                cv, _ = self._eval_expr(st.cond, cur_env, cur_ptr, cur_act, cur_ind)
                t_act, e_act = self._split_active(cv, cur_act)
                env_after = dict(cur_env)
                if any(t_act):
                    t_env = self._refine_env_by_cond(st.cond, cur_env, t_act, True)
                    t_out, _ = self._walk_stmts(st.then_body, t_env, cur_ptr, t_act, cur_ind)
                    for k, v in t_out.items():
                        env_after[k] = _join_abs(env_after.get(k, v), v, cur_act) if any(e_act) else v
                if any(e_act) and st.else_body:
                    e_env = self._refine_env_by_cond(st.cond, cur_env, e_act, False)
                    e_out, _ = self._walk_stmts(st.else_body, e_env, cur_ptr, e_act, cur_ind)
                    for k, v in e_out.items():
                        env_after[k] = _join_abs(env_after.get(k, v), v, cur_act) if any(t_act) else v
                cur_env = env_after
            elif isinstance(st, KLoop):
                sv, _ = self._eval_expr(st.start, cur_env, cur_ptr, cur_act, cur_ind)
                ev, _ = self._eval_expr(st.end, cur_env, cur_ptr, cur_act, cur_ind)
                stv, _ = self._eval_expr(st.step, cur_env, cur_ptr, cur_act, cur_ind)
                s_iv = _val_to_interval(sv, cur_act)
                e_iv = _val_to_interval(ev, cur_act)
                st_iv = _val_to_interval(stv, cur_act)
                if s_iv is not None and e_iv is not None and s_iv[0] <= s_iv[1] and e_iv[0] <= e_iv[1]:
                    if s_iv[0] >= e_iv[1]:
                        continue  # Provably 0 iterations
                    # Exact unroll for small constant-bounded loops (e.g. `for (_tm = 0; _tm < 4; ++_tm)`)
                    # to preserve exact strided row-by-row byte intervals without convex-hull merging!
                    if (
                        s_iv[0] == s_iv[1]
                        and e_iv[0] == e_iv[1]
                        and st_iv is not None
                        and st_iv[0] == st_iv[1]
                        and st_iv[0] > 0
                    ):
                        trips = (e_iv[0] - s_iv[0] + st_iv[0] - 1) // st_iv[0]
                        if 1 <= trips <= 16:
                            iter_env = dict(cur_env)
                            for k_val in range(s_iv[0], e_iv[0], st_iv[0]):
                                iter_env[st.var] = _AbsVal.const(k_val)
                                iter_env, _ = self._walk_stmts(st.body, iter_env, cur_ptr, cur_act, cur_ind)
                            for k, v in iter_env.items():
                                if k != st.var:
                                    cur_env[k] = _join_abs(cur_env.get(k, v), v, cur_act)
                            continue
                    if st_iv is not None and st_iv[0] > 0:
                        loop_var_val = _AbsVal.interval(s_iv[0], e_iv[1] - 1)
                    else:
                        loop_var_val = _TOP
                else:
                    loop_var_val = _TOP
                body_env = dict(cur_env)
                body_env[st.var] = loop_var_val
                # Walk twice if loop mutates carried scalar vars so accumulations widen safely to Top
                out1, _ = self._walk_stmts(st.body, body_env, cur_ptr, cur_act, cur_ind)
                changed = False
                for k, v in out1.items():
                    if k != st.var and k in cur_env and v != cur_env[k]:
                        body_env[k] = _TOP
                        changed = True
                if changed:
                    self._walk_stmts(st.body, body_env, cur_ptr, cur_act, cur_ind)
            elif isinstance(st, KStoreGmem):
                self._eval_expr(st.val, cur_env, cur_ptr, cur_act, cur_ind)
                off_v, off_ind = self._eval_expr(st.offset_u64, cur_env, cur_ptr, cur_act, cur_ind)
                self._record_access(
                    st.tensor,
                    off_v,
                    is_write=True,
                    is_atomic=bool(st.is_atomic),
                    active=cur_act,
                    ptr_env=cur_ptr,
                    span_elems=max(1, int(st.vec_width)),
                    indirect=off_ind,
                )
            elif isinstance(st, KVecLoadPack):
                base_v, bi = self._eval_expr(st.base_offset_u64, cur_env, cur_ptr, cur_act, cur_ind)
                vi_v, vii = self._eval_expr(st.vec_idx, cur_env, cur_ptr, cur_act, cur_ind)
                elem_off = _abs_binop("+", base_v, _abs_binop("*", vi_v, _AbsVal.const(st.vec_width), cur_act), cur_act)
                self._record_access(
                    st.tensor,
                    elem_off,
                    is_write=False,
                    is_atomic=False,
                    active=cur_act,
                    ptr_env=cur_ptr,
                    span_elems=max(1, int(st.vec_width)),
                    indirect=(bi or vii),
                )
                for dv in st.dst_vars:
                    cur_env[dv] = _TOP
                    cur_ind.add(dv)
            elif isinstance(st, KVecStorePack):
                for val_e in st.vals:
                    self._eval_expr(val_e, cur_env, cur_ptr, cur_act, cur_ind)
                base_v, bi = self._eval_expr(st.base_offset_u64, cur_env, cur_ptr, cur_act, cur_ind)
                vi_v, vii = self._eval_expr(st.vec_idx, cur_env, cur_ptr, cur_act, cur_ind)
                elem_off = _abs_binop("+", base_v, _abs_binop("*", vi_v, _AbsVal.const(st.vec_width), cur_act), cur_act)
                self._record_access(
                    st.tensor,
                    elem_off,
                    is_write=True,
                    is_atomic=False,
                    active=cur_act,
                    ptr_env=cur_ptr,
                    span_elems=max(1, int(st.vec_width)),
                    indirect=(bi or vii),
                )
            elif isinstance(st, KAsyncCopyG2S):
                rv, _ = self._eval_expr(st.row_valid, cur_env, cur_ptr, cur_act, cur_ind)
                copy_act, _ = self._split_active(rv, cur_act)
                if any(copy_act):
                    off_v, off_ind = self._eval_expr(st.gmem_offset_u64, cur_env, cur_ptr, copy_act, cur_ind)
                    eb = max(1, int(dtype_nbytes(st.dtype)))
                    span = max(1, 16 // eb)
                    self._record_access(
                        st.gmem_tensor,
                        off_v,
                        is_write=False,
                        is_atomic=False,
                        active=copy_act,
                        ptr_env=cur_ptr,
                        span_elems=span,
                        indirect=off_ind,
                    )
            elif isinstance(st, KStoreSmem):
                self._eval_expr(st.val, cur_env, cur_ptr, cur_act, cur_ind)
                self._eval_expr(st.idx_expr, cur_env, cur_ptr, cur_act, cur_ind)
                if st.slot_expr is not None:
                    self._eval_expr(st.slot_expr, cur_env, cur_ptr, cur_act, cur_ind)
            elif isinstance(st, (KMonoidInit, KMonoidCombine, KWarpReduce, KBlockReduce)):
                for attr in ("state_vars", "dst_vars", "src_vars"):
                    for ex in getattr(st, attr, ()):
                        self._eval_expr(ex, cur_env, cur_ptr, cur_act, cur_ind)
            elif isinstance(st, KAvx2DotAccum):
                lo_v, li = self._eval_expr(st.lhs_offset_u64, cur_env, cur_ptr, cur_act, cur_ind)
                ro_v, ri = self._eval_expr(st.rhs_offset_u64, cur_env, cur_ptr, cur_act, cur_ind)
                kl_v, _ = self._eval_expr(st.k_len, cur_env, cur_ptr, cur_act, cur_ind)
                kl_iv = _val_to_interval(kl_v, cur_act)
                span = kl_iv[1] if (kl_iv is not None and kl_iv[1] > 0) else 1
                if kl_iv is None:
                    lo_v, ro_v = _TOP, _TOP
                self._record_access(st.lhs_tensor, lo_v, is_write=False, is_atomic=False, active=cur_act, ptr_env=cur_ptr, span_elems=span, indirect=li)
                self._record_access(st.rhs_tensor, ro_v, is_write=False, is_atomic=False, active=cur_act, ptr_env=cur_ptr, span_elems=span, indirect=ri)
            elif isinstance(st, KTileScan):
                b_iv = _val_to_interval(cur_env.get(st.bound_dim, _TOP), cur_act)
                scan_env = dict(cur_env)
                scan_env[st.scan_var] = _AbsVal.interval(0, b_iv[1] - 1) if (b_iv is not None and b_iv[1] > 0) else _TOP
                self._walk_stmts(st.body_stmts, scan_env, cur_ptr, cur_act, cur_ind)
                for ie in st.input_exprs:
                    self._eval_expr(ie, scan_env, cur_ptr, cur_act, cur_ind)
                if st.epilogue_stmts:
                    ep_env = dict(cur_env)
                    if st.epilogue_var:
                        ep_env[st.epilogue_var] = scan_env[st.scan_var]
                    self._walk_stmts(st.epilogue_stmts, ep_env, cur_ptr, cur_act, cur_ind)
            elif isinstance(st, (KDeclSmem, KCtaBarrier, KAsyncCommit, KAsyncWait, KTcMmaTile, KTcMmaGrid)):
                # Synchronization, SMEM declaration, and MMA operate purely on SMEM/registers
                # (all GMEM transfers are already recorded via KLoadGmem/KStoreGmem/KAsyncCopyG2S).
                pass
            else:
                # Unknown statement type: fail-safe conservative overapprox on ALL bound buffers!
                for pname, p in self.param_by_name.items():
                    if p.shape:
                        self._record_access(
                            pname, _TOP, is_write=bool(p.is_output or p.is_state), is_atomic=False, active=cur_act, ptr_env=cur_ptr
                        )
        return cur_env, cur_act

    def run(self) -> List[DerivedMemoryFootprint]:
        all_active = (True,) * self.num_lanes
        self._walk_stmts(self.km.body, self.init_env, {}, all_active, set())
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
    """Spot-check adjacent/sampled tiles of `node` to detect overlapping non-atomic writes
    (complements `strict_v1` formal non-atomic injectivity!)."""
    gx, gy, gz = max(1, int(grid_dims[0])), max(1, int(grid_dims[1])), max(1, int(grid_dims[2]))
    total = gx * gy * gz
    if total <= 1:
        return True, []

    # Sample first tiles along every axis + boundary tiles
    coords: List[Tuple[int, int, int]] = []
    seen: Set[Tuple[int, int, int]] = set()
    candidates = [
        (0, 0, 0),
        (min(1, gx - 1), 0, 0),
        (gx - 1, 0, 0),
        (0, min(1, gy - 1), 0),
        (0, gy - 1, 0),
        (0, 0, min(1, gz - 1)),
        (0, 0, gz - 1),
        (gx - 1, gy - 1, gz - 1),
    ]
    for c in candidates:
        if c not in seen:
            seen.add(c)
            coords.append(c)
    # Fill remaining sample budget with consecutive tiles
    lin = 0
    while len(coords) < min(total, max_sample_tiles) and lin < total:
        tx = lin % gx
        ty = (lin // gx) % gy
        tz = lin // (gx * gy)
        c = (tx, ty, tz)
        if c not in seen:
            seen.add(c)
            coords.append(c)
        lin += 1

    # Map phys_buf_id -> list of (coord, intervals, overapprox)
    writes_by_buf: Dict[int, List[Tuple[Tuple[int, int, int], Tuple[Tuple[int, int], ...], bool]]] = {}
    issues: List[str] = []
    for c in coords:
        fps = derive_tile_memory_footprints(km, node, bmap, phys_buf_ids, dims, c, (gx, gy, gz))
        for fp in fps:
            if fp.out_of_bounds_detected:
                issues.append(
                    f"Node {node.node_id} tile {c} param {fp.param_name} detected out-of-bounds access"
                )
            if fp.is_write and not fp.is_atomic:
                writes_by_buf.setdefault(fp.phys_buf_id, []).append(
                    (c, fp.intervals(), fp.is_conservative_overapprox)
                )

    for pid, wlist in writes_by_buf.items():
        for i in range(len(wlist)):
            c1, ivs1, _oa1 = wlist[i]
            for j in range(i + 1, len(wlist)):
                c2, ivs2, _oa2 = wlist[j]
                ov = _interval_lists_overlap(ivs1, ivs2)
                if ov is not None:
                    (s1, e1), (s2, e2) = ov
                    issues.append(
                        f"Node {node.node_id} non-atomic write overlap on phys_buf {pid}: "
                        f"tile {c1} [{s1},{e1}) overlaps tile {c2} [{s2},{e2})"
                    )
                    return False, issues
    return (len(issues) == 0), issues
