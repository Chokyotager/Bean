"""Generic IEEE-FP64 AST Interpreter — Independent Numerical Reference Oracle.

Executes ANY type-checked BeanProgram directly from its AST in float64 with zero
operator-specific logic. Preserves ordinary mathematical semantics (never silently
clamps log/sqrt/rsqrt/div), while `interpret_bean_safe()` catches all numerical
domain faults (`div_by_zero`, `log_domain`, `sqrt_domain`, `rsqrt_domain`,
`exp_overflow`, `nonfinite_intermediate`, `nonfinite_output`, `oob_index`) and
returns a structured `EvalOutcome` with a finite evolutionary fitness penalty.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import random
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from bean_ast import (
    AbsentExpr, BeanCompileError, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr, ContractExpr, ContractSp24Expr,
    Expr, ForStmt, GatherExpr,
    IfStmt, IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr, OuterExpr, ParStmt,
    PermuteExpr, PopOpExpr, RandExpr, SafeIdxExpr, ScanFoldExpr, SliceRange, SortExpr, Stmt,
    StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef, WhileTileStmt,
)

_ABSENT = object()
from bean_typecheck import MonoidInfo, TypedProgram


# Finite deterministic fitness penalties for numerical domain and budget violations
DOMAIN_FAULT_PENALTIES: Dict[str, float] = {
    "div_by_zero": 1e6,
    "log_domain": 1e6,
    "sqrt_domain": 1e6,
    "rsqrt_domain": 1e6,
    "pow_domain": 1e6,
    "exp_overflow": 1e6,
    "nonfinite_intermediate": 1e6,
    "nonfinite_output": 1e6,
    "oob_index": 2e6,
    "step_budget_exceeded": 1.5e6,
    "oracle_budget_exceeded": 1.5e6,
    "state_budget_exceeded": 1.5e6,
    "wall_budget_exceeded": 1.5e6,
    "invalid_pc": 2.0e6,
}


def _to_i32(v: int) -> int:
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _to_u32(v: Any) -> int:
    return int(v) & 0xFFFFFFFF


def _c_round(v: float) -> float:
    return math.copysign(math.floor(abs(v) + 0.5), v)


def _stable_sigmoid(v: float) -> float:
    if v >= 0.0:
        return 1.0 / (1.0 + math.exp(-v))
    ev = math.exp(v)
    return ev / (1.0 + ev)


def _stable_softplus(v: float) -> float:
    if v >= 0.0:
        return v + math.log1p(math.exp(-v))
    return math.log1p(math.exp(v))


def _stable_logsigmoid(v: float) -> float:
    if v >= 0.0:
        return -math.log1p(math.exp(-v))
    return v - math.log1p(math.exp(v))


@dataclass(frozen=True)
class ResourceBudget:
    """Enforced execution resource budget for stateful/algorithmic Bean programs."""

    max_steps: int = 200_000
    max_oracle_evals: int = 2_000
    max_state_bytes: int = 16 * 1024 * 1024
    max_wall_ms: float = 5_000.0

    def validate(self) -> None:
        if self.max_steps <= 0 or self.max_oracle_evals < 0 or self.max_state_bytes <= 0 or self.max_wall_ms <= 0:
            raise BeanCompileError(f"Invalid non-positive ResourceBudget: {self}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "max_oracle_evals": self.max_oracle_evals,
            "max_state_bytes": self.max_state_bytes,
            "max_wall_ms": self.max_wall_ms,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> ResourceBudget:
        return ResourceBudget(
            max_steps=int(d.get("max_steps", 200_000)),
            max_oracle_evals=int(d.get("max_oracle_evals", 2_000)),
            max_state_bytes=int(d.get("max_state_bytes", 16 * 1024 * 1024)),
            max_wall_ms=float(d.get("max_wall_ms", 5_000.0)),
        )


def prng_mix32(seed: int, stream: int, step: int) -> int:
    """Bit-exact counter-based PRNG matching Lean `Bean.prngMix32` and C++/CUDA."""
    z = (
        (int(seed) & 0xFFFFFFFF)
        ^ (((int(stream) & 0xFFFFFFFF) * 0x9E3779B9) & 0xFFFFFFFF)
        ^ (((int(step) & 0xFFFFFFFF) * 0x85EBCA6B) & 0xFFFFFFFF)
    )
    z = (z + 0x9E3779B9) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    z = (z ^ (z >> 16)) & 0xFFFFFFFF
    return z


def prng_u01(seed: int, stream: int, step: int) -> float:
    """Strictly open (0, 1) reproducible uniform draw."""
    h = prng_mix32(seed, stream, step)
    return ((h >> 8) + 0.5) / 16777216.0


def prng_norm(seed: int, stream: int, step: int) -> float:
    """Reproducible standard normal N(0, 1) via Box-Muller on counter-based uniforms."""
    s2 = (int(step) * 2) & 0xFFFFFFFF
    u1 = prng_u01(seed, stream, s2)
    u2 = prng_u01(seed, stream, (s2 + 1) & 0xFFFFFFFF)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(6.283185307179586 * u2)


def prng_idx(seed: int, stream: int, step: int, bound: int) -> int:
    if bound <= 0:
        raise BeanNumericalDomainError("oob_index", f"rand_idx bound must be > 0, got {bound}")
    return prng_mix32(seed, stream, step) % bound


class BeanNumericalDomainError(Exception):
    """Raised by strict `interpret_bean()` on mathematical domain or non-finite faults."""

    def __init__(self, fault: str, detail: str):
        super().__init__(f"[{fault}] {detail}")
        self.fault = fault
        self.detail = detail


@dataclass
class EvalOutcome:
    """Total, exception-free result from `interpret_bean_safe()`."""

    ok: bool
    outputs: Dict[str, List[float]] = field(default_factory=dict)
    domain_fault: Optional[str] = None
    detail: str = ""
    nonfinite_count: int = 0
    fitness_penalty: float = 0.0
    steps_used: int = 0
    oracle_evals_used: int = 0
    final_states: Dict[str, List[float]] = field(default_factory=dict)


def domain_fault_penalty(fault: Optional[str]) -> float:
    if fault is None:
        return 0.0
    return DOMAIN_FAULT_PENALTIES.get(fault, 1e6)


def tensor_size(shape: List[str], dims: Dict[str, int]) -> int:
    sz = 1
    for s in shape:
        sz *= int(s) if s.isdigit() else dims[s]
    return sz


def f32_to_bf16_u16(x: float) -> int:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 uint16."""
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_f32(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(h) & 0xFFFF) << 16))[0]


def f32_to_f16_u16(x: float) -> int:
    """Exact IEEE-754 round-to-nearest-even float32 -> binary16 uint16."""
    try:
        return struct.unpack("<H", struct.pack("<e", float(x)))[0]
    except OverflowError as exc:
        raise BeanNumericalDomainError("nonfinite_overflow", f"f16 overflow on {x}") from exc


def f16_u16_to_f32(h: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", int(h) & 0xFFFF))[0])


def quantize_f16(x: float) -> float:
    return _check_finite(f16_u16_to_f32(f32_to_f16_u16(x)), f"f16({x})", fault="nonfinite_overflow")


def quantize_bf16(x: float) -> float:
    return _check_finite(bf16_u16_to_f32(f32_to_bf16_u16(x)), f"bf16({x})", fault="nonfinite_overflow")


def f32_to_f8e4m3_u8(x: float) -> int:
    """Exact OCP FP8 E4M3FN conversion (RNE, satfinite to +-448.0, NaN -> 0x7F)."""
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    sign = (bits >> 31) & 1
    abs_bits = bits & 0x7FFFFFFF
    if abs_bits > 0x7F800000:
        return (sign << 7) | 0x7F
    if abs_bits >= 0x43E00000:  # >= 448.0 (including +inf) -> saturate to 448.0
        return (sign << 7) | 0x7E
    f_exp = (abs_bits >> 23) & 0xFF
    f_mant = abs_bits & 0x7FFFFF
    if f_exp >= 121:  # normal E4M3 (>= 2^-6)
        e4 = f_exp - 120
        round_bit = (f_mant >> 19) & 1
        sticky = 1 if (f_mant & 0x7FFFF) != 0 else 0
        lsb = (f_mant >> 20) & 1
        m3 = (f_mant >> 20) + (1 if (round_bit and (sticky or lsb)) else 0)
        if m3 == 8:
            m3 = 0
            e4 += 1
        if e4 > 15 or (e4 == 15 and m3 >= 7):
            return (sign << 7) | 0x7E
        return (sign << 7) | (e4 << 3) | m3
    if f_exp < 117:  # < 2^-10 -> rounds to +-0
        return sign << 7
    full_m = 0x800000 | f_mant
    sh = 141 - f_exp
    q = full_m >> sh
    rem = full_m & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    if q >= 8:
        return (sign << 7) | (1 << 3)
    return (sign << 7) | q


def f8e4m3_u8_to_f32(u: int) -> float:
    """Exact OCP FP8 E4M3FN byte -> IEEE float32."""
    u = int(u) & 0xFF
    sign = -1.0 if (u & 0x80) else 1.0
    exp = (u >> 3) & 0xF
    mant = u & 0x7
    if exp == 15 and mant == 7:
        return float("nan")
    if exp == 0:
        if mant == 0:
            return -0.0 if (u & 0x80) else 0.0
        return sign * (mant * (2.0 ** -9))
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def f32_to_f8e5m2_u8(x: float) -> int:
    """Exact OCP FP8 E5M2 conversion (RNE, satfinite to +-57344.0, NaN -> 0x7F)."""
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    sign = (bits >> 31) & 1
    abs_bits = bits & 0x7FFFFFFF
    if abs_bits > 0x7F800000:
        return (sign << 7) | 0x7F
    if abs_bits >= 0x47600000:  # >= 57344.0 (including +inf) -> saturate to 57344.0
        return (sign << 7) | 0x7B
    f_exp = (abs_bits >> 23) & 0xFF
    f_mant = abs_bits & 0x7FFFFF
    if f_exp >= 113:  # normal E5M2 (>= 2^-14)
        e5 = f_exp - 112
        round_bit = (f_mant >> 20) & 1
        sticky = 1 if (f_mant & 0xFFFFF) != 0 else 0
        lsb = (f_mant >> 21) & 1
        m2 = (f_mant >> 21) + (1 if (round_bit and (sticky or lsb)) else 0)
        if m2 == 4:
            m2 = 0
            e5 += 1
        if e5 >= 31:
            return (sign << 7) | 0x7B
        return (sign << 7) | (e5 << 2) | m2
    if f_exp < 110:  # < 2^-17 -> rounds to +-0
        return sign << 7
    full_m = 0x800000 | f_mant
    sh = 134 - f_exp
    q = full_m >> sh
    rem = full_m & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    if q >= 4:
        return (sign << 7) | (1 << 2)
    return (sign << 7) | q


def f8e5m2_u8_to_f32(u: int) -> float:
    """Exact OCP FP8 E5M2 byte -> IEEE float32 (identical to binary16 high byte)."""
    return f16_u16_to_f32((int(u) & 0xFF) << 8)


def quantize_f8e4m3(x: float) -> float:
    return _check_finite(f8e4m3_u8_to_f32(f32_to_f8e4m3_u8(x)), f"f8e4m3({x})", fault="nonfinite_overflow")


def quantize_f8e5m2(x: float) -> float:
    return _check_finite(f8e5m2_u8_to_f32(f32_to_f8e5m2_u8(x)), f"f8e5m2({x})", fault="nonfinite_overflow")


def quantize_i8_int(x: float) -> int:
    xf = _check_finite(float(x), f"i8({x})", fault="nonfinite_intermediate")
    q = int(_c_round(xf))
    return -128 if q < -128 else (127 if q > 127 else q)


def quantize_u8_int(x: float) -> int:
    xf = _check_finite(float(x), f"u8({x})", fault="nonfinite_intermediate")
    q = int(_c_round(xf))
    return 0 if q < 0 else (255 if q > 255 else q)


def e8m0_u8_to_f32(u: int) -> float:
    e = int(u) & 0xFF
    if e == 255:
        raise BeanNumericalDomainError("nonfinite_intermediate", "e8m0_scale(255) is OCP MX NaN")
    if e == 0:
        return struct.unpack("<f", struct.pack("<I", 0x00400000))[0]
    return struct.unpack("<f", struct.pack("<I", e << 23))[0]


def unpack_i4_lo(b: int) -> int:
    return ((int(b) & 0xF) ^ 8) - 8


def unpack_i4_hi(b: int) -> int:
    return (((int(b) >> 4) & 0xF) ^ 8) - 8


def pack_i4x2(lo: float, hi: float) -> int:
    lo_f = _check_finite(float(lo), f"pack_i4x2 lo({lo})", fault="nonfinite_intermediate")
    hi_f = _check_finite(float(hi), f"pack_i4x2 hi({hi})", fault="nonfinite_intermediate")
    lo_i = int(_c_round(lo_f))
    hi_i = int(_c_round(hi_f))
    lo_i = -8 if lo_i < -8 else (7 if lo_i > 7 else lo_i)
    hi_i = -8 if hi_i < -8 else (7 if hi_i > 7 else hi_i)
    return (lo_i & 0xF) | ((hi_i & 0xF) << 4)


# Exact 16-entry OCP MX FP4 E2M1 LUT (matches bean_fp4.E2M1_LUT bit-for-bit)
_E2M1_LUT: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def encode_e2m1_rne(x: float) -> int:
    """Exact OCP E2M1 round-to-nearest-even encoding with saturation at ±6.0 (NaN rejected)."""
    fx = float(x)
    if math.isnan(fx):
        raise BeanNumericalDomainError("nonfinite_intermediate", "Cannot encode NaN to OCP E2M1")
    sign_bit = 0x8 if math.copysign(1.0, fx) < 0.0 else 0x0
    ax = abs(fx)
    if ax <= 0.25:
        mag = 0
    elif ax < 0.75:
        mag = 1
    elif ax <= 1.25:
        mag = 2
    elif ax < 1.75:
        mag = 3
    elif ax <= 2.5:
        mag = 4
    elif ax < 3.5:
        mag = 5
    elif ax <= 5.0:
        mag = 6
    else:
        mag = 7
    return sign_bit | mag


def decode_e2m1(code: int) -> float:
    return _E2M1_LUT[int(code) & 0xF]


def quantize_f4e2m1(x: float) -> float:
    return _E2M1_LUT[encode_e2m1_rne(x)]


def unpack_f4_lo(b: int) -> float:
    return _E2M1_LUT[int(b) & 0xF]


def unpack_f4_hi(b: int) -> float:
    return _E2M1_LUT[(int(b) >> 4) & 0xF]


def pack_f4e2m1x2(lo: float, hi: float) -> int:
    lo_c = encode_e2m1_rne(lo)
    hi_c = encode_e2m1_rne(hi)
    return (lo_c & 0xF) | ((hi_c & 0xF) << 4)


@dataclass(frozen=True)
class IntDomain:
    """Explicit task-defined domain [low, high) for an `i32` input tensor."""

    low: int = 0
    high_dim: Optional[str] = None
    high_val: Optional[int] = None
    include_boundaries: bool = True

    def resolve_bounds(self, dims: Dict[str, int]) -> Tuple[int, int]:
        if self.high_dim is not None and self.high_val is not None:
            raise BeanCompileError("IntDomain cannot specify both high_dim and high_val")
        if self.high_dim is not None:
            if self.high_dim not in dims:
                raise BeanCompileError(f"IntDomain high_dim {self.high_dim!r} not in dims {sorted(dims.keys())}")
            hi = int(dims[self.high_dim])
        elif self.high_val is not None:
            hi = int(self.high_val)
        else:
            raise BeanCompileError("IntDomain must specify either high_dim or high_val")
        lo = int(self.low)
        if hi <= lo:
            raise BeanCompileError(f"Empty IntDomain [{lo}, {hi})")
        return lo, hi

    def to_dict(self) -> Dict[str, Any]:
        return {
            "low": self.low,
            "high_dim": self.high_dim,
            "high_val": self.high_val,
            "include_boundaries": self.include_boundaries,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> IntDomain:
        return IntDomain(
            low=int(d.get("low", 0)),
            high_dim=d.get("high_dim"),
            high_val=None if d.get("high_val") is None else int(d["high_val"]),
            include_boundaries=bool(d.get("include_boundaries", True)),
        )


def _infer_i32_compare_dim(tp: TypedProgram, tensor_name: str) -> Optional[str]:
    """Best-effort AST inference for non-campaign compiler tests: find loop dim compared with `tensor[...]`."""
    found: List[str] = []

    def walk_expr(e: Expr, loop_dims: Dict[str, str]) -> None:
        if isinstance(e, BinOp):
            if e.op in ("==", "!=", "<", "<=", ">", ">="):
                if isinstance(e.lhs, VarRef) and e.lhs.name in loop_dims and isinstance(e.rhs, IndexExpr) and e.rhs.tensor == tensor_name:
                    found.append(loop_dims[e.lhs.name])
                elif isinstance(e.rhs, VarRef) and e.rhs.name in loop_dims and isinstance(e.lhs, IndexExpr) and e.lhs.tensor == tensor_name:
                    found.append(loop_dims[e.rhs.name])
            walk_expr(e.lhs, loop_dims)
            walk_expr(e.rhs, loop_dims)
        elif isinstance(e, UnaryOp):
            walk_expr(e.arg, loop_dims)
        elif isinstance(e, MaskExpr):
            walk_expr(e.cond, loop_dims)
            walk_expr(e.true_val, loop_dims)
            walk_expr(e.false_val, loop_dims)
        elif isinstance(e, LetExpr):
            for bs in e.stmts:
                walk_stmt(bs, loop_dims)
            walk_expr(e.result, loop_dims)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                walk_expr(el, loop_dims)
        elif isinstance(e, TileFoldExpr):
            ld = dict(loop_dims)
            ld[e.var] = e.bound
            for bs in e.body_stmts:
                walk_stmt(bs, ld)
            walk_expr(e.result, ld)

    def walk_stmt(s: Stmt, loop_dims: Dict[str, str]) -> None:
        if isinstance(s, ParStmt):
            ld = dict(loop_dims)
            ld[s.var] = s.bound
            for sub in s.body:
                walk_stmt(sub, ld)
        elif isinstance(s, LetStmt):
            walk_expr(s.rhs, loop_dims)
        elif isinstance(s, StoreStmt):
            walk_expr(s.rhs, loop_dims)

    for st in tp.program.body:
        walk_stmt(st, {})
    return found[0] if found else None


def generate_inputs(
    tp: TypedProgram,
    dims: Dict[str, int],
    seed: int,
    spike: bool = False,
    input_domains: Optional[Dict[str, IntDomain]] = None,
    require_int_domains: bool = False,
) -> Dict[str, Any]:
    """Deterministic generic input generator with explicit integer-tensor domain enforcement."""
    rng = random.Random(seed)
    inputs: Dict[str, Any] = {}
    domains = input_domains or {}
    for p in tp.program.inputs:
        if not p.shape:
            if p.dtype in ("i32", "u32"):
                if p.name in domains:
                    lo, hi = domains[p.name].resolve_bounds(dims)
                    val_i = int(rng.randrange(lo, hi))
                elif "causal" in p.name or "flag" in p.name or "mode" in p.name:
                    val_i = int(rng.randrange(0, 2))
                elif "group" in p.name or "div" in p.name:
                    val_i = 2
                else:
                    val_i = 1
                inputs[p.name] = (val_i & 0xFFFFFFFF) if p.dtype == "u32" else val_i
            else:
                inputs[p.name] = 1e-5 if "eps" in p.name else 0.75
            continue
        sz = tensor_size(p.shape, dims)
        if p.dtype == "u32":
            if p.name in domains:
                lo, hi = domains[p.name].resolve_bounds(dims)
                inputs[p.name] = [int(rng.randrange(lo, hi)) & 0xFFFFFFFF for _ in range(sz)]
            else:
                inputs[p.name] = [rng.randint(0, 0xFFFFFFFF) for _ in range(sz)]
        elif p.dtype == "i32":
            if p.name in domains:
                dom = domains[p.name]
                lo, hi = dom.resolve_bounds(dims)
                inc_bounds = dom.include_boundaries
            elif require_int_domains:
                raise BeanCompileError(
                    f"Missing explicit task-defined IntDomain for integer input tensor {p.name!r}"
                )
            else:
                inferred = _infer_i32_compare_dim(tp, p.name)
                if inferred is not None and inferred in dims:
                    lo, hi = 0, int(dims[inferred])
                else:
                    non_shape = [dims[d] for d in tp.dims if d not in p.shape]
                    lo, hi = 0, (max(non_shape) if non_shape else 16)
                inc_bounds = True
            vals_i = [rng.randrange(lo, hi) for _ in range(sz)]
            if inc_bounds and sz > 0:
                span = hi - lo
                mandatory = [
                    lo,
                    hi - 1,
                    lo + span // 2,
                    min(lo + 1, hi - 1),
                    max(lo, hi - 2),
                ]
                for idx_b, bval in enumerate(mandatory[:sz]):
                    vals_i[idx_b] = bval
            inputs[p.name] = vals_i
        elif p.dtype == "i8":
            inputs[p.name] = [rng.randint(-12, 12) for _ in range(sz)]
        elif p.dtype == "u8":
            # Valid biased E8M0 exponents around 127 (scale ~ 0.25..4.0) by default
            inputs[p.name] = [rng.randint(125, 129) for _ in range(sz)]
        elif p.dtype == "i4x2":
            inputs[p.name] = [pack_i4x2(rng.randint(-7, 7), rng.randint(-7, 7)) for _ in range(sz)]
        elif p.dtype == "f4e2m1x2":
            inputs[p.name] = [rng.randint(0, 255) for _ in range(sz)]
        else:
            scale = 0.25 if tp.contracts else 1.0
            vals = [rng.gauss(0.0, scale) for _ in range(sz)]
            if spike and sz > 0:
                stride = dims[p.shape[-1]] if not p.shape[-1].isdigit() else int(p.shape[-1])
                rows = sz // max(stride, 1)
                for r in range(rows):
                    vals[r * stride + ((r * 29 + 13) % stride)] = (12.0 if (r & 1) else -12.0) * scale
            if p.dtype == "f16":
                vals = [quantize_f16(v) for v in vals]
            elif p.dtype == "bf16":
                vals = [quantize_bf16(v) for v in vals]
            elif p.dtype == "f8e4m3":
                vals = [quantize_f8e4m3(v) for v in vals]
            elif p.dtype == "f8e5m2":
                vals = [quantize_f8e5m2(v) for v in vals]
            inputs[p.name] = vals
    return inputs


def _flat_index(shape: List[str], dims: Dict[str, int], idxs: List[int]) -> int:
    off = 0
    for s, idx in zip(shape, idxs):
        d = int(s) if s.isdigit() else dims[s]
        if idx < 0 or idx >= d:
            raise BeanNumericalDomainError("oob_index", f"AST interpreter OOB: idx={idx} not in [0, {d})")
        off = off * d + idx
    return off


def _axis_stride(shape: List[str], dims: Dict[str, int], axis: int) -> int:
    """Return row-major element stride along `axis` (1 for trailing axis)."""
    stride = 1
    for s in shape[axis + 1:]:
        stride *= int(s) if s.isdigit() else dims[s]
    return stride


def _check_finite(val: float, ctx: str, fault: str = "nonfinite_intermediate") -> float:
    if not math.isfinite(val):
        raise BeanNumericalDomainError(fault, f"Non-finite value ({val}) produced by {ctx}")
    return val


def _lse_combine(
    s1: Optional[Tuple[float, float]], s2: Optional[Tuple[float, float]]
) -> Optional[Tuple[float, float]]:
    if s2 is None:
        return s1
    if s1 is None:
        return s2
    m1, l1 = s1
    m2, l2 = s2
    _check_finite(m1, "OnlineLSE.m1")
    _check_finite(l1, "OnlineLSE.l1")
    _check_finite(m2, "OnlineLSE.m2")
    _check_finite(l2, "OnlineLSE.l2")
    mn = m1 if m1 >= m2 else m2
    try:
        ln = l1 * math.exp(m1 - mn) + l2 * math.exp(m2 - mn)
    except OverflowError as exc:
        raise BeanNumericalDomainError("exp_overflow", f"OnlineLSE exp overflow: {exc}") from exc
    _check_finite(ln, "OnlineLSE.l")
    return (mn, ln)


def _online_softmax_combine(
    s1: Optional[Tuple[float, float, List[float]]],
    s2: Optional[Tuple[float, float, List[float]]],
) -> Optional[Tuple[float, float, List[float]]]:
    if s2 is None:
        return s1
    if s1 is None:
        return s2
    m1, l1, o1 = s1
    m2, l2, o2 = s2
    _check_finite(m1, "OnlineSoftmax.m1")
    _check_finite(l1, "OnlineSoftmax.l1")
    _check_finite(m2, "OnlineSoftmax.m2")
    _check_finite(l2, "OnlineSoftmax.l2")
    mn = m1 if m1 >= m2 else m2
    try:
        a1 = math.exp(m1 - mn)
        a2 = math.exp(m2 - mn)
    except OverflowError as exc:
        raise BeanNumericalDomainError("exp_overflow", f"OnlineSoftmax exp overflow: {exc}") from exc
    ln = _check_finite(l1 * a1 + l2 * a2, "OnlineSoftmax.l")
    on = [_check_finite(v1 * a1 + v2 * a2, "OnlineSoftmax.o") for v1, v2 in zip(o1, o2)]
    return (mn, ln, on)


def _entropy_combine(
    s1: Optional[Tuple[float, float, float]],
    s2: Optional[Tuple[float, float, float]],
) -> Optional[Tuple[float, float, float]]:
    if s2 is None:
        return s1
    if s1 is None:
        return s2
    m1, l1, e1 = s1
    m2, l2, e2 = s2
    mn = m1 if m1 >= m2 else m2
    try:
        a1 = math.exp(m1 - mn)
        a2 = math.exp(m2 - mn)
    except OverflowError as exc:
        raise BeanNumericalDomainError("exp_overflow", f"Entropy exp overflow: {exc}") from exc
    ln = _check_finite(l1 * a1 + l2 * a2, "Entropy.l")
    en = _check_finite(e1 * a1 + e2 * a2, "Entropy.s")
    return (mn, ln, en)


def _monoid_init(minfo: MonoidInfo, dims: Dict[str, int]) -> List[Any]:
    st: List[Any] = []
    for c in minfo.components:
        if c == "Sum":
            st.append(0.0)
        elif c == "Prod":
            st.append(1.0)
        elif c == "Max":
            st.append(-math.inf)
        elif c == "Min":
            st.append(math.inf)
        elif c in ("LinearRecurrence", "GRNDecay"):
            st.append((1.0, 0.0))  # identity (a=1, b=0) for (a1, b1) o (a2, b2) = (a2*a1, a2*b1 + b2)
        elif c == "OnlineLSE":
            st.append(None)  # Option (m, l)
        elif c == "Welford":
            st.append((0.0, 0.0, 0.0))  # (count, mean, m2)
        elif c in ("ArgMin", "ArgMax"):
            st.append(None)  # Option (val, idx)
        elif c == "Entropy":
            st.append(None)  # Option (m, l, sum_exp_z)
        elif c == "OnlineSoftmax":
            st.append(None)  # Option (m, l, vec[D])
        elif c == "SumVec":
            assert minfo.vec_dim is not None
            st.append([0.0] * dims[minfo.vec_dim])
        elif c.startswith("TopK(") and c.endswith(")"):
            st.append([])  # sorted list of (val, idx) up to K
        else:
            raise BeanCompileError(f"Interpreter unsupported monoid component {c}")
    return st


def _monoid_step(minfo: MonoidInfo, state: List[Any], vals: Any, idx: int = 0) -> List[Any]:
    if vals is _ABSENT:
        return state
    out: List[Any] = []
    vpos = 0
    for c, st in zip(minfo.components, state):
        if c == "OnlineSoftmax":
            s_v, vec_v = vals[vpos], vals[vpos + 1]
            vpos += 2
            if s_v is _ABSENT or vec_v is _ABSENT:
                out.append(st)
            else:
                score = _check_finite(float(s_v), "OnlineSoftmax score")
                vec = [_check_finite(float(x), "OnlineSoftmax vec") for x in vec_v]
                out.append(_online_softmax_combine(st, (score, 1.0, vec)))
            continue
        if c in ("LinearRecurrence", "GRNDecay"):
            a_v, b_v = vals[vpos], vals[vpos + 1]
            vpos += 2
            if a_v is _ABSENT or b_v is _ABSENT:
                out.append(st)
            else:
                fa = _check_finite(float(a_v), f"{c}.a")
                fb = _check_finite(float(b_v), f"{c}.b")
                if c == "GRNDecay":
                    # GRN-v3 / EMA lift: (g, x) -> (g, (1 - g) * x)
                    fb = _check_finite((1.0 - fa) * fb, "GRNDecay.(1-g)*x")
                a1, b1 = st
                # Noncommutative associative composition: (a1, b1) o (a2, b2) = (a2 * a1, a2 * b1 + b2)
                an = _check_finite(fa * a1, f"{c}.a_next")
                bn = _check_finite(fa * b1 + fb, f"{c}.b_next")
                out.append((an, bn))
            continue
        v = vals[vpos]
        vpos += 1
        if v is _ABSENT:
            out.append(st)
            continue
        if c == "SumVec":
            vec = [_check_finite(float(x), "SumVec input") for x in v]
            out.append([_check_finite(a + b, "SumVec combine") for a, b in zip(st, vec)])
            continue
        fv = _check_finite(float(v), f"monoid({c}) input")
        if c == "Sum":
            out.append(_check_finite(st + fv, "Sum monoid combine"))
        elif c == "Prod":
            out.append(_check_finite(st * fv, "Prod monoid combine"))
        elif c == "Max":
            out.append(fv if fv > st else st)
        elif c == "Min":
            out.append(fv if fv < st else st)
        elif c == "OnlineLSE":
            out.append(_lse_combine(st, (fv, 1.0)))
        elif c == "Welford":
            cnt, mean, m2 = st
            cnt_n = cnt + 1.0
            delta = fv - mean
            mean_n = mean + delta / cnt_n
            delta2 = fv - mean_n
            m2_n = _check_finite(m2 + delta * delta2, "Welford.m2")
            out.append((cnt_n, mean_n, m2_n))
        elif c == "ArgMin":
            if st is None or fv < st[0] or (fv == st[0] and idx < st[1]):
                out.append((fv, int(idx)))
            else:
                out.append(st)
        elif c == "ArgMax":
            if st is None or fv > st[0] or (fv == st[0] and idx < st[1]):
                out.append((fv, int(idx)))
            else:
                out.append(st)
        elif c == "Entropy":
            out.append(_entropy_combine(st, (fv, 1.0, fv)))
        elif c.startswith("TopK(") and c.endswith(")"):
            k_lim = int(c[5:-1])
            merged = list(st) + [(fv, int(idx))]
            merged.sort(key=lambda p: (-p[0], p[1]))
            out.append(merged[:k_lim])
        else:
            raise BeanCompileError(f"Interpreter unsupported monoid component {c}")
    return out


def _monoid_unpack(minfo: MonoidInfo, state: List[Any], dims: Dict[str, int]) -> List[Any]:
    out: List[Any] = []
    for c, st in zip(minfo.components, state):
        if c == "Sum":
            out.append(float(st))
        elif c == "Prod":
            out.append(float(st))
        elif c == "Max":
            out.append(-1e30 if math.isinf(st) and st < 0 else float(st))
        elif c == "Min":
            out.append(1e30 if math.isinf(st) and st > 0 else float(st))
        elif c in ("LinearRecurrence", "GRNDecay"):
            out.extend([float(st[0]), float(st[1])])
        elif c == "OnlineLSE":
            if st is None:
                out.extend([-1e30, 0.0])
            else:
                out.extend([float(st[0]), float(st[1])])
        elif c == "Welford":
            out.extend([float(st[0]), float(st[1]), float(st[2])])
        elif c == "ArgMin":
            if st is None:
                out.extend([1e30, 0])
            else:
                out.extend([float(st[0]), int(st[1])])
        elif c == "ArgMax":
            if st is None:
                out.extend([-1e30, 0])
            else:
                out.extend([float(st[0]), int(st[1])])
        elif c == "Entropy":
            if st is None:
                out.extend([-1e30, 0.0, 0.0])
            else:
                out.extend([float(st[0]), float(st[1]), float(st[2])])
        elif c == "OnlineSoftmax":
            assert minfo.vec_dim is not None
            if st is None:
                out.extend([-1e30, 0.0, [0.0] * dims[minfo.vec_dim]])
            else:
                out.extend([float(st[0]), float(st[1]), [float(x) for x in st[2]]])
        elif c == "SumVec":
            out.append([float(x) for x in st])
        elif c.startswith("TopK(") and c.endswith(")"):
            k_lim = int(c[5:-1])
            vals_k = [float(p[0]) for p in st] + [-1e30] * (k_lim - len(st))
            idxs_k = [int(p[1]) for p in st] + [0] * (k_lim - len(st))
            out.extend([vals_k, idxs_k])
    return out


def _check_runtime_assumptions(tp: TypedProgram, dims: Dict[str, int]) -> None:
    """Enforce every `assume` contract on runtime symbolic dimensions before execution."""
    clauses = tp.program.assumptions or getattr(tp, "assumptions", ())
    for clause in clauses:
        if clause.dim not in dims:
            raise ValueError(
                f"Runtime assume contract violated: {clause.format_clause()} (missing dimension {clause.dim!r})"
            )
        actual = int(dims[clause.dim])
        if not clause.check_runtime(dims):
            raise ValueError(
                f"Runtime assume contract violated: {clause.format_clause()} (got {clause.dim}={actual})"
            )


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


def _stmts_has_warp_lut(stmts: List[Stmt]) -> bool:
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


def _has_nested_par_with_warp_lut(stmts: List[Stmt]) -> bool:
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


def _interpret_core(
    tp: TypedProgram,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
    states: Optional[Dict[str, List[Any]]] = None,
    oracles: Optional[Dict[str, Callable[[Tuple[float, ...]], float]]] = None,
    budget: Optional[ResourceBudget] = None,
    counters: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, List[float]], Dict[str, List[Any]]]:
    _check_runtime_assumptions(tp, dims)
    prog = tp.program
    t_start = time.perf_counter()
    if budget is not None:
        budget.validate()

    # Allocate isolated mutable state buffers (enforcing max_state_bytes)
    state_bufs: Dict[str, List[Any]] = {}
    total_state_bytes = 0
    for p in prog.states:
        sz = tensor_size(p.shape, dims)
        elem_b = 2 if p.dtype in ("f16", "bf16") else 4
        total_state_bytes += sz * elem_b
        if states is not None and p.name in states:
            src = states[p.name]
            if len(src) != sz:
                raise BeanCompileError(f"Initial state {p.name!r} length {len(src)} != expected {sz}")
            state_bufs[p.name] = [
                (int(v) & 0xFFFFFFFF) if p.dtype == "u32" else (int(v) if p.dtype == "i32" else float(v))
                for v in src
            ]
        else:
            state_bufs[p.name] = [0 if p.dtype in ("i32", "u32") else 0.0] * sz
    if budget is not None and total_state_bytes > budget.max_state_bytes:
        raise BeanNumericalDomainError(
            "state_budget_exceeded",
            f"State footprint {total_state_bytes}B exceeds budget {budget.max_state_bytes}B",
        )

    oracle_fns = oracles or {}
    for o in prog.oracles:
        if o.name not in oracle_fns:
            raise BeanCompileError(f"Missing external oracle callback for {o.name!r}")

    read_bufs: Dict[str, Any] = {}
    for p in prog.inputs:
        if p.shape:
            read_bufs[p.name] = inputs[p.name]
    for p in prog.states:
        read_bufs[p.name] = state_bufs[p.name]

    read_params = {**tp.input_map, **tp.state_map}
    write_params = {**tp.output_map, **tp.state_map}

    outputs: Dict[str, List[float]] = {
        p.name: [0.0] * tensor_size(p.shape, dims) for p in prog.outputs
    }
    write_bufs: Dict[str, List[Any]] = {**outputs, **state_bufs}

    base_env: Dict[str, Any] = {}
    for d, v in dims.items():
        base_env[d] = int(v)
    for p in prog.inputs:
        if not p.shape:
            if p.dtype == "u32":
                base_env[p.name] = int(inputs[p.name]) & 0xFFFFFFFF
            elif p.dtype == "i32":
                base_env[p.name] = int(inputs[p.name])
            else:
                base_env[p.name] = float(inputs[p.name])

    cnt = counters if counters is not None else {"steps": 0, "oracles": 0}

    def check_step_budget() -> None:
        if budget is not None:
            if cnt["steps"] >= budget.max_steps:
                raise BeanNumericalDomainError(
                    "step_budget_exceeded", f"Step budget exceeded ({cnt['steps']} >= {budget.max_steps})"
                )
            cnt["steps"] += 1
            if (cnt["steps"] & 63) == 0:
                if (time.perf_counter() - t_start) * 1000.0 > budget.max_wall_ms:
                    raise BeanNumericalDomainError(
                        "wall_budget_exceeded", f"Wall time exceeded {budget.max_wall_ms} ms"
                    )
        else:
            cnt["steps"] += 1

    def resolve_bound(bound: str, env: Dict[str, Any]) -> int:
        if bound.isdigit():
            return int(bound)
        if bound in dims:
            return int(dims[bound])
        return int(env[bound])

    def eval_expr(e: Expr, env: Dict[str, Any]) -> Any:
        if isinstance(e, AbsentExpr):
            return _ABSENT
        if isinstance(e, NumLit):
            return float(e.value)
        if isinstance(e, VarRef):
            if e.name in read_params and len(read_params[e.name].shape) == 1 and e.name not in env:
                return [float(x) for x in read_bufs[e.name]]
            return env[e.name]
        if isinstance(e, IndexExpr):
            if e.tensor in env:
                bound_val = env[e.tensor]
                if isinstance(bound_val, list):
                    idx = int(eval_expr(e.indices[0], env))  # type: ignore[arg-type]
                    if idx < 0 or idx >= len(bound_val):
                        raise BeanNumericalDomainError("oob_index", f"Vector OOB: {e.tensor}[{idx}] len={len(bound_val)}")
                    el = bound_val[idx]
                    return int(el) if isinstance(el, int) and not isinstance(el, bool) else float(el)
                if isinstance(bound_val, tuple) and bound_val[0] == "_mat":
                    _, u_vec, v_vec = bound_val
                    i0 = int(eval_expr(e.indices[0], env))  # type: ignore[arg-type]
                    i1 = int(eval_expr(e.indices[1], env))  # type: ignore[arg-type]
                    if i0 < 0 or i0 >= len(u_vec) or i1 < 0 or i1 >= len(v_vec):
                        raise BeanNumericalDomainError("oob_index", f"Outer matrix OOB: {e.tensor}[{i0},{i1}]")
                    return _check_finite(float(u_vec[i0]) * float(v_vec[i1]), "outer_index")
                if isinstance(bound_val, tuple) and bound_val[0] == "_view":
                    _, base_tn, perm = bound_val
                    base_p = read_params[base_tn]
                    rk = len(perm)
                    if e.indices[-1] is None:
                        pref = [int(eval_expr(x, env)) for x in e.indices[:-1]]  # type: ignore[arg-type]
                        last_axis = perm[-1]
                        last_dim_s = base_p.shape[last_axis]
                        last_len = int(last_dim_s) if last_dim_s.isdigit() else dims[last_dim_s]
                        res_v: List[float] = []
                        for d_i in range(last_len):
                            p_idxs = pref + [d_i]
                            orig_idxs = [0] * rk
                            for k_a, ax in enumerate(perm):
                                orig_idxs[ax] = p_idxs[k_a]
                            flat = _flat_index(base_p.shape, dims, orig_idxs)
                            res_v.append(float(read_bufs[base_tn][flat]))
                        return res_v
                    p_idxs = [int(eval_expr(x, env)) for x in e.indices]  # type: ignore[arg-type]
                    orig_idxs = [0] * rk
                    for k_a, ax in enumerate(perm):
                        orig_idxs[ax] = p_idxs[k_a]
                    flat = _flat_index(base_p.shape, dims, orig_idxs)
                    v = read_bufs[base_tn][flat]
                    if base_p.dtype == "u32":
                        return int(v) & 0xFFFFFFFF
                    return int(v) if base_p.dtype == "i32" else float(v)
            param = read_params[e.tensor]
            if e.indices[-1] is None:
                prefix_idxs = [int(eval_expr(x, env)) for x in e.indices[:-1]]  # type: ignore[arg-type]
                last_dim = int(param.shape[-1]) if param.shape[-1].isdigit() else dims[param.shape[-1]]
                base = _flat_index(param.shape, dims, prefix_idxs + [0]) if last_dim > 0 else 0
                arr = read_bufs[e.tensor]
                return [float(arr[base + d]) for d in range(last_dim)]
            idxs = [int(eval_expr(x, env)) for x in e.indices]  # type: ignore[arg-type]
            flat = _flat_index(param.shape, dims, idxs)
            v = read_bufs[e.tensor][flat]
            if param.dtype == "u32":
                return int(v) & 0xFFFFFFFF
            return int(v) if param.dtype in ("i32", "i8", "u8", "i4x2", "f4e2m1x2") else float(v)
        if isinstance(e, GatherExpr):
            param = read_params[e.tensor]
            idxs = [int(eval_expr(x, env)) for x in e.indices]
            flat = _flat_index(param.shape, dims, idxs)
            v = read_bufs[e.tensor][flat]
            if param.dtype == "u32":
                return int(v) & 0xFFFFFFFF
            return int(v) if param.dtype in ("i32", "i8", "u8", "i4x2", "f4e2m1x2") else float(v)
        if isinstance(e, RandExpr):
            sd = int(eval_expr(e.seed, env))
            st_id = int(eval_expr(e.stream, env))
            sp = int(eval_expr(e.step, env))
            if e.op == "rand_u01":
                return prng_u01(sd, st_id, sp)
            if e.op == "rand_norm":
                return _check_finite(prng_norm(sd, st_id, sp), "rand_norm")
            if e.op == "rand_idx":
                assert e.bound_dim is not None
                return prng_idx(sd, st_id, sp, resolve_bound(e.bound_dim, env))
            raise BeanCompileError(f"Unsupported RandExpr {e.op!r}")
        if isinstance(e, SafeIdxExpr):
            raw = int(eval_expr(e.expr, env))
            b = resolve_bound(e.bound_dim, env)
            if b <= 0:
                raise BeanNumericalDomainError("oob_index", f"{e.op} bound {b} <= 0")
            if e.op == "clamp_idx":
                return 0 if raw < 0 else (raw if raw < b else b - 1)
            if e.op == "wrap_idx":
                return raw % b
            raise BeanCompileError(f"Unsupported SafeIdxExpr {e.op!r}")
        if isinstance(e, PopOpExpr):
            arr = [float(x) for x in read_bufs[e.tensor]]
            if not arr:
                raise BeanNumericalDomainError("oob_index", f"{e.op} on empty tensor {e.tensor!r}")
            for x in arr:
                _check_finite(x, f"{e.op}({e.tensor})")
            if e.op == "argmin":
                best_i, best_v = 0, arr[0]
                for i_a in range(1, len(arr)):
                    if arr[i_a] < best_v:
                        best_v = arr[i_a]; best_i = i_a
                return best_i
            if e.op == "argmax":
                best_i, best_v = 0, arr[0]
                for i_a in range(1, len(arr)):
                    if arr[i_a] > best_v:
                        best_v = arr[i_a]; best_i = i_a
                return best_i
            if e.op == "reduce_min":
                return min(arr)
            if e.op == "reduce_max":
                return max(arr)
            if e.op == "reduce_sum":
                return _check_finite(sum(arr), f"reduce_sum({e.tensor})")
            if e.op == "reduce_mean":
                return _check_finite(sum(arr) / float(len(arr)), f"reduce_mean({e.tensor})")
            if e.op == "rank_of":
                assert e.arg is not None
                idx = int(eval_expr(e.arg, env))
                if idx < 0 or idx >= len(arr):
                    raise BeanNumericalDomainError("oob_index", f"rank_of idx={idx} OOB len={len(arr)}")
                v_i = arr[idx]
                rank = 0
                for j_a, v_j in enumerate(arr):
                    if v_j < v_i or (v_j == v_i and j_a < idx):
                        rank += 1
                return rank
            raise BeanCompileError(f"Unsupported PopOpExpr {e.op!r}")
        if isinstance(e, OracleCallExpr):
            vec = eval_expr(e.arg, env)
            if not isinstance(vec, list):
                raise BeanCompileError(f"Oracle {e.oracle} expected vector arg")
            for xv in vec:
                _check_finite(float(xv), f"oracle({e.oracle}) arg")
            if budget is not None and cnt["oracles"] >= budget.max_oracle_evals:
                raise BeanNumericalDomainError(
                    "oracle_budget_exceeded",
                    f"Oracle eval budget exceeded ({cnt['oracles']} >= {budget.max_oracle_evals})",
                )
            cnt["oracles"] += 1
            # Strictly read-only isolated copy passed to external objective
            ro_vec = tuple(float(x) for x in vec)
            res = float(oracle_fns[e.oracle](ro_vec))
            return _check_finite(res, f"oracle({e.oracle}) return")
        def _eval_scalar_unop(op_name: str, v: float) -> Any:
            if op_name == "isfinite":
                return math.isfinite(v)
            if op_name == "isnan":
                return math.isnan(v)
            if op_name == "isinf":
                return math.isinf(v)
            _check_finite(v, f"unary({op_name}) arg")
            if op_name == "i32":
                return int(v)
            if op_name == "u32":
                return int(v) & 0xFFFFFFFF
            if op_name == "popc":
                return bin(int(v) & 0xFFFFFFFF).count("1")
            if op_name == "bit_not":
                return _to_i32(~int(v))
            if op_name == "-":
                return -v
            if op_name == "exp":
                try:
                    res = math.exp(v)
                except OverflowError as exc:
                    raise BeanNumericalDomainError("exp_overflow", f"exp({v}) overflowed FP64") from exc
                return _check_finite(res, f"exp({v})", fault="exp_overflow")
            if op_name == "expm1":
                try:
                    res = math.expm1(v)
                except OverflowError as exc:
                    raise BeanNumericalDomainError("exp_overflow", f"expm1({v}) overflowed FP64") from exc
                return _check_finite(res, f"expm1({v})", fault="exp_overflow")
            if op_name == "log":
                if v <= 0.0:
                    raise BeanNumericalDomainError("log_domain", f"log({v}) outside domain (0, +inf)")
                return _check_finite(math.log(v), f"log({v})", fault="log_domain")
            if op_name == "log1p":
                if v <= -1.0:
                    raise BeanNumericalDomainError("log_domain", f"log1p({v}) outside domain (-1, +inf)")
                return _check_finite(math.log1p(v), f"log1p({v})", fault="log_domain")
            if op_name == "sqrt":
                if v < 0.0:
                    raise BeanNumericalDomainError("sqrt_domain", f"sqrt({v}) outside domain [0, +inf)")
                return _check_finite(math.sqrt(v), f"sqrt({v})", fault="sqrt_domain")
            if op_name == "rsqrt":
                if v <= 0.0:
                    raise BeanNumericalDomainError("rsqrt_domain", f"rsqrt({v}) outside domain (0, +inf)")
                return _check_finite(1.0 / math.sqrt(v), f"rsqrt({v})", fault="rsqrt_domain")
            if op_name == "tanh":
                return math.tanh(v)
            if op_name == "sigmoid":
                return _stable_sigmoid(v)
            if op_name == "softplus":
                return _check_finite(_stable_softplus(v), f"softplus({v})")
            if op_name == "logsigmoid":
                return _check_finite(_stable_logsigmoid(v), f"logsigmoid({v})")
            if op_name == "abs":
                return abs(v)
            if op_name == "erf":
                return math.erf(v)
            if op_name == "sin":
                return math.sin(v)
            if op_name == "cos":
                return math.cos(v)
            if op_name == "floor":
                return float(math.floor(v))
            if op_name == "ceil":
                return float(math.ceil(v))
            if op_name == "round":
                return _c_round(v)
            if op_name == "trunc":
                return float(math.trunc(v))
            if op_name == "f16":
                return quantize_f16(v)
            if op_name == "bf16":
                return quantize_bf16(v)
            if op_name == "f8e4m3":
                return quantize_f8e4m3(v)
            if op_name == "f8e5m2":
                return quantize_f8e5m2(v)
            if op_name == "f4e2m1":
                return quantize_f4e2m1(v)
            if op_name == "i8":
                return quantize_i8_int(v)
            if op_name == "u8":
                return quantize_u8_int(v)
            if op_name == "e8m0_scale":
                return e8m0_u8_to_f32(int(v))
            if op_name == "unpack_i4_lo":
                return unpack_i4_lo(int(v))
            if op_name == "unpack_i4_hi":
                return unpack_i4_hi(int(v))
            if op_name == "unpack_f4_lo":
                return unpack_f4_lo(int(v))
            if op_name == "unpack_f4_hi":
                return unpack_f4_hi(int(v))
            if op_name in ("f32", "lift_lse", "stop_grad"):
                return v
            raise BeanCompileError(f"Interpreter unsupported unary op {op_name!r}")

        def _eval_scalar_binop(op_name: str, l: Any, r: Any) -> Any:
            if op_name == "+":
                return _check_finite(float(l) + float(r), "binop(+)")
            if op_name == "-":
                return _check_finite(float(l) - float(r), "binop(-)")
            if op_name == "*":
                return _check_finite(float(l) * float(r), "binop(*)")
            if op_name == "/":
                rf = float(r)
                if rf == 0.0:
                    raise BeanNumericalDomainError("div_by_zero", f"division by zero ({l} / 0.0)")
                return _check_finite(float(l) / rf, "binop(/)")
            if op_name == "pow":
                lf, rf = float(l), float(r)
                _check_finite(lf, "pow lhs"); _check_finite(rf, "pow rhs")
                if lf < 0.0 and rf != int(rf):
                    raise BeanNumericalDomainError("pow_domain", f"pow({lf}, {rf}) negative base with non-int exp")
                if lf == 0.0 and rf < 0.0:
                    raise BeanNumericalDomainError("div_by_zero", f"pow(0, {rf}) division by zero")
                try:
                    return _check_finite(math.pow(lf, rf), f"pow({lf}, {rf})")
                except (OverflowError, ValueError) as exc:
                    raise BeanNumericalDomainError("pow_domain", f"pow({lf}, {rf}) failed: {exc}") from exc
            if op_name == "quant_i8":
                lf, sf = float(l), float(r)
                _check_finite(lf, "quant_i8 x"); _check_finite(sf, "quant_i8 scale")
                if sf <= 0.0:
                    raise BeanNumericalDomainError("div_by_zero", f"quant_i8 scale must be > 0, got {sf}")
                q = _c_round(lf / sf)
                q = -127.0 if q < -127.0 else (127.0 if q > 127.0 else q)
                return _check_finite(q * sf, "quant_i8")
            if op_name == "quant_f8e4m3":
                lf, sf = float(l), float(r)
                _check_finite(lf, "quant_f8e4m3 x"); _check_finite(sf, "quant_f8e4m3 scale")
                if sf <= 0.0:
                    raise BeanNumericalDomainError("div_by_zero", f"quant_f8e4m3 scale must be > 0, got {sf}")
                return quantize_f8e4m3(lf / sf)
            if op_name == "quant_f8e5m2":
                lf, sf = float(l), float(r)
                _check_finite(lf, "quant_f8e5m2 x"); _check_finite(sf, "quant_f8e5m2 scale")
                if sf <= 0.0:
                    raise BeanNumericalDomainError("div_by_zero", f"quant_f8e5m2 scale must be > 0, got {sf}")
                return quantize_f8e5m2(lf / sf)
            if op_name == "quant_f4e2m1":
                lf, sf = float(l), float(r)
                _check_finite(lf, "quant_f4e2m1 x"); _check_finite(sf, "quant_f4e2m1 scale")
                if sf <= 0.0:
                    raise BeanNumericalDomainError("div_by_zero", f"quant_f4e2m1 scale must be > 0, got {sf}")
                return quantize_f4e2m1(lf / sf)
            if op_name == "dequant":
                lf, sf = float(l), float(r)
                _check_finite(lf, "dequant x"); _check_finite(sf, "dequant scale")
                return _check_finite(lf * sf, "dequant")
            if op_name == "dequant_mxfp4":
                lf = _check_finite(float(l), "dequant_mxfp4 val")
                sf = e8m0_u8_to_f32(int(r))
                return _check_finite(lf * sf, "dequant_mxfp4")
            if op_name == "dequant_nvfp4":
                lf = _check_finite(float(l), "dequant_nvfp4 val")
                sf = quantize_f8e4m3(_check_finite(float(r), "dequant_nvfp4 scale"))
                return _check_finite(lf * sf, "dequant_nvfp4")
            if op_name == "pack_i4x2":
                lf, rf = float(l), float(r)
                _check_finite(lf, "pack_i4x2 lo"); _check_finite(rf, "pack_i4x2 hi")
                return pack_i4x2(lf, rf)
            if op_name == "pack_f4e2m1x2":
                lf, rf = float(l), float(r)
                if math.isnan(lf) or math.isnan(rf):
                    raise BeanNumericalDomainError("nonfinite_intermediate", "pack_f4e2m1x2 cannot encode NaN")
                return pack_f4e2m1x2(lf, rf)
            if op_name == "straight_through":
                return _check_finite(float(l), "straight_through")
            if op_name == "floordiv":
                li, ri = int(l), int(r)
                if ri == 0:
                    raise BeanNumericalDomainError("div_by_zero", f"integer floor division by zero ({l} floordiv 0)")
                if li == -2147483648 and ri == -1:
                    raise BeanNumericalDomainError("int32_overflow", "integer floor division INT_MIN // -1 overflow")
                return int(li // ri)
            if op_name == "mod":
                li, ri = int(l), int(r)
                if ri == 0:
                    raise BeanNumericalDomainError("div_by_zero", f"integer modulo by zero ({l} mod 0)")
                if li == -2147483648 and ri == -1:
                    raise BeanNumericalDomainError("int32_overflow", "integer modulo INT_MIN mod -1 overflow")
                return int(li % ri)
            if op_name == "bit_and":
                return _to_i32(int(l) & int(r))
            if op_name == "bit_or":
                return _to_i32(int(l) | int(r))
            if op_name == "bit_xor":
                return _to_i32(int(l) ^ int(r))
            if op_name == "shl":
                return _to_i32(int(l) << (int(r) & 31))
            if op_name == "shr":
                return _to_i32(_to_i32(int(l)) >> (int(r) & 31))
            if op_name == "max":
                lf, rf = float(l), float(r)
                _check_finite(lf, "max lhs"); _check_finite(rf, "max rhs")
                return lf if lf >= rf else rf
            if op_name == "min":
                lf, rf = float(l), float(r)
                _check_finite(lf, "min lhs"); _check_finite(rf, "min rhs")
                return lf if lf <= rf else rf
            if op_name == "==":
                return l == r
            if op_name == "!=":
                return l != r
            if op_name == "<":
                return l < r
            if op_name == "<=":
                return l <= r
            if op_name == ">":
                return l > r
            if op_name == ">=":
                return l >= r
            raise BeanCompileError(f"Interpreter unsupported binary op {op_name!r}")

        if isinstance(e, UnaryOp):
            if e.op == "!":
                return not bool(eval_expr(e.arg, env))
            if e.op == "lift_lse":
                raw = eval_expr(e.arg, env)
                return _ABSENT if raw is _ABSENT else _check_finite(float(raw), "lift_lse")
            raw = eval_expr(e.arg, env)
            if isinstance(raw, list):
                return [_eval_scalar_unop(e.op, float(x)) for x in raw]
            if e.op in ("u32", "popc") and isinstance(raw, int) and not isinstance(raw, bool):
                return (raw & 0xFFFFFFFF) if e.op == "u32" else bin(raw & 0xFFFFFFFF).count("1")
            return _eval_scalar_unop(e.op, float(raw))
        if isinstance(e, BitOpExpr):
            if e.op == "bfe":
                xv = int(eval_expr(e.args[0], env)) & 0xFFFFFFFF
                pv = int(eval_expr(e.args[1], env)) & 31
                wv = max(0, min(32, int(eval_expr(e.args[2], env))))
                if wv == 0:
                    return 0
                wmask = 0xFFFFFFFF if wv >= 32 else ((1 << wv) - 1)
                return (xv >> pv) & wmask
            if e.op == "bfi":
                dv = int(eval_expr(e.args[0], env)) & 0xFFFFFFFF
                sv = int(eval_expr(e.args[1], env)) & 0xFFFFFFFF
                pv = int(eval_expr(e.args[2], env)) & 31
                wv = max(0, min(32, int(eval_expr(e.args[3], env))))
                if wv == 0:
                    return dv
                wmask = 0xFFFFFFFF if wv >= 32 else ((1 << wv) - 1)
                fmask = (wmask << pv) & 0xFFFFFFFF
                return (dv & (~fmask & 0xFFFFFFFF)) | (((sv & wmask) << pv) & 0xFFFFFFFF)
            if e.op == "fshl":
                hi = int(eval_expr(e.args[0], env)) & 0xFFFFFFFF
                lo = int(eval_expr(e.args[1], env)) & 0xFFFFFFFF
                sh = int(eval_expr(e.args[2], env)) & 31
                return ((((hi << 32) | lo) << sh) >> 32) & 0xFFFFFFFF
            if e.op == "fshr":
                hi = int(eval_expr(e.args[0], env)) & 0xFFFFFFFF
                lo = int(eval_expr(e.args[1], env)) & 0xFFFFFFFF
                sh = int(eval_expr(e.args[2], env)) & 31
                return (((hi << 32) | lo) >> sh) & 0xFFFFFFFF
            if e.op == "warp_lut":
                val = eval_expr(e.args[0], env)
                lane = int(eval_expr(e.args[1], env)) & 31
                if isinstance(val, list) and val:
                    return val[lane % len(val)]
                return val
            raise BeanCompileError(f"Interpreter unsupported BitOpExpr {e.op!r}")
        if isinstance(e, ClampExpr):
            xv = eval_expr(e.expr, env)
            lv = float(eval_expr(e.lo, env))
            hv = float(eval_expr(e.hi, env))
            _check_finite(lv, "clamp lo"); _check_finite(hv, "clamp hi")
            if isinstance(xv, list):
                return [lv if float(x) < lv else (hv if float(x) > hv else float(x)) for x in xv]
            xf = float(xv)
            _check_finite(xf, "clamp x")
            return lv if xf < lv else (hv if xf > hv else xf)
        if isinstance(e, OuterExpr):
            u_v = eval_expr(e.lhs, env)
            v_v = eval_expr(e.rhs, env)
            return ("_mat", [float(x) for x in u_v], [float(x) for x in v_v])
        if isinstance(e, PermuteExpr):
            return ("_view", e.tensor, list(e.perm))
        if isinstance(e, SortExpr):
            vec = [float(x) for x in eval_expr(e.expr, env)]
            for x in vec:
                _check_finite(x, f"{e.op}")
            if e.op == "sort_asc":
                return [val for _, val in sorted(enumerate(vec), key=lambda p: (p[1], p[0]))]
            if e.op == "sort_desc":
                return [val for _, val in sorted(enumerate(vec), key=lambda p: (-p[1], p[0]))]
            if e.op == "argsort_asc":
                return [idx for idx, _ in sorted(enumerate(vec), key=lambda p: (p[1], p[0]))]
            if e.op == "argsort_desc":
                return [idx for idx, _ in sorted(enumerate(vec), key=lambda p: (-p[1], p[0]))]
            raise BeanCompileError(f"Unsupported SortExpr {e.op!r}")
        if isinstance(e, BinOp):
            if e.op == "&&":
                return bool(eval_expr(e.lhs, env)) and bool(eval_expr(e.rhs, env))
            if e.op == "||":
                return bool(eval_expr(e.lhs, env)) or bool(eval_expr(e.rhs, env))
            l = eval_expr(e.lhs, env)
            r = eval_expr(e.rhs, env)
            # Elementwise vector arithmetic & vector-scalar broadcasting
            if isinstance(l, list) or isinstance(r, list):
                if isinstance(l, list) and isinstance(r, list):
                    return [_eval_scalar_binop(e.op, a, b) for a, b in zip(l, r)]
                if isinstance(l, list):
                    return [_eval_scalar_binop(e.op, a, r) for a in l]
                return [_eval_scalar_binop(e.op, l, b) for b in r]
            return _eval_scalar_binop(e.op, l, r)
        if isinstance(e, MaskExpr):
            c = bool(eval_expr(e.cond, env))
            return eval_expr(e.true_val if c else e.false_val, env)
        if isinstance(e, LetExpr):
            lenv = dict(env)
            for st in e.stmts:
                check_step_budget()
                lenv[st.targets[0]] = eval_expr(st.rhs, lenv)
            return eval_expr(e.result, lenv)
        if isinstance(e, ContractSp24Expr):
            ci = tp.contracts[e.node_id]
            k_dense = int(ci.k_dim) if ci.k_dim.isdigit() else dims[ci.k_dim]
            k_half = int(ci.sp24_k_half_dim) if (ci.sp24_k_half_dim and ci.sp24_k_half_dim.isdigit()) else dims[ci.sp24_k_half_dim]
            k_meta = int(ci.sp24_k_meta_dim) if (ci.sp24_k_meta_dim and ci.sp24_k_meta_dim.isdigit()) else dims[ci.sp24_k_meta_dim]
            n_groups = min(k_dense // 4, k_half // 2, k_meta * 8)
            anz_pref = [int(eval_expr(ix, env)) for ix in ci.lhs_prefix_exprs]
            am_pref = [int(eval_expr(ix, env)) for ix in ci.sp24_meta_prefix_exprs]
            b_pref = [int(eval_expr(ix, env)) for ix in ci.rhs_prefix_exprs]
            anz_p = read_params[ci.lhs_tensor]
            am_p = read_params[ci.sp24_meta_tensor]
            b_p = read_params[ci.rhs_tensor]
            ka_nz = ci.lhs_k_axis_resolved
            ka_m = ci.sp24_meta_k_axis
            ka_b = ci.rhs_k_axis_resolved
            off_nz = _flat_index(anz_p.shape, dims, anz_pref[:ka_nz] + [0] + anz_pref[ka_nz:]) if k_half > 0 else 0
            off_m = _flat_index(am_p.shape, dims, am_pref[:ka_m] + [0] + am_pref[ka_m:]) if k_meta > 0 else 0
            off_b = _flat_index(b_p.shape, dims, b_pref[:ka_b] + [0] + b_pref[ka_b:]) if k_dense > 0 else 0
            st_nz = _axis_stride(anz_p.shape, dims, ka_nz)
            st_m = _axis_stride(am_p.shape, dims, ka_m)
            st_b = _axis_stride(b_p.shape, dims, ka_b)
            arr_nz = read_bufs[ci.lhs_tensor]
            arr_m = read_bufs[ci.sp24_meta_tensor]
            arr_b = read_bufs[ci.rhs_tensor]
            if anz_p.dtype == "i8":
                acc_i = 0
                for g in range(n_groups):
                    w = int(arr_m[off_m + (g >> 3) * st_m]) & 0xFFFFFFFF
                    sh = (g & 7) << 2
                    i0 = (w >> sh) & 3
                    i1 = (w >> (sh + 2)) & 3
                    k0 = (g << 2) + i0
                    k1 = (g << 2) + i1
                    acc_i += int(arr_nz[off_nz + (2 * g) * st_nz]) * int(arr_b[off_b + k0 * st_b])
                    acc_i += int(arr_nz[off_nz + (2 * g + 1) * st_nz]) * int(arr_b[off_b + k1 * st_b])
                return float(acc_i)
            acc = 0.0
            for g in range(n_groups):
                w = int(arr_m[off_m + (g >> 3) * st_m]) & 0xFFFFFFFF
                sh = (g & 7) << 2
                i0 = (w >> sh) & 3
                i1 = (w >> (sh + 2)) & 3
                k0 = (g << 2) + i0
                k1 = (g << 2) + i1
                acc += float(arr_nz[off_nz + (2 * g) * st_nz]) * float(arr_b[off_b + k0 * st_b])
                acc += float(arr_nz[off_nz + (2 * g + 1) * st_nz]) * float(arr_b[off_b + k1 * st_b])
            return _check_finite(acc, f"contract_sp24({ci.lhs_tensor}, {ci.sp24_meta_tensor}, {ci.rhs_tensor})")
        if isinstance(e, ContractExpr):
            ci = tp.contracts[e.node_id]
            k_len = int(ci.k_dim) if ci.k_dim.isdigit() else dims[ci.k_dim]

            def _apply_cast_view(v: float, cdt: Optional[str]) -> float:
                if cdt is None:
                    return v
                if cdt == "f8e4m3":
                    return quantize_f8e4m3(v)
                if cdt == "f8e5m2":
                    return quantize_f8e5m2(v)
                if cdt == "i8":
                    return float(quantize_i8_int(v))
                if cdt == "bf16":
                    return quantize_bf16(v)
                if cdt == "f16":
                    return quantize_f16(v)
                return v

            def _eval_slice_at_k(sl_e: Expr, k_pos: int) -> float:
                """Evaluate an explicit slice / linear K-fold / cast / block_scale operand at logical position `k_pos`."""
                if isinstance(sl_e, MaskExpr) and isinstance(sl_e.false_val, AbsentExpr):
                    return _eval_slice_at_k(sl_e.true_val, k_pos)
                if isinstance(sl_e, BlockScaleExpr):
                    inner_v = _eval_slice_at_k(sl_e.expr, k_pos)
                    assert isinstance(sl_e.scale, IndexExpr)
                    sc_p = read_params[sl_e.scale.tensor]
                    sc_arr = read_bufs[sl_e.scale.tensor]
                    sc_k_ax = sl_e.scale.slice_axes[0]
                    sc_k_dim = int(sc_p.shape[sc_k_ax]) if sc_p.shape[sc_k_ax].isdigit() else dims[sc_p.shape[sc_k_ax]]
                    blk_idx = min(max(0, k_pos // sl_e.block_size), max(0, sc_k_dim - 1))
                    sc_idxs = [
                        blk_idx if ax == sc_k_ax else int(eval_expr(ix, env))
                        for ax, ix in enumerate(sl_e.scale.indices)
                    ]
                    sc_v = float(sc_arr[_flat_index(sc_p.shape, dims, sc_idxs)])
                    return inner_v * sc_v
                if isinstance(sl_e, ClampExpr):
                    xv = _eval_slice_at_k(sl_e.expr, k_pos)
                    lov = float(eval_expr(sl_e.lo, env))
                    hiv = float(eval_expr(sl_e.hi, env))
                    return min(max(xv, lov), hiv)
                if isinstance(sl_e, UnaryOp) and sl_e.op in ("f8e4m3", "f8e5m2", "i8", "bf16", "f16"):
                    return _apply_cast_view(_eval_slice_at_k(sl_e.arg, k_pos), sl_e.op)
                if isinstance(sl_e, BinOp) and sl_e.op in ("+", "-", "*"):
                    def _has_sl(x: Expr) -> bool:
                        if isinstance(x, IndexExpr):
                            return x.is_slice
                        if isinstance(x, UnaryOp):
                            return _has_sl(x.arg)
                        if isinstance(x, ClampExpr):
                            return _has_sl(x.expr)
                        if isinstance(x, BinOp):
                            return _has_sl(x.lhs) or _has_sl(x.rhs)
                        if isinstance(x, BlockScaleExpr):
                            return _has_sl(x.expr)
                        return False
                    lv = _eval_slice_at_k(sl_e.lhs, k_pos) if _has_sl(sl_e.lhs) else float(eval_expr(sl_e.lhs, env))
                    rv = _eval_slice_at_k(sl_e.rhs, k_pos) if _has_sl(sl_e.rhs) else float(eval_expr(sl_e.rhs, env))
                    return _eval_scalar_binop(sl_e.op, lv, rv)
                if isinstance(sl_e, IndexExpr) and sl_e.is_slice:
                    t_nm = sl_e.tensor
                    # Handle permute views transparently
                    if t_nm in env and isinstance(env[t_nm], tuple) and len(env[t_nm]) == 3 and env[t_nm][0] == "__view__":
                        _, base_tn, perm = env[t_nm]
                        p_p = read_params[base_tn]
                        p_arr = read_bufs[base_tn]
                        s_ax = sl_e.slice_axes[0]
                        orig_k_ax = perm[s_ax]
                        leaf_k_dim = int(p_p.shape[orig_k_ax]) if p_p.shape[orig_k_ax].isdigit() else dims[p_p.shape[orig_k_ax]]
                        k_ix = sl_e.indices[s_ax]
                        eff_k = k_pos
                        hi_bound = leaf_k_dim
                        if isinstance(k_ix, SliceRange):
                            lo_v = max(0, int(eval_expr(k_ix.start, env))) if k_ix.start is not None else 0
                            hi_bound = min(leaf_k_dim, int(eval_expr(k_ix.stop, env))) if k_ix.stop is not None else leaf_k_dim
                            st_v = max(1, int(eval_expr(k_ix.step, env))) if k_ix.step is not None else 1
                            eff_k = lo_v + k_pos * st_v
                        elif isinstance(k_ix, SafeIdxExpr) and k_ix.op == "clamp_idx" and isinstance(k_ix.expr, IndexExpr):
                            kg_arr = read_bufs[k_ix.expr.tensor]
                            kg_bnd = int(k_ix.bound_dim) if k_ix.bound_dim.isdigit() else dims[k_ix.bound_dim]
                            if k_pos < 0 or k_pos >= len(kg_arr) or kg_bnd <= 0:
                                return 0.0
                            eff_k = max(0, min(kg_bnd - 1, int(kg_arr[k_pos])))
                        if eff_k < 0 or eff_k >= hi_bound or eff_k >= leaf_k_dim:
                            return 0.0
                        view_idxs = [eff_k if ax == s_ax else int(eval_expr(ix, env)) for ax, ix in enumerate(sl_e.indices)]
                        orig_idxs = [0] * len(perm)
                        for p_ax, v_i in enumerate(view_idxs):
                            orig_idxs[perm[p_ax]] = v_i
                        return float(p_arr[_flat_index(p_p.shape, dims, orig_idxs)])
                    p_p = read_params[t_nm]
                    p_arr = read_bufs[t_nm]
                    s_ax = sl_e.slice_axes[0]
                    leaf_k_dim = int(p_p.shape[s_ax]) if p_p.shape[s_ax].isdigit() else dims[p_p.shape[s_ax]]
                    k_ix = sl_e.indices[s_ax]
                    eff_k = k_pos
                    hi_bound = leaf_k_dim
                    if isinstance(k_ix, SliceRange):
                        lo_v = max(0, int(eval_expr(k_ix.start, env))) if k_ix.start is not None else 0
                        hi_bound = min(leaf_k_dim, int(eval_expr(k_ix.stop, env))) if k_ix.stop is not None else leaf_k_dim
                        st_v = max(1, int(eval_expr(k_ix.step, env))) if k_ix.step is not None else 1
                        eff_k = lo_v + k_pos * st_v
                    elif isinstance(k_ix, SafeIdxExpr) and k_ix.op == "clamp_idx" and isinstance(k_ix.expr, IndexExpr):
                        kg_arr = read_bufs[k_ix.expr.tensor]
                        kg_bnd = int(k_ix.bound_dim) if k_ix.bound_dim.isdigit() else dims[k_ix.bound_dim]
                        if k_pos < 0 or k_pos >= len(kg_arr) or kg_bnd <= 0:
                            return 0.0
                        eff_k = max(0, min(kg_bnd - 1, int(kg_arr[k_pos])))
                    if eff_k < 0 or eff_k >= hi_bound or eff_k >= leaf_k_dim:
                        return 0.0
                    full_idxs = [eff_k if ax == s_ax else int(eval_expr(ix, env)) for ax, ix in enumerate(sl_e.indices)]
                    return float(p_arr[_flat_index(p_p.shape, dims, full_idxs)])
                return float(eval_expr(sl_e, env))

            def _eval_k_mask_at_k(cond_e: Expr, k_pos: int) -> bool:
                """Evaluate `mask(k_pred, ..., absent)` predicate at logical contraction index `k_pos`."""
                def _ev(x: Expr) -> Any:
                    if isinstance(x, IndexExpr) and x.is_slice:
                        mp = read_params[x.tensor]
                        marr = read_bufs[x.tensor]
                        s_ax = x.slice_axes[0]
                        mk_len = int(mp.shape[s_ax]) if mp.shape[s_ax].isdigit() else dims[mp.shape[s_ax]]
                        # Support both element-level KMask[K] and block-level KBlockMask[K // blk_k]
                        if mk_len > 0 and mk_len < k_len and (k_len % mk_len == 0):
                            blk_k = k_len // mk_len
                            eff_mk = min(mk_len - 1, max(0, k_pos // blk_k))
                        else:
                            eff_mk = min(mk_len - 1, max(0, k_pos))
                        idxs = [eff_mk if ax == s_ax else int(eval_expr(ix, env)) for ax, ix in enumerate(x.indices)]
                        return marr[_flat_index(mp.shape, dims, idxs)]
                    if isinstance(x, BinOp):
                        return _eval_scalar_binop(x.op, _ev(x.lhs), _ev(x.rhs))
                    if isinstance(x, UnaryOp):
                        return _eval_scalar_unop(x.op, _ev(x.arg))
                    return eval_expr(x, env)
                return bool(_ev(cond_e))

            if not ci.has_operand_view and not ci.has_sub_k and not ci.has_k_gather:
                # Fast path for standard dense contractions (exact existing code)
                lhs_pref = [int(eval_expr(ix, env)) for ix in ci.lhs_prefix_exprs]
                rhs_pref = [int(eval_expr(ix, env)) for ix in ci.rhs_prefix_exprs]
                lhs_p = read_params[ci.lhs_tensor]
                rhs_p = read_params[ci.rhs_tensor]
                k_ax_a = ci.lhs_k_axis_resolved
                k_ax_b = ci.rhs_k_axis_resolved
                lhs_base_idxs = lhs_pref[:k_ax_a] + [0] + lhs_pref[k_ax_a:]
                rhs_base_idxs = rhs_pref[:k_ax_b] + [0] + rhs_pref[k_ax_b:]
                off_a = _flat_index(lhs_p.shape, dims, lhs_base_idxs) if k_len > 0 else 0
                off_b = _flat_index(rhs_p.shape, dims, rhs_base_idxs) if k_len > 0 else 0
                stride_a = _axis_stride(lhs_p.shape, dims, k_ax_a)
                stride_b = _axis_stride(rhs_p.shape, dims, k_ax_b)
                arr_a = read_bufs[ci.lhs_tensor]
                arr_b = read_bufs[ci.rhs_tensor]
                acc = 0.0
                for k in range(k_len):
                    acc += float(arr_a[off_a + k * stride_a]) * float(arr_b[off_b + k * stride_b])
                return _check_finite(acc, f"contract({ci.lhs_tensor}, {ci.rhs_tensor})")

            # General v0.5.2 path: SliceRange (`lo..hi:stride`), k_gather, operand views, and K-mask
            # Intersect step counts across ALL leaf SliceRange slices in LHS & RHS so mismatched strides
            # (`0..K:1` vs `0..K:2`), odd-K linear K-folds (`0..K:2 + 1..K:2`), and negative starts never read OOB.
            all_sr = list(ci.all_slice_ranges)
            if not all_sr:
                if ci.lhs_slice_range is not None:
                    all_sr.append((ci.lhs_slice_range, ci.k_dim))
                if ci.rhs_slice_range is not None:
                    all_sr.append((ci.rhs_slice_range, ci.k_dim))
            n_steps = k_len
            for sr_i, sr_kdim in all_sr:
                dk_i = int(sr_kdim) if sr_kdim.isdigit() else dims[sr_kdim]
                lo_v = max(0, int(eval_expr(sr_i.start, env))) if sr_i.start is not None else 0
                hi_v = min(dk_i, int(eval_expr(sr_i.stop, env))) if sr_i.stop is not None else dk_i
                step_v = max(1, int(eval_expr(sr_i.step, env))) if sr_i.step is not None else 1
                st_i = max(0, (hi_v - lo_v + step_v - 1) // step_v) if hi_v > lo_v else 0
                n_steps = min(n_steps, st_i)
            acc = 0.0
            for k_pos in range(n_steps):
                if ci.k_mask_pred is not None and not _eval_k_mask_at_k(ci.k_mask_pred, k_pos):
                    continue
                av = _eval_slice_at_k(e.lhs, k_pos)
                bv = _eval_slice_at_k(e.rhs, k_pos)
                acc += float(av) * float(bv)
            return _check_finite(acc, f"contract({ci.lhs_tensor}, {ci.rhs_tensor})")
        if isinstance(e, TupleExpr):
            return [eval_expr(el, env) for el in e.elems]
        if isinstance(e, (TileFoldExpr, ScanFoldExpr)):
            is_scan = isinstance(e, ScanFoldExpr)
            minfo = tp.monoids[e.node_id]
            bound = dims[e.bound]
            st = _monoid_init(minfo, dims)
            fenv = dict(env)
            trajs: List[List[Any]] = [[0.0] * bound for _ in range(minfo.state_arity)]
            iter_range = range(bound - 1, -1, -1) if (is_scan and e.reverse) else range(bound)
            for it in iter_range:
                fenv[e.var] = it
                if is_scan and e.reset_cond is not None and bool(eval_expr(e.reset_cond, fenv)):
                    st = _monoid_init(minfo, dims)
                if is_scan and not e.inclusive:
                    unp_pre = _monoid_unpack(minfo, st, dims)
                    for k_u, uv in enumerate(unp_pre):
                        trajs[k_u][it] = uv
                for bst in e.body_stmts:
                    exec_stmt(bst, fenv)
                rv = eval_expr(e.result, fenv)
                if rv is _ABSENT:
                    vals: Any = _ABSENT
                elif minfo.input_arity == 1:
                    vals = [rv]
                else:
                    vals = list(rv)
                st = _monoid_step(minfo, st, vals, idx=it)
                if is_scan and e.inclusive:
                    unp_step = _monoid_unpack(minfo, st, dims)
                    for k_u, uv in enumerate(unp_step):
                        trajs[k_u][it] = uv
            if is_scan:
                for tr in trajs:
                    for uv in tr:
                        if not isinstance(uv, int):
                            _check_finite(uv, f"tile_scan({minfo.name}) unpack")
                return trajs
            unpacked = _monoid_unpack(minfo, st, dims)
            for u in unpacked:
                if isinstance(u, list):
                    for uv in u:
                        if not isinstance(uv, int):
                            _check_finite(uv, f"tile_fold({minfo.name}) vec unpack")
                elif not isinstance(u, int):
                    _check_finite(u, f"tile_fold({minfo.name}) unpack")
            return unpacked
        raise BeanCompileError(f"Interpreter unsupported expr {type(e).__name__}")

    def eval_expr_warp(e: Expr, lane_envs: List[Dict[str, Any]], lane_active: List[bool]) -> List[Any]:
        wlen = len(lane_envs)
        if not _expr_has_warp_lut(e):
            return [eval_expr(e, lane_envs[l]) if lane_active[l] else None for l in range(wlen)]
        if isinstance(e, BitOpExpr) and e.op == "warp_lut":
            vals = eval_expr_warp(e.args[0], lane_envs, lane_active)
            lanes = eval_expr_warp(e.args[1], lane_envs, lane_active)
            out_w: List[Any] = [None] * wlen
            for l in range(wlen):
                if not lane_active[l]:
                    continue
                src = int(lanes[l]) & 31
                if src < wlen and lane_active[src]:
                    out_w[l] = vals[src]
                else:
                    out_w[l] = vals[l]
            return out_w
        if isinstance(e, MaskExpr):
            conds = eval_expr_warp(e.cond, lane_envs, lane_active)
            t_act = [lane_active[l] and bool(conds[l]) for l in range(wlen)]
            f_act = [lane_active[l] and not bool(conds[l]) for l in range(wlen)]
            tvs = eval_expr_warp(e.true_val, lane_envs, t_act) if any(t_act) else [None] * wlen
            fvs = eval_expr_warp(e.false_val, lane_envs, f_act) if any(f_act) else [None] * wlen
            return [tvs[l] if t_act[l] else (fvs[l] if f_act[l] else None) for l in range(wlen)]
        if isinstance(e, BinOp) and e.op in ("&&", "||"):
            lvals = eval_expr_warp(e.lhs, lane_envs, lane_active)
            if e.op == "&&":
                r_act = [lane_active[l] and bool(lvals[l]) for l in range(wlen)]
                rvals = eval_expr_warp(e.rhs, lane_envs, r_act) if any(r_act) else [None] * wlen
                return [(bool(lvals[l]) and bool(rvals[l])) if lane_active[l] else None for l in range(wlen)]
            r_act = [lane_active[l] and not bool(lvals[l]) for l in range(wlen)]
            rvals = eval_expr_warp(e.rhs, lane_envs, r_act) if any(r_act) else [None] * wlen
            return [(bool(lvals[l]) or bool(rvals[l])) if lane_active[l] else None for l in range(wlen)]
        if isinstance(e, LetExpr):
            sub_envs = [dict(le) for le in lane_envs]
            exec_stmts_warp(e.stmts, sub_envs, lane_active)
            return eval_expr_warp(e.result, sub_envs, lane_active)
        if isinstance(e, TupleExpr):
            elem_lists = [eval_expr_warp(el, lane_envs, lane_active) for el in e.elems]
            return [[el[l] for el in elem_lists] if lane_active[l] else None for l in range(wlen)]

        # Generic shallow-shell evaluation preserving exact scalar/domain semantics for every operator!
        child_vals: List[Tuple[str, List[Any]]] = []

        def _cap(sub_e: Expr) -> Expr:
            if not _expr_has_warp_lut(sub_e):
                return sub_e
            nm = f"__wl_tmp_{len(child_vals)}"
            child_vals.append((nm, eval_expr_warp(sub_e, lane_envs, lane_active)))
            return VarRef(nm)

        if isinstance(e, UnaryOp):
            shell: Expr = UnaryOp(e.op, _cap(e.arg))
        elif isinstance(e, BinOp):
            shell = BinOp(e.op, _cap(e.lhs), _cap(e.rhs))
        elif isinstance(e, BitOpExpr):
            shell = BitOpExpr(e.op, [_cap(a) for a in e.args])
        elif isinstance(e, ClampExpr):
            shell = ClampExpr(_cap(e.expr), _cap(e.lo), _cap(e.hi))
        elif isinstance(e, IndexExpr):
            shell = IndexExpr(e.tensor, [None if ix is None else _cap(ix) for ix in e.indices], e.transposed)
        elif isinstance(e, GatherExpr):
            shell = GatherExpr(e.tensor, [_cap(ix) for ix in e.indices])
        elif isinstance(e, SafeIdxExpr):
            shell = SafeIdxExpr(e.op, _cap(e.expr), e.bound_dim)
        elif isinstance(e, RandExpr):
            shell = RandExpr(e.op, _cap(e.seed), _cap(e.stream), _cap(e.step), e.bound_dim)
        elif isinstance(e, PopOpExpr):
            shell = PopOpExpr(e.op, e.tensor, None if e.arg is None else _cap(e.arg))
        elif isinstance(e, SortExpr):
            shell = SortExpr(e.op, _cap(e.expr))
        elif isinstance(e, OracleCallExpr):
            shell = OracleCallExpr(e.oracle, _cap(e.arg))
        else:
            return [eval_expr(e, lane_envs[l]) if lane_active[l] else None for l in range(wlen)]

        res_w: List[Any] = [None] * wlen
        for l in range(wlen):
            if not lane_active[l]:
                continue
            tmp_env = dict(lane_envs[l])
            for nm, cvals in child_vals:
                tmp_env[nm] = cvals[l]
            res_w[l] = eval_expr(shell, tmp_env)
        return res_w

    def exec_stmts_warp(stmts_w: List[Stmt], lane_envs: List[Dict[str, Any]], lane_active: List[bool]) -> None:
        wlen = len(lane_envs)
        for st in stmts_w:
            if not any(lane_active):
                return
            check_step_budget()
            if isinstance(st, LetStmt):
                vals = eval_expr_warp(st.rhs, lane_envs, lane_active)
                for l in range(wlen):
                    if not lane_active[l]:
                        continue
                    v = vals[l]
                    if len(st.targets) == 1:
                        if isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                            lane_envs[l][st.targets[0]] = v[0]
                        else:
                            lane_envs[l][st.targets[0]] = v
                    else:
                        for tgt, tv in zip(st.targets, v):
                            lane_envs[l][tgt] = tv
            elif isinstance(st, StoreStmt):
                idx_lists = [eval_expr_warp(ix, lane_envs, lane_active) for ix in st.indices]
                rhs_vals = eval_expr_warp(st.rhs, lane_envs, lane_active)
                for l in range(wlen):
                    if not lane_active[l]:
                        continue
                    tmp_env = dict(lane_envs[l])
                    idx_refs: List[Expr] = []
                    for k_i, il in enumerate(idx_lists):
                        nm = f"__wl_sidx_{k_i}"
                        tmp_env[nm] = il[l]
                        idx_refs.append(VarRef(nm))
                    tmp_env["__wl_srhs"] = rhs_vals[l]
                    exec_stmt(StoreStmt(st.node_id, st.target, idx_refs, VarRef("__wl_srhs"), st.is_atomic), tmp_env)
            elif isinstance(st, IfStmt):
                conds = eval_expr_warp(st.cond, lane_envs, lane_active)
                t_act = [lane_active[l] and bool(conds[l]) for l in range(wlen)]
                f_act = [lane_active[l] and not bool(conds[l]) for l in range(wlen)]
                if any(t_act):
                    t_envs = [dict(le) for le in lane_envs]
                    exec_stmts_warp(st.then_body, t_envs, t_act)
                if any(f_act):
                    f_envs = [dict(le) for le in lane_envs]
                    exec_stmts_warp(st.else_body, f_envs, f_act)
            elif isinstance(st, ForStmt):
                first_l = next(l for l in range(wlen) if lane_active[l])
                bound = resolve_bound(st.bound, lane_envs[first_l])
                if bound < 0:
                    raise BeanNumericalDomainError("oob_index", f"Negative for bound {bound}")
                fenvs = [dict(le) for le in lane_envs]
                for it in range(bound):
                    check_step_budget()
                    for l in range(wlen):
                        if lane_active[l]:
                            fenvs[l][st.var] = it
                    exec_stmts_warp(st.body, fenvs, lane_active)
            elif isinstance(st, WhileTileStmt):
                if st.carry_inits:
                    init_lists = [(cn, eval_expr_warp(ce, lane_envs, lane_active)) for cn, ce in st.carry_inits]
                    for l in range(wlen):
                        if lane_active[l]:
                            for cn, ivals in init_lists:
                                lane_envs[l][cn] = ivals[l]
                wt_act = list(lane_active)
                for it_val in range(st.max_iters):
                    if not any(wt_act):
                        break
                    check_step_budget()
                    wenvs = [dict(le) for le in lane_envs]
                    if st.iter_var is not None:
                        for l in range(wlen):
                            if wt_act[l]:
                                wenvs[l][st.iter_var] = it_val
                    conds = eval_expr_warp(st.cond, wenvs, wt_act)
                    wt_act = [wt_act[l] and bool(conds[l]) for l in range(wlen)]
                    if not any(wt_act):
                        break
                    exec_stmts_warp(st.body, wenvs, wt_act)
                    if st.carry_updates:
                        upd_lists = [(cn, eval_expr_warp(ue, wenvs, wt_act)) for cn, ue in st.carry_updates]
                        for l in range(wlen):
                            if wt_act[l]:
                                for cn, uvals in upd_lists:
                                    lane_envs[l][cn] = uvals[l]
            elif isinstance(st, ParStmt):
                for l in range(wlen):
                    if lane_active[l]:
                        exec_stmt(st, lane_envs[l])
            else:
                raise BeanCompileError(f"Interpreter warp-mode unsupported stmt {type(st).__name__}")

    def exec_stmt(st: Stmt, env: Dict[str, Any]) -> None:
        check_step_budget()
        if isinstance(st, ParStmt):
            bound = resolve_bound(st.bound, env)
            if _stmts_has_warp_lut(st.body) and not _has_nested_par_with_warp_lut(st.body):
                for wb in range(0, bound, 32):
                    wlen = min(32, bound - wb)
                    lane_envs = []
                    for l in range(wlen):
                        check_step_budget()
                        le = dict(env)
                        le[st.var] = wb + l
                        lane_envs.append(le)
                    exec_stmts_warp(st.body, lane_envs, [True] * wlen)
                return
            penv = dict(env)
            for it in range(bound):
                check_step_budget()
                penv[st.var] = it
                for sub in st.body:
                    exec_stmt(sub, penv)
            return
        if isinstance(st, ForStmt):
            bound = resolve_bound(st.bound, env)
            if bound < 0:
                raise BeanNumericalDomainError("oob_index", f"Negative for bound {bound}")
            fenv = dict(env)
            for it in range(bound):
                check_step_budget()
                fenv[st.var] = it
                for sub in st.body:
                    exec_stmt(sub, fenv)
            return
        if isinstance(st, IfStmt):
            branch = st.then_body if bool(eval_expr(st.cond, env)) else st.else_body
            benv = dict(env)
            for sub in branch:
                exec_stmt(sub, benv)
            return
        if isinstance(st, WhileTileStmt):
            if st.carry_inits:
                init_vals = [(cn, eval_expr(ce, env)) for cn, ce in st.carry_inits]
                for cn, cv in init_vals:
                    env[cn] = cv
            for it_val in range(st.max_iters):
                check_step_budget()
                wenv = dict(env)
                if st.iter_var is not None:
                    wenv[st.iter_var] = it_val
                if not bool(eval_expr(st.cond, wenv)):
                    break
                for sub in st.body:
                    exec_stmt(sub, wenv)
                if st.carry_updates:
                    next_vals = [(cn, eval_expr(ue, wenv)) for cn, ue in st.carry_updates]
                    for cn, nv in next_vals:
                        env[cn] = nv
            return
        if isinstance(st, LetStmt):
            val = eval_expr(st.rhs, env)
            if len(st.targets) == 1:
                if isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                    env[st.targets[0]] = val[0]
                else:
                    env[st.targets[0]] = val
            else:
                for tgt, v in zip(st.targets, val):
                    env[tgt] = v
            return
        if isinstance(st, StoreStmt):
            param = write_params[st.target]
            idxs = [int(eval_expr(x, env)) for x in st.indices]
            flat = _flat_index(param.shape, dims, idxs)
            if param.dtype in ("i32", "u32", "i8", "u8", "i4x2", "f4e2m1x2"):
                raw_v = eval_expr(st.rhs, env)
                if param.dtype == "u32":
                    uval = int(raw_v) & 0xFFFFFFFF
                    if st.is_atomic:
                        write_bufs[st.target][flat] = (int(write_bufs[st.target][flat]) + uval) & 0xFFFFFFFF
                    else:
                        write_bufs[st.target][flat] = uval
                elif param.dtype == "i32":
                    ival = int(raw_v)
                    if st.is_atomic:
                        write_bufs[st.target][flat] = int(write_bufs[st.target][flat]) + ival
                    else:
                        write_bufs[st.target][flat] = ival
                elif param.dtype == "i8":
                    write_bufs[st.target][flat] = quantize_i8_int(float(raw_v))
                elif param.dtype == "u8":
                    write_bufs[st.target][flat] = quantize_u8_int(float(raw_v))
                else:  # i4x2 / f4e2m1x2 packed byte
                    write_bufs[st.target][flat] = int(raw_v) & 0xFF
                return
            val = float(eval_expr(st.rhs, env))
            _check_finite(val, f"store({st.target})", fault="nonfinite_output")
            if st.is_atomic:
                nv = _check_finite(
                    float(write_bufs[st.target][flat]) + val, f"atomic_store({st.target})", fault="nonfinite_output"
                )
            else:
                nv = val
            if param.dtype == "f16":
                nv = quantize_f16(nv)
            elif param.dtype == "bf16":
                nv = quantize_bf16(nv)
            elif param.dtype == "f8e4m3":
                nv = quantize_f8e4m3(nv)
            elif param.dtype == "f8e5m2":
                nv = quantize_f8e5m2(nv)
            write_bufs[st.target][flat] = nv
            return
        raise BeanCompileError(f"Interpreter unsupported stmt {type(st).__name__}")

    root_env = dict(base_env)
    for st in prog.body:
        exec_stmt(st, root_env)

    if budget is not None and (time.perf_counter() - t_start) * 1000.0 > budget.max_wall_ms:
        raise BeanNumericalDomainError(
            "wall_budget_exceeded", f"Wall time exceeded {budget.max_wall_ms} ms"
        )

    return outputs, state_bufs


def interpret_bean_safe(
    tp: TypedProgram,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
    states: Optional[Dict[str, List[Any]]] = None,
    oracles: Optional[Dict[str, Callable[[Tuple[float, ...]], float]]] = None,
    budget: Optional[ResourceBudget] = None,
) -> EvalOutcome:
    """Total FP64 interpreter: NEVER raises arithmetic/budget exceptions on numerical or resource faults.

    Raises `ValueError` immediately if any explicit runtime `assume` dimension contract is violated.
    """
    _check_runtime_assumptions(tp, dims)
    counters = {"steps": 0, "oracles": 0}
    try:
        outs, final_states = _interpret_core(tp, inputs, dims, states=states, oracles=oracles, budget=budget, counters=counters)
    except BeanNumericalDomainError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault=err.fault,
            detail=err.detail,
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty(err.fault),
            steps_used=counters["steps"],
            oracle_evals_used=counters["oracles"],
        )
    except ZeroDivisionError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="div_by_zero",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("div_by_zero"),
            steps_used=counters["steps"],
            oracle_evals_used=counters["oracles"],
        )
    except ValueError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="log_domain",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("log_domain"),
            steps_used=counters["steps"],
            oracle_evals_used=counters["oracles"],
        )
    except OverflowError as err:
        return EvalOutcome(
            ok=False,
            outputs={},
            domain_fault="exp_overflow",
            detail=str(err),
            nonfinite_count=1,
            fitness_penalty=domain_fault_penalty("exp_overflow"),
            steps_used=counters["steps"],
            oracle_evals_used=counters["oracles"],
        )
    return EvalOutcome(
        ok=True,
        outputs=outs,
        domain_fault=None,
        detail="",
        nonfinite_count=0,
        fitness_penalty=0.0,
        steps_used=counters["steps"],
        oracle_evals_used=counters["oracles"],
        final_states=final_states,
    )


def interpret_bean(
    tp: TypedProgram,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
) -> Dict[str, List[float]]:
    """Execute ANY TypedProgram in pure IEEE FP64 directly from its AST.

    Raises `BeanNumericalDomainError` on domain/non-finite faults; for total
    evolutionary evaluation, call `interpret_bean_safe()`.
    """
    outcome = interpret_bean_safe(tp, inputs, dims)
    if not outcome.ok:
        raise BeanNumericalDomainError(outcome.domain_fault or "domain_fault", outcome.detail)
    return outcome.outputs
