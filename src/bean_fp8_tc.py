"""Bean v0.4 FP8 Tensor Core Optimisation Engine (`bean_fp8_tc.py`).

Clean, generic, architecture-aware FP8 GEMM, quantisation, schedule evolution,
numerical contract, and cross-compilation / SASS audit engine for Bean v0.4.

Capabilities:
  1. Explicit Numerical Contracts (`FP8NumericalContract`, `FP8FormatSpec`):
     - OCP FP8 E4M3FN (`max_finite = 448.0`, no Inf, `0x7F`/`0xFF` NaN,
       subnormals `2^-9 .. 7*2^-9`) and FP8 E5M2 (`max_finite = 57344.0`,
       `±Inf = 0x7C/0xFC`, NaN `0x7D..0x7F`/`0xFD..0xFF`, subnormals `2^-16 .. 3*2^-16`).
     - Round-to-nearest-even (RNE) with finite saturation (`satfinite`), FP32
       accumulation precision, strict invalid-scale handling (`scale <= 0`, `NaN`,
       `Inf` -> fault in strict Python ref / canonical NaN on GPU without silent
       clamping), and exact reference evaluators (`quantize_fp8_ref`,
       `dequantize_fp8_ref`, `eval_fp8_gemm_ref`).
  2. Evolvable `FP8ScheduleSchema` & `FP8GemmConfig`:
     - Bounded discrete schedule search space over `BM, BN, BK` (`BK in {32, 64, 128}`),
       `warps_m, warps_n`, `pipe_stages in {1, 2, 3}`, XOR SMEM swizzle, `ldmatrix`,
       and `vec_load_bits in {32, 128}` (`uint4` 128-bit vectorised global loads).
     - All 4 scale granularities: `tensor`, `row`, `block_1x128`, `block_128x128`
       (including DeepSeek-style 1x128 / 128x128 two-level FP32 block scaling).
     - All 5 epilogue modes: `f32`, `bf16`, `fp8_e4m3_static`,
       `fp8_e4m3_dynamic_amax`, `fp8_e5m2_dynamic_amax`.
     - Deterministic canonicalisation (idempotent), structured legality &
       SMEM/register feasibility checks, and `bean_hw.get_hardware_profile`
       capability gating.
  3. Architecture-Aware CUDA Emitters (`emit_fp8_gemm_cuda`,
     `emit_fp8_quantize_amax_cuda`):
     - Native `sm_89` (Ada) & `sm_90a` (Hopper) `mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32`
       PTX Tensor Core path (all 4 dtype pairs for forward & backward!) with
       bank-conflict-free XOR SMEM swizzle, `ldmatrix.sync.aligned.m8n8.{x4,x2}`,
       `cp.async.cg.shared.global` multi-stage pipelining, native PTX
       `cvt.rn.satfinite.{e4m3,e5m2}x2.f32`, packed 4xFP8 (`uint32_t`) / 16xFP8
       (`uint4`) coalesced stores, and fused warp+block `amax` reduction.
     - Bit-faithful portable `<sm_89` (`sm_86`, `sm_80`, `sm_75`, `sm_61`)
       exact FP8 LUT/decode FP32-accumulated FMA branch sharing the exact same
       tiling, swizzling, scaling, and epilogue pipeline.
  4. Honest Cross-Compilation, PTX/SASS Audit & Physical Execution Helpers:
     - Verifies `mma.sync.aligned.m16n8k32` PTX, `QMMA.16832` (`sm_89`) /
       `HMMA.16816` (`sm_90a`) SASS, and **0 B register spills** via `nvcc` +
       `cuobjdump`, while strictly separating cross-compiled verification from
       physical hardware execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - optional numerical reference dependency
    np = None  # type: ignore

from bean_hw import (
    GpuHardwareInfo,
    detect_all_cuda_devices,
    detect_toolchain,
    get_hardware_profile,
)

# ============================================================================
# 1. FP8 Format Specifications & Numerical Contract
# ============================================================================

FP8_FORMATS: Tuple[str, ...] = ("e4m3", "e5m2")
FP8_DTYPE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("e4m3", "e4m3"),
    ("e4m3", "e5m2"),
    ("e5m2", "e4m3"),
    ("e5m2", "e5m2"),
)
SCALE_GRANULARITIES: Tuple[str, ...] = (
    "tensor",
    "row",
    "block_1x128",
    "block_128x128",
)
EPILOGUE_MODES: Tuple[str, ...] = (
    "f32",
    "bf16",
    "fp8_e4m3_static",
    "fp8_e4m3_dynamic_amax",
    "fp8_e5m2_dynamic_amax",
)

BM_CHOICES: Tuple[int, ...] = (32, 64, 128)
BN_CHOICES: Tuple[int, ...] = (32, 64, 128)
BK_CHOICES: Tuple[int, ...] = (32, 64, 128)
WARPS_M_CHOICES: Tuple[int, ...] = (1, 2, 4)
WARPS_N_CHOICES: Tuple[int, ...] = (1, 2, 4)
PIPE_STAGES_CHOICES: Tuple[int, ...] = (1, 2, 3)
SMEM_SWIZZLE_CHOICES: Tuple[bool, ...] = (False, True)
USE_LDMATRIX_CHOICES: Tuple[bool, ...] = (False, True)
VEC_LOAD_BITS_CHOICES: Tuple[int, ...] = (32, 128)

FP8_SCHEDULE_VERSION: int = 1

STATUS_EMULATED = "emulated"
STATUS_CROSS_COMPILED = "cross_compiled_and_disassembled"
STATUS_PHYSICALLY_EXECUTED = "physically_executed"


@dataclass(frozen=True)
class FP8FormatSpec:
    """Authoritative bit-level specification of an OCP FP8 format."""

    name: str
    exp_bits: int
    mant_bits: int
    bias: int
    max_finite: float
    min_normal: float
    min_subnormal: float
    has_inf: bool
    max_finite_code: int
    canonical_nan_code: int
    pos_inf_code: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "exp_bits": self.exp_bits,
            "mant_bits": self.mant_bits,
            "bias": self.bias,
            "max_finite": self.max_finite,
            "min_normal": self.min_normal,
            "min_subnormal": self.min_subnormal,
            "has_inf": self.has_inf,
            "max_finite_code": self.max_finite_code,
            "canonical_nan_code": self.canonical_nan_code,
            "pos_inf_code": self.pos_inf_code,
        }


E4M3_SPEC = FP8FormatSpec(
    name="e4m3",
    exp_bits=4,
    mant_bits=3,
    bias=7,
    max_finite=448.0,
    min_normal=2.0 ** -6,       # 0.015625
    min_subnormal=2.0 ** -9,    # 0.001953125
    has_inf=False,
    max_finite_code=0x7E,
    canonical_nan_code=0x7F,
    pos_inf_code=None,
)

E5M2_SPEC = FP8FormatSpec(
    name="e5m2",
    exp_bits=5,
    mant_bits=2,
    bias=15,
    max_finite=57344.0,
    min_normal=2.0 ** -14,      # 6.103515625e-5
    min_subnormal=2.0 ** -16,   # 1.52587890625e-5
    has_inf=True,
    max_finite_code=0x7B,
    canonical_nan_code=0x7F,
    pos_inf_code=0x7C,
)

FP8_SPECS: Dict[str, FP8FormatSpec] = {
    "e4m3": E4M3_SPEC,
    "e5m2": E5M2_SPEC,
}


def get_fp8_spec(fmt: str) -> FP8FormatSpec:
    f = (fmt or "").strip().lower()
    if f in ("f8e4m3", "e4m3fn", "float8_e4m3fn"):
        f = "e4m3"
    elif f in ("f8e5m2", "float8_e5m2"):
        f = "e5m2"
    if f not in FP8_SPECS:
        raise ValueError(f"Unsupported FP8 format {fmt!r}; expected one of {FP8_FORMATS}")
    return FP8_SPECS[f]


def _f32(x: float) -> float:
    """Round a Python float to exact IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _build_e4m3_lut() -> Tuple[Tuple[float, ...], Tuple[int, ...]]:
    vals: List[float] = []
    bits: List[int] = []
    for b in range(256):
        sign = (b >> 7) & 1
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0xF and mant == 0x7:
            vals.append(math.nan)
            bits.append(0x7FC00000)
        elif exp == 0:
            v = math.ldexp(float(mant), -9)
            v = -v if sign else v
            vals.append(v)
            bits.append(_f32_bits(v))
        else:
            v = math.ldexp(1.0 + mant / 8.0, exp - 7)
            v = -v if sign else v
            vals.append(v)
            bits.append(_f32_bits(v))
    return tuple(vals), tuple(bits)


def _build_e5m2_lut() -> Tuple[Tuple[float, ...], Tuple[int, ...]]:
    vals: List[float] = []
    bits: List[int] = []
    for b in range(256):
        sign = (b >> 7) & 1
        exp = (b >> 2) & 0x1F
        mant = b & 0x3
        if exp == 0x1F:
            if mant == 0:
                v = -math.inf if sign else math.inf
                vals.append(v)
                bits.append(0xFF800000 if sign else 0x7F800000)
            else:
                vals.append(math.nan)
                bits.append(0x7FC00000)
        elif exp == 0:
            v = math.ldexp(float(mant), -16)
            v = -v if sign else v
            vals.append(v)
            bits.append(_f32_bits(v))
        else:
            v = math.ldexp(1.0 + mant / 4.0, exp - 15)
            v = -v if sign else v
            vals.append(v)
            bits.append(_f32_bits(v))
    return tuple(vals), tuple(bits)


E4M3_LUT, E4M3_F32_BITS_LUT = _build_e4m3_lut()
E5M2_LUT, E5M2_F32_BITS_LUT = _build_e5m2_lut()

_E4M3_LUT_NP = np.array(E4M3_LUT, dtype=np.float32) if np is not None else None
_E5M2_LUT_NP = np.array(E5M2_LUT, dtype=np.float32) if np is not None else None
_E4M3_LUT_F64_NP = np.array(E4M3_LUT, dtype=np.float64) if np is not None else None
_E5M2_LUT_F64_NP = np.array(E5M2_LUT, dtype=np.float64) if np is not None else None
_INT_TYPES = (int, np.integer) if np is not None else (int,)

_E4M3_POS_MAGS = tuple(E4M3_LUT[c] for c in range(0x7F))  # 0x00..0x7E (127 sorted values)
_E5M2_POS_MAGS = tuple(E5M2_LUT[c] for c in range(0x7C))  # 0x00..0x7B (124 sorted values)


def decode_fp8_e4m3(byte: int) -> float:
    """Decode an OCP FP8 E4M3FN uint8 byte (0..255) to its exact float value."""
    if not isinstance(byte, _INT_TYPES) or isinstance(byte, bool) or int(byte) < 0 or int(byte) > 255:
        raise ValueError(f"FP8 E4M3 byte must be int in [0, 255], got {byte!r}")
    return E4M3_LUT[int(byte)]


def decode_fp8_e5m2(byte: int) -> float:
    """Decode an OCP FP8 E5M2 uint8 byte (0..255) to its exact float value."""
    if not isinstance(byte, _INT_TYPES) or isinstance(byte, bool) or int(byte) < 0 or int(byte) > 255:
        raise ValueError(f"FP8 E5M2 byte must be int in [0, 255], got {byte!r}")
    return E5M2_LUT[int(byte)]


def decode_fp8(byte: int, fmt: str = "e4m3") -> float:
    spec = get_fp8_spec(fmt)
    return decode_fp8_e4m3(byte) if spec.name == "e4m3" else decode_fp8_e5m2(byte)


def _encode_rne_from_sorted_mags(
    ax: float,
    mags: Tuple[float, ...],
) -> int:
    """Exact O(log N) round-to-nearest-even magnitude search over sorted representable values."""
    lo = 0
    hi = len(mags) - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if mags[mid] < ax:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return 0
    prev = lo - 1
    d_lo = abs(mags[lo] - ax)
    d_prev = abs(ax - mags[prev])
    if d_prev < d_lo:
        return prev
    if d_lo < d_prev:
        return lo
    # Exact tie: round to even LSB
    return prev if (prev & 1) == 0 else lo


def encode_fp8_e4m3_rne(x: float, saturate: bool = True) -> int:
    """Encode a float to OCP FP8 E4M3FN using exact RNE and optional finite saturation.

    Matches NVIDIA PTX `cvt.rn.satfinite.e4m3x2.f32` when `saturate=True`:
      - NaN -> 0x7F
      - ±0.0 -> 0x00 / 0x80
      - |x| >= 448.0 (including ±Inf) -> ±448.0 (0x7E / 0xFE) when `saturate=True`,
        else overflow >= 464.0 (midpoint between 448 and 480) -> NaN (0x7F / 0xFF).
    """
    fx = float(x)
    if math.isnan(fx):
        return 0x7F
    sign_bit = 0x80 if math.copysign(1.0, fx) < 0.0 else 0x00
    ax = abs(fx)
    if ax == 0.0:
        return sign_bit
    if math.isinf(ax):
        return (sign_bit | 0x7E) if saturate else (sign_bit | 0x7F)
    if ax >= 448.0:
        if saturate:
            return sign_bit | 0x7E
        # Non-saturating: 0x7E is even (448), next step would be 480, midpoint is 464
        return (sign_bit | 0x7E) if ax <= 464.0 else (sign_bit | 0x7F)
    mag_code = _encode_rne_from_sorted_mags(ax, _E4M3_POS_MAGS)
    return sign_bit | mag_code


def encode_fp8_e5m2_rne(x: float, saturate: bool = True) -> int:
    """Encode a float to OCP FP8 E5M2 using exact RNE and optional finite saturation.

    Matches NVIDIA PTX `cvt.rn.satfinite.e5m2x2.f32` when `saturate=True`:
      - NaN -> 0x7F
      - ±0.0 -> 0x00 / 0x80
      - |x| >= 57344.0 (including ±Inf) -> ±57344.0 (0x7B / 0xFB) when `saturate=True`,
        else >= 61440.0 (midpoint to 65536, 0x7B is odd) -> ±Inf (0x7C / 0xFC).
    """
    fx = float(x)
    if math.isnan(fx):
        return 0x7F
    sign_bit = 0x80 if math.copysign(1.0, fx) < 0.0 else 0x00
    ax = abs(fx)
    if ax == 0.0:
        return sign_bit
    if math.isinf(ax):
        return (sign_bit | 0x7B) if saturate else (sign_bit | 0x7C)
    if ax >= 57344.0:
        if saturate:
            return sign_bit | 0x7B
        # Non-saturating: 0x7B is odd (57344), next step is 65536 (Inf, even), midpoint 61440 ties to Inf
        return (sign_bit | 0x7B) if ax < 61440.0 else (sign_bit | 0x7C)
    mag_code = _encode_rne_from_sorted_mags(ax, _E5M2_POS_MAGS)
    return sign_bit | mag_code


def encode_fp8_rne(x: float, fmt: str = "e4m3", saturate: bool = True) -> int:
    spec = get_fp8_spec(fmt)
    return encode_fp8_e4m3_rne(x, saturate=saturate) if spec.name == "e4m3" else encode_fp8_e5m2_rne(x, saturate=saturate)


def _encode_fp8_array_f32(arr_f32: np.ndarray, fmt: str, saturate: bool = True) -> np.ndarray:
    """Vectorised bit-exact IEEE-754 FP32 -> OCP FP8 (E4M3FN / E5M2) RNE encoder.

    Produces byte-for-byte identical results to `encode_fp8_rne` and the CUDA
    device encoders (`cvt.rn.satfinite.{e4m3,e5m2}x2.f32` / software fallback).
    """
    spec = get_fp8_spec(fmt)
    x = np.asarray(arr_f32, dtype=np.float32)
    orig_shape = x.shape
    bits = x.view(np.uint32).ravel()
    sign = ((bits >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_bits = bits & np.uint32(0x7FFFFFFF)
    out = np.zeros(bits.shape, dtype=np.uint8)

    is_nan = abs_bits > np.uint32(0x7F800000)

    if spec.name == "e4m3":
        if saturate:
            is_sat = (~is_nan) & (abs_bits >= np.uint32(0x43E00000))  # >= 448.0 or Inf
            out[is_sat] = sign[is_sat] | np.uint8(0x7E)
            active = (~is_nan) & (~is_sat)
        else:
            is_ovf = (~is_nan) & (abs_bits > np.uint32(0x43E80000))   # > 464.0 or Inf
            is_sat = (~is_nan) & (~is_ovf) & (abs_bits >= np.uint32(0x43E00000))
            out[is_ovf] = sign[is_ovf] | np.uint8(0x7F)
            out[is_sat] = sign[is_sat] | np.uint8(0x7E)
            active = (~is_nan) & (~is_ovf) & (~is_sat)

        # Underflow <= 2^-10 (0x3A800000) -> signed zero
        is_zero = active & (abs_bits <= np.uint32(0x3A800000))
        out[is_zero] = sign[is_zero]

        # Subnormal: 2^-10 < |x| < 2^-6 (0x3C800000)
        is_sub = active & (~is_zero) & (abs_bits < np.uint32(0x3C800000))
        if np.any(is_sub):
            ab = abs_bits[is_sub]
            fp32_exp = (ab >> np.uint32(23)).astype(np.int32) - 127
            sig = np.uint32(1 << 23) | (ab & np.uint32(0x7FFFFF))
            shift = (14 - fp32_exp).astype(np.uint32)
            q = sig >> shift
            half = np.uint32(1) << (shift - np.uint32(1))
            rem = sig & ((np.uint32(1) << shift) - np.uint32(1))
            inc = (rem > half) | ((rem == half) & ((q & np.uint32(1)) != 0))
            q = q + inc.astype(np.uint32)
            out[is_sub] = sign[is_sub] | q.astype(np.uint8)

        # Normal: 2^-6 <= |x| < 448.0
        is_norm = active & (~is_zero) & (~is_sub)
        if np.any(is_norm):
            ab = abs_bits[is_norm]
            exp_shifted = ab - np.uint32(120 << 23)
            q = exp_shifted >> np.uint32(20)
            rem = exp_shifted & np.uint32(0xFFFFF)
            inc = (rem > np.uint32(0x80000)) | ((rem == np.uint32(0x80000)) & ((q & np.uint32(1)) != 0))
            q = np.minimum(q + inc.astype(np.uint32), np.uint32(0x7E))
            out[is_norm] = sign[is_norm] | q.astype(np.uint8)

        out[is_nan] = np.uint8(0x7F)
    else:
        # E5M2
        if saturate:
            is_sat = (~is_nan) & (abs_bits >= np.uint32(0x47600000))  # >= 57344.0 or Inf
            out[is_sat] = sign[is_sat] | np.uint8(0x7B)
            active = (~is_nan) & (~is_sat)
        else:
            is_inf = (~is_nan) & (abs_bits >= np.uint32(0x47700000))  # >= 61440.0 or Inf
            is_sat = (~is_nan) & (~is_inf) & (abs_bits >= np.uint32(0x47600000))
            out[is_inf] = sign[is_inf] | np.uint8(0x7C)
            out[is_sat] = sign[is_sat] | np.uint8(0x7B)
            active = (~is_nan) & (~is_inf) & (~is_sat)

        # Underflow <= 2^-17 (0x37000000) -> signed zero
        is_zero = active & (abs_bits <= np.uint32(0x37000000))
        out[is_zero] = sign[is_zero]

        # Subnormal: 2^-17 < |x| < 2^-14 (0x38800000)
        is_sub = active & (~is_zero) & (abs_bits < np.uint32(0x38800000))
        if np.any(is_sub):
            ab = abs_bits[is_sub]
            fp32_exp = (ab >> np.uint32(23)).astype(np.int32) - 127
            sig = np.uint32(1 << 23) | (ab & np.uint32(0x7FFFFF))
            shift = (7 - fp32_exp).astype(np.uint32)
            q = sig >> shift
            half = np.uint32(1) << (shift - np.uint32(1))
            rem = sig & ((np.uint32(1) << shift) - np.uint32(1))
            inc = (rem > half) | ((rem == half) & ((q & np.uint32(1)) != 0))
            q = q + inc.astype(np.uint32)
            out[is_sub] = sign[is_sub] | q.astype(np.uint8)

        # Normal: 2^-14 <= |x| < 57344.0
        is_norm = active & (~is_zero) & (~is_sub)
        if np.any(is_norm):
            ab = abs_bits[is_norm]
            exp_shifted = ab - np.uint32(112 << 23)
            q = exp_shifted >> np.uint32(21)
            rem = exp_shifted & np.uint32(0x1FFFFF)
            inc = (rem > np.uint32(0x100000)) | ((rem == np.uint32(0x100000)) & ((q & np.uint32(1)) != 0))
            q = np.minimum(q + inc.astype(np.uint32), np.uint32(0x7B))
            out[is_norm] = sign[is_norm] | q.astype(np.uint8)

        out[is_nan] = np.uint8(0x7F)

    return out.reshape(orig_shape)


def _encode_bf16_array_f32(arr_f32: np.ndarray) -> np.ndarray:
    """Exact RNE FP32 -> BF16 (uint16 bit representation)."""
    x = np.asarray(arr_f32, dtype=np.float32)
    bits = x.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    bf = (rounded >> np.uint32(16)).astype(np.uint16)
    bf = np.where(is_nan, np.uint16(0x7FC0), bf)
    return bf


def _decode_bf16_array_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


@dataclass(frozen=True)
class FP8NumericalContract:
    """Explicit numerical contract for FP8 GEMM & quantisation."""

    a_format: str = "e4m3"
    b_format: str = "e4m3"
    acc_dtype: str = "f32"
    out_dtype: str = "f32"
    rounding: str = "rne"
    saturate: bool = True
    scale_granularity: str = "tensor"
    invalid_scale_policy: str = "fault_or_nan"  # never silently clamp invalid scales
    amax_eps: float = 1e-12
    block_k: int = 128
    block_mn: int = 128

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        get_fp8_spec(self.a_format)
        get_fp8_spec(self.b_format)
        if self.acc_dtype != "f32":
            raise ValueError(f"FP8 Tensor Core contract requires acc_dtype='f32', got {self.acc_dtype!r}")
        if self.out_dtype not in ("f32", "bf16", "e4m3", "e5m2"):
            raise ValueError(f"Unsupported out_dtype {self.out_dtype!r}")
        if self.rounding != "rne":
            raise ValueError(f"Unsupported rounding mode {self.rounding!r}; expected 'rne'")
        if self.scale_granularity not in SCALE_GRANULARITIES:
            raise ValueError(
                f"Unsupported scale_granularity {self.scale_granularity!r}; expected one of {SCALE_GRANULARITIES}"
            )
        if self.invalid_scale_policy not in ("fault_or_nan", "raise", "nan"):
            raise ValueError(f"Unsupported invalid_scale_policy {self.invalid_scale_policy!r}")
        if not math.isfinite(self.amax_eps) or self.amax_eps <= 0.0:
            raise ValueError(f"amax_eps must be finite and > 0, got {self.amax_eps!r}")
        if self.block_k != 128 or self.block_mn != 128:
            raise ValueError(f"DeepSeek-style block scaling requires block_k=128, block_mn=128")

    @property
    def a_spec(self) -> FP8FormatSpec:
        return get_fp8_spec(self.a_format)

    @property
    def b_spec(self) -> FP8FormatSpec:
        return get_fp8_spec(self.b_format)

    @property
    def out_spec(self) -> Optional[FP8FormatSpec]:
        return get_fp8_spec(self.out_dtype) if self.out_dtype in FP8_SPECS else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "a_format": self.a_spec.to_dict(),
            "b_format": self.b_spec.to_dict(),
            "acc_dtype": self.acc_dtype,
            "out_dtype": self.out_dtype,
            "rounding": self.rounding,
            "saturate": self.saturate,
            "scale_granularity": self.scale_granularity,
            "invalid_scale_policy": self.invalid_scale_policy,
            "amax_eps": self.amax_eps,
            "block_k": self.block_k,
            "block_mn": self.block_mn,
        }

    def fingerprint(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def compute_dynamic_scale(amax: float, fmt: str = "e4m3", eps: float = 1e-12) -> float:
    """Compute FP8 dynamic quantisation scale `scale = fp8_max / max(amax, eps)`.

    Raises `ValueError` on negative, NaN, or Inf `amax`, or invalid `eps <= 0`.
    """
    spec = get_fp8_spec(fmt)
    fa = float(amax)
    fe = float(eps)
    if not math.isfinite(fe) or fe <= 0.0:
        raise ValueError(f"Invalid eps={eps!r}: must be finite and > 0")
    if not math.isfinite(fa) or fa < 0.0:
        raise ValueError(f"Invalid amax={amax!r}: must be finite and >= 0")
    denom = max(fa, fe)
    return _f32(spec.max_finite / denom)


def _to_numpy_f32(x: Any) -> np.ndarray:
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        return np.asarray(x.detach().cpu().to(dtype=x.dtype).float().numpy(), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


def _to_numpy_u8(x: Any) -> np.ndarray:
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        import torch
        t = x.detach().cpu()
        if t.dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)):
            t = t.view(torch.uint8)
        return np.asarray(t.numpy(), dtype=np.uint8)
    arr = np.asarray(x)
    if arr.dtype != np.uint8:
        if np.any(arr < 0) or np.any(arr > 255):
            raise ValueError("FP8 raw byte buffer values must be in [0, 255]")
        arr = arr.astype(np.uint8)
    return arr


def _validate_scales(
    scales: np.ndarray,
    name: str,
    on_invalid_scale: str = "raise",
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate strictly positive finite scales; never silently clamp invalid scales.

    Returns `(scales_f32, invalid_mask)`.
    """
    s = np.asarray(scales, dtype=np.float32)
    invalid = (~np.isfinite(s)) | (s <= np.float32(0.0))
    if np.any(invalid):
        if on_invalid_scale == "raise":
            bad_val = float(s[invalid].ravel()[0])
            raise ValueError(
                f"Invalid FP8 scale in {name}: encountered {bad_val!r} "
                f"(scales must be finite and strictly positive; silent clamping is forbidden)"
            )
        elif on_invalid_scale != "nan":
            raise ValueError(f"Unsupported on_invalid_scale={on_invalid_scale!r}")
    return s, invalid


def _expected_scale_shape(rows: int, cols: int, granularity: str) -> Tuple[int, ...]:
    if granularity == "tensor":
        return (1,)
    if granularity == "row":
        return (rows,)
    if granularity == "block_1x128":
        return (rows, (cols + 127) // 128)
    if granularity == "block_128x128":
        return ((rows + 127) // 128, (cols + 127) // 128)
    raise ValueError(f"Unsupported scale_granularity {granularity!r}")


def _broadcast_scale_to_matrix(
    scale: np.ndarray,
    rows: int,
    cols: int,
    granularity: str,
    name: str,
) -> np.ndarray:
    expected = _expected_scale_shape(rows, cols, granularity)
    s = np.asarray(scale, dtype=np.float32)
    if granularity == "tensor" and s.ndim == 0:
        s = s.reshape((1,))
    if s.shape != expected:
        raise ValueError(
            f"{name} shape mismatch for granularity={granularity!r}: "
            f"expected {expected}, got {s.shape}"
        )
    if granularity == "tensor":
        return np.broadcast_to(s.reshape((1, 1)), (rows, cols))
    if granularity == "row":
        return np.broadcast_to(s.reshape((rows, 1)), (rows, cols))
    if granularity == "block_1x128":
        # Expand each K-block of 128 along cols, then slice to cols
        rep = np.repeat(s, 128, axis=1)[:, :cols]
        return rep
    if granularity == "block_128x128":
        rep = np.repeat(np.repeat(s, 128, axis=0), 128, axis=1)[:rows, :cols]
        return rep
    raise ValueError(f"Unsupported granularity {granularity!r}")


def quantize_fp8_ref(
    x: Any,
    fmt: str = "e4m3",
    scale: Optional[Any] = None,
    *,
    granularity: str = "tensor",
    saturate: bool = True,
    eps: float = 1e-12,
    on_invalid_scale: str = "raise",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference FP8 quantiser supporting all 4 scale granularities and dynamic amax scaling.

    Convention (matches Transformer Engine / dynamic scaling formula):
      - `q_scale = fp8_max / max(amax, eps)` (quantisation multiplier)
      - `q_bytes = rne_sat(x * q_scale)`
      - To dequantise for GEMM, `dequant_scale = 1.0 / q_scale = max(amax, eps) / fp8_max`.

    Parameters
    ----------
    x : array-like / torch.Tensor
        Input tensor (1D or 2D for `tensor`; 2D `[R, K]` for `row`, `block_1x128`, `block_128x128`).
    fmt : 'e4m3' | 'e5m2'
    scale : optional scalar or array of quantisation multipliers `q_scale`.
        If None, computes dynamic `amax` per `granularity` and `q_scale = fp8_max / max(amax, eps)`.
    granularity : 'tensor' | 'row' | 'block_1x128' | 'block_128x128'
    saturate : bool (default True -> clamp overflows to ±max_finite)
    eps : float (default 1e-12)
    on_invalid_scale : 'raise' | 'nan'

    Returns
    -------
    (q_bytes_u8, q_scale_f32, amax_f32)
    """
    spec = get_fp8_spec(fmt)
    if granularity not in SCALE_GRANULARITIES:
        raise ValueError(f"Unsupported granularity {granularity!r}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")

    arr = _to_numpy_f32(x)
    orig_ndim = arr.ndim
    if granularity != "tensor" and orig_ndim != 2:
        raise ValueError(f"granularity={granularity!r} requires 2D input, got shape {arr.shape}")

    arr2 = arr if orig_ndim == 2 else arr.reshape((1, -1))
    rows, cols = arr2.shape

    # Compute exact amax per granularity (propagating NaN if present)
    abs_arr = np.abs(arr2)
    if granularity == "tensor":
        amax_arr = np.array([np.max(abs_arr) if abs_arr.size else 0.0], dtype=np.float32)
    elif granularity == "row":
        amax_arr = np.max(abs_arr, axis=1).astype(np.float32) if cols > 0 else np.zeros((rows,), dtype=np.float32)
    elif granularity == "block_1x128":
        kb = (cols + 127) // 128
        amax_arr = np.zeros((rows, kb), dtype=np.float32)
        for b in range(kb):
            sl = abs_arr[:, b * 128 : min((b + 1) * 128, cols)]
            amax_arr[:, b] = np.max(sl, axis=1)
    else:  # block_128x128
        mb = (rows + 127) // 128
        kb = (cols + 127) // 128
        amax_arr = np.zeros((mb, kb), dtype=np.float32)
        for r_b in range(mb):
            r0, r1 = r_b * 128, min((r_b + 1) * 128, rows)
            for k_b in range(kb):
                k0, k1 = k_b * 128, min((k_b + 1) * 128, cols)
                amax_arr[r_b, k_b] = np.max(abs_arr[r0:r1, k0:k1])

    if scale is None:
        denom = np.maximum(amax_arr.astype(np.float64), float(eps))
        q_scale = np.where(np.isnan(amax_arr), np.nan, spec.max_finite / denom).astype(np.float32)
        q_scale, invalid = _validate_scales(q_scale, "dynamic_scale", on_invalid_scale=on_invalid_scale)
    else:
        s_in = _to_numpy_f32(scale)
        if granularity == "tensor" and s_in.ndim == 0:
            s_in = s_in.reshape((1,))
        q_scale, invalid = _validate_scales(s_in, "scale", on_invalid_scale=on_invalid_scale)

    s_bcast = _broadcast_scale_to_matrix(q_scale, rows, cols, granularity, "scale")
    inv_bcast = (~np.isfinite(s_bcast)) | (s_bcast <= np.float32(0.0))
    scaled = (arr2.astype(np.float32) * s_bcast.astype(np.float32)).astype(np.float32)
    if np.any(inv_bcast):
        scaled = np.where(inv_bcast, np.float32(np.nan), scaled)

    q_u8 = _encode_fp8_array_f32(scaled, spec.name, saturate=saturate)
    if orig_ndim != 2:
        q_u8 = q_u8.reshape(arr.shape)
    return q_u8, q_scale, amax_arr


def dequantize_fp8_ref(
    q_bytes: Any,
    fmt: str = "e4m3",
    scale: Any = 1.0,
    *,
    granularity: str = "tensor",
    scale_is_quant_scale: bool = False,
    on_invalid_scale: str = "raise",
) -> np.ndarray:
    """Reference FP8 dequantiser returning FP32 array.

    If `scale_is_quant_scale=False` (default, GEMM convention): `x = deq(q) * scale`.
    If `scale_is_quant_scale=True` (quantiser reciprocal): `x = deq(q) / scale`.
    """
    spec = get_fp8_spec(fmt)
    if granularity not in SCALE_GRANULARITIES:
        raise ValueError(f"Unsupported granularity {granularity!r}")

    q_u8 = _to_numpy_u8(q_bytes)
    orig_shape = q_u8.shape
    if granularity != "tensor" and q_u8.ndim != 2:
        raise ValueError(f"granularity={granularity!r} requires 2D input, got shape {orig_shape}")

    lut = _E4M3_LUT_NP if spec.name == "e4m3" else _E5M2_LUT_NP
    raw_f32 = lut[q_u8]
    raw2 = raw_f32 if q_u8.ndim == 2 else raw_f32.reshape((1, -1))
    rows, cols = raw2.shape

    s_in = _to_numpy_f32(scale)
    if granularity == "tensor" and s_in.ndim == 0:
        s_in = s_in.reshape((1,))
    s_f32, _ = _validate_scales(s_in, "scale", on_invalid_scale=on_invalid_scale)
    s_bcast = _broadcast_scale_to_matrix(s_f32, rows, cols, granularity, "scale")
    inv_bcast = (~np.isfinite(s_bcast)) | (s_bcast <= np.float32(0.0))

    if scale_is_quant_scale:
        out = (raw2 / s_bcast).astype(np.float32)
    else:
        out = (raw2 * s_bcast).astype(np.float32)
    if np.any(inv_bcast):
        out = np.where(inv_bcast, np.float32(np.nan), out)
    return out.reshape(orig_shape)


def eval_fp8_gemm_ref(
    A_fp8: Any,
    B_fp8: Any,
    scale_a: Any,
    scale_b: Any,
    *,
    a_format: str = "e4m3",
    b_format: str = "e4m3",
    scale_granularity: str = "tensor",
    epilogue_mode: str = "f32",
    out_scale: float = 1.0,
    amax_eps: float = 1e-12,
    accumulate_fp64: bool = False,
    on_invalid_scale: str = "raise",
) -> Dict[str, Any]:
    """Exact reference evaluator for `D = deq(A_fp8) @ deq(B_fp8)^T`.

    Layout:
      - `A_fp8`: `[M, K]` row-major uint8 FP8 codes
      - `B_fp8`: `[N, K]` row-major uint8 FP8 codes (equivalent to `[K, N]` col-major)
      - `scale_a`, `scale_b`: dequantisation scales matching `scale_granularity`:
          * `tensor`:        `(1,)`, `(1,)`
          * `row`:           `(M,)`, `(N,)`
          * `block_1x128`:   `(M, ceil(K/128))`, `(N, ceil(K/128))`
          * `block_128x128`: `(ceil(M/128), ceil(K/128))`, `(ceil(N/128), ceil(K/128))`
      - `out_scale`: FP8 output quantisation multiplier (`D_fp8 = rne_sat(D_f32 * out_scale)`)
        used when `epilogue_mode` emits FP8.

    Returns a dictionary containing:
      - `output`: `[M, N]` ndarray (`float32` for `f32`, `uint16` for `bf16`, `uint8` for FP8 epilogues)
      - `output_f32`: `[M, N]` pre-epilogue FP32 GEMM result
      - `amax`: float32 global `max(|output_f32|)` (NaN if any output is NaN)
      - `next_scale`: optional float32 dynamic scale `fp8_max / max(amax, amax_eps)` for dynamic amax modes
    """
    a_spec = get_fp8_spec(a_format)
    b_spec = get_fp8_spec(b_format)
    if scale_granularity not in SCALE_GRANULARITIES:
        raise ValueError(f"Unsupported scale_granularity {scale_granularity!r}")
    if epilogue_mode not in EPILOGUE_MODES:
        raise ValueError(f"Unsupported epilogue_mode {epilogue_mode!r}")

    A_u8 = _to_numpy_u8(A_fp8)
    B_u8 = _to_numpy_u8(B_fp8)
    if A_u8.ndim != 2 or B_u8.ndim != 2:
        raise ValueError(f"A_fp8 and B_fp8 must be 2D, got {A_u8.shape} and {B_u8.shape}")
    M, K = A_u8.shape
    N, K_b = B_u8.shape
    if K != K_b:
        raise ValueError(f"K dimension mismatch: A has {K}, B has {K_b}")

    sa_in = _to_numpy_f32(scale_a)
    sb_in = _to_numpy_f32(scale_b)
    if scale_granularity == "tensor":
        if sa_in.ndim == 0:
            sa_in = sa_in.reshape((1,))
        if sb_in.ndim == 0:
            sb_in = sb_in.reshape((1,))
    sa, _ = _validate_scales(sa_in, "scale_a", on_invalid_scale=on_invalid_scale)
    sb, _ = _validate_scales(sb_in, "scale_b", on_invalid_scale=on_invalid_scale)

    exp_sa = _expected_scale_shape(M, K, scale_granularity)
    exp_sb = _expected_scale_shape(N, K, scale_granularity)
    if sa.shape != exp_sa:
        raise ValueError(f"scale_a shape {sa.shape} != expected {exp_sa} for {scale_granularity!r}")
    if sb.shape != exp_sb:
        raise ValueError(f"scale_b shape {sb.shape} != expected {exp_sb} for {scale_granularity!r}")

    lut_a = (_E4M3_LUT_F64_NP if a_spec.name == "e4m3" else _E5M2_LUT_F64_NP) if accumulate_fp64 else (
        _E4M3_LUT_NP if a_spec.name == "e4m3" else _E5M2_LUT_NP
    )
    lut_b = (_E4M3_LUT_F64_NP if b_spec.name == "e4m3" else _E5M2_LUT_F64_NP) if accumulate_fp64 else (
        _E4M3_LUT_NP if b_spec.name == "e4m3" else _E5M2_LUT_NP
    )
    acc_dt = np.float64 if accumulate_fp64 else np.float32

    A_val = lut_a[A_u8]
    B_val = lut_b[B_u8]

    if scale_granularity == "tensor":
        raw = A_val @ B_val.T
        s_valid = np.isfinite(sa[0]) and sa[0] > 0.0 and np.isfinite(sb[0]) and sb[0] > 0.0
        if s_valid:
            out_acc = raw * (acc_dt(sa[0]) * acc_dt(sb[0]))
        else:
            out_acc = np.full((M, N), np.nan, dtype=acc_dt)
    elif scale_granularity == "row":
        raw = A_val @ B_val.T
        sa_ok = np.isfinite(sa) & (sa > 0.0)
        sb_ok = np.isfinite(sb) & (sb > 0.0)
        pair_ok = sa_ok[:, None] & sb_ok[None, :]
        prod_s = sa.astype(acc_dt)[:, None] * sb.astype(acc_dt)[None, :]
        out_acc = np.where(pair_ok, raw * prod_s, np.nan)
    elif scale_granularity == "block_1x128":
        out_acc = np.zeros((M, N), dtype=acc_dt)
        k_blocks = (K + 127) // 128
        for kb in range(k_blocks):
            k0 = kb * 128
            k1 = min(k0 + 128, K)
            blk = A_val[:, k0:k1] @ B_val[:, k0:k1].T
            sa_k = sa[:, kb]
            sb_k = sb[:, kb]
            pair_ok = (np.isfinite(sa_k) & (sa_k > 0.0))[:, None] & (np.isfinite(sb_k) & (sb_k > 0.0))[None, :]
            prod_s = sa_k.astype(acc_dt)[:, None] * sb_k.astype(acc_dt)[None, :]
            out_acc = out_acc + np.where(pair_ok, blk * prod_s, np.nan)
    else:  # block_128x128
        out_acc = np.zeros((M, N), dtype=acc_dt)
        k_blocks = (K + 127) // 128
        m_idx = np.arange(M) // 128
        n_idx = np.arange(N) // 128
        for kb in range(k_blocks):
            k0 = kb * 128
            k1 = min(k0 + 128, K)
            blk = A_val[:, k0:k1] @ B_val[:, k0:k1].T
            sa_k = sa[m_idx, kb]
            sb_k = sb[n_idx, kb]
            pair_ok = (np.isfinite(sa_k) & (sa_k > 0.0))[:, None] & (np.isfinite(sb_k) & (sb_k > 0.0))[None, :]
            prod_s = sa_k.astype(acc_dt)[:, None] * sb_k.astype(acc_dt)[None, :]
            out_acc = out_acc + np.where(pair_ok, blk * prod_s, np.nan)

    out_f32 = out_acc.astype(np.float32)
    if out_f32.size == 0:
        amax_val = float(0.0)
    elif np.any(np.isnan(out_f32)):
        amax_val = float("nan")
    else:
        amax_val = float(np.max(np.abs(out_f32)))

    next_scale: Optional[float] = None
    if epilogue_mode == "f32":
        output: np.ndarray = out_f32
    elif epilogue_mode == "bf16":
        output = _encode_bf16_array_f32(out_f32)
    else:
        out_fmt = "e5m2" if epilogue_mode == "fp8_e5m2_dynamic_amax" else "e4m3"
        os_arr, os_inv = _validate_scales(np.array([out_scale], dtype=np.float32), "out_scale", on_invalid_scale=on_invalid_scale)
        if np.any(os_inv):
            scaled_out = np.full_like(out_f32, np.nan, dtype=np.float32)
        else:
            scaled_out = (out_f32 * os_arr[0]).astype(np.float32)
        output = _encode_fp8_array_f32(scaled_out, out_fmt, saturate=True)
        if epilogue_mode in ("fp8_e4m3_dynamic_amax", "fp8_e5m2_dynamic_amax"):
            if math.isfinite(amax_val):
                next_scale = compute_dynamic_scale(amax_val, out_fmt, eps=amax_eps)
            else:
                next_scale = float("nan")

    return {
        "output": output,
        "output_f32": out_f32,
        "amax": amax_val,
        "next_scale": next_scale,
    }


# ============================================================================
# 2. Evolvable FP8ScheduleSchema, FP8GemmConfig & Hardware Capability Gating
# ============================================================================

@dataclass(frozen=True)
class FP8KnobSpec:
    """Single bounded discrete coordinate in an `FP8ScheduleSchema`."""

    index: int
    name: str
    choices: Tuple[Any, ...]
    description: str = ""

    @property
    def cardinality(self) -> int:
        return len(self.choices)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "choices": list(self.choices),
            "description": self.description,
        }


@dataclass(frozen=True)
class FP8LegalityRejection:
    """Structured legality rejection mapped back to affected schedule coordinates."""

    code: str
    message: str
    affected_coords: Tuple[int, ...] = ()
    affected_knobs: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "affected_coords": list(self.affected_coords),
            "affected_knobs": list(self.affected_knobs),
        }


@dataclass(frozen=True)
class FP8LegalityReport:
    legal: bool
    rejections: Tuple[FP8LegalityRejection, ...] = ()
    smem_bytes: int = 0
    est_regs_per_thread: int = 0
    est_regs_per_block: int = 0
    native_fp8_mma: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "legal": self.legal,
            "rejections": [r.to_dict() for r in self.rejections],
            "smem_bytes": self.smem_bytes,
            "est_regs_per_thread": self.est_regs_per_thread,
            "est_regs_per_block": self.est_regs_per_block,
            "native_fp8_mma": self.native_fp8_mma,
        }


@dataclass(frozen=True)
class FP8GemmConfig:
    """Strongly-typed FP8 Tensor Core GEMM schedule & numerical configuration."""

    BM: int = 64
    BN: int = 64
    BK: int = 64
    warps_m: int = 2
    warps_n: int = 2
    pipe_stages: int = 2
    smem_swizzle: bool = True
    use_ldmatrix: bool = True
    vec_load_bits: int = 128
    a_format: str = "e4m3"
    b_format: str = "e4m3"
    scale_granularity: str = "tensor"
    epilogue_mode: str = "f32"
    amax_eps: float = 1e-12

    @property
    def num_warps(self) -> int:
        return self.warps_m * self.warps_n

    @property
    def num_threads(self) -> int:
        return self.num_warps * 32

    @property
    def warp_m(self) -> int:
        return self.BM // max(1, self.warps_m)

    @property
    def warp_n(self) -> int:
        return self.BN // max(1, self.warps_n)

    @property
    def mma_m_iters(self) -> int:
        return self.warp_m // 16

    @property
    def mma_n_iters(self) -> int:
        return self.warp_n // 8

    @property
    def mma_k_iters(self) -> int:
        return self.BK // 32

    @property
    def uses_block_scaling(self) -> bool:
        return self.scale_granularity in ("block_1x128", "block_128x128")

    @property
    def uses_fp8_epilogue(self) -> bool:
        return self.epilogue_mode in (
            "fp8_e4m3_static",
            "fp8_e4m3_dynamic_amax",
            "fp8_e5m2_dynamic_amax",
        )

    @property
    def uses_fused_amax(self) -> bool:
        return self.epilogue_mode in ("fp8_e4m3_dynamic_amax", "fp8_e5m2_dynamic_amax")

    @property
    def out_dtype(self) -> str:
        if self.epilogue_mode == "f32":
            return "f32"
        if self.epilogue_mode == "bf16":
            return "bf16"
        if self.epilogue_mode == "fp8_e5m2_dynamic_amax":
            return "e5m2"
        return "e4m3"

    @property
    def contract(self) -> FP8NumericalContract:
        return FP8NumericalContract(
            a_format=self.a_format,
            b_format=self.b_format,
            acc_dtype="f32",
            out_dtype=self.out_dtype,
            rounding="rne",
            saturate=True,
            scale_granularity=self.scale_granularity,
            invalid_scale_policy="fault_or_nan",
            amax_eps=self.amax_eps,
        )

    def smem_bytes_required(self) -> int:
        """Exact dynamic SMEM requirement in bytes (aligned to 16 B).

        The epilogue staging tile (`BM * BN` bytes for packed FP8 stores) reuses
        the A+B tile SMEM region after the K loop completes, while a small 128 B
        slot holds per-warp `amax` reduction scalars.
        """
        ab_stage_bytes = (self.BM * self.BK) + (self.BN * self.BK)
        ab_total = self.pipe_stages * ab_stage_bytes
        epilogue_stage = (self.BM * self.BN) if self.uses_fp8_epilogue else 0
        # 128 bytes reserved for warp-level amax reduction (up to 32 warps * 4B)
        amax_slot = 128
        raw = max(ab_total, epilogue_stage) + amax_slot
        return (raw + 15) & ~15

    def estimated_regs_per_thread(self) -> int:
        """Conservative per-thread 32-bit register estimate for zero-spill gating."""
        acc_regs = max(1, self.mma_m_iters) * max(1, self.mma_n_iters) * 4
        if self.uses_block_scaling:
            acc_regs *= 2  # inner K-block (128) MMA accumulator + outer FP32 accumulator
        frag_regs = 4 * min(max(1, self.mma_m_iters), 2) + 2 * min(max(1, self.mma_n_iters), 2)
        overhead_regs = 40
        return acc_regs + frag_regs + overhead_regs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "BM": self.BM,
            "BN": self.BN,
            "BK": self.BK,
            "warps_m": self.warps_m,
            "warps_n": self.warps_n,
            "pipe_stages": self.pipe_stages,
            "smem_swizzle": self.smem_swizzle,
            "use_ldmatrix": self.use_ldmatrix,
            "vec_load_bits": self.vec_load_bits,
            "a_format": self.a_format,
            "b_format": self.b_format,
            "scale_granularity": self.scale_granularity,
            "epilogue_mode": self.epilogue_mode,
            "amax_eps": self.amax_eps,
        }


def resolve_target_hw(target_hw: Optional[Union[str, GpuHardwareInfo]] = None) -> GpuHardwareInfo:
    if isinstance(target_hw, GpuHardwareInfo):
        return target_hw
    if isinstance(target_hw, str):
        return get_hardware_profile(target_hw)
    return get_hardware_profile("sm_89")


def check_fp8_config_legality(
    cfg: FP8GemmConfig,
    target_hw: Optional[Union[str, GpuHardwareInfo]] = None,
    *,
    require_native_fp8: bool = False,
) -> FP8LegalityReport:
    """Validate an `FP8GemmConfig` against ISA, tiling, SMEM, and register feasibility."""
    hw = resolve_target_hw(target_hw)
    rejections: List[FP8LegalityRejection] = []

    if cfg.a_format not in FP8_FORMATS:
        rejections.append(FP8LegalityRejection("INVALID_A_FORMAT", f"Invalid a_format={cfg.a_format!r}"))
    if cfg.b_format not in FP8_FORMATS:
        rejections.append(FP8LegalityRejection("INVALID_B_FORMAT", f"Invalid b_format={cfg.b_format!r}"))
    if cfg.scale_granularity not in SCALE_GRANULARITIES:
        rejections.append(FP8LegalityRejection("INVALID_SCALE_GRANULARITY", f"Invalid scale_granularity={cfg.scale_granularity!r}"))
    if cfg.epilogue_mode not in EPILOGUE_MODES:
        rejections.append(FP8LegalityRejection("INVALID_EPILOGUE_MODE", f"Invalid epilogue_mode={cfg.epilogue_mode!r}"))
    if not math.isfinite(cfg.amax_eps) or cfg.amax_eps <= 0.0:
        rejections.append(FP8LegalityRejection("INVALID_AMAX_EPS", f"Invalid amax_eps={cfg.amax_eps!r}"))

    if cfg.BM not in BM_CHOICES:
        rejections.append(FP8LegalityRejection("INVALID_BM", f"BM={cfg.BM} not in {BM_CHOICES}", (0,), ("BM",)))
    if cfg.BN not in BN_CHOICES:
        rejections.append(FP8LegalityRejection("INVALID_BN", f"BN={cfg.BN} not in {BN_CHOICES}", (1,), ("BN",)))
    if cfg.BK not in BK_CHOICES:
        rejections.append(FP8LegalityRejection("INVALID_BK", f"BK={cfg.BK} not in {BK_CHOICES}", (2,), ("BK",)))
    if cfg.warps_m not in WARPS_M_CHOICES:
        rejections.append(FP8LegalityRejection("INVALID_WARPS_M", f"warps_m={cfg.warps_m} not in {WARPS_M_CHOICES}", (3,), ("warps_m",)))
    if cfg.warps_n not in WARPS_N_CHOICES:
        rejections.append(FP8LegalityRejection("INVALID_WARPS_N", f"warps_n={cfg.warps_n} not in {WARPS_N_CHOICES}", (4,), ("warps_n",)))
    if cfg.pipe_stages not in PIPE_STAGES_CHOICES:
        rejections.append(FP8LegalityRejection("INVALID_PIPE_STAGES", f"pipe_stages={cfg.pipe_stages} not in {PIPE_STAGES_CHOICES}", (5,), ("pipe_stages",)))
    if cfg.vec_load_bits not in VEC_LOAD_BITS_CHOICES:
        rejections.append(FP8LegalityRejection("INVALID_VEC_LOAD_BITS", f"vec_load_bits={cfg.vec_load_bits} not in {VEC_LOAD_BITS_CHOICES}", (8,), ("vec_load_bits",)))

    # Warp tile divisibility for m16n8k32
    if cfg.warps_m > 0 and (cfg.BM < cfg.warps_m * 16 or cfg.BM % (cfg.warps_m * 16) != 0):
        rejections.append(
            FP8LegalityRejection(
                "WARP_M_DIVISIBILITY",
                f"BM={cfg.BM} must be a positive multiple of warps_m*16={cfg.warps_m * 16}",
                (0, 3),
                ("BM", "warps_m"),
            )
        )
    if cfg.warps_n > 0 and (cfg.BN < cfg.warps_n * 8 or cfg.BN % (cfg.warps_n * 8) != 0):
        rejections.append(
            FP8LegalityRejection(
                "WARP_N_DIVISIBILITY",
                f"BN={cfg.BN} must be a positive multiple of warps_n*8={cfg.warps_n * 8}",
                (1, 4),
                ("BN", "warps_n"),
            )
        )
    if cfg.BK > 0 and (cfg.BK % 32 != 0 or 128 % cfg.BK != 0):
        rejections.append(
            FP8LegalityRejection(
                "BK_MMA_BLOCK_DIVISIBILITY",
                f"BK={cfg.BK} must be a multiple of 32 dividing 128",
                (2,),
                ("BK",),
            )
        )

    num_threads = cfg.num_threads
    if num_threads > hw.max_threads_per_cta or num_threads <= 0:
        rejections.append(
            FP8LegalityRejection(
                "CTA_THREADS_EXCEEDED",
                f"num_threads={num_threads} exceeds max_threads_per_cta={hw.max_threads_per_cta}",
                (3, 4),
                ("warps_m", "warps_n"),
            )
        )

    # Hardware capability gates
    if require_native_fp8 and (hw.backend != "cuda" or not hw.supports_fp8_mma):
        rejections.append(
            FP8LegalityRejection(
                "UNSUPPORTED_FP8_MMA",
                f"Target {hw.arch or hw.device_name!r} does not support native CUDA FP8 MMA (requires sm_89+)",
            )
        )
    if cfg.use_ldmatrix and not hw.supports_ldmatrix:
        rejections.append(
            FP8LegalityRejection(
                "UNSUPPORTED_LDMATRIX",
                f"Target {hw.arch or hw.device_name!r} does not support ldmatrix (requires sm_75+)",
                (7,),
                ("use_ldmatrix",),
            )
        )

    smem_bytes = cfg.smem_bytes_required()
    smem_limit = hw.max_smem_per_block_optin
    if smem_bytes > smem_limit:
        rejections.append(
            FP8LegalityRejection(
                "SMEM_CAPACITY_EXCEEDED",
                f"Required SMEM {smem_bytes} B exceeds {hw.arch} opt-in limit {smem_limit} B",
                (0, 1, 2, 5),
                ("BM", "BN", "BK", "pipe_stages"),
            )
        )

    est_regs = cfg.estimated_regs_per_thread()
    est_regs_blk = est_regs * max(1, num_threads)
    max_regs_for_cta = min(hw.max_regs_per_thread, hw.max_regs_per_block // max(1, num_threads))
    if est_regs > max_regs_for_cta or est_regs_blk > hw.max_regs_per_block:
        rejections.append(
            FP8LegalityRejection(
                "REGISTER_PRESSURE_SPILL_RISK",
                (
                    f"Estimated {est_regs} regs/thread ({est_regs_blk} regs/CTA) exceeds "
                    f"zero-spill budget {max_regs_for_cta} regs/thread ({hw.max_regs_per_block} regs/CTA) "
                    f"for {num_threads} threads on {hw.arch}"
                ),
                (0, 1, 3, 4),
                ("BM", "BN", "warps_m", "warps_n"),
            )
        )

    return FP8LegalityReport(
        legal=(len(rejections) == 0),
        rejections=tuple(rejections),
        smem_bytes=smem_bytes,
        est_regs_per_thread=est_regs,
        est_regs_per_block=est_regs_blk,
        native_fp8_mma=(hw.backend == "cuda" and hw.supports_fp8_mma),
    )


class FP8ScheduleSchema:
    """Evolvable, bounded, canonicalising schedule schema for FP8 Tensor Core GEMM.

    Separates mathematical semantics (`a_format`, `b_format`, `scale_granularity`,
    `epilogue_mode`, `amax_eps`) from discrete hardware schedule coordinates `q`.
    """

    def __init__(
        self,
        *,
        a_format: str = "e4m3",
        b_format: str = "e4m3",
        scale_granularity: str = "tensor",
        epilogue_mode: str = "f32",
        amax_eps: float = 1e-12,
        target_hw: Optional[Union[str, GpuHardwareInfo]] = None,
    ) -> None:
        get_fp8_spec(a_format)
        get_fp8_spec(b_format)
        if scale_granularity not in SCALE_GRANULARITIES:
            raise ValueError(f"Unsupported scale_granularity {scale_granularity!r}")
        if epilogue_mode not in EPILOGUE_MODES:
            raise ValueError(f"Unsupported epilogue_mode {epilogue_mode!r}")
        self.a_format = get_fp8_spec(a_format).name
        self.b_format = get_fp8_spec(b_format).name
        self.scale_granularity = scale_granularity
        self.epilogue_mode = epilogue_mode
        self.amax_eps = float(amax_eps)
        self.target_hw = resolve_target_hw(target_hw)

        self.knobs: Tuple[FP8KnobSpec, ...] = (
            FP8KnobSpec(0, "BM", BM_CHOICES, "CTA M tile dimension"),
            FP8KnobSpec(1, "BN", BN_CHOICES, "CTA N tile dimension"),
            FP8KnobSpec(2, "BK", BK_CHOICES, "CTA K tile dimension (divides 128)"),
            FP8KnobSpec(3, "warps_m", WARPS_M_CHOICES, "Warps along M"),
            FP8KnobSpec(4, "warps_n", WARPS_N_CHOICES, "Warps along N"),
            FP8KnobSpec(5, "pipe_stages", PIPE_STAGES_CHOICES, "SMEM pipeline stages"),
            FP8KnobSpec(6, "smem_swizzle", SMEM_SWIZZLE_CHOICES, "Bank-conflict-free XOR SMEM swizzle"),
            FP8KnobSpec(7, "use_ldmatrix", USE_LDMATRIX_CHOICES, "Use ldmatrix.sync.aligned.m8n8 on sm_89+"),
            FP8KnobSpec(8, "vec_load_bits", VEC_LOAD_BITS_CHOICES, "Global load vector width (32 or 128-bit uint4)"),
        )
        self._by_name: Dict[str, FP8KnobSpec] = {k.name: k for k in self.knobs}

    @property
    def num_coords(self) -> int:
        return len(self.knobs)

    @property
    def bounds(self) -> Tuple[int, ...]:
        return tuple(k.cardinality for k in self.knobs)

    def schema_fingerprint(self) -> str:
        payload = {
            "version": FP8_SCHEDULE_VERSION,
            "arch": self.target_hw.arch,
            "a_format": self.a_format,
            "b_format": self.b_format,
            "scale_granularity": self.scale_granularity,
            "epilogue_mode": self.epilogue_mode,
            "knobs": [k.to_dict() for k in self.knobs],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]

    def default_config(self) -> FP8GemmConfig:
        use_ldm = bool(self.target_hw.supports_fp8_mma and self.target_hw.supports_ldmatrix)
        stages = 2 if self.target_hw.supports_cp_async else 1
        return FP8GemmConfig(
            BM=64,
            BN=64,
            BK=64,
            warps_m=2,
            warps_n=2,
            pipe_stages=stages,
            smem_swizzle=True,
            use_ldmatrix=use_ldm,
            vec_load_bits=128,
            a_format=self.a_format,
            b_format=self.b_format,
            scale_granularity=self.scale_granularity,
            epilogue_mode=self.epilogue_mode,
            amax_eps=self.amax_eps,
        )

    def default_vector(self) -> Tuple[int, ...]:
        return self.pack(self.default_config())

    def pack(self, cfg: FP8GemmConfig) -> Tuple[int, ...]:
        vals = {
            "BM": cfg.BM,
            "BN": cfg.BN,
            "BK": cfg.BK,
            "warps_m": cfg.warps_m,
            "warps_n": cfg.warps_n,
            "pipe_stages": cfg.pipe_stages,
            "smem_swizzle": bool(cfg.smem_swizzle),
            "use_ldmatrix": bool(cfg.use_ldmatrix),
            "vec_load_bits": cfg.vec_load_bits,
        }
        coords: List[int] = []
        for k in self.knobs:
            v = vals[k.name]
            if v not in k.choices:
                raise ValueError(f"Knob {k.name!r} value {v!r} not in {k.choices}")
            coords.append(k.choices.index(v))
        return tuple(coords)

    def unpack(self, q: Sequence[int]) -> FP8GemmConfig:
        if len(q) != self.num_coords:
            raise ValueError(f"Expected vector of length {self.num_coords}, got {len(q)}")
        decoded: Dict[str, Any] = {}
        for k, c in zip(self.knobs, q):
            ic = int(c)
            if ic < 0 or ic >= k.cardinality:
                raise ValueError(f"Coordinate {k.index} ({k.name})={ic} out of bounds [0, {k.cardinality})")
            decoded[k.name] = k.choices[ic]
        return FP8GemmConfig(
            BM=decoded["BM"],
            BN=decoded["BN"],
            BK=decoded["BK"],
            warps_m=decoded["warps_m"],
            warps_n=decoded["warps_n"],
            pipe_stages=decoded["pipe_stages"],
            smem_swizzle=decoded["smem_swizzle"],
            use_ldmatrix=decoded["use_ldmatrix"],
            vec_load_bits=decoded["vec_load_bits"],
            a_format=self.a_format,
            b_format=self.b_format,
            scale_granularity=self.scale_granularity,
            epilogue_mode=self.epilogue_mode,
            amax_eps=self.amax_eps,
        )

    def canonicalize(self, q: Sequence[int]) -> Tuple[int, ...]:
        """Deterministically canonicalise schedule vector `q`.

        - Clamps coordinates into knob bounds.
        - Zeroes conditionally inactive coordinates:
          * On targets without native FP8 MMA (or without `ldmatrix`),
            `use_ldmatrix` is inactive in the portable LUT/decode branch and
            canonicalises to `False` (index 0).
          * On targets without `cp.async` (`<sm_80`), multi-stage async
            pipelining is inactive so `pipe_stages` canonicalises to `1` (index 0).
        Guaranteed idempotent: `canonicalize(canonicalize(q)) == canonicalize(q)`.
        """
        if len(q) != self.num_coords:
            raise ValueError(f"Expected vector of length {self.num_coords}, got {len(q)}")
        out = [max(0, min(k.cardinality - 1, int(c))) for k, c in zip(self.knobs, q)]
        if not (self.target_hw.supports_fp8_mma and self.target_hw.supports_ldmatrix):
            out[7] = 0  # use_ldmatrix = False
        if not self.target_hw.supports_cp_async:
            out[5] = 0  # pipe_stages = 1
        return tuple(out)

    def canonical_fingerprint(self, q: Sequence[int]) -> str:
        cq = self.canonicalize(q)
        payload = {
            "schema": self.schema_fingerprint(),
            "q": list(cq),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]

    def check_legality(
        self,
        q: Sequence[int],
        *,
        require_native_fp8: bool = False,
    ) -> FP8LegalityReport:
        cfg = self.unpack(q)
        return check_fp8_config_legality(
            cfg,
            target_hw=self.target_hw,
            require_native_fp8=require_native_fp8,
        )

    def enumerate_legal(self, *, require_native_fp8: bool = False) -> List[Tuple[int, ...]]:
        """Enumerate all distinct canonical legal schedule vectors for this schema."""
        seen = set()
        legal_vecs: List[Tuple[int, ...]] = []
        import itertools
        for raw_q in itertools.product(*(range(b) for b in self.bounds)):
            cq = self.canonicalize(raw_q)
            if cq in seen:
                continue
            seen.add(cq)
            if self.check_legality(cq, require_native_fp8=require_native_fp8).legal:
                legal_vecs.append(cq)
        return legal_vecs

    def sample_legal(
        self,
        n: int,
        *,
        seed: int = 0,
        require_native_fp8: bool = False,
    ) -> List[Tuple[int, ...]]:
        """Sample up to `n` distinct legal canonical schedule vectors deterministically."""
        all_legal = self.enumerate_legal(require_native_fp8=require_native_fp8)
        rng = random.Random(seed)
        if n >= len(all_legal):
            out = list(all_legal)
            rng.shuffle(out)
            return out
        return rng.sample(all_legal, n)


# ============================================================================
# 3. CUDA Code Generation Helpers (Exact FP8 Device Codec & Swizzle)
# ============================================================================

def _format_u32_lut_cpp(name: str, bits_lut: Sequence[int]) -> str:
    rows: List[str] = []
    for i in range(0, 256, 8):
        chunk = ", ".join(f"0x{bits_lut[j]:08X}u" for j in range(i, i + 8))
        rows.append(f"    {chunk},")
    return f"__device__ __constant__ uint32_t {name}[256] = {{\n" + "\n".join(rows) + "\n};\n"


def _emit_fp8_common_device_helpers() -> str:
    """Emit shared device helpers: exact 256-entry FP8 LUTs, bit-exact RNE
    saturating FP32->FP8 encoders (native PTX `cvt.rn.satfinite` on sm_89+,
    exact IEEE bit math on <sm_89), BF16 RNE encoder, and NaN-preserving `amax`
    warp/block/atomic reduction.
    """
    e4_lut = _format_u32_lut_cpp("BEAN_FP8_E4M3_F32_LUT", E4M3_F32_BITS_LUT)
    e5_lut = _format_u32_lut_cpp("BEAN_FP8_E5M2_F32_LUT", E5M2_F32_BITS_LUT)
    return f"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifndef BEAN_FP8_HELPERS_DEFINED
#define BEAN_FP8_HELPERS_DEFINED

{e4_lut}
{e5_lut}

__device__ __forceinline__ float bean_qnan_f32() {{
    return __uint_as_float(0x7FC00000u);
}}

__device__ __forceinline__ bool bean_scale_is_valid(float s) {{
    return isfinite(s) && (s > 0.0f);
}}

__device__ __forceinline__ float bean_decode_e4m3(uint8_t b) {{
    return __uint_as_float(BEAN_FP8_E4M3_F32_LUT[b]);
}}

__device__ __forceinline__ float bean_decode_e5m2(uint8_t b) {{
    return __uint_as_float(BEAN_FP8_E5M2_F32_LUT[b]);
}}

__device__ __forceinline__ uint8_t bean_encode_e4m3_sat_sw(float x) {{
    uint32_t bits = __float_as_uint(x);
    uint32_t sign = (bits >> 24) & 0x80u;
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return 0x7Fu;
    if (abs_bits >= 0x43E00000u) return (uint8_t)(sign | 0x7Eu);
    if (abs_bits <= 0x3A800000u) return (uint8_t)sign;
    if (abs_bits < 0x3C800000u) {{
        int fp32_exp = (int)(abs_bits >> 23) - 127;
        uint32_t sig = (1u << 23) | (abs_bits & 0x7FFFFFu);
        uint32_t shift = (uint32_t)(14 - fp32_exp);
        uint32_t q = sig >> shift;
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem = sig & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (q & 1u))) q += 1u;
        return (uint8_t)(sign | q);
    }}
    uint32_t exp_shifted = abs_bits - (120u << 23);
    uint32_t q = exp_shifted >> 20;
    uint32_t rem = exp_shifted & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) q += 1u;
    if (q > 0x7Eu) q = 0x7Eu;
    return (uint8_t)(sign | q);
}}

__device__ __forceinline__ uint8_t bean_encode_e5m2_sat_sw(float x) {{
    uint32_t bits = __float_as_uint(x);
    uint32_t sign = (bits >> 24) & 0x80u;
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return 0x7Fu;
    if (abs_bits >= 0x47600000u) return (uint8_t)(sign | 0x7Bu);
    if (abs_bits <= 0x37000000u) return (uint8_t)sign;
    if (abs_bits < 0x38800000u) {{
        int fp32_exp = (int)(abs_bits >> 23) - 127;
        uint32_t sig = (1u << 23) | (abs_bits & 0x7FFFFFu);
        uint32_t shift = (uint32_t)(7 - fp32_exp);
        uint32_t q = sig >> shift;
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem = sig & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (q & 1u))) q += 1u;
        return (uint8_t)(sign | q);
    }}
    uint32_t exp_shifted = abs_bits - (112u << 23);
    uint32_t q = exp_shifted >> 21;
    uint32_t rem = exp_shifted & 0x1FFFFFu;
    if (rem > 0x100000u || (rem == 0x100000u && (q & 1u))) q += 1u;
    if (q > 0x7Bu) q = 0x7Bu;
    return (uint8_t)(sign | q);
}}

__device__ __forceinline__ uint16_t bean_encode_e4m3x2_sat(float lo, float hi) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return (uint16_t)bean_encode_e4m3_sat_sw(lo) | ((uint16_t)bean_encode_e4m3_sat_sw(hi) << 8);
#endif
}}

__device__ __forceinline__ uint16_t bean_encode_e5m2x2_sat(float lo, float hi) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return (uint16_t)bean_encode_e5m2_sat_sw(lo) | ((uint16_t)bean_encode_e5m2_sat_sw(hi) << 8);
#endif
}}

__device__ __forceinline__ uint32_t bean_encode_e4m3x4_sat(float f0, float f1, float f2, float f3) {{
    uint16_t lo = bean_encode_e4m3x2_sat(f0, f1);
    uint16_t hi = bean_encode_e4m3x2_sat(f2, f3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}}

__device__ __forceinline__ uint32_t bean_encode_e5m2x4_sat(float f0, float f1, float f2, float f3) {{
    uint16_t lo = bean_encode_e5m2x2_sat(f0, f1);
    uint16_t hi = bean_encode_e5m2x2_sat(f2, f3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}}

__device__ __forceinline__ uint16_t bean_f32_to_bf16_rne(float x) {{
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7FFFu + lsb;
    return (uint16_t)(rounded >> 16);
}}

__device__ __forceinline__ float bean_amax_combine(float a, float b) {{
    if (isnan(a) || isnan(b)) return bean_qnan_f32();
    return fmaxf(a, b);
}}

__device__ __forceinline__ float bean_warp_reduce_amax(float v) {{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {{
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
        v = bean_amax_combine(v, other);
    }}
    return v;
}}

__device__ __forceinline__ void bean_atomic_max_nonneg_f32(float* addr, float val) {{
    uint32_t bits = isnan(val) ? 0x7FC00000u : __float_as_uint(fabsf(val));
    atomicMax(reinterpret_cast<uint32_t*>(addr), bits);
}}

#endif // BEAN_FP8_HELPERS_DEFINED
"""


def _swizzle_expr_cpp(bk: int, enabled: bool) -> str:
    """Bank-conflict-free 16-byte chunk XOR swizzle bijection for `BK in {32, 64, 128}`."""
    if not enabled:
        return "chunk"
    if bk == 32:
        return "(chunk ^ ((row >> 2) & 1))"
    if bk == 64:
        return "(chunk ^ ((row >> 1) & 3))"
    if bk == 128:
        return "(chunk ^ (row & 7))"
    raise ValueError(f"Unsupported BK={bk}")


# ============================================================================
# 4. FP8 Tensor Core GEMM CUDA Emitter (`emit_fp8_gemm_cuda`)
# ============================================================================

def emit_fp8_gemm_cuda(
    cfg: FP8GemmConfig,
    name: str = "bean_fp8_tc_gemm",
    *,
    target_hw: Optional[Union[str, GpuHardwareInfo]] = None,
    require_native_fp8: bool = False,
) -> str:
    """Emit a self-contained, zero-spill CUDA FP8 Tensor Core GEMM kernel + host launcher.

    Features:
      - Native `sm_89` / `sm_90a` `mma.sync.aligned.m16n8k32.row.col.f32.{a_fmt}.{b_fmt}.f32`
        with optional `ldmatrix.sync.aligned.m8n8.{x4,x2}` and bank-conflict-free XOR SMEM swizzle.
      - Bit-faithful portable `<sm_89` FP8 LUT/decode FMA fallback sharing the exact same
        tile geometry, SMEM swizzle, pipeline, scaling, and epilogue.
      - Multi-stage `cp.async.cg.shared.global` pipeline (`pipe_stages in {1, 2, 3}`) on `sm_80+`
        with 128-bit `uint4` vectorised global loads and irregular-shape zero-padding.
      - All 4 scale granularities (`tensor`, `row`, `block_1x128`, `block_128x128`) with strict
        invalid-scale NaN propagation (never silently clamps `scale <= 0`, `NaN`, or `Inf`).
      - All 5 epilogue modes (`f32`, `bf16`, `fp8_e4m3_static`, `fp8_e4m3_dynamic_amax`,
        `fp8_e5m2_dynamic_amax`) with packed 4xFP8 (`uint32_t`) / 16xFP8 (`uint4`) coalesced
        global stores and fused warp+SMEM+atomic `amax` reduction.
    """
    report = check_fp8_config_legality(
        cfg,
        target_hw=target_hw,
        require_native_fp8=require_native_fp8,
    )
    if not report.legal:
        reasons = "; ".join(f"{r.code}: {r.message}" for r in report.rejections)
        raise ValueError(f"Illegal FP8GemmConfig for {name}: {reasons}")

    BM, BN, BK = cfg.BM, cfg.BN, cfg.BK
    WM, WN = cfg.warps_m, cfg.warps_n
    NUM_WARPS = cfg.num_warps
    NUM_THREADS = cfg.num_threads
    WARP_M = cfg.warp_m
    WARP_N = cfg.warp_n
    MMA_M = cfg.mma_m_iters
    MMA_N = cfg.mma_n_iters
    MMA_K = cfg.mma_k_iters
    STAGES = cfg.pipe_stages
    SMEM_BYTES = cfg.smem_bytes_required()
    A_FMT = cfg.a_format
    B_FMT = cfg.b_format
    GRAN = cfg.scale_granularity
    EPI = cfg.epilogue_mode
    SWIZZLE_EXPR = _swizzle_expr_cpp(BK, cfg.smem_swizzle)
    CHUNKS_K = BK // 16
    K_TILES_PER_128 = 128 // BK

    a_decode_fn = "bean_decode_e4m3" if A_FMT == "e4m3" else "bean_decode_e5m2"
    b_decode_fn = "bean_decode_e4m3" if B_FMT == "e4m3" else "bean_decode_e5m2"
    mma_ptx = f"mma.sync.aligned.m16n8k32.row.col.f32.{A_FMT}.{B_FMT}.f32"

    # Output pointer C type
    if EPI == "f32":
        out_ptr_type = "float*"
    elif EPI == "bf16":
        out_ptr_type = "uint16_t*"
    else:
        out_ptr_type = "uint8_t*"

    # Global-to-SMEM load helper
    use_vec128 = cfg.vec_load_bits == 128
    use_async = STAGES >= 2
    load_tile_body = f"""
__device__ __forceinline__ int {name}_swizzle_chunk(int row, int chunk) {{
    return {SWIZZLE_EXPR};
}}

template<int ROWS>
__device__ __forceinline__ void {name}_load_tile(
    uint8_t* __restrict__ smem_dst,
    const uint8_t* __restrict__ gmem_src,
    int row_base,
    int k_base,
    int max_rows,
    int K,
    int tid)
{{
    constexpr int TOTAL_CHUNKS = ROWS * {CHUNKS_K};
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += {NUM_THREADS}) {{
        const int r = idx / {CHUNKS_K};
        const int c = idx % {CHUNKS_K};
        const int sc = {name}_swizzle_chunk(r, c);
        uint8_t* dst16 = smem_dst + r * {BK} + sc * 16;
        const int gr = row_base + r;
        const int gk = k_base + c * 16;
        if (gr < max_rows && gk + 16 <= K) {{
            const uint8_t* src16 = gmem_src + (size_t)gr * (size_t)K + (size_t)gk;
            const bool aligned16 = ((((uintptr_t)src16) & 15u) == 0u);
            if ({'true' if use_vec128 else 'false'} && aligned16) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && ({1 if use_async else 0})
                uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst16));
                asm volatile(
                    "cp.async.cg.shared.global [%0], [%1], 16;\\n"
                    :: "r"(smem_addr), "l"(src16) : "memory"
                );
#else
                *reinterpret_cast<uint4*>(dst16) = *reinterpret_cast<const uint4*>(src16);
#endif
            }} else {{
                const bool aligned4 = ((((uintptr_t)src16) & 3u) == 0u);
                if (aligned4) {{
                    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src16);
                    uint32_t* d4 = reinterpret_cast<uint32_t*>(dst16);
                    d4[0] = s4[0];
                    d4[1] = s4[1];
                    d4[2] = s4[2];
                    d4[3] = s4[3];
                }} else {{
                    #pragma unroll
                    for (int b = 0; b < 16; ++b) dst16[b] = src16[b];
                }}
            }}
        }} else if (gr < max_rows && gk < K) {{
            const uint8_t* src = gmem_src + (size_t)gr * (size_t)K + (size_t)gk;
            const int valid = K - gk;
            #pragma unroll
            for (int b = 0; b < 16; ++b) {{
                dst16[b] = (b < valid) ? src[b] : 0u;
            }}
        }} else {{
            *reinterpret_cast<uint4*>(dst16) = make_uint4(0u, 0u, 0u, 0u);
        }}
    }}
}}
"""

    # Native sm_89+ fragment load snippet (ldmatrix vs direct SMEM)
    if cfg.use_ldmatrix:
        sm89_load_a = f"""
                const int a_r = warp_m_off + mi * 16 + (lane & 15);
                const int a_c = (k_base >> 4) + (lane >> 4);
                const int a_sc = {name}_swizzle_chunk(a_r, a_c);
                uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(cur_A + a_r * {BK} + a_sc * 16));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(a_addr)
                );"""
        sm89_load_b = f"""
                const int b_r = warp_n_off + ni * 8 + (lane & 7);
                const int b_c = (k_base >> 4) + ((lane >> 3) & 1);
                const int b_sc = {name}_swizzle_chunk(b_r, b_c);
                uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(cur_B + b_r * {BK} + b_sc * 16));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%0, %1}}, [%2];"
                    : "=r"(b0), "=r"(b1)
                    : "r"(b_addr)
                );"""
    else:
        sm89_load_a = f"""
                const int r0 = warp_m_off + mi * 16 + gid;
                const int r1 = r0 + 8;
                const int c0 = k_base >> 4;
                const int c1 = c0 + 1;
                const int off_in_16 = tid4 * 4;
                a0 = *reinterpret_cast<const uint32_t*>(cur_A + r0 * {BK} + {name}_swizzle_chunk(r0, c0) * 16 + off_in_16);
                a1 = *reinterpret_cast<const uint32_t*>(cur_A + r1 * {BK} + {name}_swizzle_chunk(r1, c0) * 16 + off_in_16);
                a2 = *reinterpret_cast<const uint32_t*>(cur_A + r0 * {BK} + {name}_swizzle_chunk(r0, c1) * 16 + off_in_16);
                a3 = *reinterpret_cast<const uint32_t*>(cur_A + r1 * {BK} + {name}_swizzle_chunk(r1, c1) * 16 + off_in_16);"""
        sm89_load_b = f"""
                const int br = warp_n_off + ni * 8 + gid;
                const int c0 = k_base >> 4;
                const int c1 = c0 + 1;
                const int off_in_16 = tid4 * 4;
                b0 = *reinterpret_cast<const uint32_t*>(cur_B + br * {BK} + {name}_swizzle_chunk(br, c0) * 16 + off_in_16);
                b1 = *reinterpret_cast<const uint32_t*>(cur_B + br * {BK} + {name}_swizzle_chunk(br, c1) * 16 + off_in_16);"""

    # Accumulator target name (block scaling uses two-level mma_acc -> out_acc)
    acc_var = "mma_acc" if cfg.uses_block_scaling else "out_acc"

    compute_tile_body = f"""
        // Compute BK={BK} K-tile using m16n8k32 MMA (native sm_89+ or exact portable LUT FMA)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        #pragma unroll
        for (int ki = 0; ki < {MMA_K}; ++ki) {{
            const int k_base = ki * 32;
            uint32_t a_frags[{MMA_M}][4];
            #pragma unroll
            for (int mi = 0; mi < {MMA_M}; ++mi) {{
                uint32_t a0, a1, a2, a3;
{sm89_load_a}
                a_frags[mi][0] = a0;
                a_frags[mi][1] = a1;
                a_frags[mi][2] = a2;
                a_frags[mi][3] = a3;
            }}
            #pragma unroll
            for (int ni = 0; ni < {MMA_N}; ++ni) {{
                uint32_t b0, b1;
{sm89_load_b}
                #pragma unroll
                for (int mi = 0; mi < {MMA_M}; ++mi) {{
                    float d0 = {acc_var}[mi][ni][0];
                    float d1 = {acc_var}[mi][ni][1];
                    float d2 = {acc_var}[mi][ni][2];
                    float d3 = {acc_var}[mi][ni][3];
                    asm volatile(
                        "{mma_ptx} "
                        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b0), "r"(b1)
                    );
                    {acc_var}[mi][ni][0] = d0;
                    {acc_var}[mi][ni][1] = d1;
                    {acc_var}[mi][ni][2] = d2;
                    {acc_var}[mi][ni][3] = d3;
                }}
            }}
        }}
#else
        // Bit-faithful portable <sm_89 FP8 LUT/decode FP32-accumulated FMA branch
        for (int k_chunk = 0; k_chunk < {CHUNKS_K}; ++k_chunk) {{
            for (int sub4 = 0; sub4 < 16; sub4 += 4) {{
                uint32_t a_pack[{MMA_M}][2];
                #pragma unroll
                for (int mi = 0; mi < {MMA_M}; ++mi) {{
                    const int r0 = warp_m_off + mi * 16 + gid;
                    const int r1 = r0 + 8;
                    const int sc0 = {name}_swizzle_chunk(r0, k_chunk);
                    const int sc1 = {name}_swizzle_chunk(r1, k_chunk);
                    a_pack[mi][0] = *reinterpret_cast<const uint32_t*>(cur_A + r0 * {BK} + sc0 * 16 + sub4);
                    a_pack[mi][1] = *reinterpret_cast<const uint32_t*>(cur_A + r1 * {BK} + sc1 * 16 + sub4);
                }}
                #pragma unroll
                for (int ni = 0; ni < {MMA_N}; ++ni) {{
                    const int c0 = warp_n_off + ni * 8 + tid4 * 2;
                    const int c1 = c0 + 1;
                    const int scb0 = {name}_swizzle_chunk(c0, k_chunk);
                    const int scb1 = {name}_swizzle_chunk(c1, k_chunk);
                    const uint32_t b_p0 = *reinterpret_cast<const uint32_t*>(cur_B + c0 * {BK} + scb0 * 16 + sub4);
                    const uint32_t b_p1 = *reinterpret_cast<const uint32_t*>(cur_B + c1 * {BK} + scb1 * 16 + sub4);
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {{
                        const float bc0 = {b_decode_fn}((uint8_t)((b_p0 >> (s * 8)) & 0xFFu));
                        const float bc1 = {b_decode_fn}((uint8_t)((b_p1 >> (s * 8)) & 0xFFu));
                        #pragma unroll
                        for (int mi = 0; mi < {MMA_M}; ++mi) {{
                            const float ar0 = {a_decode_fn}((uint8_t)((a_pack[mi][0] >> (s * 8)) & 0xFFu));
                            const float ar1 = {a_decode_fn}((uint8_t)((a_pack[mi][1] >> (s * 8)) & 0xFFu));
                            {acc_var}[mi][ni][0] = fmaf(ar0, bc0, {acc_var}[mi][ni][0]);
                            {acc_var}[mi][ni][1] = fmaf(ar0, bc1, {acc_var}[mi][ni][1]);
                            {acc_var}[mi][ni][2] = fmaf(ar1, bc0, {acc_var}[mi][ni][2]);
                            {acc_var}[mi][ni][3] = fmaf(ar1, bc1, {acc_var}[mi][ni][3]);
                        }}
                    }}
                }}
            }}
        }}
#endif
"""

    # Block-scale flush at 128-K boundaries
    if GRAN == "block_1x128":
        block_scale_flush = f"""
        if ((((kt + 1) % {K_TILES_PER_128}) == 0) || (kt == num_k_tiles - 1)) {{
            const int kb = kt / {K_TILES_PER_128};
            const int k_blocks = (K + 127) >> 7;
            #pragma unroll
            for (int mi = 0; mi < {MMA_M}; ++mi) {{
                const int gr0 = block_m + warp_m_off + mi * 16 + gid;
                const int gr1 = gr0 + 8;
                const float sa0 = (gr0 < M) ? scale_a[(size_t)gr0 * (size_t)k_blocks + (size_t)kb] : 1.0f;
                const float sa1 = (gr1 < M) ? scale_a[(size_t)gr1 * (size_t)k_blocks + (size_t)kb] : 1.0f;
                const bool sa0_ok = bean_scale_is_valid(sa0);
                const bool sa1_ok = bean_scale_is_valid(sa1);
                #pragma unroll
                for (int ni = 0; ni < {MMA_N}; ++ni) {{
                    const int gc0 = block_n + warp_n_off + ni * 8 + tid4 * 2;
                    const int gc1 = gc0 + 1;
                    const float sb0 = (gc0 < N) ? scale_b[(size_t)gc0 * (size_t)k_blocks + (size_t)kb] : 1.0f;
                    const float sb1 = (gc1 < N) ? scale_b[(size_t)gc1 * (size_t)k_blocks + (size_t)kb] : 1.0f;
                    const bool sb0_ok = bean_scale_is_valid(sb0);
                    const bool sb1_ok = bean_scale_is_valid(sb1);
                    out_acc[mi][ni][0] = (sa0_ok && sb0_ok) ? fmaf(mma_acc[mi][ni][0], sa0 * sb0, out_acc[mi][ni][0]) : bean_qnan_f32();
                    out_acc[mi][ni][1] = (sa0_ok && sb1_ok) ? fmaf(mma_acc[mi][ni][1], sa0 * sb1, out_acc[mi][ni][1]) : bean_qnan_f32();
                    out_acc[mi][ni][2] = (sa1_ok && sb0_ok) ? fmaf(mma_acc[mi][ni][2], sa1 * sb0, out_acc[mi][ni][2]) : bean_qnan_f32();
                    out_acc[mi][ni][3] = (sa1_ok && sb1_ok) ? fmaf(mma_acc[mi][ni][3], sa1 * sb1, out_acc[mi][ni][3]) : bean_qnan_f32();
                    mma_acc[mi][ni][0] = 0.0f;
                    mma_acc[mi][ni][1] = 0.0f;
                    mma_acc[mi][ni][2] = 0.0f;
                    mma_acc[mi][ni][3] = 0.0f;
                }}
            }}
        }}
"""
    elif GRAN == "block_128x128":
        block_scale_flush = f"""
        if ((((kt + 1) % {K_TILES_PER_128}) == 0) || (kt == num_k_tiles - 1)) {{
            const int kb = kt / {K_TILES_PER_128};
            const int k_blocks = (K + 127) >> 7;
            #pragma unroll
            for (int mi = 0; mi < {MMA_M}; ++mi) {{
                const int gr0 = block_m + warp_m_off + mi * 16 + gid;
                const int gr1 = gr0 + 8;
                const float sa0 = (gr0 < M) ? scale_a[(size_t)(gr0 >> 7) * (size_t)k_blocks + (size_t)kb] : 1.0f;
                const float sa1 = (gr1 < M) ? scale_a[(size_t)(gr1 >> 7) * (size_t)k_blocks + (size_t)kb] : 1.0f;
                const bool sa0_ok = bean_scale_is_valid(sa0);
                const bool sa1_ok = bean_scale_is_valid(sa1);
                #pragma unroll
                for (int ni = 0; ni < {MMA_N}; ++ni) {{
                    const int gc0 = block_n + warp_n_off + ni * 8 + tid4 * 2;
                    const int gc1 = gc0 + 1;
                    const float sb0 = (gc0 < N) ? scale_b[(size_t)(gc0 >> 7) * (size_t)k_blocks + (size_t)kb] : 1.0f;
                    const float sb1 = (gc1 < N) ? scale_b[(size_t)(gc1 >> 7) * (size_t)k_blocks + (size_t)kb] : 1.0f;
                    const bool sb0_ok = bean_scale_is_valid(sb0);
                    const bool sb1_ok = bean_scale_is_valid(sb1);
                    out_acc[mi][ni][0] = (sa0_ok && sb0_ok) ? fmaf(mma_acc[mi][ni][0], sa0 * sb0, out_acc[mi][ni][0]) : bean_qnan_f32();
                    out_acc[mi][ni][1] = (sa0_ok && sb1_ok) ? fmaf(mma_acc[mi][ni][1], sa0 * sb1, out_acc[mi][ni][1]) : bean_qnan_f32();
                    out_acc[mi][ni][2] = (sa1_ok && sb0_ok) ? fmaf(mma_acc[mi][ni][2], sa1 * sb0, out_acc[mi][ni][2]) : bean_qnan_f32();
                    out_acc[mi][ni][3] = (sa1_ok && sb1_ok) ? fmaf(mma_acc[mi][ni][3], sa1 * sb1, out_acc[mi][ni][3]) : bean_qnan_f32();
                    mma_acc[mi][ni][0] = 0.0f;
                    mma_acc[mi][ni][1] = 0.0f;
                    mma_acc[mi][ni][2] = 0.0f;
                    mma_acc[mi][ni][3] = 0.0f;
                }}
            }}
        }}
"""
    else:
        block_scale_flush = ""

    # Pipeline loop (1, 2, or 3 stages)
    if STAGES == 1:
        k_loop_code = f"""
    for (int kt = 0; kt < num_k_tiles; ++kt) {{
        uint8_t* cur_A = smem_A_base;
        uint8_t* cur_B = smem_B_base;
        {name}_load_tile<{BM}>(cur_A, A, block_m, kt * {BK}, M, K, tid);
        {name}_load_tile<{BN}>(cur_B, B, block_n, kt * {BK}, N, K, tid);
        __syncthreads();
{compute_tile_body}
{block_scale_flush}
        __syncthreads();
    }}
"""
    else:
        wait_in_flight = STAGES - 1
        k_loop_code = f"""
    const int prologue_tiles = (num_k_tiles < {wait_in_flight}) ? num_k_tiles : {wait_in_flight};
    for (int p = 0; p < prologue_tiles; ++p) {{
        {name}_load_tile<{BM}>(smem_A_base + (size_t)p * STAGE_BYTES, A, block_m, p * {BK}, M, K, tid);
        {name}_load_tile<{BN}>(smem_B_base + (size_t)p * STAGE_BYTES, B, block_n, p * {BK}, N, K, tid);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\\n" ::: "memory");
#endif
    }}
    for (int kt = 0; kt < num_k_tiles; ++kt) {{
        const int prefetch_kt = kt + {wait_in_flight};
        if (prefetch_kt < num_k_tiles) {{
            const int pst = prefetch_kt % {STAGES};
            {name}_load_tile<{BM}>(smem_A_base + (size_t)pst * STAGE_BYTES, A, block_m, prefetch_kt * {BK}, M, K, tid);
            {name}_load_tile<{BN}>(smem_B_base + (size_t)pst * STAGE_BYTES, B, block_n, prefetch_kt * {BK}, N, K, tid);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\\n" ::: "memory");
            asm volatile("cp.async.wait_group {wait_in_flight};\\n" ::: "memory");
#endif
        }} else {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 0;\\n" ::: "memory");
#endif
        }}
        __syncthreads();
        const int cst = kt % {STAGES};
        const uint8_t* cur_A = smem_A_base + (size_t)cst * STAGE_BYTES;
        const uint8_t* cur_B = smem_B_base + (size_t)cst * STAGE_BYTES;
{compute_tile_body}
{block_scale_flush}
        __syncthreads();
    }}
"""

    # Post-K scaling (tensor or row)
    if GRAN == "tensor":
        post_scale_code = f"""
    const float g_sa = scale_a[0];
    const float g_sb = scale_b[0];
    const bool g_scale_ok = bean_scale_is_valid(g_sa) && bean_scale_is_valid(g_sb);
    const float g_scale_prod = g_scale_ok ? (g_sa * g_sb) : bean_qnan_f32();
    #pragma unroll
    for (int mi = 0; mi < {MMA_M}; ++mi) {{
        #pragma unroll
        for (int ni = 0; ni < {MMA_N}; ++ni) {{
            out_acc[mi][ni][0] = g_scale_ok ? (out_acc[mi][ni][0] * g_scale_prod) : bean_qnan_f32();
            out_acc[mi][ni][1] = g_scale_ok ? (out_acc[mi][ni][1] * g_scale_prod) : bean_qnan_f32();
            out_acc[mi][ni][2] = g_scale_ok ? (out_acc[mi][ni][2] * g_scale_prod) : bean_qnan_f32();
            out_acc[mi][ni][3] = g_scale_ok ? (out_acc[mi][ni][3] * g_scale_prod) : bean_qnan_f32();
        }}
    }}
"""
    elif GRAN == "row":
        post_scale_code = f"""
    #pragma unroll
    for (int mi = 0; mi < {MMA_M}; ++mi) {{
        const int gr0 = block_m + warp_m_off + mi * 16 + gid;
        const int gr1 = gr0 + 8;
        const float sa0 = (gr0 < M) ? scale_a[gr0] : 1.0f;
        const float sa1 = (gr1 < M) ? scale_a[gr1] : 1.0f;
        const bool sa0_ok = bean_scale_is_valid(sa0);
        const bool sa1_ok = bean_scale_is_valid(sa1);
        #pragma unroll
        for (int ni = 0; ni < {MMA_N}; ++ni) {{
            const int gc0 = block_n + warp_n_off + ni * 8 + tid4 * 2;
            const int gc1 = gc0 + 1;
            const float sb0 = (gc0 < N) ? scale_b[gc0] : 1.0f;
            const float sb1 = (gc1 < N) ? scale_b[gc1] : 1.0f;
            const bool sb0_ok = bean_scale_is_valid(sb0);
            const bool sb1_ok = bean_scale_is_valid(sb1);
            out_acc[mi][ni][0] = (sa0_ok && sb0_ok) ? (out_acc[mi][ni][0] * (sa0 * sb0)) : bean_qnan_f32();
            out_acc[mi][ni][1] = (sa0_ok && sb1_ok) ? (out_acc[mi][ni][1] * (sa0 * sb1)) : bean_qnan_f32();
            out_acc[mi][ni][2] = (sa1_ok && sb0_ok) ? (out_acc[mi][ni][2] * (sa1 * sb0)) : bean_qnan_f32();
            out_acc[mi][ni][3] = (sa1_ok && sb1_ok) ? (out_acc[mi][ni][3] * (sa1 * sb1)) : bean_qnan_f32();
        }}
    }}
"""
    else:
        post_scale_code = ""

    # Fused amax reduction snippet (always supported when amax_out != nullptr, mandatory in dynamic_amax modes)
    amax_reduce_code = f"""
    if (amax_out != nullptr) {{
        float local_amax = 0.0f;
        #pragma unroll
        for (int mi = 0; mi < {MMA_M}; ++mi) {{
            const int gr0 = block_m + warp_m_off + mi * 16 + gid;
            const int gr1 = gr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < {MMA_N}; ++ni) {{
                const int gc0 = block_n + warp_n_off + ni * 8 + tid4 * 2;
                const int gc1 = gc0 + 1;
                if (gr0 < M && gc0 < N) local_amax = bean_amax_combine(local_amax, fabsf(out_acc[mi][ni][0]));
                if (gr0 < M && gc1 < N) local_amax = bean_amax_combine(local_amax, fabsf(out_acc[mi][ni][1]));
                if (gr1 < M && gc0 < N) local_amax = bean_amax_combine(local_amax, fabsf(out_acc[mi][ni][2]));
                if (gr1 < M && gc1 < N) local_amax = bean_amax_combine(local_amax, fabsf(out_acc[mi][ni][3]));
            }}
        }}
        float warp_amax = bean_warp_reduce_amax(local_amax);
        if (lane == 0) {{
            smem_amax[warp_id] = warp_amax;
        }}
        __syncthreads();
        if (warp_id == 0) {{
            float v = (lane < {NUM_WARPS}) ? smem_amax[lane] : 0.0f;
            float block_amax = bean_warp_reduce_amax(v);
            if (lane == 0) {{
                bean_atomic_max_nonneg_f32(amax_out, block_amax);
            }}
        }}
    }}
"""

    # Epilogue stores
    if EPI == "f32":
        epilogue_code = f"""
    #pragma unroll
    for (int mi = 0; mi < {MMA_M}; ++mi) {{
        const int gr0 = block_m + warp_m_off + mi * 16 + gid;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < {MMA_N}; ++ni) {{
            const int gc0 = block_n + warp_n_off + ni * 8 + tid4 * 2;
            const int gc1 = gc0 + 1;
            if (gr0 < M) {{
                if (gc0 < N) D[(size_t)gr0 * (size_t)N + (size_t)gc0] = out_acc[mi][ni][0];
                if (gc1 < N) D[(size_t)gr0 * (size_t)N + (size_t)gc1] = out_acc[mi][ni][1];
            }}
            if (gr1 < M) {{
                if (gc0 < N) D[(size_t)gr1 * (size_t)N + (size_t)gc0] = out_acc[mi][ni][2];
                if (gc1 < N) D[(size_t)gr1 * (size_t)N + (size_t)gc1] = out_acc[mi][ni][3];
            }}
        }}
    }}
"""
    elif EPI == "bf16":
        epilogue_code = f"""
    #pragma unroll 1
    for (int mi = 0; mi < {MMA_M}; ++mi) {{
        const int gr0 = block_m + warp_m_off + mi * 16 + gid;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < {MMA_N}; ++ni) {{
            const int gc0 = block_n + warp_n_off + ni * 8 + tid4 * 2;
            const uint16_t b0 = bean_f32_to_bf16_rne(out_acc[mi][ni][0]);
            const uint16_t b1 = bean_f32_to_bf16_rne(out_acc[mi][ni][1]);
            const uint16_t b2 = bean_f32_to_bf16_rne(out_acc[mi][ni][2]);
            const uint16_t b3 = bean_f32_to_bf16_rne(out_acc[mi][ni][3]);
            if (gr0 < M) {{
                uint16_t* dst0 = D + (size_t)gr0 * (size_t)N + (size_t)gc0;
                if (gc0 + 1 < N && ((((uintptr_t)dst0) & 3u) == 0u)) {{
                    *reinterpret_cast<uint32_t*>(dst0) = (uint32_t)b0 | ((uint32_t)b1 << 16);
                }} else {{
                    if (gc0 < N) dst0[0] = b0;
                    if (gc0 + 1 < N) dst0[1] = b1;
                }}
            }}
            if (gr1 < M) {{
                uint16_t* dst1 = D + (size_t)gr1 * (size_t)N + (size_t)gc0;
                if (gc0 + 1 < N && ((((uintptr_t)dst1) & 3u) == 0u)) {{
                    *reinterpret_cast<uint32_t*>(dst1) = (uint32_t)b2 | ((uint32_t)b3 << 16);
                }} else {{
                    if (gc0 < N) dst1[0] = b2;
                    if (gc0 + 1 < N) dst1[1] = b3;
                }}
            }}
        }}
    }}
"""
    else:
        enc_x2_fn = "bean_encode_e5m2x2_sat" if EPI == "fp8_e5m2_dynamic_amax" else "bean_encode_e4m3x2_sat"
        epilogue_code = f"""
    // Packed FP8 epilogue via reused SMEM staging -> 16xFP8 (uint4) / 4xFP8 (uint32_t) coalesced stores
    const bool out_scale_ok = bean_scale_is_valid(out_scale);
    uint8_t* smem_out = smem_base;
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < {MMA_M}; ++mi) {{
        const int lr0 = warp_m_off + mi * 16 + gid;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < {MMA_N}; ++ni) {{
            const int lc0 = warp_n_off + ni * 8 + tid4 * 2;
            const float v0 = out_scale_ok ? (out_acc[mi][ni][0] * out_scale) : bean_qnan_f32();
            const float v1 = out_scale_ok ? (out_acc[mi][ni][1] * out_scale) : bean_qnan_f32();
            const float v2 = out_scale_ok ? (out_acc[mi][ni][2] * out_scale) : bean_qnan_f32();
            const float v3 = out_scale_ok ? (out_acc[mi][ni][3] * out_scale) : bean_qnan_f32();
            *reinterpret_cast<uint16_t*>(smem_out + lr0 * {BN} + lc0) = {enc_x2_fn}(v0, v1);
            *reinterpret_cast<uint16_t*>(smem_out + lr1 * {BN} + lc0) = {enc_x2_fn}(v2, v3);
        }}
    }}
    __syncthreads();

    // Coalesced global stores: 128-bit uint4 (16xFP8) -> 32-bit uint32_t (4xFP8) -> byte tail
    if ((block_n + {BN} <= N) && ((N & 15) == 0) && ((((uintptr_t)(D + (size_t)block_m * (size_t)N + (size_t)block_n)) & 15u) == 0u)) {{
        constexpr int VECS16 = ({BM} * {BN}) / 16;
        for (int idx = tid; idx < VECS16; idx += {NUM_THREADS}) {{
            const int r = idx / ({BN} / 16);
            const int c16 = (idx % ({BN} / 16)) * 16;
            const int gr = block_m + r;
            if (gr < M) {{
                *reinterpret_cast<uint4*>(D + (size_t)gr * (size_t)N + (size_t)(block_n + c16)) =
                    *reinterpret_cast<const uint4*>(smem_out + r * {BN} + c16);
            }}
        }}
    }} else if ((block_n + {BN} <= N) && ((N & 3) == 0) && ((((uintptr_t)(D + (size_t)block_m * (size_t)N + (size_t)block_n)) & 3u) == 0u)) {{
        constexpr int VECS4 = ({BM} * {BN}) / 4;
        for (int idx = tid; idx < VECS4; idx += {NUM_THREADS}) {{
            const int r = idx / ({BN} / 4);
            const int c4 = (idx % ({BN} / 4)) * 4;
            const int gr = block_m + r;
            if (gr < M) {{
                *reinterpret_cast<uint32_t*>(D + (size_t)gr * (size_t)N + (size_t)(block_n + c4)) =
                    *reinterpret_cast<const uint32_t*>(smem_out + r * {BN} + c4);
            }}
        }}
    }} else {{
        constexpr int TOTAL_ELEMS = {BM} * {BN};
        for (int idx = tid; idx < TOTAL_ELEMS; idx += {NUM_THREADS}) {{
            const int r = idx / {BN};
            const int c = idx % {BN};
            const int gr = block_m + r;
            const int gc = block_n + c;
            if (gr < M && gc < N) {{
                D[(size_t)gr * (size_t)N + (size_t)gc] = smem_out[r * {BN} + c];
            }}
        }}
    }}
"""

    mma_acc_decl = (
        f"    float mma_acc[{MMA_M}][{MMA_N}][4];\n"
        f"    #pragma unroll\n"
        f"    for (int mi = 0; mi < {MMA_M}; ++mi)\n"
        f"        #pragma unroll\n"
        f"        for (int ni = 0; ni < {MMA_N}; ++ni)\n"
        f"            mma_acc[mi][ni][0] = mma_acc[mi][ni][1] = mma_acc[mi][ni][2] = mma_acc[mi][ni][3] = 0.0f;\n"
        if cfg.uses_block_scaling
        else ""
    )

    return f"""// Auto-generated by Bean v0.4 (bean_fp8_tc.py)
// FP8 Tensor Core GEMM: BM={BM}, BN={BN}, BK={BK}, warps={WM}x{WN}, stages={STAGES},
// swizzle={cfg.smem_swizzle}, ldmatrix={cfg.use_ldmatrix}, vec_load_bits={cfg.vec_load_bits},
// dtypes={A_FMT}x{B_FMT}->f32, scale_granularity={GRAN}, epilogue={EPI}
{_emit_fp8_common_device_helpers()}

{load_tile_body}

extern "C" __global__ __launch_bounds__({NUM_THREADS})
void {name}(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    {out_ptr_type} __restrict__ D,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    float* __restrict__ amax_out,
    float out_scale,
    int M, int N, int K)
{{
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* smem_base = smem_raw;
    constexpr size_t STAGE_A_BYTES = (size_t)({BM} * {BK});
    constexpr size_t STAGE_B_BYTES = (size_t)({BN} * {BK});
    constexpr size_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;
    constexpr size_t AMAX_OFF = (({SMEM_BYTES} - 128) & ~15u);
    uint8_t* smem_A_base = smem_base;
    uint8_t* smem_B_base = smem_base + STAGE_A_BYTES;
    float* smem_amax = reinterpret_cast<float*>(smem_base + AMAX_OFF);

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int warp_m_idx = warp_id / {WN};
    const int warp_n_idx = warp_id % {WN};
    const int warp_m_off = warp_m_idx * {WARP_M};
    const int warp_n_off = warp_n_idx * {WARP_N};

    const int block_m = (int)blockIdx.y * {BM};
    const int block_n = (int)blockIdx.x * {BN};
    if (block_m >= M || block_n >= N) return;

    float out_acc[{MMA_M}][{MMA_N}][4];
    #pragma unroll
    for (int mi = 0; mi < {MMA_M}; ++mi) {{
        #pragma unroll
        for (int ni = 0; ni < {MMA_N}; ++ni) {{
            out_acc[mi][ni][0] = 0.0f;
            out_acc[mi][ni][1] = 0.0f;
            out_acc[mi][ni][2] = 0.0f;
            out_acc[mi][ni][3] = 0.0f;
        }}
    }}
{mma_acc_decl}
    const int num_k_tiles = (K + {BK} - 1) / {BK};
{k_loop_code}
{post_scale_code}
{amax_reduce_code}
{epilogue_code}
}}

extern "C" int launch_{name}(
    const uint8_t* A,
    const uint8_t* B,
    {out_ptr_type} D,
    const float* scale_a,
    const float* scale_b,
    float* amax_out,
    float out_scale,
    int M, int N, int K,
    int reset_amax,
    cudaStream_t stream)
{{
    if (M <= 0 || N <= 0) return 0;
    const size_t smem_bytes = {SMEM_BYTES}u;
    if (smem_bytes > 49152u) {{
        cudaError_t attr_err = cudaFuncSetAttribute(
            {name},
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes
        );
        if (attr_err != cudaSuccess) return (int)attr_err;
    }}
    if (amax_out != nullptr && reset_amax) {{
        cudaError_t mem_err = cudaMemsetAsync(amax_out, 0, sizeof(float), stream);
        if (mem_err != cudaSuccess) return (int)mem_err;
    }}
    dim3 grid((unsigned int)((N + {BN} - 1) / {BN}), (unsigned int)((M + {BM} - 1) / {BM}), 1u);
    dim3 block({NUM_THREADS}u, 1u, 1u);
    {name}<<<grid, block, smem_bytes, stream>>>(
        A, B, D, scale_a, scale_b, amax_out, out_scale, M, N, K
    );
    return (int)cudaGetLastError();
}}
"""


# ============================================================================
# 5. Fused FP8 Quantise & Dynamic `amax` CUDA Emitter (`emit_fp8_quantize_amax_cuda`)
# ============================================================================

def emit_fp8_quantize_amax_cuda(
    fmt: str = "e4m3",
    name: str = "bean_fp8_quantize_amax",
    *,
    eps: float = 1e-12,
    block_threads: int = 256,
) -> str:
    """Emit self-contained CUDA kernels for fused `amax` reduction, dynamic scaling
    (`scale = fp8_max / max(amax, eps)`), and packed 4xFP8 (`uint32_t`) / 16xFP8 (`uint4`)
    quantisation across all 4 granularities (`tensor`, `row`, `block_1x128`, `block_128x128`).
    """
    spec = get_fp8_spec(fmt)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    if block_threads not in (128, 256, 512):
        raise ValueError(f"block_threads must be 128, 256, or 512, got {block_threads}")

    num_warps = block_threads // 32
    enc_x4 = "bean_encode_e4m3x4_sat" if spec.name == "e4m3" else "bean_encode_e5m2x4_sat"
    enc_sw = "bean_encode_e4m3_sat_sw" if spec.name == "e4m3" else "bean_encode_e5m2_sat_sw"
    fp8_max = spec.max_finite

    return f"""// Auto-generated by Bean v0.4 (bean_fp8_tc.py)
// Fused FP8 Quantise & Dynamic amax Reduction (fmt={spec.name}, max={fp8_max}, eps={eps})
{_emit_fp8_common_device_helpers()}

// Pass 1 (per-tensor): Fused vectorised amax reduction (warp shuffle + SMEM + single atomicMax)
extern "C" __global__ __launch_bounds__({block_threads})
void {name}_reduce_amax_tensor(
    const float* __restrict__ X,
    float* __restrict__ amax_out,
    int64_t numel)
{{
    __shared__ float smem_amax[{num_warps}];
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t stride = (int64_t)gridDim.x * (int64_t){block_threads};
    const int64_t vec4_count = numel >> 2;
    const bool aligned16 = ((((uintptr_t)X) & 15u) == 0u);

    float local_amax = 0.0f;
    if (aligned16) {{
        const float4* X4 = reinterpret_cast<const float4*>(X);
        for (int64_t i = (int64_t)blockIdx.x * {block_threads} + tid; i < vec4_count; i += stride) {{
            float4 v = X4[i];
            local_amax = bean_amax_combine(local_amax, fabsf(v.x));
            local_amax = bean_amax_combine(local_amax, fabsf(v.y));
            local_amax = bean_amax_combine(local_amax, fabsf(v.z));
            local_amax = bean_amax_combine(local_amax, fabsf(v.w));
        }}
        for (int64_t i = (vec4_count << 2) + (int64_t)blockIdx.x * {block_threads} + tid; i < numel; i += stride) {{
            local_amax = bean_amax_combine(local_amax, fabsf(X[i]));
        }}
    }} else {{
        for (int64_t i = (int64_t)blockIdx.x * {block_threads} + tid; i < numel; i += stride) {{
            local_amax = bean_amax_combine(local_amax, fabsf(X[i]));
        }}
    }}

    float wmax = bean_warp_reduce_amax(local_amax);
    if (lane == 0) smem_amax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {{
        float v = (lane < {num_warps}) ? smem_amax[lane] : 0.0f;
        float bmax = bean_warp_reduce_amax(v);
        if (lane == 0) {{
            bean_atomic_max_nonneg_f32(amax_out, bmax);
        }}
    }}
}}

// Compute dynamic scale = fp8_max / max(amax, eps) and dequant_scale = max(amax, eps) / fp8_max
extern "C" __global__ __launch_bounds__(32)
void {name}_compute_scale_from_amax(
    const float* __restrict__ amax_in,
    float* __restrict__ q_scale_out,
    float* __restrict__ deq_scale_out,
    float eps)
{{
    if (threadIdx.x == 0 && blockIdx.x == 0) {{
        float a = amax_in[0];
        if (!isfinite(a) || a < 0.0f || !isfinite(eps) || eps <= 0.0f) {{
            if (q_scale_out != nullptr) q_scale_out[0] = bean_qnan_f32();
            if (deq_scale_out != nullptr) deq_scale_out[0] = bean_qnan_f32();
        }} else {{
            float denom = fmaxf(a, eps);
            float qs = {fp8_max}f / denom;
            if (q_scale_out != nullptr) q_scale_out[0] = qs;
            if (deq_scale_out != nullptr) deq_scale_out[0] = denom / {fp8_max}f;
        }}
    }}
}}

// Pass 2 (per-tensor): Packed 16xFP8 (uint4) / 4xFP8 (uint32_t) quantiser with strict invalid-scale NaN
extern "C" __global__ __launch_bounds__({block_threads})
void {name}_quantize_tensor_packed(
    const float* __restrict__ X,
    uint8_t* __restrict__ Y,
    const float* __restrict__ q_scale_ptr,
    int64_t numel)
{{
    const float qs = q_scale_ptr[0];
    const bool s_ok = bean_scale_is_valid(qs);
    const int64_t tid = (int64_t)blockIdx.x * {block_threads} + (int64_t)threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * (int64_t){block_threads};

    const bool aligned16 = ((((uintptr_t)X) & 15u) == 0u) && ((((uintptr_t)Y) & 15u) == 0u);
    const int64_t vec16 = numel >> 4;
    if (aligned16) {{
        const float4* X4 = reinterpret_cast<const float4*>(X);
        uint4* Y16 = reinterpret_cast<uint4*>(Y);
        for (int64_t i = tid; i < vec16; i += stride) {{
            float4 a = X4[i * 4 + 0];
            float4 b = X4[i * 4 + 1];
            float4 c = X4[i * 4 + 2];
            float4 d = X4[i * 4 + 3];
            uint4 packed;
            if (s_ok) {{
                packed.x = {enc_x4}(a.x * qs, a.y * qs, a.z * qs, a.w * qs);
                packed.y = {enc_x4}(b.x * qs, b.y * qs, b.z * qs, b.w * qs);
                packed.z = {enc_x4}(c.x * qs, c.y * qs, c.z * qs, c.w * qs);
                packed.w = {enc_x4}(d.x * qs, d.y * qs, d.z * qs, d.w * qs);
            }} else {{
                packed.x = packed.y = packed.z = packed.w = 0x7F7F7F7Fu;
            }}
            Y16[i] = packed;
        }}
        for (int64_t i = (vec16 << 4) + tid; i < numel; i += stride) {{
            float v = s_ok ? (X[i] * qs) : bean_qnan_f32();
            Y[i] = {enc_sw}(v);
        }}
    }} else {{
        const int64_t vec4 = numel >> 2;
        const bool aligned4 = ((((uintptr_t)Y) & 3u) == 0u);
        if (aligned4) {{
            uint32_t* Y4 = reinterpret_cast<uint32_t*>(Y);
            for (int64_t i = tid; i < vec4; i += stride) {{
                int64_t base = i << 2;
                if (s_ok) {{
                    Y4[i] = {enc_x4}(X[base] * qs, X[base + 1] * qs, X[base + 2] * qs, X[base + 3] * qs);
                }} else {{
                    Y4[i] = 0x7F7F7F7Fu;
                }}
            }}
            for (int64_t i = (vec4 << 2) + tid; i < numel; i += stride) {{
                Y[i] = s_ok ? {enc_sw}(X[i] * qs) : 0x7Fu;
            }}
        }} else {{
            for (int64_t i = tid; i < numel; i += stride) {{
                Y[i] = s_ok ? {enc_sw}(X[i] * qs) : 0x7Fu;
            }}
        }}
    }}
}}

// Single-pass fused per-row dynamic amax + packed 4xFP8 quantisation
extern "C" __global__ __launch_bounds__({block_threads})
void {name}_quantize_row_dynamic(
    const float* __restrict__ X,
    uint8_t* __restrict__ Y,
    float* __restrict__ q_scale_out,
    float* __restrict__ deq_scale_out,
    float* __restrict__ amax_out,
    int rows, int cols, float eps)
{{
    __shared__ float smem_amax[{num_warps}];
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* row_x = X + (size_t)r * (size_t)cols;
    uint8_t* row_y = Y + (size_t)r * (size_t)cols;

    float local_amax = 0.0f;
    for (int c = tid; c < cols; c += {block_threads}) {{
        local_amax = bean_amax_combine(local_amax, fabsf(row_x[c]));
    }}
    float wmax = bean_warp_reduce_amax(local_amax);
    if (lane == 0) smem_amax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {{
        float v = (lane < {num_warps}) ? smem_amax[lane] : 0.0f;
        float bmax = bean_warp_reduce_amax(v);
        if (lane == 0) smem_amax[0] = bmax;
    }}
    __syncthreads();
    const float rmax = smem_amax[0];
    const bool valid = isfinite(rmax) && (rmax >= 0.0f) && isfinite(eps) && (eps > 0.0f);
    const float denom = valid ? fmaxf(rmax, eps) : bean_qnan_f32();
    const float qs = valid ? ({fp8_max}f / denom) : bean_qnan_f32();
    if (tid == 0) {{
        if (amax_out != nullptr) amax_out[r] = rmax;
        if (q_scale_out != nullptr) q_scale_out[r] = qs;
        if (deq_scale_out != nullptr) deq_scale_out[r] = valid ? (denom / {fp8_max}f) : bean_qnan_f32();
    }}

    const int vec4 = cols >> 2;
    const bool aligned4 = ((((uintptr_t)row_y) & 3u) == 0u);
    if (aligned4) {{
        uint32_t* row_y4 = reinterpret_cast<uint32_t*>(row_y);
        for (int i = tid; i < vec4; i += {block_threads}) {{
            int c = i << 2;
            row_y4[i] = valid
                ? {enc_x4}(row_x[c] * qs, row_x[c + 1] * qs, row_x[c + 2] * qs, row_x[c + 3] * qs)
                : 0x7F7F7F7Fu;
        }}
        for (int c = (vec4 << 2) + tid; c < cols; c += {block_threads}) {{
            row_y[c] = valid ? {enc_sw}(row_x[c] * qs) : 0x7Fu;
        }}
    }} else {{
        for (int c = tid; c < cols; c += {block_threads}) {{
            row_y[c] = valid ? {enc_sw}(row_x[c] * qs) : 0x7Fu;
        }}
    }}
}}

// Single-pass fused DeepSeek-style 1x128 block dynamic amax + packed 4xFP8 quantisation
extern "C" __global__ __launch_bounds__(128)
void {name}_quantize_block_1x128_dynamic(
    const float* __restrict__ X,
    uint8_t* __restrict__ Y,
    float* __restrict__ q_scale_out,
    float* __restrict__ deq_scale_out,
    float* __restrict__ amax_out,
    int rows, int cols, float eps)
{{
    __shared__ float smem_amax[4];
    const int k_blocks = (cols + 127) >> 7;
    const int kb = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    if (r >= rows || kb >= k_blocks) return;

    const int tid = (int)threadIdx.x; // 0..127 -> 4 warps, 1 thread per element
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c = kb * 128 + tid;
    const bool in_bounds = (c < cols);
    const float val = in_bounds ? X[(size_t)r * (size_t)cols + (size_t)c] : 0.0f;

    float wmax = bean_warp_reduce_amax(in_bounds ? fabsf(val) : 0.0f);
    if (lane == 0) smem_amax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {{
        float v = (lane < 4) ? smem_amax[lane] : 0.0f;
        float bmax = bean_warp_reduce_amax(v);
        if (lane == 0) smem_amax[0] = bmax;
    }}
    __syncthreads();

    const float bmax = smem_amax[0];
    const bool valid = isfinite(bmax) && (bmax >= 0.0f) && isfinite(eps) && (eps > 0.0f);
    const float denom = valid ? fmaxf(bmax, eps) : bean_qnan_f32();
    const float qs = valid ? ({fp8_max}f / denom) : bean_qnan_f32();
    const size_t s_idx = (size_t)r * (size_t)k_blocks + (size_t)kb;
    if (tid == 0) {{
        if (amax_out != nullptr) amax_out[s_idx] = bmax;
        if (q_scale_out != nullptr) q_scale_out[s_idx] = qs;
        if (deq_scale_out != nullptr) deq_scale_out[s_idx] = valid ? (denom / {fp8_max}f) : bean_qnan_f32();
    }}
    if (in_bounds) {{
        Y[(size_t)r * (size_t)cols + (size_t)c] = valid ? {enc_sw}(val * qs) : 0x7Fu;
    }}
}}

// Single-pass fused DeepSeek-style 128x128 block dynamic amax + packed 4xFP8 quantisation
extern "C" __global__ __launch_bounds__({block_threads})
void {name}_quantize_block_128x128_dynamic(
    const float* __restrict__ X,
    uint8_t* __restrict__ Y,
    float* __restrict__ q_scale_out,
    float* __restrict__ deq_scale_out,
    float* __restrict__ amax_out,
    int rows, int cols, float eps)
{{
    __shared__ float smem_amax[{num_warps}];
    const int k_blocks = (cols + 127) >> 7;
    const int m_blocks = (rows + 127) >> 7;
    const int kb = (int)blockIdx.x;
    const int mb = (int)blockIdx.y;
    if (mb >= m_blocks || kb >= k_blocks) return;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r0 = mb * 128;
    const int c0 = kb * 128;
    const int r_end = (r0 + 128 < rows) ? (r0 + 128) : rows;
    const int c_end = (c0 + 128 < cols) ? (c0 + 128) : cols;
    const int block_rows = r_end - r0;
    const int block_cols = c_end - c0;
    const int total = block_rows * block_cols;

    float local_amax = 0.0f;
    for (int idx = tid; idx < total; idx += {block_threads}) {{
        int dr = idx / block_cols;
        int dc = idx % block_cols;
        local_amax = bean_amax_combine(local_amax, fabsf(X[(size_t)(r0 + dr) * (size_t)cols + (size_t)(c0 + dc)]));
    }}
    float wmax = bean_warp_reduce_amax(local_amax);
    if (lane == 0) smem_amax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {{
        float v = (lane < {num_warps}) ? smem_amax[lane] : 0.0f;
        float bmax = bean_warp_reduce_amax(v);
        if (lane == 0) smem_amax[0] = bmax;
    }}
    __syncthreads();

    const float bmax = smem_amax[0];
    const bool valid = isfinite(bmax) && (bmax >= 0.0f) && isfinite(eps) && (eps > 0.0f);
    const float denom = valid ? fmaxf(bmax, eps) : bean_qnan_f32();
    const float qs = valid ? ({fp8_max}f / denom) : bean_qnan_f32();
    const size_t s_idx = (size_t)mb * (size_t)k_blocks + (size_t)kb;
    if (tid == 0) {{
        if (amax_out != nullptr) amax_out[s_idx] = bmax;
        if (q_scale_out != nullptr) q_scale_out[s_idx] = qs;
        if (deq_scale_out != nullptr) deq_scale_out[s_idx] = valid ? (denom / {fp8_max}f) : bean_qnan_f32();
    }}
    for (int idx = tid; idx < total; idx += {block_threads}) {{
        int dr = idx / block_cols;
        int dc = idx % block_cols;
        size_t off = (size_t)(r0 + dr) * (size_t)cols + (size_t)(c0 + dc);
        Y[off] = valid ? {enc_sw}(X[off] * qs) : 0x7Fu;
    }}
}}

extern "C" int launch_{name}_tensor_dynamic(
    const float* X,
    uint8_t* Y,
    float* q_scale_out,
    float* deq_scale_out,
    float* amax_out,
    int64_t numel,
    float eps,
    cudaStream_t stream)
{{
    if (numel <= 0) return 0;
    cudaError_t err = cudaMemsetAsync(amax_out, 0, sizeof(float), stream);
    if (err != cudaSuccess) return (int)err;
    int grid_r = (int)(((numel + 3) / 4 + {block_threads} - 1) / {block_threads});
    if (grid_r < 1) grid_r = 1;
    if (grid_r > 256) grid_r = 256;
    {name}_reduce_amax_tensor<<<(unsigned int)grid_r, {block_threads}u, 0, stream>>>(X, amax_out, numel);
    {name}_compute_scale_from_amax<<<1u, 32u, 0, stream>>>(amax_out, q_scale_out, deq_scale_out, eps);
    int grid_q = (int)(((numel + 15) / 16 + {block_threads} - 1) / {block_threads});
    if (grid_q < 1) grid_q = 1;
    if (grid_q > 1024) grid_q = 1024;
    {name}_quantize_tensor_packed<<<(unsigned int)grid_q, {block_threads}u, 0, stream>>>(X, Y, q_scale_out, numel);
    return (int)cudaGetLastError();
}}

extern "C" int launch_{name}_tensor_static(
    const float* X,
    uint8_t* Y,
    const float* q_scale_ptr,
    int64_t numel,
    cudaStream_t stream)
{{
    if (numel <= 0) return 0;
    int grid_q = (int)(((numel + 15) / 16 + {block_threads} - 1) / {block_threads});
    if (grid_q < 1) grid_q = 1;
    if (grid_q > 1024) grid_q = 1024;
    {name}_quantize_tensor_packed<<<(unsigned int)grid_q, {block_threads}u, 0, stream>>>(X, Y, q_scale_ptr, numel);
    return (int)cudaGetLastError();
}}

extern "C" int launch_{name}_row_dynamic(
    const float* X,
    uint8_t* Y,
    float* q_scale_out,
    float* deq_scale_out,
    float* amax_out,
    int rows, int cols, float eps,
    cudaStream_t stream)
{{
    if (rows <= 0 || cols <= 0) return 0;
    {name}_quantize_row_dynamic<<<(unsigned int)rows, {block_threads}u, 0, stream>>>(
        X, Y, q_scale_out, deq_scale_out, amax_out, rows, cols, eps
    );
    return (int)cudaGetLastError();
}}

extern "C" int launch_{name}_block_1x128_dynamic(
    const float* X,
    uint8_t* Y,
    float* q_scale_out,
    float* deq_scale_out,
    float* amax_out,
    int rows, int cols, float eps,
    cudaStream_t stream)
{{
    if (rows <= 0 || cols <= 0) return 0;
    dim3 grid((unsigned int)((cols + 127) / 128), (unsigned int)rows, 1u);
    {name}_quantize_block_1x128_dynamic<<<grid, 128u, 0, stream>>>(
        X, Y, q_scale_out, deq_scale_out, amax_out, rows, cols, eps
    );
    return (int)cudaGetLastError();
}}

extern "C" int launch_{name}_block_128x128_dynamic(
    const float* X,
    uint8_t* Y,
    float* q_scale_out,
    float* deq_scale_out,
    float* amax_out,
    int rows, int cols, float eps,
    cudaStream_t stream)
{{
    if (rows <= 0 || cols <= 0) return 0;
    dim3 grid((unsigned int)((cols + 127) / 128), (unsigned int)((rows + 127) / 128), 1u);
    {name}_quantize_block_128x128_dynamic<<<grid, {block_threads}u, 0, stream>>>(
        X, Y, q_scale_out, deq_scale_out, amax_out, rows, cols, eps
    );
    return (int)cudaGetLastError();
}}
"""


# ============================================================================
# 6. Cross-Compilation, PTX/SASS Audit & Physical Execution Utilities
# ============================================================================

def _parse_ptxas_verbose(stderr_text: str) -> Dict[str, Optional[int]]:
    regs: Optional[int] = None
    spill_stores: int = 0
    spill_loads: int = 0
    smem_bytes: int = 0
    found_props = False

    for ln in stderr_text.splitlines():
        m_reg = re.search(r"Used\s+(\d+)\s+registers", ln)
        if m_reg:
            r = int(m_reg.group(1))
            regs = r if regs is None else max(regs, r)
        m_smem = re.search(r"(\d+)\s+bytes\s+smem", ln)
        if m_smem:
            smem_bytes = max(smem_bytes, int(m_smem.group(1)))
        m_spill = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", ln)
        if m_spill:
            found_props = True
            spill_stores += int(m_spill.group(1))
            spill_loads += int(m_spill.group(2))

    return {
        "regs": regs,
        "spill_stores": spill_stores if found_props else 0,
        "spill_loads": spill_loads if found_props else 0,
        "spill_bytes": (spill_stores + spill_loads) if found_props else 0,
        "smem_bytes": smem_bytes,
    }


def audit_fp8_cuda_arch(
    cuda_src: str,
    arch: str,
    *,
    expected_ptx_patterns: Sequence[str] = (),
    expected_sass_patterns: Sequence[str] = (),
    require_zero_spills: bool = True,
) -> Dict[str, Any]:
    """Cross-compile `cuda_src` for `arch` (`sm_89`, `sm_90a`, `sm_86`, ...),
    extract PTX + SASS (`cuobjdump --dump-sass`), and audit instruction patterns
    and register spills (`0 B spills`).
    """
    tc = detect_toolchain(probe_python_pkgs=False)
    a = (arch or "").strip().lower()
    if not tc.nvcc_path:
        return {
            "arch": a,
            "compiled": False,
            "ptx_verified": False,
            "sass_verified": False,
            "zero_spills": False,
            "regs": None,
            "spill_bytes": None,
            "smem_bytes": None,
            "matched_ptx": [],
            "matched_sass": [],
            "missing_ptx": list(expected_ptx_patterns),
            "missing_sass": list(expected_sass_patterns),
            "status": "nvcc_unavailable",
            "verification_level": STATUS_EMULATED,
            "detail": "nvcc not found in PATH",
        }
    if not tc.supports_cuda_arch(a):
        return {
            "arch": a,
            "compiled": False,
            "ptx_verified": False,
            "sass_verified": False,
            "zero_spills": False,
            "regs": None,
            "spill_bytes": None,
            "smem_bytes": None,
            "matched_ptx": [],
            "matched_sass": [],
            "missing_ptx": list(expected_ptx_patterns),
            "missing_sass": list(expected_sass_patterns),
            "status": "toolchain_unavailable",
            "verification_level": STATUS_EMULATED,
            "detail": f"nvcc {tc.nvcc_version} does not support {a}",
        }

    with tempfile.TemporaryDirectory(prefix="bean_fp8_audit_") as tmp:
        cu_path = Path(tmp) / "fp8_kernel.cu"
        ptx_path = Path(tmp) / "fp8_kernel.ptx"
        cubin_path = Path(tmp) / "fp8_kernel.cubin"
        cu_path.write_text(cuda_src, encoding="utf-8")

        # 1) Compile to PTX for exact PTX instruction verification
        pr_ptx = subprocess.run(
            [tc.nvcc_path, f"-arch={a}", "-O3", "-ptx", str(cu_path), "-o", str(ptx_path)],
            capture_output=True, text=True, timeout=90,
        )
        ptx_text = ptx_path.read_text(encoding="utf-8") if (pr_ptx.returncode == 0 and ptx_path.exists()) else ""

        # 2) Compile to CUBIN with -Xptxas -v for register/spill/SMEM metrics
        pr_bin = subprocess.run(
            [tc.nvcc_path, f"-arch={a}", "-O3", "-cubin", "-Xptxas", "-v", str(cu_path), "-o", str(cubin_path)],
            capture_output=True, text=True, timeout=90,
        )
        diag = (pr_bin.stdout or "") + "\n" + (pr_bin.stderr or "")
        if pr_bin.returncode != 0 or not cubin_path.exists():
            return {
                "arch": a,
                "compiled": False,
                "ptx_verified": False,
                "sass_verified": False,
                "zero_spills": False,
                "regs": None,
                "spill_bytes": None,
                "smem_bytes": None,
                "matched_ptx": [],
                "matched_sass": [],
                "missing_ptx": list(expected_ptx_patterns),
                "missing_sass": list(expected_sass_patterns),
                "status": "compile_failed",
                "verification_level": STATUS_EMULATED,
                "detail": diag.strip(),
            }

        metrics = _parse_ptxas_verbose(diag)
        zero_spills = (metrics["spill_bytes"] == 0)

        matched_ptx: List[str] = []
        missing_ptx: List[str] = []
        for pat in expected_ptx_patterns:
            lines = [ln.strip() for ln in ptx_text.splitlines() if re.search(pat, ln)]
            if lines:
                matched_ptx.extend(lines[:3])
            else:
                missing_ptx.append(pat)

        disasm_tool = tc.cuobjdump_path or tc.nvdisasm_path
        sass_text = ""
        dis_ok = False
        if disasm_tool:
            dis_cmd = (
                [disasm_tool, "--dump-sass", str(cubin_path)]
                if disasm_tool == tc.cuobjdump_path
                else [disasm_tool, str(cubin_path)]
            )
            dr = subprocess.run(dis_cmd, capture_output=True, text=True, timeout=90)
            dis_ok = (dr.returncode == 0)
            sass_text = dr.stdout or ""

        matched_sass: List[str] = []
        missing_sass: List[str] = []
        for pat in expected_sass_patterns:
            lines = [ln.strip() for ln in sass_text.splitlines() if re.search(pat, ln)]
            if lines:
                matched_sass.extend(lines[:3])
            else:
                missing_sass.append(pat)

        ptx_ok = (pr_ptx.returncode == 0) and (len(missing_ptx) == 0)
        sass_ok = dis_ok and (len(missing_sass) == 0)
        spill_ok = (not require_zero_spills) or zero_spills
        all_ok = ptx_ok and sass_ok and spill_ok

        return {
            "arch": a,
            "compiled": True,
            "ptx_verified": ptx_ok,
            "sass_verified": sass_ok,
            "zero_spills": zero_spills,
            "regs": metrics["regs"],
            "spill_bytes": metrics["spill_bytes"],
            "spill_stores": metrics["spill_stores"],
            "spill_loads": metrics["spill_loads"],
            "smem_bytes": metrics["smem_bytes"],
            "matched_ptx": matched_ptx,
            "matched_sass": matched_sass,
            "missing_ptx": missing_ptx,
            "missing_sass": missing_sass,
            "status": "ok" if all_ok else "audit_failed",
            "verification_level": STATUS_CROSS_COMPILED,
            "detail": (
                f"nvcc {tc.nvcc_version} -arch={a}: regs={metrics['regs']}, "
                f"spill={metrics['spill_bytes']}B, smem={metrics['smem_bytes']}B"
            ),
        }


def compile_fp8_shared_lib(
    cuda_src: str,
    arch: str,
    out_dir: Path,
    lib_name: str = "libbean_fp8_tc.so",
) -> Tuple[Path, Dict[str, Optional[int]]]:
    """Compile an emitted FP8 CUDA source + host launchers into a shared library `.so`."""
    tc = detect_toolchain(probe_python_pkgs=False)
    if not tc.nvcc_path:
        raise RuntimeError("nvcc not found in PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    cu_path = out_dir / f"{lib_name}.cu"
    so_path = out_dir / lib_name
    cu_path.write_text(cuda_src, encoding="utf-8")
    pr = subprocess.run(
        [
            tc.nvcc_path,
            f"-arch={arch}",
            "-O3",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-Xptxas",
            "-v",
            str(cu_path),
            "-o",
            str(so_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    diag = (pr.stdout or "") + "\n" + (pr.stderr or "")
    if pr.returncode != 0 or not so_path.exists():
        raise RuntimeError(f"nvcc failed for {arch}:\n{diag}")
    return so_path, _parse_ptxas_verbose(diag)


def host_fp8_capability_summary() -> Dict[str, Any]:
    """Return an honest summary of host GPU FP8 hardware capabilities vs cross-compile support."""
    tc = detect_toolchain(probe_python_pkgs=False)
    devs = detect_all_cuda_devices()
    native_fp8_devs = [d for d in devs if d.supports_fp8_mma]
    return {
        "nvcc_version": tc.nvcc_version,
        "cross_compile_sm89": tc.supports_cuda_arch("sm_89"),
        "cross_compile_sm90a": tc.supports_cuda_arch("sm_90a"),
        "physical_devices": [
            {
                "name": d.device_name,
                "arch": d.arch,
                "compute_cap": d.compute_cap,
                "supports_fp8_mma": d.supports_fp8_mma,
            }
            for d in devs
        ],
        "has_physical_fp8_hw": len(native_fp8_devs) > 0,
        "physical_fp8_note": (
            f"Physical FP8 Tensor Core GPU present: {native_fp8_devs[0].device_name} ({native_fp8_devs[0].arch})"
            if native_fp8_devs
            else "No physical sm_89+/sm_90+ FP8 GPU attached; live execution uses bit-faithful <sm_89 portable branch while sm_89/sm_90a are verified via nvcc cross-compilation & SASS disassembly."
        ),
    }


__all__ = [
    "FP8_FORMATS",
    "FP8_DTYPE_PAIRS",
    "SCALE_GRANULARITIES",
    "EPILOGUE_MODES",
    "BM_CHOICES",
    "BN_CHOICES",
    "BK_CHOICES",
    "WARPS_M_CHOICES",
    "WARPS_N_CHOICES",
    "PIPE_STAGES_CHOICES",
    "SMEM_SWIZZLE_CHOICES",
    "USE_LDMATRIX_CHOICES",
    "VEC_LOAD_BITS_CHOICES",
    "STATUS_EMULATED",
    "STATUS_CROSS_COMPILED",
    "STATUS_PHYSICALLY_EXECUTED",
    "FP8FormatSpec",
    "E4M3_SPEC",
    "E5M2_SPEC",
    "FP8_SPECS",
    "get_fp8_spec",
    "E4M3_LUT",
    "E5M2_LUT",
    "E4M3_F32_BITS_LUT",
    "E5M2_F32_BITS_LUT",
    "decode_fp8_e4m3",
    "decode_fp8_e5m2",
    "decode_fp8",
    "encode_fp8_e4m3_rne",
    "encode_fp8_e5m2_rne",
    "encode_fp8_rne",
    "FP8NumericalContract",
    "compute_dynamic_scale",
    "quantize_fp8_ref",
    "dequantize_fp8_ref",
    "eval_fp8_gemm_ref",
    "FP8KnobSpec",
    "FP8LegalityRejection",
    "FP8LegalityReport",
    "FP8GemmConfig",
    "resolve_target_hw",
    "check_fp8_config_legality",
    "FP8ScheduleSchema",
    "emit_fp8_gemm_cuda",
    "emit_fp8_quantize_amax_cuda",
    "audit_fp8_cuda_arch",
    "compile_fp8_shared_lib",
    "host_fp8_capability_summary",
]
